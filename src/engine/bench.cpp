#include "engine/bench.h"

#include "engine/amp.h"
#include "engine/optim.h"
#include "engine/resnet.h"
#include "engine/state.h"

#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <stdexcept>

namespace mic::engine {

namespace {

namespace F = torch::nn::functional;

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

// Mean of losses[begin, end) read back to the host.
double mean_loss(const std::vector<torch::Tensor>& losses, std::size_t begin, std::size_t end) {
  const std::vector<torch::Tensor> slice(losses.begin() + static_cast<std::ptrdiff_t>(begin),
                                         losses.begin() + static_cast<std::ptrdiff_t>(end));
  return torch::stack(slice).to(torch::kFloat64).mean().item<double>();
}

}  // namespace

const std::vector<std::string>& bench_archs() {
  return arch_names();
}

std::string runtime_info() {
  std::ostringstream os;
  os << "LibTorch      " << TORCH_VERSION << '\n';
  const bool cuda = torch::cuda::is_available();
  os << "CUDA          " << (cuda ? "available" : "not available");
  if (cuda) {
    // DeviceIndex is an 8-bit integer: widen it or it prints as a character.
    const int devices = static_cast<int>(torch::cuda::device_count());
    os << " (" << devices << " device" << (devices == 1 ? "" : "s") << ")";
  }
  os << '\n';
  os << "cuDNN         " << (torch::cuda::cudnn_is_available() ? "available" : "not available")
     << '\n';
  os << "CPU threads   " << torch::get_num_threads() << '\n';
  return os.str();
}

BenchResult run_bench(const BenchOptions& o, std::ostream& log) {
  require(o.device == "cuda" || o.device == "cpu", "device must be cuda or cpu");
  require(o.task == "fixed" || o.task == "prototypes", "task must be fixed or prototypes");
  require(o.size >= 32, "size must be at least 32");
  require(o.batch >= 1 && o.channels >= 1 && o.classes >= 2, "batch, channels >= 1; classes >= 2");
  require(o.warmup >= 0 && o.steps >= 1, "warmup >= 0; steps >= 1");

  const bool cuda = o.device == "cuda";
  if (cuda && !torch::cuda::is_available()) {
    throw std::runtime_error(
        "CUDA was requested but LibTorch reports no usable CUDA device (run `mic info`)");
  }
  const torch::Device device(cuda ? torch::kCUDA : torch::kCPU);
  const CudnnAutotune autotune(cuda);  // as a training run's full batches have it
  const bool amp = o.amp && cuda;
  const bool learnable = o.task == "prototypes";
  const auto sync = [cuda] {
    if (cuda) {
      torch::cuda::synchronize();
    }
  };

  torch::manual_seed(o.seed);

  ResNet model(parse_arch(o.arch), o.classes, o.channels);
  model->to(device);
  if (o.channels_last) {
    to_channels_last(*model);
  }
  model->train();

  std::int64_t parameter_count = 0;
  for (const auto& p : model->parameters()) {
    parameter_count += p.numel();
  }

  AdamWOptions adamw;
  adamw.lr = o.lr;
  adamw.weight_decay = o.weight_decay;
  FusedAdamW optimizer(model->parameters(), adamw);
  GradScaler scaler(device, amp);

  // ---- data ---------------------------------------------------------------
  const auto as_input = [&o](torch::Tensor x) {
    return o.channels_last ? x.contiguous(torch::MemoryFormat::ChannelsLast) : x;
  };
  torch::Tensor prototypes;
  if (learnable) {
    // One coarse random pattern per class, enlarged to the input size.
    const torch::Tensor coarse = torch::randn({o.classes, o.channels, 8, 8}, device);
    prototypes = F::interpolate(coarse, F::InterpolateFuncOptions()
                                            .size(std::vector<std::int64_t>{o.size, o.size})
                                            .mode(torch::kBilinear)
                                            .align_corners(false));
  }
  const auto fresh_batch = [&]() -> std::pair<torch::Tensor, torch::Tensor> {
    const torch::Tensor y =
        torch::randint(0, o.classes, {o.batch}, torch::TensorOptions().dtype(torch::kLong).device(device));
    torch::Tensor x = prototypes.index_select(0, y);
    x = x + torch::randn_like(x);
    return {as_input(x), y};
  };
  torch::Tensor fixed_x;
  torch::Tensor fixed_y;
  if (!learnable) {
    fixed_x = as_input(torch::rand({o.batch, o.channels, o.size, o.size}, device));
    fixed_y = torch::randint(0, o.classes, {o.batch},
                             torch::TensorOptions().dtype(torch::kLong).device(device));
  }

  // ---- one training step ----------------------------------------------------
  const auto train_step = [&]() -> torch::Tensor {
    torch::Tensor x = fixed_x;
    torch::Tensor y = fixed_y;
    if (learnable) {
      std::tie(x, y) = fresh_batch();
    }
    optimizer.zero_grad();
    torch::Tensor loss;
    {
      AutocastGuard autocast(device.type(), amp);
      loss = F::cross_entropy(model->forward(x), y);
    }
    scaler.scale(loss).backward();
    optimizer.step(&scaler);
    scaler.update();
    return loss.detach();
  };

  // Losses stay on the device until the clock has stopped: reading one back
  // would make the host wait for the GPU inside the timed region.
  std::vector<torch::Tensor> losses;
  losses.reserve(static_cast<std::size_t>(o.warmup + o.steps));

  for (int i = 0; i < o.warmup; ++i) {
    losses.push_back(train_step());
  }
  sync();
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < o.steps; ++i) {
    losses.push_back(train_step());
  }
  sync();
  const std::chrono::duration<double, std::milli> elapsed =
      std::chrono::steady_clock::now() - start;

  BenchResult result;
  result.ms_per_step = elapsed.count() / o.steps;
  result.samples_per_second = o.batch / result.ms_per_step * 1e3;
  const std::size_t window = std::min<std::size_t>(5, losses.size());
  result.first_loss = mean_loss(losses, 0, window);
  result.last_loss = mean_loss(losses, losses.size() - window, losses.size());
  result.final_scale = scaler.scale_value();

  if (learnable) {
    // Unseen batches, eval mode (BatchNorm on its running statistics).
    model->eval();
    torch::NoGradGuard no_grad;
    const int batches = 8;
    torch::Tensor correct = torch::zeros({}, torch::TensorOptions().dtype(torch::kLong).device(device));
    for (int i = 0; i < batches; ++i) {
      auto [x, y] = fresh_batch();
      AutocastGuard autocast(device.type(), amp);
      correct += (model->forward(x).argmax(1) == y).sum();
    }
    result.holdout_accuracy =
        correct.item<double>() / (static_cast<double>(batches) * o.batch);
    model->train();
  }

  const auto old_flags = log.flags();
  const auto old_precision = log.precision();
  log << "mic bench  " << o.arch << "  " << o.size << "px  batch " << o.batch << "  " << o.device
      << "  amp=" << (amp ? "on" : "off") << "  channels_last=" << (o.channels_last ? "on" : "off")
      << "  task=" << o.task << '\n';
  log << std::fixed;
  log << "  parameters   " << std::setprecision(2) << static_cast<double>(parameter_count) / 1e6
      << " M (" << o.channels << " input channels, " << o.classes << " classes)\n";
  log << "  step time    " << std::setprecision(2) << result.ms_per_step << " ms/step   "
      << std::setprecision(0) << result.samples_per_second << " samples/s   (" << o.steps
      << " steps after " << o.warmup << " warmup"
      << (learnable ? ", batch synthesis included" : "") << ")\n";
  log << "  loss         " << std::setprecision(4) << result.first_loss << " (first " << window
      << " steps) -> " << result.last_loss << " (last " << window << ")\n";
  if (amp) {
    log << "  grad scale   " << std::setprecision(0) << result.final_scale << '\n';
  }
  if (result.holdout_accuracy.has_value()) {
    log << "  held-out acc " << std::setprecision(4) << *result.holdout_accuracy
        << "  (chance " << 1.0 / o.classes << ")\n";
  }
  log.flags(old_flags);
  log.precision(old_precision);
  return result;
}

}  // namespace mic::engine
