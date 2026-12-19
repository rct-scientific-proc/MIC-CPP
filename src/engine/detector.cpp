#include "engine/detector.h"

#include "engine/amp.h"
#include "engine/optim.h"
#include "engine/resnet.h"
#include "engine/state.h"

#include <torch/torch.h>

#include <cmath>
#include <cstring>
#include <format>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace mic::engine {

namespace {

// CenterNet's heat bias: a prior of 0.1 that an object is centred in a cell.
constexpr double kHeatPrior = 0.1;
// Scores are kept off 0 and 1 in the focal loss's weights, as CenterNet clamps.
constexpr double kClamp = 1e-4;

ckpt::Array to_array(std::string name, const torch::Tensor& tensor) {
  ckpt::Array array;
  array.name = std::move(name);
  array.shape.assign(tensor.sizes().begin(), tensor.sizes().end());
  array.type = tensor.is_floating_point() ? ckpt::ElementType::float32 : ckpt::ElementType::int64;
  const torch::Tensor host =
      tensor.detach()
          .to(torch::kCPU,
              array.type == ckpt::ElementType::float32 ? torch::kFloat32 : torch::kInt64)
          .contiguous();
  array.data.resize(static_cast<std::size_t>(host.numel()) * ckpt::element_bytes(array.type));
  if (!array.data.empty()) {
    std::memcpy(array.data.data(), host.data_ptr(), array.data.size());
  }
  return array;
}

torch::Tensor as_tensor(const ckpt::Array& array) {
  return torch::from_blob(const_cast<std::byte*>(array.data.data()), array.shape,
                          array.type == ckpt::ElementType::float32 ? torch::kFloat32
                                                                   : torch::kInt64);
}

struct CenterNetImpl : torch::nn::Module {
  CenterNetImpl(Arch arch, std::int64_t classes, std::int64_t in_channels,
                const DetectorWidths& widths) {
    backbone = register_module("backbone", ResNet(arch, 1, in_channels));
    // The classifier's final layer has no part in a detector.
    backbone->unregister_module("fc");
    std::int64_t width = backbone->channels();
    for (const std::int64_t out : widths.neck) {
      neck->push_back(torch::nn::ConvTranspose2d(
          torch::nn::ConvTranspose2dOptions(width, out, 4).stride(2).padding(1).bias(false)));
      neck->push_back(torch::nn::BatchNorm2d(out));
      neck->push_back(torch::nn::ReLU(torch::nn::ReLUOptions(true)));
      width = out;
    }
    register_module("neck", neck);
    const auto head = [&](std::int64_t outputs) {
      torch::nn::Sequential h;
      h->push_back(torch::nn::Conv2d(torch::nn::Conv2dOptions(width, widths.head, 3).padding(1)));
      h->push_back(torch::nn::ReLU(torch::nn::ReLUOptions(true)));
      h->push_back(torch::nn::Conv2d(torch::nn::Conv2dOptions(widths.head, outputs, 1)));
      return h;
    };
    heat = register_module("heat", head(classes));
    offset = register_module("offset", head(2));
    const torch::NoGradGuard no_grad;
    heat[2]->as<torch::nn::Conv2d>()->bias.fill_(-std::log((1.0 - kHeatPrior) / kHeatPrior));
  }

  std::pair<torch::Tensor, torch::Tensor> forward(const torch::Tensor& x) {
    torch::Tensor features = neck->forward(backbone->features(x));
    return {heat->forward(features), offset->forward(features)};
  }

  ResNet backbone{nullptr};
  torch::nn::Sequential neck;
  torch::nn::Sequential heat{nullptr};
  torch::nn::Sequential offset{nullptr};
};
TORCH_MODULE(CenterNet);

}  // namespace

DetectorWidths detector_widths(const std::string& arch) {
  if (arch == "tiny") {
    return {{32, 32, 32}, 16};
  }
  return {{256, 128, 64}, 64};
}

struct Detector::Impl {
  DetectorOptions options;
  Arch arch = Arch::resnet18;
  torch::Device device{torch::kCPU};
  std::string device_name;
  bool amp = false;
  std::int64_t in_channels = 3;
  CenterNet model{nullptr};
  std::unique_ptr<FusedAdamW> optimizer;
  std::optional<GradScaler> scaler;

  // Bytes (n, height, width, bands) to the network's input on the device.
  torch::Tensor input(std::span<const std::uint8_t> bytes, std::int64_t n, std::int64_t height,
                      std::int64_t width) const {
    torch::Tensor x =
        torch::from_blob(const_cast<std::uint8_t*>(bytes.data()), {n, height, width, options.bands},
                         torch::kUInt8)
            .to(device)
            .permute({0, 3, 1, 2})
            .to(torch::kFloat32)
            .div_(255.0);
    if (options.bands == 1 && in_channels == 3) {
      x = x.repeat({1, 3, 1, 1});
    }
    if (options.imagenet_norm) {
      const auto mean = torch::tensor({0.485F, 0.456F, 0.406F}, torch::TensorOptions().device(device))
                            .view({1, 3, 1, 1});
      const auto std = torch::tensor({0.229F, 0.224F, 0.225F}, torch::TensorOptions().device(device))
                           .view({1, 3, 1, 1});
      x = (x - mean) / std;
    }
    return x.contiguous();
  }
};

Detector::Detector(const DetectorOptions& options) : impl_(std::make_unique<Impl>()) {
  Impl& s = *impl_;
  s.options = options;
  s.arch = parse_arch(options.arch);
  if (options.classes < 1) {
    throw std::invalid_argument("a detector needs at least one class");
  }
  if (options.bands < 1) {
    throw std::invalid_argument("a detector needs at least one band");
  }
  s.in_channels = options.bands == 1 ? 3 : options.bands;
  if (options.imagenet_norm && s.in_channels != 3) {
    throw std::invalid_argument("ImageNet's normalisation is for one band or three");
  }
  s.device = resolve_device(options.device);
  s.device_name = s.device.is_cuda() ? "cuda" : "cpu";
  s.amp = options.amp && s.device.is_cuda();
  torch::manual_seed(options.seed);
  s.model = CenterNet(s.arch, options.classes, s.in_channels, detector_widths(options.arch));
  s.model->to(s.device);
}

Detector::~Detector() = default;
Detector::Detector(Detector&&) noexcept = default;
Detector& Detector::operator=(Detector&&) noexcept = default;

const std::string& Detector::device() const noexcept { return impl_->device_name; }
bool Detector::amp() const noexcept { return impl_->amp; }
std::int64_t Detector::in_channels() const noexcept { return impl_->in_channels; }

std::int64_t Detector::parameter_count() const {
  std::int64_t total = 0;
  for (const torch::Tensor& parameter : impl_->model->parameters()) {
    total += parameter.numel();
  }
  return total;
}

void Detector::load_backbone(const ckpt::Checkpoint& weights) {
  Impl& s = *impl_;
  if (weights.meta.arch != s.options.arch) {
    throw ckpt::FormatError(std::format("the weights are for {}; this detector is a {}",
                                        weights.meta.arch, s.options.arch));
  }
  std::vector<ckpt::Array> arrays;
  for (const ckpt::Array& array : weights.model) {
    if (array.name.starts_with("fc.")) {
      continue;
    }
    if (array.name == "conv1.weight" && array.shape.size() == 4 &&
        array.type == ckpt::ElementType::float32 && array.shape[1] != s.in_channels &&
        array.shape[1] > 0) {
      // As mic train fits it: the kernel tiled across the bands and scaled so
      // that a grey input gives what it gave before.
      const std::int64_t have = array.shape[1];
      const std::int64_t want = s.in_channels;
      const torch::Tensor fitted =
          (as_tensor(array).repeat({1, (want + have - 1) / have, 1, 1}).narrow(1, 0, want) *
           (static_cast<double>(have) / static_cast<double>(want)))
              .contiguous();
      arrays.push_back(to_array(array.name, fitted));
      continue;
    }
    arrays.push_back(array);
  }
  engine::load_state(*s.model->backbone, arrays);
}

std::vector<ckpt::Array> Detector::state() const { return export_state(*impl_->model); }

void Detector::load_state(const std::vector<ckpt::Array>& arrays) {
  engine::load_state(*impl_->model, arrays);
}

void Detector::start_training(double lr, double weight_decay) {
  Impl& s = *impl_;
  AdamWOptions adamw;
  adamw.lr = lr;
  adamw.weight_decay = weight_decay;
  s.optimizer = std::make_unique<FusedAdamW>(s.model->parameters(), adamw);
  s.scaler.emplace(s.device, s.amp);
}

void Detector::set_learning_rate(double lr) {
  if (!impl_->optimizer) {
    throw std::logic_error("set_learning_rate before start_training");
  }
  impl_->optimizer->set_lr(lr);
}

Detector::Loss Detector::train_step(std::span<const std::uint8_t> tiles, std::int64_t n,
                                    std::int64_t size, std::span<const float> heat,
                                    std::span<const float> offset,
                                    std::span<const std::uint8_t> centre, std::int64_t points) {
  Impl& s = *impl_;
  if (!s.optimizer) {
    throw std::logic_error("train_step before start_training");
  }
  if (size % 32 != 0 || n < 1) {
    throw std::invalid_argument("tiles must be a multiple of 32 pixels across");
  }
  if (n == 1 && size == 32) {
    // The deepest layer has one cell of such a tile: batch normalisation
    // would be asked for the variance of one value.
    throw std::invalid_argument("a batch of one 32-pixel tile cannot be trained on: batch "
                                "normalisation needs more than one value per channel");
  }
  const std::int64_t cells = size / 4;
  const auto classes = s.options.classes;
  if (tiles.size() != static_cast<std::size_t>(n * size * size * s.options.bands) ||
      heat.size() != static_cast<std::size_t>(n * classes * cells * cells) ||
      offset.size() != static_cast<std::size_t>(n * 2 * cells * cells) ||
      centre.size() != static_cast<std::size_t>(n * cells * cells)) {
    throw std::invalid_argument("a batch whose arrays are not the size it says");
  }
  s.model->train();
  const torch::Tensor x = s.input(tiles, n, size, size);
  const torch::Tensor target =
      torch::from_blob(const_cast<float*>(heat.data()), {n, classes, cells, cells}, torch::kFloat32)
          .to(s.device);
  const torch::Tensor target_offset =
      torch::from_blob(const_cast<float*>(offset.data()), {n, 2, cells, cells}, torch::kFloat32)
          .to(s.device);
  const torch::Tensor mask =
      torch::from_blob(const_cast<std::uint8_t*>(centre.data()), {n, 1, cells, cells}, torch::kUInt8)
          .to(s.device)
          .to(torch::kFloat32);

  torch::Tensor logits;
  torch::Tensor predicted_offset;
  {
    const AutocastGuard autocast(s.device.type(), s.amp);
    std::tie(logits, predicted_offset) = s.model->forward(x);
  }
  // The losses are formed in single precision whatever the network ran in:
  // the focal loss lives on log p of very small p.
  logits = logits.to(torch::kFloat32);
  predicted_offset = predicted_offset.to(torch::kFloat32);
  // CenterNet's focal loss, p clamped as its reference code clamps it: at the
  // points' cells (heat 1), -(1 - p)^2 log p; elsewhere, -(1 - y)^4 p^2
  // log(1 - p); summed, over the points.
  const torch::Tensor p = torch::sigmoid(logits).clamp(kClamp, 1.0 - kClamp);
  const torch::Tensor positive = target.eq(1.0F).to(torch::kFloat32);
  const torch::Tensor negative = 1.0 - positive;
  const torch::Tensor positive_loss = (p.log() * (1.0 - p).pow(2) * positive).sum();
  const torch::Tensor negative_loss =
      ((1.0 - p).log() * p.pow(2) * (1.0 - target).pow(4) * negative).sum();
  const double count = static_cast<double>(std::max<std::int64_t>(points, 1));
  const torch::Tensor heat_loss = -(positive_loss + negative_loss) / count;
  const double taught = std::max(1.0, mask.sum().item<double>());
  const torch::Tensor offset_loss =
      ((predicted_offset - target_offset).abs() * mask).sum() / taught;
  const torch::Tensor loss = heat_loss + offset_loss;

  s.optimizer->zero_grad();
  s.scaler->scale(loss).backward();
  s.optimizer->step(&*s.scaler);
  s.scaler->update();
  return {heat_loss.item<double>(), offset_loss.item<double>()};
}

Detector::Maps Detector::run(std::span<const std::uint8_t> image, std::int64_t height,
                             std::int64_t width) {
  Impl& s = *impl_;
  if (image.size() != static_cast<std::size_t>(height * width * s.options.bands)) {
    throw std::invalid_argument("an image whose bytes are not the size it says");
  }
  s.model->eval();
  const torch::NoGradGuard no_grad;
  // Black bytes on the right and below, to a multiple of 32, as a tile
  // smaller than its image is padded in training.
  const std::int64_t padded_height = (height + 31) / 32 * 32;
  const std::int64_t padded_width = (width + 31) / 32 * 32;
  std::vector<std::uint8_t> padded;
  std::span<const std::uint8_t> bytes = image;
  if (padded_height != height || padded_width != width) {
    const auto row = static_cast<std::size_t>(width * s.options.bands);
    const auto padded_row = static_cast<std::size_t>(padded_width * s.options.bands);
    padded.assign(static_cast<std::size_t>(padded_height) * padded_row, 0);
    for (std::int64_t y = 0; y < height; ++y) {
      std::memcpy(padded.data() + static_cast<std::size_t>(y) * padded_row,
                  image.data() + static_cast<std::size_t>(y) * row, row);
    }
    bytes = padded;
  }
  const torch::Tensor x = s.input(bytes, 1, padded_height, padded_width);
  torch::Tensor logits;
  torch::Tensor offset;
  {
    const AutocastGuard autocast(s.device.type(), s.amp);
    std::tie(logits, offset) = s.model->forward(x);
  }
  logits = logits.to(torch::kFloat32);
  Maps maps;
  maps.height = (height + 3) / 4;
  maps.width = (width + 3) / 4;
  const torch::Tensor heat = torch::sigmoid(logits)
                                 .narrow(2, 0, maps.height)
                                 .narrow(3, 0, maps.width)
                                 .to(torch::kCPU, torch::kFloat32)
                                 .contiguous();
  const torch::Tensor shift =
      offset.narrow(2, 0, maps.height).narrow(3, 0, maps.width).to(torch::kCPU, torch::kFloat32).contiguous();
  maps.heat.assign(heat.data_ptr<float>(), heat.data_ptr<float>() + heat.numel());
  maps.offset.assign(shift.data_ptr<float>(), shift.data_ptr<float>() + shift.numel());
  return maps;
}

}  // namespace mic::engine
