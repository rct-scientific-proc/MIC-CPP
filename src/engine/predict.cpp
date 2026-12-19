#include "engine/predict.h"

#include "data/batch_loader.h"
#include "engine/amp.h"
#include "engine/preprocess.h"
#include "engine/resnet.h"
#include "engine/state.h"

#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <stdexcept>

namespace mic::engine {

namespace {

std::string join(const std::vector<std::string>& names) {
  std::string out = "[";
  for (std::size_t i = 0; i < names.size(); ++i) {
    out += (i == 0 ? "" : ", ") + names[i];
  }
  return out + "]";
}

}  // namespace

std::vector<float> predict(const ckpt::Checkpoint& checkpoint, const data::SnippetFile& file,
                           std::span<const std::int64_t> rows, const PredictOptions& options,
                           PredictStats* stats) {
  const ckpt::Meta& meta = checkpoint.meta;
  if (checkpoint.kind != ckpt::Kind::checkpoint) {
    throw ckpt::FormatError(
        "this is a weights file to start training from, not a trained checkpoint");
  }
  if (meta.classes != file.classes()) {
    throw ckpt::FormatError(std::format("class list mismatch: checkpoint {} vs dataset {}",
                                        join(meta.classes), join(file.classes())));
  }
  const data::ImageFormat& image = file.image();
  if (data::model_channels(image.channels) != meta.in_channels) {
    throw ckpt::FormatError(std::format(
        "{} stores {}-channel images ({}-channel model input) but the checkpoint was trained "
        "on {}-channel input",
        file.path(), image.channels, data::model_channels(image.channels), meta.in_channels));
  }
  if (options.batch_size == 0) {
    throw std::invalid_argument("the batch size must be at least 1");
  }

  const torch::Device device = resolve_device(options.device);
  const bool cuda = device.is_cuda();
  const bool amp = options.amp && cuda;

  ResNet network = build_network(checkpoint, device);
  const bool channels_last = inference_channels_last(device);
  if (channels_last) {
    to_channels_last(*network);
  }
  const Preprocessor preprocess(
      PreprocessSpec{image, meta.input_height, meta.input_width, meta.imagenet_norm,
                     channels_last},
      device);

  // The loader reads straight into these. Page-locked when the batches go to
  // a GPU, so the copy there needs no staging copy first. Declared before the
  // loader: its threads write here until it is destroyed.
  std::vector<torch::Tensor> buffers;
  data::LoaderOptions loader_options;
  loader_options.batch_size = options.batch_size;
  loader_options.threads = options.threads;
  loader_options.allocate = [&](std::size_t /*index*/, std::size_t bytes) {
    torch::Tensor buffer = torch::empty(
        {static_cast<std::int64_t>(options.batch_size), image.height, image.width,
         image.channels},
        torch::TensorOptions().dtype(preprocess.stored_type()).pinned_memory(cuda));
    if (buffer.nbytes() != bytes) {
      throw std::logic_error("the batch buffer does not match the loader's size");
    }
    buffers.push_back(buffer);
    return static_cast<std::byte*>(buffer.data_ptr());
  };
  data::BatchLoader loader(file, loader_options);

  const std::size_t classes = meta.classes.size();
  std::vector<float> probabilities(rows.size() * classes);

  const c10::InferenceMode inference;
  const auto started = std::chrono::steady_clock::now();
  loader.start(std::vector<std::int64_t>(rows.begin(), rows.end()));
  data::Batch batch;
  while (loader.next(batch)) {
    const torch::Tensor stored =
        buffers[batch.buffer].narrow(0, 0, static_cast<std::int64_t>(batch.count));
    const torch::Tensor input = preprocess(stored);
    torch::Tensor logits;
    {
      const AutocastGuard autocast(device.type(), amp);
      logits = network->forward(input);
    }
    // Reading the result back waits for the device, which is also what makes
    // it safe for the loader to refill this batch's buffer.
    const torch::Tensor result =
        torch::softmax(logits.to(torch::kFloat32), 1).to(torch::kCPU).contiguous();
    std::memcpy(probabilities.data() + batch.first * classes, result.data_ptr<float>(),
                batch.count * classes * sizeof(float));
  }
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - started;

  if (stats != nullptr) {
    stats->device = cuda ? "cuda" : "cpu";
    stats->amp = amp;
    stats->images = rows.size();
    stats->seconds = elapsed.count();
    stats->images_per_second =
        elapsed.count() > 0.0 ? static_cast<double>(rows.size()) / elapsed.count() : 0.0;
  }
  return probabilities;
}

SelfTestResult run_selftest(const ckpt::Checkpoint& checkpoint, const std::string& device_name) {
  if (!checkpoint.selftest) {
    throw std::invalid_argument("the file carries no self-test");
  }
  const ckpt::SelfTest& test = *checkpoint.selftest;
  const ckpt::Meta& meta = checkpoint.meta;
  if (test.input_shape[1] != meta.in_channels || test.logits_shape[1] != meta.outputs) {
    throw ckpt::FormatError(std::format(
        "the self-test is for {} input channels and {} outputs; the network has {} and {}",
        test.input_shape[1], test.logits_shape[1], meta.in_channels, meta.outputs));
  }

  const torch::Device device = resolve_device(device_name);
  ResNet network = build_network(checkpoint, device);

  // cuDNN runs float32 convolutions in TensorFloat-32 by default on recent
  // GPUs, which keeps about three decimal digits. The comparison is made in
  // true float32 so that the allowance below can stay tight.
  struct FullPrecision {
    bool previous = at::globalContext().allowTF32CuDNN();
    FullPrecision() { at::globalContext().setAllowTF32CuDNN(false); }
    ~FullPrecision() { at::globalContext().setAllowTF32CuDNN(previous); }
  } const full_precision;

  const c10::InferenceMode inference;
  const torch::Tensor input =
      torch::from_blob(const_cast<float*>(test.input.data()), test.input_shape, torch::kFloat32)
          .to(device);
  const torch::Tensor logits =
      network->forward(input).to(torch::kFloat32).to(torch::kCPU).contiguous();
  if (static_cast<std::size_t>(logits.numel()) != test.logits.size()) {
    throw ckpt::FormatError("the network's output does not have the self-test's shape");
  }

  SelfTestResult result;
  result.device = device.is_cuda() ? "cuda" : "cpu";
  result.samples = static_cast<std::size_t>(test.logits_shape[0]);
  result.outputs = static_cast<std::size_t>(test.logits_shape[1]);
  const float* const got = logits.data_ptr<float>();
  bool finite = true;
  for (std::size_t i = 0; i < test.logits.size(); ++i) {
    finite = finite && std::isfinite(got[i]);
    result.max_abs_error = std::max(
        result.max_abs_error, std::abs(static_cast<double>(got[i]) - test.logits[i]));
    result.max_abs_logit =
        std::max(result.max_abs_logit, std::abs(static_cast<double>(test.logits[i])));
  }
  // Two correct float32 implementations of the same network (MKL or cuDNN
  // against whatever wrote the file) agree to a few parts in a million of the
  // logits' size; a wrong layer or weight is off by the size itself.
  result.tolerance = 1e-3 * std::max(1.0, result.max_abs_logit);
  result.passed = finite && result.max_abs_error <= result.tolerance;
  return result;
}

}  // namespace mic::engine
