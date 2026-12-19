#include "engine/scorer.h"

#include "engine/amp.h"
#include "engine/preprocess.h"
#include "engine/resnet.h"
#include "engine/state.h"

#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <format>
#include <optional>
#include <stdexcept>
#include <utility>

namespace mic::engine {

struct Scorer::Impl {
  ckpt::Meta meta;
  torch::Device device;
  bool amp;
  std::size_t batch_size;
  std::string device_name;
  ResNet network;
  bool channels_last;  // weights and input, where forward passes are faster so

  // For the window format of the image in hand; rebuilt when it changes
  // (another window size at an image smaller than the window, another type).
  data::ImageFormat window{};
  std::optional<Preprocessor> preprocess;
  torch::Tensor buffer;  // (batch_size, H, W, C) as stored, page-locked for CUDA

  std::size_t windows = 0;
  double seconds = 0.0;

  Impl(const ckpt::Checkpoint& checkpoint, const ScorerOptions& options)
      : meta(checkpoint.meta),
        device(resolve_device(options.device)),
        amp(options.amp && device.is_cuda()),
        batch_size(options.batch_size),
        device_name(device.is_cuda() ? "cuda" : "cpu"),
        network(build_network(checkpoint, device)),
        channels_last(inference_channels_last(device)) {
    if (channels_last) {
      to_channels_last(*network);
    }
  }

  void prepare(const data::ImageFormat& format) {
    const bool same = preprocess.has_value() && format.height == window.height &&
                      format.width == window.width && format.channels == window.channels &&
                      format.type == window.type;
    if (same) {
      return;
    }
    window = format;
    preprocess.emplace(PreprocessSpec{format, meta.input_height, meta.input_width,
                                      meta.imagenet_norm, channels_last},
                       device);
    buffer = torch::empty(
        {static_cast<std::int64_t>(batch_size), format.height, format.width, format.channels},
        torch::TensorOptions().dtype(preprocess->stored_type()).pinned_memory(device.is_cuda()));
  }
};

Scorer::Scorer(const ckpt::Checkpoint& checkpoint, const ScorerOptions& options) {
  if (checkpoint.kind != ckpt::Kind::checkpoint) {
    throw ckpt::FormatError(
        "this is a weights file to start training from, not a trained checkpoint");
  }
  if (options.batch_size == 0) {
    throw std::invalid_argument("the batch size must be at least 1");
  }
  impl_ = std::make_unique<Impl>(checkpoint, options);
}

Scorer::~Scorer() = default;
Scorer::Scorer(Scorer&&) noexcept = default;
Scorer& Scorer::operator=(Scorer&&) noexcept = default;

const std::string& Scorer::device() const noexcept { return impl_->device_name; }
bool Scorer::amp() const noexcept { return impl_->amp; }
std::size_t Scorer::classes() const noexcept { return impl_->meta.classes.size(); }
std::size_t Scorer::windows() const noexcept { return impl_->windows; }
double Scorer::seconds() const noexcept { return impl_->seconds; }

std::vector<float> Scorer::score(std::span<const std::byte> pixels,
                                 const data::ImageFormat& image, std::int64_t window_width,
                                 std::int64_t window_height, std::span<const std::int64_t> x,
                                 std::span<const std::int64_t> y) {
  Impl& impl = *impl_;
  if (data::model_channels(image.channels) != impl.meta.in_channels) {
    throw ckpt::FormatError(std::format(
        "the image has {} band(s) ({}-channel model input) but the checkpoint was trained on "
        "{}-channel input",
        image.channels, data::model_channels(image.channels), impl.meta.in_channels));
  }
  if (x.size() != y.size()) {
    throw std::invalid_argument("each window needs both an x and a y");
  }
  if (pixels.size() != image.bytes_per_image()) {
    throw std::invalid_argument("the pixel buffer does not have the image's size");
  }
  if (window_width < 1 || window_height < 1 || window_width > image.width ||
      window_height > image.height) {
    throw std::invalid_argument("the window does not fit the image");
  }
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (x[i] < 0 || y[i] < 0 || x[i] + window_width > image.width ||
        y[i] + window_height > image.height) {
      throw std::invalid_argument(
          std::format("window {} at ({}, {}) reaches outside the image", i, x[i], y[i]));
    }
  }

  const std::size_t classes = impl.meta.classes.size();
  std::vector<float> probabilities(x.size() * classes);
  if (x.empty()) {
    return probabilities;
  }

  const auto started = std::chrono::steady_clock::now();
  impl.prepare(data::ImageFormat{window_height, window_width, image.channels, image.type});

  const std::size_t pixel_bytes =
      static_cast<std::size_t>(image.channels) * data::pixel_bytes(image.type);
  const std::size_t row_bytes = static_cast<std::size_t>(window_width) * pixel_bytes;
  const std::size_t image_row_bytes = static_cast<std::size_t>(image.width) * pixel_bytes;
  auto* const staging = static_cast<std::byte*>(impl.buffer.data_ptr());

  // Cuts the batch that starts at window `first` into the staging buffer;
  // returns how many windows it holds.
  const auto cut = [&](std::size_t first) {
    const std::size_t count = std::min(impl.batch_size, x.size() - std::min(first, x.size()));
    std::byte* to = staging;
    for (std::size_t i = first; i < first + count; ++i) {
      const std::byte* from = pixels.data() +
                              static_cast<std::size_t>(y[i]) * image_row_bytes +
                              static_cast<std::size_t>(x[i]) * pixel_bytes;
      for (std::int64_t row = 0; row < window_height; ++row) {
        std::memcpy(to, from, row_bytes);
        to += row_bytes;
        from += image_row_bytes;
      }
    }
    return count;
  };

  const c10::InferenceMode inference;
  std::size_t first = 0;
  std::size_t count = cut(first);
  while (count > 0) {
    // The copy to the device has finished when the preprocessor returns, so
    // the staging buffer is free again; the network's work is only queued.
    const torch::Tensor input =
        (*impl.preprocess)(impl.buffer.narrow(0, 0, static_cast<std::int64_t>(count)));
    torch::Tensor logits;
    {
      const AutocastGuard autocast(impl.device.type(), impl.amp);
      logits = impl.network->forward(input);
    }
    const torch::Tensor queued = torch::softmax(logits.to(torch::kFloat32), 1);

    // Cut the next batch while the device works on this one.
    const std::size_t next_first = first + count;
    const std::size_t next_count = cut(next_first);

    const torch::Tensor result = queued.to(torch::kCPU).contiguous();
    std::memcpy(probabilities.data() + first * classes, result.data_ptr<float>(),
                count * classes * sizeof(float));
    first = next_first;
    count = next_count;
  }

  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - started;
  impl.windows += x.size();
  impl.seconds += elapsed.count();
  return probabilities;
}

}  // namespace mic::engine
