#include "engine/resize.h"

#include "engine/state.h"

#include <torch/torch.h>

#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mic::engine {

namespace {

namespace F = torch::nn::functional;

torch::ScalarType scalar_type(data::PixelType type) {
  switch (type) {
    case data::PixelType::uint8:
      return torch::kUInt8;
    case data::PixelType::uint16:
      return torch::kUInt16;
    case data::PixelType::float16:
      return torch::kFloat16;
    case data::PixelType::float32:
      return torch::kFloat32;
  }
  throw std::invalid_argument("unknown pixel type");
}

}  // namespace

struct BatchResizer::Impl {
  data::ImageFormat stored;
  std::int64_t height;
  std::int64_t width;
  torch::Device device;
  std::string device_name;
  torch::ScalarType type;
};

BatchResizer::BatchResizer(const data::ImageFormat& stored, std::int64_t height,
                           std::int64_t width, const std::string& device) {
  if (height < 1 || width < 1) {
    throw std::invalid_argument("the size to resize to must be at least 1 x 1");
  }
  const torch::Device resolved = resolve_device(device);
  impl_ = std::make_unique<Impl>(Impl{stored, height, width, resolved,
                                      resolved.is_cuda() ? "cuda" : "cpu",
                                      scalar_type(stored.type)});
}

BatchResizer::~BatchResizer() = default;
BatchResizer::BatchResizer(BatchResizer&&) noexcept = default;
BatchResizer& BatchResizer::operator=(BatchResizer&&) noexcept = default;

const std::string& BatchResizer::device() const noexcept { return impl_->device_name; }

void BatchResizer::operator()(std::span<const std::byte> in, std::size_t count,
                              std::span<std::byte> out) const {
  const Impl& impl = *impl_;
  const data::ImageFormat& stored = impl.stored;
  data::ImageFormat resized = stored;
  resized.height = impl.height;
  resized.width = impl.width;
  if (in.size() != count * stored.bytes_per_image() ||
      out.size() != count * resized.bytes_per_image()) {
    throw std::invalid_argument("BatchResizer: the buffers do not hold the images given");
  }
  if (count == 0) {
    return;
  }
  const torch::NoGradGuard no_grad;

  // from_blob wraps the bytes without owning them; the copy to the device
  // (or, on the CPU, the conversion below) is what takes them.
  const torch::Tensor host = torch::from_blob(
      const_cast<std::byte*>(in.data()),
      {static_cast<std::int64_t>(count), stored.height, stored.width, stored.channels},
      impl.type);
  // (count, H, W, C) memory seen as (count, C, H, W): a channels-last tensor.
  torch::Tensor x = host.to(impl.device).permute({0, 3, 1, 2}).to(torch::kFloat32);
  x = F::interpolate(x, F::InterpolateFuncOptions()
                            .size(std::vector<std::int64_t>{impl.height, impl.width})
                            .mode(torch::kBilinear)
                            .align_corners(false)
                            .antialias(true));
  switch (stored.type) {
    case data::PixelType::uint8:
      x = x.round_().clamp_(0.0, 255.0).to(torch::kUInt8);
      break;
    case data::PixelType::uint16:
      // Through int32: every device converts float32 to it, and the narrowing
      // to 16 bits then happens on the host.
      x = x.round_().clamp_(0.0, 65535.0).to(torch::kInt32);
      break;
    case data::PixelType::float16:
      x = x.to(torch::kFloat16);
      break;
    case data::PixelType::float32:
      break;
  }
  x = x.permute({0, 2, 3, 1}).contiguous().to(torch::kCPU);

  if (stored.type == data::PixelType::uint16) {
    const auto* values = x.data_ptr<std::int32_t>();
    const std::size_t total = out.size() / sizeof(std::uint16_t);
    for (std::size_t i = 0; i < total; ++i) {
      const auto value = static_cast<std::uint16_t>(values[i]);
      std::memcpy(out.data() + i * sizeof value, &value, sizeof value);
    }
    return;
  }
  std::memcpy(out.data(), x.data_ptr(), out.size());
}

}  // namespace mic::engine
