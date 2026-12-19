#include "engine/preprocess.h"

#include <stdexcept>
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

Preprocessor::Preprocessor(const PreprocessSpec& spec, const torch::Device& device)
    : spec_(spec),
      device_(device),
      stored_type_(scalar_type(spec.stored.type)),
      channels_(data::model_channels(spec.stored.channels)),
      resize_(spec.stored.height != spec.height || spec.stored.width != spec.width) {
  if (spec.imagenet_norm) {
    if (channels_ != 3) {
      throw std::invalid_argument(
          "ImageNet normalisation needs a 3-channel model input; this one has " +
          std::to_string(channels_) + " channels");
    }
    const torch::TensorOptions options = torch::TensorOptions().dtype(torch::kFloat32);
    mean_ = torch::tensor({0.485F, 0.456F, 0.406F}, options).view({1, 3, 1, 1}).to(device);
    std_ = torch::tensor({0.229F, 0.224F, 0.225F}, options).view({1, 3, 1, 1}).to(device);
  }
}

torch::Tensor Preprocessor::operator()(const torch::Tensor& stored) const {
  if (stored.dim() != 4 || stored.size(1) != spec_.stored.height ||
      stored.size(2) != spec_.stored.width || stored.size(3) != spec_.stored.channels ||
      stored.scalar_type() != stored_type_) {
    throw std::invalid_argument("the batch is not (count, H, W, C) of the stored pixel type");
  }
  const torch::NoGradGuard no_grad;

  // The stored bytes cross to the device; everything after runs there.
  torch::Tensor x = stored.to(device_);
  // (count, H, W, C) memory seen as (count, C, H, W) is a channels-last
  // tensor as it stands, and the steps below keep the layout they are given.
  // For NCHW the copy is made here, while the batch is at its smallest.
  x = x.permute({0, 3, 1, 2});
  if (!spec_.channels_last) {
    x = x.contiguous();
  }

  switch (spec_.stored.type) {
    case data::PixelType::uint8:
      x = x.to(torch::kFloat32).mul_(1.0 / 255.0);
      break;
    case data::PixelType::uint16:
      x = x.to(torch::kFloat32).div_(65535.0);
      break;
    case data::PixelType::float16:
      x = x.to(torch::kFloat32);
      break;
    case data::PixelType::float32:
      break;
  }

  if (spec_.stored.channels == 1) {
    x = x.expand({-1, 3, -1, -1});
  }
  if (resize_) {
    x = F::interpolate(x, F::InterpolateFuncOptions()
                              .size(std::vector<std::int64_t>{spec_.height, spec_.width})
                              .mode(torch::kBilinear)
                              .align_corners(false)
                              .antialias(true));
  }
  if (spec_.imagenet_norm) {
    x = (x - mean_) / std_;
  }
  // No copy when the layout is already the one asked for.
  return spec_.channels_last ? x.contiguous(torch::MemoryFormat::ChannelsLast) : x.contiguous();
}

}  // namespace mic::engine
