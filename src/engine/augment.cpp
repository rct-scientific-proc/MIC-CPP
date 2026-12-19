#include "engine/augment.h"

#include "util/rng.h"

#include <array>
#include <format>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace mic::engine {

namespace {

namespace F = torch::nn::functional;

void check_probability(const char* name, double value) {
  if (!(value >= 0.0 && value <= 1.0)) {
    throw std::invalid_argument(
        std::format("augmentation '{}': the probability must be in [0, 1], got {}", name, value));
  }
}

torch::Tensor index_tensor(const std::vector<std::int64_t>& indices, const torch::Device& device) {
  return torch::from_blob(const_cast<std::int64_t*>(indices.data()),
                          {static_cast<std::int64_t>(indices.size())}, torch::kInt64)
      .to(device);
}

}  // namespace

Augmenter::Augmenter(const Augmentations& spec, std::uint64_t seed) : spec_(spec), seed_(seed) {
  check_probability("hflip", spec.hflip);
  check_probability("vflip", spec.vflip);
  check_probability("rot90", spec.rot90);
  check_probability("rotation", spec.rotation);
  if (!(spec.degrees >= 0.0 && spec.degrees <= 180.0)) {
    throw std::invalid_argument(std::format(
        "augmentation 'rotation': degrees must be in [0, 180], got {}", spec.degrees));
  }
}

torch::Tensor Augmenter::operator()(const torch::Tensor& x, std::uint64_t epoch,
                                    std::uint64_t batch) const {
  if (!spec_.any()) {
    return x;
  }
  if (x.dim() != 4) {
    throw std::invalid_argument("augmentation takes a batch of (count, C, H, W)");
  }
  if (spec_.rot90 > 0.0 && x.size(2) != x.size(3)) {
    throw std::invalid_argument("augmentation 'rot90' needs a square input");
  }
  const torch::NoGradGuard no_grad;
  const auto count = static_cast<std::size_t>(x.size(0));
  const torch::Device device = x.device();

  // The draws, on the host: six numbers a sample whatever is switched on, so
  // that switching one augmentation on or off leaves the others' choices.
  util::Rng rng(((seed_ ^ 0xA5A5A5A5A5A5A5A5ULL) * 1000003ULL + epoch) * 1000003ULL + batch);
  std::vector<std::uint8_t> mirror(count, 0);
  std::vector<std::uint8_t> upend(count, 0);
  std::array<std::vector<std::int64_t>, 3> turned;  // by quarter turns - 1
  std::vector<std::int64_t> rotated;
  std::vector<float> angles;
  bool any_mirror = false;
  bool any_upend = false;
  for (std::size_t i = 0; i < count; ++i) {
    const double mirror_draw = rng.uniform();
    const double upend_draw = rng.uniform();
    const double turn_draw = rng.uniform();
    const std::uint64_t turns = rng.below(3);
    const double rotate_draw = rng.uniform();
    const double angle_draw = rng.uniform();
    if (mirror_draw < spec_.hflip) {
      mirror[i] = 1;
      any_mirror = true;
    }
    if (upend_draw < spec_.vflip) {
      upend[i] = 1;
      any_upend = true;
    }
    if (turn_draw < spec_.rot90) {
      turned[static_cast<std::size_t>(turns)].push_back(static_cast<std::int64_t>(i));
    }
    if (rotate_draw < spec_.rotation && spec_.degrees > 0.0) {
      rotated.push_back(static_cast<std::int64_t>(i));
      angles.push_back(static_cast<float>((2.0 * angle_draw - 1.0) * spec_.degrees));
    }
  }

  const auto mask = [&](const std::vector<std::uint8_t>& flags) {
    return torch::from_blob(const_cast<std::uint8_t*>(flags.data()),
                            {static_cast<std::int64_t>(count), 1, 1, 1}, torch::kUInt8)
        .to(device)
        .to(torch::kBool);
  };
  torch::Tensor out = x;
  bool own = false;  // out is a tensor of this call's, free to write into
  if (any_mirror) {
    out = torch::where(mask(mirror), out.flip({3}), out);
    own = true;
  }
  if (any_upend) {
    out = torch::where(mask(upend), out.flip({2}), out);
    own = true;
  }
  const bool turns = !turned[0].empty() || !turned[1].empty() || !turned[2].empty();
  if ((turns || !rotated.empty()) && !own) {
    out = out.clone();
  }
  for (std::size_t k = 0; k < turned.size(); ++k) {
    if (!turned[k].empty()) {
      const torch::Tensor index = index_tensor(turned[k], device);
      out.index_copy_(0, index,
                      torch::rot90(out.index_select(0, index), static_cast<std::int64_t>(k) + 1,
                                   {2, 3}));
    }
  }
  if (!rotated.empty()) {
    const torch::Tensor index = index_tensor(rotated, device);
    const torch::Tensor degrees = torch::from_blob(
        angles.data(), {static_cast<std::int64_t>(angles.size())}, torch::kFloat32);
    out.index_copy_(0, index, rotate(out.index_select(0, index), degrees).to(out.dtype()));
  }
  return out;
}

torch::Tensor Augmenter::rotate(const torch::Tensor& x, const torch::Tensor& degrees) {
  if (x.dim() != 4 || degrees.dim() != 1 || degrees.size(0) != x.size(0)) {
    throw std::invalid_argument("rotation takes (count, C, H, W) and one angle per sample");
  }
  const torch::NoGradGuard no_grad;
  const std::int64_t count = x.size(0);
  const auto height = static_cast<double>(x.size(2));
  const auto width = static_cast<double>(x.size(3));
  const torch::Tensor angle =
      degrees.to(x.device(), torch::kFloat32) * (std::numbers::pi / 180.0);
  const torch::Tensor cosine = angle.cos();
  const torch::Tensor sine = angle.sin();
  // Where each output pixel is read from, in the -1..1 coordinates of
  // grid_sample: the rotation in pixel units, with the two axes' scales put
  // back so that an image that is not square is not sheared.
  torch::Tensor theta = torch::zeros({count, 2, 3}, x.options().dtype(torch::kFloat32));
  theta.select(1, 0).select(1, 0).copy_(cosine);
  theta.select(1, 0).select(1, 1).copy_(-sine * (height / width));
  theta.select(1, 1).select(1, 0).copy_(sine * (width / height));
  theta.select(1, 1).select(1, 1).copy_(cosine);
  const torch::Tensor grid = F::affine_grid(
      theta, std::vector<std::int64_t>{count, x.size(1), x.size(2), x.size(3)}, false);
  return F::grid_sample(x.to(torch::kFloat32), grid,
                        F::GridSampleFuncOptions()
                            .mode(torch::kBilinear)
                            .padding_mode(torch::kZeros)
                            .align_corners(false));
}

}  // namespace mic::engine
