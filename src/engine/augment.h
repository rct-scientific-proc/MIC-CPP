// Augmentations of a training batch, on the device: flips, quarter turns and
// rotations by a small angle. Nothing here changes pixel values other than by
// moving them, so a class that is told apart by brightness stays what it is.
//
// Which samples of a batch are changed, and how, comes from a generator
// seeded by the run's seed, the epoch and the batch's number in it - not from
// LibTorch's global generator - so a resumed run changes the same images the
// same way, on every platform.
#pragma once

#include "engine/augmentations.h"

#include <torch/torch.h>

#include <cstdint>

namespace mic::engine {

class Augmenter {
 public:
  // Throws std::invalid_argument for a probability outside 0 to 1 or an angle
  // outside 0 to 180.
  Augmenter(const Augmentations& spec, std::uint64_t seed);

  [[nodiscard]] const Augmentations& spec() const noexcept { return spec_; }

  // x: (count, C, H, W) float32. Returns the batch with each sample flipped,
  // turned and rotated as the generator decides for this epoch and batch; a
  // sample nothing was drawn for comes back bit for bit. x is left as it is.
  // Throws std::invalid_argument when quarter turns are on and H != W.
  [[nodiscard]] torch::Tensor operator()(const torch::Tensor& x, std::uint64_t epoch,
                                         std::uint64_t batch) const;

  // Each sample of x rotated about its centre by its own angle, in degrees,
  // counter-clockwise: bilinear, with zeros where the rotation uncovers a
  // corner. degrees: (count) on any device.
  [[nodiscard]] static torch::Tensor rotate(const torch::Tensor& x, const torch::Tensor& degrees);

 private:
  Augmentations spec_;
  std::uint64_t seed_;
};

}  // namespace mic::engine
