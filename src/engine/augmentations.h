// Which augmentations a training run applies, as numbers: the part of
// engine/augment.h that needs nothing from LibTorch.
#pragma once

namespace mic::engine {

// Each is the probability that a sample is changed that way; 0 turns it off.
// A sample decides for itself, and the four are applied in this order.
struct Augmentations {
  double hflip = 0.0;     // mirrored left to right
  double vflip = 0.0;     // mirrored top to bottom
  double rot90 = 0.0;     // turned by one, two or three quarter turns (square input only)
  double rotation = 0.0;  // rotated about its centre by an angle within +-degrees
  double degrees = 15.0;

  [[nodiscard]] bool any() const noexcept {
    return hflip > 0.0 || vflip > 0.0 || rot90 > 0.0 || (rotation > 0.0 && degrees > 0.0);
  }
};

}  // namespace mic::engine
