// Mixed precision for LibTorch.
//
// The C++ API has the autocast state functions and the gradient-scaler
// kernels, but neither torch.autocast nor torch.amp.GradScaler. These two
// classes are those, following the Python implementations step for step.
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <vector>

namespace mic::engine {

// Scoped autocast: ops inside run in `dtype` where that is safe. The
// destructor restores the previous state and, when the outermost guard
// closes, drops autocast's cache of cast weights - without that the next
// step would reuse half-precision copies of weights the optimizer has since
// changed.
class AutocastGuard {
 public:
  explicit AutocastGuard(torch::DeviceType device_type, bool enabled = true,
                         torch::ScalarType dtype = torch::kHalf);
  ~AutocastGuard();
  AutocastGuard(const AutocastGuard&) = delete;
  AutocastGuard& operator=(const AutocastGuard&) = delete;

 private:
  torch::DeviceType device_type_;
  bool previous_enabled_;
  torch::ScalarType previous_dtype_;
  bool previous_cache_enabled_;
};

// Loss scaling for half-precision training, for use with the fused
// optimizers in optim.h (they unscale the gradients and skip the step on a
// non-finite gradient inside their own kernel).
//
//   scaler.scale(loss).backward();
//   optimizer.step(&scaler);
//   scaler.update();
class GradScaler {
 public:
  explicit GradScaler(const torch::Device& device, bool enabled = true,
                      double init_scale = 65536.0, double growth_factor = 2.0,
                      double backoff_factor = 0.5, std::int64_t growth_interval = 2000);

  [[nodiscard]] bool enabled() const noexcept { return enabled_; }

  // loss * scale (the loss itself when disabled).
  [[nodiscard]] torch::Tensor scale(const torch::Tensor& loss) const;

  // Records whether any gradient holds an inf/NaN and returns that flag (a
  // float32 scalar on the device, 0 or 1). Gradients are left scaled. Called
  // by the optimizer, once per step.
  const torch::Tensor& check_non_finite(const std::vector<torch::Tensor>& gradients);

  // The current scale, a float32 scalar on the device.
  [[nodiscard]] const torch::Tensor& scale_tensor() const noexcept { return scale_; }

  // Grows the scale after `growth_interval` clean steps in a row, shrinks it
  // after a step that saw a non-finite gradient.
  void update();

  // Reads the scale back to the host (waits for the device).
  [[nodiscard]] double scale_value() const;
  // Clean steps since the scale last changed (waits for the device).
  [[nodiscard]] std::int64_t growth_tracker_value() const;
  // Puts back a saved scale and step count. Nothing happens when disabled.
  void restore(double scale, std::int64_t growth_tracker);

 private:
  bool enabled_;
  double growth_factor_;
  double backoff_factor_;
  std::int64_t growth_interval_;
  torch::Tensor scale_;
  torch::Tensor growth_tracker_;
  torch::Tensor found_inf_;
  torch::Tensor unit_inverse_scale_;
  bool checked_ = false;
};

}  // namespace mic::engine
