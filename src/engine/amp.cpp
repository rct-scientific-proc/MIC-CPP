#include "engine/amp.h"

#include <ATen/autocast_mode.h>

#include <stdexcept>

namespace mic::engine {

// ---- AutocastGuard ------------------------------------------------------------
// Same sequence as torch.autocast.__enter__ / __exit__.

AutocastGuard::AutocastGuard(torch::DeviceType device_type, bool enabled, torch::ScalarType dtype)
    : device_type_(device_type),
      previous_enabled_(at::autocast::is_autocast_enabled(device_type)),
      previous_dtype_(at::autocast::get_autocast_dtype(device_type)),
      previous_cache_enabled_(at::autocast::is_autocast_cache_enabled()) {
  at::autocast::set_autocast_enabled(device_type_, enabled);
  if (enabled) {
    at::autocast::set_autocast_dtype(device_type_, dtype);
  }
  at::autocast::increment_nesting();
  at::autocast::set_autocast_cache_enabled(true);
}

AutocastGuard::~AutocastGuard() {
  if (at::autocast::decrement_nesting() == 0) {
    at::autocast::clear_cache();
  }
  at::autocast::set_autocast_enabled(device_type_, previous_enabled_);
  at::autocast::set_autocast_dtype(device_type_, previous_dtype_);
  at::autocast::set_autocast_cache_enabled(previous_cache_enabled_);
}

// ---- GradScaler ---------------------------------------------------------------
// Same state and kernels as torch.amp.GradScaler.

GradScaler::GradScaler(const torch::Device& device, bool enabled, double init_scale,
                       double growth_factor, double backoff_factor,
                       std::int64_t growth_interval)
    : enabled_(enabled),
      growth_factor_(growth_factor),
      backoff_factor_(backoff_factor),
      growth_interval_(growth_interval) {
  if (!enabled_) {
    return;
  }
  const auto float_options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
  scale_ = torch::full({}, init_scale, float_options);
  growth_tracker_ = torch::full({}, 0, torch::TensorOptions().dtype(torch::kInt32).device(device));
  found_inf_ = torch::full({}, 0.0, float_options);
  unit_inverse_scale_ = torch::full({}, 1.0, float_options);
}

torch::Tensor GradScaler::scale(const torch::Tensor& loss) const {
  return enabled_ ? loss * scale_ : loss;
}

const torch::Tensor& GradScaler::check_non_finite(const std::vector<torch::Tensor>& gradients) {
  if (!enabled_) {
    throw std::logic_error("GradScaler::check_non_finite called on a disabled scaler");
  }
  torch::NoGradGuard no_grad;
  found_inf_.zero_();
  // inv_scale = 1: only the check runs here; the fused optimizer kernel does
  // the unscaling.
  at::_amp_foreach_non_finite_check_and_unscale_(gradients, found_inf_, unit_inverse_scale_);
  checked_ = true;
  return found_inf_;
}

void GradScaler::update() {
  if (!enabled_) {
    return;
  }
  if (!checked_) {
    throw std::logic_error("GradScaler::update called before an optimizer step");
  }
  torch::NoGradGuard no_grad;
  at::_amp_update_scale_(scale_, growth_tracker_, found_inf_, growth_factor_, backoff_factor_,
                         growth_interval_);
  checked_ = false;
}

double GradScaler::scale_value() const {
  return enabled_ ? scale_.item<double>() : 1.0;
}

std::int64_t GradScaler::growth_tracker_value() const {
  return enabled_ ? growth_tracker_.item<std::int64_t>() : 0;
}

void GradScaler::restore(double scale, std::int64_t growth_tracker) {
  if (!enabled_) {
    return;
  }
  if (!(scale > 0.0) || growth_tracker < 0) {
    throw std::invalid_argument("GradScaler::restore: the saved scale is not usable");
  }
  torch::NoGradGuard no_grad;
  scale_.fill_(scale);
  growth_tracker_.fill_(growth_tracker);
}

}  // namespace mic::engine
