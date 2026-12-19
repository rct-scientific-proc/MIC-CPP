#include "engine/focal.h"

#include <format>
#include <stdexcept>
#include <vector>

namespace mic::engine {

namespace {

torch::Tensor to_device(std::span<const double> values, const torch::Device& device) {
  std::vector<float> narrow(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    narrow[i] = static_cast<float>(values[i]);
  }
  return torch::tensor(narrow, torch::TensorOptions().dtype(torch::kFloat32)).to(device);
}

}  // namespace

FocalLoss::FocalLoss(std::int64_t classes, std::int64_t hard_negative, double gamma,
                     double hn_gamma, double hn_margin, const torch::Device& device)
    : classes_(classes), hard_negative_(hard_negative), hn_margin_(hn_margin) {
  if (classes < 2 || hard_negative < 0 || hard_negative >= classes) {
    throw std::invalid_argument("the focal loss needs at least two classes, one of them hard_negative");
  }
  if (!(hn_margin >= 0.0 && hn_margin < 1.0)) {
    throw std::invalid_argument(std::format("the margin must be in [0, 1), got {}", hn_margin));
  }
  if (!(gamma >= 0.0) || !(hn_gamma >= 0.0)) {
    throw std::invalid_argument("gamma must not be negative");
  }
  const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
  alpha_ = torch::ones({classes}, options);
  gamma_ = torch::full({classes}, gamma, options);
  gamma_[hard_negative] = hn_gamma;
  offset_ = torch::zeros({classes}, options);
}

void FocalLoss::set_alpha(std::span<const double> alpha) {
  if (static_cast<std::int64_t>(alpha.size()) != classes_) {
    throw std::invalid_argument("the focal loss needs one weight per class");
  }
  alpha_ = to_device(alpha, alpha_.device());
}

void FocalLoss::set_logit_offset(std::span<const double> offset) {
  if (offset.empty()) {
    offset_.zero_();
    has_offset_ = false;
    return;
  }
  if (static_cast<std::int64_t>(offset.size()) != classes_) {
    throw std::invalid_argument("the focal loss needs one logit offset per class");
  }
  offset_ = to_device(offset, offset_.device());
  has_offset_ = true;
}

torch::Tensor FocalLoss::operator()(const torch::Tensor& logits,
                                    const torch::Tensor& targets) const {
  const torch::Tensor log_p = torch::log_softmax(has_offset_ ? logits + offset_ : logits, 1);
  torch::Tensor log_p_y = log_p.gather(1, targets.unsqueeze(1)).squeeze(1);
  torch::Tensor p_y = log_p_y.exp();
  if (hn_margin_ > 0.0) {
    // The shifted probability is at least the margin, so its logarithm is
    // safe to take directly. The lower clamp does nothing for hard negatives;
    // it is there for the genuine samples, whose branch torch::where throws
    // away but still differentiates: a genuine p_y that underflowed to 0
    // would otherwise turn log(0) into a NaN gradient for the whole batch.
    const torch::Tensor is_hn = targets == hard_negative_;
    p_y = torch::where(is_hn, (p_y + hn_margin_).clamp_max(1.0), p_y);
    log_p_y = torch::where(is_hn, torch::log(p_y.clamp_min(hn_margin_)), log_p_y);
  }
  // (1 - p_y)^gamma has an infinite slope at 0 for a gamma below 1. The clamp
  // gives no gradient there, where the loss is zero anyway.
  const torch::Tensor focus = (1.0 - p_y).clamp_min(1e-8).pow(gamma_.index_select(0, targets));
  return -alpha_.index_select(0, targets) * focus * log_p_y;
}

}  // namespace mic::engine
