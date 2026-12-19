// Multiclass focal loss with a weight per class, optionally asymmetric for the
// hard-negative class.
//
//   loss = -alpha[y] * (1 - p_y)^gamma[y] * log(p_y)
//
// The hard_negative class has its own alpha (usually below 1, so the loss
// stays focused on recalling the genuine classes) and may have its own gamma
// and a probability margin m: a hard negative's p_y becomes min(p_y + m, 1)
// before the loss, so one the model already rejects with genuineness
// 1 - p_y <= m costs nothing and pulls on nothing (the asymmetric loss of
// Ridnik et al.). An offset may be added to the logits inside the loss only
// (logit adjustment, Menon et al.): the network's raw output then learns
// scores with the class mix taken out.
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <span>

namespace mic::engine {

class FocalLoss {
 public:
  // Throws std::invalid_argument for a margin outside [0, 1) or a negative
  // gamma.
  FocalLoss(std::int64_t classes, std::int64_t hard_negative, double gamma, double hn_gamma,
            double hn_margin, const torch::Device& device);

  // One weight per class.
  void set_alpha(std::span<const double> alpha);
  // One offset per class; empty for none.
  void set_logit_offset(std::span<const double> offset);

  // logits: (N, classes) float32. targets: (N) int64. Returns the N losses;
  // the caller reduces them.
  [[nodiscard]] torch::Tensor operator()(const torch::Tensor& logits,
                                         const torch::Tensor& targets) const;

 private:
  std::int64_t classes_;
  std::int64_t hard_negative_;
  double hn_margin_;
  torch::Tensor alpha_;
  torch::Tensor gamma_;
  torch::Tensor offset_;
  bool has_offset_ = false;
};

}  // namespace mic::engine
