#include "engine/optim.h"

#include "engine/amp.h"

#include <optional>
#include <stdexcept>
#include <utility>

namespace mic::engine {

FusedAdamW::FusedAdamW(AdamWOptions options) : options_(options) {}

FusedAdamW::FusedAdamW(std::vector<torch::Tensor> params, AdamWOptions options)
    : options_(options) {
  add_group(std::move(params), options_.lr, options_.weight_decay);
}

std::size_t FusedAdamW::add_group(std::vector<torch::Tensor> params, double lr,
                                  double weight_decay) {
  Group group;
  group.lr = lr;
  group.weight_decay = weight_decay;
  group.params = std::move(params);
  group.exp_avgs.reserve(group.params.size());
  group.exp_avg_sqs.reserve(group.params.size());
  group.steps.reserve(group.params.size());
  for (const auto& p : group.params) {
    if (!p.is_floating_point()) {
      throw std::invalid_argument("FusedAdamW: parameters must be floating point");
    }
    if (p.device() != group.params.front().device()) {
      throw std::invalid_argument("FusedAdamW: a group's parameters must share one device");
    }
    // zeros_like keeps the parameter's memory format (channels_last weights
    // get channels_last moments). The step counter is a float32 scalar on the
    // device, as the kernel expects.
    group.exp_avgs.push_back(torch::zeros_like(p));
    group.exp_avg_sqs.push_back(torch::zeros_like(p));
    group.steps.push_back(
        torch::zeros({}, torch::TensorOptions().dtype(torch::kFloat32).device(p.device())));
  }
  groups_.push_back(std::move(group));
  return groups_.size() - 1;
}

void FusedAdamW::set_lr(double lr) {
  for (auto& group : groups_) {
    group.lr = lr;
  }
}

void FusedAdamW::zero_grad() {
  for (auto& group : groups_) {
    for (auto& p : group.params) {
      p.mutable_grad().reset();
    }
  }
}

void FusedAdamW::step(GradScaler* scaler) {
  torch::NoGradGuard no_grad;

  std::optional<torch::Tensor> grad_scale;
  std::optional<torch::Tensor> found_inf;
  if (scaler != nullptr && scaler->enabled()) {
    all_grads_.clear();
    for (const auto& group : groups_) {
      for (const auto& p : group.params) {
        if (p.grad().defined()) {
          all_grads_.push_back(p.grad());
        }
      }
    }
    found_inf = scaler->check_non_finite(all_grads_);
    grad_scale = scaler->scale_tensor();
    all_grads_.clear();
  }

  for (auto& group : groups_) {
    params_.clear();
    grads_.clear();
    exp_avgs_.clear();
    exp_avg_sqs_.clear();
    steps_.clear();
    for (std::size_t i = 0; i < group.params.size(); ++i) {
      const torch::Tensor& grad = group.params[i].grad();
      if (!grad.defined()) {
        continue;
      }
      params_.push_back(group.params[i]);
      grads_.push_back(grad);
      exp_avgs_.push_back(group.exp_avgs[i]);
      exp_avg_sqs_.push_back(group.exp_avg_sqs[i]);
      steps_.push_back(group.steps[i]);
    }
    if (params_.empty()) {
      continue;
    }

    at::_foreach_add_(steps_, 1);
    at::_fused_adamw_(params_, grads_, exp_avgs_, exp_avg_sqs_, at::TensorList{}, steps_, group.lr,
                      options_.beta1, options_.beta2, group.weight_decay, options_.eps,
                      /*amsgrad=*/false, /*maximize=*/false, grad_scale, found_inf);
    if (found_inf.has_value()) {
      // A skipped step must not advance the bias-correction counter:
      // found_inf is 1 exactly when the kernel left the weights alone.
      at::_foreach_sub_(steps_, std::vector<torch::Tensor>(steps_.size(), *found_inf));
    }
  }
  // Do not keep the gradients alive past the step.
  params_.clear();
  grads_.clear();
  exp_avgs_.clear();
  exp_avg_sqs_.clear();
  steps_.clear();
}

std::vector<OptimizerSlot> FusedAdamW::slots() {
  std::vector<OptimizerSlot> slots;
  std::size_t parameter = 0;
  for (Group& group : groups_) {
    for (std::size_t i = 0; i < group.params.size(); ++i, ++parameter) {
      slots.push_back({parameter, "exp_avg", group.exp_avgs[i]});
      slots.push_back({parameter, "exp_avg_sq", group.exp_avg_sqs[i]});
      slots.push_back({parameter, "step", group.steps[i]});
    }
  }
  return slots;
}

// ---- FusedSgd -----------------------------------------------------------------

FusedSgd::FusedSgd(std::vector<torch::Tensor> params, SgdOptions options)
    : options_(options), params_(std::move(params)) {
  if (!(options_.momentum >= 0.0 && options_.momentum < 1.0)) {
    throw std::invalid_argument("FusedSgd: momentum must be in [0, 1)");
  }
  for (const auto& p : params_) {
    if (!p.is_floating_point()) {
      throw std::invalid_argument("FusedSgd: parameters must be floating point");
    }
    if (p.device() != params_.front().device()) {
      throw std::invalid_argument("FusedSgd: the parameters must share one device");
    }
    if (options_.momentum > 0.0) {
      buffers_.push_back(torch::zeros_like(p));
    }
  }
}

void FusedSgd::zero_grad() {
  for (auto& p : params_) {
    p.mutable_grad().reset();
  }
}

void FusedSgd::step(GradScaler* scaler) {
  torch::NoGradGuard no_grad;
  const bool momentum = options_.momentum > 0.0;

  step_params_.clear();
  step_grads_.clear();
  step_buffers_.clear();
  for (std::size_t i = 0; i < params_.size(); ++i) {
    const torch::Tensor& grad = params_[i].grad();
    if (!grad.defined()) {
      continue;
    }
    step_params_.push_back(params_[i]);
    step_grads_.push_back(grad);
    if (momentum) {
      step_buffers_.push_back(buffers_[i]);
    }
  }

  std::optional<torch::Tensor> grad_scale;
  std::optional<torch::Tensor> found_inf;
  if (scaler != nullptr && scaler->enabled()) {
    found_inf = scaler->check_non_finite(step_grads_);
    grad_scale = scaler->scale_tensor();
  }
  if (!step_params_.empty()) {
    at::_fused_sgd_(step_params_, step_grads_, step_buffers_, options_.weight_decay,
                    options_.momentum, options_.lr, /*dampening=*/0.0, /*nesterov=*/momentum,
                    /*maximize=*/false, /*is_first_step=*/false, grad_scale, found_inf);
  }
  step_params_.clear();
  step_grads_.clear();
  step_buffers_.clear();
}

std::vector<OptimizerSlot> FusedSgd::slots() {
  std::vector<OptimizerSlot> slots;
  for (std::size_t i = 0; i < buffers_.size(); ++i) {
    slots.push_back({i, "momentum_buffer", buffers_[i]});
  }
  return slots;
}

}  // namespace mic::engine
