// AdamW and SGD on PyTorch's fused kernels.
//
// torch::optim's optimizers walk the parameters one at a time with several
// small ops each; Python's torch.optim.AdamW(fused=True) updates all of them
// in one kernel call. Those kernels (at::_fused_adamw_, at::_fused_sgd_) are
// in LibTorch too, just not behind an optimizer class - these are those
// classes. They also take the GradScaler's scale and non-finite flag, so
// mixed-precision steps need no host round trip.
#pragma once

#include <torch/torch.h>

#include <cstddef>
#include <string>
#include <vector>

namespace mic::engine {

class GradScaler;

// One tensor of an optimizer's state: which parameter it belongs to (its
// index in the list the optimizer was built from) and what it is.
struct OptimizerSlot {
  std::size_t parameter = 0;
  std::string field;  // "exp_avg", "exp_avg_sq", "step", "momentum_buffer"
  torch::Tensor tensor;
};

class Optimizer {
 public:
  virtual ~Optimizer() = default;

  virtual void set_lr(double lr) = 0;
  // Drops every gradient (Python's zero_grad(set_to_none=True)).
  virtual void zero_grad() = 0;
  // One update. Parameters without a gradient are skipped. With an enabled
  // scaler the gradients are expected to be scaled: the kernel unscales them
  // and leaves the weights untouched if any gradient is non-finite.
  virtual void step(GradScaler* scaler = nullptr) = 0;
  // The state a resumed run needs, as the tensors themselves: writing to them
  // restores it.
  [[nodiscard]] virtual std::vector<OptimizerSlot> slots() = 0;
};

struct AdamWOptions {
  double lr = 1e-3;
  double beta1 = 0.9;
  double beta2 = 0.999;
  double eps = 1e-8;
  double weight_decay = 1e-2;
};

class FusedAdamW final : public Optimizer {
 public:
  // A set of parameters sharing a learning rate and weight decay.
  struct Group {
    std::vector<torch::Tensor> params;
    double lr = 0.0;
    double weight_decay = 0.0;
    // Per-parameter state, aligned with params.
    std::vector<torch::Tensor> exp_avgs;
    std::vector<torch::Tensor> exp_avg_sqs;
    std::vector<torch::Tensor> steps;
  };

  explicit FusedAdamW(AdamWOptions options = {});
  // One group holding `params`, at the options' lr and weight decay.
  FusedAdamW(std::vector<torch::Tensor> params, AdamWOptions options = {});

  // All of a group's parameters must be on one device. Returns its index.
  std::size_t add_group(std::vector<torch::Tensor> params, double lr, double weight_decay);

  [[nodiscard]] std::size_t group_count() const noexcept { return groups_.size(); }
  [[nodiscard]] Group& group(std::size_t index) { return groups_.at(index); }
  void set_lr(double lr) override;  // every group

  void zero_grad() override;
  void step(GradScaler* scaler = nullptr) override;
  // Parameter indices count through the groups in the order they were added.
  [[nodiscard]] std::vector<OptimizerSlot> slots() override;

 private:
  AdamWOptions options_;
  std::vector<Group> groups_;
  // Scratch lists reused across steps.
  std::vector<torch::Tensor> params_, grads_, exp_avgs_, exp_avg_sqs_, steps_, all_grads_;
};

struct SgdOptions {
  double lr = 1e-2;
  double momentum = 0.9;  // Nesterov's form when above zero
  double weight_decay = 0.0;
};

// SGD with (Nesterov) momentum and weight decay added to the gradient, as
// torch.optim.SGD(momentum=m, nesterov=m > 0, weight_decay=w).
class FusedSgd final : public Optimizer {
 public:
  FusedSgd(std::vector<torch::Tensor> params, SgdOptions options = {});

  void set_lr(double lr) override { options_.lr = lr; }
  void zero_grad() override;
  void step(GradScaler* scaler = nullptr) override;
  [[nodiscard]] std::vector<OptimizerSlot> slots() override;

 private:
  SgdOptions options_;
  std::vector<torch::Tensor> params_;
  // Zero until a parameter's first step: with no dampening, a first step from
  // a zero buffer leaves the gradient in it, which is what PyTorch starts
  // from.
  std::vector<torch::Tensor> buffers_;
  std::vector<torch::Tensor> step_params_, step_grads_, step_buffers_;
};

}  // namespace mic::engine
