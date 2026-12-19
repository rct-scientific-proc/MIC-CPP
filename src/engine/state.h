// Between a checkpoint's tensors and a network's parameters and buffers.
#pragma once

#include "ckpt/checkpoint.h"
#include "engine/resnet.h"

#include <torch/torch.h>

#include <vector>

namespace mic::engine {

// Copies the tensors into the module, by name. Every parameter and buffer of
// the module must be in the list with the same shape and element type, and the
// list must hold nothing else: a file that fits the network only partly is
// refused. Throws ckpt::FormatError listing what does not match.
void load_state(torch::nn::Module& module, const std::vector<ckpt::Array>& arrays);

// The module's parameters, then its buffers, each under its dotted name.
std::vector<ckpt::Array> export_state(const torch::nn::Module& module);

// The network a checkpoint or weights file describes, with its weights
// loaded, on the device, in evaluation mode.
ResNet build_network(const ckpt::Checkpoint& checkpoint, const torch::Device& device);

// Whether forward-only passes on this device should run channels-last, the
// network's weights and its input both. True on CUDA: with cuDNN on an RTX
// 4070, ResNet-18/34/50 forward passes are 10 to 40 % faster that way in
// mixed precision and up to 20 % in full precision. Training is the opposite
// (its backward pass is several times slower channels-last on torch 2.15) and
// stays NCHW. False on the CPU, where the layout is left as PyTorch has it.
bool inference_channels_last(const torch::Device& device);

// "auto" (CUDA when there is a usable device), "cuda" or "cpu". Throws
// std::runtime_error when CUDA is asked for and not there.
torch::Device resolve_device(const std::string& name);

// cuDNN's choice of algorithm (torch.backends.cudnn.benchmark), for the life
// of the object when `on`. The first time a convolution meets a shape under
// it, cuDNN times its algorithms and keeps the fastest for that shape;
// without it cuDNN goes by rule of thumb. The timing takes seconds a shape
// (1.7 s for ResNet-18's training step, 3.3 s for ResNet-50's, on an RTX
// 4070) and saves at best 3 to 6 % of a step, so it pays only for a shape
// met thousands of times: the full training batches of a long run. The
// setting is the process's; nothing happens without CUDA.
class CudnnAutotune {
 public:
  explicit CudnnAutotune(bool on);
  ~CudnnAutotune();
  CudnnAutotune(const CudnnAutotune&) = delete;
  CudnnAutotune& operator=(const CudnnAutotune&) = delete;

 private:
  bool on_;
};

}  // namespace mic::engine
