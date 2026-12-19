// ResNet-18/34/50, and a tiny one.
//
// LibTorch ships no model zoo, so the networks are defined here. Module and
// parameter names follow torchvision's (conv1, bn1, layer1.0.conv1,
// layer1.0.downsample.0, fc, ...) so a torchvision state dict maps onto these
// modules key for key - that is how the pretrained ImageNet weights get in.
//
// `tiny` is ResNet-18's shape cut down: one block per stage, an eighth of
// the channels (8, 16, 32, 64), about 80 thousand parameters against 11.7
// million. No pretrained weights exist for it. It is there for the tests and
// for trying a dataset or a pipeline end to end in seconds.
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace mic::engine {

enum class Arch { resnet18, resnet34, resnet50, tiny };

// Throws std::invalid_argument for a name that is not one of arch_names().
Arch parse_arch(std::string_view name);
std::string_view arch_name(Arch arch);
const std::vector<std::string>& arch_names();

// Two 3x3 convolutions (ResNet-18/34).
struct BasicBlockImpl : torch::nn::Module {
  static constexpr std::int64_t expansion = 1;

  BasicBlockImpl(std::int64_t inplanes, std::int64_t planes, std::int64_t stride,
                 torch::nn::Sequential downsample);
  torch::Tensor forward(torch::Tensor x);

  torch::nn::Conv2d conv1{nullptr}, conv2{nullptr};
  torch::nn::BatchNorm2d bn1{nullptr}, bn2{nullptr};
  torch::nn::Sequential downsample = nullptr;
};
TORCH_MODULE(BasicBlock);

// 1x1, 3x3, 1x1 (ResNet-50). The stride sits on the 3x3 convolution, as in
// torchvision ("ResNet v1.5").
struct BottleneckImpl : torch::nn::Module {
  static constexpr std::int64_t expansion = 4;

  BottleneckImpl(std::int64_t inplanes, std::int64_t planes, std::int64_t stride,
                 torch::nn::Sequential downsample);
  torch::Tensor forward(torch::Tensor x);

  torch::nn::Conv2d conv1{nullptr}, conv2{nullptr}, conv3{nullptr};
  torch::nn::BatchNorm2d bn1{nullptr}, bn2{nullptr}, bn3{nullptr};
  torch::nn::Sequential downsample = nullptr;
};
TORCH_MODULE(Bottleneck);

struct ResNetImpl : torch::nn::Module {
  ResNetImpl(Arch arch, std::int64_t num_classes, std::int64_t in_channels = 3);
  torch::Tensor forward(torch::Tensor x);
  // The last stage's map, before the pooling and the final layer: a 32nd of
  // the input's size, channels() wide. What a detector builds on.
  torch::Tensor features(torch::Tensor x);
  // The width of features(): 512 for ResNet-18/34, 2048 for -50, 64 for tiny.
  [[nodiscard]] std::int64_t channels() const;

  Arch arch;
  torch::nn::Conv2d conv1{nullptr};
  torch::nn::BatchNorm2d bn1{nullptr};
  torch::nn::Sequential layer1 = nullptr, layer2 = nullptr, layer3 = nullptr, layer4 = nullptr;
  torch::nn::Linear fc{nullptr};
};
TORCH_MODULE(ResNet);

// Moves every 4-D parameter to channels_last (NHWC) memory. LibTorch has no
// Module::to(memory_format), so this is the equivalent of Python's
// model.to(memory_format=torch.channels_last). Call it before the optimizer
// is built, and feed the model channels_last input.
void to_channels_last(torch::nn::Module& module);

}  // namespace mic::engine
