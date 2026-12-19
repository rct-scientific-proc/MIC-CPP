#include "engine/resnet.h"

#include <array>
#include <stdexcept>

namespace mic::engine {

namespace {

torch::nn::Conv2dOptions conv3x3(std::int64_t in, std::int64_t out, std::int64_t stride = 1) {
  return torch::nn::Conv2dOptions(in, out, 3).stride(stride).padding(1).bias(false);
}

torch::nn::Conv2dOptions conv1x1(std::int64_t in, std::int64_t out, std::int64_t stride = 1) {
  return torch::nn::Conv2dOptions(in, out, 1).stride(stride).bias(false);
}

// One residual stage: `blocks` blocks, the first carrying the stride and, when
// the shape changes, a 1x1 projection on the shortcut. `inplanes` is updated
// to the stage's output width.
template <class Block>
torch::nn::Sequential make_layer(std::int64_t& inplanes, std::int64_t planes, int blocks,
                                 std::int64_t stride) {
  const std::int64_t outplanes = planes * Block::ContainedType::expansion;
  torch::nn::Sequential downsample = nullptr;
  if (stride != 1 || inplanes != outplanes) {
    downsample = torch::nn::Sequential(torch::nn::Conv2d(conv1x1(inplanes, outplanes, stride)),
                                       torch::nn::BatchNorm2d(outplanes));
  }
  torch::nn::Sequential layer;
  layer->push_back(Block(inplanes, planes, stride, downsample));
  inplanes = outplanes;
  for (int i = 1; i < blocks; ++i) {
    layer->push_back(Block(inplanes, planes, 1, torch::nn::Sequential(nullptr)));
  }
  return layer;
}

std::array<int, 4> stage_depths(Arch arch) {
  switch (arch) {
    case Arch::resnet18:
      return {2, 2, 2, 2};
    case Arch::resnet34:
    case Arch::resnet50:
      return {3, 4, 6, 3};
    case Arch::tiny:
      return {1, 1, 1, 1};
  }
  throw std::invalid_argument("unknown architecture");
}

// The width of the stem and of the first stage; each later stage doubles it.
std::int64_t base_width(Arch arch) { return arch == Arch::tiny ? 8 : 64; }

}  // namespace

const std::vector<std::string>& arch_names() {
  static const std::vector<std::string> names{"resnet18", "resnet34", "resnet50", "tiny"};
  return names;
}

Arch parse_arch(std::string_view name) {
  if (name == "resnet18") {
    return Arch::resnet18;
  }
  if (name == "resnet34") {
    return Arch::resnet34;
  }
  if (name == "resnet50") {
    return Arch::resnet50;
  }
  if (name == "tiny") {
    return Arch::tiny;
  }
  throw std::invalid_argument("unknown architecture '" + std::string(name) +
                              "' (expected resnet18, resnet34, resnet50 or tiny)");
}

std::string_view arch_name(Arch arch) {
  switch (arch) {
    case Arch::resnet18:
      return "resnet18";
    case Arch::resnet34:
      return "resnet34";
    case Arch::resnet50:
      return "resnet50";
    case Arch::tiny:
      return "tiny";
  }
  return "unknown";
}

// ---- BasicBlock ---------------------------------------------------------------

BasicBlockImpl::BasicBlockImpl(std::int64_t inplanes, std::int64_t planes, std::int64_t stride,
                               torch::nn::Sequential downsample_) {
  conv1 = register_module("conv1", torch::nn::Conv2d(conv3x3(inplanes, planes, stride)));
  bn1 = register_module("bn1", torch::nn::BatchNorm2d(planes));
  conv2 = register_module("conv2", torch::nn::Conv2d(conv3x3(planes, planes)));
  bn2 = register_module("bn2", torch::nn::BatchNorm2d(planes));
  if (!downsample_.is_empty()) {
    downsample = register_module("downsample", std::move(downsample_));
  }
}

torch::Tensor BasicBlockImpl::forward(torch::Tensor x) {
  torch::Tensor out = bn1(conv1(x)).relu_();
  out = bn2(conv2(out));
  out += downsample.is_empty() ? x : downsample->forward(x);
  return out.relu_();
}

// ---- Bottleneck ---------------------------------------------------------------

BottleneckImpl::BottleneckImpl(std::int64_t inplanes, std::int64_t planes, std::int64_t stride,
                               torch::nn::Sequential downsample_) {
  conv1 = register_module("conv1", torch::nn::Conv2d(conv1x1(inplanes, planes)));
  bn1 = register_module("bn1", torch::nn::BatchNorm2d(planes));
  conv2 = register_module("conv2", torch::nn::Conv2d(conv3x3(planes, planes, stride)));
  bn2 = register_module("bn2", torch::nn::BatchNorm2d(planes));
  conv3 = register_module("conv3", torch::nn::Conv2d(conv1x1(planes, planes * expansion)));
  bn3 = register_module("bn3", torch::nn::BatchNorm2d(planes * expansion));
  if (!downsample_.is_empty()) {
    downsample = register_module("downsample", std::move(downsample_));
  }
}

torch::Tensor BottleneckImpl::forward(torch::Tensor x) {
  torch::Tensor out = bn1(conv1(x)).relu_();
  out = bn2(conv2(out)).relu_();
  out = bn3(conv3(out));
  out += downsample.is_empty() ? x : downsample->forward(x);
  return out.relu_();
}

// ---- ResNet -------------------------------------------------------------------

ResNetImpl::ResNetImpl(Arch arch_, std::int64_t num_classes, std::int64_t in_channels)
    : arch(arch_) {
  const std::array<int, 4> depths = stage_depths(arch);
  const bool bottleneck = arch == Arch::resnet50;
  const std::int64_t width = base_width(arch);
  std::int64_t inplanes = width;

  conv1 = register_module(
      "conv1",
      torch::nn::Conv2d(
          torch::nn::Conv2dOptions(in_channels, width, 7).stride(2).padding(3).bias(false)));
  bn1 = register_module("bn1", torch::nn::BatchNorm2d(width));

  const auto stage = [&](std::int64_t planes, int blocks, std::int64_t stride) {
    return bottleneck ? make_layer<Bottleneck>(inplanes, planes, blocks, stride)
                      : make_layer<BasicBlock>(inplanes, planes, blocks, stride);
  };
  layer1 = register_module("layer1", stage(width, depths[0], 1));
  layer2 = register_module("layer2", stage(width * 2, depths[1], 2));
  layer3 = register_module("layer3", stage(width * 4, depths[2], 2));
  layer4 = register_module("layer4", stage(width * 8, depths[3], 2));
  fc = register_module("fc", torch::nn::Linear(inplanes, num_classes));

  // torchvision's initialisation: He-normal (fan_out) convolutions. BatchNorm
  // already starts at weight 1 / bias 0, and Linear keeps its default.
  for (const auto& module : modules(/*include_self=*/false)) {
    if (auto* conv = module->as<torch::nn::Conv2d>()) {
      torch::nn::init::kaiming_normal_(conv->weight, 0.0, torch::kFanOut, torch::kReLU);
    }
  }
}

torch::Tensor ResNetImpl::features(torch::Tensor x) {
  x = bn1(conv1(x)).relu_();
  x = torch::max_pool2d(x, 3, 2, 1);
  x = layer1->forward(x);
  x = layer2->forward(x);
  x = layer3->forward(x);
  return layer4->forward(x);
}

std::int64_t ResNetImpl::channels() const {
  return base_width(arch) * 8 * (arch == Arch::resnet50 ? 4 : 1);
}

torch::Tensor ResNetImpl::forward(torch::Tensor x) {
  x = features(std::move(x));
  x = torch::adaptive_avg_pool2d(x, {1, 1});
  x = torch::flatten(x, 1);
  return fc(x);
}

void to_channels_last(torch::nn::Module& module) {
  torch::NoGradGuard no_grad;
  for (auto& parameter : module.parameters()) {
    if (parameter.dim() == 4) {
      parameter.set_data(parameter.contiguous(torch::MemoryFormat::ChannelsLast));
    }
  }
}

}  // namespace mic::engine
