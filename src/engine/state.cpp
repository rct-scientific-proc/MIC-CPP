#include "engine/state.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace mic::engine {

namespace {

std::string shape_text(const std::vector<std::int64_t>& shape) {
  std::string out = "(";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    out += std::to_string(shape[i]);
    out += i + 1 < shape.size() ? ", " : (shape.size() == 1 ? "," : "");
  }
  return out + ")";
}

// Appends "what: a, b, c" (at most a handful of names) to a message.
void list_names(std::string& message, const char* what, const std::vector<std::string>& names) {
  if (names.empty()) {
    return;
  }
  message += std::format("{}{} {}: ", message.empty() ? "" : "; ", names.size(), what);
  const std::size_t shown = std::min<std::size_t>(names.size(), 4);
  for (std::size_t i = 0; i < shown; ++i) {
    message += (i == 0 ? "" : ", ") + names[i];
  }
  if (names.size() > shown) {
    message += ", ...";
  }
}

// Every parameter and buffer of the module, under its dotted name.
std::vector<std::pair<std::string, torch::Tensor>> named_state(const torch::nn::Module& module) {
  std::vector<std::pair<std::string, torch::Tensor>> state;
  for (const auto& item : module.named_parameters()) {
    state.emplace_back(item.key(), item.value());
  }
  for (const auto& item : module.named_buffers()) {
    state.emplace_back(item.key(), item.value());
  }
  return state;
}

}  // namespace

void load_state(torch::nn::Module& module, const std::vector<ckpt::Array>& arrays) {
  std::map<std::string, const ckpt::Array*> by_name;
  for (const ckpt::Array& array : arrays) {
    by_name[array.name] = &array;
  }

  std::vector<std::string> missing;
  std::vector<std::string> mismatched;
  const torch::NoGradGuard no_grad;
  for (auto& [name, tensor] : named_state(module)) {
    const auto found = by_name.find(name);
    if (found == by_name.end()) {
      missing.push_back(name);
      continue;
    }
    const ckpt::Array& array = *found->second;
    by_name.erase(found);

    const std::vector<std::int64_t> shape(tensor.sizes().begin(), tensor.sizes().end());
    const bool floats = tensor.is_floating_point();
    if (array.shape != shape || (array.type == ckpt::ElementType::float32) != floats) {
      mismatched.push_back(std::format(
          "{} is {} {} in the file, {} {} in the network", name,
          array.type == ckpt::ElementType::float32 ? "float32" : "int64", shape_text(array.shape),
          floats ? "float32" : "int64", shape_text(shape)));
      continue;
    }
    // from_blob wraps the checkpoint's bytes without owning them; copy_
    // converts to the tensor's own type and moves to its device.
    const torch::Tensor source =
        torch::from_blob(const_cast<std::byte*>(array.data.data()), shape,
                         floats ? torch::kFloat32 : torch::kInt64);
    tensor.copy_(source);
  }

  std::vector<std::string> unexpected;
  for (const auto& entry : by_name) {
    unexpected.push_back(entry.first);
  }
  if (missing.empty() && mismatched.empty() && unexpected.empty()) {
    return;
  }
  std::string message;
  list_names(message, "missing from the file", missing);
  list_names(message, "in the file but not in the network", unexpected);
  list_names(message, "with another shape", mismatched);
  throw ckpt::FormatError("the weights do not fit the network: " + message);
}

std::vector<ckpt::Array> export_state(const torch::nn::Module& module) {
  std::vector<ckpt::Array> arrays;
  for (const auto& [name, tensor] : named_state(module)) {
    ckpt::Array array;
    array.name = name;
    array.shape.assign(tensor.sizes().begin(), tensor.sizes().end());
    array.type = tensor.is_floating_point() ? ckpt::ElementType::float32
                                            : ckpt::ElementType::int64;
    const torch::Tensor host =
        tensor.detach()
            .to(torch::kCPU, array.type == ckpt::ElementType::float32 ? torch::kFloat32
                                                                       : torch::kInt64)
            .contiguous();
    array.data.resize(static_cast<std::size_t>(host.numel()) * ckpt::element_bytes(array.type));
    if (!array.data.empty()) {
      std::memcpy(array.data.data(), host.data_ptr(), array.data.size());
    }
    arrays.push_back(std::move(array));
  }
  return arrays;
}

ResNet build_network(const ckpt::Checkpoint& checkpoint, const torch::Device& device) {
  const ckpt::Meta& meta = checkpoint.meta;
  Arch arch = Arch::resnet18;
  try {
    arch = parse_arch(meta.arch);
  } catch (const std::invalid_argument& error) {
    throw ckpt::FormatError(error.what());
  }
  if (meta.outputs < 1) {
    throw ckpt::FormatError("the checkpoint names no classes");
  }
  ResNet network(arch, meta.outputs, meta.in_channels);
  load_state(*network, checkpoint.model);
  network->to(device);
  network->eval();
  return network;
}

bool inference_channels_last(const torch::Device& device) { return device.is_cuda(); }

torch::Device resolve_device(const std::string& name) {
  if (name != "auto" && name != "cuda" && name != "cpu") {
    throw std::invalid_argument("device must be auto, cuda or cpu, got '" + name + "'");
  }
  if (name == "cpu") {
    return torch::Device(torch::kCPU);
  }
  if (torch::cuda::is_available()) {
    return torch::Device(torch::kCUDA);
  }
  if (name == "cuda") {
    throw std::runtime_error(
        "CUDA was requested but LibTorch reports no usable CUDA device (run `mic info`)");
  }
  return torch::Device(torch::kCPU);
}

CudnnAutotune::CudnnAutotune(bool on) : on_(on) {
  if (on_) {
    at::globalContext().setBenchmarkCuDNN(true);
  }
}

CudnnAutotune::~CudnnAutotune() {
  if (on_) {
    at::globalContext().setBenchmarkCuDNN(false);
  }
}

}  // namespace mic::engine
