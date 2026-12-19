// mic's checkpoint and weights files (src/ckpt/checkpoint.h describes the
// layout), read and written here with plain HDF5 calls - none of mic's
// checkpoint code - and the networks they hold run in plain loops.
#pragma once

#include "kit/kit.h"

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace mic::kit {

// A tensor in double precision: float32 values are exact in a double.
struct Tensor {
  std::vector<std::int64_t> shape;
  std::vector<double> values;
  bool integer = false;  // int64 in the file (BatchNorm's num_batches_tracked)

  [[nodiscard]] std::int64_t elements() const;
};

struct NetFile {
  std::string format;  // "checkpoint" or "weights"
  Json meta;
  std::map<std::string, Tensor> model;
};

NetFile read_net_file(const fs::path& path);

// A weights file: /meta {arch, outputs, in_channels, ...extra}, the tensors
// in the order given, and a self-test.
void write_weights_file(const fs::path& path, const Json& meta,
                        const std::vector<std::pair<std::string, Tensor>>& model,
                        const Tensor& selftest_input, const Tensor& selftest_logits);

// Puts /selftest/input and /selftest/logits into an existing file, in place
// of any that are there.
void write_selftest(const fs::path& path, const Tensor& input, const Tensor& logits);

// ---- the networks, in plain loops ------------------------------------------------------
// The logits, (N, outputs), of the network a file holds for a model input of
// (N, C, H, W): ResNet-18/34/50 and tiny as torchvision defines them (tiny:
// one basic block per stage, widths 8 to 64), BatchNorm in evaluation mode
// (eps 1e-5), in double precision.
Tensor forward(const NetFile& net, const Tensor& input);

// A network as torchvision initialises it: He-normal (fan out) convolutions,
// BatchNorm at weight 1, bias 0, mean 0, variance 1 and no steps, the final
// layer uniform in +-1/sqrt(fan in). Tensors in state-dict order, rounded to
// float32; the step counters are left out when `counters` is false, as in
// torchvision's own ResNet-18 and -34 files.
std::vector<std::pair<std::string, Tensor>> initial_resnet(const std::string& arch,
                                                           std::int64_t outputs,
                                                           std::int64_t in_channels,
                                                           bool counters, Random& rng);

}  // namespace mic::kit
