// The networks the tests read: model cases trained by `mic train` itself,
// and weights files laid out the way torchvision publishes them.
//
// This part of the kit runs mic (in-process) and links LibTorch, so it is a
// library of its own. What the tests check these files against is still the
// kit's: each model case carries a self-test whose logits the kit's
// plain-loop network (net_file.h) worked out, so `mic ckptinfo --verify`
// compares mic's network with that arithmetic.
#pragma once

#include "kit/kit.h"

#include <cstdint>
#include <string>

namespace mic::kit {

// model_<name>.h5 and the run model_<name>/ for each case (its best
// checkpoint, the last one removed), model_unconverted/ (a run that holds
// only a PyTorch file), and model_cases.json, which lists them with what the
// kit read in each checkpoint.
std::string write_model_fixtures(const fs::path& out, std::uint64_t seed);

// random_resnet18.pth (a ResNet-18 as torchvision initialises it, saved by
// LibTorch's torch.save without BatchNorm's step counters, as torchvision's
// own files are), random_resnet18.weights.h5 (the same tensors with the
// counters, and a self-test), and the small PyTorch files under
// tests/data/torch, copied.
std::string write_torch_fixtures(const fs::path& out, std::uint64_t seed);

}  // namespace mic::kit
