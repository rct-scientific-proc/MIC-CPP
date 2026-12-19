// PyTorch's own weight files, read here.
//
// torchvision publishes its ImageNet weights as state dicts saved with
// torch.save: a zip archive holding a pickle of the dictionary and one record
// per tensor. LibTorch reads that container, so `mic` takes such a file
// wherever it takes a .weights.h5, and starting from pretrained weights needs
// no other program. Nothing from LibTorch in this header.
#pragma once

#include "ckpt/checkpoint.h"

#include <string>

namespace mic::engine {

// Whether the file begins like something torch.save wrote: the zip container
// of PyTorch 1.6 and later, or the stream older versions wrote (recognised so
// that it can be refused by name). False for a file that cannot be opened.
bool is_torch_file(const std::string& path);

// The state dict of a ResNet-18, -34 or -50 in a file torch.save wrote, as
// the contents of a weights file: the tensors under their torchvision names,
// the network they belong to, the width of its final layer and its input
// channels.
//
// The dictionary may be the file's whole content (torchvision's files) or sit
// under the key "state_dict", "model_state_dict" or "model"; a "module."
// before every name (a network saved from DataParallel) is dropped. Floating
// point tensors come out as float32. BatchNorm's step counters, which
// torchvision's ResNet-18 and -34 files predate, are added as zeros.
//
// Throws ckpt::FormatError, naming the file, when it is not such a file. That
// every tensor has the shape the network wants is checked where the weights
// are put to use (Trainer::load_pretrained, check_fit).
ckpt::Checkpoint read_torch_weights(const std::string& path);

// What `--weights` names: a PyTorch state dict, or a .weights.h5 or .ckpt.h5
// file (ckpt::load).
ckpt::Checkpoint load_weights(const std::string& path);

// Builds the network the weights are for, on the CPU, and loads them into it.
// Throws ckpt::FormatError listing what does not fit.
void check_fit(const ckpt::Checkpoint& weights);

}  // namespace mic::engine
