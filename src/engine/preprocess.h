// From the bytes a dataset file stores to the tensor the network takes.
//
// The work happens on the device: the stored bytes are what crosses to the
// GPU (a quarter of the float32 size for uint8 files), and scaling, resizing
// and normalising run there. The steps are dataset.py's, in its order:
//
//   uint8 / 255, uint16 / 65535, float16 widened, float32 as it is
//   one channel repeated to three
//   bilinear resize with antialiasing to the model's input size, left out
//       when the stored size already matches
//   optionally (x - mean) / std with ImageNet's statistics
//
// One difference from the Python pipeline: it resizes uint8 images as uint8,
// rounding to whole grey levels, where this resizes them as float. When a
// resize runs on a uint8 file a pixel differs by up to about one grey level
// (0.004); every other case agrees with it to rounding error. The steps above
// are what tests/engine_test.cpp holds this file to, against the plain-loop
// resize of tests/kit/oracle_resize.h.
#pragma once

#include "data/snippet_file.h"

#include <torch/torch.h>

#include <cstdint>

namespace mic::engine {

struct PreprocessSpec {
  data::ImageFormat stored;    // what the file holds
  std::int64_t height = 224;   // what the network takes
  std::int64_t width = 224;
  bool imagenet_norm = false;
  // The memory layout of the batch handed over. False: PyTorch's standard
  // NCHW, which training needs (cuDNN's channels-last backward pass is
  // several times slower on torch 2.15). True: channels-last, the layout the
  // stored bytes already have and the one cuDNN runs forward-only passes
  // fastest in (see inference_channels_last in engine/state.h). The values
  // are the same either way.
  bool channels_last = false;
};

class Preprocessor {
 public:
  // Throws std::invalid_argument when ImageNet normalisation is asked for on
  // a model input that does not have three channels.
  Preprocessor(const PreprocessSpec& spec, const torch::Device& device);

  // The element type of a batch as stored, and so of the tensor to hand to
  // operator().
  [[nodiscard]] torch::ScalarType stored_type() const noexcept { return stored_type_; }
  // Channels of the tensor operator() returns.
  [[nodiscard]] std::int64_t channels() const noexcept { return channels_; }

  // stored: (count, H, W, C) of stored_type(), on the host (page-locked or
  // not). Returns float32 (count, channels, height, width) on the device, in
  // the memory layout the spec asks for. The copy to the device has finished
  // when this returns, so the host memory may be reused.
  [[nodiscard]] torch::Tensor operator()(const torch::Tensor& stored) const;

 private:
  PreprocessSpec spec_;
  torch::Device device_;
  torch::ScalarType stored_type_;
  std::int64_t channels_;
  bool resize_;
  torch::Tensor mean_;  // (1, 3, 1, 1) on the device, when normalising
  torch::Tensor std_;
};

}  // namespace mic::engine
