// Running a checkpoint's network over rows of a dataset file - the engine's
// public face for `mic evaluate` and `mic ckptinfo`. Nothing from LibTorch in
// this header.
#pragma once

#include "ckpt/checkpoint.h"
#include "data/snippet_file.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace mic::engine {

struct PredictOptions {
  std::string device = "auto";  // "auto" (CUDA when there is one), "cuda", "cpu"
  // Run the network in mixed precision (CUDA only). The probabilities are
  // still formed from float32 logits. Off by default: full precision is what
  // evaluate.py scores with.
  bool amp = false;
  std::size_t batch_size = 64;
  int threads = 4;  // reader threads; 0 reads on the calling thread
};

struct PredictStats {
  std::string device;  // "cuda" or "cpu": where it ran
  bool amp = false;
  std::size_t images = 0;
  // Reading, preprocessing and the network, first batch included; building
  // the network and loading its weights are not in it.
  double seconds = 0.0;
  double images_per_second = 0.0;
};

// Softmax probabilities for the given file rows, in the order given:
// rows.size() x classes float32, row-major. Throws ckpt::FormatError when the
// checkpoint does not fit the file (class list, channel count) or its weights
// do not fit its architecture.
std::vector<float> predict(const ckpt::Checkpoint& checkpoint, const data::SnippetFile& file,
                           std::span<const std::int64_t> rows, const PredictOptions& options,
                           PredictStats* stats = nullptr);

struct SelfTestResult {
  std::string device;
  std::size_t samples = 0;
  std::size_t outputs = 0;
  double max_abs_error = 0.0;  // largest |logit here - logit in the file|
  double max_abs_logit = 0.0;  // largest |logit in the file|, for scale
  double tolerance = 0.0;
  bool passed = false;
};

// Runs the input stored in the checkpoint's /selftest through the rebuilt
// network, in full precision, and compares with the logits stored beside it.
// Throws std::invalid_argument when the file carries no self-test.
SelfTestResult run_selftest(const ckpt::Checkpoint& checkpoint, const std::string& device);

}  // namespace mic::engine
