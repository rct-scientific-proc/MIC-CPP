// Synthetic training benchmark - the engine's public face for `mic bench` and
// `mic info`. This header deliberately includes nothing from LibTorch, so the
// CLI layer compiles without its headers.
#pragma once

#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>
#include <vector>

namespace mic::engine {

// Names accepted for BenchOptions::arch.
const std::vector<std::string>& bench_archs();

// One line per fact: LibTorch version, CUDA / cuDNN availability, threads.
std::string runtime_info();

struct BenchOptions {
  std::string arch = "resnet18";
  std::string device = "cuda";  // "cuda" or "cpu"
  // "fixed": one random batch, reused - pure step time, nothing to learn but
  //          the batch itself.
  // "prototypes": a fresh batch every step from a learnable synthetic task
  //          (one random pattern per class plus noise), scored afterwards on
  //          unseen batches - shows the optimizer path actually trains.
  std::string task = "fixed";
  int size = 224;     // square input, pixels
  int batch = 64;
  int channels = 3;
  int classes = 5;
  int warmup = 10;    // untimed steps first
  int steps = 30;     // timed steps
  bool amp = true;            // autocast + gradient scaling (CUDA only)
  // NHWC weights and input. Off by default: with LibTorch 2.15.0+cu132 on an
  // RTX 4070 it measured 4-6x slower than NCHW at 224 px. Re-measure before
  // turning it on anywhere.
  bool channels_last = false;
  double lr = 3e-4;
  double weight_decay = 1e-2;
  std::uint64_t seed = 0;
};

struct BenchResult {
  double ms_per_step = 0.0;
  double samples_per_second = 0.0;
  double first_loss = 0.0;  // mean of the first few steps (warmup included)
  double last_loss = 0.0;   // mean of the last few steps
  double final_scale = 1.0; // gradient scaler's scale at the end
  std::optional<double> holdout_accuracy;  // "prototypes" task only
};

// Runs the benchmark, writing a short report to `log`. Throws std::exception
// subclasses on bad options or a missing device.
BenchResult run_bench(const BenchOptions& options, std::ostream& log);

}  // namespace mic::engine
