// A checkpoint's network held on the device, scoring windows cut from whole
// images - the engine's public face for `mic infer`. Nothing from LibTorch in
// this header.
#pragma once

#include "ckpt/checkpoint.h"
#include "data/snippet_file.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace mic::engine {

struct ScorerOptions {
  std::string device = "auto";  // "auto" (CUDA when there is one), "cuda", "cpu"
  // Run the network in mixed precision (CUDA only). The probabilities are
  // still formed from float32 logits. On by default, as in inference.py: a
  // score moves by about 1e-3, which matters only for a window sitting
  // exactly at a threshold.
  bool amp = true;
  std::size_t batch_size = 64;
};

class Scorer {
 public:
  // Builds the network and loads its weights. Throws ckpt::FormatError for a
  // weights file or weights that do not fit the architecture.
  Scorer(const ckpt::Checkpoint& checkpoint, const ScorerOptions& options);
  ~Scorer();
  Scorer(Scorer&&) noexcept;
  Scorer& operator=(Scorer&&) noexcept;

  [[nodiscard]] const std::string& device() const noexcept;  // "cuda" or "cpu"
  [[nodiscard]] bool amp() const noexcept;
  [[nodiscard]] std::size_t classes() const noexcept;

  // Softmax probabilities for windows cut from one image: x.size() x
  // classes() float32, row-major, in the order given.
  //
  // pixels is the image, (height, width, channels) values of image.type.
  // Every window is window_width x window_height with its top-left corner at
  // (x[i], y[i]). The windows are preprocessed exactly as rows of a dataset
  // file of that size and type would be.
  //
  // Throws ckpt::FormatError when the image's band count is not the one the
  // network was trained on, std::invalid_argument for a window outside the
  // image.
  std::vector<float> score(std::span<const std::byte> pixels, const data::ImageFormat& image,
                           std::int64_t window_width, std::int64_t window_height,
                           std::span<const std::int64_t> x, std::span<const std::int64_t> y);

  // Totals over every score() call: windows, and the time spent cutting,
  // preprocessing and running them (the first batch's warm-up included).
  [[nodiscard]] std::size_t windows() const noexcept;
  [[nodiscard]] double seconds() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mic::engine
