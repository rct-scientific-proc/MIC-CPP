// Stored images resized in batches on the device - what `mic optimize-h5
// --resize` runs. Nothing from LibTorch in this header.
//
// The resize is the one the model's input goes through (engine/preprocess.h):
// bilinear with antialiasing, so shrinking averages over the pixels it
// removes. The pixel type is kept: integer imagery is resized as float32 and
// rounded back to whole levels, float16 is widened and narrowed again.
#pragma once

#include "data/snippet_file.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace mic::engine {

class BatchResizer {
 public:
  // device: "auto" (CUDA when there is one), "cuda" or "cpu". Throws
  // std::runtime_error when CUDA is asked for and not there.
  BatchResizer(const data::ImageFormat& stored, std::int64_t height, std::int64_t width,
               const std::string& device);
  ~BatchResizer();
  BatchResizer(BatchResizer&&) noexcept;
  BatchResizer& operator=(BatchResizer&&) noexcept;

  // "cuda" or "cpu": where it runs.
  [[nodiscard]] const std::string& device() const noexcept;

  // in: count images as stored, (H, W, C) each. out: the same images at
  // (height, width, C), in the stored pixel type.
  void operator()(std::span<const std::byte> in, std::size_t count,
                  std::span<std::byte> out) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mic::engine
