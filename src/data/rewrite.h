// Rewriting a dataset file into the layout that loads fastest - the work of
// `mic optimize-h5`.
//
// The output holds the same snippets with the images contiguous, uncompressed
// and little-endian: each image is then one read at a known place in the
// file, with no chunk lookup, no decompression and no HDF5 call (data/
// snippet_file.h, Storage::direct). Per-image gzip chunks are there for when
// disk matters more than read speed. Optionally rows flagged `removed` are
// purged, rows are grouped by split, and the images are resized.
//
// Everything else in the file travels along:
//   - every dataset with one entry per image (labels, gt, split, removed,
//     confidence, and whatever the writer added) follows the images' new row
//     order, with its element type kept;
//   - GeoLabeller's mask table (mask_pixels / mask_sample / mask_names, keyed
//     by image row) keeps the masks of the rows that remain, re-keyed to
//     their new row numbers and resized with the images;
//   - datasets that are not aligned to the rows, and groups, are copied as
//     they are;
//   - the attributes of the file and of its datasets.
//
// This header is free of HDF5 and LibTorch. Resizing is handed in as a
// function, so the library does not depend on what computes it.
#pragma once

#include "data/snippet_file.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace mic::data {

struct RewriteOptions {
  std::string input;  // UTF-8, as every path in this program
  // Images become resize x resize pixels; 0 keeps the stored size. Asking
  // for the size the images already have changes nothing.
  std::int64_t resize = 0;
  // False: contiguous and uncompressed. True: one chunk per image, deflated.
  bool gzip = false;
  int gzip_level = 4;  // 0 to 9
  // Leave out the rows flagged in the 'removed' dataset, and the dataset.
  bool drop_removed = false;
  // Group the rows by split - train, then validate, then test - keeping the
  // order within each. Every row gets a new number.
  bool sort_split = false;
  // The most images read, resized and written in one step. Fewer are taken
  // when that many would need too much memory.
  std::size_t batch_size = 1024;
};

// `count` images as the input stores them, in `in`, to `count` images of the
// output size in `out`, with the pixel type and channel count unchanged.
using ImageResizer =
    std::function<void(std::span<const std::byte> in, std::size_t count, std::span<std::byte> out)>;

// Called after each step with the number of images written so far.
using RewriteProgress = std::function<void(std::int64_t done, std::int64_t total)>;

// What a rewrite will do, known before anything is written.
struct RewritePlan {
  std::int64_t rows_in = 0;
  std::int64_t rows_out = 0;
  std::int64_t dropped = 0;  // rows purged by drop_removed
  // Output rows of each split, removed rows that are kept included.
  std::array<std::int64_t, 3> split_rows{};
  ImageFormat image_in;
  ImageFormat image_out;
  bool resizing = false;
  std::size_t step = 0;  // images per step

  // Per-image datasets that follow the new row order, in name order after
  // labels, gt and split.
  std::vector<std::string> carried;
  // Objects that are not aligned to the image rows, copied as they are.
  std::vector<std::string> copied;
  // What is left behind, each with the reason: "name (why)".
  std::vector<std::string> not_carried;

  bool mask_table = false;
  std::int64_t masks_in = 0;
  std::int64_t masks_out = 0;  // those whose image row remains
  std::size_t attributes = 0;  // on the file itself, those that are carried
};

struct RewriteResult {
  // Attributes left behind because they hold references into the input file:
  // "name" for one of the file's, "dataset@name" for one of a dataset's.
  std::vector<std::string> attributes_skipped;
};

class Rewrite {
 public:
  // Opens the input, checks it as SnippetFile::open does, and works out the
  // plan. Throws FormatError when the file breaks h5_format.md, when its mask
  // table does not hold together, or when no row would remain.
  explicit Rewrite(const RewriteOptions& options);
  ~Rewrite();
  Rewrite(const Rewrite&) = delete;
  Rewrite& operator=(const Rewrite&) = delete;

  [[nodiscard]] const SnippetFile& source() const noexcept;
  [[nodiscard]] const RewritePlan& plan() const noexcept;
  // The input row each output row comes from.
  [[nodiscard]] std::span<const std::int64_t> order() const noexcept;

  // Writes the output to `path`, replacing a file already there. `resize`
  // is called only when plan().resizing. Throws std::invalid_argument when
  // `path` is the input file. A failure leaves a partial file at `path`:
  // write to a temporary name and rename it into place afterwards.
  RewriteResult run(const std::string& path, const ImageResizer& resize,
                    const RewriteProgress& progress = {});

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Nearest-neighbour resize of one (height, width) layer of elements of
// element_bytes each - how binary masks follow their images. The source of
// an output pixel is floor(index * in / out) computed in single precision,
// as PyTorch's "nearest" mode has it.
void resize_nearest(std::span<const std::byte> in, std::int64_t height, std::int64_t width,
                    std::span<std::byte> out, std::int64_t out_height, std::int64_t out_width,
                    std::size_t element_bytes);

}  // namespace mic::data
