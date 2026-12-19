// The cascade's pixel rules (cascade.md, "Splits", "Ground scale", "Pixels"):
// an image turned to bytes, the size it is resampled to, chips cut from it,
// and the split each image of a project is given. No LibTorch, no HDF5.
#pragma once

#include "image/image.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace mic::cascade {

// An image of bytes: (height, width, channels) values, row by row.
struct Bytes {
  std::int64_t width = 0;
  std::int64_t height = 0;
  std::int64_t channels = 0;
  std::vector<std::uint8_t> values;

  [[nodiscard]] std::uint8_t at(std::int64_t y, std::int64_t x, std::int64_t c) const noexcept {
    return values[static_cast<std::size_t>((y * width + x) * channels + c)];
  }
};

// The scene as bytes: an 8-bit one as stored; any other stretched band by
// band from its 2nd to its 98th percentile (stretch_band).
Bytes to_bytes(const image::Scene& scene);

// One band's values stretched to bytes: lo and hi are the 2nd and 98th
// percentiles of the values that are not NaN (linear between the two nearest
// of the sorted values, as numpy's percentile), and each value becomes
// 255 * (v - lo) / (hi - lo), worked out in that order in double precision,
// rounded to the nearest level (a half to the even one) and clipped to
// 0..255. When hi <= lo: 0 for v <= lo, 255 above. NaN is 0. out[i] takes
// values[i]; a band with no value but NaN is all 0.
void stretch_band(std::span<const double> values, std::span<std::uint8_t> out);

// The p-th percentile (0..100) of sorted values, as numpy's default.
double percentile(std::span<const double> sorted, double p);

// The size an image of width x height is resampled to, for metres a pixel
// across and down, and chips of `pixels` over `metres`: round(width *
// metres_x * pixels / metres), worked out in that order, a half to the even
// number, at least 1; height likewise.
std::pair<std::int64_t, std::int64_t> resampled_size(std::int64_t width, std::int64_t height,
                                                     double metres_x, double metres_y,
                                                     double metres, std::int64_t pixels);

// The tile of size x size pixels whose corner is (x0, y0) of the image (not
// before the image's own), turned by one of the eight symmetries of a
// square, into out's (size, size, channels) bytes; zeros where the image
// ends. The symmetry's bit 4 swaps the axes, then bit 1 turns x over and
// bit 2 y: the image's pixel (y0 + r, x0 + q) lands at row r and column q,
// swapped for bit 4, then counted from the far side for bits 1 and 2.
void cut_tile(const Bytes& image, std::int64_t x0, std::int64_t y0, std::int64_t size,
              int symmetry, std::span<std::uint8_t> out);

// Index i of an axis of n pixels, mirrored past the edges as numpy's
// "symmetric" padding: -1 is 0, -2 is 1, n is n - 1, and on.
std::int64_t mirror(std::int64_t i, std::int64_t n) noexcept;

// The size x size chip round (x, y) (positions from the image's corner): its
// centre pixel floor(x), floor(y); its first column floor(x) - size / 2.
// Mirrored past the edges.
Bytes cut_chip(const Bytes& image, double x, double y, std::int64_t size);

// The same, written to out (size * size * channels bytes).
void cut_chip_into(const Bytes& image, double x, double y, std::int64_t size,
                   std::span<std::uint8_t> out);

// Train, validate and test.
enum class Split : std::uint8_t { train = 0, validate = 1, test = 2 };
const char* split_name(Split split) noexcept;

// The split of each of n images given in the order of their paths (cascade.md,
// "Splits"). shares: train, validate, test; train above 0, the others at
// least 0. Throws std::invalid_argument for shares that break that.
std::vector<Split> assign_splits(std::size_t n, const std::array<double, 3>& shares,
                                 std::uint64_t seed);

}  // namespace mic::cascade
