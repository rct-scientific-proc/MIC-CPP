// A dataset file of snippets as the kit holds it before writing it: the
// images as bytes, the columns as numbers. What `mic validate` and `mic
// readbench` must report for such a file is worked out from these arrays,
// never by reading the file back through mic.
#pragma once

#include "kit/h5w.h"
#include "kit/kit.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mic::kit {

inline const std::vector<std::string> kSplitNames = {"train", "validate", "test"};

// Images with the values of every element in little-endian byte order,
// whatever order the file is to store them in.
struct Images {
  // numpy's name of the element type: uint8, uint16, int16, float16, float32
  // or float64.
  std::string dtype = "uint8";
  bool big_endian = false;     // how the file stores them
  std::vector<hsize_t> shape;  // (N, H, W, C); another rank for a broken file
  std::vector<std::uint8_t> bytes;

  [[nodiscard]] std::size_t rows() const { return shape.empty() ? 0 : shape[0]; }
  [[nodiscard]] std::size_t row_bytes() const { return rows() == 0 ? 0 : bytes.size() / rows(); }
  [[nodiscard]] std::size_t element_size() const { return h5w::image_element_size(dtype); }
};

// A uint8 pixel value as an element of `dtype`, the way the old fixture
// writer turned its random bytes into each type: floats are value / 255 in
// float32 (then rounded to the type), uint16 value * 257 plus `extra`, uint8
// and int16 (a type only refused files have) the value itself. Appends the
// element's bytes.
void append_element(std::vector<std::uint8_t>& bytes, const std::string& dtype,
                    std::uint8_t value, std::uint16_t extra = 0);

// The element at `index` (counting elements, not bytes) as a double.
double element_value(const Images& images, std::size_t index);

struct Snippets {
  Images images;
  std::vector<std::uint16_t> labels;
  std::vector<std::uint8_t> gt;
  std::vector<std::uint8_t> split;
  std::vector<std::string> classes;
  std::optional<std::vector<std::uint8_t>> removed;
  std::optional<std::vector<std::uint8_t>> confidence;
  h5w::Layout layout;  // of the images
};

// The images, labels (uint16), gt (boolean), split (uint8) and classes
// (text), plus removed and confidence when the snippets have them.
void write_snippets(const fs::path& path, const Snippets& snippets);

// ---- the checksum mic prints (src/data/snippet_file.h) ------------------------------
inline constexpr std::uint64_t kGold = 0x9E3779B97F4A7C15ULL;

// sum(b) + GOLD * sum(b[i] * (i + 1)) over the image's bytes, modulo 2^64.
std::uint64_t image_hash(const std::uint8_t* bytes, std::size_t count);
// The sum over the rows r of image_hash(r) * (2 r + 1), modulo 2^64.
std::uint64_t checksum(const Images& images, const std::vector<std::size_t>& rows);
// 0x and sixteen hexadecimal digits.
std::string hex(std::uint64_t value);

// What mic must report for a valid file of these snippets: rows, classes,
// height, width, channels, dtype, counts per split (genuine, hard negative,
// removed), confidence (rated, unrated genuine rows that remain), checksum,
// split_checksums, direct (one read per image) and warning (compressed
// chunks of several images).
Json describe(const Snippets& snippets);

}  // namespace mic::kit
