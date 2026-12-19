// A snippet dataset file (h5_format.md): its labels and columns in memory, its
// images read on demand.
//
// This header is free of HDF5 and LibTorch: images come back as the bytes the
// file stores, and turning them into tensors is the engine's job.
#pragma once

#include "data/positional_file.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mic::data {

inline constexpr std::string_view kHardNegativeName = "hard_negative";
// The optional 'confidence' column: the labeller's rating of a label, 1
// (lowest) to kConfidenceMax, 0 for an unrated label and every hard negative.
inline constexpr int kConfidenceMax = 5;

// The file breaks a rule of h5_format.md. The message names the file and the
// rule.
class FormatError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

enum class Split : std::uint8_t { train = 0, validate = 1, test = 2 };
inline constexpr std::array<Split, 3> kSplits{Split::train, Split::validate, Split::test};
std::string_view split_name(Split split);
// "train", "validate" or "test". Throws std::invalid_argument otherwise.
Split parse_split(std::string_view name);

// How one pixel value is stored. In memory the values are little-endian, as
// x86-64 holds them; float16 is IEEE half precision, which the GPU widens.
enum class PixelType : std::uint8_t { uint8, uint16, float16, float32 };
std::string_view pixel_type_name(PixelType type);
std::size_t pixel_bytes(PixelType type);

struct ImageFormat {
  std::int64_t height = 0;
  std::int64_t width = 0;
  std::int64_t channels = 0;
  PixelType type = PixelType::uint8;

  // One image is height x width x channels values, in that (H, W, C) order.
  [[nodiscard]] std::size_t bytes_per_image() const noexcept;
};

// Input channels the network is built for: a 1-channel file is replicated to
// 3, 3 is native, and any other count gets a first convolution of that width.
int model_channels(std::int64_t stored_channels);

struct SplitCounts {
  std::int64_t genuine = 0;        // removed rows excluded
  std::int64_t hard_negative = 0;  // removed rows excluded
  std::int64_t removed = 0;
};

// How the images dataset is stored, and so how it is read.
struct Storage {
  // Contiguous, unfiltered and little-endian: each image is one read at a
  // known offset, with no HDF5 call and no lock, from any number of threads.
  bool direct = false;
  std::uint64_t offset = 0;            // of row 0, when direct
  std::string why_not_direct;          // empty when direct
  // One image to a chunk, little-endian, behind filters mic undoes itself
  // (gzip, LZF, shuffle, or none): each image is one read of its chunk and
  // one decompression on the thread that asked, again with no HDF5 call and
  // no lock. Anything that is neither this nor direct goes through the HDF5
  // library, one thread at a time.
  bool direct_chunks = false;
  std::string layout;                  // "contiguous", "chunked (1, 64, 64, 3) +gzip", ...
  std::int64_t images_per_chunk = 0;   // 0 unless chunked
  bool compressed = false;
};

struct OpenOptions {
  // Read through the HDF5 library even where direct reads are possible.
  bool force_hdf5 = false;
};

namespace detail {
struct SnippetSource;
}

// Reads images of one SnippetFile. Each thread needs its own; a reader stays
// valid after the SnippetFile it came from is gone.
class ImageReader {
 public:
  // An unattached reader; SnippetFile::reader() makes a usable one.
  ImageReader() = default;

  // The images at the given file rows, in the order given, into out, which
  // must be rows.size() * bytes_per_image bytes. Runs of consecutive rows
  // become one read.
  void read(std::span<const std::int64_t> rows, std::span<std::byte> out);

  // How many images this reader has had from the HDF5 library, under its
  // lock. A file read direct or by its chunks asks the library only for a
  // chunk that was never written or that does not decode, which the library
  // then fills in or refuses in its own words.
  [[nodiscard]] std::uint64_t library_rows() const noexcept { return library_rows_; }

 private:
  friend class SnippetFile;

  // The image of one row from its chunk. False when the library must be
  // asked instead.
  bool read_chunk(std::int64_t row, std::span<std::byte> out);

  std::shared_ptr<detail::SnippetSource> source_;
  PositionalFile file_;  // open for direct reads and for reads by chunk
  std::uint64_t offset_ = 0;
  std::size_t bytes_per_image_ = 0;
  std::int64_t row_count_ = 0;
  bool by_chunk_ = false;
  std::vector<std::byte> work_;   // a stored chunk, then scratch
  std::vector<std::byte> spare_;  // scratch
  std::uint64_t library_rows_ = 0;
};

class SnippetFile {
 public:
  // Opens and checks a file against h5_format.md: the datasets it must have,
  // their shapes and types, labels within the class list, split values, the
  // gt flag against the hard_negative label, float pixels within 0 to 1.
  // Throws FormatError on a violation, mic::h5::Error or std::system_error
  // when the file cannot be read at all. path is UTF-8.
  static SnippetFile open(const std::string& path, const OpenOptions& options = {});

  [[nodiscard]] const std::string& path() const noexcept { return path_; }
  [[nodiscard]] std::int64_t rows() const noexcept { return rows_; }
  [[nodiscard]] const ImageFormat& image() const noexcept { return image_; }
  [[nodiscard]] const Storage& storage() const noexcept { return storage_; }

  [[nodiscard]] const std::vector<std::string>& classes() const noexcept { return classes_; }
  [[nodiscard]] std::int64_t hard_negative_index() const noexcept {
    return static_cast<std::int64_t>(classes_.size()) - 1;
  }

  // One entry per file row.
  [[nodiscard]] std::span<const std::int32_t> labels() const noexcept { return labels_; }
  [[nodiscard]] std::span<const std::uint8_t> split() const noexcept { return split_; }
  [[nodiscard]] std::span<const std::uint8_t> genuine() const noexcept { return genuine_; }
  // All zero when the file has no 'removed' dataset.
  [[nodiscard]] std::span<const std::uint8_t> removed() const noexcept { return removed_; }
  [[nodiscard]] bool has_confidence() const noexcept { return has_confidence_; }
  // Empty when the file has no 'confidence' dataset.
  [[nodiscard]] std::span<const std::uint8_t> confidence() const noexcept { return confidence_; }

  [[nodiscard]] const SplitCounts& counts(Split split) const noexcept {
    return counts_[static_cast<std::size_t>(split)];
  }
  // Genuine rows (removed excluded) at each rating 0..kConfidenceMax. All
  // zero without the column.
  [[nodiscard]] const std::array<std::int64_t, kConfidenceMax + 1>& confidence_counts()
      const noexcept {
    return confidence_counts_;
  }

  // File rows of a split in ascending order, removed rows left out.
  [[nodiscard]] std::vector<std::int64_t> split_rows(Split split) const;

  [[nodiscard]] ImageReader reader() const;

 private:
  SnippetFile() = default;
  void check_float_range() const;

  std::string path_;
  std::int64_t rows_ = 0;
  ImageFormat image_;
  Storage storage_;
  std::vector<std::string> classes_;
  std::vector<std::int32_t> labels_;
  std::vector<std::uint8_t> split_;
  std::vector<std::uint8_t> genuine_;
  std::vector<std::uint8_t> removed_;
  bool has_confidence_ = false;
  std::vector<std::uint8_t> confidence_;
  std::array<SplitCounts, 3> counts_{};
  std::array<std::int64_t, kConfidenceMax + 1> confidence_counts_{};
  std::shared_ptr<detail::SnippetSource> source_;
};

// A warning for storage that makes shuffled reads very slow (compressed
// chunks of several images each); empty when there is nothing to warn about.
std::string storage_warning(const SnippetFile& file);

// The memory the decompressed chunks of a file's images are given, for
// chunks of chunk_bytes of which one image lies in chunks_per_image. Twice
// the chunks of one image (four chunks at least), between 8 and 256 MiB.
// Where that is less than those chunks once over, they get their room once
// over and a sixteenth more, up to 1 GiB: with less, every read would
// decompress all of them again, however few images it asked for, and with
// it a pass from the first image to the last decompresses each chunk once.
std::size_t image_cache_bytes(std::size_t chunk_bytes, std::size_t chunks_per_image);

// A hash of one stored image, and the way row hashes combine into a checksum
// that does not depend on the order rows were read in:
//   image_hash = sum(b[i]) + 0x9E3779B97F4A7C15 * sum(b[i] * (i + 1))
//   checksum   = sum over rows r of image_hash(r) * (2 r + 1)
// all modulo 2^64, over the bytes of the image as stored (little-endian).
// tests/kit/snippets.h computes the same from the arrays it writes.
std::uint64_t image_hash(std::span<const std::byte> image) noexcept;
inline std::uint64_t row_checksum(std::int64_t row, std::span<const std::byte> image) noexcept {
  return image_hash(image) * (2 * static_cast<std::uint64_t>(row) + 1);
}

}  // namespace mic::data
