#include "data/snippet_file.h"

#include "h5/h5.h"
#include "util/text.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <mutex>
#include <utility>

namespace mic::data {

// Direct reads hand back the file's bytes as they are, and the HDF5 path
// converts to the same little-endian types.
static_assert(std::endian::native == std::endian::little,
              "mic reads pixel data as little-endian values");

namespace detail {

// The HDF5 side of an open file. Shared by the SnippetFile and its readers, so
// the file stays open (and HDF5's lock against writers stays held) for as
// long as anything can still read from it.
struct SnippetSource {
  h5::File file;
  h5::Dataset images;                   // open unless the images are contiguous and read direct
  hid_t memory_type = H5I_INVALID_HID;  // a predefined type: not ours to close
  // For a file read by its chunks: where each image's chunk lies, what was
  // done to it on writing, and where the file ends.
  std::vector<h5::ChunkPlace> chunks;
  std::vector<h5::ChunkStage> stages;
  std::size_t element_size = 0;
  std::uint64_t file_bytes = 0;

  SnippetSource() = default;
  SnippetSource(const SnippetSource&) = delete;
  SnippetSource& operator=(const SnippetSource&) = delete;
  ~SnippetSource() {
    const std::scoped_lock lock(h5::library_mutex());
    images.reset();
    file.reset();
  }
};

}  // namespace detail

namespace {

constexpr std::size_t kMiB = std::size_t{1} << 20;
// The most memory the decompressed chunks of a file's images are given.
constexpr std::size_t kLargestCache = 1024 * kMiB;
// The largest image a reader decompresses itself: it keeps two buffers of
// the size, and zlib counts in 32 bits on Windows.
constexpr std::size_t kLargestChunkImage = 1024 * kMiB;

// IEEE half precision to single, exactly.
float half_to_float(std::uint16_t half) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(half & 0x8000u) << 16;
  const std::uint32_t exponent = (half >> 10) & 0x1Fu;
  std::uint32_t mantissa = half & 0x3FFu;
  std::uint32_t bits = 0;
  if (exponent == 0) {
    if (mantissa == 0) {
      bits = sign;
    } else {
      // Subnormal: shift the leading one up to the implicit position.
      std::uint32_t shift = 0;
      while ((mantissa & 0x400u) == 0) {
        mantissa <<= 1;
        ++shift;
      }
      bits = sign | ((113u - shift) << 23) | ((mantissa & 0x3FFu) << 13);
    }
  } else if (exponent == 31) {
    bits = sign | 0x7F800000u | (mantissa << 13);  // infinity or NaN
  } else {
    bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
  }
  return std::bit_cast<float>(bits);
}

bool is_integer_dtype(const std::string& dtype) {
  return dtype.starts_with("uint") || dtype.starts_with("int") || dtype == "bool" ||
         dtype.starts_with("enum");
}

// One of the per-row columns: a dataset of one integer per image.
std::vector<std::int64_t> read_column(hid_t file, const std::string& path,
                                      const std::string& name, hsize_t rows) {
  const h5::Dataset dataset = h5::open_dataset(file, name);
  const h5::DatasetInfo info = h5::describe(dataset);
  if (info.shape.size() != 1) {
    throw FormatError(std::format("{}: '{}' must hold one value per image, shape ({},); got shape {}",
                                  path, name, rows, h5::shape_text(info.shape)));
  }
  if (info.shape[0] != rows) {
    throw FormatError(
        std::format("{}: '{}' length {} != images length {}", path, name, info.shape[0], rows));
  }
  if (!is_integer_dtype(info.dtype)) {
    throw FormatError(std::format("{}: '{}' must be an integer or boolean dataset, it is {}", path,
                                  name, info.dtype));
  }
  return h5::read_integers(dataset);
}

}  // namespace

std::string_view split_name(Split split) {
  switch (split) {
    case Split::train:
      return "train";
    case Split::validate:
      return "validate";
    case Split::test:
      return "test";
  }
  return "unknown";
}

Split parse_split(std::string_view name) {
  for (const Split split : kSplits) {
    if (name == split_name(split)) {
      return split;
    }
  }
  throw std::invalid_argument(std::format("'{}' is not a split: train, validate or test", name));
}

std::string_view pixel_type_name(PixelType type) {
  switch (type) {
    case PixelType::uint8:
      return "uint8";
    case PixelType::uint16:
      return "uint16";
    case PixelType::float16:
      return "float16";
    case PixelType::float32:
      return "float32";
  }
  return "unknown";
}

std::size_t pixel_bytes(PixelType type) {
  switch (type) {
    case PixelType::uint8:
      return 1;
    case PixelType::uint16:
    case PixelType::float16:
      return 2;
    case PixelType::float32:
      return 4;
  }
  return 0;
}

std::size_t ImageFormat::bytes_per_image() const noexcept {
  return static_cast<std::size_t>(height) * static_cast<std::size_t>(width) *
         static_cast<std::size_t>(channels) * pixel_bytes(type);
}

int model_channels(std::int64_t stored_channels) {
  return stored_channels == 1 || stored_channels == 3 ? 3 : static_cast<int>(stored_channels);
}

SnippetFile SnippetFile::open(const std::string& path, const OpenOptions& options) {
  SnippetFile out;
  out.path_ = path;

  {
    const std::scoped_lock lock(h5::library_mutex());
    h5::quiet_errors();
    auto source = std::make_shared<detail::SnippetSource>();
    source->file = h5::open_file(path);
    const hid_t file = source->file.get();

    for (const char* name : {"images", "labels", "gt", "split", "classes"}) {
      if (!h5::is_dataset(file, name)) {
        throw FormatError(std::format("{}: missing dataset '{}'", path, name));
      }
    }

    // ---- images: shape, type, storage ---------------------------------------
    h5::Dataset images = h5::open_dataset(file, "images");
    const h5::DatasetInfo info = h5::describe(images);
    if (info.shape.size() != 4 || info.shape[1] < 1 || info.shape[2] < 1 || info.shape[3] < 1) {
      throw FormatError(std::format("{}: images must be (N, H, W, C) with C >= 1, got shape {}",
                                    path, h5::shape_text(info.shape)));
    }
    const hsize_t rows = info.shape[0];
    out.rows_ = static_cast<std::int64_t>(rows);
    out.image_.height = static_cast<std::int64_t>(info.shape[1]);
    out.image_.width = static_cast<std::int64_t>(info.shape[2]);
    out.image_.channels = static_cast<std::int64_t>(info.shape[3]);
    if (info.dtype == "uint8") {
      out.image_.type = PixelType::uint8;
      source->memory_type = H5T_NATIVE_UINT8;
    } else if (info.dtype == "uint16") {
      out.image_.type = PixelType::uint16;
      source->memory_type = H5T_NATIVE_UINT16;
    } else if (info.dtype == "float16") {
      out.image_.type = PixelType::float16;
      source->memory_type = H5T_IEEE_F16LE;
    } else if (info.dtype == "float32") {
      out.image_.type = PixelType::float32;
      source->memory_type = H5T_NATIVE_FLOAT;
    } else {
      throw FormatError(std::format(
          "{}: images dtype {} unsupported; allowed: float16, float32, uint16, uint8 "
          "(uint8 0-255, uint16 0-65535, float16/float32 in [0, 1])",
          path, info.dtype));
    }
    const std::size_t image_bytes = out.image_.bytes_per_image();

    if (!info.unavailable_filters.empty()) {
      const std::string& filter = info.unavailable_filters.front();
      throw FormatError(std::format(
          "{}: the images are compressed with {}, a filter this program does not have, so "
          "it cannot read them. Rewrite the images uncompressed (the layout that also loads "
          "fastest) or with gzip, using software that has the filter - h5py with the "
          "hdf5plugin package, or h5repack with the filter's plugin.",
          path, filter));
    }
    out.storage_.layout = h5::layout_text(info);
    // Shuffle and the Fletcher checksum rearrange or verify bytes; anything
    // else in the pipeline is a compressor.
    out.storage_.compressed =
        std::any_of(info.filters.begin(), info.filters.end(), [](const std::string& filter) {
          return filter != "shuffle" && filter != "fletcher32";
        });
    out.storage_.images_per_chunk =
        info.layout == h5::Layout::chunked ? static_cast<std::int64_t>(info.chunk[0]) : 0;
    out.storage_.direct =
        !options.force_hdf5 && info.file_offset.has_value() && info.plain_little_endian;
    if (options.force_hdf5) {
      out.storage_.why_not_direct = "asked for";
    } else if (info.layout != h5::Layout::contiguous) {
      out.storage_.why_not_direct = info.layout == h5::Layout::chunked
                                        ? "the dataset is chunked"
                                        : "the dataset is not contiguous";
    } else if (!info.plain_little_endian) {
      out.storage_.why_not_direct = "the values are not stored little-endian";
    } else if (!out.storage_.direct) {
      out.storage_.why_not_direct = "the dataset has no fixed place in the file";
    }
    if (out.storage_.direct) {
      out.storage_.offset = *info.file_offset;
      const std::uint64_t end = out.storage_.offset + static_cast<std::uint64_t>(rows) * image_bytes;
      const std::uint64_t size = PositionalFile(path).size();
      if (size < end) {
        throw FormatError(std::format(
            "{}: the file is {} bytes long, but its images run to byte {}: it is truncated",
            path, size, end));
      }
    } else if (info.layout == h5::Layout::chunked) {
      // Room for a few whole chunks, and for every chunk one image touches
      // twice over, so that reading images one after another decompresses
      // each chunk once. h5py's default chunking cuts the images themselves
      // into pieces - (3750, 4, 4, 1) for 32x32x3 - and an image then lies
      // in 192 chunks.
      std::size_t chunk_bytes = info.element_size;
      for (const hsize_t extent : info.chunk) {
        chunk_bytes *= static_cast<std::size_t>(extent);
      }
      std::size_t chunks_per_image = 1;
      for (std::size_t axis = 1; axis < info.chunk.size(); ++axis) {
        chunks_per_image *= static_cast<std::size_t>((info.shape[axis] + info.chunk[axis] - 1) /
                                                     info.chunk[axis]);
      }
      const std::size_t cache = image_cache_bytes(chunk_bytes, chunks_per_image);
      images.reset();
      source->images = h5::open_dataset(file, "images", cache, cache / chunk_bytes);

      // One image to a chunk - what `mic optimize-h5 --compression gzip`
      // writes - behind filters mic can undo: the readers take the chunks
      // from the file themselves and decompress them side by side. Through
      // the library every thread waits for the one that is decompressing.
      const bool one_image = info.chunk[0] == 1 &&
                             std::equal(info.chunk.begin() + 1, info.chunk.end(),
                                        info.shape.begin() + 1);
      const auto stages = h5::chunk_stages(info);
      if (!options.force_hdf5 && one_image && stages && info.plain_little_endian &&
          image_bytes <= kLargestChunkImage) {
        try {
          source->chunks = h5::row_chunks(source->images, rows);
          source->stages = *stages;
          source->element_size = info.element_size;
          source->file_bytes = PositionalFile(path).size();
          out.storage_.direct_chunks = true;
        } catch (const h5::Error&) {
          // The chunks cannot be listed: the library reads them, or says why
          // it cannot.
          source->chunks.clear();
        }
      }
    } else {
      source->images = std::move(images);
    }

    // ---- classes ------------------------------------------------------------
    {
      const h5::Dataset dataset = h5::open_dataset(file, "classes");
      const h5::DatasetInfo classes_info = h5::describe(dataset);
      if (classes_info.dtype != "str" && !classes_info.dtype.starts_with("bytes")) {
        throw FormatError(
            std::format("{}: 'classes' must hold strings, it is {}", path, classes_info.dtype));
      }
      out.classes_ = h5::read_strings(dataset);
    }
    if (out.classes_.empty()) {
      throw FormatError(std::format("{}: 'classes' is empty", path));
    }
    // The names go into every checkpoint's metadata and every report, which
    // are JSON: bytes in another encoding would stop a run at its first save.
    for (std::size_t c = 0; c < out.classes_.size(); ++c) {
      if (!util::valid_utf8(out.classes_[c])) {
        throw FormatError(std::format(
            "{}: 'classes' holds a name that is not UTF-8 text: class {} (written in another "
            "encoding, Latin-1 perhaps)",
            path, c));
      }
    }
    if (out.classes_.back() != kHardNegativeName) {
      throw FormatError(std::format("{}: last class must be '{}', got '{}'", path,
                                    kHardNegativeName, out.classes_.back()));
    }
    const auto class_count = static_cast<std::int64_t>(out.classes_.size());
    const std::int64_t hard_negative = class_count - 1;

    // ---- per-row columns ----------------------------------------------------
    const std::size_t n = static_cast<std::size_t>(rows);
    {
      const std::vector<std::int64_t> labels = read_column(file, path, "labels", rows);
      out.labels_.resize(n);
      for (std::size_t i = 0; i < n; ++i) {
        if (labels[i] < 0 || labels[i] >= class_count) {
          throw FormatError(std::format(
              "{}: label index out of range of classes: row {} has label {}, and there are {} "
              "classes",
              path, i, labels[i], class_count));
        }
        out.labels_[i] = static_cast<std::int32_t>(labels[i]);
      }
    }
    {
      const std::vector<std::int64_t> split = read_column(file, path, "split", rows);
      out.split_.resize(n);
      for (std::size_t i = 0; i < n; ++i) {
        if (split[i] < 0 || split[i] > 2) {
          throw FormatError(std::format(
              "{}: split contains values outside {{0, 1, 2}}: row {} has {}", path, i, split[i]));
        }
        out.split_[i] = static_cast<std::uint8_t>(split[i]);
      }
    }
    {
      const std::vector<std::int64_t> gt = read_column(file, path, "gt", rows);
      out.genuine_.resize(n);
      for (std::size_t i = 0; i < n; ++i) {
        const bool genuine = gt[i] != 0;
        // gt repeats what the label already says; they must agree.
        if (genuine == (out.labels_[i] == hard_negative)) {
          throw FormatError(std::format(
              "{}: gt flag inconsistent with '{}' labels: row {} has gt {} and label '{}'", path,
              kHardNegativeName, i, genuine ? "True" : "False",
              out.classes_[static_cast<std::size_t>(out.labels_[i])]));
        }
        out.genuine_[i] = genuine ? 1 : 0;
      }
    }
    out.removed_.assign(n, 0);
    if (h5::is_dataset(file, "removed")) {  // the curation mask, optional
      const std::vector<std::int64_t> removed = read_column(file, path, "removed", rows);
      for (std::size_t i = 0; i < n; ++i) {
        out.removed_[i] = removed[i] != 0 ? 1 : 0;
      }
    }
    if (h5::is_dataset(file, "confidence")) {  // the labeller's rating, optional
      const std::vector<std::int64_t> confidence = read_column(file, path, "confidence", rows);
      if (!confidence.empty()) {
        const auto [lowest, highest] = std::minmax_element(confidence.begin(), confidence.end());
        if (*lowest < 0 || *highest > kConfidenceMax) {
          throw FormatError(
              std::format("{}: 'confidence' must hold 0 (unrated) or 1..{}, found {}..{}", path,
                          kConfidenceMax, *lowest, *highest));
        }
      }
      out.has_confidence_ = true;
      out.confidence_.resize(n);
      for (std::size_t i = 0; i < n; ++i) {
        out.confidence_[i] = static_cast<std::uint8_t>(confidence[i]);
      }
    }

    for (std::size_t i = 0; i < n; ++i) {
      SplitCounts& counts = out.counts_[out.split_[i]];
      if (out.removed_[i] != 0) {
        ++counts.removed;
      } else if (out.genuine_[i] != 0) {
        ++counts.genuine;
        if (out.has_confidence_) {
          ++out.confidence_counts_[out.confidence_[i]];
        }
      } else {
        ++counts.hard_negative;
      }
    }

    out.source_ = std::move(source);
  }

  out.check_float_range();
  return out;
}

// Float imagery must already be scaled to 0..1: a sample of the images is read
// and its range checked, as the Python validator does.
void SnippetFile::check_float_range() const {
  const bool is_half = image_.type == PixelType::float16;
  if ((!is_half && image_.type != PixelType::float32) || rows_ == 0) {
    return;
  }
  ImageReader images = reader();
  std::vector<std::byte> buffer(image_.bytes_per_image());
  const std::size_t values = buffer.size() / pixel_bytes(image_.type);
  float lowest = std::numeric_limits<float>::infinity();
  float highest = -std::numeric_limits<float>::infinity();
  const std::int64_t stride = std::max<std::int64_t>(1, rows_ / 64);
  for (std::int64_t row = 0; row < rows_; row += stride) {
    images.read(std::span<const std::int64_t>(&row, 1), buffer);
    for (std::size_t i = 0; i < values; ++i) {
      float value = 0.0f;
      if (is_half) {
        std::uint16_t half = 0;
        std::memcpy(&half, buffer.data() + i * sizeof half, sizeof half);
        value = half_to_float(half);
      } else {
        std::memcpy(&value, buffer.data() + i * sizeof value, sizeof value);
      }
      if (!std::isfinite(value)) {
        throw FormatError(std::format(
            "{}: the images hold NaN or infinite values (row {}); every pixel must be a number "
            "from 0 to 1",
            path_, row));
      }
      lowest = std::min(lowest, value);
      highest = std::max(highest, value);
    }
  }
  if (lowest < -0.01f || highest > 1.01f) {
    throw FormatError(std::format(
        "{}: the images are stored as {} and hold values from {:.4g} to {:.4g}, but float "
        "imagery (float16 / float32) must be scaled to the range 0 to 1 before it can be "
        "trained on. Every sample is fed to the network as stored: the pretrained weights, the "
        "augmentations and the decision thresholds all take 0 as the darkest value and 1 as "
        "the brightest, so other ranges train a different model from the one these tools "
        "assume. Scale the pixels when the file is built, with ONE fixed range for the whole "
        "dataset - for example (value - low) / (high - low), clipped to 0..1 - or store "
        "integer imagery as uint8 (0-255) or uint16 (0-65535), which the loader scales itself.",
        path_, pixel_type_name(image_.type), lowest, highest));
  }
}

std::vector<std::int64_t> SnippetFile::split_rows(Split split) const {
  const auto wanted = static_cast<std::uint8_t>(split);
  const SplitCounts& counts = this->counts(split);
  std::vector<std::int64_t> rows;
  rows.reserve(static_cast<std::size_t>(counts.genuine + counts.hard_negative));
  for (std::size_t i = 0; i < split_.size(); ++i) {
    if (split_[i] == wanted && removed_[i] == 0) {
      rows.push_back(static_cast<std::int64_t>(i));
    }
  }
  return rows;
}

ImageReader SnippetFile::reader() const {
  ImageReader reader;
  reader.source_ = source_;
  reader.bytes_per_image_ = image_.bytes_per_image();
  reader.row_count_ = rows_;
  if (storage_.direct) {
    reader.file_ = PositionalFile(path_);
    reader.offset_ = storage_.offset;
  } else if (storage_.direct_chunks) {
    reader.file_ = PositionalFile(path_);
    reader.by_chunk_ = true;
  }
  return reader;
}

bool ImageReader::read_chunk(std::int64_t row, std::span<std::byte> out) {
  const detail::SnippetSource& source = *source_;
  const h5::ChunkPlace place = source.chunks[static_cast<std::size_t>(row)];
  // No compressor here adds an eighth to what it cannot shrink: a chunk
  // larger than that is the library's to make sense of, as is one that
  // runs past the end of the file.
  const std::size_t room = out.size() + out.size() / 8 + 4096;
  if (place.bytes == 0 || place.bytes > room || place.offset > source.file_bytes ||
      place.bytes > source.file_bytes - place.offset) {
    return false;
  }
  if (work_.size() != room) {
    work_.resize(room);
    spare_.resize(out.size());
  }
  file_.read_at(place.offset, std::span<std::byte>(work_.data(), place.bytes));
  return h5::decode_chunk(source.stages, place.skipped, source.element_size, work_, place.bytes,
                          spare_, out);
}

void ImageReader::read(std::span<const std::int64_t> rows, std::span<std::byte> out) {
  if (!source_) {
    throw std::logic_error("ImageReader::read: the reader is not attached to a file");
  }
  if (out.size() != rows.size() * bytes_per_image_) {
    throw std::invalid_argument(
        std::format("ImageReader::read: {} rows need {} bytes, the buffer holds {}", rows.size(),
                    rows.size() * bytes_per_image_, out.size()));
  }
  std::size_t done = 0;
  while (done < rows.size()) {
    const std::int64_t first = rows[done];
    std::size_t run = 1;
    while (done + run < rows.size() &&
           rows[done + run] == first + static_cast<std::int64_t>(run)) {
      ++run;
    }
    if (first < 0 || first + static_cast<std::int64_t>(run) > row_count_) {
      throw std::out_of_range(
          std::format("ImageReader::read: row {} is outside the file's {} rows",
                      first < 0 ? first : first + static_cast<std::int64_t>(run) - 1, row_count_));
    }
    const std::span<std::byte> target = out.subspan(done * bytes_per_image_, run * bytes_per_image_);
    if (by_chunk_) {
      for (std::size_t i = 0; i < run; ++i) {
        const std::int64_t row = first + static_cast<std::int64_t>(i);
        const std::span<std::byte> image = target.subspan(i * bytes_per_image_, bytes_per_image_);
        if (!read_chunk(row, image)) {
          const std::scoped_lock lock(h5::library_mutex());
          h5::read_rows(source_->images, static_cast<hsize_t>(row), 1, source_->memory_type,
                        image.data());
          ++library_rows_;
        }
      }
    } else if (file_.is_open()) {
      file_.read_at(offset_ + static_cast<std::uint64_t>(first) * bytes_per_image_, target);
    } else {
      const std::scoped_lock lock(h5::library_mutex());
      h5::read_rows(source_->images, static_cast<hsize_t>(first), static_cast<hsize_t>(run),
                    source_->memory_type, target.data());
      library_rows_ += run;
    }
    done += run;
  }
}

std::size_t image_cache_bytes(std::size_t chunk_bytes, std::size_t chunks_per_image) {
  const std::size_t twice = std::clamp(
      std::max<std::size_t>(4, 2 * chunks_per_image) * chunk_bytes, 8 * kMiB, 256 * kMiB);
  // h5py's chunks of 100,000 images of 224 pixels are 3125 images in 1536
  // pieces, 470 MB: in 256 MiB a pass 55 images at a time decompressed
  // every one of them 57 times.
  const std::size_t once = (chunks_per_image + chunks_per_image / 16 + 1) * chunk_bytes;
  return twice >= once ? twice : std::min(once, kLargestCache);
}

std::string storage_warning(const SnippetFile& file) {
  const Storage& storage = file.storage();
  if (!storage.compressed || storage.images_per_chunk <= 1) {
    return {};
  }
  return std::format(
      "WARNING: {} stores compressed chunks of {} images each; reading one image decompresses "
      "a whole chunk, so shuffled reads will be very slow. Rewrite it with: "
      "mic optimize-h5 {} <out.h5>",
      file.path(), storage.images_per_chunk, file.path());
}

std::uint64_t image_hash(std::span<const std::byte> image) noexcept {
  std::uint64_t sum = 0;
  std::uint64_t weighted = 0;
  std::uint64_t position = 0;
  for (const std::byte byte : image) {
    const auto value = std::to_integer<std::uint64_t>(byte);
    sum += value;
    weighted += value * ++position;
  }
  return sum + 0x9E3779B97F4A7C15ULL * weighted;
}

}  // namespace mic::data
