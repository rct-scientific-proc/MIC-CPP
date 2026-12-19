#include "kit/snippets.h"

#include <bit>
#include <cstring>
#include <format>
#include <stdexcept>

namespace mic::kit {

static_assert(std::endian::native == std::endian::little,
              "the kit writes element bytes in the machine's order and calls it little-endian");

namespace {

hid_t memory_type_of(const std::string& dtype, h5w::Datatype& keep) {
  if (dtype == "uint8") {
    return H5T_NATIVE_UINT8;
  }
  if (dtype == "uint16") {
    return H5T_NATIVE_UINT16;
  }
  if (dtype == "int16") {
    return H5T_NATIVE_INT16;
  }
  if (dtype == "float16") {
    keep = h5w::half_type(false);
    return keep.get();
  }
  if (dtype == "float32") {
    return H5T_NATIVE_FLOAT;
  }
  if (dtype == "float64") {
    return H5T_NATIVE_DOUBLE;
  }
  throw std::runtime_error("no memory type for " + dtype);
}

}  // namespace

void append_element(std::vector<std::uint8_t>& bytes, const std::string& dtype,
                    std::uint8_t value, std::uint16_t extra) {
  const auto put = [&](const auto& element) {
    const auto* const at = reinterpret_cast<const std::uint8_t*>(&element);
    bytes.insert(bytes.end(), at, at + sizeof element);
  };
  if (dtype == "uint8") {
    bytes.push_back(value);
  } else if (dtype == "uint16") {
    put(static_cast<std::uint16_t>(value * 257U + extra));
  } else if (dtype == "int16") {  // only ever refused: the byte as it is
    put(static_cast<std::int16_t>(value));
  } else if (dtype == "float16") {
    put(to_half(static_cast<float>(value) / 255.0F));
  } else if (dtype == "float32") {
    put(static_cast<float>(value) / 255.0F);
  } else if (dtype == "float64") {
    put(static_cast<double>(static_cast<float>(value) / 255.0F));
  } else {
    throw std::runtime_error("no element type " + dtype);
  }
}

double element_value(const Images& images, std::size_t index) {
  const std::uint8_t* const at = images.bytes.data() + index * images.element_size();
  const auto get = [&](auto element) {
    std::memcpy(&element, at, sizeof element);
    return element;
  };
  if (images.dtype == "uint8") {
    return *at;
  }
  if (images.dtype == "uint16") {
    return get(std::uint16_t{});
  }
  if (images.dtype == "int16") {
    return get(std::int16_t{});
  }
  if (images.dtype == "float16") {
    return from_half(get(std::uint16_t{}));
  }
  if (images.dtype == "float32") {
    return get(0.0F);
  }
  if (images.dtype == "float64") {
    return get(0.0);
  }
  throw std::runtime_error("no element type " + images.dtype);
}

void write_snippets(const fs::path& path, const Snippets& s) {
  const h5w::File file = h5w::create(to_utf8(path));
  h5w::Datatype keep;
  const hid_t memory = memory_type_of(s.images.dtype, keep);
  const h5w::Datatype stored = h5w::image_type(s.images.dtype, s.images.big_endian);
  h5w::dataset(file.get(), "images", stored.get(), memory, s.images.shape, s.images.bytes.data(),
               s.layout);
  h5w::numbers(file.get(), "labels", s.labels);
  h5w::bools(file.get(), "gt", s.gt);
  h5w::numbers(file.get(), "split", s.split);
  h5w::texts(file.get(), "classes", s.classes);
  if (s.removed) {
    h5w::bools(file.get(), "removed", *s.removed);
  }
  if (s.confidence) {
    h5w::numbers(file.get(), "confidence", *s.confidence);
  }
}

std::uint64_t image_hash(const std::uint8_t* bytes, std::size_t count) {
  std::uint64_t sum = 0;
  std::uint64_t weighted = 0;
  for (std::size_t i = 0; i < count; ++i) {
    sum += bytes[i];
    weighted += static_cast<std::uint64_t>(bytes[i]) * (i + 1);
  }
  return sum + kGold * weighted;
}

std::uint64_t checksum(const Images& images, const std::vector<std::size_t>& rows) {
  const std::size_t size = images.row_bytes();
  std::uint64_t total = 0;
  for (const std::size_t row : rows) {
    total += image_hash(images.bytes.data() + row * size, size) * (2 * row + 1);
  }
  return total;
}

std::string hex(std::uint64_t value) { return std::format("{:#018x}", value); }

Json describe(const Snippets& s) {
  const std::size_t n = s.images.rows();
  const auto removed = [&](std::size_t row) { return s.removed && (*s.removed)[row] != 0; };
  Json counts = Json::object();
  Json split_sums = Json::object();
  for (std::size_t value = 0; value < kSplitNames.size(); ++value) {
    std::int64_t genuine = 0;
    std::int64_t negative = 0;
    std::int64_t gone = 0;
    std::vector<std::size_t> rows;
    for (std::size_t row = 0; row < n; ++row) {
      if (s.split[row] != value) {
        continue;
      }
      if (removed(row)) {
        ++gone;
        continue;
      }
      (s.gt[row] != 0 ? genuine : negative) += 1;
      rows.push_back(row);
    }
    const std::string& name = kSplitNames[value];
    counts[name] = Json::array({genuine, negative, gone});
    split_sums[name] = rows.empty() ? Json() : Json(hex(checksum(s.images, rows)));
  }
  Json confidence;
  if (s.confidence) {
    std::int64_t rated = 0;
    std::int64_t unrated = 0;
    for (std::size_t row = 0; row < n; ++row) {
      if (s.gt[row] != 0 && !removed(row)) {
        ((*s.confidence)[row] > 0 ? rated : unrated) += 1;
      }
    }
    confidence = Json::array({rated, unrated});
  }
  std::vector<std::size_t> all(n);
  for (std::size_t row = 0; row < n; ++row) {
    all[row] = row;
  }
  const bool chunked = !s.layout.chunk.empty();
  const bool compressed = s.layout.gzip >= 0 || s.layout.lzf;
  return Json{
      {"rows", n},
      {"classes", s.classes.size()},
      {"height", s.images.shape.at(1)},
      {"width", s.images.shape.at(2)},
      {"channels", s.images.shape.at(3)},
      {"dtype", s.images.dtype},
      {"counts", counts},
      {"confidence", confidence},
      {"checksum", hex(checksum(s.images, all))},
      {"split_checksums", split_sums},
      {"direct", !chunked && !s.images.big_endian},
      {"warning", compressed && chunked && s.layout.chunk[0] > 1},
  };
}

}  // namespace mic::kit
