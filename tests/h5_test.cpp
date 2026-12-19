// The HDF5 layer on its own: mic's LZF reader, datasets written in pieces,
// and the helpers that carry datasets and attributes from one file to another.
//
//   mic_h5_test DIR
//
// DIR is the directory mic_make_fixtures wrote. Hand-made LZF streams cover
// every form the format has, and a small compressor written here (the format
// has only two kinds of item) round-trips buffers through the decoder. The
// LZF files the kit wrote (with h5py's filter, compressed by tests/kit/lzf.h)
// are read back whole against the checksums the kit computed from the arrays
// it wrote, then with their chunks damaged, which must fail cleanly. Files
// written here go to DIR/h5_test_scratch.
#include "h5_support.h"

#include "data/snippet_file.h"
#include "h5/h5.h"
#include "util/path.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <random>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace h5 = mic::h5;
using Json = nlohmann::json;
using mic::test::attribute_content;
using mic::test::Bytes;
using mic::test::Content;
using mic::test::dataset_content;
using mic::test::same;
using mic::util::to_utf8;

int checks = 0;
int failures = 0;

void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    ++failures;
    std::cout << "FAIL " << what << '\n';
  }
}

template <class Action>
void expect_error(const std::string& what, const std::string& part, Action&& action) {
  try {
    action();
    check(false, what + ": expected an error holding '" + part + "', got none");
  } catch (const std::exception& error) {
    check(std::string(error.what()).find(part) != std::string::npos,
          std::format("{}: error '{}' does not hold '{}'", what, error.what(), part));
  }
}

// ---- LZF streams -----------------------------------------------------------------

struct Decoded {
  h5::LzfStatus status = h5::LzfStatus::corrupt;
  Bytes data;
};

Decoded decode(const Bytes& stream, std::size_t capacity) {
  Decoded out;
  out.data.assign(capacity, 0xAA);
  std::size_t written = 0;
  out.status = h5::lzf_decode(
      std::span<const std::byte>(reinterpret_cast<const std::byte*>(stream.data()),
                                 stream.size()),
      std::span<std::byte>(reinterpret_cast<std::byte*>(out.data.data()), capacity), written);
  out.data.resize(out.status == h5::LzfStatus::ok ? written : 0);
  return out;
}

void append_literals(Bytes& stream, const unsigned char* data, std::size_t count) {
  while (count > 0) {
    const std::size_t run = std::min<std::size_t>(count, 32);
    stream.push_back(static_cast<unsigned char>(run - 1));
    stream.insert(stream.end(), data, data + run);
    data += run;
    count -= run;
  }
}

// A back reference of `length` bytes (3 to 264) from `distance` back (1 to 8192).
void append_reference(Bytes& stream, std::size_t length, std::size_t distance) {
  const std::size_t stored = length - 2;
  const std::size_t back = distance - 1;
  if (stored < 7) {
    stream.push_back(static_cast<unsigned char>(stored << 5 | back >> 8));
  } else {
    stream.push_back(static_cast<unsigned char>(7U << 5 | back >> 8));
    stream.push_back(static_cast<unsigned char>(stored - 7));
  }
  stream.push_back(static_cast<unsigned char>(back & 0xFF));
}

// A plain LZF compressor: at each position the longest match among the last
// `window` bytes, else a literal. Slow and good enough to feed the decoder
// every length and distance.
Bytes compress(const Bytes& data, std::size_t window = 8192) {
  Bytes stream;
  std::size_t literal_start = 0;
  std::size_t at = 0;
  const auto flush = [&](std::size_t end) {
    append_literals(stream, data.data() + literal_start, end - literal_start);
  };
  while (at < data.size()) {
    std::size_t best_length = 0;
    std::size_t best_distance = 0;
    const std::size_t furthest = std::min(at, window);
    for (std::size_t distance = 1; distance <= furthest; ++distance) {
      std::size_t length = 0;
      while (length < 264 && at + length < data.size() &&
             data[at + length - distance] == data[at + length]) {
        ++length;
      }
      if (length > best_length) {
        best_length = length;
        best_distance = distance;
      }
    }
    if (best_length >= 3) {
      flush(at);
      append_reference(stream, best_length, best_distance);
      at += best_length;
      literal_start = at;
    } else {
      ++at;
    }
  }
  flush(data.size());
  return stream;
}

void test_lzf_streams() {
  using Status = h5::LzfStatus;

  {  // literals only
    const Decoded got = decode({0x02, 'a', 'b', 'c'}, 16);
    check(got.status == Status::ok && got.data == Bytes{'a', 'b', 'c'}, "lzf: literal run");
  }
  {  // a reference that overlaps what it writes: one byte repeated
    Bytes stream = {0x00, 'x'};
    append_reference(stream, 9, 1);
    const Decoded got = decode(stream, 16);
    check(got.status == Status::ok && got.data == Bytes(10, 'x'), "lzf: run of one byte");
  }
  {  // a short reference
    Bytes stream = {0x03, 'a', 'b', 'c', 'd'};
    append_reference(stream, 3, 4);
    const Decoded got = decode(stream, 16);
    check(got.status == Status::ok && got.data == Bytes{'a', 'b', 'c', 'd', 'a', 'b', 'c'},
          "lzf: short reference");
  }
  {  // a period-two pattern through an overlapping reference
    Bytes stream = {0x01, 'p', 'q'};
    append_reference(stream, 7, 2);
    const Decoded got = decode(stream, 16);
    check(got.status == Status::ok &&
              got.data == Bytes{'p', 'q', 'p', 'q', 'p', 'q', 'p', 'q', 'p'},
          "lzf: overlapping reference of period two");
  }
  {  // the furthest distance and the longest length
    Bytes data(8192);
    std::mt19937 random(1);
    for (unsigned char& value : data) {
      value = static_cast<unsigned char>(random());
    }
    Bytes stream;
    append_literals(stream, data.data(), data.size());
    append_reference(stream, 264, 8192);
    Bytes expected = data;
    expected.insert(expected.end(), data.begin(), data.begin() + 264);
    const Decoded got = decode(stream, expected.size());
    check(got.status == Status::ok && got.data == expected,
          "lzf: distance 8192 and length 264");
    check(decode(stream, expected.size() - 1).status == Status::output_full,
          "lzf: output one byte short of a reference");
  }
  {  // every length, at several distances
    bool all = true;
    for (const std::size_t distance : {std::size_t{1}, std::size_t{2}, std::size_t{255},
                                       std::size_t{256}, std::size_t{257}, std::size_t{4000}}) {
      for (std::size_t length = 3; length <= 264; ++length) {
        Bytes data(distance);
        for (std::size_t i = 0; i < distance; ++i) {
          data[i] = static_cast<unsigned char>(i * 7 + distance);
        }
        Bytes stream;
        append_literals(stream, data.data(), data.size());
        append_reference(stream, length, distance);
        Bytes expected = data;
        for (std::size_t i = 0; i < length; ++i) {
          expected.push_back(expected[expected.size() - distance]);
        }
        const Decoded got = decode(stream, expected.size());
        all = all && got.status == Status::ok && got.data == expected;
      }
    }
    check(all, "lzf: every reference length at six distances");
  }
  check(decode({}, 4).status == Status::ok && decode({}, 4).data.empty(), "lzf: empty stream");
  check(decode({0x02, 'a', 'b', 'c'}, 2).status == Status::output_full,
        "lzf: output short of a literal run");
  check(decode({0x02, 'a', 'b', 'c'}, 3).status == Status::ok, "lzf: output exactly full");

  // Malformed streams.
  check(decode({0x05, 'a', 'b'}, 64).status == Status::corrupt, "lzf: literal run cut short");
  check(decode({0x1F}, 64).status == Status::corrupt, "lzf: literal run with no bytes");
  check(decode({0x20, 0x00}, 64).status == Status::corrupt,
        "lzf: reference before the first byte");
  check(decode({0x00, 'a', 0x20, 0x01}, 64).status == Status::corrupt,
        "lzf: reference one byte before the start");
  check(decode({0x00, 'a', 0x20}, 64).status == Status::corrupt,
        "lzf: reference missing its distance byte");
  check(decode({0x00, 'a', 0xE0}, 64).status == Status::corrupt,
        "lzf: reference missing its length byte");
  check(decode({0x00, 'a', 0xE0, 0x10}, 64).status == Status::corrupt,
        "lzf: long reference missing its distance byte");
  check(decode({0xFF, 0xFF, 0xFF, 0xFF}, 64).status == Status::corrupt,
        "lzf: bytes that are no stream");

  // Round trips through the compressor above.
  std::mt19937 random(7);
  bool all = true;
  std::size_t shrunk = 0;
  for (int round = 0; round < 60; ++round) {
    Bytes data(static_cast<std::size_t>(1 + random() % 20000));
    const int kind = round % 4;
    for (std::size_t i = 0; i < data.size(); ++i) {
      switch (kind) {
        case 0:  // noise: literals
          data[i] = static_cast<unsigned char>(random());
          break;
        case 1:  // a few values in runs
          data[i] = i > 0 && random() % 16 != 0 ? data[i - 1]
                                                : static_cast<unsigned char>(random() % 4);
          break;
        case 2:  // a repeating period
          data[i] = static_cast<unsigned char>((i % (3 + round)) * 37);
          break;
        default:  // noise with copies of earlier parts
          data[i] = i >= 9000 && (i / 500) % 2 == 0 ? data[i - 8192 + round]
                                                    : static_cast<unsigned char>(random());
          break;
      }
    }
    const Bytes stream = compress(data, kind == 3 ? 8192 : 600);
    shrunk += stream.size() < data.size() ? 1 : 0;
    const Decoded got = decode(stream, data.size());
    all = all && got.status == Status::ok && got.data == data;
    if (!data.empty()) {
      all = all && decode(stream, data.size() - 1).status == Status::output_full;
    }
    // A stream cut anywhere is either refused or decodes to a prefix.
    const Bytes cut(stream.begin(), stream.begin() + static_cast<std::ptrdiff_t>(stream.size() / 2));
    const Decoded half = decode(cut, data.size());
    all = all && (half.status == Status::corrupt ||
                  (half.status == Status::ok && half.data.size() <= data.size() &&
                   std::equal(half.data.begin(), half.data.end(), data.begin())));
  }
  check(all, "lzf: 60 buffers through a compressor and back");
  // The runs and the periods shrink; noise does not.
  check(shrunk >= 30, std::format("lzf: the compressor shrank {} of 60 buffers", shrunk));
}

// ---- LZF files ---------------------------------------------------------------------

std::uint64_t file_checksum(const std::string& path) {
  const mic::data::SnippetFile file = mic::data::SnippetFile::open(path);
  mic::data::ImageReader reader = file.reader();
  std::vector<std::byte> image(file.image().bytes_per_image());
  std::uint64_t sum = 0;
  for (std::int64_t row = 0; row < file.rows(); ++row) {
    reader.read(std::span<const std::int64_t>(&row, 1), image);
    sum += mic::data::row_checksum(row, image);
  }
  return sum;
}

struct Chunk {
  std::uint64_t address = 0;
  std::uint64_t size = 0;
  unsigned mask = 0;
};

std::vector<Chunk> chunks_of(const std::string& path) {
  const h5::File file = h5::open_file(path);
  const h5::Dataset images = h5::open_dataset(file.get(), "images");
  hsize_t count = 0;
  if (H5Dget_num_chunks(images.get(), H5S_ALL, &count) < 0) {
    h5::fail("cannot count the chunks");
  }
  std::vector<Chunk> chunks;
  for (hsize_t i = 0; i < count; ++i) {
    std::vector<hsize_t> offset(4);
    unsigned mask = 0;
    haddr_t address = 0;
    hsize_t size = 0;
    if (H5Dget_chunk_info(images.get(), H5S_ALL, i, offset.data(), &mask, &address, &size) < 0) {
      h5::fail("cannot read a chunk's place");
    }
    chunks.push_back({static_cast<std::uint64_t>(address), static_cast<std::uint64_t>(size),
                      mask});
  }
  return chunks;
}

void overwrite(const fs::path& path, std::uint64_t at, const Bytes& bytes) {
  std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
  file.seekp(static_cast<std::streamoff>(at));
  file.write(reinterpret_cast<const char*>(bytes.data()),
             static_cast<std::streamsize>(bytes.size()));
  if (!file) {
    throw std::runtime_error("cannot damage " + to_utf8(path));
  }
}

void test_lzf_files(const fs::path& fixtures, const fs::path& scratch) {
  const Json expected =
      Json::parse(std::ifstream(fixtures / "expected.json", std::ios::binary)).at("valid");
  check(h5::filter_available(h5::kLzfFilter), "lzf: the filter is registered");

  for (const char* name : {"u8_lzf.h5", "u8_lzf_32.h5", "u16_lzf_shuffle.h5", "f32_lzf.h5"}) {
    const std::string path = to_utf8(fixtures / name);
    const std::vector<Chunk> chunks = chunks_of(path);
    const auto packed = std::count_if(chunks.begin(), chunks.end(),
                                      [](const Chunk& chunk) { return chunk.mask == 0; });
    check(packed >= 3, std::format("{}: {} chunks went through LZF", name, packed));
    const std::string want = expected.at(name).at("checksum").get<std::string>();
    const std::string got = std::format("{:#018x}", file_checksum(path));
    check(got == want, std::format("{}: checksum {} , the kit has {}", name, got, want));
  }
  {
    const std::vector<Chunk> chunks = chunks_of(to_utf8(fixtures / "u8_lzf.h5"));
    const auto raw = std::count_if(chunks.begin(), chunks.end(),
                                   [](const Chunk& chunk) { return chunk.mask != 0; });
    check(raw >= 3, std::format("u8_lzf.h5: {} chunks LZF left as they were", raw));
  }

  // Damaged chunks: the read fails with an error and nothing else.
  const fs::path source = fixtures / "u8_lzf_32.h5";
  const std::vector<Chunk> chunks = chunks_of(to_utf8(source));
  const Chunk& first = chunks.front();
  struct Damage {
    const char* name;
    Bytes bytes;
  };
  const auto size = static_cast<std::size_t>(first.size);
  // A well-formed stream of one-byte literal runs: it decodes, to about half
  // the chunk's bytes instead of all of them.
  Bytes short_output(size, 0x00);
  if (size % 2 == 1) {
    short_output[size - 3] = 0x01;
  }
  // Literal runs of 32 bytes, the last of them cut off by the end of the chunk.
  Bytes cut_run(size, 0x41);
  for (std::size_t at = size % 33 == 0 ? 2 : 0; at < size; at += 33) {
    cut_run[at] = 0x1F;
  }
  if (size % 33 == 0) {
    cut_run[0] = 0x00;
  }
  const std::vector<Damage> damages = {
      {"no_stream", Bytes(64, 0xFF)},
      {"reference_before_start", {0xE0, 0xFF, 0xFF}},
      {"short_output", short_output},
      {"cut_run", cut_run},
  };
  for (const Damage& damage : damages) {
    const fs::path copy = scratch / (std::string("lzf_") + damage.name + ".h5");
    fs::copy_file(source, copy, fs::copy_options::overwrite_existing);
    overwrite(copy, first.address, damage.bytes);
    bool failed = false;
    std::string message;
    try {
      file_checksum(to_utf8(copy));
    } catch (const std::exception& error) {
      failed = true;
      message = error.what();
    }
    check(failed, std::format("lzf file with a damaged chunk ({}): the read must fail",
                              damage.name));
    check(!failed || message.find("cannot read rows") != std::string::npos,
          std::format("lzf file with a damaged chunk ({}): error '{}'", damage.name, message));
  }
}

// ---- datasets written in pieces --------------------------------------------------

void test_pieces(const fs::path& scratch) {
  const std::string path = to_utf8(scratch / "pieces.h5");
  const std::vector<hsize_t> shape = {10, 4, 3};
  std::vector<std::uint16_t> values(120);
  std::iota(values.begin(), values.end(), std::uint16_t{1000});
  {
    const h5::File file = h5::create_file(path);
    const h5::Dataset plain = h5::create_dataset(file.get(), "plain", H5T_STD_U16LE, shape);
    h5::DatasetLayout layout;
    layout.chunk = {1, 4, 3};
    layout.gzip_level = 6;
    const h5::Dataset packed =
        h5::create_dataset(file.get(), "packed", H5T_STD_U16BE, shape, layout);
    layout.gzip_level = -1;
    const h5::Dataset chunked =
        h5::create_dataset(file.get(), "chunked", H5T_STD_U16LE, shape, layout);
    // Out of order, in pieces of different sizes.
    const std::vector<std::pair<hsize_t, hsize_t>> pieces = {{7, 3}, {0, 1}, {1, 6}};
    for (const auto& [first, count] : pieces) {
      for (const h5::Dataset* dataset : {&plain, &packed, &chunked}) {
        h5::write_rows(*dataset, first, count, H5T_NATIVE_UINT16, values.data() + first * 12);
      }
    }
    h5::write_rows(plain, 4, 0, H5T_NATIVE_UINT16, nullptr);  // nothing, and no error
    expect_error("write_rows past the end", "outside the dataset's 10 rows",
                 [&] { h5::write_rows(plain, 8, 3, H5T_NATIVE_UINT16, values.data()); });
    expect_error("gzip without chunks", "cannot be compressed without chunks", [&] {
      h5::DatasetLayout bad;
      bad.gzip_level = 4;
      h5::create_dataset(file.get(), "bad", H5T_STD_U8LE, shape, bad);
    });
    expect_error("chunk of the wrong rank", "one extent per dimension", [&] {
      h5::DatasetLayout bad;
      bad.chunk = {1, 4};
      h5::create_dataset(file.get(), "bad2", H5T_STD_U8LE, shape, bad);
    });
    const h5::Dataset empty = h5::create_dataset(file.get(), "empty", H5T_STD_U8LE, {0, 4, 3});
    check(h5::describe(empty).element_count() == 0, "pieces: an empty dataset");
  }
  const h5::File file = h5::open_file(path);
  for (const char* name : {"plain", "packed", "chunked"}) {
    const h5::Dataset dataset = h5::open_dataset(file.get(), name);
    std::vector<std::uint16_t> got(120);
    h5::read_all(dataset, H5T_NATIVE_UINT16, got.data());
    check(got == values, std::format("pieces: '{}' reads back what was written", name));
  }
  const h5::DatasetInfo plain = h5::describe(h5::open_dataset(file.get(), "plain"));
  check(plain.layout == h5::Layout::contiguous && plain.file_offset.has_value() &&
            plain.filters.empty(),
        "pieces: 'plain' is contiguous at a known offset");
  const h5::DatasetInfo packed = h5::describe(h5::open_dataset(file.get(), "packed"));
  check(packed.layout == h5::Layout::chunked && packed.chunk == std::vector<hsize_t>{1, 4, 3} &&
            packed.filters == std::vector<std::string>{"gzip"} && !packed.plain_little_endian,
        "pieces: 'packed' is per-row gzip chunks, big-endian");
  const h5::DatasetInfo chunked = h5::describe(h5::open_dataset(file.get(), "chunked"));
  check(chunked.layout == h5::Layout::chunked && chunked.filters.empty(),
        "pieces: 'chunked' has chunks and no filter");
}

// ---- carrying datasets and attributes across files ---------------------------------

void test_copies(const fs::path& fixtures, const fs::path& scratch) {
  const h5::File source = h5::open_file(to_utf8(fixtures / "u8_extras.h5"));
  const std::string path = to_utf8(scratch / "copies.h5");
  // A permutation with rows left out and one row twice.
  const std::int64_t rows = 90;
  std::vector<std::int64_t> order;
  for (std::int64_t row = rows - 1; row >= 0; row -= 3) {
    order.push_back(row);
  }
  order.push_back(5);
  order.push_back(5);
  const std::vector<std::string> aligned = {"labels",      "gt",          "split",
                                            "confidence",  "removed",     "object_ids",
                                            "source_tag",  "locations",   "orientation_deg",
                                            "nodata_filled", "big_counter", "pair",
                                            "ragged",      "tile_xy",     "row_gzip"};
  {
    const h5::File target = h5::create_file(path);
    for (const std::string& name : aligned) {
      const h5::Dataset from = h5::open_dataset(source.get(), name);
      const h5::Dataset to = h5::copy_rows(from, target.get(), name, order);
      const h5::AttributeCopy carried = h5::copy_attributes(from.get(), to.get());
      check(carried.skipped.empty(), "copy_attributes: nothing skipped on " + name);
    }
    // No rows at all still makes a dataset of the right type.
    h5::copy_rows(h5::open_dataset(source.get(), "object_ids"), target.get(), "no_rows", {});
    expect_error("copy_rows with a row outside", "is outside the 90 rows", [&] {
      const std::vector<std::int64_t> bad = {0, 90};
      h5::copy_rows(h5::open_dataset(source.get(), "labels"), target.get(), "bad", bad);
    });
    expect_error("copy_rows with a negative row", "is outside the 90 rows", [&] {
      const std::vector<std::int64_t> bad = {-1};
      h5::copy_rows(h5::open_dataset(source.get(), "labels"), target.get(), "bad2", bad);
    });
    const h5::AttributeCopy root = h5::copy_attributes(source.get(), target.get());
    check(root.copied.size() == 8 && root.skipped.empty(),
          std::format("copy_attributes: {} of the file's 8 attributes", root.copied.size()));
    // A second time replaces them.
    check(h5::copy_attributes(source.get(), target.get()).copied.size() == 8,
          "copy_attributes: a second copy replaces the first");
    h5::copy_object(source.get(), "export", target.get());
    h5::copy_object(source.get(), "palette", target.get());
    h5::copy_object(source.get(), "notes", target.get());
    expect_error("copy_object of a missing name", "cannot copy 'nowhere'",
                 [&] { h5::copy_object(source.get(), "nowhere", target.get()); });
  }

  const h5::File target = h5::open_file(path);
  for (const std::string& name : aligned) {
    const Content before = dataset_content(h5::open_dataset(source.get(), name));
    const h5::Dataset copy = h5::open_dataset(target.get(), name);
    const Content after = dataset_content(copy);
    std::vector<hsize_t> shape = before.shape;
    shape[0] = order.size();
    const std::size_t per_row = before.values.size() / static_cast<std::size_t>(rows);
    bool rows_match = after.values.size() == order.size() * per_row;
    for (std::size_t i = 0; rows_match && i < order.size(); ++i) {
      for (std::size_t j = 0; j < per_row; ++j) {
        rows_match = rows_match && after.values[i * per_row + j] ==
                                       before.values[static_cast<std::size_t>(order[i]) * per_row + j];
      }
    }
    check(after.dtype == before.dtype && after.shape == shape && rows_match,
          std::format("copy_rows: '{}' ({}) holds the rows asked for", name, before.dtype));
    const h5::DatasetInfo info = h5::describe(copy);
    check(info.layout == h5::Layout::contiguous && info.filters.empty(),
          std::format("copy_rows: '{}' is contiguous", name));
  }
  {
    const h5::DatasetInfo big = h5::describe(h5::open_dataset(target.get(), "big_counter"));
    check(big.dtype == "int32" && !big.plain_little_endian,
          "copy_rows: a big-endian column stays big-endian");
    const std::vector<std::int64_t> values =
        h5::read_integers(h5::open_dataset(target.get(), "big_counter"));
    check(values.size() == order.size() && values[0] == 89 * 1000 - 7 && values[1] == 86 * 1000 - 7,
          "copy_rows: big-endian values read back");
    const std::vector<std::string> ids =
        h5::read_strings(h5::open_dataset(target.get(), "object_ids"));
    check(ids.size() == order.size() && ids[0] == "obj-0089-\xC3\xA9" && ids.back() == "obj-0005-\xC3\xA9",
          "copy_rows: strings follow their rows");
    const h5::DatasetInfo none = h5::describe(h5::open_dataset(target.get(), "no_rows"));
    check(none.dtype == "str" && none.shape == std::vector<hsize_t>{0}, "copy_rows: no rows");
    check(h5::read_string_attribute(h5::open_dataset(target.get(), "object_ids").get(), "source") ==
              std::optional<std::string>("tracker"),
          "copy_attributes: a dataset's attribute");
  }
  const std::vector<std::string> names = h5::attribute_names(source.get());
  check(h5::attribute_names(target.get()) == names, "copy_attributes: the same names");
  for (const std::string& name : names) {
    check(same(attribute_content(source.get(), name), attribute_content(target.get(), name)),
          std::format("copy_attributes: '{}' is the same", name));
  }
  check(h5::read_integer_attribute(target.get(), "height") == std::optional<std::int64_t>(12) &&
            h5::read_string_attribute(target.get(), "exporter") ==
                std::optional<std::string>("GeoLabeller 2.1"),
        "copy_attributes: values read back");
  {
    // An attribute that holds several values where one is read: refused, not
    // read into the room for one. (Written with the library itself.)
    const h5::File odd = h5::create_file(to_utf8(scratch / "array_attributes.h5"));
    const hsize_t four = 4;
    const hid_t space = H5Screate_simple(1, &four, nullptr);
    const std::int64_t numbers[4] = {1, 2, 3, 4};
    const hid_t integers =
        H5Acreate2(odd.get(), "version", H5T_STD_I64LE, space, H5P_DEFAULT, H5P_DEFAULT);
    const bool wrote_numbers = integers >= 0 && H5Awrite(integers, H5T_NATIVE_INT64, numbers) >= 0;
    const hid_t text_type = H5Tcopy(H5T_C_S1);
    H5Tset_size(text_type, 8);
    const char texts[4][8] = {"alpha", "beta", "gamma", "delta"};
    const hid_t strings = H5Acreate2(odd.get(), "format", text_type, space, H5P_DEFAULT, H5P_DEFAULT);
    const bool wrote_texts = strings >= 0 && H5Awrite(strings, text_type, texts) >= 0;
    H5Aclose(integers);
    H5Aclose(strings);
    H5Tclose(text_type);
    H5Sclose(space);
    check(wrote_numbers && wrote_texts, "array attributes: written");
    expect_error("an integer attribute that is an array", "is not a single integer",
                 [&] { (void)h5::read_integer_attribute(odd.get(), "version"); });
    expect_error("a string attribute that is an array", "is not a single string",
                 [&] { (void)h5::read_string_attribute(odd.get(), "format"); });
  }

  for (const char* name : {"palette", "notes"}) {
    check(same(dataset_content(h5::open_dataset(source.get(), name)),
               dataset_content(h5::open_dataset(target.get(), name))),
          std::format("copy_object: '{}' is the same", name));
  }
  check(h5::layout_text(h5::describe(h5::open_dataset(target.get(), "palette"))) ==
            h5::layout_text(h5::describe(h5::open_dataset(source.get(), "palette"))),
        "copy_object: a dataset keeps its layout");
  const h5::Group export_group = h5::open_group(target.get(), "export");
  check(h5::link_names(export_group.get()) == std::vector<std::string>{"nested", "settings"} &&
            h5::read_string_attribute(export_group.get(), "tool") ==
                std::optional<std::string>("GeoLabeller") &&
            h5::read_integers(h5::open_dataset(export_group.get(), "settings")) ==
                std::vector<std::int64_t>{3, 1, 4, 1, 5} &&
            h5::is_dataset(export_group.get(), "nested/deep"),
        "copy_object: a group with everything in it");

  // References and links.
  const h5::File refs = h5::open_file(to_utf8(fixtures / "u8_refs.h5"));
  check(h5::object_kind(refs.get(), "images") == h5::ObjectKind::dataset &&
            h5::object_kind(refs.get(), "alias") == h5::ObjectKind::dataset &&
            h5::object_kind(refs.get(), "dangling") == h5::ObjectKind::missing &&
            h5::object_kind(refs.get(), "never_there") == h5::ObjectKind::missing &&
            h5::object_kind(source.get(), "export") == h5::ObjectKind::group,
        "object_kind: datasets, a group, links that lead somewhere and nowhere");
  check(h5::describe(h5::open_dataset(refs.get(), "row_refs")).holds_references &&
            !h5::describe(h5::open_dataset(refs.get(), "plain")).holds_references,
        "describe: which datasets hold references");
  {
    const h5::File target2 = h5::create_file(to_utf8(scratch / "refs.h5"));
    const h5::AttributeCopy root = h5::copy_attributes(refs.get(), target2.get());
    check(root.copied == std::vector<std::string>{"kept"} &&
              root.skipped == std::vector<std::string>{"first_image"},
          "copy_attributes: a reference is left out and named");
    check(h5::attribute_names(target2.get()) == std::vector<std::string>{"kept"},
          "copy_attributes: only the plain attribute arrived");
  }
}

}  // namespace

// The room the decompressed chunks of a file's images get: enough for every
// chunk one image lies in, or a pass through the file decompresses them
// over and over.
void test_cache_rule() {
  constexpr std::size_t kMiB = std::size_t{1} << 20;
  const auto rule = mic::data::image_cache_bytes;
  check(rule(3072, 1) == 8 * kMiB, "cache: small chunks get 8 MiB");
  // h5py's (3750, 4, 4, 1) for 60,000 images of 32 x 32 x 3: twice over.
  check(rule(60000, 192) == 2 * 192 * 60000, "cache: twice the chunks of one image");
  check(rule(8 * kMiB, 1) == 32 * kMiB, "cache: four chunks at least");
  check(rule(kMiB, 100) == 200 * kMiB, "cache: twice over up to 256 MiB");
  check(rule(kMiB, 128) == 256 * kMiB, "cache: twice over at 256 MiB");
  check(rule(kMiB, 200) == 256 * kMiB, "cache: 256 MiB while that holds them once over");
  // h5py's (3125, 7, 14, 1) for 100,000 images of 224 x 224 x 3: 1536 chunks
  // of 306,250 bytes do not fit 256 MiB, and get their room once over.
  const std::size_t once = rule(306250, 1536);
  check(once >= 1536 * std::size_t{306250} && once < 1700 * std::size_t{306250},
         std::format("cache: the chunks of one image once over and a little ({} MiB)",
                     once / kMiB));
  check(rule(kMiB, 5000) == 1024 * kMiB, "cache: never more than 1 GiB");
}

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: mic_h5_test FIXTURE_DIR\n";
    return 2;
  }
  const fs::path fixtures = mic::util::to_path(argv[1]);
  const fs::path scratch = fixtures / "h5_test_scratch";
  try {
    h5::quiet_errors();
    fs::remove_all(scratch);
    fs::create_directories(scratch);
    test_lzf_streams();
    test_lzf_files(fixtures, scratch);
    test_pieces(scratch);
    test_copies(fixtures, scratch);
    test_cache_rule();
  } catch (const std::exception& error) {
    std::cout << "FAIL stopped by: " << error.what() << '\n';
    ++failures;
  }
  std::cout << std::format("{} checks, {} failed\n", checks, failures);
  return failures == 0 ? 0 : 1;
}
