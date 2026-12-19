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
// it wrote, then with their chunks damaged, which must fail cleanly. The
// chunks mic decodes itself, off the library's lock: the stages on buffers
// built here, then files of one image to a chunk under every filter, read by
// their chunks and through the library, on four threads at once, with a
// chunk damaged and with one never written. Files written here go to
// DIR/h5_test_scratch.
#include "h5_support.h"

#include "data/snippet_file.h"
#include "h5/h5.h"
#include "kit/snippets.h"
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
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace h5 = mic::h5;
namespace kit = mic::kit;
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

// ---- chunks read without the library ----------------------------------------------

std::span<std::byte> as_bytes(Bytes& bytes) {
  return {reinterpret_cast<std::byte*>(bytes.data()), bytes.size()};
}

// HDF5's shuffle, by its definition: byte b of every element, for each b in turn.
Bytes shuffled(const Bytes& data, std::size_t width) {
  const std::size_t count = data.size() / width;
  Bytes out(data.size());
  for (std::size_t i = 0; i < count; ++i) {
    for (std::size_t b = 0; b < width; ++b) {
      out[b * count + i] = data[i * width + b];
    }
  }
  return out;
}

struct Unpacked {
  bool ok = false;
  Bytes data;
};

// decode_chunk on a stored chunk, in buffers of the least size it asks for.
Unpacked unpack(const std::vector<h5::ChunkStage>& stages, std::uint32_t skipped,
                std::size_t width, const Bytes& stored, std::size_t size) {
  Bytes work(std::max(stored.size(), size));
  std::copy(stored.begin(), stored.end(), work.begin());
  Bytes spare(size);
  Unpacked out;
  out.data.resize(size);
  out.ok = h5::decode_chunk(stages, skipped, width, as_bytes(work), stored.size(),
                            as_bytes(spare), as_bytes(out.data));
  return out;
}

void test_chunk_stages() {
  using Stage = h5::ChunkStage;
  const auto stages_of = [](std::vector<H5Z_filter_t> ids) {
    h5::DatasetInfo info;
    info.filter_ids = std::move(ids);
    return h5::chunk_stages(info);
  };
  check(stages_of({}) == std::vector<Stage>{}, "stages: no filter is no stage");
  check(stages_of({H5Z_FILTER_SHUFFLE, H5Z_FILTER_DEFLATE}) ==
            std::vector<Stage>{Stage::shuffle, Stage::gzip},
        "stages: shuffle then gzip");
  check(stages_of({H5Z_FILTER_SHUFFLE, h5::kLzfFilter}) ==
            std::vector<Stage>{Stage::shuffle, Stage::lzf},
        "stages: shuffle then LZF");
  check(!stages_of({H5Z_FILTER_DEFLATE, h5::kLzfFilter}), "stages: two compressors are refused");
  check(!stages_of({H5Z_FILTER_DEFLATE, H5Z_FILTER_SHUFFLE}) &&
            !stages_of({H5Z_FILTER_SHUFFLE, h5::kLzfFilter, H5Z_FILTER_SHUFFLE}),
        "stages: a shuffle of compressed bytes is the library's to undo");
  check(!stages_of({H5Z_FILTER_DEFLATE, H5Z_FILTER_FLETCHER32}),
        "stages: a checksum is the library's to verify");
  check(!stages_of({H5Z_FILTER_SCALEOFFSET}), "stages: a filter mic cannot undo");
  check(!stages_of(std::vector<H5Z_filter_t>(33, H5Z_FILTER_SHUFFLE)),
        "stages: more stages than a chunk's mask has bits");

  std::mt19937 engine(11);
  bool all = true;
  for (const std::size_t width : {1U, 2U, 4U, 8U}) {
    for (const std::size_t count : {1U, 2U, 7U, 64U, 301U}) {
      // Runs and ramps, which LZF shrinks, with noise among them.
      Bytes data(width * count);
      for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<unsigned char>(i % 23 == 0 ? engine() : (i / 9) * 3);
      }
      const Bytes mixed = shuffled(data, width);
      const Bytes packed = compress(mixed);
      const std::vector<Stage> stages = {Stage::shuffle, Stage::lzf};
      // Every stage; LZF left out, as it is of a chunk it cannot shrink;
      // shuffle left out; both.
      all = all && unpack(stages, 0, width, packed, data.size()).data == data;
      all = all && unpack(stages, 0b10, width, mixed, data.size()).data == data;
      all = all && unpack(stages, 0b01, width, compress(data), data.size()).data == data;
      all = all && unpack(stages, 0b11, width, data, data.size()).data == data;
      all = all && unpack({Stage::shuffle}, 0, width, mixed, data.size()).data == data;
      all = all && unpack({Stage::shuffle, Stage::shuffle, Stage::lzf}, 0, width,
                          compress(shuffled(mixed, width)), data.size())
                           .data == data;
      all = all && unpack({}, 0, width, data, data.size()).data == data;
      for (const Unpacked& got :
           {unpack(stages, 0, width, packed, data.size()),
            unpack(stages, 0b11, width, data, data.size())}) {
        all = all && got.ok;
      }
      // What is not the chunk: a byte short, a byte long, a stream cut off,
      // a stream of another chunk's length.
      Bytes longer = data;
      longer.push_back(0);
      const Bytes shorter(data.begin(), data.end() - 1);
      all = all && !unpack(stages, 0b11, width, longer, data.size()).ok;
      all = all && !unpack(stages, 0b11, width, shorter, data.size()).ok;
      all = all && !unpack({Stage::shuffle}, 0, width, shorter, data.size()).ok;
      all = all && !unpack(stages, 0, width, compress(longer), data.size()).ok;
      all = all && !unpack(stages, 0, width, compress(shorter), data.size()).ok;
      all = all && !unpack(stages, 0, width, Bytes(packed.begin(), packed.end() - 1),
                           data.size())
                        .ok;
      all = all && !unpack({Stage::gzip}, 0, width, data, data.size()).ok;
    }
  }
  check(all, "chunks: 20 buffers through shuffle and LZF, whole and with stages left out");

  // Buffers too small to work in are refused, not overrun.
  Bytes work(64);
  Bytes small(63);
  Bytes out(64);
  check(!h5::decode_chunk({}, 0, 1, as_bytes(work), 65, as_bytes(work), as_bytes(out)),
        "chunks: more stored bytes than the buffer holds");
  check(!h5::decode_chunk({}, 0, 1, as_bytes(small), 63, as_bytes(work), as_bytes(out)),
        "chunks: a work buffer smaller than the image");
  check(!h5::decode_chunk({}, 0, 1, as_bytes(work), 64, as_bytes(small), as_bytes(out)),
        "chunks: a spare buffer smaller than the image");
}

// n snippets of h x w x c: flat images, noise, and ramps in turn, so that a
// compressor shrinks some chunks well and others hardly or not at all.
kit::Snippets chunk_snippets(std::size_t n, hsize_t h, hsize_t w, hsize_t c,
                             const std::string& dtype, bool big_endian, std::mt19937& engine) {
  kit::Snippets s;
  s.images.dtype = dtype;
  s.images.big_endian = big_endian;
  s.images.shape = {n, h, w, c};
  const std::size_t elements = h * w * c;
  for (std::size_t row = 0; row < n; ++row) {
    for (std::size_t e = 0; e < elements; ++e) {
      const std::size_t value =
          row % 3 == 0 ? 40 + row : row % 3 == 1 ? std::size_t{engine()} : e + row;
      kit::append_element(s.images.bytes, dtype, static_cast<std::uint8_t>(value & 0xFF),
                          static_cast<std::uint16_t>(row % 3 == 1 ? engine() % 257 : 0));
    }
    s.labels.push_back(0);
    s.gt.push_back(1);
    s.split.push_back(static_cast<std::uint8_t>(row % 3));
  }
  s.classes = {"thing", "hard_negative"};
  return s;
}

// Every row on its own in a shuffled order, then all of them in one call.
// False when an image is not the one the kit wrote.
bool reads_back(mic::data::ImageReader& reader, const kit::Snippets& s, std::mt19937& engine) {
  const std::size_t size = s.images.row_bytes();
  const std::size_t n = s.images.rows();
  std::vector<std::int64_t> order(n);
  std::iota(order.begin(), order.end(), std::int64_t{0});
  std::shuffle(order.begin(), order.end(), engine);
  std::vector<std::byte> image(size);
  bool same_bytes = true;
  for (const std::int64_t row : order) {
    reader.read(std::span<const std::int64_t>(&row, 1), image);
    same_bytes = same_bytes &&
                 std::memcmp(image.data(), s.images.bytes.data() + static_cast<std::size_t>(row) * size,
                             size) == 0;
  }
  std::sort(order.begin(), order.end());
  std::vector<std::byte> all(n * size);
  reader.read(order, all);
  return same_bytes && std::memcmp(all.data(), s.images.bytes.data(), all.size()) == 0;
}

void test_chunk_reads(const fs::path& fixtures, const fs::path& scratch) {
  using mic::data::ImageReader;
  using mic::data::OpenOptions;
  using mic::data::SnippetFile;
  namespace h5w = kit::h5w;
  std::mt19937 engine(5);
  constexpr std::size_t kRows = 24;
  constexpr hsize_t kHeight = 7;
  constexpr hsize_t kWidth = 9;

  struct Case {
    const char* name;
    const char* dtype;
    hsize_t channels;
    std::vector<hsize_t> chunk;
    int gzip;
    bool shuffle;
    bool fletcher32;
    bool big_endian;
    bool by_chunk;  // the readers take the chunks themselves
  };
  const std::vector<Case> cases = {
      {"gzip_u8", "uint8", 3, {1, 7, 9, 3}, 4, false, false, false, true},
      // Level 0 stores: every chunk is larger than its image.
      {"stored_u8", "uint8", 1, {1, 7, 9, 1}, 0, false, false, false, true},
      {"shuffle_gzip_u16", "uint16", 2, {1, 7, 9, 2}, 4, true, false, false, true},
      {"shuffle_gzip_f32", "float32", 4, {1, 7, 9, 4}, 6, true, false, false, true},
      {"gzip_f16", "float16", 3, {1, 7, 9, 3}, 1, false, false, false, true},
      {"shuffle_u16", "uint16", 3, {1, 7, 9, 3}, -1, true, false, false, true},
      {"plain_chunks_f32", "float32", 1, {1, 7, 9, 1}, -1, false, false, false, true},
      // Left to the library: a checksum to verify, several images to a
      // chunk, an image in several chunks, bytes to swap.
      {"gzip_fletcher32_u8", "uint8", 3, {1, 7, 9, 3}, 4, false, true, false, false},
      {"gzip_4_images_u8", "uint8", 3, {4, 7, 9, 3}, 4, false, false, false, false},
      {"gzip_pieces_u8", "uint8", 3, {1, 4, 9, 3}, 4, false, false, false, false},
      {"gzip_big_endian_u16", "uint16", 3, {1, 7, 9, 3}, 4, false, false, true, false},
  };
  for (const Case& c : cases) {
    const kit::Snippets s = [&] {
      kit::Snippets made =
          chunk_snippets(kRows, kHeight, kWidth, c.channels, c.dtype, c.big_endian, engine);
      made.layout.chunk = c.chunk;
      made.layout.gzip = c.gzip;
      made.layout.shuffle = c.shuffle;
      made.layout.fletcher32 = c.fletcher32;
      return made;
    }();
    const fs::path path = scratch / (std::string("chunks_") + c.name + ".h5");
    kit::write_snippets(path, s);
    const std::string label = std::string("chunks ") + c.name;

    const SnippetFile file = SnippetFile::open(to_utf8(path));
    check(file.storage().direct_chunks == c.by_chunk && !file.storage().direct,
          label + (c.by_chunk ? ": read by its chunks" : ": left to the library"));
    ImageReader reader = file.reader();
    check(reads_back(reader, s, engine), label + ": the images the kit wrote");
    check(reader.library_rows() == (c.by_chunk ? 0 : 2 * kRows),
          std::format("{}: {} images came through the library", label, reader.library_rows()));

    OpenOptions through_library;
    through_library.force_hdf5 = true;
    const SnippetFile forced = SnippetFile::open(to_utf8(path), through_library);
    ImageReader forced_reader = forced.reader();
    check(!forced.storage().direct_chunks && reads_back(forced_reader, s, engine) &&
              forced_reader.library_rows() == 2 * kRows,
          label + ": the same images through the library when asked");

    if (std::string(c.name) == "shuffle_gzip_u16") {
      // Readers on four threads at once, none of them in the library.
      std::vector<int> good(4, 0);
      std::vector<std::thread> threads;
      for (std::size_t t = 0; t < good.size(); ++t) {
        threads.emplace_back([&, t] {
          try {
            ImageReader mine = file.reader();
            std::mt19937 order(static_cast<unsigned>(100 + t));
            bool ok = true;
            for (int pass = 0; pass < 20; ++pass) {
              ok = ok && reads_back(mine, s, order);
            }
            good[t] = ok && mine.library_rows() == 0 ? 1 : 0;
          } catch (const std::exception&) {
            good[t] = 0;
          }
        });
      }
      for (std::thread& thread : threads) {
        thread.join();
      }
      check(std::count(good.begin(), good.end(), 1) == 4,
            label + ": four threads read it at once");
    }
  }

  // The kit's LZF file of one image to a chunk: LZF left some of its chunks
  // as they were, and those are read as they lie.
  {
    const std::string path = to_utf8(fixtures / "u8_lzf.h5");
    const SnippetFile file = SnippetFile::open(path);
    check(file.storage().direct_chunks, "chunks u8_lzf.h5: read by its chunks");
    ImageReader reader = file.reader();
    OpenOptions through_library;
    through_library.force_hdf5 = true;
    const SnippetFile forced = SnippetFile::open(path, through_library);
    ImageReader forced_reader = forced.reader();
    std::vector<std::byte> image(file.image().bytes_per_image());
    std::vector<std::byte> same_image(image.size());
    bool all = true;
    for (std::int64_t row = 0; row < file.rows(); ++row) {
      reader.read(std::span<const std::int64_t>(&row, 1), image);
      forced_reader.read(std::span<const std::int64_t>(&row, 1), same_image);
      all = all && image == same_image;
    }
    check(all && reader.library_rows() == 0 &&
              forced_reader.library_rows() == static_cast<std::uint64_t>(file.rows()),
          "chunks u8_lzf.h5: the images the library gives, without it");
  }

  // A damaged chunk is the library's to refuse, in its words; the rows
  // around it are read as before.
  for (const char* name : {"chunks_gzip_u8.h5", "chunks_shuffle_gzip_u16.h5", "u8_lzf.h5"}) {
    const bool kit_file = std::string(name) == "u8_lzf.h5";
    const fs::path source = (kit_file ? fixtures : scratch) / name;
    const fs::path copy = scratch / (std::string("damaged_") + name);
    fs::copy_file(source, copy, fs::copy_options::overwrite_existing);
    const std::vector<Chunk> chunks = chunks_of(to_utf8(source));
    // A chunk that went through its compressor: noise in its place is no stream.
    const auto hit = std::find_if(chunks.begin(), chunks.end(), [](const Chunk& chunk) {
      return chunk.mask == 0 && chunk.size >= 8;
    });
    check(hit != chunks.end(), std::format("damaged {}: a chunk to damage", name));
    if (hit == chunks.end()) {
      continue;
    }
    overwrite(copy, hit->address, Bytes(static_cast<std::size_t>(hit->size), 0xFF));

    const SnippetFile whole = SnippetFile::open(to_utf8(source));
    const SnippetFile damaged = SnippetFile::open(to_utf8(copy));
    ImageReader whole_reader = whole.reader();
    ImageReader reader = damaged.reader();
    std::vector<std::byte> image(whole.image().bytes_per_image());
    std::vector<std::byte> want(image.size());
    int refused = 0;
    bool worded = true;
    bool others = true;
    for (std::int64_t row = 0; row < whole.rows(); ++row) {
      whole_reader.read(std::span<const std::int64_t>(&row, 1), want);
      try {
        reader.read(std::span<const std::int64_t>(&row, 1), image);
        others = others && image == want;
      } catch (const std::exception& error) {
        ++refused;
        worded = worded && std::string(error.what()).find("cannot read rows") != std::string::npos;
      }
    }
    check(damaged.storage().direct_chunks && refused == 1 && worded && others &&
              reader.library_rows() == 0,
          std::format("damaged {}: {} row refused, the others as they were", name, refused));
  }

  // Float images are all read when the file is opened, to find a value
  // outside 0 to 1: a damaged chunk stops it there.
  {
    const fs::path source = scratch / "chunks_shuffle_gzip_f32.h5";
    const fs::path copy = scratch / "damaged_chunks_shuffle_gzip_f32.h5";
    fs::copy_file(source, copy, fs::copy_options::overwrite_existing);
    const Chunk last = chunks_of(to_utf8(source)).back();
    overwrite(copy, last.address, Bytes(static_cast<std::size_t>(last.size), 0xFF));
    expect_error("damaged chunks_shuffle_gzip_f32.h5", "cannot read rows",
                 [&] { SnippetFile::open(to_utf8(copy)); });
  }

  // A chunk that was never written reads as the fill value, which the
  // library knows and the readers do not.
  {
    const kit::Snippets s = chunk_snippets(6, 5, 4, 3, "uint8", false, engine);
    const fs::path path = scratch / "chunks_unwritten.h5";
    kit::write_snippets(path, s);
    constexpr hsize_t kMissing = 2;
    {
      const h5w::File file = h5w::reopen(to_utf8(path));
      h5w::remove(file.get(), "images");
      const std::vector<hsize_t> shape = {6, 5, 4, 3};
      const std::vector<hsize_t> chunk = {1, 5, 4, 3};
      const h5::Dataspace space(H5Screate_simple(4, shape.data(), nullptr));
      const h5::PropertyList plist(H5Pcreate(H5P_DATASET_CREATE));
      H5Pset_chunk(plist.get(), 4, chunk.data());
      H5Pset_deflate(plist.get(), 4);
      const std::uint8_t fill = 9;
      H5Pset_fill_value(plist.get(), H5T_NATIVE_UINT8, &fill);
      const h5::Dataset images(H5Dcreate2(file.get(), "images", H5T_STD_U8LE, space.get(),
                                          H5P_DEFAULT, plist.get(), H5P_DEFAULT));
      for (hsize_t row = 0; row < shape[0]; ++row) {
        if (row == kMissing) {
          continue;
        }
        const std::vector<hsize_t> start = {row, 0, 0, 0};
        H5Sselect_hyperslab(space.get(), H5S_SELECT_SET, start.data(), nullptr, chunk.data(),
                            nullptr);
        const h5::Dataspace memory(H5Screate_simple(4, chunk.data(), nullptr));
        if (H5Dwrite(images.get(), H5T_NATIVE_UINT8, memory.get(), space.get(), H5P_DEFAULT,
                     s.images.bytes.data() + row * s.images.row_bytes()) < 0) {
          h5::fail("cannot write a row of the unwritten-chunk file");
        }
      }
    }
    const SnippetFile file = SnippetFile::open(to_utf8(path));
    ImageReader reader = file.reader();
    const std::size_t size = s.images.row_bytes();
    std::vector<std::byte> image(size);
    bool written = true;
    bool filled = false;
    for (std::int64_t row = 0; row < file.rows(); ++row) {
      reader.read(std::span<const std::int64_t>(&row, 1), image);
      if (row == static_cast<std::int64_t>(kMissing)) {
        filled = std::all_of(image.begin(), image.end(),
                             [](std::byte value) { return value == std::byte{9}; });
      } else {
        written = written &&
                  std::memcmp(image.data(),
                              s.images.bytes.data() + static_cast<std::size_t>(row) * size,
                              size) == 0;
      }
    }
    check(file.storage().direct_chunks && written && filled && reader.library_rows() == 1,
          std::format("chunks: a chunk never written is the fill value, from the library "
                      "({} rows through it)",
                      reader.library_rows()));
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
    test_chunk_stages();
    test_chunk_reads(fixtures, scratch);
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
