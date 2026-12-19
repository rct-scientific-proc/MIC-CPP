// Tests of the batch loader that no mic subcommand reaches: abandoning an
// epoch part-way, a read error on a worker thread, destruction while reading.
//
//   mic_loader_test <fixtures>/u8_rgb.h5
//
// The file is one of those cpp/tests/make_fixtures.py writes. Every batch is
// compared byte for byte with a plain ImageReader read of the same rows.
#include "data/batch_loader.h"
#include "data/snippet_file.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using mic::data::Batch;
using mic::data::BatchLoader;
using mic::data::LoaderOptions;
using mic::data::SnippetFile;

int failures = 0;

void expect(bool condition, const std::string& what) {
  if (!condition) {
    ++failures;
    std::cout << "FAIL " << what << '\n';
  }
}

std::vector<std::byte> read_plain(const SnippetFile& file, const std::vector<std::int64_t>& rows) {
  std::vector<std::byte> pixels(rows.size() * file.image().bytes_per_image());
  mic::data::ImageReader reader = file.reader();
  reader.read(rows, pixels);
  return pixels;
}

// Runs what is left of the loader's epoch and checks it against `rows`,
// starting at batch `from`.
void expect_epoch(BatchLoader& loader, const SnippetFile& file,
                  const std::vector<std::int64_t>& rows, const LoaderOptions& options,
                  std::size_t from, const std::string& what) {
  const std::size_t image_bytes = file.image().bytes_per_image();
  const std::vector<std::byte> want = read_plain(file, rows);
  std::size_t index = from;
  std::size_t images = from * options.batch_size;
  Batch batch;
  while (loader.next(batch)) {
    const std::size_t count = std::min(options.batch_size, rows.size() - images);
    expect(batch.index == index, what + ": batch index");
    expect(batch.first == images, what + ": batch first");
    expect(batch.count == count, what + ": batch count");
    expect(batch.pixels.size() == count * image_bytes &&
               std::memcmp(batch.pixels.data(), want.data() + images * image_bytes,
                           batch.pixels.size()) == 0,
           what + ": batch " + std::to_string(index) + " pixels");
    ++index;
    images += batch.count;
  }
  const std::size_t full = rows.size() / options.batch_size;
  const std::size_t all = (rows.size() + options.batch_size - 1) / options.batch_size;
  expect(index == (options.drop_last ? full : all), what + ": number of batches");
  expect(loader.batch_count() == index, what + ": batch_count()");
  expect(!loader.next(batch), what + ": next() after the end");
}

void run(const std::string& path, bool force_hdf5) {
  const std::string mode = force_hdf5 ? "hdf5" : "direct";
  mic::data::OpenOptions open_options;
  open_options.force_hdf5 = force_hdf5;
  const SnippetFile file = SnippetFile::open(path, open_options);
  expect(file.storage().direct != force_hdf5, mode + ": read path");

  std::vector<std::int64_t> rows(static_cast<std::size_t>(file.rows()));
  std::iota(rows.begin(), rows.end(), std::int64_t{0});
  std::vector<std::int64_t> reversed(rows.rbegin(), rows.rend());
  // A mix of runs and jumps: every third row, then the rest.
  std::vector<std::int64_t> mixed;
  for (std::size_t i = 0; i < rows.size(); i += 3) {
    mixed.push_back(rows[i]);
  }
  for (std::size_t i = 0; i < rows.size(); ++i) {
    if (i % 3 != 0) {
      mixed.push_back(rows[i]);
    }
  }

  for (const int threads : {0, 1, 3, 8}) {
    for (const bool drop_last : {false, true}) {
      LoaderOptions options;
      options.batch_size = 7;
      options.threads = threads;
      options.prefetch = threads == 8 ? 2 : 0;
      options.drop_last = drop_last;
      const std::string what =
          mode + " threads " + std::to_string(threads) + (drop_last ? " drop_last" : "");
      BatchLoader loader(file, options);

      Batch batch;
      expect(!loader.next(batch), what + ": next() before start()");
      loader.start({});
      expect(!loader.next(batch), what + ": empty epoch");

      loader.start(rows);
      expect_epoch(loader, file, rows, options, 0, what + " in order");
      loader.start(mixed);
      expect_epoch(loader, file, mixed, options, 0, what + " mixed");

      // Abandon an epoch after `taken` batches, at every point of it, and
      // check that the next epoch is complete and correct.
      const std::size_t batches = (rows.size() + options.batch_size - 1) / options.batch_size;
      for (std::size_t taken = 0; taken <= batches; ++taken) {
        loader.start(rows);
        for (std::size_t i = 0; i < taken; ++i) {
          loader.next(batch);
        }
        loader.start(reversed);
        expect_epoch(loader, file, reversed, options, 0,
                     what + " after abandoning at " + std::to_string(taken));
      }

      // A row past the end of the file, in the third batch: the first two
      // arrive, the third throws, and the loader works again afterwards.
      std::vector<std::int64_t> broken = rows;
      broken[2 * options.batch_size + 3] = file.rows() + 5;
      loader.start(broken);
      bool threw = false;
      std::size_t delivered = 0;
      try {
        while (loader.next(batch)) {
          ++delivered;
        }
      } catch (const std::out_of_range&) {
        threw = true;
      }
      expect(threw && delivered == 2, what + ": read error reaches next() at the third batch");
      threw = false;
      try {
        loader.next(batch);
      } catch (const std::out_of_range&) {
        threw = true;
      }
      // With no threads the batch is simply tried again; with threads the
      // epoch is over and the error is reported again.
      expect(threw, what + ": the error is reported again");
      loader.start(rows);
      expect_epoch(loader, file, rows, options, 0, what + " after an error");

      // Destroyed with an epoch under way.
      loader.start(mixed);
      loader.next(batch);
    }
  }
}

// Memory the caller supplies (the engine hands out page-locked buffers this
// way): every batch must lie in the buffer the loader names, and nothing may
// be written past its end.
void run_buffers(const std::string& path) {
  const SnippetFile file = SnippetFile::open(path);
  const std::vector<std::int64_t> rows = file.split_rows(mic::data::Split::train);
  const std::size_t image_bytes = file.image().bytes_per_image();
  const std::size_t guard = 32;

  for (const int threads : {0, 3}) {
    const std::string what = "caller's buffers, threads " + std::to_string(threads);
    std::vector<std::vector<std::byte>> memory;
    std::vector<std::size_t> asked;
    LoaderOptions options;
    options.batch_size = 9;
    options.threads = threads;
    options.prefetch = 2;
    options.allocate = [&](std::size_t index, std::size_t bytes) {
      asked.push_back(index);
      memory.emplace_back(bytes + guard, std::byte{0x5A});
      return memory.back().data();
    };
    {
      BatchLoader loader(file, options);
      const std::size_t buffers = threads == 0 ? 1 : 3;
      expect(loader.buffer_count() == buffers && memory.size() == buffers,
             what + ": one request per buffer");
      for (std::size_t i = 0; i < asked.size(); ++i) {
        expect(asked[i] == i && memory[i].size() == options.batch_size * image_bytes + guard,
               what + ": buffers are asked for in order, a full batch each");
      }
      for (int epoch = 0; epoch < 2; ++epoch) {
        loader.start(rows);
        Batch batch;
        while (loader.next(batch)) {
          expect(batch.buffer < memory.size() &&
                     batch.pixels.data() == memory[batch.buffer].data(),
                 what + ": the batch lies in the buffer it names");
          const std::vector<std::int64_t> part(
              rows.begin() + static_cast<std::ptrdiff_t>(batch.first),
              rows.begin() + static_cast<std::ptrdiff_t>(batch.first + batch.count));
          const std::vector<std::byte> want = read_plain(file, part);
          expect(batch.pixels.size() == want.size() &&
                     std::memcmp(batch.pixels.data(), want.data(), want.size()) == 0,
                 what + ": batch " + std::to_string(batch.index) + " content");
        }
      }
    }
    for (const std::vector<std::byte>& buffer : memory) {
      expect(std::all_of(buffer.end() - static_cast<std::ptrdiff_t>(guard), buffer.end(),
                         [](std::byte b) { return b == std::byte{0x5A}; }),
             what + ": nothing written past a buffer's end");
    }
  }

  LoaderOptions options;
  options.allocate = [](std::size_t, std::size_t) -> std::byte* { return nullptr; };
  bool threw = false;
  try {
    const BatchLoader loader(file, options);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect(threw, "an allocator that returns no memory is refused");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cout << "usage: mic_loader_test <fixtures>/u8_rgb.h5\n";
    return 2;
  }
  try {
    run(argv[1], false);
    run(argv[1], true);
    run_buffers(argv[1]);
  } catch (const std::exception& error) {
    std::cout << "FAIL unexpected exception: " << error.what() << '\n';
    return 1;
  }
  if (failures != 0) {
    std::cout << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "loader tests passed\n";
  return 0;
}
