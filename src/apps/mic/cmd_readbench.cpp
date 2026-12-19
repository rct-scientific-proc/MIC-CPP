// mic readbench: how fast batches of one split come off the disk.
//
// It measures the reading side on its own - the file, the reader threads and
// the batch assembly - with no GPU work, so the number is the ceiling the
// training loop's data supply has to stay under.
#include "apps/mic/commands.h"

#include "data/batch_loader.h"
#include "data/snippet_file.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace mic::app {

int run_readbench(const ReadBenchOptions& options) {
  data::OpenOptions open_options;
  open_options.force_hdf5 = options.force_hdf5;
  const data::SnippetFile file = data::SnippetFile::open(options.path, open_options);

  std::vector<std::int64_t> rows;
  if (options.split == "all") {
    const auto removed = file.removed();
    for (std::int64_t row = 0; row < file.rows(); ++row) {
      if (removed[static_cast<std::size_t>(row)] == 0) {
        rows.push_back(row);
      }
    }
  } else {
    rows = file.split_rows(data::parse_split(options.split));
  }

  const data::ImageFormat& image = file.image();
  const std::size_t image_bytes = image.bytes_per_image();
  const double megabytes = static_cast<double>(rows.size()) * static_cast<double>(image_bytes) / 1e6;
  const data::Storage& storage = file.storage();

  data::LoaderOptions loader_options;
  loader_options.batch_size = options.batch;
  loader_options.threads = options.threads;
  loader_options.prefetch = options.prefetch;
  const int read_ahead = options.threads == 0
                             ? 0
                             : (options.prefetch > 0 ? options.prefetch : options.threads);

  std::cout << "dataset: " << file.path() << '\n';
  std::cout << std::format("  {}: {} images, {}x{}x{} {} ({} bytes each, {:.1f} MB per epoch)\n",
                           options.split, rows.size(), image.height, image.width, image.channels,
                           data::pixel_type_name(image.type), image_bytes, megabytes);
  std::cout << std::format("  storage: {}, {}\n", storage.layout,
                           storage.direct          ? "read straight from the file"
                           : storage.direct_chunks ? "a chunk per image, decoded by the thread "
                                                     "that reads it"
                                                   : "read through HDF5 one thread at a time");
  if (const std::string warning = data::storage_warning(file); !warning.empty()) {
    std::cout << warning << '\n';
  }
  std::cout << std::format("  batch {}, {} threads, {} batches read ahead, {}{}\n", options.batch,
                           options.threads, read_ahead, options.order,
                           options.checksum ? " (times include the checksum)" : "");
  if (rows.empty()) {
    std::cout << "  nothing to read\n";
    return 0;
  }

  data::BatchLoader loader(file, loader_options);
  double best_rate = 0.0;
  for (int epoch = 0; epoch < options.epochs; ++epoch) {
    std::vector<std::int64_t> order = rows;
    if (options.order == "shuffled") {
      std::mt19937_64 random(options.seed + static_cast<std::uint64_t>(epoch));
      std::shuffle(order.begin(), order.end(), random);
    }
    // The loader takes the list; the checksum needs each batch's rows after.
    const std::vector<std::int64_t> delivered = options.checksum ? order : std::vector<std::int64_t>{};

    const auto started = std::chrono::steady_clock::now();
    loader.start(std::move(order));
    std::uint64_t checksum = 0;
    std::size_t images = 0;
    data::Batch batch;
    while (loader.next(batch)) {
      images += batch.count;
      if (options.checksum) {
        for (std::size_t i = 0; i < batch.count; ++i) {
          checksum += data::row_checksum(delivered[batch.first + i],
                                         batch.pixels.subspan(i * image_bytes, image_bytes));
        }
      }
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - started;
    const double seconds = std::max(elapsed.count(), 1e-9);
    const double rate = static_cast<double>(images) / seconds;
    best_rate = std::max(best_rate, rate);
    std::cout << std::format("epoch {}: {:.3f} s  {:.0f} images/s  {:.1f} MB/s", epoch, seconds,
                             rate, megabytes / seconds);
    if (options.checksum) {
      std::cout << std::format("  checksum {:#018x}", checksum);
    }
    std::cout << std::endl;
  }
  std::cout << std::format("best: {:.0f} images/s\n", best_rate);
  return 0;
}

}  // namespace mic::app
