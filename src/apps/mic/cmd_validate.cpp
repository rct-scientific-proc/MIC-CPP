// mic validate: check a dataset file against h5_format.md and summarise it.
#include "apps/mic/commands.h"

#include "data/snippet_file.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iostream>
#include <numeric>
#include <span>
#include <string>
#include <vector>

namespace mic::app {

namespace {

std::string storage_line(const data::Storage& storage) {
  if (storage.direct) {
    return std::format("{}, read straight from the file", storage.layout);
  }
  if (storage.direct_chunks) {
    return std::format("{}, a chunk per image, decoded by the thread that reads it",
                       storage.layout);
  }
  return std::format("{}, read through HDF5 one thread at a time ({})", storage.layout,
                     storage.why_not_direct);
}

// Reads every image of the file, in file order, and returns their checksum.
std::uint64_t checksum_all(const data::SnippetFile& file) {
  data::ImageReader reader = file.reader();
  const std::size_t image_bytes = file.image().bytes_per_image();
  const auto block =
      static_cast<std::int64_t>(std::max<std::size_t>(1, (std::size_t{8} << 20) / image_bytes));
  std::vector<std::int64_t> rows(static_cast<std::size_t>(block));
  std::vector<std::byte> pixels(rows.size() * image_bytes);
  std::uint64_t checksum = 0;
  for (std::int64_t first = 0; first < file.rows(); first += block) {
    const auto count = static_cast<std::size_t>(std::min(block, file.rows() - first));
    std::iota(rows.begin(), rows.begin() + static_cast<std::ptrdiff_t>(count), first);
    const std::span<std::byte> target(pixels.data(), count * image_bytes);
    reader.read(std::span<const std::int64_t>(rows.data(), count), target);
    for (std::size_t i = 0; i < count; ++i) {
      checksum += data::row_checksum(first + static_cast<std::int64_t>(i),
                                     target.subspan(i * image_bytes, image_bytes));
    }
  }
  return checksum;
}

}  // namespace

int run_validate(const ValidateOptions& options) {
  data::OpenOptions open_options;
  open_options.force_hdf5 = options.force_hdf5;
  const data::SnippetFile file = data::SnippetFile::open(options.path, open_options);

  std::int64_t removed = 0;
  for (const data::Split split : data::kSplits) {
    removed += file.counts(split).removed;
  }
  const auto genuine_classes = file.classes().size() - 1;

  std::cout << "dataset: " << file.path() << '\n';
  std::cout << std::format("  rows: {}", file.rows());
  if (removed > 0) {
    std::cout << std::format(" ({} removed by curation)", removed);
  }
  std::cout << '\n';
  std::cout << std::format("  classes: {} ({} genuine + {})\n", file.classes().size(),
                           genuine_classes, data::kHardNegativeName);
  for (const data::Split split : data::kSplits) {
    const data::SplitCounts& counts = file.counts(split);
    std::cout << std::format("  {}: {} genuine, {} hard negatives", data::split_name(split),
                             counts.genuine, counts.hard_negative);
    if (counts.removed > 0) {
      std::cout << std::format(" ({} removed)", counts.removed);
    }
    std::cout << '\n';
  }
  if (file.has_confidence()) {
    const auto& ratings = file.confidence_counts();
    std::int64_t rated = 0;
    std::string detail;
    for (int rating = 1; rating <= data::kConfidenceMax; ++rating) {
      const std::int64_t count = ratings[static_cast<std::size_t>(rating)];
      rated += count;
      detail += std::format("{}{}: {}", rating == 1 ? "" : ", ", rating, count);
    }
    std::cout << std::format("  confidence: {} rated genuine chips ({}), {} unrated\n", rated,
                             detail, ratings[0]);
  }

  const data::ImageFormat& image = file.image();
  const int network_channels = data::model_channels(image.channels);
  std::cout << std::format("  images: {}x{}, {}-channel {} -> {}-channel model input{}\n",
                           image.height, image.width, image.channels,
                           data::pixel_type_name(image.type), network_channels,
                           network_channels != 3
                               ? " (first convolution rebuilt for this band count)"
                               : "");
  std::cout << "  storage: " << storage_line(file.storage()) << '\n';
  if (const std::string warning = data::storage_warning(file); !warning.empty()) {
    std::cout << warning << '\n';
  }

  if (options.checksum) {
    const auto started = std::chrono::steady_clock::now();
    const std::uint64_t checksum = checksum_all(file);
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - started;
    const double megabytes =
        static_cast<double>(file.rows()) * static_cast<double>(image.bytes_per_image()) / 1e6;
    std::cout << std::format("  checksum: {:#018x} (all {} images read, {:.1f} MB in {:.2f} s)\n",
                             checksum, file.rows(), megabytes, elapsed.count());
  }
  std::cout << "valid\n";
  return 0;
}

}  // namespace mic::app
