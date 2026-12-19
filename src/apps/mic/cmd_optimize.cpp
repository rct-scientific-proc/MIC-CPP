// mic optimize-h5: rewrite a dataset file into the layout that loads fastest.
//
// Any file in the h5_format.md layout, whatever wrote it, comes out with its
// images contiguous, uncompressed and little-endian, so that every image is
// one read at a known place in the file (data/rewrite.h has the whole list of
// what travels along). The output is written beside its final name as
// <OUT>.part, checked, and only then renamed into place: a run that fails or
// is interrupted never leaves a file that looks finished.
#include "apps/mic/commands.h"

#include "data/rewrite.h"
#include "data/snippet_file.h"
#include "engine/resize.h"
#include "util/path.h"
#include "util/text.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace mic::app {

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

// The input size networks take unless a run asks for another.
constexpr std::int64_t kDefaultInputSize = 224;

double seconds_since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

// Single images read at random rows, per second: how training reads a file.
// The same rows for every file of the same length; at most one second, which
// a file with compressed chunks of thousands of images does use up.
double random_reads_per_second(const data::SnippetFile& file) {
  const std::int64_t rows = file.rows();
  if (rows == 0) {
    return 0.0;
  }
  data::ImageReader reader = file.reader();
  std::vector<std::byte> image(file.image().bytes_per_image());
  std::mt19937_64 random(0);
  std::uniform_int_distribution<std::int64_t> pick(0, rows - 1);
  const std::int64_t wanted = std::min<std::int64_t>(512, rows);
  const Clock::time_point start = Clock::now();
  std::int64_t done = 0;
  while (done < wanted) {
    const std::int64_t row = pick(random);
    reader.read(std::span<const std::int64_t>(&row, 1), image);
    ++done;
    if (seconds_since(start) > 1.0) {
      break;
    }
  }
  return static_cast<double>(done) / std::max(seconds_since(start), 1e-9);
}

std::string join(const std::vector<std::string>& items) {
  std::string out;
  for (const std::string& item : items) {
    out += out.empty() ? "" : ", ";
    out += item;
  }
  return out;
}

std::string megabytes(std::uintmax_t bytes) {
  return std::format("{:.1f} MB", static_cast<double>(bytes) / 1e6);
}

std::string storage_text(const data::Storage& storage) {
  return storage.layout +
         (storage.direct          ? ", read straight from the file"
          : storage.direct_chunks ? ", a chunk per image, decoded by the thread that reads it"
                                  : ", read through HDF5");
}

void remove_quietly(const fs::path& path) {
  std::error_code ignored;
  fs::remove(path, ignored);
}

}  // namespace

int run_optimize(const OptimizeOptions& options) {
  const fs::path input = util::to_path(options.input);
  const fs::path output = util::to_path(options.output);
  fs::path part = output;
  part += ".part";
  const std::string part_name = util::to_utf8(part);

  // The input is read while the output is written, so they cannot be one
  // file - nor can the input be the temporary name the output is written to.
  {
    std::error_code ignored;
    if (fs::equivalent(input, output, ignored)) {
      throw std::runtime_error(std::format(
          "the output is the input file ({}): give another name, the input is read while "
          "the output is written",
          options.input));
    }
    if (fs::equivalent(input, part, ignored)) {
      throw std::runtime_error(std::format(
          "the output is written to {} before it is renamed, and that is the input file: "
          "give another output name",
          part_name));
    }
    if (fs::is_directory(output, ignored)) {
      throw std::runtime_error(
          std::format("{} is a directory: name the file to write", options.output));
    }
  }

  data::RewriteOptions rewrite_options;
  rewrite_options.input = options.input;
  rewrite_options.resize = options.resize;
  rewrite_options.gzip = options.compression == "gzip";
  rewrite_options.gzip_level = options.gzip_level;
  rewrite_options.drop_removed = options.drop_removed;
  rewrite_options.sort_split = options.sort_split;
  rewrite_options.batch_size = options.batch_size;
  data::Rewrite rewrite(rewrite_options);
  const data::RewritePlan& plan = rewrite.plan();
  const data::ImageFormat& stored = plan.image_in;
  const data::ImageFormat& image = plan.image_out;

  std::cout << std::format("{}: {} images, {}x{}x{} {}, {}\n", options.input,
                           util::group_digits(plan.rows_in), stored.height, stored.width,
                           stored.channels, data::pixel_type_name(stored.type),
                           storage_text(rewrite.source().storage()));
  if (options.drop_removed) {
    if (plan.dropped > 0) {
      std::cout << std::format(
          "dropping {} removed snippet(s); {} remain (the output carries no 'removed' "
          "dataset)\n",
          util::group_digits(plan.dropped), util::group_digits(plan.rows_out));
    } else {
      std::cout << "--drop-removed: no snippet is flagged removed\n";
    }
  }
  if (options.sort_split) {
    std::cout << std::format("grouping rows by split: train {}, validate {}, test {}\n",
                             util::group_digits(plan.split_rows[0]),
                             util::group_digits(plan.split_rows[1]),
                             util::group_digits(plan.split_rows[2]));
  }

  std::optional<engine::BatchResizer> resizer;
  if (plan.resizing) {
    const double before = static_cast<double>(stored.bytes_per_image());
    const double after = static_cast<double>(image.bytes_per_image());
    if (after > before) {
      const double rows = static_cast<double>(plan.rows_out);
      std::cout << std::format(
          "WARNING: resizing {}x{} -> {}x{} INFLATES the data {:.1f}x ({:.0f} MB -> {:.0f} MB "
          "uncompressed). Resizing ahead of time pays off only when the stored images are "
          "larger than the size trained at; for smaller ones keep the stored size and let "
          "training resize.\n",
          stored.height, stored.width, image.height, image.width, after / before,
          rows * before / 1e6, rows * after / 1e6);
    }
    resizer.emplace(stored, image.height, image.width, options.device);
    std::cout << std::format("resizing {}x{} -> {}x{} on {} (bilinear, antialiased)\n",
                             stored.height, stored.width, image.height, image.width,
                             resizer->device());
  } else if (options.resize > 0) {
    std::cout << std::format("the images are already {}x{}: nothing to resize\n", stored.height,
                             stored.width);
  }

  {
    std::string line = "carried: " + join(plan.carried);
    if (plan.mask_table) {
      if (plan.masks_out == plan.masks_in) {
        line += std::format("; {} masks (row keys remapped)", util::group_digits(plan.masks_out));
      } else {
        line += std::format("; {} of {} masks (row keys remapped; the rest belong to no "
                            "remaining image)",
                            util::group_digits(plan.masks_out),
                            util::group_digits(plan.masks_in));
      }
    }
    if (plan.attributes > 0) {
      line += std::format("; {} attribute{}", plan.attributes, plan.attributes == 1 ? "" : "s");
    }
    std::cout << line << '\n';
  }
  if (!plan.copied.empty()) {
    std::cout << "copied unchanged (not aligned to the image rows): " << join(plan.copied)
              << '\n';
  }
  if (!plan.not_carried.empty()) {
    std::cout << "NOT carried: " << join(plan.not_carried) << '\n';
  }
  std::cout.flush();

  if (const fs::path parent = output.parent_path(); !parent.empty()) {
    fs::create_directories(parent);
  }

  // A line every few seconds once a run is long enough to want one.
  const Clock::time_point started = Clock::now();
  double last_report = 0.0;
  const double megabytes_per_image = static_cast<double>(image.bytes_per_image()) / 1e6;
  const data::RewriteProgress progress = [&](std::int64_t done, std::int64_t total) {
    const double elapsed = seconds_since(started);
    if (!options.progress || elapsed - last_report < 5.0 || done == total) {
      return;
    }
    last_report = elapsed;
    std::cerr << std::format("  {} / {} images ({:.0f}%), {:.0f} MB/s\n", util::group_digits(done),
                             util::group_digits(total),
                             100.0 * static_cast<double>(done) / static_cast<double>(total),
                             static_cast<double>(done) * megabytes_per_image / elapsed);
  };
  data::ImageResizer resize;
  if (resizer) {
    resize = [&resizer](std::span<const std::byte> in, std::size_t count,
                        std::span<std::byte> out) { (*resizer)(in, count, out); };
  }

  data::RewriteResult result;
  try {
    result = rewrite.run(part_name, resize, progress);
  } catch (...) {
    remove_quietly(part);
    throw;
  }
  const double write_seconds = seconds_since(started);
  if (!result.attributes_skipped.empty()) {
    std::cout << "NOT carried: attribute" << (result.attributes_skipped.size() == 1 ? " " : "s ")
              << join(result.attributes_skipped) << " (references into the input file)\n";
  }

  // The output must itself pass the check every reader makes, and hold what
  // was planned, before it takes its name.
  double new_speed = 0.0;
  std::string new_storage;
  try {
    const data::SnippetFile written = data::SnippetFile::open(part_name);
    const data::ImageFormat& got = written.image();
    if (written.rows() != plan.rows_out || got.height != image.height ||
        got.width != image.width || got.channels != image.channels || got.type != image.type) {
      throw std::runtime_error("it does not hold the images that were written");
    }
    if (!rewrite_options.gzip && !written.storage().direct) {
      throw std::runtime_error("its images cannot be read straight from the file (" +
                               written.storage().why_not_direct + ")");
    }
    new_speed = random_reads_per_second(written);
    new_storage = storage_text(written.storage());
  } catch (const std::exception& error) {
    remove_quietly(part);
    throw std::runtime_error(std::format(
        "the rewritten file failed its check and was deleted: {}", error.what()));
  }
  const double old_speed = random_reads_per_second(rewrite.source());
  const std::uintmax_t old_size = fs::file_size(input);
  const std::uintmax_t new_size = fs::file_size(part);

  {
    std::error_code error;
    fs::rename(part, output, error);
    if (error) {
      throw std::runtime_error(std::format(
          "the rewritten file is complete at {} but could not be renamed to {}: {}", part_name,
          options.output, error.message()));
    }
  }

  const double megabytes_written =
      static_cast<double>(plan.rows_out) * megabytes_per_image;
  std::cout << std::format("wrote {} images, {}x{}x{} {}, {} ({:.1f} s, {:.0f} MB/s)\n",
                           util::group_digits(plan.rows_out), image.height, image.width,
                           image.channels, data::pixel_type_name(image.type), new_storage,
                           write_seconds, megabytes_written / std::max(write_seconds, 1e-9));
  std::cout << std::format("{}: {}, {} random reads/s\n", options.input, megabytes(old_size),
                           util::group_digits(static_cast<std::int64_t>(old_speed)));
  std::cout << std::format("{}: {}, {} random reads/s ({:.1f}x)\n", options.output,
                           megabytes(new_size),
                           util::group_digits(static_cast<std::int64_t>(new_speed)),
                           new_speed / std::max(old_speed, 1e-9));
  if (plan.resizing && image.height == kDefaultInputSize) {
    std::cout << std::format(
        "the images now have the default model input size ({0}x{0}): training and "
        "evaluation at that size skip their resize for this file\n",
        kDefaultInputSize);
  }
  return 0;
}

}  // namespace mic::app
