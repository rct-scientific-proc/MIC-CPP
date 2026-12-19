// `mic optimize-h5`, end to end.
//
//   mic_optimize_test DIR
//
// DIR holds the dataset files mic_make_fixtures wrote, and expected.json:
// what each valid one holds, worked out by the kit from the arrays it wrote.
//
//   every valid file    rewritten with no option: the same rows, classes,
//                       counts and image checksum as the kit computed for
//                       the input, now contiguous and read straight from the
//                       file; then purged and grouped by split, against a row
//                       order worked out here from the input's own columns.
//                       Everything else in the file is walked and compared:
//                       per-image datasets of every element type follow the
//                       rows, the rest is unchanged, attributes arrive, the
//                       mask table is re-keyed.
//   the cases           20 sets of options over the files (optimize_cases):
//                       rows, columns and everything carried as above;
//                       resized images against the kit's plain-loop resize
//                       (tests/kit/oracle_resize.h), rounded as the type is.
//                       With CUDA the resizes run there too.
//   options, refusals   gzip, sizes, the temporary file, what is left behind
//                       by a run that is refused.
//
// mic's outputs go to DIR/optimize_out.
#include "cli_support.h"
#include "h5_support.h"

#include "data/rewrite.h"
#include "data/snippet_file.h"
#include "h5/h5.h"
#include "kit/oracle_resize.h"
#include "util/path.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace h5 = mic::h5;
namespace data = mic::data;
using Json = nlohmann::json;
using mic::util::to_utf8;
using namespace mic::test;  // NOLINT: the helpers of cli_support.h and h5_support.h

int checks = 0;

// Counts a check; a false one joins the list of problems.
void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    fail(what);
  }
}

// ---- a dataset file in memory ----------------------------------------------------

struct Loaded {
  std::int64_t rows = 0;
  data::ImageFormat image;
  data::Storage storage;
  std::vector<std::string> classes;
  std::vector<std::int32_t> labels;
  std::vector<std::uint8_t> split;
  std::vector<std::uint8_t> genuine;
  std::vector<std::uint8_t> removed;
  bool has_confidence = false;
  std::vector<std::uint8_t> confidence;
  std::array<data::SplitCounts, 3> counts{};
  std::vector<std::byte> pixels;  // every image, as stored, little-endian
  std::uint64_t checksum = 0;
  std::string warning;
};

Loaded load(const std::string& path) {
  const data::SnippetFile file = data::SnippetFile::open(path);
  Loaded out;
  out.rows = file.rows();
  out.image = file.image();
  out.storage = file.storage();
  out.classes = file.classes();
  out.labels.assign(file.labels().begin(), file.labels().end());
  out.split.assign(file.split().begin(), file.split().end());
  out.genuine.assign(file.genuine().begin(), file.genuine().end());
  out.removed.assign(file.removed().begin(), file.removed().end());
  out.has_confidence = file.has_confidence();
  out.confidence.assign(file.confidence().begin(), file.confidence().end());
  for (const data::Split split : data::kSplits) {
    out.counts[static_cast<std::size_t>(split)] = file.counts(split);
  }
  out.warning = data::storage_warning(file);
  const std::size_t bytes = out.image.bytes_per_image();
  out.pixels.resize(static_cast<std::size_t>(out.rows) * bytes);
  std::vector<std::int64_t> rows(static_cast<std::size_t>(out.rows));
  for (std::size_t i = 0; i < rows.size(); ++i) {
    rows[i] = static_cast<std::int64_t>(i);
  }
  data::ImageReader reader = file.reader();
  reader.read(rows, out.pixels);
  for (std::size_t i = 0; i < rows.size(); ++i) {
    out.checksum += data::row_checksum(
        rows[i], std::span<const std::byte>(out.pixels.data() + i * bytes, bytes));
  }
  return out;
}

float half_to_float(std::uint16_t half) {
  const int exponent = (half >> 10) & 0x1F;
  const int mantissa = half & 0x3FF;
  const float sign = (half & 0x8000) != 0 ? -1.0F : 1.0F;
  if (exponent == 0) {
    return sign * std::ldexp(static_cast<float>(mantissa), -24);
  }
  if (exponent == 31) {
    return mantissa == 0 ? sign * std::numeric_limits<float>::infinity()
                         : std::numeric_limits<float>::quiet_NaN();
  }
  return sign * std::ldexp(static_cast<float>(mantissa + 1024), exponent - 25);
}

// Pixel `index` of a file's images, as a number.
double pixel(const Loaded& file, std::size_t index) {
  const std::byte* at = file.pixels.data() + index * data::pixel_bytes(file.image.type);
  switch (file.image.type) {
    case data::PixelType::uint8:
      return static_cast<double>(std::to_integer<unsigned>(*at));
    case data::PixelType::uint16: {
      std::uint16_t value = 0;
      std::memcpy(&value, at, sizeof value);
      return value;
    }
    case data::PixelType::float16: {
      std::uint16_t value = 0;
      std::memcpy(&value, at, sizeof value);
      return half_to_float(value);
    }
    case data::PixelType::float32: {
      float value = 0.0F;
      std::memcpy(&value, at, sizeof value);
      return value;
    }
  }
  return 0.0;
}

bool same_format(const data::ImageFormat& a, const data::ImageFormat& b) {
  return a.height == b.height && a.width == b.width && a.channels == b.channels &&
         a.type == b.type;
}

// ---- what a rewrite must do to the rows --------------------------------------------

// The input row of each output row, from the input's own columns.
std::vector<std::int64_t> expected_order(const Loaded& in, bool drop_removed, bool sort_split) {
  std::vector<std::int64_t> order;
  for (std::int64_t row = 0; row < in.rows; ++row) {
    if (!drop_removed || in.removed[static_cast<std::size_t>(row)] == 0) {
      order.push_back(row);
    }
  }
  if (sort_split) {
    std::vector<std::int64_t> grouped;
    for (std::uint8_t split = 0; split < 3; ++split) {
      for (const std::int64_t row : order) {
        if (in.split[static_cast<std::size_t>(row)] == split) {
          grouped.push_back(row);
        }
      }
    }
    order = std::move(grouped);
  }
  return order;
}

// The columns every reader uses, and the images when they were not resized.
void check_rows(const std::string& label, const Loaded& in, const Loaded& out,
                const std::vector<std::int64_t>& order, bool dropped, bool images_too) {
  check(out.rows == static_cast<std::int64_t>(order.size()),
        std::format("{}: {} rows, expected {}", label, out.rows, order.size()));
  if (out.rows != static_cast<std::int64_t>(order.size())) {
    return;
  }
  check(out.classes == in.classes, label + ": the class list");
  check(out.has_confidence == in.has_confidence, label + ": the confidence column is carried");
  bool columns = true;
  bool confidence = true;
  bool removed = true;
  for (std::size_t i = 0; i < order.size(); ++i) {
    const auto row = static_cast<std::size_t>(order[i]);
    columns = columns && out.labels[i] == in.labels[row] && out.split[i] == in.split[row] &&
              out.genuine[i] == in.genuine[row];
    confidence = confidence && (!in.has_confidence || !out.has_confidence ||
                                out.confidence[i] == in.confidence[row]);
    removed = removed && out.removed[i] == (dropped ? 0 : in.removed[row]);
  }
  check(columns, label + ": labels, gt and split follow the rows");
  check(confidence, label + ": confidence follows the rows");
  check(removed, label + ": the removed flags");
  if (images_too) {
    const std::size_t bytes = in.image.bytes_per_image();
    bool identical = same_format(in.image, out.image);
    for (std::size_t i = 0; identical && i < order.size(); ++i) {
      identical = std::memcmp(out.pixels.data() + i * bytes,
                              in.pixels.data() + static_cast<std::size_t>(order[i]) * bytes,
                              bytes) == 0;
    }
    check(identical, label + ": every image is the stored image of its row, bit for bit");
  }
}

// ---- everything else in the file ---------------------------------------------------

bool is_mask_name(const std::string& name) {
  return name == "mask_pixels" || name == "mask_sample" || name == "mask_names";
}

// The attributes of `in` arrived on `out`, bar those holding references and
// those in `changed`, whose expected integer values are given.
void check_attributes(const std::string& label, hid_t in, hid_t out,
                      const std::map<std::string, std::int64_t>& changed = {}) {
  std::vector<std::string> expected;
  for (const std::string& name : h5::attribute_names(in)) {
    if (!h5::attribute_holds_references(in, name)) {
      expected.push_back(name);
    }
  }
  const std::vector<std::string> got = h5::attribute_names(out);
  check(got == expected, std::format("{}: attributes [{}], expected [{}]", label,
                                     join(got, ", "), join(expected, ", ")));
  if (got != expected) {
    return;
  }
  for (const std::string& name : expected) {
    if (const auto it = changed.find(name); it != changed.end()) {
      check(h5::read_integer_attribute(out, name) == std::optional<std::int64_t>(it->second),
            std::format("{}: attribute '{}' is {}", label, name, it->second));
    } else {
      check(same(attribute_content(in, name), attribute_content(out, name)),
            std::format("{}: attribute '{}' has its value", label, name));
    }
  }
}

// Row i of `after` is row order[i] of `before`.
bool rows_follow(const Content& before, const Content& after, std::int64_t rows_before,
                 const std::vector<std::int64_t>& order) {
  if (rows_before == 0 || before.values.size() % static_cast<std::size_t>(rows_before) != 0) {
    return false;
  }
  const std::size_t per_row = before.values.size() / static_cast<std::size_t>(rows_before);
  if (after.values.size() != order.size() * per_row) {
    return false;
  }
  for (std::size_t i = 0; i < order.size(); ++i) {
    for (std::size_t j = 0; j < per_row; ++j) {
      if (after.values[i * per_row + j] !=
          before.values[static_cast<std::size_t>(order[i]) * per_row + j]) {
        return false;
      }
    }
  }
  return true;
}

// Two groups hold the same things, all the way down.
void check_same_group(const std::string& label, hid_t in, hid_t out) {
  const std::vector<std::string> names = h5::link_names(in);
  check(h5::link_names(out) == names, label + ": the same members");
  check_attributes(label, in, out);
  for (const std::string& name : names) {
    if (!h5::link_exists(out, name)) {
      continue;
    }
    const std::string inner = label + "/" + name;
    if (h5::is_dataset(in, name)) {
      const h5::Dataset a = h5::open_dataset(in, name);
      const h5::Dataset b = h5::open_dataset(out, name);
      check(same(dataset_content(a), dataset_content(b)), inner + ": the same content");
      check(h5::layout_text(h5::describe(a)) == h5::layout_text(h5::describe(b)),
            inner + ": the same layout");
      check_attributes(inner, a.get(), b.get());
    } else {
      check_same_group(inner, h5::open_group(in, name).get(), h5::open_group(out, name).get());
    }
  }
}

struct Options {
  bool drop_removed = false;
  bool sort_split = false;
  bool gzip = false;
  std::int64_t resize = 0;  // 0: not resized
};

// One (height, width) layer resized as torch's "nearest" does.
std::vector<std::string> nearest(const std::vector<std::string>& layer, std::int64_t height,
                                 std::int64_t width, std::int64_t out_height,
                                 std::int64_t out_width) {
  std::vector<std::string> out;
  const float scale_y = static_cast<float>(height) / static_cast<float>(out_height);
  const float scale_x = static_cast<float>(width) / static_cast<float>(out_width);
  for (std::int64_t y = 0; y < out_height; ++y) {
    const auto from_y = std::min(
        static_cast<std::int64_t>(std::floor(static_cast<float>(y) * scale_y)), height - 1);
    for (std::int64_t x = 0; x < out_width; ++x) {
      const auto from_x = std::min(
          static_cast<std::int64_t>(std::floor(static_cast<float>(x) * scale_x)), width - 1);
      out.push_back(layer[static_cast<std::size_t>(from_y * width + from_x)]);
    }
  }
  return out;
}

void check_masks(const std::string& label, hid_t in, hid_t out, std::int64_t rows_in,
                 const std::vector<std::int64_t>& order, const Options& options) {
  if (!h5::link_exists(in, "mask_pixels")) {
    for (const char* name : {"mask_pixels", "mask_sample", "mask_names"}) {
      check(!h5::link_exists(out, name), std::format("{}: no '{}' appears", label, name));
    }
    return;
  }
  std::vector<std::int64_t> new_row(static_cast<std::size_t>(rows_in), -1);
  for (std::size_t i = 0; i < order.size(); ++i) {
    new_row[static_cast<std::size_t>(order[i])] = static_cast<std::int64_t>(i);
  }
  const std::vector<std::int64_t> sample =
      h5::read_integers(h5::open_dataset(in, "mask_sample"));
  std::vector<std::int64_t> keep;
  std::vector<std::int64_t> keys;
  for (std::size_t i = 0; i < sample.size(); ++i) {
    if (sample[i] >= 0 && sample[i] < rows_in &&
        new_row[static_cast<std::size_t>(sample[i])] >= 0) {
      keep.push_back(static_cast<std::int64_t>(i));
      keys.push_back(new_row[static_cast<std::size_t>(sample[i])]);
    }
  }
  if (!h5::is_dataset(out, "mask_pixels") || !h5::is_dataset(out, "mask_sample") ||
      !h5::is_dataset(out, "mask_names")) {
    check(false, label + ": the mask table is in the output");
    return;
  }
  const h5::Dataset out_sample = h5::open_dataset(out, "mask_sample");
  check(h5::read_integers(out_sample) == keys && h5::describe(out_sample).dtype == "int64",
        std::format("{}: mask_sample holds the new row of each of the {} masks kept", label,
                    keys.size()));
  const h5::Dataset in_names = h5::open_dataset(in, "mask_names");
  const h5::Dataset out_names = h5::open_dataset(out, "mask_names");
  const Content names_before = dataset_content(in_names);
  const Content names_after = dataset_content(out_names);
  check(names_after.dtype == names_before.dtype &&
            rows_follow(names_before, names_after, static_cast<std::int64_t>(sample.size()), keep),
        label + ": mask_names follow their masks");

  const h5::Dataset in_pixels = h5::open_dataset(in, "mask_pixels");
  const h5::Dataset out_pixels = h5::open_dataset(out, "mask_pixels");
  const Content before = dataset_content(in_pixels);
  const Content after = dataset_content(out_pixels);
  const auto height = static_cast<std::int64_t>(before.shape[1]);
  const auto width = static_cast<std::int64_t>(before.shape[2]);
  const std::int64_t out_height = options.resize > 0 ? options.resize : height;
  const std::int64_t out_width = options.resize > 0 ? options.resize : width;
  const std::vector<hsize_t> shape = {static_cast<hsize_t>(keep.size()),
                                      static_cast<hsize_t>(out_height),
                                      static_cast<hsize_t>(out_width)};
  check(after.dtype == before.dtype && after.shape == shape,
        std::format("{}: mask_pixels is {} {}", label, after.dtype, h5::shape_text(after.shape)));
  if (after.shape == shape) {
    const auto layer = static_cast<std::size_t>(height * width);
    std::vector<std::string> expected;
    for (const std::int64_t mask : keep) {
      const auto first = before.values.begin() + static_cast<std::ptrdiff_t>(
                                                     static_cast<std::size_t>(mask) * layer);
      const std::vector<std::string> one(first, first + static_cast<std::ptrdiff_t>(layer));
      const std::vector<std::string> sized =
          nearest(one, height, width, out_height, out_width);
      expected.insert(expected.end(), sized.begin(), sized.end());
    }
    check(after.values == expected, label + ": mask_pixels holds the layers of the masks kept");
  }
  const h5::DatasetInfo info = h5::describe(out_pixels);
  if (options.gzip) {
    check(info.layout == h5::Layout::chunked &&
              info.chunk == std::vector<hsize_t>{1, static_cast<hsize_t>(out_height),
                                                 static_cast<hsize_t>(out_width)} &&
              info.filters == std::vector<std::string>{"gzip"},
          label + ": mask_pixels is one gzip chunk per mask");
  } else {
    check(info.layout == h5::Layout::contiguous, label + ": mask_pixels is contiguous");
  }
  check_attributes(label + " mask_pixels", in_pixels.get(), out_pixels.get());
  check_attributes(label + " mask_names", in_names.get(), out_names.get());
}

// Walks the input file and checks where each thing in it went.
void check_carried(const std::string& label, const std::string& in_path,
                   const std::string& out_path, const std::vector<std::int64_t>& order,
                   const Options& options) {
  const h5::File in_file = h5::open_file(in_path);
  const h5::File out_file = h5::open_file(out_path);
  const hid_t in = in_file.get();
  const hid_t out = out_file.get();
  const h5::DatasetInfo images = h5::describe(h5::open_dataset(in, "images"));
  const auto rows_in = static_cast<std::int64_t>(images.shape[0]);

  std::set<std::string> expected = {"images", "classes"};
  for (const std::string& name : h5::link_names(in)) {
    if (name == "images" || name == "classes") {
      continue;
    }
    if (is_mask_name(name)) {
      expected.insert(name);
      continue;
    }
    if (name == "removed" && options.drop_removed) {
      continue;
    }
    const h5::ObjectKind kind = h5::object_kind(in, name);
    if (kind == h5::ObjectKind::missing) {
      continue;
    }
    const std::string item = label + " '" + name + "'";
    if (kind == h5::ObjectKind::group) {
      expected.insert(name);
      if (h5::object_kind(out, name) == h5::ObjectKind::group) {
        check_same_group(item, h5::open_group(in, name).get(), h5::open_group(out, name).get());
      }
      continue;
    }
    const h5::Dataset before = h5::open_dataset(in, name);
    const h5::DatasetInfo info = h5::describe(before);
    if (info.holds_references) {
      continue;
    }
    expected.insert(name);
    if (!h5::is_dataset(out, name)) {
      continue;  // reported below, with the list of names
    }
    const h5::Dataset after = h5::open_dataset(out, name);
    const Content a = dataset_content(before);
    const Content b = dataset_content(after);
    if (!info.shape.empty() && static_cast<std::int64_t>(info.shape[0]) == rows_in) {
      std::vector<hsize_t> shape = a.shape;
      shape[0] = order.size();
      check(b.dtype == a.dtype && b.shape == shape && rows_follow(a, b, rows_in, order),
            std::format("{} ({} {}) follows the rows", item, a.dtype, h5::shape_text(a.shape)));
      const h5::DatasetInfo stored = h5::describe(after);
      check(stored.layout == h5::Layout::contiguous && stored.filters.empty() &&
                stored.plain_little_endian == info.plain_little_endian,
            item + " is contiguous, in the byte order it had");
    } else {
      check(same(a, b), item + " is unchanged");
      check(h5::layout_text(h5::describe(after)) == h5::layout_text(info),
            item + " keeps its layout");
    }
    check_attributes(item, before.get(), after.get());
  }
  // With every mask gone there is no table.
  if (h5::link_exists(in, "mask_pixels") && !h5::link_exists(out, "mask_pixels")) {
    for (const char* name : {"mask_pixels", "mask_sample", "mask_names"}) {
      expected.erase(name);
    }
  }
  const std::vector<std::string> names = h5::link_names(out);
  check(std::set<std::string>(names.begin(), names.end()) == expected,
        std::format("{}: the output holds [{}], expected [{}]", label, join(names, ", "),
                    join(std::vector<std::string>(expected.begin(), expected.end()), ", ")));

  std::map<std::string, std::int64_t> changed;
  if (options.resize > 0) {
    changed = {{"height", options.resize}, {"width", options.resize}};
  }
  check_attributes(label + " file", in, out, changed);
  check_attributes(label + " images", h5::open_dataset(in, "images").get(),
                   h5::open_dataset(out, "images").get());
  check_attributes(label + " classes", h5::open_dataset(in, "classes").get(),
                   h5::open_dataset(out, "classes").get());
  check(h5::describe(h5::open_dataset(out, "classes")).dtype == "str",
        label + ": classes are variable-length strings");
  check_masks(label, in, out, rows_in, order, options);
}

// ---- running a rewrite -------------------------------------------------------------

struct Paths {
  fs::path fixtures;
  fs::path out;
};

std::vector<std::string> flags(const Options& options) {
  std::vector<std::string> out;
  if (options.drop_removed) {
    out.emplace_back("--drop-removed");
  }
  if (options.sort_split) {
    out.emplace_back("--sort-split");
  }
  if (options.gzip) {
    out.insert(out.end(), {"--compression", "gzip"});
  }
  if (options.resize > 0) {
    out.insert(out.end(), {"--resize", std::to_string(options.resize)});
  }
  return out;
}

// Runs mic optimize-h5; false (with a problem noted) when it did not succeed.
bool optimize(const std::string& label, const std::string& in, const fs::path& out,
              const std::vector<std::string>& more, Run* done = nullptr) {
  const Run run = run_mic(with({"optimize-h5", in, to_utf8(out)}, more));
  if (done != nullptr) {
    *done = run;
  }
  fs::path part = out;
  part += ".part";
  check(!fs::exists(part), label + ": no .part file is left");
  if (run.code != 0) {
    check(false, std::format("{}: exit {}: {}", label, run.code, trimmed(run.err)));
    return false;
  }
  check(trimmed(run.err).empty(), std::format("{}: nothing on stderr ({})", label, trimmed(run.err)));
  if (!fs::exists(out)) {
    check(false, label + ": no output file");
    return false;
  }
  return true;
}

void check_valid_file(const Paths& paths, const std::string& name, const Json& facts) {
  const std::string in_path = to_utf8(paths.fixtures / mic::util::to_path(name));
  const std::string stem = to_utf8(mic::util::to_path(name).stem());
  const Loaded in = load(in_path);

  {  // No option: the same rows, in the layout that reads fastest.
    const std::string label = name + " -> contiguous";
    const fs::path out_path = paths.out / (stem + "_plain.h5");
    Run done;
    if (optimize(label, in_path, out_path, {}, &done)) {
      const Loaded out = load(to_utf8(out_path));
      const std::vector<std::int64_t> order = expected_order(in, false, false);
      check_rows(label, in, out, order, false, true);
      check(out.storage.direct && out.storage.layout == "contiguous" && out.warning.empty(),
            std::format("{}: storage is '{}'", label, out.storage.layout));
      check(std::format("{:#018x}", out.checksum) == facts.at("checksum").get<std::string>(),
            std::format("{}: checksum {:#018x}, the kit has {} for the input", label, out.checksum,
                        facts.at("checksum").get<std::string>()));
      bool counts = true;
      for (std::size_t split = 0; split < 3; ++split) {
        const Json& want = facts.at("counts").at(std::string(data::split_name(data::kSplits[split])));
        counts = counts && out.counts[split].genuine == want.at(0).get<std::int64_t>() &&
                 out.counts[split].hard_negative == want.at(1).get<std::int64_t>() &&
                 out.counts[split].removed == want.at(2).get<std::int64_t>();
      }
      check(counts, label + ": the split counts the kit has for the input");
      check(out.rows == facts.at("rows").get<std::int64_t>() &&
                out.image.height == facts.at("height").get<std::int64_t>() &&
                out.image.width == facts.at("width").get<std::int64_t>() &&
                out.image.channels == facts.at("channels").get<std::int64_t>() &&
                data::pixel_type_name(out.image.type) == facts.at("dtype").get<std::string>(),
            label + ": rows, size, bands and pixel type");
      check(contains(done.out, "carried: labels, gt, split"), label + ": says what it carried");
      check_carried(label, in_path, to_utf8(out_path), order, {});
      // The images dataset itself: little-endian, whatever the input was.
      const h5::File file = h5::open_file(to_utf8(out_path));
      const h5::DatasetInfo info = h5::describe(h5::open_dataset(file.get(), "images"));
      check(info.plain_little_endian && info.layout == h5::Layout::contiguous &&
                info.file_offset.has_value(),
            label + ": images are little-endian at a known offset");
    }
  }
  {  // Purged and grouped by split, in steps small enough to span two splits.
    Options options;
    options.drop_removed = true;
    options.sort_split = true;
    const std::string label = name + " --drop-removed --sort-split";
    const fs::path out_path = paths.out / (stem + "_drop_sort.h5");
    Run done;
    if (optimize(label, in_path, out_path, with(flags(options), {"--batch-size", "7"}), &done)) {
      const Loaded out = load(to_utf8(out_path));
      const std::vector<std::int64_t> order = expected_order(in, true, true);
      check_rows(label, in, out, order, true, true);
      check(std::is_sorted(out.split.begin(), out.split.end()), label + ": splits are grouped");
      check(out.storage.direct, label + ": read straight from the file");
      check_carried(label, in_path, to_utf8(out_path), order, options);
      const h5::File file = h5::open_file(to_utf8(out_path));
      check(!h5::link_exists(file.get(), "removed"), label + ": no 'removed' dataset");
      const std::int64_t dropped = in.rows - static_cast<std::int64_t>(order.size());
      check(contains(done.out, dropped > 0
                                   ? std::format("dropping {} removed snippet(s); {} remain",
                                                 dropped, order.size())
                                   : std::string("no snippet is flagged removed")),
            label + ": says what it dropped");
      std::array<std::int64_t, 3> per_split{};
      for (const std::uint8_t split : out.split) {
        ++per_split[split];
      }
      check(contains(done.out, std::format("grouping rows by split: train {}, validate {}, test {}",
                                           per_split[0], per_split[1], per_split[2])),
            label + ": says how the rows are grouped");
    }
  }
}

// ---- the cases: options over the dataset files -------------------------------------

struct OptimizeCase {
  const char* name;
  const char* input;
  Options options;
  std::vector<std::string> more;  // beyond what `options` says
};

const std::vector<OptimizeCase>& optimize_cases() {
  static const std::vector<OptimizeCase> cases = {
      {"extras_plain", "u8_extras.h5", {}, {}},
      {"extras_drop_sort", "u8_extras.h5", {true, true, false, 0}, {}},
      {"extras_sort", "u8_extras.h5", {false, true, false, 0}, {}},
      {"extras_resize_6", "u8_extras.h5", {false, false, false, 6}, {}},
      {"extras_resize_20_drop", "u8_extras.h5", {true, false, false, 20}, {}},
      {"extras_gzip", "u8_extras.h5", {true, false, true, 0}, {}},
      {"rgb_drop", "u8_rgb.h5", {true, false, false, 0}, {}},
      {"rgb_resize_20", "u8_rgb.h5", {false, false, false, 20}, {}},
      {"gray_resize_5", "u8_gray.h5", {false, false, false, 5}, {}},
      {"u16_resize_7", "u16_2band.h5", {false, false, false, 7}, {}},
      {"u16_resize_24", "u16_2band.h5", {false, false, false, 24}, {}},
      {"f16_resize_6", "f16_rgb.h5", {false, false, false, 6}, {}},
      {"f16_resize_16", "f16_rgb.h5", {false, false, false, 16}, {}},
      {"f32_resize_5", "f32_4band.h5", {false, false, false, 5}, {}},
      {"f32_resize_17_sort", "f32_4band.h5", {false, true, false, 17}, {}},
      {"gzip_9_sort", "u8_rgb_gzip.h5", {false, true, true, 0}, {"--gzip-level", "9"}},
      {"big_endian_sort", "u16_big_endian.h5", {false, true, false, 0}, {}},
      {"chunked_16_sort", "u16_gzip_shuffle_16.h5", {false, true, false, 0}, {"--batch-size", "10"}},
      {"lzf_32_sort", "u8_lzf_32.h5", {false, true, false, 0}, {"--batch-size", "7"}},
      {"lzf_shuffle_resize_9", "u16_lzf_shuffle.h5", {false, false, false, 9}, {}},
  };
  return cases;
}

// The spacing of float16 values around v: 2^-10 of the power of two below
// |v|, and 2^-24 among the subnormals.
double half_spacing(double v) {
  const double magnitude = std::abs(v);
  if (magnitude < std::ldexp(1.0, -14)) {
    return std::ldexp(1.0, -24);
  }
  return std::ldexp(1.0, static_cast<int>(std::floor(std::log2(magnitude))) - 10);
}

// How far a resized pixel is from the exact resize (tests/kit/oracle_resize.h
// in double precision), for the summary: the largest, per pixel type and device.
std::map<std::string, double> seen;

// mic resizes in float32 - PyTorch's antialiased bilinear resize on its
// device - then rounds integers to the nearest level (ties to even) within
// the type's range and float16 to the nearest half. So a resized pixel is
// the exact resize rounded the same way, give or take the float32 error:
// where the exact value lies that close to a rounding boundary, either side
// is right. On the CPU the float32 result is within about 1e-6 of the exact
// one, relative; CUDA works out the filter's weights its own way, ten times
// further off.
void check_resized(const std::string& label, const Loaded& in, const Loaded& out,
                   const std::vector<std::int64_t>& order, std::int64_t size,
                   const std::string& device) {
  check(out.image.height == size && out.image.width == size &&
            out.image.channels == in.image.channels && out.image.type == in.image.type,
        std::format("{}: {}x{}x{} {}, expected {}x{}x{}", label, out.image.height,
                    out.image.width, out.image.channels, data::pixel_type_name(out.image.type),
                    size, size, in.image.channels));
  if (out.image.height != size || out.image.width != size || out.rows != std::ssize(order)) {
    return;
  }
  const std::int64_t height = in.image.height;
  const std::int64_t width = in.image.width;
  const std::int64_t channels = in.image.channels;
  const std::size_t in_values = static_cast<std::size_t>(height * width * channels);
  const std::size_t out_values = static_cast<std::size_t>(size * size * channels);
  // float32's error in the resize, relative to the largest value it weighs
  // (the bounds of the preprocessing cases in engine_test.cpp, which measure
  // the same resize)
  const double relative = device == "cpu" ? 2e-6 : 2e-5;
  const data::PixelType type = in.image.type;
  const double top = type == data::PixelType::uint8 ? 255.0 : 65535.0;
  double worst = 0.0;
  std::size_t wrong = 0;
  std::string first_wrong;
  for (std::size_t i = 0; i < order.size(); ++i) {
    std::vector<double> image(in_values);
    for (std::size_t k = 0; k < in_values; ++k) {
      image[k] = pixel(in, static_cast<std::size_t>(order[i]) * in_values + k);
    }
    const std::vector<double> exact =
        mic::kit::resize_images(image, 1, height, width, channels, size, size);
    double largest = 1.0;
    for (const double value : image) {
      largest = std::max(largest, std::abs(value));
    }
    const double slack = relative * largest;
    for (std::size_t k = 0; k < out_values; ++k) {
      const double want = exact[k];
      const double got = pixel(out, i * out_values + k);
      bool right = false;
      if (type == data::PixelType::float32) {
        right = std::abs(got - want) <= slack;
      } else if (type == data::PixelType::float16) {
        // the nearest half, or its neighbour when the exact value is that
        // close to halfway between them
        right = std::abs(got - want) <= 0.5 * half_spacing(want) + slack;
      } else {
        const double clamped = std::clamp(want, 0.0, top);
        right = std::abs(got - clamped) <= 0.5 + slack && got == std::round(got);
      }
      worst = std::max(worst, std::abs(got - want));
      if (!right && wrong++ == 0) {
        first_wrong = std::format("image {} value {}: {} where the exact resize is {:.9g}", i, k,
                                  got, want);
      }
    }
  }
  const std::string key = std::format("{} on {}", data::pixel_type_name(type), device);
  seen[key] = std::max(seen[key], worst);
  check(wrong == 0, std::format("{}: {} resized values are not the exact resize rounded as the "
                                "type is ({})",
                                label, wrong, first_wrong));
}

void check_case(const Paths& paths, const OptimizeCase& test_case, const std::string& device) {
  const std::string in_path = to_utf8(paths.fixtures / test_case.input);
  const Options& options = test_case.options;
  const std::string label =
      std::format("{} ({}) [{}]", test_case.name, join(flags(options), " "), device);
  const fs::path out_path = paths.out / std::format("{}_{}.h5", test_case.name, device);
  if (!optimize(label, in_path, out_path,
                with(with(flags(options), test_case.more), {"--device", device}))) {
    return;
  }
  const Loaded in = load(in_path);
  const Loaded out = load(to_utf8(out_path));
  const std::vector<std::int64_t> order =
      expected_order(in, options.drop_removed, options.sort_split);
  check_rows(label, in, out, order, options.drop_removed, options.resize == 0);
  if (options.resize > 0) {
    check_resized(label, in, out, order, options.resize, device);
  }
  check_carried(label, in_path, to_utf8(out_path), order, options);
  check(out.storage.compressed == options.gzip && (options.gzip || out.storage.direct),
        std::format("{}: storage is '{}'", label, out.storage.layout));
}

// ---- options ---------------------------------------------------------------------------

bool cuda_available() {
  const Run info = run_mic({"info"});
  static const std::regex cuda_line(R"(CUDA\s+available)");
  bool cuda = false;
  for (const std::string& line : split_lines(info.out)) {
    cuda = cuda || std::regex_search(line, cuda_line, std::regex_constants::match_continuous);
  }
  return cuda;
}

void check_options(const Paths& paths, bool cuda) {
  const fs::path& fixtures = paths.fixtures;
  const std::string extras = to_utf8(fixtures / "u8_extras.h5");
  const std::string lzf = to_utf8(fixtures / "u8_lzf_32.h5");
  const Loaded extras_in = load(extras);

  {  // gzip: one compressed chunk per image, and per mask.
    Options options;
    options.gzip = true;
    const std::string label = "u8_extras.h5 --compression gzip";
    const fs::path out_path = paths.out / "extras_gzip.h5";
    Run done;
    if (optimize(label, extras, out_path, flags(options), &done)) {
      const Loaded out = load(to_utf8(out_path));
      const std::vector<std::int64_t> order = expected_order(extras_in, false, false);
      check_rows(label, extras_in, out, order, false, true);
      check(!out.storage.direct && out.storage.direct_chunks && out.storage.compressed &&
                out.storage.images_per_chunk == 1 &&
                out.storage.layout == "chunked (1, 12, 10, 3) +gzip" && out.warning.empty(),
            std::format("{}: storage is '{}'", label, out.storage.layout));
      check_carried(label, extras, to_utf8(out_path), order, options);
      check(contains(done.out, "chunked (1, 12, 10, 3) +gzip, a chunk per image, decoded by the "
                               "thread that reads it"),
            label + ": says how the output is stored");
    }
  }
  {  // The gzip level does something: compressible images shrink with it.
    const fs::path fast = paths.out / "lzf_gzip_0.h5";
    const fs::path small = paths.out / "lzf_gzip_9.h5";
    const fs::path plain = paths.out / "lzf_none.h5";
    if (optimize("gzip level 0", lzf, fast, {"--compression", "gzip", "--gzip-level", "0"}) &&
        optimize("gzip level 9", lzf, small, {"--compression", "gzip", "--gzip-level", "9"}) &&
        optimize("no compression", lzf, plain, {})) {
      check(fs::file_size(small) < fs::file_size(plain) &&
                fs::file_size(plain) < fs::file_size(fast),
            std::format("gzip levels: level 9 {} bytes < uncompressed {} < level 0 {}",
                        fs::file_size(small), fs::file_size(plain), fs::file_size(fast)));
      check(load(to_utf8(small)).pixels == load(lzf).pixels &&
                load(to_utf8(fast)).pixels == load(lzf).pixels,
            "gzip levels: the images are the same at every level");
    }
  }
  {  // Resizing: the mask table and the recorded size follow; rows do not move.
    Options options;
    options.resize = 6;
    options.drop_removed = true;
    const std::string label = "u8_extras.h5 --resize 6 --drop-removed";
    const fs::path out_path = paths.out / "extras_resize_6.h5";
    Run done;
    if (optimize(label, extras, out_path, flags(options), &done)) {
      const Loaded out = load(to_utf8(out_path));
      const std::vector<std::int64_t> order = expected_order(extras_in, true, false);
      check_rows(label, extras_in, out, order, true, false);
      check(out.image.height == 6 && out.image.width == 6 && out.image.channels == 3 &&
                out.image.type == data::PixelType::uint8 && out.storage.direct,
            label + ": 6x6x3 uint8, read straight from the file");
      check_carried(label, extras, to_utf8(out_path), order, options);
      check(contains(done.out, "resizing 12x10 -> 6x6 on ") && !contains(done.out, "INFLATES"),
            label + ": says what it resizes, with no warning for shrinking");
    }
  }
  {  // A size the images already have: nothing is resized.
    const fs::path square_path = paths.out / "square_20.h5";
    const std::string square = to_utf8(square_path);
    const fs::path out_path = paths.out / "already_20.h5";
    Run done;
    if (optimize("20x20 images", to_utf8(fixtures / "u8_rgb.h5"), square_path,
                 {"--resize", "20"}) &&
        optimize("--resize to the stored size", square, out_path, {"--resize", "20"}, &done)) {
      check(contains(done.out, "the images are already 20x20: nothing to resize"),
            "--resize to the stored size: says so");
      check(load(to_utf8(out_path)).pixels == load(square).pixels,
            "--resize to the stored size: the images are untouched");
    }
  }
  {  // Growing warns, and 224 is the size models take.
    const std::string small = to_utf8(fixtures / "u8_one_row_batches.h5");
    const fs::path out_path = paths.out / "five_at_224.h5";
    Run done;
    if (optimize("--resize 224", small, out_path, {"--resize", "224"}, &done)) {
      check(contains(done.out, "WARNING: resizing 12x10 -> 224x224 INFLATES the data 418.1x"),
            "--resize 224: warns that the data grows");
      check(contains(done.out, "the images now have the default model input size (224x224)"),
            "--resize 224: says the size is the model's");
      const Loaded out = load(to_utf8(out_path));
      check(out.rows == 5 && out.image.height == 224 && out.image.width == 224,
            "--resize 224: five 224x224 images");
    }
  }
  if (cuda) {  // The device asked for is the one used.
    for (const std::string device : {"cpu", "cuda"}) {
      Run done;
      if (optimize("--device " + device, extras, paths.out / ("device_" + device + ".h5"),
                   {"--resize", "8", "--device", device}, &done)) {
        check(contains(done.out, "resizing 12x10 -> 8x8 on " + device),
              std::format("--device {}: resizes there", device));
      }
    }
  } else {
    const fs::path out_path = paths.out / "no_cuda.h5";
    const Run done =
        run_mic({"optimize-h5", extras, to_utf8(out_path), "--resize", "8", "--device", "cuda"});
    expect_refusal("--device cuda without CUDA", done, "CUDA was requested");
    check(!fs::exists(out_path), "--device cuda without CUDA: nothing is written");
    // Without a resize the device is never looked at.
    optimize("--device cuda, no resize", extras, paths.out / "no_resize.h5", {"--device", "cuda"});
  }

  {  // The output goes where it is told: a new directory, an existing file, a
     // stale .part from a run that died.
    const fs::path nested = paths.out / "new" / "deeper" / "out.h5";
    optimize("output in a new directory", extras, nested, {});
    const fs::path target = paths.out / "replaced.h5";
    fs::path part = target;
    part += ".part";
    std::ofstream(target, std::ios::binary) << "an older file";
    std::ofstream(part, std::ios::binary) << "left by a run that died";
    if (optimize("replacing an output", extras, target, {})) {
      check(load(to_utf8(target)).checksum == extras_in.checksum,
            "replacing an output: the new file is in place");
    }
    // Non-ASCII names, on both sides.
    const fs::path odd_in = paths.out / mic::util::to_path("eingabe-\xC3\xA4\xC3\xB6.h5");
    const fs::path odd_out = paths.out / mic::util::to_path("ausgabe-\xE2\x82\xAC.h5");
    fs::copy_file(fixtures / "u8_rgb.h5", odd_in, fs::copy_options::overwrite_existing);
    if (optimize("non-ASCII file names", to_utf8(odd_in), odd_out, {"--sort-split"})) {
      check(load(to_utf8(odd_out)).rows == 157, "non-ASCII file names: the output opens");
    }
  }

  {  // References and a dangling link are named as left behind.
    const std::string refs = to_utf8(fixtures / "u8_refs.h5");
    const fs::path out_path = paths.out / "refs.h5";
    Run done;
    if (optimize("u8_refs.h5", refs, out_path, {}, &done)) {
      check(contains(done.out, "NOT carried: ") &&
                contains(done.out, "dangling (a link that leads nowhere)") &&
                contains(done.out, "row_refs (holds references into the input file)") &&
                contains(done.out, "other_refs (holds references into the input file)"),
            "u8_refs.h5: names the datasets it leaves behind: " + trimmed(done.out));
      // 'alias' is a link to 'plain': it arrives as a dataset of its own.
      check(contains(done.out, "NOT carried: attributes first_image, alias@points_at, "
                               "plain@points_at (references into the input file)"),
            "u8_refs.h5: names the attributes it leaves behind");
      check(contains(done.out, "carried: labels, gt, split, alias, plain; 1 attribute\n"),
            "u8_refs.h5: says what it carried");
      const Loaded in = load(refs);
      check_carried("u8_refs.h5", refs, to_utf8(out_path), expected_order(in, false, false), {});
      const h5::File file = h5::open_file(to_utf8(out_path));
      check(h5::link_names(file.get()) ==
                std::vector<std::string>{"alias", "classes", "gt", "images", "labels", "plain",
                                         "split"},
            "u8_refs.h5: the output's datasets");
      check(h5::read_string_attribute(file.get(), "kept") == std::optional<std::string>("yes") &&
                h5::read_string_attribute(h5::open_dataset(file.get(), "plain").get(), "unit") ==
                    std::optional<std::string>("counts"),
            "u8_refs.h5: plain attributes arrive");
    }
  }
  {  // What the extras run prints.
    const fs::path out_path = paths.out / "extras_report.h5";
    Run done;
    if (optimize("u8_extras.h5 report", extras, out_path, {"--drop-removed"}, &done)) {
      const std::vector<std::int64_t> order = expected_order(extras_in, true, false);
      check(contains(done.out,
                     "carried: labels, gt, split, big_counter, confidence, locations, "
                     "nodata_filled, object_ids, orientation_deg, pair, ragged, row_gzip, "
                     "source_tag, tile_xy; "),
            "u8_extras.h5: lists the per-image datasets: " + trimmed(done.out));
      check(contains(done.out, " of 40 masks (row keys remapped; the rest belong to no "
                               "remaining image); 8 attributes"),
            "u8_extras.h5: counts masks and attributes");
      check(contains(done.out, "copied unchanged (not aligned to the image rows): export, "
                               "lookup, notes, palette"),
            "u8_extras.h5: lists what it copies unchanged");
      check(!contains(done.out, "NOT carried"), "u8_extras.h5: leaves nothing behind");
      check(contains(done.out, std::format("wrote {} images, 12x10x3 uint8, contiguous, read "
                                           "straight from the file",
                                           order.size())),
            "u8_extras.h5: says what it wrote");
      static const std::regex sizes(
          R"(extras_report\.h5: \d+\.\d MB, [\d,]+ random reads/s \(\d+\.\dx\))");
      check(std::regex_search(done.out, sizes), "u8_extras.h5: sizes and read speeds");
    }
  }
}

// ---- refusals ------------------------------------------------------------------------

// A refused run: the message, and nothing left where the output would be.
void expect_refused(const std::string& label, const std::vector<std::string>& arguments,
                    const fs::path& out, const std::string& message) {
  const Run done = run_mic(arguments);
  expect_refusal(label, done, message);
  ++checks;
  fs::path part = out;
  part += ".part";
  check(!fs::exists(out), label + ": no output is left");
  check(!fs::exists(part), label + ": no .part file is left");
}

void check_refusals(const Paths& paths, const Json& expected) {
  const fs::path& fixtures = paths.fixtures;
  const fs::path refused = paths.out / "refused";
  fs::create_directories(refused);
  const fs::path out = refused / "out.h5";
  const std::string good = to_utf8(fixtures / "u8_rgb.h5");

  // Files that are no dataset: the reason `mic validate` gives.
  for (const auto& [name, message] : expected.at("invalid").items()) {
    expect_refused(name, {"optimize-h5", to_utf8(fixtures / mic::util::to_path(name)), to_utf8(out)},
                   out, message.get<std::string>());
  }
  // Valid datasets that cannot be rewritten.
  for (const auto& [name, message] : expected.at("optimize").at("refused").items()) {
    expect_refused(name, {"optimize-h5", to_utf8(fixtures / mic::util::to_path(name)), to_utf8(out)},
                   out, message.get<std::string>());
  }
  {  // Every row flagged removed: nothing to purge down to - but without
     // the purge the file is rewritten like any other, flags and all.
    const std::string all_removed = to_utf8(fixtures / "opt_all_removed.h5");
    expect_refused("opt_all_removed.h5 --drop-removed",
                   {"optimize-h5", all_removed, to_utf8(out), "--drop-removed"}, out,
                   "every image is flagged removed, so nothing would be left");
    const fs::path kept = refused / "all_removed_kept.h5";
    if (optimize("opt_all_removed.h5", all_removed, kept, {"--sort-split"})) {
      const Loaded in = load(all_removed);
      check_rows("opt_all_removed.h5", in, load(to_utf8(kept)), expected_order(in, false, true),
                 false, true);
    }
  }

  // The output is the input, however it is spelled.
  const fs::path copy = refused / "same.h5";
  fs::copy_file(fixtures / "u8_rgb.h5", copy, fs::copy_options::overwrite_existing);
  const std::uintmax_t size = fs::file_size(copy);
  for (const fs::path& spelling :
       {copy, refused / "." / "same.h5", refused / ".." / "refused" / "same.h5"}) {
    const Run done = run_mic({"optimize-h5", to_utf8(copy), to_utf8(spelling)});
    expect_refusal("output is the input (" + to_utf8(spelling) + ")", done,
                   "the output is the input file");
    ++checks;
  }
  {  // ...or the input is the temporary name the output is written to.
    const fs::path part = refused / "clash.h5.part";
    fs::copy_file(fixtures / "u8_rgb.h5", part, fs::copy_options::overwrite_existing);
    const Run done =
        run_mic({"optimize-h5", to_utf8(part), to_utf8(refused / "clash.h5")});
    expect_refusal("input is the output's .part", done, "and that is the input file");
    ++checks;
    check(fs::exists(part) && fs::file_size(part) == size && !fs::exists(refused / "clash.h5"),
          "input is the output's .part: the input is untouched");
  }
  check(fs::file_size(copy) == size && load(to_utf8(copy)).rows == 157,
        "output is the input: the input is untouched");

  {  // The output names a directory.
    const Run done = run_mic({"optimize-h5", good, to_utf8(refused)});
    expect_refusal("output is a directory", done, "is a directory: name the file to write");
    ++checks;
  }
  {  // An output that is there stays when the run is refused.
    const fs::path kept = refused / "kept.h5";
    std::ofstream(kept, std::ios::binary) << "an earlier output";
    const Run done =
        run_mic({"optimize-h5", to_utf8(fixtures / "bad_missing_gt.h5"), to_utf8(kept)});
    expect_refusal("refused with an output in place", done, "missing dataset 'gt'");
    ++checks;
    check(fs::file_size(kept) == 17, "refused with an output in place: it is untouched");
  }

  {  // A failure after the output was started: an image chunk that cannot be
     // decoded. The columns copy, the images do not; the partial file goes,
     // and an output already in place stays.
    const fs::path damaged = refused / "damaged_chunk.h5";
    fs::copy_file(fixtures / "u8_lzf_32.h5", damaged, fs::copy_options::overwrite_existing);
    haddr_t address = 0;
    hsize_t chunk_size = 0;
    {
      const h5::File file = h5::open_file(to_utf8(damaged));
      const h5::Dataset images = h5::open_dataset(file.get(), "images");
      std::vector<hsize_t> offset(4);
      unsigned mask = 0;
      // The last chunk: several steps are written before the read fails.
      hsize_t count = 0;
      if (H5Dget_num_chunks(images.get(), H5S_ALL, &count) < 0 || count == 0 ||
          H5Dget_chunk_info(images.get(), H5S_ALL, count - 1, offset.data(), &mask, &address,
                            &chunk_size) < 0) {
        h5::fail("cannot find a chunk to damage");
      }
    }
    {
      std::fstream file(damaged, std::ios::in | std::ios::out | std::ios::binary);
      file.seekp(static_cast<std::streamoff>(address));
      const std::string garbage(static_cast<std::size_t>(std::min<hsize_t>(chunk_size, 64)), '\xFF');
      file.write(garbage.data(), static_cast<std::streamsize>(garbage.size()));
    }
    expect_refused("an image chunk that cannot be decoded",
                   {"optimize-h5", to_utf8(damaged), to_utf8(out), "--batch-size", "16"}, out,
                   "cannot read rows");
    const fs::path kept = refused / "kept_through_failure.h5";
    std::ofstream(kept, std::ios::binary) << "an earlier output";
    const Run done =
        run_mic({"optimize-h5", to_utf8(damaged), to_utf8(kept), "--batch-size", "16"});
    expect_refusal("a failed run with an output in place", done, "cannot read rows");
    ++checks;
    fs::path part = kept;
    part += ".part";
    check(fs::file_size(kept) == 17 && !fs::exists(part),
          "a failed run with an output in place: it is untouched and no .part is left");
  }

  // The command line.
  const std::vector<std::pair<std::string, std::vector<std::string>>> misuse = {
      {"no output named", {"optimize-h5", good}},
      {"input that is not there", {"optimize-h5", to_utf8(fixtures / "nowhere.h5"), to_utf8(out)}},
      {"--compression lzf", {"optimize-h5", good, to_utf8(out), "--compression", "lzf"}},
      {"--gzip-level 10", {"optimize-h5", good, to_utf8(out), "--gzip-level", "10"}},
      {"--resize 0", {"optimize-h5", good, to_utf8(out), "--resize", "0"}},
      {"--batch-size 0", {"optimize-h5", good, to_utf8(out), "--batch-size", "0"}},
      {"--device gpu", {"optimize-h5", good, to_utf8(out), "--device", "gpu"}},
  };
  for (const auto& [label, arguments] : misuse) {
    const Run done = run_mic(arguments);
    check(done.code != 0 && done.code != 1 && !fs::exists(out),
          std::format("{}: exit {}, expected a command-line error", label, done.code));
  }
  check(!fs::exists(out), "refusals: nothing was written");
}

int run(const fs::path& fixtures) {
  const Json expected = Json::parse(read_text(fixtures / "expected.json"));
  const Paths paths{fixtures, fixtures / "optimize_out"};
  std::error_code ignored;
  fs::remove_all(paths.out, ignored);
  fs::create_directories(paths.out);
  h5::quiet_errors();
  const bool cuda = cuda_available();

  const auto guarded = [](const std::string& label, const auto& action) {
    try {
      action();
    } catch (const std::exception& error) {
      fail(std::format("{}: stopped by: {}", label, error.what()));
    }
  };
  for (const auto& [name, facts] : expected.at("valid").items()) {
    guarded(name, [&] { check_valid_file(paths, name, facts); });
  }
  for (const OptimizeCase& test_case : optimize_cases()) {
    guarded(test_case.name, [&] { check_case(paths, test_case, "cpu"); });
    if (cuda && test_case.options.resize > 0) {
      guarded(test_case.name, [&] { check_case(paths, test_case, "cuda"); });
    }
  }
  guarded("options", [&] { check_options(paths, cuda); });
  guarded("refusals", [&] { check_refusals(paths, expected); });

  for (const std::string& problem : problems) {
    std::cout << "FAIL " << problem << '\n';
  }
  for (const auto& [key, largest] : seen) {
    std::cout << std::format("resized, {}: at most {:.3g} from the exact resize\n", key, largest);
  }
  std::cout << std::format("{} checks over {} valid files and {} cases of options{}, "
                           "{} failed\n",
                           checks, expected.at("valid").size(), optimize_cases().size(),
                           cuda ? " (resizes on the CPU and on CUDA)" : "", problems.size());
  return problems.empty() ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: mic_optimize_test FIXTURE_DIR\n";
    return 2;
  }
  try {
    return run(mic::util::to_path(argv[1]));
  } catch (const std::exception& error) {
    std::cout << "FAIL stopped by: " << error.what() << '\n';
    return 1;
  }
}
