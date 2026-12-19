#include "data/rewrite.h"

#include "h5/h5.h"
#include "util/path.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace mic::data {

namespace {

constexpr std::size_t kMiB = std::size_t{1} << 20;
// Host memory for the images of one step, and the working set a resize may
// take on the device (both sizes, as float32).
constexpr std::size_t kStepBytes = 512 * kMiB;
constexpr std::size_t kResizeBytes = 1024 * kMiB;
// Host memory for the masks of one step.
constexpr std::size_t kMaskStepBytes = 64 * kMiB;

constexpr const char* kMaskPixels = "mask_pixels";
constexpr const char* kMaskSample = "mask_sample";
constexpr const char* kMaskNames = "mask_names";

bool is_mask_table_name(const std::string& name) {
  return name == kMaskPixels || name == kMaskSample || name == kMaskNames;
}

// The little-endian file type of a pixel type: with it as the memory type
// too, the bytes ImageReader hands over are written as they are.
hid_t little_endian_type(PixelType type) {
  switch (type) {
    case PixelType::uint8:
      return H5T_STD_U8LE;
    case PixelType::uint16:
      return H5T_STD_U16LE;
    case PixelType::float16:
      return H5T_IEEE_F16LE;
    case PixelType::float32:
      return H5T_IEEE_F32LE;
  }
  throw std::invalid_argument("unknown pixel type");
}

struct MaskTable {
  bool present = false;
  bool has_names = false;
  std::int64_t height = 0;
  std::int64_t width = 0;
  std::int64_t count = 0;
  // The masks that stay, by their row in the input's table, ascending, and
  // the output image row each belongs to.
  std::vector<std::int64_t> keep;
  std::vector<std::int64_t> sample;
};

void note_skipped(std::vector<std::string>& skipped, const std::string& dataset,
                  const h5::AttributeCopy& copy) {
  for (const std::string& name : copy.skipped) {
    skipped.push_back(dataset.empty() ? name : dataset + "@" + name);
  }
}

}  // namespace

void resize_nearest(std::span<const std::byte> in, std::int64_t height, std::int64_t width,
                    std::span<std::byte> out, std::int64_t out_height, std::int64_t out_width,
                    std::size_t element_bytes) {
  if (height < 1 || width < 1 || out_height < 0 || out_width < 0 ||
      in.size() != static_cast<std::size_t>(height * width) * element_bytes ||
      out.size() != static_cast<std::size_t>(out_height * out_width) * element_bytes) {
    throw std::invalid_argument("resize_nearest: the buffers do not match the sizes given");
  }
  const float scale_y = static_cast<float>(height) / static_cast<float>(out_height);
  const float scale_x = static_cast<float>(width) / static_cast<float>(out_width);
  std::vector<std::int64_t> source_x(static_cast<std::size_t>(out_width));
  for (std::int64_t x = 0; x < out_width; ++x) {
    source_x[static_cast<std::size_t>(x)] = std::min(
        static_cast<std::int64_t>(std::floor(static_cast<float>(x) * scale_x)), width - 1);
  }
  std::byte* target = out.data();
  for (std::int64_t y = 0; y < out_height; ++y) {
    const std::int64_t source_y = std::min(
        static_cast<std::int64_t>(std::floor(static_cast<float>(y) * scale_y)), height - 1);
    const std::byte* row = in.data() + static_cast<std::size_t>(source_y * width) * element_bytes;
    for (std::int64_t x = 0; x < out_width; ++x) {
      std::memcpy(target, row + static_cast<std::size_t>(source_x[static_cast<std::size_t>(x)]) *
                                    element_bytes,
                  element_bytes);
      target += element_bytes;
    }
  }
}

struct Rewrite::Impl {
  RewriteOptions options;
  SnippetFile source;
  RewritePlan plan;
  std::vector<std::int64_t> order;
  MaskTable masks;
  // The input again, for everything the SnippetFile does not read.
  h5::File file;

  explicit Impl(const RewriteOptions& given)
      : options(given), source(SnippetFile::open(given.input)) {}
  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  ~Impl() {
    const std::scoped_lock lock(h5::library_mutex());
    file.reset();
  }

  void plan_rows();
  void plan_objects();
  void plan_masks();
  void copy_masks(hid_t out, RewriteResult& result) const;
  void copy_images(const h5::Dataset& images, const ImageResizer& resize,
                   const RewriteProgress& progress) const;
};

void Rewrite::Impl::plan_rows() {
  const std::int64_t rows = source.rows();
  const auto removed = source.removed();
  const auto split = source.split();
  plan.rows_in = rows;
  plan.image_in = source.image();

  order.reserve(static_cast<std::size_t>(rows));
  for (std::int64_t row = 0; row < rows; ++row) {
    if (options.drop_removed && removed[static_cast<std::size_t>(row)] != 0) {
      ++plan.dropped;
    } else {
      order.push_back(row);
    }
  }
  if (order.empty()) {
    throw FormatError(std::format(
        "{}: {}", source.path(),
        rows == 0 ? "the file holds no images"
                  : "every image is flagged removed, so nothing would be left"));
  }
  if (options.sort_split) {
    // Stable: a split that was already one run of rows stays as it was.
    std::stable_sort(order.begin(), order.end(), [&](std::int64_t a, std::int64_t b) {
      return split[static_cast<std::size_t>(a)] < split[static_cast<std::size_t>(b)];
    });
  }
  plan.rows_out = static_cast<std::int64_t>(order.size());
  for (const std::int64_t row : order) {
    ++plan.split_rows[split[static_cast<std::size_t>(row)]];
  }

  plan.image_out = plan.image_in;
  if (options.resize > 0) {
    plan.image_out.height = options.resize;
    plan.image_out.width = options.resize;
  }
  plan.resizing = plan.image_out.height != plan.image_in.height ||
                  plan.image_out.width != plan.image_in.width;

  const std::size_t in_bytes = plan.image_in.bytes_per_image();
  const std::size_t out_bytes = plan.image_out.bytes_per_image();
  std::size_t step = std::max<std::size_t>(1, kStepBytes / std::max(in_bytes, out_bytes));
  if (plan.resizing) {
    const std::size_t values =
        (in_bytes + out_bytes) / pixel_bytes(plan.image_in.type) * sizeof(float);
    step = std::min(step, std::max<std::size_t>(1, kResizeBytes / values));
  }
  plan.step = std::clamp<std::size_t>(options.batch_size, 1, step);
}

// Sorts the objects under the file's root into those that follow the rows,
// those copied as they are, and those left behind.
void Rewrite::Impl::plan_objects() {
  const hid_t root = file.get();
  const auto rows = static_cast<hsize_t>(plan.rows_in);
  plan.carried = {"labels", "gt", "split"};
  for (const std::string& name : h5::link_names(root)) {
    if (name == "images" || name == "classes" || name == "labels" || name == "gt" ||
        name == "split" || is_mask_table_name(name)) {
      continue;
    }
    if (name == "removed" && options.drop_removed) {
      continue;  // purged with the rows it flags
    }
    switch (h5::object_kind(root, name)) {
      case h5::ObjectKind::missing:
        plan.not_carried.push_back(name + " (a link that leads nowhere)");
        continue;
      case h5::ObjectKind::dataset:
        break;
      default:
        plan.copied.push_back(name);
        continue;
    }
    const h5::DatasetInfo info = h5::describe(h5::open_dataset(root, name));
    if (info.holds_references) {
      // They point at objects of the input file and mean nothing in another.
      plan.not_carried.push_back(name + " (holds references into the input file)");
    } else if (info.shape.empty() || info.shape[0] != rows) {
      plan.copied.push_back(name);
    } else {
      plan.carried.push_back(name);
    }
  }
  for (const std::string& name : h5::attribute_names(root)) {
    plan.attributes += h5::attribute_holds_references(root, name) ? 0 : 1;
  }
}

void Rewrite::Impl::plan_masks() {
  const hid_t root = file.get();
  const std::string& path = source.path();
  std::vector<std::string> found;
  for (const char* name : {kMaskPixels, kMaskSample, kMaskNames}) {
    const h5::ObjectKind kind = h5::object_kind(root, name);
    if (kind == h5::ObjectKind::missing) {
      continue;
    }
    if (kind != h5::ObjectKind::dataset) {
      throw FormatError(std::format("{}: '{}' is part of the mask table and must be a dataset",
                                    path, name));
    }
    found.emplace_back(name);
  }
  if (found.empty()) {
    return;
  }
  const bool has_pixels = std::find(found.begin(), found.end(), kMaskPixels) != found.end();
  const bool has_sample = std::find(found.begin(), found.end(), kMaskSample) != found.end();
  if (!has_pixels || !has_sample) {
    throw FormatError(std::format(
        "{}: the mask table is incomplete: '{}' (the layers) and '{}' (the image row of each) "
        "go together, and the file has only '{}'",
        path, kMaskPixels, kMaskSample, found.front()));
  }

  const h5::DatasetInfo pixels = h5::describe(h5::open_dataset(root, kMaskPixels));
  if (pixels.shape.size() != 3 || pixels.holds_references || pixels.dtype == "str" ||
      pixels.dtype == "vlen") {
    throw FormatError(std::format(
        "{}: '{}' must hold one (height, width) layer of fixed-size values per mask, got {} "
        "of shape {}",
        path, kMaskPixels, pixels.dtype, h5::shape_text(pixels.shape)));
  }
  const h5::Dataset sample_dataset = h5::open_dataset(root, kMaskSample);
  const h5::DatasetInfo sample = h5::describe(sample_dataset);
  const bool integers = sample.dtype.starts_with("uint") || sample.dtype.starts_with("int");
  if (sample.shape.size() != 1 || sample.shape[0] != pixels.shape[0] || !integers) {
    throw FormatError(std::format(
        "{}: '{}' must hold one image row number per mask, shape ({},); got {} of shape {}",
        path, kMaskSample, pixels.shape[0], sample.dtype, h5::shape_text(sample.shape)));
  }
  masks.has_names = std::find(found.begin(), found.end(), kMaskNames) != found.end();
  if (masks.has_names) {
    const h5::DatasetInfo names = h5::describe(h5::open_dataset(root, kMaskNames));
    if (names.shape.empty() || names.shape[0] != pixels.shape[0] || names.holds_references) {
      throw FormatError(std::format(
          "{}: '{}' must hold one name per mask, {} of them; got shape {}", path, kMaskNames,
          pixels.shape[0], h5::shape_text(names.shape)));
    }
  }
  masks.present = true;
  masks.count = static_cast<std::int64_t>(pixels.shape[0]);
  masks.height = static_cast<std::int64_t>(pixels.shape[1]);
  masks.width = static_cast<std::int64_t>(pixels.shape[2]);
  if (masks.count > 0 && (masks.height < 1 || masks.width < 1)) {
    throw FormatError(std::format("{}: '{}' has empty layers, shape {}", path, kMaskPixels,
                                  h5::shape_text(pixels.shape)));
  }

  // A mask stays when its image row does, under that row's new number. One
  // that points outside the file belongs to no image and is dropped.
  std::vector<std::int64_t> new_row(static_cast<std::size_t>(plan.rows_in), -1);
  for (std::size_t i = 0; i < order.size(); ++i) {
    new_row[static_cast<std::size_t>(order[i])] = static_cast<std::int64_t>(i);
  }
  const std::vector<std::int64_t> rows = h5::read_integers(sample_dataset);
  for (std::size_t i = 0; i < rows.size(); ++i) {
    if (rows[i] < 0 || rows[i] >= plan.rows_in) {
      continue;
    }
    const std::int64_t row = new_row[static_cast<std::size_t>(rows[i])];
    if (row >= 0) {
      masks.keep.push_back(static_cast<std::int64_t>(i));
      masks.sample.push_back(row);
    }
  }
  plan.mask_table = true;
  plan.masks_in = masks.count;
  plan.masks_out = static_cast<std::int64_t>(masks.keep.size());
}

void Rewrite::Impl::copy_masks(hid_t out, RewriteResult& result) const {
  // With no mask left there is no table to write.
  if (masks.keep.empty()) {
    return;
  }
  const hid_t root = file.get();
  const h5::Dataset source_pixels = h5::open_dataset(root, kMaskPixels);
  const h5::Datatype type = h5::stored_type(source_pixels);
  const std::size_t element = H5Tget_size(type.get());
  // The layers follow the images to their new size.
  const std::int64_t out_height = plan.resizing ? plan.image_out.height : masks.height;
  const std::int64_t out_width = plan.resizing ? plan.image_out.width : masks.width;
  const bool resizing = out_height != masks.height || out_width != masks.width;
  const std::size_t in_bytes = static_cast<std::size_t>(masks.height * masks.width) * element;
  const std::size_t out_bytes = static_cast<std::size_t>(out_height * out_width) * element;
  const std::size_t kept = masks.keep.size();

  h5::DatasetLayout layout;
  if (options.gzip) {
    layout.chunk = {1, static_cast<hsize_t>(out_height), static_cast<hsize_t>(out_width)};
    layout.gzip_level = options.gzip_level;
  }
  const h5::Dataset target = h5::create_dataset(
      out, kMaskPixels, type.get(),
      {static_cast<hsize_t>(kept), static_cast<hsize_t>(out_height),
       static_cast<hsize_t>(out_width)},
      layout);
  note_skipped(result.attributes_skipped, kMaskPixels,
               h5::copy_attributes(source_pixels.get(), target.get()));

  const std::size_t step = std::clamp<std::size_t>(
      kMaskStepBytes / std::max<std::size_t>(1, std::max(in_bytes, out_bytes)), 1, 4096);
  std::vector<std::byte> stored(step * in_bytes);
  std::vector<std::byte> resized(resizing ? step * out_bytes : 0);
  for (std::size_t first = 0; first < kept; first += step) {
    const std::size_t count = std::min(step, kept - first);
    // keep is ascending: runs of neighbouring masks are one read each.
    std::size_t done = 0;
    while (done < count) {
      const std::int64_t start = masks.keep[first + done];
      std::size_t run = 1;
      while (done + run < count &&
             masks.keep[first + done + run] == start + static_cast<std::int64_t>(run)) {
        ++run;
      }
      h5::read_rows(source_pixels, static_cast<hsize_t>(start), static_cast<hsize_t>(run),
                    type.get(), stored.data() + done * in_bytes);
      done += run;
    }
    if (resizing) {
      for (std::size_t i = 0; i < count; ++i) {
        resize_nearest(std::span<const std::byte>(stored.data() + i * in_bytes, in_bytes),
                       masks.height, masks.width,
                       std::span<std::byte>(resized.data() + i * out_bytes, out_bytes),
                       out_height, out_width, element);
      }
    }
    h5::write_rows(target, static_cast<hsize_t>(first), static_cast<hsize_t>(count), type.get(),
                   resizing ? resized.data() : stored.data());
  }

  h5::write_dataset(out, kMaskSample, H5T_STD_I64LE, H5T_NATIVE_INT64,
                    {static_cast<hsize_t>(kept)}, masks.sample.data());
  {
    const h5::Dataset source_sample = h5::open_dataset(root, kMaskSample);
    const h5::Dataset target_sample = h5::open_dataset(out, kMaskSample);
    note_skipped(result.attributes_skipped, kMaskSample,
                 h5::copy_attributes(source_sample.get(), target_sample.get()));
  }
  if (masks.has_names) {
    const h5::Dataset source_names = h5::open_dataset(root, kMaskNames);
    const h5::Dataset target_names = h5::copy_rows(source_names, out, kMaskNames, masks.keep);
    note_skipped(result.attributes_skipped, kMaskNames,
                 h5::copy_attributes(source_names.get(), target_names.get()));
  }
}

void Rewrite::Impl::copy_images(const h5::Dataset& images, const ImageResizer& resize,
                                const RewriteProgress& progress) const {
  const std::size_t in_bytes = plan.image_in.bytes_per_image();
  const std::size_t out_bytes = plan.image_out.bytes_per_image();
  const hid_t type = little_endian_type(plan.image_out.type);
  const std::size_t total = order.size();
  const std::size_t step = plan.step;

  ImageReader reader = source.reader();
  std::vector<std::byte> stored(step * in_bytes);
  std::vector<std::byte> resized(plan.resizing ? step * out_bytes : 0);
  std::vector<std::byte> scratch;  // only for a step whose rows are out of order
  std::vector<std::size_t> by_row(step);
  std::vector<std::int64_t> ascending(step);

  for (std::size_t first = 0; first < total; first += step) {
    const std::size_t count = std::min(step, total - first);
    const std::span<const std::int64_t> rows(order.data() + first, count);
    const std::span<std::byte> block(stored.data(), count * in_bytes);
    if (std::is_sorted(rows.begin(), rows.end())) {
      reader.read(rows, block);
    } else {
      // Read in ascending row order - neighbours become one read, and a
      // compressed chunk is decompressed once - then put each image at its
      // place in the output order. Only a step that spans two splits of a
      // --sort-split run comes here.
      std::iota(by_row.begin(), by_row.begin() + static_cast<std::ptrdiff_t>(count),
                std::size_t{0});
      std::stable_sort(by_row.begin(), by_row.begin() + static_cast<std::ptrdiff_t>(count),
                       [&](std::size_t a, std::size_t b) { return rows[a] < rows[b]; });
      for (std::size_t i = 0; i < count; ++i) {
        ascending[i] = rows[by_row[i]];
      }
      scratch.resize(step * in_bytes);
      reader.read(std::span<const std::int64_t>(ascending.data(), count),
                  std::span<std::byte>(scratch.data(), count * in_bytes));
      for (std::size_t i = 0; i < count; ++i) {
        std::memcpy(stored.data() + by_row[i] * in_bytes, scratch.data() + i * in_bytes,
                    in_bytes);
      }
    }
    const std::byte* data = stored.data();
    if (plan.resizing) {
      resize(block, count, std::span<std::byte>(resized.data(), count * out_bytes));
      data = resized.data();
    }
    h5::write_rows(images, static_cast<hsize_t>(first), static_cast<hsize_t>(count), type, data);
    if (progress) {
      progress(static_cast<std::int64_t>(first + count), static_cast<std::int64_t>(total));
    }
  }
}

Rewrite::Rewrite(const RewriteOptions& options) {
  if (options.resize < 0) {
    throw std::invalid_argument("the size to resize to cannot be negative");
  }
  if (options.gzip && (options.gzip_level < 0 || options.gzip_level > 9)) {
    throw std::invalid_argument("the gzip level runs from 0 to 9");
  }
  impl_ = std::make_unique<Impl>(options);
  const std::scoped_lock lock(h5::library_mutex());
  h5::quiet_errors();
  impl_->file = h5::open_file(options.input);
  impl_->plan_rows();
  impl_->plan_objects();
  impl_->plan_masks();
}

Rewrite::~Rewrite() = default;

const SnippetFile& Rewrite::source() const noexcept { return impl_->source; }
const RewritePlan& Rewrite::plan() const noexcept { return impl_->plan; }
std::span<const std::int64_t> Rewrite::order() const noexcept { return impl_->order; }

RewriteResult Rewrite::run(const std::string& path, const ImageResizer& resize,
                           const RewriteProgress& progress) {
  const Impl& impl = *impl_;
  const RewritePlan& plan = impl.plan;
  {
    std::error_code ignored;
    if (std::filesystem::equivalent(util::to_path(path), util::to_path(impl.options.input),
                                    ignored)) {
      throw std::invalid_argument(
          std::format("{} is the input file: the output must be a different file", path));
    }
  }
  if (plan.resizing && !resize) {
    throw std::invalid_argument("the rewrite resizes the images and was given nothing to do it");
  }

  RewriteResult result;
  const std::scoped_lock lock(h5::library_mutex());
  const hid_t in = impl.file.get();
  const h5::File out_file = h5::create_file(path);
  const hid_t out = out_file.get();

  // ---- the file's attributes --------------------------------------------------
  note_skipped(result.attributes_skipped, {}, h5::copy_attributes(in, out));
  if (plan.resizing) {
    // A writer that recorded the snippet size keeps a true record.
    const auto record = [out](const char* name, std::int64_t value) {
      const htri_t found = H5Aexists(out, name);
      if (found < 0) {
        h5::fail(std::format("cannot look up attribute '{}'", name));
      }
      if (found > 0) {
        h5::write_attribute(out, name, value);
      }
    };
    record("height", plan.image_out.height);
    record("width", plan.image_out.width);
  }

  // ---- images: created first, filled last -------------------------------------
  const ImageFormat& image = plan.image_out;
  const std::vector<hsize_t> shape{static_cast<hsize_t>(plan.rows_out),
                                   static_cast<hsize_t>(image.height),
                                   static_cast<hsize_t>(image.width),
                                   static_cast<hsize_t>(image.channels)};
  h5::DatasetLayout layout;
  if (impl.options.gzip) {
    layout.chunk = {1, shape[1], shape[2], shape[3]};
    layout.gzip_level = impl.options.gzip_level;
  }
  const h5::Dataset images =
      h5::create_dataset(out, "images", little_endian_type(image.type), shape, layout);
  note_skipped(result.attributes_skipped, "images",
               h5::copy_attributes(h5::open_dataset(in, "images").get(), images.get()));

  // ---- everything aligned to the rows, in their new order -----------------------
  for (const std::string& name : plan.carried) {
    const h5::Dataset source = h5::open_dataset(in, name);
    const h5::Dataset target = h5::copy_rows(source, out, name, impl.order);
    note_skipped(result.attributes_skipped, name,
                 h5::copy_attributes(source.get(), target.get()));
  }
  h5::write_strings(out, "classes", impl.source.classes());
  note_skipped(result.attributes_skipped, "classes",
               h5::copy_attributes(h5::open_dataset(in, "classes").get(),
                                   h5::open_dataset(out, "classes").get()));
  for (const std::string& name : plan.copied) {
    h5::copy_object(in, name, out);
  }
  impl.copy_masks(out, result);

  impl.copy_images(images, resize, progress);
  h5::flush(out_file);
  return result;
}

}  // namespace mic::data
