// mic infer: blind sliding-window inference over whole images.
//
// Each image is cut into windows of a given size and stride (row by row, the
// last row and column pulled inward so the right and bottom edges are
// covered), every window goes through the checkpoint's network with the
// preprocessing it was trained with, and the thresholds stored in the
// checkpoint decide: a window is a detection when it is accepted as a genuine
// class.
//
// Written to the output directory:
//   detections.csv   every accepted window: image, x, y, w, h, class, score
//   gt_results.csv   with --gt: every labelled point, hit or missed
//   summary.json     the run's facts, one entry per image, and with --gt the
//                    analytics over every window (false positives per image,
//                    specificity at fixed recalls, per-class counts and ROC
//                    areas, window-level confusion matrices)
//   windows.h5       every window's position and class probabilities, for
//                    the images with ground truth (--windows all: for every
//                    image; none: not written) - what the Python report code
//                    needs to draw its figures without running the network
//                    again
//
// The PDF report and the overlay images of inference.py are figures and stay
// in Python.
#include "apps/mic/commands.h"

#include "apps/mic/shared.h"
#include "detect/detect.h"
#include "engine/scorer.h"
#include "h5/h5.h"
#include "image/image.h"
#include "metrics/metrics.h"
#include "util/made_dirs.h"
#include "util/path.h"
#include "util/read_ahead.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mic::app {

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;

std::string lower_ascii(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return text;
}

// Files as given; directories scanned (their top level, or all of it) for
// the extensions the image reader knows, in name order.
std::vector<std::string> gather_images(const std::vector<std::string>& inputs, bool recursive) {
  std::vector<std::string> paths;
  for (const std::string& input : inputs) {
    const fs::path given = util::to_path(input);
    std::error_code error;
    if (fs::is_directory(given, error)) {
      std::vector<std::string> found;
      const auto consider = [&](const fs::directory_entry& entry) {
        std::error_code ignored;
        const std::string name = util::to_utf8(entry.path());
        if (entry.is_regular_file(ignored) && image::has_image_extension(name)) {
          found.push_back(name);
        }
      };
      if (recursive) {
        for (const fs::directory_entry& entry : fs::recursive_directory_iterator(
                 given, fs::directory_options::skip_permission_denied)) {
          consider(entry);
        }
      } else {
        for (const fs::directory_entry& entry : fs::directory_iterator(given)) {
          consider(entry);
        }
      }
      // In name order, and the same order on every system: Windows parts a
      // path with a backslash, which sorts after the digits and capitals,
      // and a slash before them.
      const auto key = [](std::string name) {
        std::replace(name.begin(), name.end(), '\\', '/');
        return name;
      };
      std::sort(found.begin(), found.end(), [&key](const std::string& a, const std::string& b) {
        return key(a) < key(b);
      });
      paths.insert(paths.end(), found.begin(), found.end());
    } else if (fs::is_regular_file(given, error)) {
      paths.push_back(input);
    } else {
      throw std::runtime_error(std::format("input not found: {}", input));
    }
  }
  if (paths.empty()) {
    throw std::runtime_error("no image files found in the given inputs");
  }

  // Ground truth is matched by file name alone, so the same name in two
  // directories would share an entry: say so up front.
  std::map<std::string, std::vector<std::string>> by_name;
  for (const std::string& path : paths) {
    by_name[lower_ascii(util::to_utf8(util::to_path(path).filename()))].push_back(path);
  }
  std::size_t clashes = 0;
  for (const auto& [name, places] : by_name) {
    clashes += places.size() > 1 ? 1U : 0U;
  }
  if (clashes != 0) {
    std::cout << std::format(
        "WARNING: {} filename(s) appear in more than one place; ground truth is matched by "
        "filename only, so these will share entries:\n",
        clashes);
    for (const auto& [name, places] : by_name) {
      if (places.size() > 1) {
        std::string line = "  ";
        for (std::size_t i = 0; i < places.size(); ++i) {
          line += (i == 0 ? "" : "  |  ") + places[i];
        }
        std::cout << line << '\n';
      }
    }
  }
  return paths;
}

// Everything kept about one image.
struct ImageRecord {
  std::string path;
  std::int64_t width = 0;
  std::int64_t height = 0;
  detect::Grid grid;                // positions dropped unless the windows are kept
  std::size_t windows = 0;
  std::vector<float> probabilities;  // empty unless the windows are kept
  std::vector<detect::Detection> found;
  std::optional<detect::GtScore> gt;
  bool flagged = false;
};

std::string join_names(const std::vector<std::string>& names) {
  std::string out;
  for (std::size_t i = 0; i < names.size(); ++i) {
    out += (i == 0 ? "" : ", ") + names[i];
  }
  return out;
}

Json number(std::optional<double> value) { return value ? Json(*value) : Json(nullptr); }

Json matrix_rows(const std::vector<std::int64_t>& counts, std::size_t side) {
  Json rows = Json::array();
  for (std::size_t r = 0; r < side; ++r) {
    rows.push_back(std::vector<std::int64_t>(
        counts.begin() + static_cast<std::ptrdiff_t>(r * side),
        counts.begin() + static_cast<std::ptrdiff_t>((r + 1) * side)));
  }
  return rows;
}

// windows.h5: the images whose windows were kept, one after another.
void write_windows(const std::string& path, const std::vector<const ImageRecord*>& kept,
                   const std::vector<std::string>& classes,
                   const metrics::Thresholds& thresholds) {
  const std::size_t class_count = classes.size();
  std::vector<std::string> names;
  std::vector<std::int64_t> width;
  std::vector<std::int64_t> height;
  std::vector<std::int64_t> window_width;
  std::vector<std::int64_t> window_height;
  std::vector<std::int64_t> first;
  std::vector<std::int64_t> count;
  std::vector<std::uint8_t> has_gt;
  std::vector<std::int64_t> x;
  std::vector<std::int64_t> y;
  std::vector<float> probabilities;
  std::vector<std::int32_t> predicted;
  std::vector<std::uint8_t> accepted;
  for (const ImageRecord* record : kept) {
    names.push_back(record->path);
    width.push_back(record->width);
    height.push_back(record->height);
    window_width.push_back(record->grid.window_width);
    window_height.push_back(record->grid.window_height);
    first.push_back(static_cast<std::int64_t>(x.size()));
    count.push_back(static_cast<std::int64_t>(record->grid.size()));
    has_gt.push_back(record->gt ? 1 : 0);
    x.insert(x.end(), record->grid.x.begin(), record->grid.x.end());
    y.insert(y.end(), record->grid.y.begin(), record->grid.y.end());
    probabilities.insert(probabilities.end(), record->probabilities.begin(),
                         record->probabilities.end());
    if (record->grid.size() != 0) {
      const metrics::Probabilities view{record->probabilities, record->grid.size(), class_count};
      const std::vector<std::int32_t> genuine = metrics::genuine_argmax(view);
      const std::vector<std::int32_t> decided = metrics::final_prediction(view, thresholds);
      predicted.insert(predicted.end(), genuine.begin(), genuine.end());
      for (const std::int32_t call : decided) {
        accepted.push_back(call != view.hard_negative() ? 1 : 0);
      }
    }
  }

  const std::scoped_lock lock(h5::library_mutex());
  const h5::File file = h5::create_file(path);
  h5::write_attribute(file.get(), "mic_format", std::string("windows"));
  h5::write_attribute(file.get(), "mic_format_version", std::int64_t{1});
  h5::write_strings(file.get(), "classes", classes);
  const auto images = static_cast<hsize_t>(kept.size());
  const auto total = static_cast<hsize_t>(x.size());
  h5::write_strings(file.get(), "images", names);
  const auto per_image = [&](const char* name, const std::vector<std::int64_t>& values) {
    h5::write_dataset(file.get(), name, H5T_STD_I64LE, H5T_NATIVE_INT64, {images},
                      values.data());
  };
  per_image("image_width", width);
  per_image("image_height", height);
  per_image("window_width", window_width);
  per_image("window_height", window_height);
  per_image("first_window", first);
  per_image("window_count", count);
  h5::write_dataset(file.get(), "has_ground_truth", H5T_STD_U8LE, H5T_NATIVE_UINT8, {images},
                    has_gt.data());
  h5::write_dataset(file.get(), "x", H5T_STD_I32LE, H5T_NATIVE_INT64, {total}, x.data());
  h5::write_dataset(file.get(), "y", H5T_STD_I32LE, H5T_NATIVE_INT64, {total}, y.data());
  h5::write_dataset(file.get(), "probs", H5T_IEEE_F32LE, H5T_NATIVE_FLOAT,
                    {total, static_cast<hsize_t>(class_count)}, probabilities.data());
  h5::write_dataset(file.get(), "predicted", H5T_STD_U16LE, H5T_NATIVE_INT32, {total},
                    predicted.data());
  h5::write_dataset(file.get(), "accepted", H5T_STD_U8LE, H5T_NATIVE_UINT8, {total},
                    accepted.data());
  h5::flush(file);
}

}  // namespace

int run_infer(const InferOptions& options) {
  if (options.window_width < 1 || options.window_height < 1 || options.stride_x < 1 ||
      options.stride_y < 0) {
    throw std::invalid_argument("the window size and the strides must be at least 1");
  }
  if (options.windows != "gt" && options.windows != "all" && options.windows != "none") {
    throw std::invalid_argument("--windows is gt, all or none");
  }
  const std::int64_t stride_y = options.stride_y == 0 ? options.stride_x : options.stride_y;

  const TrainedCheckpoint loaded = load_trained_checkpoint(options.checkpoint);
  const ckpt::Meta& meta = loaded.checkpoint.meta;
  const std::vector<std::string>& classes = meta.classes;
  if (options.grayscale && meta.in_channels != 3) {
    throw std::runtime_error(std::format(
        "--grayscale applies to 3-channel models; this checkpoint takes {}-band input",
        meta.in_channels));
  }
  metrics::Thresholds thresholds;
  thresholds.global = meta.threshold;
  if (meta.per_class()) {
    thresholds.per_class = meta.class_thresholds;
  }

  const std::vector<std::string> paths = gather_images(options.images, options.recursive);
  std::optional<detect::GroundTruth> truth;
  if (!options.gt.empty()) {
    truth = detect::GroundTruth::load(options.gt);
  }

  engine::ScorerOptions scorer_options;
  scorer_options.device = options.device;
  scorer_options.amp = options.amp;
  scorer_options.batch_size = options.batch_size;
  engine::Scorer scorer(loaded.checkpoint, scorer_options);

  const bool native =
      options.window_height == meta.input_height && options.window_width == meta.input_width;
  std::cout << std::format("model input {}x{}; windows {}x{}{}\n", meta.input_height,
                           meta.input_width, options.window_width, options.window_height,
                           native ? " fed natively (no resize)" : " resized to it");

  const fs::path out_dir = util::to_path(
      options.out_dir.empty() ? "inference_" + utc_stamp() : options.out_dir);
  // Made before the images are scored, so that a folder that cannot be made
  // is found now and not after the work; taken away again when the run stops
  // at an image it cannot read, which leaves nothing behind.
  util::MadeDirectories folder(out_dir);

  std::vector<ImageRecord> records;
  records.reserve(paths.size());
  std::size_t matched = 0;
  // Read and fitted to the model on threads, ahead of the image being
  // scored, and scored in the order they were named.
  util::ReadAhead<image::Scene> scenes(paths.size(), [&](std::size_t i) {
    return image::for_model(image::read(paths[i]), meta.in_channels, options.grayscale, paths[i]);
  });
  for (const std::string& path : paths) {
    const image::Scene scene = scenes.next();
    ImageRecord record;
    record.path = path;
    record.width = scene.width;
    record.height = scene.height;
    record.grid = detect::make_grid(scene.width, scene.height, options.window_width,
                                    options.window_height, options.stride_x, stride_y);
    record.windows = record.grid.size();
    record.probabilities =
        scorer.score(scene.pixels, scene.format(), record.grid.window_width,
                     record.grid.window_height, record.grid.x, record.grid.y);
    const metrics::Probabilities view{record.probabilities, record.windows, classes.size()};
    record.found = detect::detections(record.grid, view, thresholds);

    const std::string name = util::to_utf8(util::to_path(path).filename());
    if (truth) {
      if (const detect::GtImage* entry = truth->find(name); entry != nullptr) {
        record.gt = detect::score_ground_truth(*entry, scene.width, scene.height, record.found,
                                               classes);
        ++matched;
      }
    }
    const bool misses = record.gt && record.gt->hit < record.gt->scored;
    record.flagged = !record.found.empty() || misses;

    std::string gt_text;
    if (record.gt) {
      gt_text = std::format(", gt {}/{} hit, {} FP windows", record.gt->hit, record.gt->scored,
                            record.gt->fp_windows);
      if (!record.gt->unknown_classes.empty()) {
        gt_text += " (unknown classes: " + join_names(record.gt->unknown_classes) + ")";
      }
    }
    std::cout << std::format("{}: {} windows, {} detections{}{}\n", name, record.windows,
                             record.found.size(), gt_text, record.flagged ? "  <- flagged" : "");

    // Every window's probabilities are kept for the analytics of the images
    // with ground truth, and for windows.h5 where it was asked for.
    const bool keep = record.gt.has_value() || options.windows == "all";
    if (!keep) {
      record.probabilities = {};
      record.grid.x = {};
      record.grid.y = {};
    }
    records.push_back(std::move(record));
  }

  // ---- analytics over the images with ground truth ---------------------------------
  std::optional<detect::Analytics> analytics;
  if (truth) {
    std::cout << std::format("ground truth: {}/{} input images matched in {}\n", matched,
                             records.size(), options.gt);
    std::vector<detect::ImageWindows> with_truth;
    for (const ImageRecord& record : records) {
      if (record.gt) {
        with_truth.push_back(detect::ImageWindows{
            &record.grid,
            metrics::Probabilities{record.probabilities, record.grid.size(), classes.size()},
            &*record.gt});
      }
    }
    analytics = detect::analyse(with_truth, classes, thresholds);
    if (analytics) {
      const std::vector<std::int64_t>& counts = analytics->fp_counts;
      std::string detail;
      if (counts.size() > 20) {
        const auto nonzero = std::count_if(counts.begin(), counts.end(),
                                           [](std::int64_t count) { return count != 0; });
        detail = std::format("{} of {} images with FPs, max {}", nonzero, counts.size(),
                             *std::max_element(counts.begin(), counts.end()));
      } else {
        detail = "counts: [";
        for (std::size_t i = 0; i < counts.size(); ++i) {
          detail += std::format("{}{}", i == 0 ? "" : ", ", counts[i]);
        }
        detail += "]";
      }
      std::cout << std::format("false positives per image: mean {:.2f}, std {:.2f} ({})\n",
                               analytics->fp_mean, analytics->fp_std, detail);
      for (const detect::SpecAtRecall& row : analytics->spec_at_recall) {
        std::cout << std::format("  specificity at {:.0f}% recall: {:.4f} (threshold {:.4f})\n",
                                 row.target * 100.0, row.specificity, row.threshold);
      }
    }
  }

  // ---- detections.csv ------------------------------------------------------------------
  folder.keep();
  std::string csv = "image,x,y,w,h,class,score\n";
  std::size_t total_windows = 0;
  std::size_t total_found = 0;
  std::size_t total_flagged = 0;
  for (const ImageRecord& record : records) {
    total_windows += record.windows;
    total_found += record.found.size();
    total_flagged += record.flagged ? 1U : 0U;
    for (const detect::Detection& detection : record.found) {
      csv += std::format("{},{},{},{},{},{},{:.6f}\n", csv_field(record.path), detection.x,
                         detection.y, detection.w, detection.h,
                         csv_field(classes[static_cast<std::size_t>(detection.class_index)]),
                         detection.score);
    }
  }
  write_text(out_dir / "detections.csv", csv);

  // ---- gt_results.csv ------------------------------------------------------------------
  if (truth) {
    csv = "image,label_id,class,x,y,hit,best_score,known_class\n";
    for (const ImageRecord& record : records) {
      if (!record.gt) {
        continue;
      }
      for (const detect::GtPoint& point : record.gt->points) {
        csv += std::format("{},{},{},{:.1f},{:.1f},{},{},{}\n", csv_field(record.path),
                           csv_field(point.id), csv_field(point.class_name), point.x, point.y,
                           point.hit ? 1 : 0,
                           point.score ? std::format("{:.6f}", *point.score) : std::string(),
                           point.known ? 1 : 0);
      }
    }
    write_text(out_dir / "gt_results.csv", csv);
  }

  // ---- windows.h5 ----------------------------------------------------------------------
  std::vector<const ImageRecord*> kept;
  if (options.windows != "none") {
    for (const ImageRecord& record : records) {
      if (record.gt.has_value() || options.windows == "all") {
        kept.push_back(&record);
      }
    }
  }
  if (!kept.empty()) {
    write_windows(util::to_utf8(out_dir / "windows.h5"), kept, classes, thresholds);
  }

  // ---- summary.json --------------------------------------------------------------------
  const double seconds = scorer.seconds();
  const double rate = seconds > 0.0 ? static_cast<double>(scorer.windows()) / seconds : 0.0;
  Json document = Json::object();
  document["checkpoint"] = loaded.path;
  document["epoch"] = meta.epoch;
  document["arch"] = meta.arch;
  document["classes"] = classes;
  document["threshold"] = meta.threshold;
  document["threshold_mode"] = meta.per_class() ? "per-class" : "global";
  document["class_thresholds"] = meta.per_class() ? Json(meta.class_thresholds) : Json(nullptr);
  document["model_input"] = {{"height", meta.input_height}, {"width", meta.input_width}};
  document["window"] = {{"width", options.window_width}, {"height", options.window_height}};
  document["stride"] = {{"x", options.stride_x}, {"y", stride_y}};
  document["grayscale"] = options.grayscale;
  Json image_list = Json::array();
  for (const ImageRecord& record : records) {
    Json entry = Json::object();
    entry["path"] = record.path;
    entry["width"] = record.width;
    entry["height"] = record.height;
    entry["window_width"] = record.grid.window_width;
    entry["window_height"] = record.grid.window_height;
    entry["windows"] = record.windows;
    entry["detections"] = record.found.size();
    entry["flagged"] = record.flagged;
    if (record.gt) {
      entry["gt"] = {{"scored", record.gt->scored},
                     {"hit", record.gt->hit},
                     {"fp_windows", record.gt->fp_windows},
                     {"unknown_classes", record.gt->unknown_classes}};
    } else {
      entry["gt"] = nullptr;
    }
    image_list.push_back(std::move(entry));
  }
  document["images"] = std::move(image_list);
  document["totals"] = {{"images", records.size()},
                        {"windows", total_windows},
                        {"detections", total_found},
                        {"flagged_images", total_flagged}};
  if (truth) {
    Json gt = Json::object();
    gt["file"] = options.gt;
    gt["matched_images"] = matched;
    if (analytics) {
      const std::size_t side = classes.size();  // genuine classes + 1
      gt["windows"] = analytics->windows;
      gt["windows_on_a_point"] = analytics->on_point;
      gt["fp_counts"] = analytics->fp_counts;
      gt["fp_mean"] = analytics->fp_mean;
      gt["fp_std"] = analytics->fp_std;
      Json spec = Json::array();
      for (const detect::SpecAtRecall& row : analytics->spec_at_recall) {
        spec.push_back({{"target", row.target},
                        {"threshold", row.threshold},
                        {"recall", row.recall},
                        {"specificity", row.specificity}});
      }
      gt["spec_at_recall"] = std::move(spec);
      Json per_class = Json::array();
      for (const detect::ClassSummary& summary : analytics->per_class) {
        per_class.push_back({{"class", summary.name},
                             {"points", summary.points},
                             {"hit", summary.hit},
                             {"classified", summary.classified},
                             {"confused", summary.confused},
                             {"rejected", summary.rejected},
                             {"auc", number(summary.auc)}});
      }
      gt["per_class"] = std::move(per_class);
      std::vector<std::string> row_names(classes.begin(), classes.end() - 1);
      std::vector<std::string> column_names = row_names;
      row_names.emplace_back("background");
      column_names.push_back(classes.back());
      gt["confusion_rows"] = row_names;
      gt["confusion_cols"] = column_names;
      Json confusions = Json::array();
      for (const detect::WindowConfusion& confusion : analytics->confusions) {
        confusions.push_back(
            {{"label", confusion.label}, {"matrix", matrix_rows(confusion.counts, side)}});
      }
      gt["confusions"] = std::move(confusions);
    }
    document["ground_truth"] = std::move(gt);
  } else {
    document["ground_truth"] = nullptr;
  }
  document["inference"] = {{"device", scorer.device()},
                           {"amp", scorer.amp()},
                           {"batch_size", options.batch_size},
                           {"seconds", seconds},
                           {"windows_per_second", rate}};
  // A path that is not UTF-8 (Linux allows any bytes in a name) goes in with
  // the bytes JSON cannot hold replaced: the work is not lost to a name.
  write_text(out_dir / "summary.json",
             document.dump(1, ' ', false, Json::error_handler_t::replace) + "\n");

  std::cout << std::format(
      "\n{} images, {} windows, {} detections, {} images flagged\n"
      "inference: {} windows in {:.2f} s ({:.0f} windows/s) on {}{}\n",
      records.size(), total_windows, total_found, total_flagged, scorer.windows(), seconds, rate,
      scorer.device(), scorer.amp() ? ", mixed precision" : "");
  std::cout << std::format("outputs written to {}\n", util::to_utf8(out_dir));
  return 0;
}

}  // namespace mic::app
