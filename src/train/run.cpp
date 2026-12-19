#include "train/run.h"

#include "ckpt/checkpoint.h"
#include "data/snippet_file.h"
#include "engine/torch_file.h"
#include "engine/trainer.h"
#include "metrics/metrics.h"
#include "train/controller.h"
#include "train/sampler.h"
#include "train/schedule.h"
#include "util/path.h"
#include "util/text.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mic::train {

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;

constexpr const char* kMinerScores = "miner.scores";
constexpr const char* kMinerSeen = "miner.seen";
constexpr const char* kMinedCsv = "mined_hard_negatives.csv";
// The trained weights, kept beside the averaged ones a checkpoint is for.
constexpr std::string_view kRawPrefix = "raw.";
// The smart controller's files.
constexpr const char* kCycleBest = "cycle_best.ckpt.h5";
constexpr const char* kMilestone = "milestone.ckpt.h5";
constexpr const char* kResultFile = "result.json";
constexpr const char* kSnapshots = "snapshots";

// ---- the operating point of one epoch -------------------------------------------

struct Operating {
  double threshold = 0.0;
  bool target_met = false;
  double recall = 0.0;
  metrics::RecallAgg agg = metrics::RecallAgg::harmonic;
  std::vector<metrics::ClassRecall> per_class_recall;
  double specificity = 0.0;
  double max_recall = 0.0;
  std::vector<std::int64_t> predicted_counts;
  std::vector<std::int64_t> accepted_counts;
  std::vector<double> class_thresholds;  // empty unless per-class
  std::vector<std::int32_t> fallback_classes;
  bool recall_weighted = false;
  double auroc = std::numeric_limits<double>::quiet_NaN();

  [[nodiscard]] double threshold_of(std::int32_t c) const {
    return class_thresholds.empty() ? threshold : class_thresholds[static_cast<std::size_t>(c)];
  }
  [[nodiscard]] std::pair<double, double> threshold_range() const {
    if (class_thresholds.empty()) {
      return {threshold, threshold};
    }
    const auto [low, high] = std::minmax_element(class_thresholds.begin(), class_thresholds.end());
    return {*low, *high};
  }
};

// weights: one per sample for the recalls (the labeller's confidence), or
// empty.
Operating score(const std::vector<float>& values, std::span<const std::int32_t> labels,
                std::size_t classes, const Options& o, std::span<const double> weights) {
  const metrics::Probabilities probs{values, labels.size(), classes};
  const metrics::RecallAgg agg = metrics::parse_recall_agg(o.recall_agg);
  Operating op;
  if (o.threshold_mode == "per-class") {
    metrics::ClassSweep sweep = metrics::sweep_class_thresholds(
        probs, labels, o.target_recall, agg, o.min_threshold, o.per_class_min_count, weights);
    op.threshold = sweep.threshold;
    op.target_met = sweep.target_met;
    op.recall = sweep.recall;
    op.per_class_recall = std::move(sweep.per_class_recall);
    op.specificity = sweep.specificity;
    op.max_recall = sweep.max_recall;
    op.predicted_counts = std::move(sweep.predicted_counts);
    op.accepted_counts = std::move(sweep.accepted_counts);
    op.class_thresholds = std::move(sweep.class_thresholds);
    op.fallback_classes = std::move(sweep.fallback_classes);
    op.recall_weighted = sweep.recall_weighted;
  } else {
    metrics::Sweep sweep =
        metrics::sweep_threshold(probs, labels, o.target_recall, agg, o.min_threshold, weights);
    op.threshold = sweep.threshold;
    op.target_met = sweep.target_met;
    op.recall = sweep.recall;
    op.per_class_recall = std::move(sweep.per_class_recall);
    op.specificity = sweep.specificity;
    op.max_recall = sweep.max_recall;
    op.predicted_counts = std::move(sweep.predicted_counts);
    op.accepted_counts = std::move(sweep.accepted_counts);
    op.recall_weighted = sweep.recall_weighted;
  }
  op.agg = agg;
  op.auroc = metrics::genuine_auroc(probs, labels).value_or(std::numeric_limits<double>::quiet_NaN());
  return op;
}

// As the checkpoint keeps it under "val_metrics". Classes are keyed by their
// index as text; a value that does not exist is null.
Json to_json(const Operating& op) {
  const auto by_class = [](const std::vector<std::int64_t>& counts) {
    Json out = Json::object();
    for (std::size_t c = 0; c < counts.size(); ++c) {
      out[std::to_string(c)] = counts[c];
    }
    return out;
  };
  Json out = Json::object();
  out["threshold"] = op.threshold;
  out["target_met"] = op.target_met;
  out["recall"] = op.recall;
  out["recall_agg"] = std::string(metrics::recall_agg_name(op.agg));
  Json recalls = Json::object();
  for (const metrics::ClassRecall& entry : op.per_class_recall) {
    recalls[std::to_string(entry.class_index)] = entry.recall;
  }
  out["per_class_recall"] = std::move(recalls);
  out["specificity"] = op.specificity;
  out["max_recall"] = op.max_recall;
  out["auroc"] = op.auroc;
  out["predicted_counts"] = by_class(op.predicted_counts);
  out["accepted_counts"] = by_class(op.accepted_counts);
  if (op.class_thresholds.empty()) {
    out["class_thresholds"] = nullptr;
  } else {
    Json thresholds = Json::object();
    for (std::size_t c = 0; c < op.class_thresholds.size(); ++c) {
      thresholds[std::to_string(c)] = op.class_thresholds[c];
    }
    out["class_thresholds"] = std::move(thresholds);
  }
  out["fallback_classes"] = op.fallback_classes;
  out["recall_weighted"] = op.recall_weighted;
  return out;
}

// Back from a checkpoint's "val_metrics". Nothing when the text is not what
// to_json writes.
std::optional<Operating> operating_from(const Json& in) {
  if (!in.is_object()) {
    return std::nullopt;
  }
  try {
    Operating op;
    op.threshold = in.at("threshold").get<double>();
    op.target_met = in.at("target_met").get<bool>();
    op.recall = in.at("recall").get<double>();
    op.agg = metrics::parse_recall_agg(in.at("recall_agg").get<std::string>());
    for (const auto& [index, recall] : in.at("per_class_recall").items()) {
      metrics::ClassRecall entry;
      entry.class_index = static_cast<std::int32_t>(std::stol(index));
      entry.recall = recall.get<double>();
      op.per_class_recall.push_back(entry);
    }
    std::sort(op.per_class_recall.begin(), op.per_class_recall.end(),
              [](const metrics::ClassRecall& a, const metrics::ClassRecall& b) {
                return a.class_index < b.class_index;
              });
    const auto number = [&in](const char* key) {
      const Json& value = in.at(key);
      return value.is_number() ? value.get<double>() : std::numeric_limits<double>::quiet_NaN();
    };
    op.specificity = number("specificity");
    op.max_recall = number("max_recall");
    op.auroc = number("auroc");
    const auto counts = [&in](const char* key) {
      std::vector<std::int64_t> out;
      for (const auto& [index, count] : in.at(key).items()) {
        const auto c = static_cast<std::size_t>(std::stol(index));
        if (out.size() <= c) {
          out.resize(c + 1, 0);
        }
        out[c] = count.get<std::int64_t>();
      }
      return out;
    };
    op.predicted_counts = counts("predicted_counts");
    op.accepted_counts = counts("accepted_counts");
    if (const Json& thresholds = in.at("class_thresholds"); thresholds.is_object()) {
      for (const auto& [index, threshold] : thresholds.items()) {
        const auto c = static_cast<std::size_t>(std::stol(index));
        if (op.class_thresholds.size() <= c) {
          op.class_thresholds.resize(c + 1, op.threshold);
        }
        op.class_thresholds[c] = threshold.get<double>();
      }
    }
    op.fallback_classes = in.at("fallback_classes").get<std::vector<std::int32_t>>();
    op.recall_weighted = in.value("recall_weighted", false);
    return op;
  } catch (const std::exception&) {
    return std::nullopt;
  }
}

// ---- small things ------------------------------------------------------------------

std::string local_stamp() {
  const std::time_t now = std::time(nullptr);
  std::tm parts{};
#ifdef _WIN32
  localtime_s(&parts, &now);
#else
  localtime_r(&now, &parts);
#endif
  char text[32];
  std::strftime(text, sizeof text, "%Y%m%d_%H%M%S", &parts);
  return text;
}

// The value of an environment variable as a path; empty when it is not set.
fs::path environment_path(const char* name) {
#ifdef _WIN32
  const std::wstring wide_name(name, name + std::strlen(name));
  wchar_t* value = nullptr;
  std::size_t length = 0;
  if (_wdupenv_s(&value, &length, wide_name.c_str()) != 0 || value == nullptr) {
    return {};
  }
  fs::path path(value);
  std::free(value);
  return path;
#else
  const char* const value = std::getenv(name);
  return value == nullptr ? fs::path() : fs::path(value);
#endif
}

void write_file(const fs::path& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary);
  out << text;
  out.close();
  if (!out) {
    throw std::runtime_error(std::format("cannot write {}", util::to_utf8(path)));
  }
}

// Takes the lines of the epochs from `epoch` on out of a log whose first field
// is the epoch, and says how many went. The file is rewritten beside itself
// and renamed, and left alone when there is nothing to take out.
std::size_t drop_epochs_from(const fs::path& path, int epoch) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return 0;
  }
  std::string kept;
  std::size_t dropped = 0;
  std::string line;
  for (bool header = true; std::getline(in, line); header = false) {
    int value = 0;
    const char* const begin = line.data();
    const char* const end = begin + line.size();
    const auto [stop, error] = std::from_chars(begin, end, value);
    if (!header && error == std::errc() && stop != end && *stop == ',' && value >= epoch) {
      ++dropped;
    } else {
      kept += line;
      kept += '\n';
    }
  }
  in.close();
  if (dropped > 0) {
    fs::path part = path;
    part += ".part";
    write_file(part, kept);
    std::error_code error;
    fs::rename(part, path, error);
    if (error) {
      // Windows will not rename onto a file that is there.
      fs::remove(path);
      fs::rename(part, path);
    }
  }
  return dropped;
}

// A CSV file that is added to: the header goes in when the file is new.
class CsvLog {
 public:
  CsvLog(const fs::path& path, const std::string& header) : path_(path) {
    std::error_code error;
    const bool fresh = !fs::exists(path, error) || fs::file_size(path, error) == 0;
    out_.open(path, std::ios::binary | std::ios::app);
    if (!out_) {
      throw std::runtime_error(std::format("cannot write {}", util::to_utf8(path)));
    }
    if (fresh) {
      out_ << header << '\n';
    }
  }

  void line(const std::string& text) {
    out_ << text << '\n';
    out_.flush();
    if (!out_) {
      throw std::runtime_error(std::format("cannot write {}", util::to_utf8(path_)));
    }
  }

 private:
  fs::path path_;
  std::ofstream out_;
};

std::string join(const std::vector<std::string>& fields) {
  std::string out;
  for (std::size_t i = 0; i < fields.size(); ++i) {
    out += (i == 0 ? "" : ",") + fields[i];
  }
  return out;
}

// One line on stderr that is rewritten in place while a pass runs.
class ProgressLine {
 public:
  explicit ProgressLine(bool enabled) : enabled_(enabled) {}

  engine::PassProgress pass(std::string label) {
    if (!enabled_) {
      return {};
    }
    return [this, label = std::move(label)](std::size_t done, std::size_t total, double loss) {
      std::string text = std::format("  {}  {}/{} batches", label, done, total);
      if (!std::isnan(loss)) {
        text += std::format("  loss {:.4f}", loss);
      }
      width_ = std::max(width_, text.size());
      std::cerr << '\r' << util::pad_right(text, width_) << std::flush;
    };
  }

  // Wipes the line, so that what is printed next starts on a clean one.
  void clear() {
    if (enabled_ && width_ > 0) {
      std::cerr << '\r' << std::string(width_, ' ') << '\r' << std::flush;
      width_ = 0;
    }
  }

 private:
  bool enabled_;
  std::size_t width_ = 0;
};

// "inf", "1", "2.5": at most four decimals, none that are zeros.
std::string ratio_text(double ratio) {
  if (std::isinf(ratio)) {
    return "inf";
  }
  std::string text = std::format("{:.4f}", ratio);
  text.erase(text.find_last_not_of('0') + 1);
  if (text.ends_with('.')) {
    text.pop_back();
  }
  return text;
}

std::string fixed(double value, int digits) { return std::format("{:.{}f}", value, digits); }

// A copy that is whole or not there: written beside the target, then renamed.
void copy_whole(const fs::path& from, const fs::path& to) {
  fs::path part = to;
  part += ".part";
  fs::copy_file(from, part, fs::copy_options::overwrite_existing);
  std::error_code error;
  fs::rename(part, to, error);
  if (error) {
    // Windows will not rename onto a file that is there.
    fs::remove(to);
    fs::rename(part, to);
  }
}

void remove_quietly(const fs::path& path) {
  std::error_code error;
  fs::remove(path, error);
}

ckpt::Array float_array(std::string name, std::span<const double> values) {
  ckpt::Array array;
  array.name = std::move(name);
  array.shape = {static_cast<std::int64_t>(values.size())};
  array.type = ckpt::ElementType::float32;
  array.data.resize(values.size() * sizeof(float));
  for (std::size_t i = 0; i < values.size(); ++i) {
    const auto narrow = static_cast<float>(values[i]);
    std::memcpy(array.data.data() + i * sizeof(float), &narrow, sizeof(float));
  }
  return array;
}

ckpt::Array flag_array(std::string name, std::span<const std::uint8_t> values) {
  ckpt::Array array;
  array.name = std::move(name);
  array.shape = {static_cast<std::int64_t>(values.size())};
  array.type = ckpt::ElementType::int64;
  array.data.resize(values.size() * sizeof(std::int64_t));
  for (std::size_t i = 0; i < values.size(); ++i) {
    const std::int64_t wide = values[i];
    std::memcpy(array.data.data() + i * sizeof(std::int64_t), &wide, sizeof wide);
  }
  return array;
}

const ckpt::Array* find_array(const std::vector<ckpt::Array>& arrays, const char* name) {
  const auto found = std::find_if(arrays.begin(), arrays.end(),
                                  [name](const ckpt::Array& a) { return a.name == name; });
  return found == arrays.end() ? nullptr : &*found;
}

// The saved ranking of a run's best epoch, or nothing when the checkpoint has
// none. A component that was minus infinity is stored as null.
std::optional<SelectionKey> read_best_key(const Json& extra) {
  const auto found = extra.find("best_key");
  if (found == extra.end() || !found->is_array() || found->size() != 3) {
    return std::nullopt;
  }
  SelectionKey key{};
  for (std::size_t i = 0; i < 3; ++i) {
    const Json& value = (*found)[i];
    if (value.is_number()) {
      key[i] = value.get<double>();
    } else if (value.is_null()) {
      key[i] = -std::numeric_limits<double>::infinity();
    } else {
      return std::nullopt;
    }
  }
  return key;
}

}  // namespace

std::vector<std::string> published_weights(const std::string& arch) {
  // resnet50: the IMAGENET1K_V2 weights, then the first ones.
  if (arch == "resnet18") {
    return {"resnet18-f37072fd.pth"};
  }
  if (arch == "resnet34") {
    return {"resnet34-b627a593.pth"};
  }
  if (arch == "resnet50") {
    return {"resnet50-11ad3fa6.pth", "resnet50-0676ba61.pth"};
  }
  return {};
}

std::string find_weights(const std::string& arch) {
  std::vector<std::string> names{arch + std::string(ckpt::kWeightsSuffix), arch + ".pth"};
  for (std::string& published : published_weights(arch)) {
    names.push_back(std::move(published));
  }
  std::vector<fs::path> folders;
  if (const fs::path named = environment_path("MIC_WEIGHTS_DIR"); !named.empty()) {
    folders.push_back(named);
  }
  folders.emplace_back("weights");
  for (const fs::path& folder : folders) {
    for (const std::string& name : names) {
      std::error_code error;
      if (fs::is_regular_file(folder / util::to_path(name), error)) {
        return util::to_utf8(folder / util::to_path(name));
      }
    }
  }
  return {};
}

RunResult run(const Options& o, const std::string& config_json, std::ostream& log,
              const RunControl& control) {
  const std::function<bool(const EpochReport&)>& after_epoch = control.after_epoch;
  if (!o.epochs || !o.patience || !o.lr_min || !o.lr_cycle_epochs || !o.pressure_step ||
      !o.max_rewinds || !o.keep_top_k || !o.rescue_ema) {
    throw std::logic_error("train::run needs resolved options");
  }
  const int epochs = *o.epochs;
  const int patience = *o.patience;
  const bool smart = o.smart.has_value();

  // ---- the dataset ----------------------------------------------------------------
  const data::SnippetFile file = data::SnippetFile::open(o.h5);
  const std::vector<std::string>& classes = file.classes();
  const auto class_count = classes.size();
  const auto hn = static_cast<std::int32_t>(file.hard_negative_index());
  const data::ImageFormat& image = file.image();

  log << "dataset: " << o.h5 << '\n';
  for (const data::Split split : data::kSplits) {
    const data::SplitCounts& counts = file.counts(split);
    log << std::format("  {}: {} genuine, {} hard negatives\n", data::split_name(split),
                       counts.genuine, counts.hard_negative);
  }
  const int in_channels = data::model_channels(image.channels);
  log << std::format("  images: {}-channel {} -> {}-channel model input{}\n", image.channels,
                     data::pixel_type_name(image.type), in_channels,
                     in_channels != 3 ? " (first convolution built for this band count)" : "");
  const auto [input_height, input_width] = parse_input_size(o.input_size, image.height, image.width);
  log << std::format("  input size: {}x{}{}\n", input_height, input_width,
                     input_height == image.height && input_width == image.width
                         ? " native (no resize)"
                         : std::format(" (resized from {}x{} snippets)", image.height,
                                       image.width));
  if (const std::string warning = data::storage_warning(file); !warning.empty()) {
    log << warning << '\n';
  }
  if (o.display_channel && *o.display_channel >= image.channels) {
    throw std::invalid_argument(std::format(
        "--display-channel {} is out of range for {}-channel images (the second channel is 1)",
        *o.display_channel, image.channels));
  }

  const std::vector<std::int64_t> train_rows = file.split_rows(data::Split::train);
  const std::vector<std::int64_t> val_rows = file.split_rows(data::Split::validate);
  const auto labels_of = [&file](const std::vector<std::int64_t>& rows) {
    std::vector<std::int32_t> labels(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
      labels[i] = file.labels()[static_cast<std::size_t>(rows[i])];
    }
    return labels;
  };
  const std::vector<std::int32_t> train_labels = labels_of(train_rows);
  const std::vector<std::int32_t> val_labels = labels_of(val_rows);
  const std::int64_t genuine_count = file.counts(data::Split::train).genuine;
  const std::int64_t hard_negative_count = file.counts(data::Split::train).hard_negative;
  if (genuine_count == 0) {
    throw std::runtime_error(
        std::format("{}: the training split holds no genuine sample", o.h5));
  }
  if (file.counts(data::Split::validate).genuine == 0) {
    throw std::runtime_error(std::format(
        "{}: the validation split holds no genuine sample, so no threshold can be chosen",
        o.h5));
  }

  const engine::Augmentations augment = parse_augmentations(o.augment);
  if (augment.any()) {
    std::string text;
    const auto add = [&text](const std::string& part) { text += (text.empty() ? "" : ", ") + part; };
    if (augment.hflip > 0.0) {
      add(std::format("hflip (p {})", augment.hflip));
    }
    if (augment.vflip > 0.0) {
      add(std::format("vflip (p {})", augment.vflip));
    }
    if (augment.rot90 > 0.0) {
      add(std::format("rot90 (p {})", augment.rot90));
    }
    if (augment.rotation > 0.0 && augment.degrees > 0.0) {
      add(std::format("rotation within {} degrees (p {})", augment.degrees, augment.rotation));
    }
    log << "augmentations (training split only): " << text << '\n';
  }

  // ---- the labeller's confidence ------------------------------------------------------
  // One loss weight per position of the training split, and one recall weight
  // per validation sample; empty when the run is not weighted.
  std::vector<float> train_weights;
  std::vector<double> val_weights;
  std::optional<ckpt::ConfidenceWeighting> weighting;
  if (o.confidence_weight) {
    if (!file.has_confidence()) {
      log << std::format(
          "note: --confidence-weight {} has no effect: {} has no 'confidence' column "
          "(GeoLabeller writes it once a label is rated); training unweighted\n",
          *o.confidence_weight, o.h5);
    } else {
      const auto ratings_of = [&file](const std::vector<std::int64_t>& rows) {
        std::vector<std::uint8_t> ratings(rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i) {
          ratings[i] = file.confidence()[static_cast<std::size_t>(rows[i])];
        }
        return ratings;
      };
      const auto rated_genuine = [hn](const std::vector<std::uint8_t>& ratings,
                                      const std::vector<std::int32_t>& labels) {
        std::int64_t rated = 0;
        std::int64_t genuine = 0;
        for (std::size_t i = 0; i < ratings.size(); ++i) {
          if (labels[i] != hn) {
            ++genuine;
            rated += ratings[i] > 0 ? 1 : 0;
          }
        }
        return std::pair{rated, genuine};
      };
      const std::vector<std::uint8_t> train_ratings = ratings_of(train_rows);
      const std::vector<double> weights = metrics::confidence_weights(
          train_ratings, train_labels, hn, *o.confidence_weight, o.confidence_curve);
      train_weights.resize(weights.size());
      std::transform(weights.begin(), weights.end(), train_weights.begin(),
                     [](double weight) { return static_cast<float>(weight); });
      std::string table;
      for (int rating = data::kConfidenceMax; rating >= 1; --rating) {
        table += std::format("{}{}->{:.2f}", table.empty() ? "" : "  ", rating,
                             metrics::confidence_weight(rating, *o.confidence_weight,
                                                        o.confidence_curve));
      }
      const auto [rated, genuine] = rated_genuine(train_ratings, train_labels);
      log << std::format(
          "confidence weighting ({}, min {}): {}; unrated and hard negatives 1.00; {} of {} "
          "genuine training samples rated\n",
          o.confidence_curve, *o.confidence_weight, table, rated, genuine);
      weighting = ckpt::ConfidenceWeighting{!o.confidence_train_only, *o.confidence_weight,
                                            o.confidence_curve};
      if (!o.confidence_train_only) {
        const std::vector<std::uint8_t> val_ratings = ratings_of(val_rows);
        val_weights = metrics::confidence_weights(val_ratings, val_labels, hn,
                                                  *o.confidence_weight, o.confidence_curve);
        const auto [val_rated, val_genuine] = rated_genuine(val_ratings, val_labels);
        log << std::format(
            "validation recall is weighted the same way ({} of {} genuine validation samples "
            "rated): the threshold sweep, the recall target and per-class recall count a "
            "doubted sample for less; specificity and the ROC area stay plain fractions "
            "(--confidence-train-only keeps recall unweighted)\n",
            val_rated, val_genuine);
      }
    }
  }

  // ---- the output directory ---------------------------------------------------------
  // Only named here. It is made once the run is known to start, so that one
  // that is refused leaves nothing behind.
  const fs::path out_dir =
      util::to_path(o.out_dir.empty() ? "runs/" + local_stamp() : o.out_dir);
  const std::string out_text = util::to_utf8(out_dir);
  const fs::path cycle_best_path = out_dir / kCycleBest;
  const fs::path milestone_path = out_dir / kMilestone;
  const fs::path snapshots_dir = out_dir / kSnapshots;
  Json config;
  try {
    config = Json::parse(config_json);
  } catch (const Json::exception&) {
    config = nullptr;
  }

  // ---- the pressure from the hard negatives -------------------------------------------
  // 0 to 1 between the start values and the end values of the loss weight of
  // hard_negative and of the imbalance ratio. The controller moves it, or the
  // ramp does, or it is 1 throughout.
  const auto pressure_at = [&](double f) {
    return pressure_values(f, o.hn_alpha, o.hn_alpha_end.value_or(o.hn_alpha),
                           o.imbalance_ratio_start.value_or(o.imbalance_ratio),
                           o.imbalance_ratio, genuine_count, hard_negative_count);
  };
  const auto ramp_at = [&](int progress) {
    return pressure_at(o.ramp_epochs <= 0
                           ? 1.0
                           : std::min(1.0, static_cast<double>(progress) / o.ramp_epochs));
  };

  std::optional<SmartController> controller;
  if (smart) {
    ControllerOptions settings;
    settings.lr_max = o.lr;
    settings.lr_min = *o.lr_min;
    settings.cycle_epochs = *o.lr_cycle_epochs;
    settings.pressure_step = *o.pressure_step;
    settings.max_rewinds = *o.max_rewinds;
    settings.keep_top_k = *o.keep_top_k;
    settings.rescue = o.rescue;
    settings.rescue_alpha_max = o.rescue_alpha_max;
    settings.rescue_oversample_max = o.rescue_oversample_max;
    settings.rescue_ema = *o.rescue_ema;
    settings.target_recall = o.target_recall;
    controller.emplace(settings);
  }

  // ---- the draw ---------------------------------------------------------------------
  std::optional<HardNegativeMiner> miner;
  if (!o.no_mining) {
    miner.emplace(train_labels, hn);
  }
  ImbalanceCapSampler sampler(train_labels, hn, (smart ? pressure_at(0.0) : ramp_at(0)).ratio,
                              miner ? &*miner : nullptr, o.mining_random_frac,
                              static_cast<std::uint64_t>(o.seed));

  // ---- the network ------------------------------------------------------------------
  engine::TrainerOptions trainer_options;
  trainer_options.arch = o.arch;
  trainer_options.input_height = input_height;
  trainer_options.input_width = input_width;
  trainer_options.imagenet_norm = o.imagenet_norm;
  trainer_options.device = o.device;
  trainer_options.amp = o.amp;
  trainer_options.batch_size = static_cast<std::size_t>(o.batch_size);
  trainer_options.threads = o.threads;
  trainer_options.optimizer = o.optimizer;
  trainer_options.lr = o.lr;
  trainer_options.weight_decay = o.weight_decay;
  trainer_options.momentum = o.momentum;
  trainer_options.focal_gamma = o.focal_gamma;
  trainer_options.hn_gamma = o.hn_gamma.value_or(o.focal_gamma);
  trainer_options.hn_margin = o.hn_margin;
  trainer_options.augment = augment;
  trainer_options.seed = static_cast<std::uint64_t>(o.seed);
  engine::Trainer trainer(file, trainer_options);
  log << std::format("model: {}, {:.1f} M parameters, on {}{}\n", o.arch,
                     static_cast<double>(trainer.parameter_count()) / 1e6, trainer.device(),
                     trainer.amp() ? " in mixed precision" : "");
  if (o.amp && !trainer.amp()) {
    log << "  --amp has no effect on the CPU: training in full precision\n";
  }

  // What --resume points at, found before the weights are settled.
  std::optional<std::string> resume_path;
  if (!o.resume.empty()) {
    resume_path = ckpt::find_checkpoint(o.resume, "last");
    if (!resume_path) {
      throw std::runtime_error(std::format("--resume: no checkpoint found at {}", o.resume));
    }
  }

  if (resume_path) {
    // The checkpoint's weights replace whatever the network starts with.
  } else if (o.no_pretrained) {
    log << "  random initial weights (--no-pretrained)\n";
  } else {
    const std::string weights_path = o.weights.empty() ? find_weights(o.arch) : o.weights;
    if (weights_path.empty()) {
      const std::vector<std::string> published = published_weights(o.arch);
      if (published.empty()) {
        throw std::runtime_error(std::format(
            "no pretrained weights exist for {}: start from random weights with "
            "--no-pretrained, or name a file with --weights (or put {}.weights.h5 in the "
            "folder the MIC_WEIGHTS_DIR environment variable names, or in ./weights)",
            o.arch, o.arch));
      }
      throw std::runtime_error(std::format(
          "no pretrained weights for {}: name a file with --weights, or put {} in the folder "
          "the MIC_WEIGHTS_DIR environment variable names (or in ./weights), or start from "
          "random weights with --no-pretrained. torchvision's ImageNet weights are read as "
          "they are downloaded: {}{}",
          o.arch, published.front(), kPublishedWeightsAt, published.front()));
    }
    const bool torch_file = engine::is_torch_file(weights_path);
    const ckpt::Checkpoint weights = engine::load_weights(weights_path);
    trainer.load_pretrained(weights);
    log << std::format("  pretrained weights: {}{}\n", weights_path,
                       weights.kind == ckpt::Kind::checkpoint
                           ? " (a trained checkpoint: all but its final layer)"
                           : torch_file ? " (a PyTorch state dict)" : "");
    if (trainer.in_channels() != weights.meta.in_channels) {
      log << std::format("  first convolution fitted from {} to {} bands\n",
                         weights.meta.in_channels, trainer.in_channels());
    }
  }

  // ---- the loss's weights, the classifier's start -------------------------------------
  // The weights of the genuine classes as the options give them. Rescue
  // raises single ones for a cycle; hard_negative's follows the pressure.
  std::vector<double> base_alpha(class_count, 1.0);
  if (o.class_alpha_auto) {
    base_alpha = effective_number_alphas(train_labels, hn, *o.class_alpha_auto);
    std::string text;
    for (std::size_t c = 0; c + 1 < class_count; ++c) {
      text += std::format("{}{}={:.3f}", text.empty() ? "" : ", ", classes[c], base_alpha[c]);
    }
    log << std::format("effective-number alphas (beta {}): {}\n", *o.class_alpha_auto, text);
  }
  for (const auto& [index, value] : parse_class_alphas(o.class_alpha, classes)) {
    base_alpha[static_cast<std::size_t>(index)] = value;
  }
  std::vector<double> alpha = base_alpha;  // as the current epoch trains
  alpha[static_cast<std::size_t>(hn)] = (smart ? pressure_at(0.0) : ramp_at(0)).hn_alpha;
  trainer.set_class_weights(alpha);
  if (o.hn_gamma || o.hn_margin > 0.0) {
    log << std::format("asymmetric focal loss: gamma {} genuine / {} hard_negative, margin {}\n",
                       o.focal_gamma, o.hn_gamma.value_or(o.focal_gamma), o.hn_margin);
  }

  const auto class_prior = [&] {
    std::vector<double> counts = sampler.epoch_class_counts(class_count);
    double sum = 0.0;
    for (double& count : counts) {
      count = std::max(count, 1.0);
      sum += count;
    }
    for (double& count : counts) {
      count /= sum;
    }
    return counts;
  };
  if (o.logit_adjust > 0.0) {
    log << std::format(
        "logit adjustment: tau {} - the training logits are offset by tau * log(class mix) of "
        "each epoch's draw; validation and use take the raw logits\n",
        o.logit_adjust);
  } else if (!o.no_prior_init && !resume_path) {
    const std::vector<double> prior = class_prior();
    std::vector<double> bias(class_count);
    std::string text;
    for (std::size_t c = 0; c < class_count; ++c) {
      bias[c] = std::log(prior[c]);
      text += std::format("{}{} {:.3f}", c == 0 ? "" : ", ", classes[c], prior[c]);
    }
    if (class_count > 8) {
      // Too many to list: the range the genuine classes span instead.
      const auto [low, high] = std::minmax_element(prior.begin(), prior.end() - 1);
      text = std::format("{} {:.3f}; the {} genuine classes {:.4f} to {:.4f}", classes.back(),
                         prior.back(), class_count - 1, *low, *high);
    }
    trainer.set_classifier_bias(bias);
    log << "classifier bias initialised to the sampling prior: " << text << '\n';
  }

  if (o.ema) {
    trainer.enable_ema(*o.ema);
    log << std::format(
        "weight averaging: decay {} - validation, the thresholds and the checkpoints use the "
        "averaged weights\n",
        *o.ema);
  }
  if (controller) {
    log << std::format(
        "smart level {}: {} epochs in cycles of {}, lr {:.2e} down to {:.2e}, pressure step {}, at "
        "most {} rewinds, rescue {}, {}, {} snapshots kept\n",
        *o.smart, epochs, *o.lr_cycle_epochs, o.lr, *o.lr_min, *o.pressure_step,
        *o.max_rewinds, o.rescue ? std::format("on (average {})", *o.rescue_ema) : "off",
        patience > 0 ? std::format("patience {} cycles", patience) : "no early stop",
        *o.keep_top_k);
  } else if (o.ramp_epochs > 0) {
    const Pressure first = ramp_at(0);
    const Pressure last = ramp_at(o.ramp_epochs);
    log << std::format(
        "pressure ramp: {} steps, one after each epoch that meets the recall target - "
        "hard_negative's loss weight {} to {}, imbalance ratio {} to {}\n",
        o.ramp_epochs, first.hn_alpha, last.hn_alpha, ratio_text(first.ratio),
        ratio_text(last.ratio));
  }
  if (o.freeze_epochs > 0 && o.no_pretrained && !resume_path) {
    log << "warning: --freeze-epochs with --no-pretrained trains the final layer on random, "
           "untrained features for those epochs\n";
  }

  // Puts a checkpoint's weights back, whichever way it and this run are set
  // up: `raw` are the trained weights it kept beside averaged ones.
  const auto restore_weights = [&trainer](const ckpt::Checkpoint& saved, const Json& extra) {
    std::vector<ckpt::Array> raw;
    for (const ckpt::Array& array : saved.training) {
      if (array.name.starts_with(kRawPrefix)) {
        raw.push_back(array);
        raw.back().name = array.name.substr(kRawPrefix.size());
      }
    }
    if (trainer.ema() && !raw.empty()) {
      const auto updates = extra.find("ema_updates");
      trainer.load_averaged(saved.model, raw,
                            updates != extra.end() && updates->is_number_integer()
                                ? updates->get<std::int64_t>()
                                : 0);
    } else {
      // Training goes on from the trained weights where the file has them.
      trainer.load_model(raw.empty() ? saved.model : raw);
    }
  };

  // ---- resuming ---------------------------------------------------------------------
  int start_epoch = 0;
  std::optional<SelectionKey> best_key;
  int epochs_since_best = 0;
  int ramp_progress = 0;
  int crt_done = 0;
  if (resume_path) {
    const ckpt::Checkpoint saved = ckpt::load(*resume_path, true, true);
    if (saved.kind != ckpt::Kind::checkpoint) {
      throw std::runtime_error(std::format(
          "--resume: {} is a weights file, not a checkpoint of a run", *resume_path));
    }
    if (!saved.resumable) {
      throw std::runtime_error(std::format(
          "--resume: {} holds no training state (a best_* checkpoint is for use, not for "
          "carrying on); resume from a last_* checkpoint, or name the run directory",
          *resume_path));
    }
    const ckpt::Meta& meta = saved.meta;
    Json extra = Json::object();
    try {
      extra = Json::parse(meta.extra);
    } catch (const Json::exception&) {
    }
    if (meta.arch != o.arch) {
      throw std::runtime_error(std::format(
          "--resume: the checkpoint is a {}, this run asks for --arch {}", meta.arch, o.arch));
    }
    if (meta.classes != classes) {
      throw std::runtime_error(
          "--resume: the checkpoint's classes are not this dataset's classes");
    }
    const std::string saved_optimizer = extra.value("optimizer", std::string("adamw"));
    if (saved_optimizer != o.optimizer) {
      throw std::runtime_error(std::format(
          "--resume: the checkpoint was trained with '{}' but --optimizer {} was asked for; the "
          "optimizer's state cannot carry over - resume with the same optimizer",
          saved_optimizer, o.optimizer));
    }
    if (meta.imagenet_norm != o.imagenet_norm) {
      throw std::runtime_error(std::format(
          "--resume: the checkpoint was trained {} --imagenet-norm, this run is {} it; "
          "preprocessing is part of the model - resume with the same setting",
          meta.imagenet_norm ? "with" : "without", o.imagenet_norm ? "with" : "without"));
    }
    if (meta.input_height != input_height || meta.input_width != input_width) {
      throw std::runtime_error(std::format(
          "--resume: the checkpoint was trained at input size {}x{}, this run uses {}x{}; pass "
          "the same --input-size",
          meta.input_height, meta.input_width, input_height, input_width));
    }
    restore_weights(saved, extra);
    trainer.load_training_state(saved.training);
    if (miner) {
      const ckpt::Array* const scores = find_array(saved.training, kMinerScores);
      const ckpt::Array* const seen = find_array(saved.training, kMinerSeen);
      if (scores != nullptr && seen != nullptr &&
          scores->type == ckpt::ElementType::float32 && seen->type == ckpt::ElementType::int64) {
        std::vector<double> score_values(static_cast<std::size_t>(scores->elements()));
        std::vector<std::uint8_t> seen_values(static_cast<std::size_t>(seen->elements()));
        for (std::size_t i = 0; i < score_values.size(); ++i) {
          float narrow = 0.0F;
          std::memcpy(&narrow, scores->data.data() + i * sizeof(float), sizeof(float));
          score_values[i] = narrow;
        }
        for (std::size_t i = 0; i < seen_values.size(); ++i) {
          std::int64_t wide = 0;
          std::memcpy(&wide, seen->data.data() + i * sizeof wide, sizeof wide);
          seen_values[i] = wide != 0 ? 1 : 0;
        }
        try {
          miner->restore(score_values, seen_values,
                         extra.value("miner_ema_decay", miner->ema_decay()));
        } catch (const std::invalid_argument& error) {
          throw std::runtime_error(std::format("--resume: {}", error.what()));
        }
      }
    }
    start_epoch = meta.epoch + 1;
    ramp_progress = std::clamp(extra.value("ramp_progress", 0), 0, std::max(o.ramp_epochs, 0));
    crt_done = std::max(0, extra.value("crt_done", 0));
    // The saved ranking describes the best checkpoint of the directory it was
    // written in. Resuming into a fresh directory there is no such file, so
    // the run tracks its own best from scratch - or it might never write one.
    // Nor is a file written at a later epoch than the checkpoint's the one
    // the checkpoint describes: the run went on past the checkpoint before it
    // stopped (--save-every above 1, or it was killed between two files of
    // one epoch), and what the record ranks has been written over.
    const auto ahead = [&](const fs::path& path) -> std::optional<int> {
      try {
        const int epoch = ckpt::load(util::to_utf8(path), false).meta.epoch;
        return epoch > meta.epoch ? std::optional<int>(epoch) : std::nullopt;
      } catch (const std::exception&) {
        return std::nullopt;
      }
    };
    std::string behind;
    const auto note_ahead = [&](const fs::path& path, int epoch, std::string_view consequence) {
      behind += std::format("  {} is of epoch {}, after the checkpoint: {}\n",
                            util::to_utf8(path.filename()), epoch, consequence);
    };
    if (const auto best_path = ckpt::find_checkpoint(out_text, "best")) {
      if (const auto epoch = ahead(util::to_path(*best_path))) {
        note_ahead(util::to_path(*best_path), *epoch, "the run's best starts over");
      } else {
        best_key = read_best_key(extra);
        if (best_key) {
          epochs_since_best = std::max(0, extra.value("epochs_since_best", 0));
        }
      }
    }
    // A checkpoint of a run without the controller has no record of one: the
    // controller then starts at its beginning.
    if (controller && extra.contains("controller_state") &&
        extra["controller_state"].is_object()) {
      try {
        controller->load_state(extra["controller_state"].dump());
      } catch (const std::invalid_argument& error) {
        throw std::runtime_error(std::format("--resume: {}", error.what()));
      }
      // The controller's files are the directory's too.
      std::error_code error;
      if (!fs::is_regular_file(milestone_path, error)) {
        controller->forget_milestone();
      } else if (const auto epoch = ahead(milestone_path)) {
        controller->forget_milestone();
        note_ahead(milestone_path, *epoch, "there is no milestone until a cycle makes one");
      }
      if (!fs::is_regular_file(cycle_best_path, error)) {
        controller->forget_cycle_best();
      } else if (const auto epoch = ahead(cycle_best_path)) {
        controller->forget_cycle_best();
        note_ahead(cycle_best_path, *epoch, "the cycle's best starts over");
      }
      const std::vector<std::string> names = controller->snapshots();
      for (const std::string& name : names) {
        if (!fs::is_regular_file(
                snapshots_dir / util::to_path(name + std::string(ckpt::kCheckpointSuffix)),
                error)) {
          controller->forget_snapshot(name);
        }
      }
    }
    log << std::format("resumed from {} at epoch {}\n", *resume_path, start_epoch) << behind;
  }

  {
    // As the first epoch of this process will draw.
    sampler.set_ratio(
        (controller ? pressure_at(controller->pressure()) : ramp_at(ramp_progress)).ratio);
    const std::int64_t budget = sampler.hard_negative_budget();
    std::string how;
    if (budget < sampler.hard_negative_count()) {
      how = miner ? std::format(": the hardest first, {:.0f}% at random",
                                100.0 * o.mining_random_frac)
                  : ": picked at random";
    }
    log << std::format("epoch draw: {} genuine + {} of {} hard negatives{}\n",
                       sampler.genuine_count(), budget, sampler.hard_negative_count(), how);
  }

  // Everything that can refuse a run has had its say by here.
  if (o.dry_run) {
    log << "dry run: the options, the dataset and the starting weights are in order; nothing "
           "was trained and nothing written\n";
    RunResult checked;
    checked.out_dir = out_text;
    return checked;
  }

  // ---- the logs ---------------------------------------------------------------------
  fs::create_directories(out_dir);
  write_file(out_dir / "config.json", config_json);
  // The summary of the run before, if any, is not this run's: it comes back
  // when this one ends.
  remove_quietly(out_dir / kResultFile);
  if (resume_path && (start_epoch < epochs || o.crt_epochs > crt_done)) {
    // A checkpoint older than the logs: the epochs after it are run again,
    // and each epoch has one line.
    const std::size_t dropped = drop_epochs_from(out_dir / "metrics.csv", start_epoch);
    (void)drop_epochs_from(out_dir / "class_thresholds.csv", start_epoch);
    if (dropped > 0) {
      log << std::format(
          "  metrics.csv went on past the checkpoint: its {} line(s) from epoch {} on are "
          "dropped, those epochs are run again\n",
          dropped, start_epoch);
    }
  }
  CsvLog metrics_csv(out_dir / "metrics.csv",
                     "epoch,train_loss,threshold,threshold_mode,thr_min,thr_max,target_met,"
                     "recall,recall_agg,specificity,max_recall,auroc,hn_alpha,imbalance_ratio,"
                     "ramp_progress,pressure,cycle,event,lr,epoch_time_s,recall_weighted");
  CsvLog class_csv(out_dir / "class_thresholds.csv",
                   "epoch,class,threshold,recall,predicted_n,accepted_n,fallback,alpha,repeat");

  ProgressLine progress(!o.no_progress);
  LrSchedule schedule;
  schedule.lr = o.lr;
  schedule.lr_min = *o.lr_min;
  schedule.cosine = o.lr_schedule == "cosine";
  schedule.warmup_epochs = o.warmup_epochs;
  schedule.epochs = epochs;

  // What a checkpoint keeps beside the weights it is for.
  enum class Keep {
    deployed,    // nothing: a checkpoint for use
    weights,     // the trained weights too, when they are averaged: enough to go back to
    everything,  // and the optimizer's state and the miner's record: enough to carry on
  };
  const auto write_checkpoint = [&](const fs::path& path, int epoch, const Operating& op,
                                    Keep keep, int crt_done_now) {
    ckpt::Checkpoint checkpoint;
    checkpoint.kind = ckpt::Kind::checkpoint;
    ckpt::Meta& meta = checkpoint.meta;
    meta.arch = o.arch;
    meta.classes = classes;
    meta.outputs = static_cast<std::int64_t>(class_count);
    meta.in_channels = trainer.in_channels();
    meta.input_height = input_height;
    meta.input_width = input_width;
    meta.imagenet_norm = o.imagenet_norm;
    meta.epoch = epoch;
    meta.threshold = op.threshold;
    meta.threshold_mode = o.threshold_mode;
    meta.class_thresholds = op.class_thresholds;
    meta.fallback_classes.assign(op.fallback_classes.begin(), op.fallback_classes.end());
    meta.min_threshold = o.min_threshold;
    meta.recall_agg = o.recall_agg;
    meta.confidence_weighting = weighting;
    if (controller) {
      // The classes the controller is boosting from here on.
      std::map<std::int32_t, ckpt::Rescue> rescued;
      for (const auto& [index, value] : controller->rescue_alphas()) {
        rescued[index].alpha = value;
      }
      for (const auto& [index, repeat] : controller->rescue_repeats()) {
        rescued[index].repeat = repeat;
      }
      for (auto& [index, entry] : rescued) {
        entry.class_index = index;
        meta.rescue.push_back(entry);
      }
    }

    Json extra = Json::object();
    extra["written_by"] = "mic train";
    extra["optimizer"] = o.optimizer;
    extra["display_channel"] = o.display_channel ? Json(*o.display_channel) : Json(nullptr);
    extra["val_metrics"] = to_json(op);
    if (best_key) {
      extra["best_key"] = *best_key;  // minus infinity is written as null
    } else {
      extra["best_key"] = nullptr;
    }
    extra["epochs_since_best"] = epochs_since_best;
    extra["ramp_progress"] = ramp_progress;
    extra["crt_done"] = crt_done_now;
    extra["ema_decay"] = trainer.ema() && o.ema ? Json(*o.ema) : Json(nullptr);
    extra["ema_updates"] = trainer.ema() ? Json(trainer.ema_updates()) : Json(nullptr);
    extra["controller_state"] = controller ? Json::parse(controller->state()) : Json(nullptr);
    if (miner) {
      extra["miner_ema_decay"] = miner->ema_decay();
    }
    extra["config"] = config;
    meta.extra = extra.dump();

    checkpoint.model = trainer.model_state();
    checkpoint.selftest = trainer.make_selftest();
    if (keep != Keep::deployed && trainer.ema()) {
      for (ckpt::Array& array : trainer.raw_model_state()) {
        array.name = std::string(kRawPrefix) + array.name;
        checkpoint.training.push_back(std::move(array));
      }
    }
    if (keep == Keep::everything) {
      bool optimizer_state = false;
      for (ckpt::Array& array : trainer.training_state()) {
        optimizer_state = optimizer_state || array.name.starts_with("optimizer.");
        checkpoint.training.push_back(std::move(array));
      }
      if (!optimizer_state) {
        // SGD without momentum has nothing to save, and a file without an
        // optimizer's tensors reads as a checkpoint for use.
        const std::uint8_t yes = 1;
        checkpoint.training.push_back(
            flag_array(std::string(ckpt::kResumeMarker), std::span<const std::uint8_t>(&yes, 1)));
      }
      if (miner) {
        checkpoint.training.push_back(float_array(kMinerScores, miner->scores()));
        checkpoint.training.push_back(flag_array(kMinerSeen, miner->seen()));
      }
    }
    ckpt::save(checkpoint, util::to_utf8(path));
  };
  const auto save = [&](std::string_view role, int epoch, const Operating& op, Keep keep,
                        int crt_done_now) {
    const fs::path path =
        out_dir / util::to_path(ckpt::checkpoint_name(role, epoch, op.recall, op.specificity));
    write_checkpoint(path, epoch, op, keep, crt_done_now);
    const std::string text = util::to_utf8(path);
    ckpt::prune_role(out_text, role, text);
    return text;
  };

  // One epoch's lines in the two logs and on the console.
  const auto record = [&](int epoch, double loss, const Operating& op, double hn_alpha,
                          double ratio, const std::string& pressure, const std::string& cycle,
                          const std::string& event, double lr, double seconds,
                          const std::vector<double>& class_alpha,
                          const std::map<std::int32_t, int>& repeats, const std::string& suffix,
                          bool improved) {
    const auto [thr_min, thr_max] = op.threshold_range();
    metrics_csv.line(join({
        std::to_string(epoch),
        fixed(loss, 6),
        fixed(op.threshold, 6),
        o.threshold_mode,
        fixed(thr_min, 6),
        fixed(thr_max, 6),
        op.target_met ? "1" : "0",
        fixed(op.recall, 6),
        std::string(metrics::recall_agg_name(op.agg)),
        fixed(op.specificity, 6),
        fixed(op.max_recall, 6),
        fixed(op.auroc, 6),
        fixed(hn_alpha, 4),
        ratio_text(ratio),
        std::to_string(ramp_progress),
        pressure,
        cycle,
        util::csv_field(event),
        std::format("{:.3e}", lr),
        fixed(seconds, 1),
        op.recall_weighted ? "1" : "0",
    }));
    for (const metrics::ClassRecall& entry : op.per_class_recall) {
      const auto c = static_cast<std::size_t>(entry.class_index);
      const bool fallback =
          std::find(op.fallback_classes.begin(), op.fallback_classes.end(), entry.class_index) !=
          op.fallback_classes.end();
      const auto repeat = repeats.find(entry.class_index);
      class_csv.line(join({
          std::to_string(epoch),
          util::csv_field(classes[c]),
          fixed(op.threshold_of(entry.class_index), 6),
          fixed(entry.recall, 6),
          std::to_string(c < op.predicted_counts.size() ? op.predicted_counts[c] : 0),
          std::to_string(c < op.accepted_counts.size() ? op.accepted_counts[c] : 0),
          op.class_thresholds.empty() ? "" : (fallback ? "1" : "0"),
          fixed(class_alpha[c], 3),
          std::to_string(repeat == repeats.end() ? 1 : repeat->second),
      }));
    }
    log << std::format(
        "epoch {:3d}  loss {:.4f}  {}-recall {:.4f}{}  spec {:.4f}  {}  auroc {:.4f}  {:.1f}s{}{}\n",
        epoch, loss, metrics::recall_agg_name(op.agg), op.recall,
        op.target_met ? "" : " (below target)", op.specificity,
        op.class_thresholds.empty() ? std::format("thr {:.4f}", op.threshold)
                                    : std::format("thr {:.3f}..{:.3f}", thr_min, thr_max),
        op.auroc, seconds, suffix, improved ? " *" : "");
    log.flush();
  };

  // ---- the epochs -------------------------------------------------------------------
  RunResult result;
  result.out_dir = out_text;
  EpochSamples drawn;
  std::vector<float> difficulty;
  const auto gather_draw = [&](const std::vector<std::int64_t>& positions) {
    gather(positions, train_rows, train_labels, train_weights, drawn);
    difficulty.resize(positions.size());
  };
  const auto note_best = [&result](int epoch, const Operating& op, std::string path) {
    result.best_checkpoint = std::move(path);
    result.best_epoch = epoch;
    result.target_met = op.target_met;
    result.recall = op.recall;
    result.specificity = op.specificity;
  };

  int last_epoch = start_epoch - 1;  // the last epoch run, by this process or the one before
  double ratio = sampler.ratio();
  bool backbone_frozen = false;  // a network starts out trainable throughout
  bool stop = false;
  for (int epoch = start_epoch; epoch < epochs; ++epoch) {
    const auto started = std::chrono::steady_clock::now();
    last_epoch = epoch;

    // The final layer alone for the first --freeze-epochs. Which of the two
    // it is follows from the epoch's number, so a resumed run lands in the
    // right one; the change is logged against the epoch before.
    std::string freeze_event;
    const bool want_frozen = epoch < o.freeze_epochs;
    if (want_frozen != backbone_frozen) {
      trainer.set_backbone_trainable(!want_frozen);
      backbone_frozen = want_frozen;
    }
    if (const bool was_frozen = epoch > 0 && epoch - 1 < o.freeze_epochs;
        want_frozen != was_frozen) {
      freeze_event = want_frozen ? "freeze" : "unfreeze";
      log << std::format("  epoch {}: backbone {} ({:.1f} M parameters)\n", epoch,
                         want_frozen ? "frozen - training the final layer only"
                                     : "unfrozen - training all of it",
                         static_cast<double>(trainer.backbone_parameter_count()) / 1e6);
    }

    // This epoch's pressure, learning rate and class weights.
    Pressure pressure;
    double lr = 0.0;
    std::string pressure_text;
    std::string cycle_text;
    std::string suffix;
    std::map<std::int32_t, int> repeats;
    alpha = base_alpha;
    if (controller) {
      pressure = pressure_at(controller->pressure());
      lr = controller->lr();
      pressure_text = fixed(controller->pressure(), 3);
      cycle_text = std::to_string(controller->cycle());
      suffix = std::format("  [c{} p {:.2f} lr {:.1e}]", controller->cycle(),
                           controller->pressure(), lr);
      // Rescue's boosts, decided at the last low point, on top of the
      // options' weights: the larger of the two.
      for (const auto& [index, value] : controller->rescue_alphas()) {
        double& weight = alpha[static_cast<std::size_t>(index)];
        weight = std::max(weight, value);
      }
      repeats = controller->rescue_repeats();
    } else {
      pressure = ramp_at(ramp_progress);
      lr = scheduled_lr(schedule, epoch);
    }
    alpha[static_cast<std::size_t>(hn)] = pressure.hn_alpha;
    ratio = pressure.ratio;
    trainer.set_lr(lr);
    trainer.set_class_weights(alpha);
    sampler.set_ratio(ratio);
    sampler.set_genuine_repeats(repeats);
    if (o.logit_adjust > 0.0) {
      std::vector<double> offset = class_prior();
      for (double& value : offset) {
        value = o.logit_adjust * std::log(value);
      }
      trainer.set_logit_offset(offset);
    }

    const std::vector<std::int64_t> positions = sampler.draw(epoch);
    gather_draw(positions);
    engine::PassOptions pass_options;
    pass_options.sample_weights = drawn.weights;
    pass_options.epoch = static_cast<std::uint64_t>(epoch);
    engine::TrainPass pass;
    std::vector<float> probabilities;
    try {
      pass = trainer.train_epoch(drawn.rows, drawn.labels, difficulty, pass_options,
                                 progress.pass(std::format("epoch {} train", epoch)));
      if (miner) {
        miner->update(positions, difficulty);
      }
      probabilities =
          trainer.predict(val_rows, progress.pass(std::format("epoch {} validate", epoch)));
    } catch (...) {
      progress.clear();
      throw;
    }
    progress.clear();
    const Operating op = score(probabilities, val_labels, class_count, o, val_weights);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

    if (!controller && op.target_met && o.ramp_epochs > 0) {
      ramp_progress = std::min(ramp_progress + 1, o.ramp_epochs);
    }

    const SelectionKey key = selection_key(op.target_met, op.specificity, op.recall);
    const bool improved = !best_key || key > *best_key;

    // The best checkpoints hold the weights that were scored this epoch: they
    // are written before anything below takes the run back.
    if (controller && controller->observe(key)) {
      write_checkpoint(cycle_best_path, epoch, op, Keep::weights, 0);
    }
    if (improved) {
      best_key = key;
      epochs_since_best = 0;
      note_best(epoch, op, save("best", epoch, op, Keep::deployed, 0));
    } else {
      ++epochs_since_best;
    }

    // ---- the low point of a cycle: decide, and maybe go back
    std::string event;
    std::string decision;
    Operating last_op = op;
    if (controller) {
      std::map<std::int32_t, double> recalls;
      for (const metrics::ClassRecall& entry : op.per_class_recall) {
        recalls[entry.class_index] = entry.recall;
      }
      std::error_code error;
      const std::optional<CycleEnd> end = controller->finish_epoch(
          improved, fs::is_regular_file(cycle_best_path, error), recalls);
      if (end) {
        if (end->new_milestone) {
          copy_whole(cycle_best_path, milestone_path);
        }
        const std::string suffix_text(ckpt::kCheckpointSuffix);
        if (!end->dropped_snapshot.empty()) {
          remove_quietly(snapshots_dir / util::to_path(end->dropped_snapshot + suffix_text));
        }
        if (!end->snapshot.empty()) {
          fs::create_directories(snapshots_dir);
          copy_whole(cycle_best_path,
                     snapshots_dir / util::to_path(end->snapshot + suffix_text));
        }
        event = std::string(cycle_event_name(end->event));
        std::string rescued;
        for (std::size_t c = 0; c + 1 < class_count; ++c) {
          const auto index = static_cast<std::int32_t>(c);
          if (controller->rescue_alphas().contains(index) ||
              controller->rescue_repeats().contains(index)) {
            rescued += (rescued.empty() ? "" : ",") + classes[c];
          }
        }
        if (!rescued.empty()) {
          event += " rescue:" + rescued;
        }
        if (end->reload_milestone() && fs::is_regular_file(milestone_path, error)) {
          // Back to the last good weights, with a fresh optimizer: moments
          // gathered on the way to a failure would lead straight back to it.
          // The miner's record stays - it is what makes the next try wiser.
          const ckpt::Checkpoint milestone = ckpt::load(util::to_utf8(milestone_path), true, true);
          Json extra = Json::object();
          try {
            extra = Json::parse(milestone.meta.extra);
          } catch (const Json::exception&) {
          }
          restore_weights(milestone, extra);
          trainer.reset_optimizer();
          if (extra.contains("val_metrics")) {
            if (const std::optional<Operating> saved = operating_from(extra["val_metrics"])) {
              last_op = *saved;
            }
          }
        }
        decision = std::format(
            "  cycle {}: {}  ->  pressure {:.2f} (stable {:.2f}, step {:.3f}, rewinds {})\n",
            end->cycle, event, controller->pressure(), controller->stable_pressure(),
            controller->step(), controller->rewinds());
        if (patience > 0 && controller->cycles_since_best() >= patience) {
          stop = true;
        }
      }
    } else if (patience > 0 && epochs_since_best >= patience) {
      stop = true;
    }

    // The controller's event first - the reports go by the leading word - and
    // the freeze note after it.
    if (!freeze_event.empty()) {
      event += (event.empty() ? "" : " ") + freeze_event;
    }
    record(epoch, pass.loss, op, pressure.hn_alpha, ratio, pressure_text, cycle_text, event, lr,
           seconds, alpha, repeats, suffix, improved);
    log << decision;
    // The caller hears of every epoch. A run it ends is given up only when
    // there was more to come and the run did not stop by itself.
    const bool keep_going =
        !after_epoch ||
        after_epoch(EpochReport{epoch, op.target_met, op.recall, op.specificity});
    const bool given_up =
        !keep_going && !stop && (epoch < epochs - 1 || o.crt_epochs > 0);

    // ---- the checkpoint a run resumes from. It is written after the
    // decision, with the weights and the controller's record as they now
    // are, so that a resumed run carries on exactly from here; its threshold
    // belongs to its weights.
    const bool final = stop || given_up || epoch == epochs - 1;
    if (control.resumable && (final || (epoch + 1) % o.save_every == 0)) {
      save("last", epoch, last_op, Keep::everything, 0);
    }
    ++result.epochs_run;
    if (stop) {
      log << std::format("early stop: no improvement for {} {}\n", patience,
                         controller ? "cycles" : "epochs");
      result.stopped_early = true;
      break;
    }
    if (given_up) {
      log << std::format("stopped after epoch {}: given up by the search\n", epoch);
      result.stopped_early = true;
      result.stopped_by_hook = true;
      break;
    }
  }

  // Main epochs run by this process end at other weights than the ones a
  // re-training of the run before was made on: it is done again.
  if (result.epochs_run > 0) {
    crt_done = 0;
  }
  int final_epoch = last_epoch;  // the last line of metrics.csv
  if (start_epoch >= epochs && o.crt_epochs <= crt_done) {
    if (crt_done > 0) {
      log << std::format(
          "nothing to do: the checkpoint is at epoch {}, past the run's epochs and {} of "
          "classifier re-training (--crt-epochs is {})\n",
          start_epoch - 1, crt_done, o.crt_epochs);
    } else {
      log << std::format("nothing to do: the checkpoint is at epoch {} and --epochs is {}\n",
                         start_epoch - 1, epochs);
    }
  }

  // ---- classifier re-training: the final layer alone, on the best checkpoint,
  // with every class drawn equally often ---------------------------------------------
  if (o.crt_epochs > crt_done && !result.stopped_by_hook) {
    const std::optional<std::string> best_path = ckpt::find_checkpoint(out_text, "best");
    // A run resumed part-way through its re-training carries on with the
    // checkpoint's weights and optimizer; otherwise it starts on the best
    // checkpoint.
    const bool carry_on = crt_done > 0;
    if (!best_path && !carry_on) {
      log << std::format(
          "classifier re-training skipped: no best checkpoint in {} (a run resumed into a "
          "fresh directory with no epochs left writes none; resume into the run's own "
          "directory, or raise --epochs)\n",
          out_text);
    } else {
      const double crt_lr = o.crt_lr.value_or(o.lr / 10.0);
      trainer.disable_ema();  // the re-trained network is the one used
      std::string start_text;
      int best_epoch = result.best_epoch.value_or(-1);
      if (best_path && best_epoch < 0) {
        best_epoch = ckpt::load(*best_path, false).meta.epoch;
      }
      if (carry_on) {
        trainer.set_backbone_trainable(false);
        start_text = std::format("carrying on after {} of them", crt_done);
      } else {
        const ckpt::Checkpoint best = ckpt::load(*best_path);
        trainer.load_model(best.model);
        if (o.crt_reinit) {
          trainer.reinit_classifier();
        }
        trainer.set_backbone_trainable(false);
        trainer.reset_optimizer();
        start_text = std::format(
            "on the frozen features of {}, {}",
            util::to_utf8(util::to_path(*best_path).filename()),
            o.crt_reinit ? "from a fresh final layer" : "from the trained final layer");
      }
      trainer.set_lr(crt_lr);
      // A balanced draw leaves no skew to answer: no logit offset, and every
      // loss weight 1 - a lighter hard_negative class would only tilt the
      // final layer towards accepting.
      trainer.set_logit_offset({});
      const std::vector<double> even(class_count, 1.0);
      trainer.set_class_weights(even);
      // As many samples an epoch as the next main epoch would have drawn -
      // which a resumed run works out the same way.
      sampler.set_ratio(
          (controller ? pressure_at(controller->pressure()) : ramp_at(ramp_progress)).ratio);
      sampler.set_genuine_repeats(controller ? controller->rescue_repeats()
                                             : std::map<std::int32_t, int>{});
      ratio = sampler.ratio();
      const ClassBalancedSampler balanced(train_labels, sampler.epoch_size(),
                                          static_cast<std::uint64_t>(o.seed));
      log << std::format(
          "classifier re-training: {} epoch(s) {}; {} samples an epoch drawn evenly over the "
          "classes, lr {:.2e}\n",
          o.crt_epochs - crt_done, start_text, balanced.epoch_size(), crt_lr);

      // These epochs are numbered on from the last main epoch; a checkpoint
      // written during them sits crt_done epochs past it.
      const int first_crt_epoch = last_epoch + 1 - crt_done;
      int crt_epoch = last_epoch;
      for (int i = crt_done; i < o.crt_epochs; ++i) {
        const auto started = std::chrono::steady_clock::now();
        crt_epoch = first_crt_epoch + i;
        const std::vector<std::int64_t> positions = balanced.draw(crt_epoch);
        gather_draw(positions);
        engine::PassOptions pass_options;
        pass_options.sample_weights = drawn.weights;
        pass_options.epoch = static_cast<std::uint64_t>(crt_epoch);
        engine::TrainPass pass;
        std::vector<float> probabilities;
        try {
          pass = trainer.train_epoch(drawn.rows, drawn.labels, difficulty, pass_options,
                                     progress.pass(std::format("epoch {} crt", crt_epoch)));
          probabilities = trainer.predict(
              val_rows, progress.pass(std::format("epoch {} validate", crt_epoch)));
        } catch (...) {
          progress.clear();
          throw;
        }
        progress.clear();
        const Operating op = score(probabilities, val_labels, class_count, o, val_weights);
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        const SelectionKey key = selection_key(op.target_met, op.specificity, op.recall);
        const bool improved = !best_key || key > *best_key;
        if (improved) {
          best_key = key;
          best_epoch = crt_epoch;
          note_best(crt_epoch, op, save("best", crt_epoch, op, Keep::deployed, i + 1));
        }
        record(crt_epoch, pass.loss, op, 1.0, ratio, "", "", "crt", crt_lr, seconds, even, {},
               "  [crt]", improved);
        const bool keep_going =
            !after_epoch ||
            after_epoch(EpochReport{crt_epoch, op.target_met, op.recall, op.specificity});
        const bool given_up = !keep_going && i + 1 < o.crt_epochs;
        if (control.resumable &&
            (given_up || i + 1 == o.crt_epochs || (i + 1) % o.save_every == 0)) {
          save("last", crt_epoch, op, Keep::everything, i + 1);
        }
        ++result.epochs_run;
        final_epoch = crt_epoch;
        if (given_up) {
          log << std::format("stopped after epoch {}: given up by the search\n", crt_epoch);
          result.stopped_early = true;
          result.stopped_by_hook = true;
          break;
        }
      }
      log << std::format("classifier re-training done: best is epoch {} ({})\n", best_epoch,
                         best_epoch >= first_crt_epoch
                             ? "a re-trained final layer"
                             : "the main run's; re-training did not rank higher");
    }
  }

  // ---- what the miner found hardest ---------------------------------------------------
  if (miner && o.mined_export > 0) {
    const std::vector<MinedSample> mined =
        hardest(*miner, static_cast<std::size_t>(o.mined_export));
    std::string text = "rank,h5_row,train_index,difficulty,seen\n";
    for (std::size_t i = 0; i < mined.size(); ++i) {
      text += std::format("{},{},{},{:.6f},1\n", i + 1,
                          train_rows[static_cast<std::size_t>(mined[i].position)],
                          mined[i].position, mined[i].difficulty);
    }
    const fs::path path = out_dir / kMinedCsv;
    write_file(path, text);
    log << std::format(
        "mined hard negatives: the {} hardest are listed in {} (to look at them: python "
        "curate.py {} --rows {})\n",
        mined.size(), util::to_utf8(path), o.h5, util::to_utf8(path));
  }

  if (result.best_checkpoint.empty()) {
    if (const auto best = ckpt::find_checkpoint(out_text, "best")) {
      result.best_checkpoint = *best;
    }
  }

  // ---- what the run ended with, for a program that started it ---------------------------
  // The best epoch is the directory's, read from its checkpoint, so that a
  // resumed run that found nothing better still reports it.
  {
    Json summary = Json::object();
    summary["epochs_run"] = result.epochs_run;
    summary["last_epoch"] = final_epoch >= 0 ? Json(final_epoch) : Json(nullptr);
    summary["stopped_early"] = result.stopped_early;
    for (const char* key : {"best_epoch", "best_checkpoint", "target_met", "recall",
                            "specificity", "threshold", "auroc"}) {
      summary[key] = nullptr;
    }
    if (!result.best_checkpoint.empty()) {
      const ckpt::Checkpoint best = ckpt::load(result.best_checkpoint, false);
      summary["best_epoch"] = best.meta.epoch;
      summary["best_checkpoint"] =
          util::to_utf8(util::to_path(result.best_checkpoint).filename());
      summary["threshold"] = best.meta.threshold;
      Json extra = Json::object();
      try {
        extra = Json::parse(best.meta.extra);
      } catch (const Json::exception&) {
      }
      if (const auto scores = extra.find("val_metrics");
          scores != extra.end() && scores->is_object()) {
        for (const char* key : {"target_met", "recall", "specificity", "auroc"}) {
          if (const auto value = scores->find(key); value != scores->end()) {
            summary[key] = *value;
          }
        }
      }
    }
    write_file(out_dir / kResultFile, summary.dump(2) + "\n");
  }
  log << std::format("done. checkpoints and metrics.csv in {}\n", out_text);
  return result;
}

}  // namespace mic::train
