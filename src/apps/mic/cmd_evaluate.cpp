// mic evaluate: score a trained checkpoint on one split of a dataset file at
// the threshold stored in it.
//
// The threshold was chosen on the validation split during training and
// travels in the checkpoint. It is never re-tuned here, so a score on the test
// split stays honest.
//
// Written to the output directory:
//   report.txt       the summary evaluate.py writes, line for line
//   confusion.csv    the confusion matrix, rows = true class
//   metrics.json     everything in the report as numbers, plus calibration
//                    bins and per-class ROC areas
//   predictions.h5   per sample: file row, label, probabilities, decision -
//                    what the Python report code needs to draw its figures
//                    without running the network again
#include "apps/mic/commands.h"

#include "apps/mic/shared.h"
#include "ckpt/checkpoint.h"
#include "data/snippet_file.h"
#include "engine/predict.h"
#include "h5/h5.h"
#include "metrics/metrics.h"
#include "util/path.h"
#include "util/text.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace mic::app {

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;

// A JSON number, or null where the metric does not exist (no hard negatives
// in the split, ...).
Json number(std::optional<double> value) {
  return value ? Json(*value) : Json(nullptr);
}

void write_predictions(const std::string& path, const std::vector<std::int64_t>& rows,
                       const std::vector<std::int32_t>& labels, const std::vector<float>& probs,
                       const std::vector<std::int32_t>& predicted,
                       const std::vector<std::string>& classes) {
  const std::scoped_lock lock(h5::library_mutex());
  const h5::File file = h5::create_file(path);
  h5::write_attribute(file.get(), "mic_format", std::string("predictions"));
  h5::write_attribute(file.get(), "mic_format_version", std::int64_t{1});
  const auto n = static_cast<hsize_t>(rows.size());
  h5::write_dataset(file.get(), "rows", H5T_STD_I64LE, H5T_NATIVE_INT64, {n}, rows.data());
  h5::write_dataset(file.get(), "labels", H5T_STD_U16LE, H5T_NATIVE_INT32, {n}, labels.data());
  h5::write_dataset(file.get(), "predicted", H5T_STD_U16LE, H5T_NATIVE_INT32, {n},
                    predicted.data());
  h5::write_dataset(file.get(), "probs", H5T_IEEE_F32LE, H5T_NATIVE_FLOAT,
                    {n, static_cast<hsize_t>(classes.size())}, probs.data());
  h5::write_strings(file.get(), "classes", classes);
  h5::flush(file);
}

}  // namespace

int run_evaluate(const EvaluateOptions& options) {
  const TrainedCheckpoint loaded = load_trained_checkpoint(options.checkpoint);
  const std::string* const found = &loaded.path;
  const ckpt::Checkpoint& checkpoint = loaded.checkpoint;
  const ckpt::Meta& meta = checkpoint.meta;

  const data::SnippetFile file = data::SnippetFile::open(options.data);
  if (const std::string warning = data::storage_warning(file); !warning.empty()) {
    std::cout << warning << '\n';
  }
  const data::Split split = data::parse_split(options.split);
  const std::string split_name(data::split_name(split));
  const std::vector<std::int64_t> rows = file.split_rows(split);
  if (rows.empty()) {
    throw std::runtime_error(
        std::format("{} has no rows in its {} split", options.data, split_name));
  }

  const std::size_t classes = meta.classes.size();
  const auto hn = static_cast<std::int32_t>(classes) - 1;
  std::vector<std::int32_t> labels(rows.size());
  std::vector<std::uint8_t> confidence;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    labels[i] = file.labels()[static_cast<std::size_t>(rows[i])];
  }
  if (file.has_confidence()) {
    confidence.resize(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
      confidence[i] = file.confidence()[static_cast<std::size_t>(rows[i])];
    }
  }

  const fs::path out_dir =
      options.out_dir.empty() ? util::to_path(*found).parent_path() / ("eval_" + split_name)
                              : util::to_path(options.out_dir);
  fs::create_directories(out_dir);

  // ---- the network --------------------------------------------------------------
  engine::PredictOptions predict_options;
  predict_options.device = options.device;
  predict_options.amp = options.amp;
  predict_options.batch_size = options.batch_size;
  predict_options.threads = options.threads;
  engine::PredictStats stats;
  const std::vector<float> values =
      engine::predict(checkpoint, file, rows, predict_options, &stats);
  const metrics::Probabilities probs{values, rows.size(), classes};

  // ---- the operating point ---------------------------------------------------------
  const bool per_class = meta.per_class();
  metrics::Thresholds thresholds;
  thresholds.global = meta.threshold;
  if (per_class) {
    thresholds.per_class = meta.class_thresholds;
  }
  const metrics::RecallAgg agg = metrics::parse_recall_agg(meta.recall_agg);

  // The run's view of the labels: when training weighted validation recall by
  // the labeller's confidence, so does this evaluation, with this split's
  // ratings. The file must carry the column for that.
  const std::optional<ckpt::ConfidenceWeighting>& weighting = meta.confidence_weighting;
  std::vector<double> sample_weight;
  std::string weight_note;
  if (weighting && weighting->validation) {
    if (file.has_confidence()) {
      sample_weight = metrics::confidence_weights(confidence, labels, hn, weighting->min,
                                                  weighting->curve);
    } else {
      weight_note = std::format(
          "note: the checkpoint weighted recall by confidence ({}, min {:g}) but {} has no "
          "'confidence' column - recall here is unweighted",
          weighting->curve, weighting->min, options.data);
    }
  }
  const bool weighted = !sample_weight.empty();

  const metrics::OperatingPoint point =
      metrics::apply_threshold(probs, labels, thresholds, agg, sample_weight);
  const std::vector<std::int32_t> predicted = metrics::final_prediction(probs, thresholds);
  const std::vector<std::int64_t> confusion =
      metrics::confusion_matrix(labels, predicted, classes);
  std::vector<std::int64_t> class_rows(classes, 0);
  for (const std::int32_t label : labels) {
    ++class_rows[static_cast<std::size_t>(label)];
  }

  // ---- report.txt --------------------------------------------------------------------
  std::vector<std::string> lines;
  lines.push_back(
      std::format("checkpoint : {} (epoch {}, arch {})", *found, meta.epoch, meta.arch));
  lines.push_back(std::format("dataset    : {}  split={}  n={}", options.data, split_name,
                              rows.size()));
  if (per_class) {
    const auto [low, high] =
        std::minmax_element(meta.class_thresholds.begin(), meta.class_thresholds.end());
    lines.push_back(std::format(
        "thresholds : per-class [{:.4f} .. {:.4f}] (global fallback {:.4f}; chosen on "
        "validation)",
        *low, *high, meta.threshold));
  } else {
    lines.push_back(std::format("threshold  : {:.6f} (chosen on validation during training)",
                                meta.threshold));
  }
  lines.push_back(std::format("min-threshold floor            : {:.4f}", meta.min_threshold));
  lines.push_back(
      std::format("{} recall (genuine classes) : {:.4f}{}", meta.recall_agg, point.recall,
                  weighted ? std::format("  [confidence-weighted: {}, min {:g}]",
                                         weighting->curve, weighting->min)
                           : ""));
  lines.push_back(std::format("HN specificity at threshold    : {:.4f}", point.specificity));
  lines.push_back(std::format("genuine acceptance rate (TPR)  : {:.4f}", point.tpr));
  lines.emplace_back("per-class recall / threshold:");

  Json per_class_json = Json::array();
  for (const metrics::ClassRecall& entry : point.per_class_recall) {
    const auto c = static_cast<std::size_t>(entry.class_index);
    const double threshold = thresholds.of(entry.class_index);
    const bool fallback =
        per_class && std::find(meta.fallback_classes.begin(), meta.fallback_classes.end(),
                               entry.class_index) != meta.fallback_classes.end();
    lines.push_back(std::format("  {} {:.4f}  thr {:.4f}   (n={}){}",
                                util::pad_right(meta.classes[c], 20), entry.recall,
                                threshold, class_rows[c],
                                fallback ? "  [global fallback]" : ""));
    per_class_json.push_back({{"class", meta.classes[c]},
                              {"index", entry.class_index},
                              {"n", class_rows[c]},
                              {"recall", entry.recall},
                              {"threshold", threshold},
                              {"global_fallback", fallback},
                              {"accepted", point.accepted_counts[c]},
                              {"auroc", number(metrics::class_auroc(probs, labels,
                                                                    entry.class_index))}});
  }
  if (!weight_note.empty()) {
    lines.push_back(weight_note);
  }

  Json confidence_json = Json::array();
  if (file.has_confidence()) {
    // The labels-or-model diagnostic: recall per labeller rating.
    lines.emplace_back("recall by confidence rating (genuine chips; 0 = unrated):");
    for (const metrics::ConfidenceRow& row :
         metrics::recall_by_confidence(labels, predicted, confidence, hn)) {
      std::string weight_text;
      Json row_json = {{"rating", row.rating},
                       {"n", row.n},
                       {"recalled", row.recalled},
                       {"recall", row.recall}};
      if (weighted) {
        const double weight =
            metrics::confidence_weight(row.rating, weighting->min, weighting->curve);
        weight_text = std::format("   weight {:.2f}", weight);
        row_json["weight"] = weight;
      }
      lines.push_back(std::format("  rating {}: {}/{} = {:.4f}{}", row.rating, row.recalled,
                                  row.n, row.recall, weight_text));
      confidence_json.push_back(std::move(row_json));
    }
  }

  // A class still boosted at the checkpoint never stabilised on its own: the
  // reweighting has hit its limit and the class likely needs more data.
  if (!meta.rescue.empty()) {
    std::string parts;
    for (const ckpt::Rescue& rescue : meta.rescue) {
      parts += std::format("{}{} (alpha {:.2f}, repeat {})", parts.empty() ? "" : "; ",
                           meta.classes[static_cast<std::size_t>(rescue.class_index)],
                           rescue.alpha, rescue.repeat);
    }
    lines.push_back("under rescue at this checkpoint: " + parts);
  }

  const std::optional<double> auroc = metrics::genuine_auroc(probs, labels);
  if (auroc) {
    lines.push_back(std::format("genuine-vs-HN AUROC            : {:.4f}", *auroc));
  } else {
    lines.emplace_back(
        "genuine-vs-HN ROC skipped: ROC needs both genuine and hard-negative samples");
  }
  const metrics::Calibration calibration = metrics::calibration_bins(probs, labels);
  lines.push_back(std::format("ECE (genuineness score, {} bins) : {:.4f}", calibration.n_bins,
                              calibration.ece));

  std::string report;
  for (const std::string& line : lines) {
    report += line + '\n';
  }
  write_text(out_dir / "report.txt", report);

  // ---- confusion.csv -------------------------------------------------------------------
  std::string csv = "true\\pred";
  for (const std::string& name : meta.classes) {
    csv += "," + name;
  }
  csv += '\n';
  for (std::size_t r = 0; r < classes; ++r) {
    for (std::size_t c = 0; c < classes; ++c) {
      csv += std::format("{}{}", c == 0 ? "" : ",", confusion[r * classes + c]);
    }
    csv += '\n';
  }
  write_text(out_dir / "confusion.csv", csv);

  // ---- metrics.json ----------------------------------------------------------------------
  Json document = Json::object();
  document["checkpoint"] = *found;
  document["epoch"] = meta.epoch;
  document["arch"] = meta.arch;
  document["dataset"] = options.data;
  document["split"] = split_name;
  document["n"] = rows.size();
  document["classes"] = meta.classes;
  document["threshold"] = meta.threshold;
  document["threshold_mode"] = per_class ? "per-class" : "global";
  document["class_thresholds"] = per_class ? Json(meta.class_thresholds) : Json(nullptr);
  document["min_threshold"] = meta.min_threshold;
  document["recall_agg"] = meta.recall_agg;
  document["recall"] = point.recall;
  document["recall_weighted"] = weighted;
  if (weighted) {
    document["confidence_weighting"] = {{"curve", weighting->curve}, {"min", weighting->min}};
  }
  document["specificity"] = point.specificity;
  document["tpr"] = point.tpr;
  document["auroc"] = number(auroc);
  document["ece"] = calibration.ece;
  document["per_class"] = std::move(per_class_json);
  if (file.has_confidence()) {
    document["recall_by_confidence"] = std::move(confidence_json);
  }
  document["calibration"] = {{"n_bins", calibration.n_bins},
                             {"bins", calibration.bins},
                             {"mean_pred", calibration.mean_pred},
                             {"frac_genuine", calibration.frac_genuine},
                             {"counts", calibration.counts}};
  Json matrix = Json::array();
  for (std::size_t r = 0; r < classes; ++r) {
    matrix.push_back(std::vector<std::int64_t>(
        confusion.begin() + static_cast<std::ptrdiff_t>(r * classes),
        confusion.begin() + static_cast<std::ptrdiff_t>((r + 1) * classes)));
  }
  document["confusion"] = std::move(matrix);
  document["inference"] = {{"device", stats.device},
                           {"amp", stats.amp},
                           {"batch_size", options.batch_size},
                           {"threads", options.threads},
                           {"seconds", stats.seconds},
                           {"images_per_second", stats.images_per_second}};
  // A path that is not UTF-8 (Linux allows any bytes in a name) goes in with
  // the bytes JSON cannot hold replaced: the work is not lost to a name.
  write_text(out_dir / "metrics.json",
             document.dump(1, ' ', false, Json::error_handler_t::replace) + "\n");

  write_predictions(util::to_utf8(out_dir / "predictions.h5"), rows, labels, values, predicted,
                    meta.classes);

  std::cout << report;
  std::cout << std::format("\ninference: {} images in {:.2f} s ({:.0f} images/s) on {}{}\n",
                           stats.images, stats.seconds, stats.images_per_second, stats.device,
                           stats.amp ? ", mixed precision" : "");
  std::cout << std::format("outputs written to {}\n", util::to_utf8(out_dir));
  return 0;
}

}  // namespace mic::app
