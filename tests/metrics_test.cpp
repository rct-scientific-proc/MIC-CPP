// The metrics library against the kit's oracle.
//
//   mic_metrics_test <fixtures>/metrics_cases.h5
//
// mic_make_fixtures wrote the file (tests/kit/metric_cases.cpp):
// probabilities and labels - random, tied, weighted, with populations
// missing - and beside each what tests/kit/oracle_metrics.h answers, by trying
// every cut and comparing every pair where mic sorts.
//
// Decisions - the cut chosen and its threshold, the confidence weights,
// counts, predictions, bins - must match exactly: both sides form a threshold
// as the same halfway point of two single-precision scores in double
// precision, and a weight as the same double rounded to single precision.
// Fractions - recalls, specificity, ROC areas, calibration means - may differ
// by kFraction: every sum behind them is exact in double on both sides
// (counts, and weights and scores, which are single-precision numbers of a
// few magnitudes), so only the rounding of the last division or two can
// differ.
#include "h5/h5.h"
#include "metrics/metrics.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <exception>
#include <format>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::json;
namespace h5 = mic::h5;
namespace metrics = mic::metrics;

// How far a fraction may stray from the oracle's (see the top of the file):
// a few units in the last place - the sweep's specificity, 1 - accepted / n
// in mic, is rejected / n in the oracle - and far below the 2e-7 that a
// single tied pair moves the largest case's ROC area by.
constexpr double kFraction = 1e-12;

int failures = 0;
int checks = 0;

void expect(bool condition, const std::string& what) {
  ++checks;
  if (!condition) {
    ++failures;
    std::cout << "FAIL " << what << '\n';
  }
}

// A number against its JSON value; null stands for NaN.
void expect_close(double got, const Json& want, double tolerance, const std::string& what) {
  if (want.is_null()) {
    expect(std::isnan(got), std::format("{}: got {}, expected NaN", what, got));
    return;
  }
  const double expected = want.get<double>();
  expect(std::abs(got - expected) <= tolerance,
         std::format("{}: got {:.17g}, expected {:.17g}", what, got, expected));
}

template <class T>
std::vector<T> read(hid_t group, const std::string& name, hid_t memory_type,
                    std::vector<hsize_t>* shape = nullptr) {
  const h5::Dataset dataset = h5::open_dataset(group, name);
  const h5::DatasetInfo info = h5::describe(dataset);
  std::vector<T> values(info.element_count());
  h5::read_all(dataset, memory_type, values.data());
  if (shape != nullptr) {
    *shape = info.shape;
  }
  return values;
}

// {"0": 0.5, "2": 0.25} against per-class recalls.
void expect_recalls(const std::vector<metrics::ClassRecall>& got, const Json& want,
                    const std::string& what) {
  expect(got.size() == want.size(),
         std::format("{}: {} classes, expected {}", what, got.size(), want.size()));
  for (const metrics::ClassRecall& entry : got) {
    const std::string key = std::to_string(entry.class_index);
    if (!want.contains(key)) {
      expect(false, std::format("{}: class {} is not expected", what, key));
      continue;
    }
    expect_close(entry.recall, want[key], kFraction, what + " class " + key);
  }
}

// {"0": 3, "1": 0, ...} against one count per genuine class.
void expect_counts(const std::vector<std::int64_t>& got, const Json& want,
                   const std::string& what) {
  expect(got.size() == want.size(), what + ": number of classes");
  for (std::size_t c = 0; c < got.size(); ++c) {
    const std::string key = std::to_string(c);
    expect(want.contains(key) && want[key].get<std::int64_t>() == got[c],
           std::format("{} class {}: got {}", what, key, got[c]));
  }
}

void expect_point(const metrics::OperatingPoint& got, const Json& want,
                  const std::string& what) {
  expect_close(got.recall, want["recall"], kFraction, what + " recall");
  expect_recalls(got.per_class_recall, want["per_class_recall"], what + " per-class recall");
  expect_close(got.specificity, want["specificity"], kFraction, what + " specificity");
  expect_close(got.tpr, want["tpr"], kFraction, what + " tpr");
  expect_counts(got.accepted_counts, want["accepted_counts"], what + " accepted");
  expect(got.recall_weighted == want["recall_weighted"].get<bool>(), what + " recall_weighted");
}

void run_case(hid_t file, const std::string& name) {
  const h5::Group group = h5::open_group(file, name);
  const Json spec = Json::parse(*h5::read_string_attribute(group.get(), "spec"));
  const Json expected = Json::parse(*h5::read_string_attribute(group.get(), "expected"));

  std::vector<hsize_t> shape;
  const std::vector<float> values = read<float>(group.get(), "probs", H5T_NATIVE_FLOAT, &shape);
  const std::vector<std::int32_t> labels =
      read<std::int32_t>(group.get(), "labels", H5T_NATIVE_INT32);
  const metrics::Probabilities probs{values, static_cast<std::size_t>(shape[0]),
                                     static_cast<std::size_t>(shape[1])};
  const std::int32_t hn = probs.hard_negative();
  const metrics::RecallAgg agg = metrics::parse_recall_agg(spec["agg"].get<std::string>());
  const double target = spec["target"].get<double>();
  const double floor = spec["floor"].get<double>();
  const int min_count = spec["min_count"].get<int>();

  std::vector<std::uint8_t> confidence;
  if (h5::link_exists(group.get(), "confidence")) {
    confidence = read<std::uint8_t>(group.get(), "confidence", H5T_NATIVE_UINT8);
  }
  std::vector<double> weights;
  if (!spec["weighting"].is_null()) {
    weights = metrics::confidence_weights(confidence, labels, hn,
                                          spec["weighting"]["min"].get<double>(),
                                          spec["weighting"]["curve"].get<std::string>());
    const std::vector<double> want = read<double>(group.get(), "weights", H5T_NATIVE_DOUBLE);
    expect(weights.size() == want.size(), name + ": number of weights");
    for (std::size_t i = 0; i < weights.size() && i < want.size(); ++i) {
      if (weights[i] != want[i]) {
        expect(false, std::format("{}: weight {} is {}, expected {}", name, i, weights[i],
                                  want[i]));
        break;
      }
    }
  }

  // ---- sweep_threshold ----------------------------------------------------------
  if (expected.contains("sweep_error")) {
    bool threw = false;
    try {
      (void)metrics::sweep_threshold(probs, labels, target, agg, floor, weights);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    expect(threw, name + ": the sweep must refuse (" +
                      expected["sweep_error"].get<std::string>() + ")");
  } else {
    const Json& want = expected["sweep"];
    const metrics::Sweep got = metrics::sweep_threshold(probs, labels, target, agg, floor, weights);
    const std::string what = name + ": sweep";
    expect_close(got.threshold, want["threshold"], 0.0, what + " threshold");
    expect(got.target_met == want["target_met"].get<bool>(), what + " target_met");
    expect_close(got.recall, want["recall"], kFraction, what + " recall");
    expect_recalls(got.per_class_recall, want["per_class_recall"], what + " per-class recall");
    expect_close(got.specificity, want["specificity"], kFraction, what + " specificity");
    expect_close(got.max_recall, want["max_recall"], kFraction, what + " max_recall");
    expect_counts(got.predicted_counts, want["predicted_counts"], what + " predicted");
    expect_counts(got.accepted_counts, want["accepted_counts"], what + " accepted");
    expect_close(got.min_threshold, want["min_threshold"], 0.0, what + " min_threshold");
    expect(got.recall_weighted == want["recall_weighted"].get<bool>(), what + " weighted");
  }

  // ---- sweep_class_thresholds -----------------------------------------------------
  if (expected.contains("class_sweep_error")) {
    bool threw = false;
    try {
      (void)metrics::sweep_class_thresholds(probs, labels, target, agg, floor, min_count, weights);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    expect(threw, name + ": the per-class sweep must refuse");
  } else {
    const Json& want = expected["class_sweep"];
    const metrics::ClassSweep got =
        metrics::sweep_class_thresholds(probs, labels, target, agg, floor, min_count, weights);
    const std::string what = name + ": class sweep";
    expect_close(got.threshold, want["threshold"], 0.0, what + " global threshold");
    expect(got.class_thresholds.size() == want["class_thresholds"].size(),
           what + " number of thresholds");
    for (std::size_t c = 0; c < got.class_thresholds.size(); ++c) {
      expect_close(got.class_thresholds[c], want["class_thresholds"][std::to_string(c)], 0.0,
                   std::format("{} threshold of class {}", what, c));
    }
    expect(got.target_met == want["target_met"].get<bool>(), what + " target_met");
    expect_close(got.recall, want["recall"], kFraction, what + " recall");
    expect_recalls(got.per_class_recall, want["per_class_recall"], what + " per-class recall");
    expect_close(got.specificity, want["specificity"], kFraction, what + " specificity");
    expect_close(got.tpr, want["tpr"], kFraction, what + " tpr");
    expect_close(got.max_recall, want["max_recall"], kFraction, what + " max_recall");
    expect_counts(got.predicted_counts, want["predicted_counts"], what + " predicted");
    expect_counts(got.accepted_counts, want["accepted_counts"], what + " accepted");
    expect(Json(got.fallback_classes) == want["fallback_classes"], what + " fallback classes");
    expect(got.recall_weighted == want["recall_weighted"].get<bool>(), what + " weighted");
  }

  // ---- a fixed operating point ---------------------------------------------------------
  metrics::Thresholds global;
  global.global = expected["apply_threshold"].get<double>();
  metrics::Thresholds by_class;
  by_class.global = global.global;
  by_class.per_class = read<double>(group.get(), "class_thresholds", H5T_NATIVE_DOUBLE);

  expect_point(metrics::apply_threshold(probs, labels, global, agg, weights), expected["apply"],
               name + ": apply");
  expect_point(metrics::apply_threshold(probs, labels, by_class, agg, weights),
               expected["apply_per_class"], name + ": apply per class");

  const std::vector<std::int32_t> final = metrics::final_prediction(probs, global);
  expect(final == read<std::int32_t>(group.get(), "final", H5T_NATIVE_INT32),
         name + ": final predictions");
  expect(metrics::final_prediction(probs, by_class) ==
             read<std::int32_t>(group.get(), "final_per_class", H5T_NATIVE_INT32),
         name + ": final predictions per class");

  const std::vector<std::int64_t> confusion =
      metrics::confusion_matrix(labels, final, probs.classes);
  std::vector<std::int64_t> want_confusion;
  for (const Json& row : expected["confusion"]) {
    for (const Json& cell : row) {
      want_confusion.push_back(cell.get<std::int64_t>());
    }
  }
  expect(confusion == want_confusion, name + ": confusion matrix");

  // ---- diagnostics -------------------------------------------------------------------------
  const metrics::Calibration calibration = metrics::calibration_bins(probs, labels);
  const Json& want_calibration = expected["calibration"];
  expect(Json(calibration.bins) == want_calibration["bins"], name + ": calibration bins");
  expect(Json(calibration.counts) == want_calibration["counts"], name + ": calibration counts");
  expect_close(calibration.ece, want_calibration["ece"], kFraction, name + ": ECE");
  for (std::size_t b = 0;
       b < calibration.bins.size() && b < want_calibration["mean_pred"].size(); ++b) {
    expect_close(calibration.mean_pred[b], want_calibration["mean_pred"][b], kFraction,
                 std::format("{}: mean score of bin {}", name, calibration.bins[b]));
    expect_close(calibration.frac_genuine[b], want_calibration["frac_genuine"][b], kFraction,
                 std::format("{}: genuine fraction of bin {}", name, calibration.bins[b]));
  }

  const auto expect_area = [&](std::optional<double> got, const Json& want,
                               const std::string& what) {
    if (want.is_null()) {
      expect(!got.has_value(), what + ": expected none");
    } else {
      expect(got.has_value(), what + ": expected a value");
      if (got) {
        expect_close(*got, want, kFraction, what);
      }
    }
  };
  expect_area(metrics::genuine_auroc(probs, labels), expected["auroc"], name + ": AUROC");
  for (std::size_t c = 0; c < probs.classes; ++c) {
    expect_area(metrics::class_auroc(probs, labels, static_cast<std::int32_t>(c)),
                expected["class_auroc"][c], std::format("{}: AUROC of class {}", name, c));
  }

  if (expected.contains("recall_by_confidence")) {
    const std::vector<metrics::ConfidenceRow> rows =
        metrics::recall_by_confidence(labels, final, confidence, hn);
    const Json& want = expected["recall_by_confidence"];
    expect(rows.size() == want.size(), name + ": rating levels");
    for (std::size_t i = 0; i < rows.size() && i < want.size(); ++i) {
      expect(rows[i].rating == want[i]["rating"].get<int>() &&
                 rows[i].n == want[i]["n"].get<std::int64_t>() &&
                 rows[i].recalled == want[i]["recalled"].get<std::int64_t>(),
             std::format("{}: counts at rating {}", name, rows[i].rating));
      expect_close(rows[i].recall, want[i]["recall"], kFraction,
                   std::format("{}: recall at rating {}", name, rows[i].rating));
    }
  }
}

template <class Action>
void expect_refused(Action&& action, const std::string& what) {
  bool threw = false;
  try {
    action();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect(threw, what + " must be refused");
}

// What needs no file.
void run_plain() {
  const std::vector<double> recalls{1.0, 1.0, 1.0, 1.0, 0.1};
  expect(std::abs(metrics::aggregate_recall(recalls, metrics::RecallAgg::macro) - 0.82) < 1e-12,
         "macro of (1, 1, 1, 1, 0.1)");
  expect(std::abs(metrics::aggregate_recall(recalls, metrics::RecallAgg::harmonic) -
                  5.0 / 14.0) < 1e-12,
         "harmonic of (1, 1, 1, 1, 0.1)");
  expect(metrics::aggregate_recall(recalls, metrics::RecallAgg::min) == 0.1, "min");
  const std::vector<double> dead{1.0, 0.0, 0.5};
  expect(metrics::aggregate_recall(dead, metrics::RecallAgg::harmonic) == 0.0,
         "harmonic with a dead class");
  expect(std::isnan(metrics::aggregate_recall({}, metrics::RecallAgg::macro)),
         "aggregate of nothing");
  expect(metrics::recall_agg_name(metrics::parse_recall_agg("harmonic")) == "harmonic",
         "aggregate names");
  expect_refused([] { (void)metrics::parse_recall_agg("mean"); }, "an unknown aggregate");

  {
    // A sample whose probabilities are not numbers is rejected, by the same
    // rule that counts it as rejected.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> values{0.7F, 0.2F, 0.1F, nan, nan, nan, 0.1F, 0.1F, 0.8F};
    const metrics::Probabilities probs{values, 3, 3};
    metrics::Thresholds half;
    half.global = 0.5;
    expect(metrics::final_prediction(probs, half) == (std::vector<std::int32_t>{0, 2, 2}),
           "a score that is not a number is rejected");
    const std::vector<std::int32_t> labels{0, 2, 2};
    const metrics::OperatingPoint point =
        metrics::apply_threshold(probs, labels, half, metrics::RecallAgg::macro);
    expect(point.specificity == 1.0, "and counted as rejected");
  }

  expect(metrics::confidence_weight(0, 0.25, "linear") == 1.0, "unrated weight");
  expect(metrics::confidence_weight(1, 0.25, "linear") == 0.25, "linear at rating 1");
  expect(metrics::confidence_weight(3, 0.25, "linear") == 0.625, "linear at rating 3");
  expect(metrics::confidence_weight(5, 0.25, "power:2") == 1.0, "power at rating 5");
  expect(metrics::confidence_weight(2, 0.0, "step:3") == 0.0, "step below its rating");
  expect(metrics::confidence_weight(3, 0.0, " Step:3 ") == 1.0, "step at its rating");
  for (const char* curve : {"cubic", "linear:2", "power", "power:x", "power:0", "power:-1",
                            "step", "step:1", "step:6", "step:2.5", ""}) {
    expect_refused([curve] { (void)metrics::confidence_weight(3, 0.5, curve); },
                   std::string("curve '") + curve + "'");
  }
  expect_refused([] { (void)metrics::confidence_weight(3, 1.5, "linear"); }, "a weight above 1");
  expect_refused([] { (void)metrics::confidence_weight(6, 0.5, "linear"); }, "a rating of 6");

  const std::vector<float> values{0.2F, 0.3F, 0.5F, 0.6F, 0.3F, 0.1F};
  const std::vector<std::int32_t> labels{2, 0};
  const metrics::Probabilities probs{values, 2, 3};
  expect_refused([&] { (void)metrics::genuineness_scores({values, 4, 3}); },
                 "probabilities of the wrong size");
  expect_refused([&] { (void)metrics::genuineness_scores({values, 6, 1}); },
                 "probabilities without a genuine class");
  const std::vector<std::int32_t> short_labels{0};
  const std::vector<std::int32_t> wild_labels{0, 3};
  const metrics::Thresholds half{0.5, {}};
  const metrics::Thresholds wrong{0.5, {0.1}};
  expect_refused([&] {
    (void)metrics::apply_threshold(probs, short_labels, half, metrics::RecallAgg::macro);
  }, "too few labels");
  expect_refused([&] {
    (void)metrics::apply_threshold(probs, wild_labels, half, metrics::RecallAgg::macro);
  }, "a label outside the classes");
  expect_refused([&] {
    (void)metrics::apply_threshold(probs, labels, wrong, metrics::RecallAgg::macro);
  }, "too few per-class thresholds");
  const std::vector<double> negative{1.0, -1.0};
  expect_refused([&] {
    (void)metrics::apply_threshold(probs, labels, half, metrics::RecallAgg::macro, negative);
  }, "a negative weight");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: mic_metrics_test <fixtures>/metrics_cases.h5\n";
    return 2;
  }
  try {
    h5::quiet_errors();
    run_plain();
    const h5::File file = h5::open_file(argv[1]);
    const std::vector<std::string> cases = h5::link_names(file.get());
    for (const std::string& name : cases) {
      try {
        run_case(file.get(), name);
      } catch (const std::exception& error) {
        ++failures;
        std::cout << "FAIL " << name << ": " << error.what() << '\n';
      }
    }
    if (failures == 0) {
      std::cout << std::format("metrics agree with the oracle: {} cases, {} checks\n",
                               cases.size(), checks);
    } else {
      std::cout << std::format("{} of {} checks failed\n", failures, checks);
    }
  } catch (const std::exception& error) {
    std::cerr << "mic_metrics_test: " << error.what() << '\n';
    return 2;
  }
  return failures == 0 ? 0 : 1;
}
