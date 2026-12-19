// The operating-point metrics worked out the slow, obvious way: what the
// tests check mic's metrics library (src/metrics) against, and the reports
// built on it - `mic evaluate`, `mic train`.
//
// The definitions, as src/metrics/metrics.h states them:
//
//   score       s = 1 - P(hard_negative), formed in single precision and
//               compared with a threshold in double precision
//   accepted    s >= the threshold - the global one, or that of the class
//               the sample is predicted as
//   predicted   the genuine class of highest probability, the first of equals
//   recalled    a genuine sample that is accepted and predicted as its label
//   recall      of a class: the weight of its recalled samples over its total
//               weight (every sample weighs 1 unless weights are given); a
//               class counts when it has samples and a positive total weight
//
// Nothing here sorts. A sweep tries every score as the cut and counts what
// that cut accepts afresh; an ROC area compares every positive with every
// negative; a calibration bin gathers its samples by testing each one.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace mic::kit::oracle {

// Softmax outputs: values[r * classes + c], the hard negative class last.
struct Probs {
  std::span<const float> values;
  std::size_t classes = 0;

  [[nodiscard]] std::size_t rows() const { return classes == 0 ? 0 : values.size() / classes; }
  [[nodiscard]] std::int32_t hard_negative() const {
    return static_cast<std::int32_t>(classes) - 1;
  }
  [[nodiscard]] float at(std::size_t row, std::size_t column) const {
    return values[row * classes + column];
  }
};

using Labels = std::span<const std::int32_t>;
// One weight per sample, or empty: every sample weighs 1.
using Weights = std::span<const double>;

// 1 - P(hard_negative), in single precision as the network's output is.
float genuineness(const Probs& probs, std::size_t row);
// The genuine class of highest probability, the first of equals.
std::int32_t predicted_class(const Probs& probs, std::size_t row);

// Per-class recalls, in ascending class order, combined: "macro" (their mean),
// "harmonic" (their harmonic mean, 0 when any is 0) or "min". NaN for none.
double aggregate(const std::vector<double>& recalls, const std::string& agg);

// ---- the labeller's confidence ------------------------------------------------------

// The weight of a genuine sample rated 1..5 (0: unrated, weighs 1): min_weight
// at rating 1 rising to 1 at rating 5 along the curve - "linear", "power:P"
// or "step:K" - rounded to single precision, as the trainer keeps it.
double confidence_weight(int rating, double min_weight, const std::string& curve);
// One per sample; hard negatives weigh 1 whatever their rating.
std::vector<double> confidence_weights(std::span<const std::uint8_t> confidence, Labels labels,
                                       std::int32_t hard_negative, double min_weight,
                                       const std::string& curve);

// ---- a fixed operating point ----------------------------------------------------------

struct Thresholds {
  double global = 0.0;
  std::vector<double> per_class;  // one per genuine class, or empty: global for all

  [[nodiscard]] double of(std::int32_t predicted) const {
    return per_class.empty() ? global : per_class[static_cast<std::size_t>(predicted)];
  }
};

struct ClassRecall {
  std::int32_t class_index = 0;
  double recall = 0.0;
};

struct Point {
  double recall = 0.0;                        // aggregated; NaN when no class counts
  std::vector<ClassRecall> per_class_recall;  // the classes that count, ascending
  double specificity = 0.0;  // hard negatives rejected; NaN when there are none
  double tpr = 0.0;          // genuine samples accepted; NaN when there are none
  // Per genuine class: the samples accepted and predicted as it.
  std::vector<std::int64_t> accepted_counts;
};

Point apply(const Probs& probs, Labels labels, const Thresholds& thresholds,
            const std::string& agg, Weights weights = {});

// The predicted class of every sample, or the hard negative class for a
// rejected one.
std::vector<std::int32_t> final_prediction(const Probs& probs, const Thresholds& thresholds);

// counts[true class][predicted class].
std::vector<std::vector<std::int64_t>> confusion_matrix(Labels labels, Labels predicted,
                                                        std::size_t classes);

// ---- choosing the operating point -------------------------------------------------------

// The cut is the highest score at or above the floor whose operating point
// (accept s >= the cut) meets the target recall. The threshold returned lies
// halfway between that score and the next lower score, but never below the
// floor; it is the score itself when no lower one exists. When no cut meets
// the target, the threshold is the floor and the target is not met.
struct Sweep {
  double threshold = 0.0;
  bool target_met = false;
  Point point;  // scored at the threshold
  // The aggregated recall with every sample accepted.
  double max_recall = 0.0;
  std::vector<std::int64_t> predicted_counts;  // per genuine class, whatever the score
};

// Nothing when no genuine class counts.
std::optional<Sweep> sweep(const Probs& probs, Labels labels, double target, const std::string& agg,
                           double floor, Weights weights = {});

// One threshold per genuine class, chosen among the samples predicted as it
// for that class's own recall. A class with fewer than min_count samples
// predicted as it, or none labelled as it, or no weight, takes the global
// sweep's threshold; its target counts as met when its recall at that
// threshold meets it. The target is met when every class that counts met it.
struct ClassSweep {
  double threshold = 0.0;  // the global sweep's
  std::vector<double> class_thresholds;
  bool target_met = false;
  Point point;  // scored at the class thresholds
  double max_recall = 0.0;
  std::vector<std::int64_t> predicted_counts;
  std::vector<std::int32_t> fallback_classes;  // ascending
};

// Nothing when the global sweep has nothing.
std::optional<ClassSweep> class_sweep(const Probs& probs, Labels labels, double target,
                                      const std::string& agg, double floor, int min_count,
                                      Weights weights = {});

// ---- diagnostics -------------------------------------------------------------------------

// The chance that a random positive scores above a random negative, a tie
// counting half. Nothing unless both are present.
std::optional<double> auroc(std::span<const float> scores, std::span<const std::uint8_t> positive);
// Genuine against hard negative, on the score s.
std::optional<double> genuine_auroc(const Probs& probs, Labels labels);
// One class against all others, on its own probability.
std::optional<double> class_auroc(const Probs& probs, Labels labels, std::int32_t class_index);

// The score s over n equal bins of [0, 1]: bin b holds b/n <= s < (b+1)/n, the
// last also s = 1. Only bins that hold samples are listed.
struct Calibration {
  std::vector<int> bins;
  std::vector<double> mean_pred;     // the mean score in the bin
  std::vector<double> frac_genuine;  // the fraction of its samples that are genuine
  std::vector<std::int64_t> counts;
  // The count-weighted mean of |frac_genuine - mean_pred|.
  double ece = 0.0;
};

Calibration calibration(const Probs& probs, Labels labels, int n_bins = 10);

// For each rating 0..5 that genuine samples carry: how many, and how many of
// them the final predictions recall.
struct ConfidenceRow {
  int rating = 0;
  std::int64_t n = 0;
  std::int64_t recalled = 0;
  double recall = 0.0;
};

std::vector<ConfidenceRow> recall_by_confidence(Labels labels, Labels final_predicted,
                                                std::span<const std::uint8_t> confidence,
                                                std::int32_t hard_negative);

}  // namespace mic::kit::oracle
