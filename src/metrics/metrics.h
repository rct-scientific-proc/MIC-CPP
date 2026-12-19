// Operating-point metrics: the threshold sweep, per-class recall, hard-negative
// specificity, ROC area, calibration.
//
// The score and decision rule every metric hangs off:
//
//   s = P(not hard_negative) = 1 - softmax(logits)[hard_negative]
//   accept a sample as genuine  iff  s >= threshold
//   an accepted sample's class  =   argmax over the genuine classes
//
// A genuine sample counts as recalled only if it is accepted and classified
// as its true class. Per-class recalls over the genuine classes present are
// combined by a configurable aggregate (macro, harmonic, min). Hard-negative
// specificity is the fraction of hard negatives rejected.
//
// hard_negative is always the last class. The score is formed in single
// precision, as the network produced it, and compared with thresholds in
// double precision.
//
// No LibTorch and no HDF5 here: plain arrays in, numbers out.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace mic::metrics {

// ---- inputs -------------------------------------------------------------------

// Softmax outputs for `rows` samples: values[r * classes + c], hard_negative
// in the last column. A view; the memory belongs to the caller.
struct Probabilities {
  std::span<const float> values;
  std::size_t rows = 0;
  std::size_t classes = 0;

  [[nodiscard]] std::int32_t hard_negative() const noexcept {
    return static_cast<std::int32_t>(classes) - 1;
  }
  [[nodiscard]] std::span<const float> row(std::size_t r) const noexcept {
    return values.subspan(r * classes, classes);
  }
};

// Throws std::invalid_argument unless values holds rows * classes numbers and
// there is at least one genuine class.
void check(const Probabilities& probs);

// 1 - P(hard_negative), one per sample.
std::vector<float> genuineness_scores(const Probabilities& probs);
// The genuine class with the highest probability, one per sample (the first
// of several equal ones).
std::vector<std::int32_t> genuine_argmax(const Probabilities& probs);

// One threshold for every sample, or one per genuine class, applied by the
// class a sample is predicted as.
struct Thresholds {
  double global = 0.0;
  std::vector<double> per_class;  // empty: global for all

  [[nodiscard]] double of(std::int32_t predicted) const noexcept {
    return per_class.empty() ? global : per_class[static_cast<std::size_t>(predicted)];
  }
};

// ---- combining per-class recalls ------------------------------------------------

//   macro     arithmetic mean: can hide one collapsed class behind several
//             perfect ones ((1, 1, 1, 1, 0.1) -> 0.82)
//   harmonic  harmonic mean: dominated by the worst classes ((1, 1, 1, 1,
//             0.1) -> 0.36; any class at 0 -> 0)
//   min       the worst single class
enum class RecallAgg : std::uint8_t { macro, harmonic, min };
// Throws std::invalid_argument for any other name.
RecallAgg parse_recall_agg(std::string_view name);
std::string_view recall_agg_name(RecallAgg agg);
// NaN for an empty list.
double aggregate_recall(std::span<const double> recalls, RecallAgg agg);

struct ClassRecall {
  std::int32_t class_index = 0;
  double recall = 0.0;
};

// ---- a fixed operating point ------------------------------------------------------

struct OperatingPoint {
  double recall = 0.0;  // aggregated; NaN when no genuine class is present
  RecallAgg agg = RecallAgg::macro;
  // Genuine classes present with a positive total weight, ascending.
  std::vector<ClassRecall> per_class_recall;
  double specificity = 0.0;  // NaN when there are no hard negatives
  double tpr = 0.0;          // genuine samples accepted; NaN when there are none
  // Per genuine class: samples accepted and predicted as it (the column sums
  // of the confusion matrix).
  std::vector<std::int64_t> accepted_counts;
  bool recall_weighted = false;
};

// Scores a fixed threshold (the stored one, on the test split). sample_weight,
// when not empty, makes each per-class recall a weighted fraction: the weight
// of the recalled samples over the class's total. TPR and specificity stay
// plain fractions of samples.
OperatingPoint apply_threshold(const Probabilities& probs, std::span<const std::int32_t> labels,
                               const Thresholds& thresholds, RecallAgg agg,
                               std::span<const double> sample_weight = {});

// The full decision rule: the predicted genuine class, or hard_negative for a
// rejected sample.
std::vector<std::int32_t> final_prediction(const Probabilities& probs,
                                           const Thresholds& thresholds);

// counts[true * classes + predicted].
std::vector<std::int64_t> confusion_matrix(std::span<const std::int32_t> labels,
                                           std::span<const std::int32_t> predicted,
                                           std::size_t classes);

// ---- choosing the operating point -------------------------------------------------

struct Sweep {
  double threshold = 0.0;
  bool target_met = false;
  double recall = 0.0;
  RecallAgg agg = RecallAgg::macro;
  std::vector<ClassRecall> per_class_recall;
  double specificity = 0.0;  // NaN when there are no hard negatives
  // Aggregated recall with everything accepted: the model's ceiling.
  double max_recall = 0.0;
  std::vector<std::int64_t> predicted_counts;  // per genuine class, before the threshold
  std::vector<std::int64_t> accepted_counts;   // per genuine class, after it
  double min_threshold = 0.0;
  bool recall_weighted = false;
};

// The largest threshold whose aggregated recall still meets the target:
// recall never rises with the threshold, so this is the point of highest
// specificity that satisfies the recall constraint. The value returned sits
// halfway between the score at that cut and the next lower distinct score, so
// the same samples are accepted but a small wobble in the scores (fp32 against
// mixed precision) cannot flip it. The threshold never goes below
// min_threshold: if the target is only reachable beneath it, the operating
// point is the floor and target_met is false.
//
// Throws std::invalid_argument when no genuine sample carries weight.
Sweep sweep_threshold(const Probabilities& probs, std::span<const std::int32_t> labels,
                      double target_recall, RecallAgg agg, double min_threshold = 0.0,
                      std::span<const double> sample_weight = {});

struct ClassSweep {
  double threshold = 0.0;                // the global one: fallback and log line
  std::vector<double> class_thresholds;  // one per genuine class
  bool target_met = false;               // every class present met the target
  double recall = 0.0;
  RecallAgg agg = RecallAgg::macro;
  std::vector<ClassRecall> per_class_recall;
  double specificity = 0.0;
  double tpr = 0.0;
  double max_recall = 0.0;
  std::vector<std::int64_t> predicted_counts;
  std::vector<std::int64_t> accepted_counts;
  std::vector<std::int32_t> fallback_classes;  // classes using the global threshold
  double min_threshold = 0.0;
  bool recall_weighted = false;
};

// One threshold per genuine class. A sample's threshold is that of its
// predicted class, so the sweep decomposes: the recall of class c depends
// only on true-c samples predicted c, and each predicted-class partition is
// swept on its own. A class with fewer than min_count predicted samples, or
// with no genuine samples, uses the global threshold.
ClassSweep sweep_class_thresholds(const Probabilities& probs,
                                  std::span<const std::int32_t> labels, double target_recall,
                                  RecallAgg agg, double min_threshold = 0.0, int min_count = 20,
                                  std::span<const double> sample_weight = {});

// ---- diagnostics --------------------------------------------------------------------

// Area under the ROC curve of a score meant to rank positives above
// negatives, ties counting half. Nothing unless both are present.
std::optional<double> auroc(std::span<const float> scores,
                            std::span<const std::uint8_t> positive);
// Genuine against hard negative, on the genuineness score.
std::optional<double> genuine_auroc(const Probabilities& probs,
                                    std::span<const std::int32_t> labels);
// One class against the rest, on its own probability.
std::optional<double> class_auroc(const Probabilities& probs,
                                  std::span<const std::int32_t> labels,
                                  std::int32_t class_index);

struct Calibration {
  int n_bins = 10;
  // Parallel arrays over the bins that hold samples.
  std::vector<int> bins;
  std::vector<double> mean_pred;     // mean genuineness score in the bin
  std::vector<double> frac_genuine;  // fraction of its samples that are genuine
  std::vector<std::int64_t> counts;
  // Expected calibration error: the count-weighted mean |observed - predicted|.
  double ece = 0.0;
};

// Reliability of the genuineness score over equal-width bins of [0, 1].
Calibration calibration_bins(const Probabilities& probs, std::span<const std::int32_t> labels,
                             int n_bins = 10);

// ---- the labeller's confidence ratings ------------------------------------------------

struct ConfidenceRow {
  int rating = 0;  // 0 = unrated, 1..5
  std::int64_t n = 0;
  std::int64_t recalled = 0;
  double recall = 0.0;
};

// For each rating that has genuine samples: how many there are and how many
// were recalled at the operating point (final_predicted from
// final_prediction). A model that misses mostly low-rated samples is
// disagreeing with labels the labeller doubted.
std::vector<ConfidenceRow> recall_by_confidence(std::span<const std::int32_t> labels,
                                                std::span<const std::int32_t> final_predicted,
                                                std::span<const std::uint8_t> confidence,
                                                std::int32_t hard_negative);

// The weight of a rated genuine sample: min_weight at a rating of 1 rising to
// 1 at the top rating along the curve - "linear", "power:P" (P > 0) or
// "step:K" (K from 2 to the top rating). Unrated samples weigh 1.
// Throws std::invalid_argument for a bad curve, weight or rating.
double confidence_weight(int rating, double min_weight, std::string_view curve);
// One weight per sample; hard negatives always weigh 1.
std::vector<double> confidence_weights(std::span<const std::uint8_t> confidence,
                                       std::span<const std::int32_t> labels,
                                       std::int32_t hard_negative, double min_weight,
                                       std::string_view curve);

}  // namespace mic::metrics
