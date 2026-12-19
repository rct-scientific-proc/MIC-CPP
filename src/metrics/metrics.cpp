#include "metrics/metrics.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <format>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace mic::metrics {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
// The top of the labeller's rating scale (data::kConfidenceMax).
constexpr int kTopRating = 5;

// One weight per sample, or 1 for every sample when none were given.
class Weights {
 public:
  Weights(std::span<const double> given, std::size_t rows) : given_(given) {
    if (given.empty()) {
      return;
    }
    if (given.size() != rows) {
      throw std::invalid_argument(std::format("sample_weight holds {} values for {} samples",
                                              given.size(), rows));
    }
    for (const double weight : given) {
      if (!(weight >= 0.0)) {
        throw std::invalid_argument("sample_weight must be non-negative");
      }
    }
  }
  [[nodiscard]] double operator[](std::size_t i) const noexcept {
    return given_.empty() ? 1.0 : given_[i];
  }
  [[nodiscard]] bool given() const noexcept { return !given_.empty(); }

 private:
  std::span<const double> given_;
};

void check_labels(const Probabilities& probs, std::span<const std::int32_t> labels) {
  check(probs);
  if (labels.size() != probs.rows) {
    throw std::invalid_argument(
        std::format("{} labels for {} rows of probabilities", labels.size(), probs.rows));
  }
  const auto classes = static_cast<std::int32_t>(probs.classes);
  for (const std::int32_t label : labels) {
    if (label < 0 || label >= classes) {
      throw std::invalid_argument(std::format("label {} is outside the {} classes", label,
                                              classes));
    }
  }
}

void check_thresholds(const Probabilities& probs, const Thresholds& thresholds) {
  if (!thresholds.per_class.empty() && thresholds.per_class.size() != probs.classes - 1) {
    throw std::invalid_argument(std::format("{} per-class thresholds for {} genuine classes",
                                            thresholds.per_class.size(), probs.classes - 1));
  }
}

// Sample indices by score, highest first; equal scores keep their order.
std::vector<std::size_t> descending(std::span<const float> scores,
                                    std::vector<std::size_t> order) {
  std::stable_sort(order.begin(), order.end(),
                   [scores](std::size_t a, std::size_t b) { return scores[a] > scores[b]; });
  return order;
}

std::vector<std::size_t> descending(std::span<const float> scores) {
  std::vector<std::size_t> order(scores.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  return descending(scores, std::move(order));
}

// The total weight of each genuine class and the classes that count: those
// present with a positive total. A class whose samples all weigh nothing
// drops out of the aggregate exactly as an absent one does.
struct ClassTotals {
  std::vector<double> weight;
  std::vector<std::int64_t> samples;
  std::vector<std::int32_t> present;
};

ClassTotals class_totals(const Probabilities& probs, std::span<const std::int32_t> labels,
                         const Weights& weights) {
  const std::int32_t hn = probs.hard_negative();
  ClassTotals totals;
  totals.weight.assign(static_cast<std::size_t>(hn), 0.0);
  totals.samples.assign(static_cast<std::size_t>(hn), 0);
  for (std::size_t i = 0; i < labels.size(); ++i) {
    if (labels[i] != hn) {
      totals.weight[static_cast<std::size_t>(labels[i])] += weights[i];
      ++totals.samples[static_cast<std::size_t>(labels[i])];
    }
  }
  for (std::int32_t c = 0; c < hn; ++c) {
    if (totals.samples[static_cast<std::size_t>(c)] > 0 &&
        totals.weight[static_cast<std::size_t>(c)] > 0.0) {
      totals.present.push_back(c);
    }
  }
  return totals;
}

// A cut on scores sorted highest first accepts positions 0..k. k == -1
// accepts nothing.
struct Cut {
  std::ptrdiff_t k = -1;
  bool met = false;
};

// Picks the operating cut. Valid cuts are the last position of each distinct
// score (accepting s >= t always takes whole groups of equal scores), among
// scores at or above the floor. The answer is the highest-threshold cut whose
// curve value meets the target; failing that, the cut that accepts exactly
// the samples at or above the floor, with met = false.
//
// advance(pos) is called for every position in order and brings the caller's
// running sums up to that position; value() then gives the curve there. The
// walk always goes to the end, so the sums finish as the totals.
template <class Advance, class Value>
Cut choose_cut(std::span<const float> sorted, double target, double floor, Advance&& advance,
               Value&& value) {
  Cut cut;
  std::ptrdiff_t above_floor = 0;
  for (std::size_t pos = 0; pos < sorted.size(); ++pos) {
    advance(pos);
    const bool eligible = static_cast<double>(sorted[pos]) >= floor;
    above_floor += eligible ? 1 : 0;
    const bool group_end = pos + 1 == sorted.size() || sorted[pos + 1] != sorted[pos];
    if (!cut.met && eligible && group_end && value() >= target) {
      cut.k = static_cast<std::ptrdiff_t>(pos);
      cut.met = true;
    }
  }
  if (!cut.met) {
    cut.k = above_floor - 1;
  }
  return cut;
}

// The threshold that realises cut k with the widest margin: halfway between
// the cut's score and the next lower one. Never below the floor; the cut's
// own score when nothing lies below it.
double cut_threshold(std::span<const float> sorted, std::ptrdiff_t k, double floor) {
  const auto at = static_cast<std::size_t>(k);
  const double high = sorted[at];
  if (at + 1 < sorted.size()) {
    return std::max(floor, 0.5 * (high + static_cast<double>(sorted[at + 1])));
  }
  return high;
}

std::vector<float> gather(std::span<const float> scores, std::span<const std::size_t> order) {
  std::vector<float> sorted(order.size());
  for (std::size_t pos = 0; pos < order.size(); ++pos) {
    sorted[pos] = scores[order[pos]];
  }
  return sorted;
}

// ---- confidence curves ---------------------------------------------------------

struct Curve {
  enum class Kind { linear, power, step } kind = Kind::linear;
  double exponent = 1.0;
  double step_at = 0.0;  // t of the first rating that counts fully

  [[nodiscard]] double operator()(double t) const {
    switch (kind) {
      case Kind::linear:
        return t;
      case Kind::power:
        return std::pow(t, exponent);
      case Kind::step:
        return t >= step_at - 1e-9 ? 1.0 : 0.0;
    }
    return t;
  }
};

template <class Number>
bool parse_whole(std::string_view text, Number& out) {
  const char* const end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, out);
  return result.ec == std::errc() && result.ptr == end && !text.empty();
}

Curve parse_curve(std::string_view spec) {
  std::string lowered;
  for (const char ch : spec) {
    lowered.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  }
  const auto not_space = [](char ch) { return !std::isspace(static_cast<unsigned char>(ch)); };
  lowered.erase(lowered.begin(), std::find_if(lowered.begin(), lowered.end(), not_space));
  lowered.erase(std::find_if(lowered.rbegin(), lowered.rend(), not_space).base(), lowered.end());

  const std::size_t colon = lowered.find(':');
  const std::string name = lowered.substr(0, colon);
  const std::string argument = colon == std::string::npos ? "" : lowered.substr(colon + 1);

  Curve curve;
  if (name == "linear") {
    if (!argument.empty()) {
      throw std::invalid_argument("confidence curve: linear takes no parameter");
    }
    return curve;
  }
  if (name == "power") {
    curve.kind = Curve::Kind::power;
    if (!parse_whole(argument, curve.exponent)) {
      throw std::invalid_argument("confidence curve: power needs an exponent, e.g. power:2");
    }
    if (!(curve.exponent > 0.0)) {
      throw std::invalid_argument(
          std::format("confidence curve: power exponent must be > 0, got {}", argument));
    }
    return curve;
  }
  if (name == "step") {
    curve.kind = Curve::Kind::step;
    int rating = 0;
    if (!parse_whole(argument, rating)) {
      throw std::invalid_argument("confidence curve: step needs a rating, e.g. step:3");
    }
    if (rating < 2 || rating > kTopRating) {
      throw std::invalid_argument(std::format(
          "confidence curve: step rating must be 2..{}, got {}", kTopRating, argument));
    }
    curve.step_at = static_cast<double>(rating - 1) / (kTopRating - 1);
    return curve;
  }
  throw std::invalid_argument(
      std::format("unknown confidence curve '{}' (linear, power:P, step:K)", spec));
}

void check_min_weight(double min_weight) {
  if (!(min_weight >= 0.0 && min_weight <= 1.0)) {
    throw std::invalid_argument(
        std::format("the minimum confidence weight must be in [0, 1], got {}", min_weight));
  }
}

// Weights are kept in single precision, as the trainer applies them.
double rated_weight(int rating, double min_weight, const Curve& curve) {
  const double t =
      static_cast<double>(std::clamp(rating, 1, kTopRating) - 1) / (kTopRating - 1);
  return static_cast<double>(static_cast<float>(min_weight + (1.0 - min_weight) * curve(t)));
}

}  // namespace

// ---- inputs ---------------------------------------------------------------------

void check(const Probabilities& probs) {
  if (probs.classes < 2) {
    throw std::invalid_argument(
        "probabilities need at least one genuine class beside hard_negative");
  }
  if (probs.values.size() != probs.rows * probs.classes) {
    throw std::invalid_argument(
        std::format("{} probabilities for {} rows of {} classes", probs.values.size(),
                    probs.rows, probs.classes));
  }
}

std::vector<float> genuineness_scores(const Probabilities& probs) {
  check(probs);
  std::vector<float> scores(probs.rows);
  const std::size_t hn = probs.classes - 1;
  for (std::size_t r = 0; r < probs.rows; ++r) {
    scores[r] = 1.0F - probs.values[r * probs.classes + hn];
  }
  return scores;
}

std::vector<std::int32_t> genuine_argmax(const Probabilities& probs) {
  check(probs);
  std::vector<std::int32_t> predicted(probs.rows);
  const std::size_t genuine = probs.classes - 1;
  for (std::size_t r = 0; r < probs.rows; ++r) {
    const float* const row = probs.values.data() + r * probs.classes;
    std::size_t best = 0;
    for (std::size_t c = 1; c < genuine; ++c) {
      if (row[c] > row[best]) {
        best = c;
      }
    }
    predicted[r] = static_cast<std::int32_t>(best);
  }
  return predicted;
}

// ---- combining per-class recalls ---------------------------------------------------

RecallAgg parse_recall_agg(std::string_view name) {
  if (name == "macro") {
    return RecallAgg::macro;
  }
  if (name == "harmonic") {
    return RecallAgg::harmonic;
  }
  if (name == "min") {
    return RecallAgg::min;
  }
  throw std::invalid_argument(
      std::format("the recall aggregate must be macro, harmonic or min, got '{}'", name));
}

std::string_view recall_agg_name(RecallAgg agg) {
  switch (agg) {
    case RecallAgg::macro:
      return "macro";
    case RecallAgg::harmonic:
      return "harmonic";
    case RecallAgg::min:
      return "min";
  }
  return "unknown";
}

double aggregate_recall(std::span<const double> recalls, RecallAgg agg) {
  if (recalls.empty()) {
    return kNaN;
  }
  const auto count = static_cast<double>(recalls.size());
  switch (agg) {
    case RecallAgg::macro: {
      double sum = 0.0;
      for (const double recall : recalls) {
        sum += recall;
      }
      return sum / count;
    }
    case RecallAgg::harmonic: {
      // Zero wherever a class recall is zero: the limit of the harmonic
      // mean, and what makes a dead class impossible to miss.
      double inverse_sum = 0.0;
      for (const double recall : recalls) {
        if (!(recall > 0.0)) {
          return 0.0;
        }
        inverse_sum += 1.0 / recall;
      }
      const double mean = count / inverse_sum;
      return std::isfinite(mean) ? mean : 0.0;
    }
    case RecallAgg::min:
      return *std::min_element(recalls.begin(), recalls.end());
  }
  return kNaN;
}

// ---- a fixed operating point ----------------------------------------------------------

OperatingPoint apply_threshold(const Probabilities& probs, std::span<const std::int32_t> labels,
                               const Thresholds& thresholds, RecallAgg agg,
                               std::span<const double> sample_weight) {
  check_labels(probs, labels);
  check_thresholds(probs, thresholds);
  const Weights weights(sample_weight, probs.rows);
  const std::vector<float> scores = genuineness_scores(probs);
  const std::vector<std::int32_t> predicted = genuine_argmax(probs);
  const std::int32_t hn = probs.hard_negative();
  const ClassTotals totals = class_totals(probs, labels, weights);

  OperatingPoint point;
  point.agg = agg;
  point.recall_weighted = weights.given();
  point.accepted_counts.assign(static_cast<std::size_t>(hn), 0);

  std::vector<double> recalled(static_cast<std::size_t>(hn), 0.0);
  std::int64_t genuine = 0;
  std::int64_t genuine_accepted = 0;
  std::int64_t negatives = 0;
  std::int64_t negatives_rejected = 0;
  for (std::size_t i = 0; i < probs.rows; ++i) {
    const bool accepted = static_cast<double>(scores[i]) >= thresholds.of(predicted[i]);
    if (accepted) {
      ++point.accepted_counts[static_cast<std::size_t>(predicted[i])];
    }
    if (labels[i] == hn) {
      ++negatives;
      negatives_rejected += accepted ? 0 : 1;
    } else {
      ++genuine;
      genuine_accepted += accepted ? 1 : 0;
      if (accepted && predicted[i] == labels[i]) {
        recalled[static_cast<std::size_t>(labels[i])] += weights[i];
      }
    }
  }

  std::vector<double> recalls;
  for (const std::int32_t c : totals.present) {
    const auto at = static_cast<std::size_t>(c);
    point.per_class_recall.push_back({c, recalled[at] / totals.weight[at]});
    recalls.push_back(point.per_class_recall.back().recall);
  }
  point.recall = aggregate_recall(recalls, agg);
  point.specificity = negatives > 0 ? static_cast<double>(negatives_rejected) /
                                          static_cast<double>(negatives)
                                    : kNaN;
  point.tpr = genuine > 0 ? static_cast<double>(genuine_accepted) / static_cast<double>(genuine)
                          : kNaN;
  return point;
}

std::vector<std::int32_t> final_prediction(const Probabilities& probs,
                                           const Thresholds& thresholds) {
  check_thresholds(probs, thresholds);
  const std::vector<float> scores = genuineness_scores(probs);
  std::vector<std::int32_t> predicted = genuine_argmax(probs);
  const std::int32_t hn = probs.hard_negative();
  for (std::size_t i = 0; i < predicted.size(); ++i) {
    // Accepted at or above the threshold, as apply_threshold counts it: a
    // score that is not a number is at or above nothing, and is rejected.
    if (!(static_cast<double>(scores[i]) >= thresholds.of(predicted[i]))) {
      predicted[i] = hn;
    }
  }
  return predicted;
}

std::vector<std::int64_t> confusion_matrix(std::span<const std::int32_t> labels,
                                           std::span<const std::int32_t> predicted,
                                           std::size_t classes) {
  if (labels.size() != predicted.size()) {
    throw std::invalid_argument("confusion matrix: labels and predictions differ in length");
  }
  std::vector<std::int64_t> counts(classes * classes, 0);
  const auto limit = static_cast<std::int32_t>(classes);
  for (std::size_t i = 0; i < labels.size(); ++i) {
    if (labels[i] < 0 || labels[i] >= limit || predicted[i] < 0 || predicted[i] >= limit) {
      throw std::invalid_argument("confusion matrix: a class index is out of range");
    }
    ++counts[static_cast<std::size_t>(labels[i]) * classes +
             static_cast<std::size_t>(predicted[i])];
  }
  return counts;
}

// ---- choosing the operating point ---------------------------------------------------

Sweep sweep_threshold(const Probabilities& probs, std::span<const std::int32_t> labels,
                      double target_recall, RecallAgg agg, double min_threshold,
                      std::span<const double> sample_weight) {
  check_labels(probs, labels);
  const Weights weights(sample_weight, probs.rows);
  const std::vector<float> scores = genuineness_scores(probs);
  const std::vector<std::int32_t> predicted = genuine_argmax(probs);
  const std::int32_t hn = probs.hard_negative();
  const auto genuine_classes = static_cast<std::size_t>(hn);

  const ClassTotals totals = class_totals(probs, labels, weights);
  if (std::all_of(totals.samples.begin(), totals.samples.end(),
                  [](std::int64_t n) { return n == 0; })) {
    throw std::invalid_argument("no genuine samples to sweep a threshold on");
  }
  if (totals.present.empty()) {
    throw std::invalid_argument(
        "no genuine samples with positive weight to sweep a threshold on");
  }

  const std::vector<std::size_t> order = descending(scores);
  const std::vector<float> sorted = gather(scores, order);

  // The weight recalled so far in each class as the accepted set grows (the
  // threshold falls), and the aggregate of the per-class recalls it gives.
  std::vector<double> recalled(genuine_classes, 0.0);
  std::vector<double> recalls(totals.present.size());
  const auto advance = [&](std::size_t pos) {
    const std::size_t i = order[pos];
    if (labels[i] != hn && predicted[i] == labels[i]) {
      recalled[static_cast<std::size_t>(labels[i])] += weights[i];
    }
  };
  const auto aggregate = [&] {
    for (std::size_t j = 0; j < totals.present.size(); ++j) {
      const auto c = static_cast<std::size_t>(totals.present[j]);
      recalls[j] = recalled[c] / totals.weight[c];
    }
    return aggregate_recall(recalls, agg);
  };

  const Cut cut = choose_cut(sorted, target_recall, min_threshold, advance, aggregate);

  Sweep sweep;
  sweep.agg = agg;
  sweep.target_met = cut.met;
  sweep.min_threshold = min_threshold;
  sweep.recall_weighted = weights.given();
  sweep.max_recall = aggregate();  // the walk ended with everything accepted
  sweep.threshold = cut.met ? cut_threshold(sorted, cut.k, min_threshold) : min_threshold;

  // The same sums again, stopped at the cut.
  std::fill(recalled.begin(), recalled.end(), 0.0);
  std::int64_t negatives = 0;
  std::int64_t negatives_accepted = 0;
  for (std::size_t i = 0; i < probs.rows; ++i) {
    negatives += labels[i] == hn ? 1 : 0;
  }
  for (std::ptrdiff_t pos = 0; pos <= cut.k; ++pos) {
    advance(static_cast<std::size_t>(pos));
    negatives_accepted += labels[order[static_cast<std::size_t>(pos)]] == hn ? 1 : 0;
  }
  if (cut.k >= 0) {
    sweep.recall = aggregate();
    for (std::size_t j = 0; j < totals.present.size(); ++j) {
      sweep.per_class_recall.push_back({totals.present[j], recalls[j]});
    }
    sweep.specificity = negatives > 0 ? 1.0 - static_cast<double>(negatives_accepted) /
                                                  static_cast<double>(negatives)
                                      : kNaN;
  } else {  // the floor is above every score: nothing is accepted
    sweep.recall = 0.0;
    for (const std::int32_t c : totals.present) {
      sweep.per_class_recall.push_back({c, 0.0});
    }
    sweep.specificity = negatives > 0 ? 1.0 : kNaN;
  }

  sweep.predicted_counts.assign(genuine_classes, 0);
  sweep.accepted_counts.assign(genuine_classes, 0);
  for (std::size_t i = 0; i < probs.rows; ++i) {
    const auto c = static_cast<std::size_t>(predicted[i]);
    ++sweep.predicted_counts[c];
    if (static_cast<double>(scores[i]) >= sweep.threshold) {
      ++sweep.accepted_counts[c];
    }
  }
  return sweep;
}

ClassSweep sweep_class_thresholds(const Probabilities& probs,
                                  std::span<const std::int32_t> labels, double target_recall,
                                  RecallAgg agg, double min_threshold, int min_count,
                                  std::span<const double> sample_weight) {
  const Sweep global =
      sweep_threshold(probs, labels, target_recall, agg, min_threshold, sample_weight);
  const Weights weights(sample_weight, probs.rows);
  const std::vector<float> scores = genuineness_scores(probs);
  const std::vector<std::int32_t> predicted = genuine_argmax(probs);
  const std::int32_t hn = probs.hard_negative();
  const auto genuine_classes = static_cast<std::size_t>(hn);
  const ClassTotals totals = class_totals(probs, labels, weights);

  // Samples by the class they are predicted as.
  std::vector<std::vector<std::size_t>> partitions(genuine_classes);
  for (std::size_t i = 0; i < probs.rows; ++i) {
    partitions[static_cast<std::size_t>(predicted[i])].push_back(i);
  }

  enum class Met : std::uint8_t { unknown, no, yes };
  std::vector<Met> met(genuine_classes, Met::unknown);
  std::vector<bool> fallback(genuine_classes, false);

  ClassSweep sweep;
  sweep.class_thresholds.assign(genuine_classes, global.threshold);
  for (std::size_t c = 0; c < genuine_classes; ++c) {
    const double class_weight = totals.weight[c];
    if (totals.samples[c] == 0 || !(class_weight > 0.0) ||
        partitions[c].size() < static_cast<std::size_t>(std::max(min_count, 0))) {
      fallback[c] = true;
      continue;
    }
    const std::vector<std::size_t> order = descending(scores, std::move(partitions[c]));
    const std::vector<float> sorted = gather(scores, order);
    double recalled = 0.0;
    const Cut cut = choose_cut(
        sorted, target_recall, min_threshold,
        [&](std::size_t pos) {
          const std::size_t i = order[pos];
          if (labels[i] == static_cast<std::int32_t>(c)) {
            recalled += weights[i];
          }
        },
        [&] { return recalled / class_weight; });
    sweep.class_thresholds[c] =
        cut.met ? cut_threshold(sorted, cut.k, min_threshold) : min_threshold;
    met[c] = cut.met ? Met::yes : Met::no;
  }

  const Thresholds thresholds{global.threshold, sweep.class_thresholds};
  const OperatingPoint point = apply_threshold(probs, labels, thresholds, agg, sample_weight);
  sweep.target_met = true;
  for (const ClassRecall& entry : point.per_class_recall) {
    const auto c = static_cast<std::size_t>(entry.class_index);
    if (fallback[c]) {  // judged at the fallback threshold it actually uses
      met[c] = entry.recall >= target_recall ? Met::yes : Met::no;
    }
    sweep.target_met = sweep.target_met && met[c] == Met::yes;
  }
  for (std::size_t c = 0; c < genuine_classes; ++c) {
    if (fallback[c]) {
      sweep.fallback_classes.push_back(static_cast<std::int32_t>(c));
    }
  }

  sweep.threshold = global.threshold;
  sweep.recall = point.recall;
  sweep.agg = agg;
  sweep.per_class_recall = point.per_class_recall;
  sweep.specificity = point.specificity;
  sweep.tpr = point.tpr;
  sweep.max_recall = global.max_recall;
  sweep.predicted_counts = global.predicted_counts;
  sweep.accepted_counts = point.accepted_counts;
  sweep.min_threshold = min_threshold;
  sweep.recall_weighted = point.recall_weighted;
  return sweep;
}

// ---- diagnostics ------------------------------------------------------------------------

std::optional<double> auroc(std::span<const float> scores,
                            std::span<const std::uint8_t> positive) {
  if (scores.size() != positive.size()) {
    throw std::invalid_argument("auroc: scores and flags differ in length");
  }
  std::int64_t positives = 0;
  for (const std::uint8_t flag : positive) {
    positives += flag != 0 ? 1 : 0;
  }
  const std::int64_t negatives = static_cast<std::int64_t>(scores.size()) - positives;
  if (positives == 0 || negatives == 0) {
    return std::nullopt;
  }
  // The ROC curve has one point per distinct score; the area is the sum of
  // the trapezoids between them.
  const std::vector<std::size_t> order = descending(scores);
  double area = 0.0;
  std::int64_t tp = 0;
  std::int64_t fp = 0;
  std::int64_t tp_before = 0;
  std::int64_t fp_before = 0;
  for (std::size_t pos = 0; pos < order.size(); ++pos) {
    const std::size_t i = order[pos];
    if (positive[i] != 0) {
      ++tp;
    } else {
      ++fp;
    }
    if (pos + 1 == order.size() || scores[order[pos + 1]] != scores[i]) {
      area += static_cast<double>(fp - fp_before) * static_cast<double>(tp + tp_before) * 0.5;
      tp_before = tp;
      fp_before = fp;
    }
  }
  return area / (static_cast<double>(positives) * static_cast<double>(negatives));
}

std::optional<double> genuine_auroc(const Probabilities& probs,
                                    std::span<const std::int32_t> labels) {
  check_labels(probs, labels);
  const std::vector<float> scores = genuineness_scores(probs);
  std::vector<std::uint8_t> genuine(labels.size());
  for (std::size_t i = 0; i < labels.size(); ++i) {
    genuine[i] = labels[i] != probs.hard_negative() ? 1 : 0;
  }
  return auroc(scores, genuine);
}

std::optional<double> class_auroc(const Probabilities& probs,
                                  std::span<const std::int32_t> labels,
                                  std::int32_t class_index) {
  check_labels(probs, labels);
  if (class_index < 0 || class_index >= static_cast<std::int32_t>(probs.classes)) {
    throw std::invalid_argument("class_auroc: the class index is out of range");
  }
  std::vector<float> scores(probs.rows);
  std::vector<std::uint8_t> positive(probs.rows);
  for (std::size_t i = 0; i < probs.rows; ++i) {
    scores[i] = probs.values[i * probs.classes + static_cast<std::size_t>(class_index)];
    positive[i] = labels[i] == class_index ? 1 : 0;
  }
  return auroc(scores, positive);
}

Calibration calibration_bins(const Probabilities& probs, std::span<const std::int32_t> labels,
                             int n_bins) {
  check_labels(probs, labels);
  if (n_bins < 1) {
    throw std::invalid_argument("calibration needs at least one bin");
  }
  const std::vector<float> scores = genuineness_scores(probs);
  const std::int32_t hn = probs.hard_negative();
  const auto bin_count = static_cast<std::size_t>(n_bins);
  const double width = 1.0 / n_bins;

  std::vector<double> score_sum(bin_count, 0.0);
  std::vector<std::int64_t> genuine(bin_count, 0);
  std::vector<std::int64_t> counts(bin_count, 0);
  for (std::size_t i = 0; i < probs.rows; ++i) {
    // The bin is the number of inner edges at or below the score.
    const double score = scores[i];
    std::size_t bin = 0;
    for (int edge = 1; edge < n_bins; ++edge) {
      bin += score >= edge * width ? 1 : 0;
    }
    score_sum[bin] += score;
    genuine[bin] += labels[i] != hn ? 1 : 0;
    ++counts[bin];
  }

  Calibration calibration;
  calibration.n_bins = n_bins;
  double error = 0.0;
  for (std::size_t bin = 0; bin < bin_count; ++bin) {
    if (counts[bin] == 0) {
      continue;
    }
    const auto count = static_cast<double>(counts[bin]);
    calibration.bins.push_back(static_cast<int>(bin));
    calibration.mean_pred.push_back(score_sum[bin] / count);
    calibration.frac_genuine.push_back(static_cast<double>(genuine[bin]) / count);
    calibration.counts.push_back(counts[bin]);
    error += count / static_cast<double>(probs.rows) *
             std::abs(calibration.frac_genuine.back() - calibration.mean_pred.back());
  }
  calibration.ece = probs.rows > 0 ? error : kNaN;
  return calibration;
}

// ---- the labeller's confidence ratings --------------------------------------------------

std::vector<ConfidenceRow> recall_by_confidence(std::span<const std::int32_t> labels,
                                                std::span<const std::int32_t> final_predicted,
                                                std::span<const std::uint8_t> confidence,
                                                std::int32_t hard_negative) {
  if (labels.size() != final_predicted.size() || labels.size() != confidence.size()) {
    throw std::invalid_argument(
        "recall by confidence: labels, predictions and ratings differ in length");
  }
  std::vector<ConfidenceRow> levels(static_cast<std::size_t>(kTopRating) + 1);
  for (std::size_t i = 0; i < labels.size(); ++i) {
    if (labels[i] == hard_negative || confidence[i] > kTopRating) {
      continue;
    }
    ConfidenceRow& level = levels[confidence[i]];
    ++level.n;
    level.recalled += final_predicted[i] == labels[i] ? 1 : 0;
  }
  std::vector<ConfidenceRow> rows;
  for (int rating = 0; rating <= kTopRating; ++rating) {
    ConfidenceRow level = levels[static_cast<std::size_t>(rating)];
    if (level.n == 0) {
      continue;
    }
    level.rating = rating;
    level.recall = static_cast<double>(level.recalled) / static_cast<double>(level.n);
    rows.push_back(level);
  }
  return rows;
}

double confidence_weight(int rating, double min_weight, std::string_view curve) {
  check_min_weight(min_weight);
  if (rating < 0 || rating > kTopRating) {
    throw std::invalid_argument(
        std::format("confidence ratings must be 0..{}, got {}", kTopRating, rating));
  }
  const Curve parsed = parse_curve(curve);
  return rating == 0 ? 1.0 : rated_weight(rating, min_weight, parsed);
}

std::vector<double> confidence_weights(std::span<const std::uint8_t> confidence,
                                       std::span<const std::int32_t> labels,
                                       std::int32_t hard_negative, double min_weight,
                                       std::string_view curve) {
  check_min_weight(min_weight);
  if (confidence.size() != labels.size()) {
    throw std::invalid_argument("confidence weights: ratings and labels differ in length");
  }
  const Curve parsed = parse_curve(curve);
  std::array<double, kTopRating + 1> by_rating{};
  by_rating[0] = 1.0;
  for (int rating = 1; rating <= kTopRating; ++rating) {
    by_rating[static_cast<std::size_t>(rating)] = rated_weight(rating, min_weight, parsed);
  }
  std::vector<double> weights(confidence.size(), 1.0);
  for (std::size_t i = 0; i < confidence.size(); ++i) {
    if (confidence[i] > kTopRating) {
      throw std::invalid_argument(
          std::format("confidence ratings must be 0..{}, got {}", kTopRating,
                      static_cast<int>(confidence[i])));
    }
    if (labels[i] != hard_negative) {
      weights[i] = by_rating[confidence[i]];
    }
  }
  return weights;
}

}  // namespace mic::metrics
