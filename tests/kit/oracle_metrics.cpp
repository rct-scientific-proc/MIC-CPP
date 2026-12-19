#include "kit/oracle_metrics.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace mic::kit::oracle {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr int kTopRating = 5;

// What every metric reads of a sample, worked out once.
struct Samples {
  std::int32_t hn = 0;
  std::size_t genuine_classes = 0;
  Labels labels;
  std::vector<float> score;
  std::vector<std::int32_t> predicted;
  std::vector<double> weight;
  // Per genuine class: its samples, their total weight, and whether it counts.
  std::vector<std::int64_t> class_count;
  std::vector<double> class_weight;
  std::vector<std::int32_t> counted;

  [[nodiscard]] std::size_t rows() const { return score.size(); }
  [[nodiscard]] bool recalled_if_accepted(std::size_t i) const {
    return labels[i] != hn && predicted[i] == labels[i];
  }
};

Samples samples_of(const Probs& probs, Labels labels, Weights weights) {
  if (probs.classes < 2 || probs.values.size() != probs.rows() * probs.classes ||
      labels.size() != probs.rows() || (!weights.empty() && weights.size() != labels.size())) {
    throw std::invalid_argument("the metrics oracle: probabilities, labels and weights disagree");
  }
  Samples s;
  s.hn = probs.hard_negative();
  s.genuine_classes = probs.classes - 1;
  s.labels = labels;
  s.class_count.assign(s.genuine_classes, 0);
  s.class_weight.assign(s.genuine_classes, 0.0);
  for (std::size_t i = 0; i < probs.rows(); ++i) {
    s.score.push_back(genuineness(probs, i));
    s.predicted.push_back(predicted_class(probs, i));
    s.weight.push_back(weights.empty() ? 1.0 : weights[i]);
    if (labels[i] < 0 || labels[i] > s.hn) {
      throw std::invalid_argument("the metrics oracle: a label outside the classes");
    }
    if (labels[i] != s.hn) {
      ++s.class_count[static_cast<std::size_t>(labels[i])];
      s.class_weight[static_cast<std::size_t>(labels[i])] += s.weight.back();
    }
  }
  for (std::size_t c = 0; c < s.genuine_classes; ++c) {
    if (s.class_count[c] > 0 && s.class_weight[c] > 0.0) {
      s.counted.push_back(static_cast<std::int32_t>(c));
    }
  }
  return s;
}

bool is_accepted(const Samples& s, std::size_t i, const Thresholds& thresholds) {
  return static_cast<double>(s.score[i]) >= thresholds.of(s.predicted[i]);
}

Point point_of(const Samples& s, const Thresholds& thresholds, const std::string& agg) {
  Point point;
  point.accepted_counts.assign(s.genuine_classes, 0);
  std::vector<double> recalled(s.genuine_classes, 0.0);
  std::int64_t negatives = 0;
  std::int64_t rejected = 0;
  std::int64_t genuine = 0;
  std::int64_t taken = 0;
  for (std::size_t i = 0; i < s.rows(); ++i) {
    const bool accepted = is_accepted(s, i, thresholds);
    if (accepted) {
      ++point.accepted_counts[static_cast<std::size_t>(s.predicted[i])];
    }
    if (s.labels[i] == s.hn) {
      ++negatives;
      rejected += accepted ? 0 : 1;
    } else {
      ++genuine;
      taken += accepted ? 1 : 0;
    }
    if (accepted && s.recalled_if_accepted(i)) {
      recalled[static_cast<std::size_t>(s.labels[i])] += s.weight[i];
    }
  }
  std::vector<double> recalls;
  for (const std::int32_t c : s.counted) {
    const auto at = static_cast<std::size_t>(c);
    recalls.push_back(recalled[at] / s.class_weight[at]);
    point.per_class_recall.push_back({c, recalls.back()});
  }
  point.recall = aggregate(recalls, agg);
  point.specificity =
      negatives > 0 ? static_cast<double>(rejected) / static_cast<double>(negatives) : kNaN;
  point.tpr = genuine > 0 ? static_cast<double>(taken) / static_cast<double>(genuine) : kNaN;
  return point;
}

// The aggregated recall when every sample scoring at least `cut` is accepted.
double aggregated_at(const Samples& s, float cut, const std::string& agg) {
  std::vector<double> recalled(s.genuine_classes, 0.0);
  for (std::size_t i = 0; i < s.rows(); ++i) {
    if (s.score[i] >= cut && s.recalled_if_accepted(i)) {
      recalled[static_cast<std::size_t>(s.labels[i])] += s.weight[i];
    }
  }
  std::vector<double> recalls;
  for (const std::int32_t c : s.counted) {
    const auto at = static_cast<std::size_t>(c);
    recalls.push_back(recalled[at] / s.class_weight[at]);
  }
  return aggregate(recalls, agg);
}

// The highest of the candidate scores at or above the floor whose recall
// meets the target - every candidate higher than the best so far is tried -
// and the threshold that realises it: halfway down to the next lower
// candidate, never below the floor. The floor itself when none meets the
// target.
template <class Recall>
std::pair<double, bool> choose(const std::vector<float>& candidates, double target, double floor,
                               Recall&& recall) {
  std::optional<float> best;
  for (const float cut : candidates) {
    if (static_cast<double>(cut) < floor || (best && cut <= *best)) {
      continue;
    }
    if (recall(cut) >= target) {
      best = cut;
    }
  }
  if (!best) {
    return {floor, false};
  }
  std::optional<float> lower;
  for (const float score : candidates) {
    if (score < *best && (!lower || score > *lower)) {
      lower = score;
    }
  }
  if (!lower) {
    return {static_cast<double>(*best), true};
  }
  const double halfway = (static_cast<double>(*best) + static_cast<double>(*lower)) / 2.0;
  return {std::max(floor, halfway), true};
}

// A curve's value at a rating of 1..5.
double curve_value(int rating, const std::string& curve) {
  const double t = static_cast<double>(rating - 1) / (kTopRating - 1);
  const auto colon = curve.find(':');
  const std::string name = curve.substr(0, colon);
  const std::string argument = colon == std::string::npos ? "" : curve.substr(colon + 1);
  const char* const end = argument.data() + argument.size();
  if (name == "linear" && argument.empty()) {
    return t;
  }
  if (name == "power") {
    double exponent = 0.0;
    const auto parsed = std::from_chars(argument.data(), end, exponent);
    if (parsed.ec == std::errc() && parsed.ptr == end && exponent > 0.0) {
      return std::pow(t, exponent);
    }
  }
  if (name == "step") {
    int from = 0;
    const auto parsed = std::from_chars(argument.data(), end, from);
    if (parsed.ec == std::errc() && parsed.ptr == end && from >= 2 && from <= kTopRating) {
      return rating >= from ? 1.0 : 0.0;
    }
  }
  throw std::invalid_argument("the metrics oracle knows no confidence curve '" + curve + "'");
}

}  // namespace

float genuineness(const Probs& probs, std::size_t row) {
  return 1.0F - probs.at(row, static_cast<std::size_t>(probs.hard_negative()));
}

std::int32_t predicted_class(const Probs& probs, std::size_t row) {
  std::int32_t best = 0;
  for (std::int32_t c = 1; c < probs.hard_negative(); ++c) {
    if (probs.at(row, static_cast<std::size_t>(c)) >
        probs.at(row, static_cast<std::size_t>(best))) {
      best = c;
    }
  }
  return best;
}

double aggregate(const std::vector<double>& recalls, const std::string& agg) {
  if (recalls.empty()) {
    return kNaN;
  }
  const auto n = static_cast<double>(recalls.size());
  if (agg == "macro") {
    double sum = 0.0;
    for (const double r : recalls) {
      sum += r;
    }
    return sum / n;
  }
  if (agg == "harmonic") {
    double inverses = 0.0;
    for (const double r : recalls) {
      if (r == 0.0) {
        return 0.0;
      }
      inverses += 1.0 / r;
    }
    return n / inverses;
  }
  if (agg == "min") {
    double low = recalls.front();
    for (const double r : recalls) {
      low = std::min(low, r);
    }
    return low;
  }
  throw std::invalid_argument("the metrics oracle knows no recall aggregate '" + agg + "'");
}

// ---- the labeller's confidence ------------------------------------------------------

double confidence_weight(int rating, double min_weight, const std::string& curve) {
  if (rating < 0 || rating > kTopRating || min_weight < 0.0 || min_weight > 1.0) {
    throw std::invalid_argument("the metrics oracle: a rating or weight out of range");
  }
  if (rating == 0) {
    return 1.0;
  }
  const double weight = min_weight + (1.0 - min_weight) * curve_value(rating, curve);
  return static_cast<double>(static_cast<float>(weight));
}

std::vector<double> confidence_weights(std::span<const std::uint8_t> confidence, Labels labels,
                                       std::int32_t hard_negative, double min_weight,
                                       const std::string& curve) {
  std::vector<double> weights(labels.size());
  for (std::size_t i = 0; i < labels.size(); ++i) {
    weights[i] = labels[i] == hard_negative
                     ? 1.0
                     : confidence_weight(confidence[i], min_weight, curve);
  }
  return weights;
}

// ---- a fixed operating point ----------------------------------------------------------

Point apply(const Probs& probs, Labels labels, const Thresholds& thresholds,
            const std::string& agg, Weights weights) {
  if (!thresholds.per_class.empty() && thresholds.per_class.size() + 1 != probs.classes) {
    throw std::invalid_argument("the metrics oracle: one threshold per genuine class");
  }
  return point_of(samples_of(probs, labels, weights), thresholds, agg);
}

std::vector<std::int32_t> final_prediction(const Probs& probs, const Thresholds& thresholds) {
  std::vector<std::int32_t> out(probs.rows());
  for (std::size_t i = 0; i < probs.rows(); ++i) {
    const std::int32_t predicted = predicted_class(probs, i);
    const bool accepted = static_cast<double>(genuineness(probs, i)) >= thresholds.of(predicted);
    out[i] = accepted ? predicted : probs.hard_negative();
  }
  return out;
}

std::vector<std::vector<std::int64_t>> confusion_matrix(Labels labels, Labels predicted,
                                                        std::size_t classes) {
  std::vector<std::vector<std::int64_t>> counts(classes, std::vector<std::int64_t>(classes, 0));
  for (std::size_t i = 0; i < labels.size(); ++i) {
    ++counts[static_cast<std::size_t>(labels[i])][static_cast<std::size_t>(predicted[i])];
  }
  return counts;
}

// ---- choosing the operating point -------------------------------------------------------

std::optional<Sweep> sweep(const Probs& probs, Labels labels, double target, const std::string& agg,
                           double floor, Weights weights) {
  const Samples s = samples_of(probs, labels, weights);
  if (s.counted.empty()) {
    return std::nullopt;
  }
  Sweep result;
  const auto [threshold, met] =
      choose(s.score, target, floor, [&](float cut) { return aggregated_at(s, cut, agg); });
  result.threshold = threshold;
  result.target_met = met;
  result.point = point_of(s, Thresholds{threshold, {}}, agg);
  result.max_recall = aggregated_at(s, -std::numeric_limits<float>::infinity(), agg);
  result.predicted_counts.assign(s.genuine_classes, 0);
  for (const std::int32_t c : s.predicted) {
    ++result.predicted_counts[static_cast<std::size_t>(c)];
  }
  return result;
}

std::optional<ClassSweep> class_sweep(const Probs& probs, Labels labels, double target,
                                      const std::string& agg, double floor, int min_count,
                                      Weights weights) {
  const std::optional<Sweep> global = sweep(probs, labels, target, agg, floor, weights);
  if (!global) {
    return std::nullopt;
  }
  const Samples s = samples_of(probs, labels, weights);
  ClassSweep result;
  result.threshold = global->threshold;
  result.max_recall = global->max_recall;
  result.predicted_counts = global->predicted_counts;

  std::vector<bool> met(s.genuine_classes, false);
  std::vector<bool> fallback(s.genuine_classes, false);
  for (std::size_t c = 0; c < s.genuine_classes; ++c) {
    const auto label = static_cast<std::int32_t>(c);
    // The samples predicted as c: their scores are the candidate cuts, and
    // only they can recall c.
    std::vector<std::size_t> part;
    std::vector<float> scores;
    for (std::size_t i = 0; i < s.rows(); ++i) {
      if (s.predicted[i] == label) {
        part.push_back(i);
        scores.push_back(s.score[i]);
      }
    }
    if (s.class_count[c] == 0 || !(s.class_weight[c] > 0.0) ||
        static_cast<std::int64_t>(part.size()) < min_count) {
      fallback[c] = true;
      result.class_thresholds.push_back(global->threshold);
      result.fallback_classes.push_back(label);
      continue;
    }
    const auto [threshold, ok] = choose(scores, target, floor, [&](float cut) {
      double recalled = 0.0;
      for (const std::size_t i : part) {
        recalled += s.labels[i] == label && s.score[i] >= cut ? s.weight[i] : 0.0;
      }
      return recalled / s.class_weight[c];
    });
    result.class_thresholds.push_back(threshold);
    met[c] = ok;
  }

  result.point = point_of(s, Thresholds{global->threshold, result.class_thresholds}, agg);
  result.target_met = true;
  for (const ClassRecall& entry : result.point.per_class_recall) {
    const auto c = static_cast<std::size_t>(entry.class_index);
    // A class on the global threshold is judged at the threshold it uses.
    const bool class_met = fallback[c] ? entry.recall >= target : static_cast<bool>(met[c]);
    result.target_met = result.target_met && class_met;
  }
  return result;
}

// ---- diagnostics -------------------------------------------------------------------------

std::optional<double> auroc(std::span<const float> scores, std::span<const std::uint8_t> positive) {
  std::int64_t positives = 0;
  std::int64_t negatives = 0;
  std::int64_t above = 0;  // pairs whose positive scores higher
  std::int64_t level = 0;  // pairs that score the same
  for (std::size_t p = 0; p < scores.size(); ++p) {
    if (positive[p] == 0) {
      ++negatives;
      continue;
    }
    ++positives;
    for (std::size_t n = 0; n < scores.size(); ++n) {
      if (positive[n] == 0) {
        above += scores[p] > scores[n] ? 1 : 0;
        level += scores[p] == scores[n] ? 1 : 0;
      }
    }
  }
  if (positives == 0 || negatives == 0) {
    return std::nullopt;
  }
  return static_cast<double>(2 * above + level) /
         (2.0 * static_cast<double>(positives) * static_cast<double>(negatives));
}

std::optional<double> genuine_auroc(const Probs& probs, Labels labels) {
  std::vector<float> scores(probs.rows());
  std::vector<std::uint8_t> genuine(probs.rows());
  for (std::size_t i = 0; i < probs.rows(); ++i) {
    scores[i] = genuineness(probs, i);
    genuine[i] = labels[i] != probs.hard_negative() ? 1 : 0;
  }
  return auroc(scores, genuine);
}

std::optional<double> class_auroc(const Probs& probs, Labels labels, std::int32_t class_index) {
  std::vector<float> scores(probs.rows());
  std::vector<std::uint8_t> positive(probs.rows());
  for (std::size_t i = 0; i < probs.rows(); ++i) {
    scores[i] = probs.at(i, static_cast<std::size_t>(class_index));
    positive[i] = labels[i] == class_index ? 1 : 0;
  }
  return auroc(scores, positive);
}

Calibration calibration(const Probs& probs, Labels labels, int n_bins) {
  Calibration result;
  for (int b = 0; b < n_bins; ++b) {
    const double lower = static_cast<double>(b) / n_bins;
    const double upper = static_cast<double>(b + 1) / n_bins;
    std::int64_t count = 0;
    std::int64_t genuine = 0;
    double sum = 0.0;
    for (std::size_t i = 0; i < probs.rows(); ++i) {
      const auto s = static_cast<double>(genuineness(probs, i));
      if ((b == 0 || s >= lower) && (b == n_bins - 1 || s < upper)) {
        ++count;
        genuine += labels[i] != probs.hard_negative() ? 1 : 0;
        sum += s;
      }
    }
    if (count == 0) {
      continue;
    }
    result.bins.push_back(b);
    result.counts.push_back(count);
    result.mean_pred.push_back(sum / static_cast<double>(count));
    result.frac_genuine.push_back(static_cast<double>(genuine) / static_cast<double>(count));
  }
  for (std::size_t j = 0; j < result.bins.size(); ++j) {
    result.ece += static_cast<double>(result.counts[j]) / static_cast<double>(probs.rows()) *
                  std::abs(result.frac_genuine[j] - result.mean_pred[j]);
  }
  return result;
}

std::vector<ConfidenceRow> recall_by_confidence(Labels labels, Labels final_predicted,
                                                std::span<const std::uint8_t> confidence,
                                                std::int32_t hard_negative) {
  std::vector<ConfidenceRow> rows;
  for (int rating = 0; rating <= kTopRating; ++rating) {
    ConfidenceRow row;
    row.rating = rating;
    for (std::size_t i = 0; i < labels.size(); ++i) {
      if (labels[i] != hard_negative && confidence[i] == rating) {
        ++row.n;
        row.recalled += final_predicted[i] == labels[i] ? 1 : 0;
      }
    }
    if (row.n > 0) {
      row.recall = static_cast<double>(row.recalled) / static_cast<double>(row.n);
      rows.push_back(row);
    }
  }
  return rows;
}

}  // namespace mic::kit::oracle
