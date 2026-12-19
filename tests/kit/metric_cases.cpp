// The metrics cases: softmax outputs and labels - random, with heavy ties,
// weighted by the labeller's confidence, with populations missing - and what
// the oracle (kit/oracle_metrics.h) answers for each.
//
//   metrics_cases.h5   a group per case, case_NNN_<name>, holding
//     probs (N, K) float32, labels (N) int32, confidence (N) uint8 when rated
//     weights (N) float64             the confidence weights, when weighted
//     class_thresholds (K-1) float64  the per-class operating point applied
//     final, final_per_class (N) int32  the final predictions at the global
//                                     and at the per-class operating point
//     spec      attribute, JSON: target, agg, floor, min_count, weighting
//               (null or {min, curve})
//     expected  attribute, JSON: sweep (or sweep_error), class_sweep (or
//               class_sweep_error), apply_threshold, apply, apply_per_class,
//               confusion, calibration, auroc, class_auroc and, when rated,
//               recall_by_confidence. NaN is written as null, a missing ROC
//               area as null.
#include "kit/h5w.h"
#include "kit/kit.h"
#include "kit/oracle_metrics.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mic::kit {

namespace {

namespace om = oracle;

// Probabilities and labels.
struct Data {
  std::vector<float> probs;
  std::vector<std::int32_t> labels;
  std::size_t classes = 0;
};

struct Shape {
  double sharp = 6.0;  // how far a sample's own class stands out
  double p_hn = 0.4;   // the chance of a hard negative
  // Rounds every probability to a multiple of 1/quantize, which makes many
  // scores equal - the ties are the delicate part of a sweep. 0: no rounding.
  int quantize = 0;
  std::vector<std::int32_t> present = {};  // the genuine labels drawn; empty: all
};

// Softmax outputs with some signal for the true class: normal logits, the
// true class's raised by up to `sharp`.
Data synth(Random& rng, std::size_t n, std::size_t k, const Shape& shape = {}) {
  const auto hn = static_cast<std::int32_t>(k) - 1;
  std::vector<std::int32_t> genuine = shape.present;
  if (genuine.empty()) {
    for (std::int32_t c = 0; c < hn; ++c) {
      genuine.push_back(c);
    }
  }
  Data data;
  data.classes = k;
  for (std::size_t i = 0; i < n; ++i) {
    std::int32_t label = genuine[rng.below(genuine.size())];
    label = rng.chance(shape.p_hn) ? hn : label;
    data.labels.push_back(label);
    std::vector<double> logits(k);
    double top = -1e300;
    for (std::size_t c = 0; c < k; ++c) {
      logits[c] = rng.normal() + (static_cast<std::int32_t>(c) == label
                                      ? shape.sharp * rng.uniform()
                                      : 0.0);
      top = std::max(top, logits[c]);
    }
    double total = 0.0;
    for (double& logit : logits) {
      logit = std::exp(logit - top);
      total += logit;
    }
    for (const double e : logits) {
      auto p = static_cast<float>(e / total);
      if (shape.quantize > 0) {
        p = std::nearbyint(p * static_cast<float>(shape.quantize)) /
            static_cast<float>(shape.quantize);
      }
      data.probs.push_back(p);
    }
  }
  return data;
}

// A rating 0..5 for every genuine sample (hard negatives are unrated); the
// labeller rates `low_class`, when given, 1 or 2 only.
std::vector<std::uint8_t> ratings(Random& rng, const Data& data,
                                  std::optional<std::int32_t> low_class = std::nullopt) {
  const auto hn = static_cast<std::int32_t>(data.classes) - 1;
  std::vector<std::uint8_t> confidence;
  for (const std::int32_t label : data.labels) {
    const auto rating = label == hn               ? 0
                        : low_class == label      ? 1 + rng.below(2)
                                                  : rng.below(6);
    confidence.push_back(static_cast<std::uint8_t>(rating));
  }
  return confidence;
}

struct Weighting {
  double min = 0.0;
  std::string curve;
};

struct Spec {
  double target = 0.8;
  std::string agg = "macro";
  double floor = 0.0;
  int min_count = 20;
  std::optional<Weighting> weighting = std::nullopt;
};

struct Case {
  std::string name;
  Data data;
  Spec spec;
  std::optional<std::vector<std::uint8_t>> confidence;
};

std::vector<Case> make_cases(Random& rng) {
  std::vector<Case> cases;
  const auto add = [&cases](std::string name, Data data, Spec spec = {},
                            std::optional<std::vector<std::uint8_t>> confidence = std::nullopt) {
    cases.push_back({std::move(name), std::move(data), std::move(spec), std::move(confidence)});
  };

  for (const char* agg : {"macro", "harmonic", "min"}) {
    for (const double target : {0.5, 0.8, 0.95}) {
      add(std::format("random_{}_{}", agg, target), synth(rng, 600, 6),
          {.target = target, .agg = agg});
    }
  }
  add("large_12_classes", synth(rng, 3000, 12, {.sharp = 10.0}),
      {.target = 0.8, .agg = "harmonic", .min_count = 40});
  add("one_genuine_class", synth(rng, 400, 2), {.target = 0.7, .min_count = 5});
  const Data weak = synth(rng, 500, 5, {.sharp = 1.0});
  add("target_unreachable", weak, {.target = 1.01});
  add("target_one", weak, {.target = 1.0, .agg = "min"});
  add("target_zero", weak, {.target = 0.0});
  for (const double floor : {0.25, 0.5, 0.9}) {
    add(std::format("floor_{}", floor), synth(rng, 500, 5),
        {.target = 0.75, .agg = "harmonic", .floor = floor, .min_count = 10});
  }
  add("floor_above_every_score", synth(rng, 300, 4),
      {.target = 0.5, .floor = 1.5, .min_count = 5});

  // Heavy ties: probabilities on a coarse grid, floors and cuts on its values.
  struct Grid {
    int quantum;
    double floor;
  };
  for (const Grid grid : {Grid{8, 0.0}, Grid{8, 0.5}, Grid{16, 0.25}, Grid{4, 0.75},
                          Grid{2, 0.0}}) {
    for (const char* agg : {"macro", "harmonic"}) {
      add(std::format("ties_{}_{}_{}", grid.quantum, grid.floor, agg),
          synth(rng, 500, 5, {.quantize = grid.quantum}),
          {.target = 0.6, .agg = agg, .floor = grid.floor, .min_count = 10});
    }
  }
  Data equal = synth(rng, 200, 4);
  std::fill(equal.probs.begin(), equal.probs.end(), 0.25F);
  add("every_score_equal", equal, {.target = 0.3, .min_count = 5});
  // The best cut lies above the floor, the next lower score below it: the
  // threshold halfway between them would cross the floor, so it is the floor.
  add("floor_between_two_cuts",
      {{0.7F, 0.1F, 0.2F, 0.1F, 0.5F, 0.4F, 0.5F, 0.1F, 0.4F, 0.3F, 0.1F, 0.6F, 0.1F, 0.3F, 0.6F},
       {0, 1, 0, 2, 1},
       3},
      {.target = 0.5, .floor = 0.55, .min_count = 1});

  // Populations missing.
  add("no_hard_negatives", synth(rng, 300, 5, {.p_hn = 0.0}));
  add("only_hard_negatives", synth(rng, 300, 5, {.p_hn = 1.1}));
  add("classes_absent", synth(rng, 400, 6, {.present = {0, 3}}),
      {.agg = "harmonic", .min_count = 5});
  add("one_genuine_sample", synth(rng, 1, 3, {.p_hn = 0.0}), {.min_count = 1});
  add("one_hard_negative", synth(rng, 1, 3, {.p_hn = 1.1}));
  add("classes_never_predicted", synth(rng, 40, 9, {.sharp = 0.2}),
      {.target = 0.4, .min_count = 3});
  // Class 2 is never predicted for its own samples: its recall is 0 at
  // every threshold, so neither harmonic nor min can meet any target.
  for (const char* agg : {"harmonic", "min"}) {
    Data wrong = synth(rng, 400, 5);
    for (std::size_t i = 0; i < wrong.labels.size(); ++i) {
      if (wrong.labels[i] == 2) {
        wrong.probs[i * 5] += wrong.probs[i * 5 + 2];
        wrong.probs[i * 5 + 2] = 0.0F;
      }
    }
    add(std::format("a_class_never_right_{}", agg), wrong,
        {.target = 0.5, .agg = agg, .min_count = 10});
  }
  for (const int min_count : {1, 1000}) {
    add(std::format("min_count_{}", min_count), synth(rng, 500, 5),
        {.target = 0.85, .agg = "min", .min_count = min_count});
  }

  // Recall weighted by the labeller's confidence.
  for (const Weighting& weighting :
       {Weighting{0.25, "linear"}, Weighting{0.3, "power:2"}, Weighting{0.0, "power:0.5"},
        Weighting{0.0, "step:3"}, Weighting{0.1, "step:5"}, Weighting{1.0, "linear"}}) {
    for (const char* agg : {"macro", "harmonic"}) {
      Data data = synth(rng, 700, 6);
      std::vector<std::uint8_t> confidence = ratings(rng, data);
      add(std::format("weighted_{}_{}_{}", weighting.curve, weighting.min, agg),
          std::move(data), {.agg = agg, .min_count = 10, .weighting = weighting},
          std::move(confidence));
    }
  }
  {
    Data data = synth(rng, 600, 5);
    std::vector<std::uint8_t> confidence = ratings(rng, data, 1);
    add("a_class_without_weight", std::move(data),
        {.min_count = 10, .weighting = Weighting{0.0, "step:3"}}, std::move(confidence));
  }
  {
    Data data = synth(rng, 500, 5, {.quantize = 8});
    std::vector<std::uint8_t> confidence = ratings(rng, data);
    add("weighted_ties", std::move(data),
        {.target = 0.6, .min_count = 10, .weighting = Weighting{0.25, "linear"}},
        std::move(confidence));
  }
  {
    Data data = synth(rng, 500, 5);
    std::vector<std::uint8_t> confidence = ratings(rng, data);
    add("rated_unweighted", std::move(data), {}, std::move(confidence));
  }
  return cases;
}

// ---- the answers as JSON --------------------------------------------------------------

Json number(double value) { return std::isfinite(value) ? Json(value) : Json(nullptr); }

Json number(const std::optional<double>& value) {
  return value ? number(*value) : Json(nullptr);
}

Json recalls_json(const std::vector<om::ClassRecall>& recalls) {
  Json out = Json::object();
  for (const om::ClassRecall& entry : recalls) {
    out[std::to_string(entry.class_index)] = number(entry.recall);
  }
  return out;
}

template <class T>
Json by_class(const std::vector<T>& values) {
  Json out = Json::object();
  for (std::size_t c = 0; c < values.size(); ++c) {
    out[std::to_string(c)] = values[c];
  }
  return out;
}

Json point_json(const om::Point& point, bool weighted) {
  return {{"recall", number(point.recall)},
          {"per_class_recall", recalls_json(point.per_class_recall)},
          {"specificity", number(point.specificity)},
          {"tpr", number(point.tpr)},
          {"accepted_counts", by_class(point.accepted_counts)},
          {"recall_weighted", weighted}};
}

Json sweep_json(const om::Sweep& sweep, const Spec& spec) {
  return {{"threshold", sweep.threshold},
          {"target_met", sweep.target_met},
          {"recall", number(sweep.point.recall)},
          {"per_class_recall", recalls_json(sweep.point.per_class_recall)},
          {"specificity", number(sweep.point.specificity)},
          {"max_recall", number(sweep.max_recall)},
          {"predicted_counts", by_class(sweep.predicted_counts)},
          {"accepted_counts", by_class(sweep.point.accepted_counts)},
          {"min_threshold", spec.floor},
          {"recall_weighted", spec.weighting.has_value()}};
}

Json class_sweep_json(const om::ClassSweep& sweep, const Spec& spec) {
  return {{"threshold", sweep.threshold},
          {"class_thresholds", by_class(sweep.class_thresholds)},
          {"target_met", sweep.target_met},
          {"recall", number(sweep.point.recall)},
          {"per_class_recall", recalls_json(sweep.point.per_class_recall)},
          {"specificity", number(sweep.point.specificity)},
          {"tpr", number(sweep.point.tpr)},
          {"max_recall", number(sweep.max_recall)},
          {"predicted_counts", by_class(sweep.predicted_counts)},
          {"accepted_counts", by_class(sweep.point.accepted_counts)},
          {"fallback_classes", sweep.fallback_classes},
          {"min_threshold", spec.floor},
          {"recall_weighted", spec.weighting.has_value()}};
}

Json spec_json(const Spec& spec) {
  return {{"target", spec.target},
          {"agg", spec.agg},
          {"floor", spec.floor},
          {"min_count", spec.min_count},
          {"weighting", spec.weighting ? Json{{"min", spec.weighting->min},
                                              {"curve", spec.weighting->curve}}
                                       : Json(nullptr)}};
}

void write_case(hid_t file, const std::string& group_name, const Case& c) {
  const Data& data = c.data;
  const Spec& spec = c.spec;
  const om::Probs probs{data.probs, data.classes};
  const std::size_t genuine_classes = data.classes - 1;
  const std::int32_t hn = probs.hard_negative();
  const bool weighted = spec.weighting.has_value();
  std::vector<double> weights;
  if (weighted) {
    weights = om::confidence_weights(*c.confidence, data.labels, hn, spec.weighting->min,
                                     spec.weighting->curve);
  }

  Json expected = Json::object();
  // A sweep refused leaves 0.5, and thresholds rising with the class, to be
  // applied.
  const char* const refused = "no genuine sample carries weight";
  om::Thresholds global{0.5, {}};
  om::Thresholds per_class{0.5, {}};
  for (std::size_t k = 0; k < genuine_classes; ++k) {
    per_class.per_class.push_back(
        0.2 + 0.6 * static_cast<double>(k) /
                  static_cast<double>(std::max<std::size_t>(1, genuine_classes - 1)));
  }
  if (const auto sweep = om::sweep(probs, data.labels, spec.target, spec.agg, spec.floor,
                                   weights)) {
    expected["sweep"] = sweep_json(*sweep, spec);
    global.global = sweep->threshold;
  } else {
    expected["sweep_error"] = refused;
  }
  if (const auto sweep = om::class_sweep(probs, data.labels, spec.target, spec.agg, spec.floor,
                                         spec.min_count, weights)) {
    expected["class_sweep"] = class_sweep_json(*sweep, spec);
    per_class.per_class = sweep->class_thresholds;
  } else {
    expected["class_sweep_error"] = refused;
  }
  per_class.global = global.global;

  expected["apply_threshold"] = global.global;
  expected["apply"] = point_json(om::apply(probs, data.labels, global, spec.agg, weights),
                                 weighted);
  expected["apply_per_class"] =
      point_json(om::apply(probs, data.labels, per_class, spec.agg, weights), weighted);
  const std::vector<std::int32_t> final = om::final_prediction(probs, global);
  const std::vector<std::int32_t> final_per_class = om::final_prediction(probs, per_class);
  expected["confusion"] = om::confusion_matrix(data.labels, final, data.classes);

  const om::Calibration calibration = om::calibration(probs, data.labels);
  expected["calibration"] = {{"bins", calibration.bins},
                             {"mean_pred", calibration.mean_pred},
                             {"frac_genuine", calibration.frac_genuine},
                             {"counts", calibration.counts},
                             {"ece", number(calibration.ece)},
                             {"n_bins", 10}};
  expected["auroc"] = number(om::genuine_auroc(probs, data.labels));
  Json class_auroc = Json::array();
  for (std::size_t k = 0; k < data.classes; ++k) {
    class_auroc.push_back(
        number(om::class_auroc(probs, data.labels, static_cast<std::int32_t>(k))));
  }
  expected["class_auroc"] = class_auroc;
  if (c.confidence) {
    Json rows = Json::array();
    for (const om::ConfidenceRow& row :
         om::recall_by_confidence(data.labels, final, *c.confidence, hn)) {
      rows.push_back({{"rating", row.rating},
                      {"n", row.n},
                      {"recalled", row.recalled},
                      {"recall", row.recall}});
    }
    expected["recall_by_confidence"] = rows;
  }

  const h5w::Group group = h5w::group(file, group_name);
  const auto rows = static_cast<hsize_t>(data.labels.size());
  h5w::numbers(group.get(), "probs", data.probs, {rows, static_cast<hsize_t>(data.classes)});
  h5w::numbers(group.get(), "labels", data.labels);
  if (c.confidence) {
    h5w::numbers(group.get(), "confidence", *c.confidence);
  }
  if (weighted) {
    h5w::numbers(group.get(), "weights", weights);
  }
  h5w::numbers(group.get(), "class_thresholds", per_class.per_class);
  h5w::numbers(group.get(), "final", final);
  h5w::numbers(group.get(), "final_per_class", final_per_class);
  h5w::attr_text(group.get(), "spec", spec_json(spec).dump());
  h5w::attr_text(group.get(), "expected", expected.dump());
}

}  // namespace

std::string write_metric_fixtures(const fs::path& out, std::uint64_t seed) {
  Random rng(seed);
  const std::vector<Case> cases = make_cases(rng);
  const h5w::File file = h5w::create(to_utf8(out / "metrics_cases.h5"));
  for (std::size_t i = 0; i < cases.size(); ++i) {
    write_case(file.get(), std::format("case_{:03}_{}", i, cases[i].name), cases[i]);
  }
  return std::format("{} cases of the metrics in metrics_cases.h5", cases.size());
}

}  // namespace mic::kit
