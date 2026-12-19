#include "detect/detect.h"

#include "util/path.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <set>
#include <stdexcept>
#include <utility>

namespace mic::detect {

namespace {

using Json = nlohmann::json;

constexpr std::array<double, 4> kRecallTargets = {0.85, 0.90, 0.95, 0.98};

std::string lower_ascii(std::string_view text) {
  std::string out(text);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return out;
}

// The last component of a path written with either kind of slash.
std::string_view base_name(std::string_view path) {
  const std::size_t slash = path.find_last_of("/\\");
  return slash == std::string_view::npos ? path : path.substr(slash + 1);
}

// A file name without its last extension ("a.tar.gz" -> "a.tar"); a name
// that starts or ends with its only dot keeps it.
std::string_view stem_of(std::string_view name) {
  const std::size_t dot = name.rfind('.');
  return dot == std::string_view::npos || dot == 0 || dot + 1 == name.size()
             ? name
             : name.substr(0, dot);
}

// A JSON value as the text a person would write for it.
std::string as_text(const Json& value) {
  if (value.is_null()) {
    return {};
  }
  return value.is_string() ? value.get<std::string>() : value.dump();
}

double number_or_zero(const Json& object, const char* key) {
  const auto found = object.find(key);
  return found != object.end() && found->is_number() ? found->get<double>() : 0.0;
}

bool inside(double x, double y, std::int64_t left, std::int64_t top, std::int64_t width,
            std::int64_t height) {
  return static_cast<double>(left) <= x && x < static_cast<double>(left + width) &&
         static_cast<double>(top) <= y && y < static_cast<double>(top + height);
}

}  // namespace

// ---- windows --------------------------------------------------------------------

std::vector<std::int64_t> window_positions(std::int64_t size, std::int64_t window,
                                           std::int64_t stride) {
  if (size < 1 || window < 1 || stride < 1) {
    throw std::invalid_argument("image size, window size and stride must all be at least 1");
  }
  const std::int64_t last = std::max<std::int64_t>(size - window, 0);
  std::vector<std::int64_t> positions;
  for (std::int64_t at = 0; at <= last; at += stride) {
    positions.push_back(at);
  }
  if (positions.back() != last) {
    positions.push_back(last);
  }
  return positions;
}

Grid make_grid(std::int64_t image_width, std::int64_t image_height, std::int64_t window_width,
               std::int64_t window_height, std::int64_t stride_x, std::int64_t stride_y) {
  Grid grid;
  grid.window_width = std::min(window_width, image_width);
  grid.window_height = std::min(window_height, image_height);
  const std::vector<std::int64_t> columns =
      window_positions(image_width, grid.window_width, stride_x);
  const std::vector<std::int64_t> rows =
      window_positions(image_height, grid.window_height, stride_y);
  grid.x.reserve(rows.size() * columns.size());
  grid.y.reserve(rows.size() * columns.size());
  for (const std::int64_t top : rows) {
    for (const std::int64_t left : columns) {
      grid.x.push_back(left);
      grid.y.push_back(top);
    }
  }
  return grid;
}

// ---- detections --------------------------------------------------------------------

std::vector<Detection> detections(const Grid& grid, const metrics::Probabilities& probs,
                                  const metrics::Thresholds& thresholds) {
  if (probs.rows != grid.size()) {
    throw std::invalid_argument("one row of probabilities is needed per window");
  }
  std::vector<Detection> found;
  if (grid.size() == 0) {
    return found;
  }
  const std::vector<float> scores = metrics::genuineness_scores(probs);
  const std::vector<std::int32_t> decided = metrics::final_prediction(probs, thresholds);
  const std::int32_t hard_negative = probs.hard_negative();
  for (std::size_t i = 0; i < grid.size(); ++i) {
    if (decided[i] != hard_negative) {
      found.push_back(Detection{grid.x[i], grid.y[i], grid.window_width, grid.window_height,
                                decided[i], static_cast<double>(scores[i])});
    }
  }
  return found;
}

// ---- ground truth ------------------------------------------------------------------

GroundTruth GroundTruth::load(const std::string& path) {
  std::ifstream in(util::to_path(path), std::ios::binary);
  if (!in) {
    throw std::runtime_error(std::format("cannot read the ground-truth file {}", path));
  }
  Json document;
  try {
    document = Json::parse(in);
  } catch (const Json::exception& error) {
    throw std::runtime_error(
        std::format("{} is not a ground-truth JSON file: {}", path, error.what()));
  }

  GroundTruth truth;
  const auto images = document.find("images");
  if (!document.is_object() || images == document.end() || !images->is_array()) {
    return truth;
  }
  for (const Json& entry : *images) {
    if (!entry.is_object()) {
      continue;
    }
    GtImage image;
    image.original_width = number_or_zero(entry, "original_width");
    image.original_height = number_or_zero(entry, "original_height");
    if (const auto labels = entry.find("labels"); labels != entry.end() && labels->is_array()) {
      for (const Json& label : *labels) {
        if (!label.is_object()) {
          continue;
        }
        GtLabel point;
        if (const auto id = label.find("id"); id != label.end()) {
          point.id = as_text(*id);
        }
        if (const auto name = label.find("class_name"); name != label.end()) {
          point.class_name = as_text(*name);
        }
        if (const auto x = label.find("pixel_x"); x != label.end() && x->is_number()) {
          point.x = x->get<double>();
        }
        if (const auto y = label.find("pixel_y"); y != label.end() && y->is_number()) {
          point.y = y->get<double>();
        }
        image.labels.push_back(std::move(point));
      }
    }

    // Keys this image answers to. The first image to claim a key keeps it.
    std::set<std::string> keys;
    if (const auto name = entry.find("name");
        name != entry.end() && !as_text(*name).empty()) {
      keys.insert(lower_ascii(as_text(*name)));
    }
    if (const auto file = entry.find("path");
        file != entry.end() && !as_text(*file).empty()) {
      const std::string text = as_text(*file);
      const std::string_view base = base_name(text);
      keys.insert(lower_ascii(base));
      keys.insert(lower_ascii(stem_of(base)));
    }
    const std::size_t index = truth.images_.size();
    truth.images_.push_back(std::move(image));
    for (const std::string& key : keys) {
      truth.lookup_.try_emplace(key, index);
    }
  }
  return truth;
}

const GtImage* GroundTruth::find(std::string_view file_name) const {
  const std::string name = lower_ascii(file_name);
  auto found = lookup_.find(name);
  if (found == lookup_.end()) {
    found = lookup_.find(stem_of(name));
  }
  return found == lookup_.end() ? nullptr : &images_[found->second];
}

GtScore score_ground_truth(const GtImage& image, std::int64_t image_width,
                           std::int64_t image_height, std::span<const Detection> found,
                           const std::vector<std::string>& classes) {
  if (classes.empty()) {
    throw std::invalid_argument("the class list is empty");
  }
  const std::span<const std::string> genuine(classes.data(), classes.size() - 1);
  const auto name_of = [&](const Detection& detection) -> const std::string& {
    return classes[static_cast<std::size_t>(detection.class_index)];
  };

  GtScore score;
  std::set<std::string> unknown;
  for (const GtLabel& label : image.labels) {
    if (!label.x || !label.y) {
      continue;
    }
    double x = *label.x;
    double y = *label.y;
    if (x > 1.5 || y > 1.5) {  // exported in pixels of the original image
      x /= image.original_width != 0.0 ? image.original_width
                                       : static_cast<double>(image_width);
      y /= image.original_height != 0.0 ? image.original_height
                                        : static_cast<double>(image_height);
    }
    GtPoint point;
    point.id = label.id;
    point.class_name = label.class_name;
    point.x = x * static_cast<double>(image_width);
    point.y = y * static_cast<double>(image_height);
    point.known = std::find(genuine.begin(), genuine.end(), label.class_name) != genuine.end();
    for (const Detection& detection : found) {
      if (name_of(detection) == point.class_name &&
          inside(point.x, point.y, detection.x, detection.y, detection.w, detection.h)) {
        point.hit = true;
        point.score = std::max(point.score.value_or(0.0), detection.score);
      }
    }
    if (point.known) {
      ++score.scored;
      score.hit += point.hit ? 1 : 0;
    } else {
      unknown.insert(point.class_name);
    }
    score.points.push_back(std::move(point));
  }

  for (const Detection& detection : found) {
    const bool on_point =
        std::any_of(score.points.begin(), score.points.end(), [&](const GtPoint& point) {
          return point.class_name == name_of(detection) &&
                 inside(point.x, point.y, detection.x, detection.y, detection.w, detection.h);
        });
    score.fp_windows += on_point ? 0 : 1;
  }
  score.unknown_classes.assign(unknown.begin(), unknown.end());
  return score;
}

// ---- across images -------------------------------------------------------------------

std::optional<Analytics> analyse(std::span<const ImageWindows> images,
                                 const std::vector<std::string>& classes,
                                 const metrics::Thresholds& thresholds) {
  if (classes.size() < 2) {
    throw std::invalid_argument("at least one genuine class and hard_negative are needed");
  }
  const std::size_t genuine = classes.size() - 1;
  const auto hard_negative = static_cast<std::int32_t>(genuine);

  // One entry per window of every image with ground truth.
  struct Row {
    float score = 0.0F;
    std::int32_t predicted = 0;
    bool accepted = false;
    bool on_point = false;
  };
  std::vector<Row> rows;
  std::vector<std::uint8_t> covers;       // rows x genuine: the window lies on a point of the class
  std::vector<float> class_probability;   // rows x genuine

  Analytics out;
  for (const ImageWindows& image : images) {
    if (image.grid == nullptr || image.gt == nullptr) {
      throw std::invalid_argument("every image analysed needs its windows and its ground truth");
    }
    out.fp_counts.push_back(image.gt->fp_windows);
    const Grid& grid = *image.grid;
    if (grid.size() == 0) {
      continue;
    }
    if (image.probs.rows != grid.size() || image.probs.classes != classes.size()) {
      throw std::invalid_argument("one row of probabilities is needed per window");
    }
    const std::vector<float> scores = metrics::genuineness_scores(image.probs);
    const std::vector<std::int32_t> predicted = metrics::genuine_argmax(image.probs);
    const std::vector<std::int32_t> decided = metrics::final_prediction(image.probs, thresholds);

    // The known points, with the index of their class.
    std::vector<std::pair<const GtPoint*, std::size_t>> points;
    for (const GtPoint& point : image.gt->points) {
      if (point.known) {
        const auto at = std::find(classes.begin(), classes.end() - 1, point.class_name);
        points.emplace_back(&point, static_cast<std::size_t>(at - classes.begin()));
      }
    }
    for (std::size_t i = 0; i < grid.size(); ++i) {
      Row row;
      row.score = scores[i];
      row.predicted = predicted[i];
      row.accepted = decided[i] != hard_negative;
      const std::size_t base = covers.size();
      covers.resize(base + genuine, 0);
      for (const auto& [point, class_index] : points) {
        if (inside(point->x, point->y, grid.x[i], grid.y[i], grid.window_width,
                   grid.window_height)) {
          covers[base + class_index] = 1;
          row.on_point = true;
        }
      }
      const std::span<const float> probabilities = image.probs.row(i);
      class_probability.insert(class_probability.end(), probabilities.begin(),
                               probabilities.begin() + static_cast<std::ptrdiff_t>(genuine));
      rows.push_back(row);
    }
  }
  if (rows.empty()) {
    return std::nullopt;
  }
  const auto covered = [&](std::size_t row, std::size_t class_index) {
    return covers[row * genuine + class_index] != 0;
  };

  double sum = 0.0;
  for (const std::int64_t count : out.fp_counts) {
    sum += static_cast<double>(count);
  }
  out.fp_mean = sum / static_cast<double>(out.fp_counts.size());
  double squares = 0.0;
  for (const std::int64_t count : out.fp_counts) {
    const double off = static_cast<double>(count) - out.fp_mean;
    squares += off * off;
  }
  out.fp_std = std::sqrt(squares / static_cast<double>(out.fp_counts.size()));
  out.windows = static_cast<std::int64_t>(rows.size());

  // Specificity at fixed recalls: positive = on any known point, score = the
  // genuineness score the thresholds act on.
  std::vector<float> positive;
  std::vector<float> negative;
  for (const Row& row : rows) {
    (row.on_point ? positive : negative).push_back(row.score);
  }
  out.on_point = static_cast<std::int64_t>(positive.size());
  if (!positive.empty() && !negative.empty()) {
    std::sort(positive.begin(), positive.end(), std::greater<>());
    const double count = static_cast<double>(positive.size());
    for (const double target : kRecallTargets) {
      const double wanted = std::ceil(target * count) - 1.0;
      const auto k = static_cast<std::size_t>(std::clamp(wanted, 0.0, count - 1.0));
      const float threshold = positive[k];
      const auto kept = std::count_if(positive.begin(), positive.end(),
                                      [&](float score) { return score >= threshold; });
      const auto rejected = std::count_if(negative.begin(), negative.end(),
                                          [&](float score) { return score < threshold; });
      out.spec_at_recall.push_back(
          SpecAtRecall{target, static_cast<double>(threshold),
                       static_cast<double>(kept) / count,
                       static_cast<double>(rejected) / static_cast<double>(negative.size())});
    }
  }

  // Window-level confusion at the stored thresholds and at each of the above.
  const std::size_t side = genuine + 1;
  const auto confusion_at = [&](const metrics::Thresholds& at) {
    std::vector<std::int64_t> counts(side * side, 0);
    for (std::size_t r = 0; r < rows.size(); ++r) {
      const Row& row = rows[r];
      const bool accepted = static_cast<double>(row.score) >= at.of(row.predicted);
      const std::size_t column = accepted ? static_cast<std::size_t>(row.predicted) : genuine;
      if (row.on_point) {
        for (std::size_t c = 0; c < genuine; ++c) {
          counts[c * side + column] += covered(r, c) ? 1 : 0;
        }
      } else {
        ++counts[genuine * side + column];
      }
    }
    return counts;
  };
  out.confusions.push_back(WindowConfusion{
      thresholds.per_class.empty() ? std::format("stored threshold {:.3f}", thresholds.global)
                                   : std::string("stored thresholds (per-class)"),
      confusion_at(thresholds)});
  for (const SpecAtRecall& row : out.spec_at_recall) {
    metrics::Thresholds at;
    at.global = row.threshold;
    out.confusions.push_back(WindowConfusion{
        std::format("{:.0f}% recall (t={:.3f})", row.target * 100.0, row.threshold),
        confusion_at(at)});
  }

  // Per class.
  for (std::size_t c = 0; c < genuine; ++c) {
    ClassSummary summary;
    summary.name = classes[c];
    for (const ImageWindows& image : images) {
      for (const GtPoint& point : image.gt->points) {
        if (point.known && point.class_name == summary.name) {
          ++summary.points;
          summary.hit += point.hit ? 1 : 0;
        }
      }
    }
    std::vector<float> scores(rows.size());
    std::vector<std::uint8_t> on_class(rows.size());
    std::size_t positives = 0;
    for (std::size_t r = 0; r < rows.size(); ++r) {
      const Row& row = rows[r];
      const bool here = covered(r, c);
      scores[r] = class_probability[r * genuine + c];
      on_class[r] = here ? 1 : 0;
      positives += here ? 1U : 0U;
      summary.classified += row.predicted == static_cast<std::int32_t>(c) ? 1 : 0;
      // accepted as a class none of the window's points belong to
      summary.confused += here && row.accepted &&
                                  !covered(r, static_cast<std::size_t>(row.predicted))
                              ? 1
                              : 0;
      summary.rejected += here && !row.accepted ? 1 : 0;
    }
    if (positives != 0 && positives != rows.size()) {
      summary.auc = metrics::auroc(scores, on_class);
    }
    out.per_class.push_back(std::move(summary));
  }
  return out;
}

}  // namespace mic::detect
