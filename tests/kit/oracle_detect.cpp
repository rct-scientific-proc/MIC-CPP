#include "kit/oracle_detect.h"

#include <cmath>
#include <format>
#include <stdexcept>

namespace mic::kit::oracle_detect {

namespace {

std::string lower_ascii(const std::string& text) {
  std::string out = text;
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  return out;
}

// A file name without its last extension; a name whose only dot is its first
// or its last character keeps it.
std::string stem_of(const std::string& name) {
  std::size_t dot = std::string::npos;
  for (std::size_t i = 0; i < name.size(); ++i) {
    if (name[i] == '.') {
      dot = i;
    }
  }
  if (dot == std::string::npos || dot == 0 || dot + 1 == name.size()) {
    return name;
  }
  return name.substr(0, dot);
}

// What follows the last slash of either kind.
std::string last_part(const std::string& path) {
  std::string part;
  for (const char c : path) {
    if (c == '/' || c == '\\') {
      part.clear();
    } else {
      part += c;
    }
  }
  return part;
}

// A string member of an object, or "" when it is missing or not a string.
std::string text_of(const Json& object, const char* key) {
  const auto found = object.find(key);
  return found != object.end() && found->is_string() ? found->get<std::string>() : std::string();
}

// The names an entry of the export answers to, in lower case.
std::vector<std::string> names_of(const Json& entry) {
  std::vector<std::string> names;
  if (const std::string name = text_of(entry, "name"); !name.empty()) {
    names.push_back(lower_ascii(name));
  }
  if (const std::string path = text_of(entry, "path"); !path.empty()) {
    const std::string part = last_part(path);
    names.push_back(lower_ascii(part));
    names.push_back(lower_ascii(stem_of(part)));
  }
  return names;
}

const Json* first_answering(const Json& images, const std::string& wanted) {
  for (const Json& entry : images) {
    if (!entry.is_object()) {
      continue;
    }
    for (const std::string& name : names_of(entry)) {
      if (name == wanted) {
        return &entry;
      }
    }
  }
  return nullptr;
}

// The export's size of the original image along one axis, or the image's own.
double original_size(const Json& entry, const char* key, std::int64_t own) {
  const auto found = entry.find(key);
  if (found != entry.end() && found->is_number() && found->get<double>() != 0.0) {
    return found->get<double>();
  }
  return static_cast<double>(own);
}

bool inside(double px, double py, std::int64_t left, std::int64_t top, std::int64_t width,
            std::int64_t height) {
  return static_cast<double>(left) <= px && px < static_cast<double>(left + width) &&
         static_cast<double>(top) <= py && py < static_cast<double>(top + height);
}

std::size_t class_position(const std::vector<std::string>& classes, const std::string& name) {
  for (std::size_t c = 0; c + 1 < classes.size(); ++c) {
    if (classes[c] == name) {
      return c;
    }
  }
  return classes.size();
}

}  // namespace

// ---- windows ------------------------------------------------------------------------

std::vector<std::int64_t> window_offsets(std::int64_t size, std::int64_t window,
                                         std::int64_t stride) {
  if (size < 1 || window < 1 || stride < 1) {
    throw std::invalid_argument("window_offsets: size, window and stride must be at least 1");
  }
  const std::int64_t last = size > window ? size - window : 0;
  std::vector<std::int64_t> offsets;
  for (std::int64_t at = 0; at <= last; ++at) {
    if (at % stride == 0 || at == last) {
      offsets.push_back(at);
    }
  }
  return offsets;
}

bool Windows::holds(std::size_t i, double px, double py) const {
  return inside(px, py, x(i), y(i), width, height);
}

Windows windows_of(std::int64_t image_width, std::int64_t image_height,
                   std::int64_t window_width, std::int64_t window_height, std::int64_t stride_x,
                   std::int64_t stride_y) {
  Windows windows;
  windows.width = window_width < image_width ? window_width : image_width;
  windows.height = window_height < image_height ? window_height : image_height;
  windows.xs = window_offsets(image_width, windows.width, stride_x);
  windows.ys = window_offsets(image_height, windows.height, stride_y);
  return windows;
}

// ---- the decision on one window -----------------------------------------------------

double Thresholds::of(std::int32_t genuine_class) const {
  return per_class.empty() ? global : per_class.at(static_cast<std::size_t>(genuine_class));
}

float genuineness(std::span<const float> row) { return 1.0F - row[row.size() - 1]; }

std::int32_t predicted_class(std::span<const float> row) {
  const std::size_t genuine = row.size() - 1;
  // The class no earlier class equals or beats and no later class beats.
  for (std::size_t c = 0; c < genuine; ++c) {
    bool first_best = true;
    for (std::size_t other = 0; other < genuine; ++other) {
      if (other < c ? row[other] >= row[c] : row[other] > row[c]) {
        first_best = false;
      }
    }
    if (first_best) {
      return static_cast<std::int32_t>(c);
    }
  }
  throw std::invalid_argument("predicted_class: a row without a largest genuine probability");
}

bool accepted(std::span<const float> row, const Thresholds& thresholds) {
  return static_cast<double>(genuineness(row)) >= thresholds.of(predicted_class(row));
}

std::vector<Found> detections(const Windows& windows, std::span<const float> probs,
                              std::size_t classes, const Thresholds& thresholds) {
  if (probs.size() != windows.count() * classes) {
    throw std::invalid_argument("detections: one row of probabilities is needed per window");
  }
  std::vector<Found> found;
  for (std::size_t i = 0; i < windows.count(); ++i) {
    const std::span<const float> row = probs.subspan(i * classes, classes);
    if (accepted(row, thresholds)) {
      found.push_back(Found{windows.x(i), windows.y(i), windows.width, windows.height,
                            predicted_class(row), static_cast<double>(genuineness(row))});
    }
  }
  return found;
}

// ---- ground truth ------------------------------------------------------------------

const Json* ground_truth_entry(const Json& document, const std::string& file_name) {
  if (!document.is_object() || !document.contains("images") ||
      !document.at("images").is_array()) {
    return nullptr;
  }
  const Json& images = document.at("images");
  const Json* entry = first_answering(images, lower_ascii(file_name));
  return entry != nullptr ? entry : first_answering(images, lower_ascii(stem_of(file_name)));
}

std::optional<std::array<double, 2>> point_position(const Json& entry, const Json& label,
                                                    std::int64_t image_width,
                                                    std::int64_t image_height) {
  const auto px = label.find("pixel_x");
  const auto py = label.find("pixel_y");
  if (px == label.end() || py == label.end() || !px->is_number() || !py->is_number()) {
    return std::nullopt;
  }
  double fx = px->get<double>();
  double fy = py->get<double>();
  if (fx > 1.5 || fy > 1.5) {  // pixels of the original image
    fx /= original_size(entry, "original_width", image_width);
    fy /= original_size(entry, "original_height", image_height);
  }
  return std::array<double, 2>{fx * static_cast<double>(image_width),
                               fy * static_cast<double>(image_height)};
}

PointScore score_points(const Json& entry, std::int64_t image_width, std::int64_t image_height,
                        std::span<const Found> found, const std::vector<std::string>& classes) {
  if (classes.empty()) {
    throw std::invalid_argument("score_points: no classes");
  }
  const auto class_of = [&](const Found& window) -> const std::string& {
    return classes.at(static_cast<std::size_t>(window.class_index));
  };
  PointScore score;
  const auto labels = entry.find("labels");
  if (labels != entry.end() && labels->is_array()) {
    for (const Json& label : *labels) {
      if (!label.is_object()) {
        continue;
      }
      const std::optional<std::array<double, 2>> at =
          point_position(entry, label, image_width, image_height);
      if (!at) {
        continue;
      }
      Point point;
      point.id = label.contains("id") ? label.at("id") : Json(nullptr);
      point.class_name = text_of(label, "class_name");
      point.x = (*at)[0];
      point.y = (*at)[1];
      point.known = class_position(classes, point.class_name) < classes.size();
      for (const Found& window : found) {
        if (class_of(window) == point.class_name &&
            inside(point.x, point.y, window.x, window.y, window.w, window.h)) {
          point.hit = true;
          if (!point.score || window.score > *point.score) {
            point.score = window.score;
          }
        }
      }
      score.points.push_back(point);
    }
  }

  for (const Found& window : found) {
    bool on_its_class = false;
    for (const Point& point : score.points) {
      on_its_class = on_its_class || (point.class_name == class_of(window) &&
                                       inside(point.x, point.y, window.x, window.y, window.w,
                                              window.h));
    }
    score.fp_windows += on_its_class ? 0 : 1;
  }
  for (const Point& point : score.points) {
    if (point.known) {
      ++score.scored;
      score.hit += point.hit ? 1 : 0;
      continue;
    }
    // Into its place among the names so far, unless it is there already.
    std::size_t at = 0;
    while (at < score.unknown_classes.size() && score.unknown_classes[at] < point.class_name) {
      ++at;
    }
    if (at == score.unknown_classes.size() || score.unknown_classes[at] != point.class_name) {
      score.unknown_classes.insert(score.unknown_classes.begin() + static_cast<std::ptrdiff_t>(at),
                                   point.class_name);
    }
  }
  return score;
}

// ---- across images ------------------------------------------------------------------

std::optional<Analytics> analytics(std::span<const Labelled> images,
                                   const std::vector<std::string>& classes,
                                   const Thresholds& thresholds) {
  if (classes.size() < 2) {
    throw std::invalid_argument("analytics: a genuine class and hard_negative are needed");
  }
  const std::size_t genuine = classes.size() - 1;

  struct Row {
    std::span<const float> probs;
    float score = 0.0F;
    std::int32_t predicted = 0;
    bool accepted = false;
    std::vector<bool> lies_on;  // per genuine class
    bool on_point = false;
  };
  std::vector<Row> rows;
  Analytics out;
  for (const Labelled& image : images) {
    if (image.windows == nullptr || image.gt == nullptr) {
      throw std::invalid_argument("analytics: an image without its windows or ground truth");
    }
    out.fp_counts.push_back(image.gt->fp_windows);
    const Windows& windows = *image.windows;
    if (image.probs.size() != windows.count() * classes.size()) {
      throw std::invalid_argument("analytics: one row of probabilities is needed per window");
    }
    for (std::size_t i = 0; i < windows.count(); ++i) {
      Row row;
      row.probs = image.probs.subspan(i * classes.size(), classes.size());
      row.score = genuineness(row.probs);
      row.predicted = predicted_class(row.probs);
      row.accepted = accepted(row.probs, thresholds);
      row.lies_on.assign(genuine, false);
      for (const Point& point : image.gt->points) {
        if (point.known && windows.holds(i, point.x, point.y)) {
          row.lies_on[class_position(classes, point.class_name)] = true;
          row.on_point = true;
        }
      }
      rows.push_back(std::move(row));
    }
  }
  if (rows.empty()) {
    return std::nullopt;
  }

  const auto images_counted = static_cast<double>(out.fp_counts.size());
  double total = 0.0;
  for (const std::int64_t count : out.fp_counts) {
    total += static_cast<double>(count);
  }
  out.fp_mean = total / images_counted;
  double squares = 0.0;
  for (const std::int64_t count : out.fp_counts) {
    squares += (static_cast<double>(count) - out.fp_mean) * (static_cast<double>(count) - out.fp_mean);
  }
  out.fp_std = std::sqrt(squares / images_counted);
  out.windows = static_cast<std::int64_t>(rows.size());

  std::vector<float> positive;
  std::vector<float> negative;
  for (const Row& row : rows) {
    (row.on_point ? positive : negative).push_back(row.score);
  }
  out.on_point = static_cast<std::int64_t>(positive.size());
  if (!positive.empty() && !negative.empty()) {
    for (const std::size_t percent : {85U, 90U, 95U, 98U}) {
      // The fewest positives that make the percentage...
      std::size_t keep = 1;
      while (keep * 100 < percent * positive.size()) {
        ++keep;
      }
      // ... and the keep-th best positive score: fewer than `keep` positives
      // above it, at least `keep` at it or above.
      float threshold = 0.0F;
      for (const float candidate : positive) {
        std::size_t above = 0;
        std::size_t at_or_above = 0;
        for (const float other : positive) {
          above += other > candidate ? 1 : 0;
          at_or_above += other >= candidate ? 1 : 0;
        }
        if (above < keep && at_or_above >= keep) {
          threshold = candidate;
          break;
        }
      }
      std::size_t kept = 0;
      for (const float score : positive) {
        kept += score >= threshold ? 1 : 0;
      }
      std::size_t rejected = 0;
      for (const float score : negative) {
        rejected += score < threshold ? 1 : 0;
      }
      out.spec_at_recall.push_back(SpecAtRecall{
          static_cast<double>(percent) / 100.0, static_cast<double>(threshold),
          static_cast<double>(kept) / static_cast<double>(positive.size()),
          static_cast<double>(rejected) / static_cast<double>(negative.size())});
    }
  }

  const auto confusion_at = [&](const Thresholds& at) {
    std::vector<std::vector<std::int64_t>> matrix(genuine + 1,
                                                  std::vector<std::int64_t>(genuine + 1, 0));
    for (const Row& row : rows) {
      const bool taken = static_cast<double>(row.score) >= at.of(row.predicted);
      const std::size_t column = taken ? static_cast<std::size_t>(row.predicted) : genuine;
      if (!row.on_point) {
        ++matrix[genuine][column];
      }
      for (std::size_t c = 0; c < genuine; ++c) {
        matrix[c][column] += row.lies_on[c] ? 1 : 0;
      }
    }
    return matrix;
  };
  out.confusions.push_back(
      Confusion{thresholds.per_class.empty()
                    ? std::format("stored threshold {:.3f}", thresholds.global)
                    : std::string("stored thresholds (per-class)"),
                confusion_at(thresholds)});
  for (const SpecAtRecall& row : out.spec_at_recall) {
    Thresholds at;
    at.global = row.threshold;
    out.confusions.push_back(
        Confusion{std::format("{}% recall (t={:.3f})",
                              static_cast<int>(std::lround(row.target * 100.0)), row.threshold),
                  confusion_at(at)});
  }

  for (std::size_t c = 0; c < genuine; ++c) {
    ClassSummary summary;
    summary.name = classes[c];
    for (const Labelled& image : images) {
      for (const Point& point : image.gt->points) {
        if (point.known && point.class_name == summary.name) {
          ++summary.points;
          summary.hit += point.hit ? 1 : 0;
        }
      }
    }
    std::int64_t on_class = 0;
    for (const Row& row : rows) {
      summary.classified += row.predicted == static_cast<std::int32_t>(c) ? 1 : 0;
      if (!row.lies_on[c]) {
        continue;
      }
      ++on_class;
      if (!row.accepted) {
        ++summary.rejected;
      } else if (!row.lies_on[static_cast<std::size_t>(row.predicted)]) {
        ++summary.confused;
      }
    }
    const std::int64_t off_class = static_cast<std::int64_t>(rows.size()) - on_class;
    if (on_class > 0 && off_class > 0) {
      // Every (on, off) pair: 2 when on ranks above, 1 for a tie.
      std::int64_t twice_ordered = 0;
      for (const Row& on : rows) {
        if (!on.lies_on[c]) {
          continue;
        }
        for (const Row& off : rows) {
          if (off.lies_on[c]) {
            continue;
          }
          twice_ordered += on.probs[c] > off.probs[c] ? 2 : on.probs[c] == off.probs[c] ? 1 : 0;
        }
      }
      summary.auc = static_cast<double>(twice_ordered) /
                    (2.0 * static_cast<double>(on_class) * static_cast<double>(off_class));
    }
    out.per_class.push_back(std::move(summary));
  }
  return out;
}

}  // namespace mic::kit::oracle_detect
