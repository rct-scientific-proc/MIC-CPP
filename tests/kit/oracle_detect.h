// Sliding-window detection worked out by hand: where the windows of an image
// go, which of them a checkpoint's thresholds accept, how ground-truth points
// score against the accepted ones, and the analytics over every window of the
// images that have ground truth. Each rule is a loop over its definition -
// every offset tried, every window against every point, every pair of windows
// compared, an order statistic counted out rather than sorted for - so that a
// test can hold mic's detect library against it.
#pragma once

#include "kit/kit.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace mic::kit::oracle_detect {

// ---- windows ------------------------------------------------------------------------

// The offsets of the windows along one axis of `size` pixels: every multiple
// of the stride at which a whole window fits, and the last place one fits
// (0 when the window is larger than the image), so that the far edge is
// covered. Throws std::invalid_argument unless all three are at least 1.
std::vector<std::int64_t> window_offsets(std::int64_t size, std::int64_t window,
                                         std::int64_t stride);

// Every window of an image, row by row: window i lies at
// (xs[i % xs.size()], ys[i / xs.size()]). All have one size, the size asked
// for or the image's where the image is smaller.
struct Windows {
  std::int64_t width = 0;
  std::int64_t height = 0;
  std::vector<std::int64_t> xs;  // offsets along the width
  std::vector<std::int64_t> ys;  // offsets along the height

  [[nodiscard]] std::size_t count() const { return xs.size() * ys.size(); }
  [[nodiscard]] std::int64_t x(std::size_t i) const { return xs[i % xs.size()]; }
  [[nodiscard]] std::int64_t y(std::size_t i) const { return ys[i / xs.size()]; }
  // Whether window i holds the point (px, py): its left and top edges are
  // in it, its right and bottom edges are not.
  [[nodiscard]] bool holds(std::size_t i, double px, double py) const;
};

Windows windows_of(std::int64_t image_width, std::int64_t image_height,
                   std::int64_t window_width, std::int64_t window_height, std::int64_t stride_x,
                   std::int64_t stride_y);

// ---- the decision on one window -----------------------------------------------------

// A checkpoint's operating point: one threshold, or one per genuine class.
struct Thresholds {
  double global = 0.5;
  std::vector<double> per_class;  // empty: `global` for every class

  [[nodiscard]] double of(std::int32_t genuine_class) const;
};

// `row` is one window's probabilities, one per class, hard_negative last.
// Its score is 1 - P(hard_negative), worked out in single precision, which is
// what the probabilities are.
float genuineness(std::span<const float> row);
// The genuine class the window is predicted as: the most probable one, the
// first of several equal ones.
std::int32_t predicted_class(std::span<const float> row);
// A window is accepted when its score, widened to double, reaches the
// threshold of the class it is predicted as.
bool accepted(std::span<const float> row, const Thresholds& thresholds);

// An accepted window.
struct Found {
  std::int64_t x = 0;
  std::int64_t y = 0;
  std::int64_t w = 0;
  std::int64_t h = 0;
  std::int32_t class_index = 0;
  double score = 0.0;  // the genuineness score
};

// The accepted windows in grid order. `probs` holds one row of `classes`
// numbers per window.
std::vector<Found> detections(const Windows& windows, std::span<const float> probs,
                              std::size_t classes, const Thresholds& thresholds);

// ---- ground truth ------------------------------------------------------------------

// The entry of a GeoLabeller export ({"images": [{"name", "path",
// "original_width", "original_height", "labels": [...]}]}) that answers to
// an image file, or nullptr. An entry answers to its name, to the last part
// of its path (either slash) and to that part without its last extension,
// letters compared without case; the image is looked for by its file name,
// then by its file name without the extension. Of several entries that
// answer to a name, the first in the file counts.
const Json* ground_truth_entry(const Json& document, const std::string& file_name);

// Where a label of `entry` lies in an image read at width x height pixels,
// or nothing when pixel_x or pixel_y is not a number. Both coordinates are
// fractions of the image's size, unless either exceeds 1.5: then both are
// pixels of the original image (original_width/height; the image's own
// size where the export gives none).
std::optional<std::array<double, 2>> point_position(const Json& entry, const Json& label,
                                                    std::int64_t image_width,
                                                    std::int64_t image_height);

struct Point {
  Json id;  // as the export gives it
  std::string class_name;
  double x = 0.0;
  double y = 0.0;
  bool hit = false;             // inside an accepted window of its own class
  std::optional<double> score;  // the best score among those windows
  bool known = false;           // its class is one of the genuine classes
};

struct PointScore {
  std::vector<Point> points;    // the labels that have a position, in order
  std::int64_t fp_windows = 0;  // accepted windows holding no point of their class
  std::int64_t scored = 0;      // points of a known class
  std::int64_t hit = 0;         // of those, the ones hit
  std::vector<std::string> unknown_classes;  // each once, in byte order
};

// One image's accepted windows against the labels of its entry. `classes`
// ends with hard_negative.
PointScore score_points(const Json& entry, std::int64_t image_width, std::int64_t image_height,
                        std::span<const Found> found, const std::vector<std::string>& classes);

// ---- across images: every window, accepted or not, against the points ----------------

// One image that has ground truth.
struct Labelled {
  const Windows* windows = nullptr;
  std::span<const float> probs;  // one row per window
  const PointScore* gt = nullptr;
};

// A window "lies on" a class when it holds a point of that (known) class.
// Specificity at a recall: the positives are the windows lying on any point,
// the score is the genuineness score; the threshold is the score of the
// positive that keeps `target` of them (the ceil(target * positives)-th
// best), recall and specificity are those of accepting score >= threshold.
struct SpecAtRecall {
  double target = 0.0;
  double threshold = 0.0;
  double recall = 0.0;
  double specificity = 0.0;
};

struct ClassSummary {
  std::string name;
  std::int64_t points = 0;      // its labelled points, over all images
  std::int64_t hit = 0;         // of those, the ones hit
  std::int64_t classified = 0;  // windows predicted as it, accepted or not
  std::int64_t confused = 0;    // windows lying on it, accepted as a class they lie on none of
  std::int64_t rejected = 0;    // windows lying on it, not accepted
  // The windows lying on it against the others, ranked by P(class): the
  // share of (positive, negative) pairs in the right order, ties counting
  // half. Nothing when either side is empty.
  std::optional<double> auc;
};

// Rows: the genuine classes a window lies on (a window on points of two
// classes counts in both rows), then "background" for a window on none.
// Columns: the class it is accepted as, then hard_negative.
struct Confusion {
  std::string label;
  std::vector<std::vector<std::int64_t>> matrix;
};

struct Analytics {
  std::vector<std::int64_t> fp_counts;  // false-positive windows of each image
  double fp_mean = 0.0;
  double fp_std = 0.0;                  // the population's
  std::int64_t windows = 0;
  std::int64_t on_point = 0;            // windows lying on any known point
  std::vector<SpecAtRecall> spec_at_recall;  // 85, 90, 95, 98 %; none without both sides
  std::vector<ClassSummary> per_class;
  // At the given thresholds, then at the threshold of each spec_at_recall row.
  std::vector<Confusion> confusions;
};

// Nothing when the images have no window at all.
std::optional<Analytics> analytics(std::span<const Labelled> images,
                                   const std::vector<std::string>& classes,
                                   const Thresholds& thresholds);

}  // namespace mic::kit::oracle_detect
