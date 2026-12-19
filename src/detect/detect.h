// Sliding-window detection on whole images: where the windows go, which of
// them the stored thresholds accept, and - when ground-truth points are given
// - how the accepted windows compare with them. The rules are inference.py's.
// No LibTorch, no HDF5; the JSON library stays out of this header.
#pragma once

#include "metrics/metrics.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mic::detect {

// ---- windows --------------------------------------------------------------------

// Offsets of the windows along one axis: 0, stride, 2*stride, ... with the
// last one pulled inward so that the far edge is covered. A window larger
// than the image gives the single offset 0. Throws std::invalid_argument
// unless size, window and stride are all at least 1.
std::vector<std::int64_t> window_positions(std::int64_t size, std::int64_t window,
                                           std::int64_t stride);

// Every window of one image, row by row. All have the same size: the size
// asked for, or the image's where the image is smaller.
struct Grid {
  std::int64_t window_width = 0;
  std::int64_t window_height = 0;
  std::vector<std::int64_t> x;  // left edge of each window
  std::vector<std::int64_t> y;  // top edge of each window

  [[nodiscard]] std::size_t size() const noexcept { return x.size(); }
};

Grid make_grid(std::int64_t image_width, std::int64_t image_height, std::int64_t window_width,
               std::int64_t window_height, std::int64_t stride_x, std::int64_t stride_y);

// ---- detections --------------------------------------------------------------------

// A window accepted as a genuine class.
struct Detection {
  std::int64_t x = 0;
  std::int64_t y = 0;
  std::int64_t w = 0;
  std::int64_t h = 0;
  std::int32_t class_index = 0;
  double score = 0.0;  // 1 - P(hard_negative)
};

// The windows whose score reaches the threshold of the class they are
// predicted as, in grid order. probs holds one row per window.
std::vector<Detection> detections(const Grid& grid, const metrics::Probabilities& probs,
                                  const metrics::Thresholds& thresholds);

// ---- ground truth ------------------------------------------------------------------

// One labelled point of a GeoLabeller export.
struct GtLabel {
  std::string id;          // the label's id as text; empty when it has none
  std::string class_name;
  std::optional<double> x;  // pixel_x: a fraction of the width, or pixels
  std::optional<double> y;
};

struct GtImage {
  std::vector<GtLabel> labels;
  double original_width = 0.0;  // 0 when the export does not say
  double original_height = 0.0;
};

// A GeoLabeller export: {"images": [{"name", "path", "original_width",
// "original_height", "labels": [{"id", "class_name", "pixel_x", "pixel_y"}]}]}.
// The paths in it are those of the labelling machine, so images are matched
// by file name alone.
class GroundTruth {
 public:
  // Throws std::runtime_error when the file cannot be read or is not JSON.
  static GroundTruth load(const std::string& path);

  // The entry for an image file: by its name, then by its name without the
  // extension. Letters compare without case (ASCII letters only). nullptr
  // when the export has no such image.
  [[nodiscard]] const GtImage* find(std::string_view file_name) const;
  [[nodiscard]] std::size_t images() const noexcept { return images_.size(); }

 private:
  std::vector<GtImage> images_;
  std::map<std::string, std::size_t, std::less<>> lookup_;
};

struct GtPoint {
  std::string id;
  std::string class_name;
  double x = 0.0;  // in pixels of the image as read
  double y = 0.0;
  bool hit = false;             // inside an accepted window of its own class
  std::optional<double> score;  // the best score among those windows
  bool known = false;           // its class is one of the model's genuine classes
};

struct GtScore {
  std::vector<GtPoint> points;
  std::int64_t fp_windows = 0;  // detections holding no point of their class
  std::int64_t scored = 0;      // points of a known class
  std::int64_t hit = 0;         // of those, the ones hit
  std::vector<std::string> unknown_classes;  // sorted
};

// Scores one image's detections against its points. Coordinates above 1.5
// are taken as pixels of the export's original size, others as fractions.
// classes is the checkpoint's list, hard_negative last.
GtScore score_ground_truth(const GtImage& image, std::int64_t image_width,
                           std::int64_t image_height, std::span<const Detection> found,
                           const std::vector<std::string>& classes);

// ---- across images: every window against the points ---------------------------------

// One image that has ground truth: all its windows, accepted or not.
struct ImageWindows {
  const Grid* grid = nullptr;
  metrics::Probabilities probs;
  const GtScore* gt = nullptr;
};

// The threshold that keeps `target` of the windows lying on a point, and the
// share of the other windows it rejects.
struct SpecAtRecall {
  double target = 0.0;
  double threshold = 0.0;
  double recall = 0.0;
  double specificity = 0.0;
};

struct ClassSummary {
  std::string name;
  std::int64_t points = 0;      // labelled points of the class
  std::int64_t hit = 0;
  std::int64_t classified = 0;  // windows predicted as the class
  std::int64_t confused = 0;    // windows on its points accepted as another class
  std::int64_t rejected = 0;    // windows on its points rejected
  // Windows on its points against the rest, by P(class). Nothing when either
  // side is empty.
  std::optional<double> auc;
};

// Windows by what they lie on (rows: each genuine class, then background)
// and what they are called (columns: each genuine class, then hard_negative).
// A window on points of two classes counts in both rows.
struct WindowConfusion {
  std::string label;
  std::vector<std::int64_t> counts;  // row-major, (genuine + 1) squared
};

struct Analytics {
  std::vector<std::int64_t> fp_counts;  // false-positive windows per image
  double fp_mean = 0.0;
  double fp_std = 0.0;
  std::int64_t windows = 0;   // windows of the images with ground truth
  std::int64_t on_point = 0;  // of those, the ones lying on a known point
  std::vector<SpecAtRecall> spec_at_recall;  // at 85, 90, 95 and 98 % recall
  std::vector<ClassSummary> per_class;
  // At the stored thresholds, then at each row of spec_at_recall.
  std::vector<WindowConfusion> confusions;
};

// Nothing when no image with ground truth has a window.
std::optional<Analytics> analyse(std::span<const ImageWindows> images,
                                 const std::vector<std::string>& classes,
                                 const metrics::Thresholds& thresholds);

}  // namespace mic::detect
