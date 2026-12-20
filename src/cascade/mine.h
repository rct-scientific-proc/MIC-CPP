// mic detect-mine: chips for stage 2 (cascade.md, "Mining"). The detector
// runs over every image of the project that is in a set; what it finds becomes genuine chips,
// what it finds where nothing is labelled becomes hard negatives, and the
// labelled objects it misses are kept as genuine chips too. The result is a
// dataset file `mic train` reads.
#pragma once

#include "cascade/heatmap.h"
#include "cascade/raster.h"

#include <array>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace mic::cascade {

struct MineOptions {
  std::string project;
  std::vector<std::string> image_dirs;
  std::string detector;  // the detector's file
  std::string out;       // the dataset file written; replaced when it exists
  double threshold = 0.1;
  std::int64_t max_negatives = 500;  // an image's hard negatives, the highest scores first
  // Where an image the detector's file does not name goes, of a project
  // that gives no sets of its own; unset: such an image is refused.
  std::optional<Split> new_split;
  // Take every image, whatever the project's group_splits says (cascade.md,
  // "Splits"): for a detector trained that way.
  bool ignore_group_splits = false;
  std::optional<double> gsd;
  std::string device = "auto";
  bool amp = true;  // the detector in mixed precision (CUDA only)
  bool progress = true;
};

struct MineResult {
  std::int64_t images = 0;    // the ones the detector ran over
  std::int64_t left_out = 0;  // in no set of the project's
  std::int64_t rows = 0;
  // By split (train, validate, test): proposals that found an object, that
  // found nothing (kept as hard negatives), and objects no proposal found.
  std::array<std::int64_t, 3> found{};
  std::array<std::int64_t, 3> mistakes{};
  std::array<std::int64_t, 3> missed{};
  std::int64_t mistakes_dropped = 0;  // past --max-negatives
  std::int64_t near_objects = 0;      // left out: on an object, not ground
};

// The rows mining makes of one image.
enum class MinedKind : std::uint8_t { found = 0, mistake = 1, missed = 2 };
struct MinedRow {
  MinedKind kind = MinedKind::found;
  std::int64_t proposal = -1;  // the proposal it is cut at (found, mistake)
  std::int64_t object = -1;    // the label it is (found, missed)
  std::uint16_t label = 0;     // the class; hard_negative for a mistake
};

// found: for each of the image's proposals at the threshold, the highest
// score first, the label it found or -1 (match); near: whether it lies within
// object_metres of a label. The rows, in order: the proposals from the
// highest score down, each found, or - when it is not near a label and fewer
// than max_negatives are kept - a mistake; then the labels no proposal found,
// in the project's order.
std::vector<MinedRow> mined_rows(std::span<const std::int64_t> found,
                                 const std::vector<bool>& near, std::span<const Point> labels,
                                 std::int64_t max_negatives, std::uint16_t hard_negative);

// Lines for the person go to log, the progress line (when wanted) to stderr.
// Throws std::invalid_argument for options it cannot use and
// std::runtime_error for anything else that stops it; the output file is then
// left as it was.
MineResult run_detect_mine(const MineOptions& options, std::ostream& log);

}  // namespace mic::cascade
