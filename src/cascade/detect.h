// mic detect: both stages over whole images (cascade.md, "Detection"). The
// detector proposes; a chip is cut round each proposal as mining cuts them;
// the classifier keeps the proposals its thresholds accept. The result is the
// detections.json GeoLabeller's Model Review opens.
#pragma once

#include "cascade/raster.h"
#include "ckpt/checkpoint.h"

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>
#include <vector>

namespace mic::cascade {

struct DetectOptions {
  std::string detector;            // the detector's file
  std::string classifier_path;     // the classifier's file, as reported
  ckpt::Checkpoint classifier;     // its checkpoint, loaded
  // A project (every image, or those of split), or image files and folders
  // (the folders' images, not their subfolders'), whose pixel size is gsd.
  std::string project;
  std::optional<Split> split;
  // With split: the project's group_splits has no say in which images those
  // are (cascade.md, "Splits").
  bool ignore_group_splits = false;
  std::vector<std::string> image_dirs;  // where else to look for a project's images
  std::vector<std::string> images;
  std::optional<double> gsd;
  std::optional<double> threshold;  // unset: the detector's
  bool keep_rejected = false;       // write the proposals the classifier rejects too
  std::string out;                  // the detections.json written
  std::string device = "auto";
  bool amp = true;                  // both networks in mixed precision (CUDA only)
  std::size_t batch_size = 64;
  bool progress = true;
  std::string creator;  // "mic 0.1.0"
  std::string created;  // the UTC time, as ISO 8601
};

// The numbers when the images have labels (a project).
struct DetectScore {
  std::int64_t objects = 0;
  std::int64_t detector_found = 0;  // by the detector's proposals
  std::int64_t detector_false_alarms = 0;
  std::int64_t cascade_found = 0;   // by the proposals the classifier accepts
  std::int64_t cascade_right_class = 0;  // of those, named as labelled
  std::int64_t cascade_false_alarms = 0;
};

struct DetectResult {
  std::int64_t images = 0;
  std::int64_t proposals = 0;
  std::int64_t accepted = 0;
  std::int64_t written = 0;  // chips in detections.json
  std::optional<DetectScore> score;
};

// Lines for the person go to log, the progress line (when wanted) to stderr.
// Throws std::invalid_argument for options it cannot use and
// std::runtime_error for anything else that stops it.
DetectResult run_detect(const DetectOptions& options, std::ostream& log);

}  // namespace mic::cascade
