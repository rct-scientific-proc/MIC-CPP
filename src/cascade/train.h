// mic detect-train: a detector taught on a GeoLabeller project (cascade.md,
// "The detector").
//
// Written to the output folder:
//   detector.h5       the best epoch: one that reaches the recall target
//                     beats one that does not, then fewer false alarms per
//                     image at the threshold, then the higher average
//                     precision (cascade.md, "Choosing the threshold and the
//                     epoch")
//   detector_last.h5  the last epoch
//   metrics.csv       one line per epoch
//   splits.json       each image's split, and where the splits come from
//   config.json       the options the run used
#pragma once

#include "cascade/match.h"

#include <array>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>
#include <vector>

namespace mic::cascade {

struct TrainOptions {
  std::string project;
  std::vector<std::string> image_dirs;  // where else to look for the images
  double metres = 0.0;                  // a chip's side on the ground
  std::int64_t pixels = 0;              // a chip's side in pixels
  std::string arch = "resnet18";        // resnet18, resnet34, resnet50 or tiny
  std::string weights;     // the backbone's start; empty: looked up as for mic train
  bool no_pretrained = false;
  std::optional<double> object_metres;  // unset: metres / 2
  std::optional<double> match_metres;   // unset: object_metres / 2
  std::optional<double> suppress_metres;  // unset: object_metres; 0: none
  // The shares of the images dealt to train, validate and test. Unset: the
  // project's own sets when its group_splits gives any (cascade.md,
  // "Splits"), else 70, 15, 15. Set beside a project that gives sets, it is
  // refused unless ignore_group_splits says which of the two is meant.
  std::optional<std::array<double, 3>> split;
  // Deal the images at random whatever the project's group_splits says.
  bool ignore_group_splits = false;
  std::uint64_t seed = 0;
  int epochs = 30;
  std::int64_t batch_size = 16;
  std::int64_t tile = 256;  // a multiple of 32
  double lr = 1e-3;
  double weight_decay = 1e-4;
  double recall_target = 0.98;
  double floor = 0.05;
  std::int64_t max_proposals = 1000;
  bool augment = true;
  std::optional<double> gsd;  // metres a pixel, for images the project gives no ground size
  std::string out_dir;        // the caller names it
  std::string device = "auto";
  bool amp = true;  // mixed precision (CUDA only)
  bool progress = true;
  // Read the project and the images, report the splits and the sizes, and
  // stop before training.
  bool dry_run = false;
};

struct TrainResult {
  std::string out_dir;
  std::string detector;  // the best epoch's file; empty after a dry run
  int best_epoch = 0;
  Evaluation best;  // its numbers on validation
  std::array<std::int64_t, 3> images{};  // train, validate, test
  std::array<std::int64_t, 3> objects{};
  bool by_group = false;       // the sets are the project's (group_splits), not dealt
  std::int64_t left_out = 0;   // images in no set: they have no part in the run
};

// The options as a JSON object's text (config.json, and the detector's
// /meta "config").
std::string config_json(const TrainOptions& options);

// Lines for the person go to log, the progress line (when wanted) to stderr.
// Throws std::invalid_argument for options it cannot use, and
// std::runtime_error (ProjectError, ...) for anything else that stops it.
TrainResult run_detect_train(const TrainOptions& options, std::ostream& log);

}  // namespace mic::cascade
