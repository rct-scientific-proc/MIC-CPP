// The detector's file (cascade.md, "The file"): the network's weights and what
// mining and detection need to use them - the ground scale, the classes, the
// threshold, each project image's split. One HDF5 file in the layout of a
// checkpoint, mic_format "detector". No LibTorch, no HDF5, no JSON library in
// this header.
#pragma once

#include "cascade/ground.h"
#include "cascade/heatmap.h"
#include "cascade/match.h"
#include "cascade/raster.h"
#include "ckpt/checkpoint.h"
#include "engine/detector.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mic::cascade {

struct DetectorMeta {
  std::string arch;
  std::vector<std::string> classes;  // the project's, in its order
  std::int64_t bands = 0;            // of the images it was trained on
  std::int64_t in_channels = 3;
  bool imagenet_norm = false;
  double metres = 0.0;      // a chip's side on the ground
  std::int64_t pixels = 0;  // a chip's side in pixels
  double object_metres = 0.0;
  double match_metres = 0.0;
  double suppress_metres = 0.0;  // one object, one proposal (thin)
  std::int64_t stride = kStride;
  // The highest score at which validation recall reached the target; the
  // floor when it never did (target_met false).
  double threshold = 0.0;
  bool target_met = false;
  double floor = 0.05;
  double recall_target = 0.98;
  std::int64_t max_proposals = 1000;
  int epoch = 0;
  Evaluation val;  // the epoch's numbers on validation
  // Each image's path as the project names it, and its split.
  std::vector<std::pair<std::string, Split>> splits;
  std::string config = "{}";  // the run's options, a JSON object

  // The split the file gives the image the project names `path`.
  [[nodiscard]] std::optional<Split> split_of(const std::string& path) const;
  // The network to build for these weights.
  [[nodiscard]] engine::DetectorOptions network(const std::string& device, bool amp) const;
};

struct DetectorFile {
  DetectorMeta meta;
  std::vector<ckpt::Array> model;
};

// Writes through a temporary file, as checkpoints are written.
void save_detector(const DetectorFile& file, const std::string& path);

// Throws ckpt::FormatError naming the file when it is not a detector or its
// /meta is not one.
DetectorFile load_detector(const std::string& path, bool with_arrays = true);

// The detector's proposals on one image at the ground resolution, scoring
// at least floor, the highest first (cascade.md, "What it proposes"):
// decoded, then thinned to one an object (suppress metres apart), at most
// max_count; positions in pixels of the resampled image.
std::vector<Proposal> propose(engine::Detector& detector, const GroundImage& image,
                              std::int64_t classes, double floor, double suppress,
                              std::int64_t max_count);

// The evaluation as the text of a JSON object, as /meta's "val" holds it.
std::string evaluation_json(const Evaluation& evaluation);

}  // namespace mic::cascade
