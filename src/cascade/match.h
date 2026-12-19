// Proposals against labelled objects (cascade.md, "Proposals against the
// labels", "Choosing the threshold and the epoch"). No LibTorch.
#pragma once

#include "cascade/heatmap.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace mic::cascade {

// For each proposal, in the order given (the highest score first), the index
// of the object it found, or -1. A proposal finds the nearest object within
// reach on the ground that no proposal before it found; of equally near ones,
// the first. Proposals and objects are positions in one image's pixels, a
// pixel metres_x across and metres_y down; the distance is sqrt((dx
// metres_x)^2 + (dy metres_y)^2) in metres, reach included. The objects'
// class plays no part.
std::vector<std::int64_t> match(std::span<const Proposal> proposals, std::span<const Point> objects,
                                double reach, double metres_x, double metres_y);

// For each proposal, whether some object lies within reach of it on the
// ground, measured as match measures, reach included; found or not.
std::vector<bool> within_reach(std::span<const Proposal> proposals,
                               std::span<const Point> objects, double reach, double metres_x,
                               double metres_y);

// One image's proposals once matched: their scores, and which found an object.
struct Matched {
  std::vector<float> scores;
  std::vector<bool> found;
  std::int64_t objects = 0;  // labelled objects on the image
};

// The numbers of a set of images, every threshold at once.
struct Evaluation {
  std::int64_t images = 0;
  std::int64_t objects = 0;
  std::int64_t proposals = 0;          // at the floor: every proposal given
  double recall = 0.0;                 // at the floor
  double false_alarms = 0.0;           // per image, at the floor
  double average_precision = 0.0;
  // The highest score at which recall reaches the target; nullopt when no
  // score does.
  std::optional<float> threshold;
  double recall_at_threshold = 0.0;
  double false_alarms_at_threshold = 0.0;
};

// recall(t): the objects found by proposals scoring t or more, over the
// objects; false alarms per image (t): the proposals scoring t or more that
// found nothing, over the images; average precision: the mean, over the
// objects found, of the precision - found over proposals - of the proposals
// scoring at least the score of the one that found it, over all objects.
Evaluation evaluate(std::span<const Matched> images, double recall_target);

// Whether epoch a's numbers beat epoch b's (cascade.md): reaching the target
// beats not reaching it; of two that reach it, fewer false alarms at the
// threshold, then the higher average precision; of two that do not, the
// higher recall at the floor, then the higher average precision. Equal
// numbers: false.
bool better(const Evaluation& a, const Evaluation& b);

}  // namespace mic::cascade
