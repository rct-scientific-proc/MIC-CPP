#include "cascade/match.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

namespace mic::cascade {

std::vector<std::int64_t> match(std::span<const Proposal> proposals, std::span<const Point> objects,
                                double reach, double metres_x, double metres_y) {
  std::vector<std::int64_t> found(proposals.size(), -1);
  std::vector<bool> taken(objects.size(), false);
  for (std::size_t p = 0; p < proposals.size(); ++p) {
    double nearest = std::numeric_limits<double>::infinity();
    std::int64_t which = -1;
    for (std::size_t o = 0; o < objects.size(); ++o) {
      if (taken[o]) {
        continue;
      }
      const double dx = (proposals[p].x - objects[o].x) * metres_x;
      const double dy = (proposals[p].y - objects[o].y) * metres_y;
      const double distance = std::sqrt(dx * dx + dy * dy);
      if (distance <= reach && distance < nearest) {
        nearest = distance;
        which = static_cast<std::int64_t>(o);
      }
    }
    if (which >= 0) {
      taken[static_cast<std::size_t>(which)] = true;
      found[p] = which;
    }
  }
  return found;
}

std::vector<bool> within_reach(std::span<const Proposal> proposals,
                               std::span<const Point> objects, double reach, double metres_x,
                               double metres_y) {
  std::vector<bool> near(proposals.size(), false);
  for (std::size_t p = 0; p < proposals.size(); ++p) {
    for (const Point& object : objects) {
      const double dx = (proposals[p].x - object.x) * metres_x;
      const double dy = (proposals[p].y - object.y) * metres_y;
      if (std::sqrt(dx * dx + dy * dy) <= reach) {
        near[p] = true;
        break;
      }
    }
  }
  return near;
}

Evaluation evaluate(std::span<const Matched> images, double recall_target) {
  Evaluation result;
  result.images = static_cast<std::int64_t>(images.size());
  // Proposals and finds by score, the highest first.
  std::map<float, std::pair<std::int64_t, std::int64_t>, std::greater<>> by_score;
  for (const Matched& image : images) {
    result.objects += image.objects;
    for (std::size_t i = 0; i < image.scores.size(); ++i) {
      auto& [proposals, found] = by_score[image.scores[i]];
      ++proposals;
      found += image.found[i] ? 1 : 0;
      ++result.proposals;
    }
  }
  const auto objects = static_cast<double>(result.objects);
  const auto image_count = static_cast<double>(std::max<std::int64_t>(result.images, 1));
  std::int64_t proposals = 0;
  std::int64_t found = 0;
  double precision_sum = 0.0;
  for (const auto& [score, counts] : by_score) {
    proposals += counts.first;
    found += counts.second;
    const double precision = static_cast<double>(found) / static_cast<double>(proposals);
    precision_sum += precision * static_cast<double>(counts.second);
    const double recall = result.objects > 0 ? static_cast<double>(found) / objects : 0.0;
    if (!result.threshold && result.objects > 0 && recall >= recall_target) {
      result.threshold = score;
      result.recall_at_threshold = recall;
      result.false_alarms_at_threshold = static_cast<double>(proposals - found) / image_count;
    }
  }
  result.recall = result.objects > 0 ? static_cast<double>(found) / objects : 0.0;
  result.false_alarms = static_cast<double>(proposals - found) / image_count;
  result.average_precision = result.objects > 0 ? precision_sum / objects : 0.0;
  return result;
}

bool better(const Evaluation& a, const Evaluation& b) {
  const bool a_met = a.threshold.has_value();
  const bool b_met = b.threshold.has_value();
  if (a_met != b_met) {
    return a_met;
  }
  if (a_met) {
    if (a.false_alarms_at_threshold != b.false_alarms_at_threshold) {
      return a.false_alarms_at_threshold < b.false_alarms_at_threshold;
    }
    return a.average_precision > b.average_precision;
  }
  if (a.recall != b.recall) {
    return a.recall > b.recall;
  }
  return a.average_precision > b.average_precision;
}

}  // namespace mic::cascade
