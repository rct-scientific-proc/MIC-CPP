#include "cascade/heatmap.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mic::cascade {

std::int64_t gaussian_radius(double d) {
  // CenterNet's three cases for a box d x d at an overlap of 0.7, each the
  // larger root of a quadratic, its reference code dividing by 2 rather than
  // by 2a; the smallest is the radius.
  constexpr double overlap = 0.7;
  const double height = d;
  const double width = d;
  const double b1 = height + width;
  const double c1 = width * height * (1.0 - overlap) / (1.0 + overlap);
  const double r1 = (b1 + std::sqrt(b1 * b1 - 4.0 * c1)) / 2.0;
  const double b2 = 2.0 * (height + width);
  const double c2 = (1.0 - overlap) * width * height;
  const double r2 = (b2 + std::sqrt(b2 * b2 - 4.0 * 4.0 * c2)) / 2.0;
  const double a3 = 4.0 * overlap;
  const double b3 = -2.0 * overlap * (height + width);
  const double c3 = (overlap - 1.0) * width * height;
  const double r3 = (b3 + std::sqrt(b3 * b3 - 4.0 * a3 * c3)) / 2.0;
  const double r = std::min({r1, r2, r3});
  return r > 0.0 ? static_cast<std::int64_t>(r) : 0;
}

std::int64_t object_radius(double object_metres, double metres, std::int64_t pixels) {
  const double cells = std::ceil(object_metres * static_cast<double>(pixels) / metres /
                                 static_cast<double>(kStride));
  return gaussian_radius(cells);
}

Targets::Targets(std::int64_t classes_, std::int64_t height_, std::int64_t width_)
    : classes(classes_),
      height(height_),
      width(width_),
      heat(static_cast<std::size_t>(classes_ * height_ * width_), 0.0F),
      offset(static_cast<std::size_t>(2 * height_ * width_), 0.0F),
      centre(static_cast<std::size_t>(height_ * width_), 0) {}

void draw_targets(std::span<const Point> points, std::int64_t radius, Targets& t) {
  const double s = static_cast<double>(2 * radius + 1) / 6.0;
  const double two_s2 = 2.0 * s * s;
  const auto stride = static_cast<double>(kStride);
  for (const Point& point : points) {
    if (point.class_index < 0 || point.class_index >= t.classes) {
      throw std::invalid_argument("a point of a class the grid has no map for");
    }
    const double cx = std::floor(point.x / stride);
    const double cy = std::floor(point.y / stride);
    if (!(cx >= 0.0 && cy >= 0.0 && cx < static_cast<double>(t.width) &&
          cy < static_cast<double>(t.height))) {
      continue;
    }
    const auto column = static_cast<std::int64_t>(cx);
    const auto row = static_cast<std::int64_t>(cy);
    float* map = t.heat.data() + static_cast<std::size_t>(point.class_index * t.height * t.width);
    for (std::int64_t dy = -radius; dy <= radius; ++dy) {
      const std::int64_t y = row + dy;
      if (y < 0 || y >= t.height) {
        continue;
      }
      for (std::int64_t dx = -radius; dx <= radius; ++dx) {
        const std::int64_t x = column + dx;
        if (x < 0 || x >= t.width) {
          continue;
        }
        const auto value =
            static_cast<float>(std::exp(-static_cast<double>(dx * dx + dy * dy) / two_s2));
        float& cell = map[y * t.width + x];
        cell = std::max(cell, value);
      }
    }
    const auto at = static_cast<std::size_t>(row * t.width + column);
    if (t.centre[at] == 0) {
      t.centre[at] = 1;
      t.offset[at] = static_cast<float>(point.x / stride - cx);
      t.offset[static_cast<std::size_t>(t.height * t.width) + at] =
          static_cast<float>(point.y / stride - cy);
    }
    ++t.points;
  }
}

std::vector<Proposal> decode(std::span<const float> heat, std::span<const float> offset,
                             std::int64_t classes, std::int64_t height, std::int64_t width,
                             float floor, std::size_t max_count) {
  const auto cells = static_cast<std::size_t>(height * width);
  if (heat.size() != static_cast<std::size_t>(classes) * cells || offset.size() != 2 * cells ||
      classes < 1) {
    throw std::invalid_argument("the grid's maps are not the size it says");
  }
  // The highest class score of each cell, and the first class that has it.
  std::vector<float> best(cells);
  std::vector<std::int32_t> best_class(cells, 0);
  for (std::size_t i = 0; i < cells; ++i) {
    best[i] = heat[i];
  }
  for (std::int64_t k = 1; k < classes; ++k) {
    const float* map = heat.data() + static_cast<std::size_t>(k) * cells;
    for (std::size_t i = 0; i < cells; ++i) {
      if (map[i] > best[i]) {
        best[i] = map[i];
        best_class[i] = static_cast<std::int32_t>(k);
      }
    }
  }
  struct Candidate {
    float score;
    std::size_t cell;
  };
  std::vector<Candidate> found;
  for (std::int64_t row = 0; row < height; ++row) {
    for (std::int64_t column = 0; column < width; ++column) {
      const auto cell = static_cast<std::size_t>(row * width + column);
      const float score = best[cell];
      if (!(score >= floor)) {
        continue;
      }
      bool peak = true;
      for (std::int64_t dy = -1; dy <= 1 && peak; ++dy) {
        for (std::int64_t dx = -1; dx <= 1; ++dx) {
          const std::int64_t y = row + dy;
          const std::int64_t x = column + dx;
          if ((dx == 0 && dy == 0) || y < 0 || y >= height || x < 0 || x >= width) {
            continue;
          }
          if (best[static_cast<std::size_t>(y * width + x)] > score) {
            peak = false;
            break;
          }
        }
      }
      if (peak) {
        found.push_back({score, cell});
      }
    }
  }
  std::stable_sort(found.begin(), found.end(),
                   [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
  if (found.size() > max_count) {
    found.resize(max_count);
  }
  std::vector<Proposal> proposals;
  proposals.reserve(found.size());
  const auto stride = static_cast<double>(kStride);
  for (const Candidate& candidate : found) {
    const auto row = static_cast<std::int64_t>(candidate.cell) / width;
    const auto column = static_cast<std::int64_t>(candidate.cell) % width;
    const double ox = offset[candidate.cell];
    const double oy = offset[cells + candidate.cell];
    proposals.push_back({(static_cast<double>(column) + ox) * stride,
                         (static_cast<double>(row) + oy) * stride, best_class[candidate.cell],
                         candidate.score});
  }
  return proposals;
}

}  // namespace mic::cascade
