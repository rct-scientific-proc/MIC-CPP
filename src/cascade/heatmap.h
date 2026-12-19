// The detector's grid (cascade.md, "The detector"): what it is taught at each
// cell, and the proposals read back from what it answers. One cell for each
// kStride x kStride pixels of the resampled image. Plain arrays, no LibTorch.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace mic::cascade {

inline constexpr std::int64_t kStride = 4;

// CenterNet's radius, in cells, for an object d x d cells across at an
// overlap of 0.7 (its reference code's gaussian_radius, with its "/ 2"), cut
// to a whole number and at least 0.
std::int64_t gaussian_radius(double d);

// The radius for objects object_metres across at pixels / metres pixels a
// metre: gaussian_radius(ceil(object_metres * pixels / metres / kStride)).
std::int64_t object_radius(double object_metres, double metres, std::int64_t pixels);

// A point in the resampled image (positions from its corner) and its class.
struct Point {
  double x = 0.0;
  double y = 0.0;
  std::int32_t class_index = 0;
};

// What the detector is taught for one tile of height x width cells.
struct Targets {
  std::int64_t classes = 0;
  std::int64_t height = 0;
  std::int64_t width = 0;
  std::vector<float> heat;           // (classes, height, width)
  std::vector<float> offset;         // (2, height, width): x, then y
  std::vector<std::uint8_t> centre;  // (height, width): 1 where an offset is taught
  std::int64_t points = 0;           // the points drawn

  Targets(std::int64_t classes, std::int64_t height, std::int64_t width);
};

// Draws the points (positions in pixels of the tile) into targets: the point
// in cell (floor(x / kStride), floor(y / kStride)) - a point whose cell is
// outside the grid is left out - puts exp(-(dx^2 + dy^2) / (2 s^2)), s =
// (2 radius + 1) / 6, on the cells within radius of it (|dx|, |dy| <= radius)
// of its class's map, keeping the larger value where one is there already;
// and its offset in the cell, x / kStride - column and y / kStride - row, at
// its cell. Two points in one cell: the first one's offset is kept.
void draw_targets(std::span<const Point> points, std::int64_t radius, Targets& targets);

// A place the detector proposes, in pixels of the resampled image.
struct Proposal {
  double x = 0.0;
  double y = 0.0;
  std::int32_t class_index = 0;
  float score = 0.0F;
};

// The proposals of one image's grid. heat: (classes, height, width) scores
// 0..1; offset: (2, height, width). A cell is one when its highest class
// score is at least each of its (up to eight) neighbours' highest and at
// least floor; its class is the first with that score, its position
// ((column + offset x) * kStride, (row + offset y) * kStride). The highest
// scores first, equal scores in the order of the cells, row by row; at most
// max_count.
std::vector<Proposal> decode(std::span<const float> heat, std::span<const float> offset,
                             std::int64_t classes, std::int64_t height, std::int64_t width,
                             float floor, std::size_t max_count);

}  // namespace mic::cascade
