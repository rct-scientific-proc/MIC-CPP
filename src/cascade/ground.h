// An image of a project at the cascade's ground resolution (cascade.md,
// "Ground scale", "Pixels"): read whole, turned to bytes, resampled so that a
// metre is `pixels / metres` pixels, and its labels moved with it. No
// LibTorch in this header.
#pragma once

#include "cascade/heatmap.h"
#include "cascade/project.h"
#include "cascade/raster.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace mic::cascade {

struct GroundImage {
  std::int64_t width = 0;  // the image as it was read
  std::int64_t height = 0;
  double metres_x = 0.0;  // the ground one of its pixels covers, across
  double metres_y = 0.0;  // and down
  Bytes bytes;  // resampled: bytes.width x bytes.height
  // The labels in the image's own pixels, and the same in the resampled
  // image, in the project's order.
  std::vector<Point> labels;
  std::vector<Point> points;

  // A position in the image as read to one in the resampled image, and back.
  [[nodiscard]] double to_ground_x(double x) const noexcept {
    return x * static_cast<double>(bytes.width) / static_cast<double>(width);
  }
  [[nodiscard]] double to_ground_y(double y) const noexcept {
    return y * static_cast<double>(bytes.height) / static_cast<double>(height);
  }
  [[nodiscard]] double from_ground_x(double x) const noexcept {
    return x * static_cast<double>(width) / static_cast<double>(bytes.width);
  }
  [[nodiscard]] double from_ground_y(double y) const noexcept {
    return y * static_cast<double>(height) / static_cast<double>(bytes.height);
  }
};

// Reads the image's file (image.resolved) and resamples it to chips of
// `pixels` over `metres`. Throws std::runtime_error naming the file when it
// was not found or cannot be read, and when the image has no ground size and
// gsd is not given.
GroundImage load_ground_image(const ProjectImage& image, double metres, std::int64_t pixels,
                              std::optional<double> gsd);

// load_ground_image for each image of a list, on a few threads: the images
// are read ahead of the one asked for - never more than the threads at a
// time - and handed out in the list's order, so that the next is being read
// while the networks are over this one. The images must outlive the loader.
class GroundImageLoader {
 public:
  // threads 0: as many as the machine has cores, at most 4.
  GroundImageLoader(std::vector<const ProjectImage*> images, double metres, std::int64_t pixels,
                    std::optional<double> gsd, std::size_t threads = 0);
  ~GroundImageLoader();
  GroundImageLoader(const GroundImageLoader&) = delete;
  GroundImageLoader& operator=(const GroundImageLoader&) = delete;

  // The next image of the list: what load_ground_image returns for it, or
  // what it throws - for that image, whatever became of those read ahead.
  // Throws std::logic_error past the end of the list.
  GroundImage next();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Proposals made on the resampled image, at their places in the image's own
// pixels.
std::vector<Proposal> in_image(const GroundImage& image, std::span<const Proposal> proposals);

// The proposals made on the resampled image (the highest score first) that
// stand for one object each: those inside the resampled image, each farther
// than `radius` metres on the ground from every proposal kept before it
// (radius 0: none is dropped for that); at most max_count.
std::vector<Proposal> thin(const GroundImage& image, std::span<const Proposal> proposals,
                           double radius, std::size_t max_count);

// For each proposal made on the resampled image (the highest score first),
// the label it found or -1 (match, on the image's own pixels and ground).
std::vector<std::int64_t> match_labels(const GroundImage& image,
                                       std::span<const Proposal> proposals, double match_metres);

// The bytes resampled to width x height: bilinear with antialiasing, each
// value rounded back to a whole level (engine/resize.h, run on the CPU so the
// result is the same on every machine). The same size: a copy.
Bytes resample(const Bytes& bytes, std::int64_t width, std::int64_t height);

}  // namespace mic::cascade
