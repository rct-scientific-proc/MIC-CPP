// A GeoLabeller project, as the detection cascade reads it (cascade.md, "The
// project file"): the classes, and for each image its file, its size, the
// ground it covers and its point labels. Rejected labels and labels of a
// class the project does not list are left out and counted.
//
// Positions are GeoLabeller's: pixels from the image's top-left corner, so
// pixel i covers [i, i + 1). No LibTorch, no HDF5; the JSON library stays
// out of this header.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mic::cascade {

// The project file cannot be read, or says something the cascade cannot use.
// The message names the file.
class ProjectError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct Label {
  std::int32_t class_index = 0;  // into Project::classes
  double x = 0.0;  // a fraction of the width when ProjectImage::fractional, else pixels
  double y = 0.0;
};

struct ProjectImage {
  std::string path;      // as the project names it
  std::string resolved;  // the file found for it (UTF-8); empty when none was
  std::string name;
  std::string group;
  std::int64_t original_width = 0;  // 0: unknown
  std::int64_t original_height = 0;
  std::optional<double> geodesic_width_m;
  std::optional<double> geodesic_height_m;
  std::optional<std::array<double, 6>> affine;  // affine_coeffs: a, b, c, d, e, f
  std::optional<std::int64_t> crs_epsg;
  std::vector<Label> labels;   // the ones kept, in the project's order
  std::int64_t rejected = 0;   // labels left out for review "rejected"
  std::int64_t unknown = 0;    // labels left out for a class not in the list

  // Whether label positions are fractions of the image (the original size is
  // known) or pixels.
  [[nodiscard]] bool fractional() const noexcept {
    return original_width > 0 && original_height > 0;
  }
};

struct Project {
  std::string path;
  std::vector<std::string> classes;
  std::vector<ProjectImage> images;
  std::vector<std::string> unknown_classes;  // the classes left out, sorted

  [[nodiscard]] std::int64_t rejected() const noexcept;
  [[nodiscard]] std::int64_t unknown() const noexcept;
  [[nodiscard]] std::int64_t labels() const noexcept;
};

// Reads the project file. Each image's file is looked for where the project
// says (a relative path under the project's folder), then by its file name in
// the project's folder, then in each of image_dirs in turn; resolved is left
// empty when it is in none (the caller decides what that means).
// Throws ProjectError for a file that is not a project: not JSON, no list of
// classes or images, a label without a class or a position, a class named
// hard_negative or listed twice.
Project read_project(const std::string& path, const std::vector<std::string>& image_dirs = {});

// Throws ProjectError unless each of these images of the project has a file
// of its own: it lists the ones with none (the first five), and names two
// found as one file - which is what looking a file up by its name alone does
// to two images of that name in different folders, and would train one
// image's labels on the other's pixels.
void require_image_files(const std::string& project_path,
                         std::span<const ProjectImage* const> images);
// The same for every image of the project.
void require_image_files(const Project& project);

// A label's position in pixels on the image as it was read, width x height.
std::pair<double, double> label_position(const ProjectImage& image, const Label& label,
                                         std::int64_t width, std::int64_t height);

// Ground metres across one pixel and down one, for the image read width x
// height: the geodesic size over the pixels; else, for a UTM CRS (EPSG
// 32601-32660, 32701-32760), the affine's pixel size (scaled when the image
// read is not its original size); else gsd, when given, both ways. nullopt
// when there is none.
std::optional<std::pair<double, double>> metres_per_pixel(const ProjectImage& image,
                                                          std::int64_t width,
                                                          std::int64_t height,
                                                          std::optional<double> gsd);

}  // namespace mic::cascade
