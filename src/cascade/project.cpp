#include "cascade/project.h"

#include "util/path.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <system_error>

namespace mic::cascade {

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;

[[noreturn]] void refuse(const std::string& path, const std::string& what) {
  throw ProjectError(std::format("{}: {}", path, what));
}

// A JSON number as a double; nullopt for a missing key, null or anything else.
std::optional<double> number(const Json& object, const char* key) {
  const auto found = object.find(key);
  if (found == object.end() || !found->is_number()) {
    return std::nullopt;
  }
  return found->get<double>();
}

std::string text(const Json& object, const char* key) {
  const auto found = object.find(key);
  return found != object.end() && found->is_string() ? found->get<std::string>() : std::string();
}

bool is_file(const fs::path& path) {
  std::error_code error;
  return fs::is_regular_file(path, error);
}

// Where the image's file is: see read_project.
std::string resolve(const std::string& named, const fs::path& project_dir,
                    const std::vector<std::string>& image_dirs) {
  if (named.empty()) {
    return {};
  }
  // A relative path is the project folder's, never the working directory's.
  const fs::path as_named = util::to_path(named);
  const fs::path first = as_named.is_relative() ? project_dir / as_named : as_named;
  if (is_file(first)) {
    return util::to_utf8(first);
  }
  // The name alone: a project written on another machine names paths there.
  // Both separators split it, whichever system wrote it.
  const std::size_t cut = named.find_last_of("/\\");
  const fs::path file_name = util::to_path(cut == std::string::npos ? named : named.substr(cut + 1));
  if (file_name.empty()) {
    return {};
  }
  if (is_file(project_dir / file_name)) {
    return util::to_utf8(project_dir / file_name);
  }
  for (const std::string& dir : image_dirs) {
    const fs::path candidate = util::to_path(dir) / file_name;
    if (is_file(candidate)) {
      return util::to_utf8(candidate);
    }
  }
  return {};
}

bool is_utm(std::int64_t epsg) {
  return (epsg >= 32601 && epsg <= 32660) || (epsg >= 32701 && epsg <= 32760);
}

// What a group_splits entry gives its group: a set, or no set ("none").
// Nothing at all for any other word.
std::optional<std::optional<Split>> group_choice(const std::string& word) {
  if (word == "train") {
    return std::optional(Split::train);
  }
  if (word == "validate") {
    return std::optional(Split::validate);
  }
  if (word == "test") {
    return std::optional(Split::test);
  }
  if (word == "none") {
    return std::optional<Split>();
  }
  return std::nullopt;
}

}  // namespace

std::optional<Split> set_of_group(const GroupSplits& group_splits, std::string_view group) {
  while (!group.empty() && group.front() == '/') {
    group.remove_prefix(1);
  }
  while (!group.empty() && group.back() == '/') {
    group.remove_suffix(1);
  }
  while (!group.empty()) {
    if (const auto found = group_splits.find(group); found != group_splits.end()) {
      return found->second;
    }
    const std::size_t cut = group.rfind('/');
    group = cut == std::string_view::npos ? std::string_view() : group.substr(0, cut);
  }
  return std::nullopt;
}

bool Project::gives_sets() const noexcept {
  return std::any_of(group_splits.begin(), group_splits.end(),
                     [](const auto& entry) { return entry.second.has_value(); });
}

std::int64_t Project::rejected() const noexcept {
  std::int64_t total = 0;
  for (const ProjectImage& image : images) {
    total += image.rejected;
  }
  return total;
}

std::int64_t Project::unknown() const noexcept {
  std::int64_t total = 0;
  for (const ProjectImage& image : images) {
    total += image.unknown;
  }
  return total;
}

std::int64_t Project::labels() const noexcept {
  std::int64_t total = 0;
  for (const ProjectImage& image : images) {
    total += static_cast<std::int64_t>(image.labels.size());
  }
  return total;
}

Project read_project(const std::string& path, const std::vector<std::string>& image_dirs) {
  const fs::path file = util::to_path(path);
  std::ifstream in(file, std::ios::binary);
  if (!in) {
    refuse(path, "cannot be opened");
  }
  Json root;
  try {
    root = Json::parse(std::string(std::istreambuf_iterator<char>(in), {}));
  } catch (const Json::exception& error) {
    refuse(path, std::format("not a GeoLabeller project: not JSON ({})", error.what()));
  }
  if (!root.is_object()) {
    refuse(path, "not a GeoLabeller project: not a JSON object");
  }
  const auto classes = root.find("classes");
  const auto images = root.find("images");
  if (classes == root.end() || !classes->is_array() || images == root.end() ||
      !images->is_array()) {
    refuse(path, "not a GeoLabeller project: it holds no list of classes and of images");
  }

  Project project;
  project.path = path;
  std::map<std::string, std::int32_t, std::less<>> class_index;
  for (const Json& name : *classes) {
    if (!name.is_string() || name.get<std::string>().empty()) {
      refuse(path, "a class that is not a name");
    }
    const std::string value = name.get<std::string>();
    if (value == "hard_negative") {
      refuse(path, "a class is named hard_negative, the name mic keeps for what is not a class");
    }
    if (class_index.contains(value)) {
      refuse(path, std::format("the class {} is listed twice", value));
    }
    class_index.emplace(value, static_cast<std::int32_t>(project.classes.size()));
    project.classes.push_back(value);
  }

  // Train, validate and test by group. As GeoLabeller reads it: a member that
  // is not an object says nothing, and nor does an entry that is not one of
  // the four words.
  if (const auto sets = root.find("group_splits"); sets != root.end() && sets->is_object()) {
    for (const auto& [group, value] : sets->items()) {
      const auto choice = value.is_string() ? group_choice(value.get<std::string>())
                                            : std::nullopt;
      if (choice) {
        project.group_splits.emplace(group, *choice);
      } else {
        project.unread_group_splits.push_back(group);
      }
    }
  }

  const fs::path project_dir = file.parent_path();
  std::set<std::string> unknown_classes;
  for (std::size_t i = 0; i < images->size(); ++i) {
    const Json& entry = (*images)[i];
    if (!entry.is_object()) {
      refuse(path, std::format("image {} is not a JSON object", i + 1));
    }
    ProjectImage image;
    image.path = text(entry, "path");
    image.name = text(entry, "name");
    image.group = text(entry, "group");
    image.set = set_of_group(project.group_splits, image.group);
    const std::string where =
        std::format("image {} ({})", i + 1, image.path.empty() ? image.name : image.path);
    if (image.path.empty()) {
      refuse(path, std::format("{} has no path", where));
    }
    const auto size = [&](const char* key) -> std::int64_t {
      const std::optional<double> value = number(entry, key);
      if (!value || *value <= 0.0) {
        return 0;
      }
      if (!std::isfinite(*value) || *value != std::floor(*value) || *value > 2147483647.0) {
        refuse(path, std::format("{}: {} is not an image size", where, key));
      }
      return static_cast<std::int64_t>(*value);
    };
    image.original_width = size("original_width");
    image.original_height = size("original_height");
    const auto extent = [&](const char* key) -> std::optional<double> {
      const std::optional<double> value = number(entry, key);
      return value && std::isfinite(*value) && *value > 0.0 ? value : std::nullopt;
    };
    image.geodesic_width_m = extent("geodesic_width_m");
    image.geodesic_height_m = extent("geodesic_height_m");
    if (const auto affine = entry.find("affine_coeffs");
        affine != entry.end() && affine->is_array() && affine->size() == 6) {
      std::array<double, 6> values{};
      bool good = true;
      for (std::size_t k = 0; k < 6; ++k) {
        good = good && (*affine)[k].is_number() && std::isfinite((*affine)[k].get<double>());
        values[k] = good ? (*affine)[k].get<double>() : 0.0;
      }
      if (good) {
        image.affine = values;
      }
    }
    if (const auto epsg = entry.find("crs_epsg"); epsg != entry.end() && epsg->is_number_integer()) {
      image.crs_epsg = epsg->get<std::int64_t>();
    }

    if (const auto labels = entry.find("labels"); labels != entry.end() && !labels->is_null()) {
      if (!labels->is_array()) {
        refuse(path, std::format("{}: its labels are not a list", where));
      }
      for (std::size_t k = 0; k < labels->size(); ++k) {
        const Json& data = (*labels)[k];
        const std::string label_where = std::format("{}, label {}", where, k + 1);
        if (!data.is_object()) {
          refuse(path, std::format("{} is not a JSON object", label_where));
        }
        const auto class_name = data.find("class_name");
        if (class_name == data.end() || !class_name->is_string()) {
          refuse(path, std::format("{} has no class_name", label_where));
        }
        // GeoLabeller writes pixel_x and pixel_y; older files wrote x and y.
        const auto coordinate = [&](const char* key, const char* old_key) {
          std::optional<double> value = number(data, key);
          if (!value) {
            value = number(data, old_key);
          }
          if (!value || !std::isfinite(*value)) {
            refuse(path, std::format("{} has no {}", label_where, key));
          }
          return *value;
        };
        const double x = coordinate("pixel_x", "x");
        const double y = coordinate("pixel_y", "y");
        if (text(data, "review") == "rejected") {
          ++image.rejected;
          continue;
        }
        const std::string name = class_name->get<std::string>();
        const auto known = class_index.find(name);
        if (known == class_index.end()) {
          ++image.unknown;
          unknown_classes.insert(name);
          continue;
        }
        image.labels.push_back({known->second, x, y});
      }
    }
    image.resolved = resolve(image.path, project_dir, image_dirs);
    project.images.push_back(std::move(image));
  }
  project.unknown_classes.assign(unknown_classes.begin(), unknown_classes.end());
  return project;
}

void require_image_files(const std::string& project_path,
                         std::span<const ProjectImage* const> images) {
  std::vector<std::string> missing;
  for (const ProjectImage* const image : images) {
    if (image->resolved.empty()) {
      missing.push_back(image->path);
    }
  }
  if (!missing.empty()) {
    std::string list;
    for (std::size_t i = 0; i < missing.size() && i < 5; ++i) {
      list += "\n  " + missing[i];
    }
    if (missing.size() > 5) {
      list += std::format("\n  and {} more", missing.size() - 5);
    }
    throw ProjectError(std::format(
        "{}: {} of its images are not where it says, nor beside it, nor in any --images "
        "folder:{}",
        project_path, missing.size(), list));
  }
  // One file under two spellings is still one file.
  std::map<std::string, const ProjectImage*> by_file;
  for (const ProjectImage* const image : images) {
    std::error_code error;
    const fs::path whole = fs::canonical(util::to_path(image->resolved), error);
    const std::string key = error ? image->resolved : util::to_utf8(whole);
    const auto [found, fresh] = by_file.emplace(key, image);
    if (!fresh && found->second->path != image->path) {
      throw ProjectError(std::format(
          "{}: two of its images are found as one file, {}:\n  {}\n  {}\nan image that is "
          "not where the project says is looked up by its file name alone, which these two "
          "share; put each where the project names it, or give them different names",
          project_path, image->resolved, found->second->path, image->path));
    }
  }
}

void require_image_files(const Project& project) {
  std::vector<const ProjectImage*> images;
  images.reserve(project.images.size());
  for (const ProjectImage& image : project.images) {
    images.push_back(&image);
  }
  require_image_files(project.path, images);
}

std::pair<double, double> label_position(const ProjectImage& image, const Label& label,
                                         std::int64_t width, std::int64_t height) {
  if (image.fractional()) {
    return {label.x * static_cast<double>(width), label.y * static_cast<double>(height)};
  }
  return {label.x, label.y};
}

std::optional<std::pair<double, double>> metres_per_pixel(const ProjectImage& image,
                                                          std::int64_t width,
                                                          std::int64_t height,
                                                          std::optional<double> gsd) {
  if (width > 0 && height > 0 && image.geodesic_width_m && image.geodesic_height_m) {
    return std::pair{*image.geodesic_width_m / static_cast<double>(width),
                     *image.geodesic_height_m / static_cast<double>(height)};
  }
  if (width > 0 && height > 0 && image.affine && image.crs_epsg && is_utm(*image.crs_epsg)) {
    const std::array<double, 6>& a = *image.affine;
    // The affine's pixel is the original's: the same ground over another
    // number of pixels when the image read is not that size.
    const double across = image.original_width > 0
                              ? static_cast<double>(image.original_width) / static_cast<double>(width)
                              : 1.0;
    const double down = image.original_height > 0 ? static_cast<double>(image.original_height) /
                                                        static_cast<double>(height)
                                                  : 1.0;
    const double pixel_x = std::abs(a[0]) * across;
    const double pixel_y = std::abs(a[4]) * down;
    if (pixel_x > 0.0 && pixel_y > 0.0) {
      return std::pair{pixel_x, pixel_y};
    }
  }
  if (gsd && *gsd > 0.0 && std::isfinite(*gsd)) {
    return std::pair{*gsd, *gsd};
  }
  return std::nullopt;
}

}  // namespace mic::cascade
