// The detection cascade's rules (cascade.md), each against what the kit's
// oracle (tests/kit/oracle_cascade.cpp) made of the same inputs: how a
// GeoLabeller project is read, the set its group_splits gives each image, the
// ground an image covers and the size it is resampled to, the stretch to
// bytes, the splits, the Gaussian radius, chips,
// the detector's targets, proposals and their thinning, matching and the
// numbers over every threshold, and the rows mining makes.
//
//   mic_cascade_test <fixtures>
//
// The directory is the one mic_make_fixtures wrote: cascade/cascade_cases.json
// and .h5 (tests/kit/cascade_fixtures.cpp has their layout) and the projects
// under cascade/. Nothing here trains: tests/cli_test.cpp runs the commands.
// Positions and pixel values must match exactly - the oracle works them out
// in the same order of operations - except where a sum is involved, which
// must match to rounding.
#include "cascade/detector_file.h"
#include "cascade/ground.h"
#include "cascade/heatmap.h"
#include "cascade/match.h"
#include "cascade/mine.h"
#include "cascade/project.h"
#include "cascade/raster.h"
#include "cascade/train.h"
#include "data/snippet_file.h"
#include "h5/h5.h"
#include "image/image.h"
#include "util/path.h"
#include "util/rng.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace h5 = mic::h5;
namespace cascade = mic::cascade;
using Json = nlohmann::json;
using mic::util::to_path;
using mic::util::to_utf8;

int failures = 0;
int checks = 0;

void expect(bool condition, const std::string& what) {
  ++checks;
  if (!condition) {
    ++failures;
    std::cout << "FAIL " << what << '\n';
  }
}

template <class Error, class Action>
void expect_error(Action&& action, const std::string& text, const std::string& what) {
  try {
    action();
    expect(false, what + ": no error");
  } catch (const Error& error) {
    expect(std::string(error.what()).find(text) != std::string::npos,
           std::format("{}: error '{}' does not mention '{}'", what, error.what(), text));
  } catch (const std::exception& error) {
    expect(false, std::format("{}: another kind of error: {}", what, error.what()));
  }
}

bool close(double a, double b, double slack) {
  return std::abs(a - b) <= slack * std::max(1.0, std::abs(b));
}

template <class T>
std::vector<T> read_array(const h5::File& file, const std::string& name, hid_t type,
                          std::vector<hsize_t>* shape = nullptr) {
  const h5::Dataset dataset = h5::open_dataset(file.get(), name);
  const h5::DatasetInfo info = h5::describe(dataset);
  std::vector<T> out(static_cast<std::size_t>(info.element_count()));
  if (!out.empty()) {
    h5::read_all(dataset, type, out.data());
  }
  if (shape != nullptr) {
    *shape = info.shape;
  }
  return out;
}

const char* split_text(cascade::Split split) { return cascade::split_name(split); }

// The split of each image, in the order given, as detect-train gives them:
// paths in byte order, the drawn splits handed out along it.
std::vector<cascade::Split> splits_by_path(const std::vector<std::string>& paths,
                                           const std::array<double, 3>& shares,
                                           std::uint64_t seed, std::vector<std::size_t>* order) {
  std::vector<std::size_t> by_path(paths.size());
  for (std::size_t i = 0; i < paths.size(); ++i) {
    by_path[i] = i;
  }
  std::stable_sort(by_path.begin(), by_path.end(),
                   [&](std::size_t a, std::size_t b) { return paths[a] < paths[b]; });
  const std::vector<cascade::Split> drawn = cascade::assign_splits(paths.size(), shares, seed);
  std::vector<cascade::Split> out(paths.size());
  for (std::size_t i = 0; i < paths.size(); ++i) {
    out[by_path[i]] = drawn[i];
  }
  if (order != nullptr) {
    *order = by_path;
  }
  return out;
}

// ---- projects ---------------------------------------------------------------------------

void check_project(const fs::path& fixtures, const std::string& key, const Json& spec) {
  const fs::path file = fixtures / to_path(spec.at("file").get<std::string>());
  std::vector<std::string> dirs;
  for (const Json& dir : spec.at("images_folders")) {
    dirs.push_back(to_utf8(fixtures / to_path(dir.get<std::string>())));
  }
  const cascade::Project project = cascade::read_project(to_utf8(file), dirs);
  expect(project.classes == spec.at("classes").get<std::vector<std::string>>(),
         key + ": the classes");
  // A project without group_splits gives no sets, and no image is in one.
  expect(!project.gives_sets() && project.group_splits.empty() &&
             std::none_of(project.images.begin(), project.images.end(),
                          [](const cascade::ProjectImage& image) { return image.set.has_value(); }),
         key + ": no sets by group");
  const Json& images = spec.at("images");
  expect(project.images.size() == images.size(),
         std::format("{}: {} images, expected {}", key, project.images.size(), images.size()));
  if (project.images.size() != images.size()) {
    return;
  }
  const std::optional<double> gsd =
      spec.at("gsd").is_null() ? std::nullopt : std::optional(spec.at("gsd").get<double>());
  std::vector<std::pair<double, std::int64_t>> pairs;
  if (spec.contains("pairs")) {
    for (const Json& pair : spec.at("pairs")) {
      pairs.emplace_back(pair.at(0).get<double>(), pair.at(1).get<std::int64_t>());
    }
  } else {
    pairs.emplace_back(spec.at("design").at("metres").get<double>(),
                       spec.at("design").at("pixels").get<std::int64_t>());
  }
  std::vector<std::string> paths;
  for (std::size_t i = 0; i < images.size(); ++i) {
    const Json& want = images[i];
    const cascade::ProjectImage& image = project.images[i];
    const std::string what = std::format("{} image {} ({})", key, i,
                                          want.at("name").get<std::string>());
    paths.push_back(image.path);
    expect(image.path == want.at("path").get<std::string>(),
           std::format("{}: path '{}', expected '{}'", what, image.path,
                       want.at("path").get<std::string>()));
    const fs::path expected_file = fixtures / to_path(want.at("file").get<std::string>());
    std::error_code error;
    expect(!image.resolved.empty() &&
               fs::equivalent(to_path(image.resolved), expected_file, error),
           std::format("{}: found at '{}', expected {} ({})", what, image.resolved,
                       to_utf8(expected_file), want.at("found").get<std::string>()));
    if (image.resolved.empty()) {
      continue;
    }
    expect(image.rejected == want.at("rejected").get<std::int64_t>() &&
               image.unknown == want.at("unknown_class").get<std::int64_t>(),
           std::format("{}: {} rejected and {} unknown, expected {} and {}", what,
                       image.rejected, image.unknown, want.at("rejected").get<std::int64_t>(),
                       want.at("unknown_class").get<std::int64_t>()));
    expect(image.fractional() == (want.at("labels_as").get<std::string>() == "fractions"),
           what + ": labels as " + want.at("labels_as").get<std::string>());

    const mic::image::Scene scene = mic::image::read(image.resolved);
    const auto width = want.at("width").get<std::int64_t>();
    const auto height = want.at("height").get<std::int64_t>();
    expect(scene.width == width && scene.height == height &&
               scene.channels == want.at("bands").get<std::int64_t>() &&
               mic::data::pixel_type_name(scene.type) == want.at("dtype").get<std::string>(),
           what + ": size, bands and type");

    const Json& labels = want.at("labels");
    expect(image.labels.size() == labels.size(),
           std::format("{}: {} labels, expected {}", what, image.labels.size(), labels.size()));
    for (std::size_t k = 0; k < image.labels.size() && k < labels.size(); ++k) {
      const auto [x, y] = cascade::label_position(image, image.labels[k], width, height);
      expect(close(x, labels[k].at("x").get<double>(), 1e-12) &&
                 close(y, labels[k].at("y").get<double>(), 1e-12) &&
                 image.labels[k].class_index == labels[k].at("class").get<std::int32_t>(),
             std::format("{}: label {} at ({}, {}) class {}, expected {}", what, k, x, y,
                         image.labels[k].class_index, labels[k].dump()));
    }

    // The ground.
    const Json& ground = want.at("ground");
    const auto found = cascade::metres_per_pixel(image, width, height, std::nullopt);
    if (ground.at("metres_per_pixel").is_null()) {
      expect(!found, what + ": no ground size without --gsd");
      expect_error<std::runtime_error>(
          [&] { (void)cascade::load_ground_image(image, 12.0, 24, std::nullopt); }, image.path,
          what + ": an image without ground size and no --gsd");
    } else {
      const auto mpp = ground.at("metres_per_pixel").get<std::array<double, 2>>();
      expect(found && close(found->first, mpp[0], 1e-12) && close(found->second, mpp[1], 1e-12),
             std::format("{}: metres a pixel {}, expected {}", what,
                         found ? std::format("{} x {}", found->first, found->second) : "none",
                         ground.at("metres_per_pixel").dump()));
    }
    const auto metres = cascade::metres_per_pixel(image, width, height, gsd);
    if (!metres) {
      expect(false, what + ": no ground size with the project's --gsd");
      continue;
    }
    if (ground.contains("with_gsd")) {
      const auto mpp = ground.at("with_gsd").get<std::array<double, 2>>();
      expect(metres->first == mpp[0] && metres->second == mpp[1], what + ": --gsd both ways");
    }
    const Json& resampled = want.at("resampled");
    for (const Json& r : resampled) {
      const auto [w, h] =
          cascade::resampled_size(width, height, metres->first, metres->second,
                                  r.at("metres").get<double>(), r.at("pixels").get<std::int64_t>());
      expect(w == r.at("width").get<std::int64_t>() && h == r.at("height").get<std::int64_t>(),
             std::format("{}: {} px over {} m resampled to {} x {}, expected {} x {}{}", what,
                         r.at("pixels").get<std::int64_t>(), r.at("metres").get<double>(), w, h,
                         r.at("width").get<std::int64_t>(), r.at("height").get<std::int64_t>(),
                         r.at("tie").get<bool>() ? " (a tie)" : ""));
    }

    // The image at the first pair's ground resolution, its labels moved with it.
    const cascade::GroundImage g =
        cascade::load_ground_image(image, pairs[0].first, pairs[0].second, gsd);
    const Json& first = resampled.at(0);
    expect(g.width == width && g.height == height && g.metres_x == metres->first &&
               g.metres_y == metres->second &&
               g.bytes.width == first.at("width").get<std::int64_t>() &&
               g.bytes.height == first.at("height").get<std::int64_t>() &&
               g.bytes.channels == want.at("bands").get<std::int64_t>() &&
               g.bytes.values.size() ==
                   static_cast<std::size_t>(g.bytes.width * g.bytes.height * g.bytes.channels),
           what + ": the ground image's sizes");
    bool moved = g.labels.size() == image.labels.size() && g.points.size() == g.labels.size();
    for (std::size_t k = 0; moved && k < g.labels.size(); ++k) {
      const auto [x, y] = cascade::label_position(image, image.labels[k], width, height);
      moved = g.labels[k].x == x && g.labels[k].y == y &&
              g.points[k].x == x * static_cast<double>(g.bytes.width) / static_cast<double>(width) &&
              g.points[k].y == y * static_cast<double>(g.bytes.height) / static_cast<double>(height) &&
              g.points[k].class_index == image.labels[k].class_index;
    }
    expect(moved, what + ": the labels on the ground image");
  }

  for (const Json& s : spec.at("splits")) {
    const auto shares = s.at("split").get<std::array<double, 3>>();
    const auto seed = s.at("seed").get<std::uint64_t>();
    const std::vector<cascade::Split> got = splits_by_path(paths, shares, seed, nullptr);
    std::vector<std::string> names;
    for (const cascade::Split split : got) {
      names.emplace_back(split_text(split));
    }
    expect(names == s.at("expected").get<std::vector<std::string>>(),
           std::format("{}: the splits for {} seed {}", key, s.at("split").dump(), seed));
  }
}

// A project's images through the loader that reads them ahead on threads:
// in the list's order whatever the thread count, each as load_ground_image
// gives it; an image that cannot be read throws at its own place and the
// ones after it still come; one past the last is refused; a loader dropped
// with images unread stops.
void check_loader(const fs::path& fixtures, const Json& spec) {
  const fs::path file = fixtures / to_path(spec.at("file").get<std::string>());
  const cascade::Project project = cascade::read_project(to_utf8(file), {});
  const std::size_t n = project.images.size();
  if (n < 4) {
    expect(false, "the loader: a project of at least four images");
    return;
  }
  std::vector<cascade::GroundImage> plain;
  std::vector<const cascade::ProjectImage*> all;
  for (const cascade::ProjectImage& image : project.images) {
    plain.push_back(cascade::load_ground_image(image, 12.0, 24, std::nullopt));
    all.push_back(&image);
  }
  const auto same = [](const cascade::GroundImage& a, const cascade::GroundImage& b) {
    bool equal = a.width == b.width && a.height == b.height && a.metres_x == b.metres_x &&
                 a.metres_y == b.metres_y && a.bytes.width == b.bytes.width &&
                 a.bytes.height == b.bytes.height && a.bytes.channels == b.bytes.channels &&
                 a.bytes.values == b.bytes.values && a.labels.size() == b.labels.size() &&
                 a.points.size() == b.points.size();
    for (std::size_t k = 0; equal && k < a.labels.size(); ++k) {
      equal = a.labels[k].x == b.labels[k].x && a.labels[k].y == b.labels[k].y &&
              a.labels[k].class_index == b.labels[k].class_index &&
              a.points[k].x == b.points[k].x && a.points[k].y == b.points[k].y;
    }
    return equal;
  };
  for (const std::size_t threads : {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{64}}) {
    cascade::GroundImageLoader loader(all, 12.0, 24, std::nullopt, threads);
    std::size_t right = 0;
    for (std::size_t i = 0; i < n; ++i) {
      right += same(loader.next(), plain[i]) ? 1 : 0;
    }
    expect(right == n, std::format("the loader on {} threads: {} of {} images as they are read "
                                   "one by one, in order",
                                   threads, right, n));
    try {
      (void)loader.next();
      expect(false, "the loader: one past the last image is refused");
    } catch (const std::logic_error&) {
      expect(true, "the loader: one past the last image is refused");
    }
  }
  // The second image is not there.
  cascade::ProjectImage missing = project.images[1];
  missing.path = "not_there.tif";
  missing.resolved = to_utf8(fixtures / "cascade" / "not_there.tif");
  std::vector<const cascade::ProjectImage*> holed = all;
  holed[1] = &missing;
  for (const std::size_t threads : {std::size_t{1}, std::size_t{4}}) {
    cascade::GroundImageLoader loader(holed, 12.0, 24, std::nullopt, threads);
    const std::string on = std::format("the loader on {} threads, an image that is not there", threads);
    expect(same(loader.next(), plain[0]), on + ": the image before it");
    expect_error<std::runtime_error>([&] { (void)loader.next(); }, "not_there.tif",
                                     on + ": thrown at its own place");
    expect(same(loader.next(), plain[2]) && same(loader.next(), plain[3]),
           on + ": the images after it");
  }
  // Dropped before every image was asked for, and before any was.
  {
    cascade::GroundImageLoader loader(all, 12.0, 24, std::nullopt, 2);
    expect(same(loader.next(), plain[0]), "the loader: dropped after one image");
  }
  {
    const cascade::GroundImageLoader loader(all, 12.0, 24, std::nullopt, 3);
  }
  {
    const cascade::GroundImageLoader none({}, 12.0, 24, std::nullopt);
  }
  expect(true, "the loader: dropped with images unread");
}

void check_refusals(const fs::path& fixtures, const Json& refusals) {
  for (const Json& refusal : refusals) {
    cascade::TrainOptions options;
    options.project = to_utf8(fixtures / to_path(refusal.at("file").get<std::string>()));
    options.metres = 12.0;
    options.pixels = 24;
    options.tile = 128;
    options.dry_run = true;
    options.progress = false;
    std::ostringstream log;
    expect_error<cascade::ProjectError>(
        [&] { (void)cascade::run_detect_train(options, log); },
        refusal.at("names").get<std::string>(), refusal.at("why").get<std::string>());
  }
}

// ---- sets by group ------------------------------------------------------------------------

std::string set_text(const std::optional<cascade::Split>& set) {
  return set ? cascade::split_name(*set) : "none";
}

std::optional<cascade::Split> set_named(const std::string& name) {
  return name == "train"      ? std::optional(cascade::Split::train)
         : name == "validate" ? std::optional(cascade::Split::validate)
         : name == "test"     ? std::optional(cascade::Split::test)
                              : std::nullopt;
}

// The kit's two projects with a group_splits: each image's set as the kit's
// reading of GeoLabeller's rule has it, and the entries that say nothing.
void check_sets(const fs::path& fixtures, const Json& sets) {
  for (const auto& [key, spec] : sets.items()) {
    const fs::path file = fixtures / to_path(spec.at("file").get<std::string>());
    const cascade::Project project = cascade::read_project(to_utf8(file));
    const Json& images = spec.at("images");
    expect(project.images.size() == images.size(),
           std::format("sets {}: {} images, expected {}", key, project.images.size(),
                       images.size()));
    for (std::size_t i = 0; i < project.images.size() && i < images.size(); ++i) {
      const cascade::ProjectImage& image = project.images[i];
      const Json& want = images[i];
      const std::string group = want.at("group").is_string() ? want.at("group").get<std::string>()
                                                              : std::string();
      expect(image.path == want.at("path").get<std::string>() && image.group == group,
             std::format("sets {} image {}: path '{}' and group '{}'", key, i, image.path,
                         image.group));
      expect(set_text(image.set) == want.at("set").get<std::string>(),
             std::format("sets {} image {} in group {}: {}, expected {}", key, i,
                         want.at("group").dump(), set_text(image.set),
                         want.at("set").get<std::string>()));
    }
    // The entries: each that is one of the four words, as written; the rest
    // passed over and named.
    std::size_t words = 0;
    for (const auto& [group, value] : spec.at("group_splits").items()) {
      const bool word = value.is_string() &&
                        (value == "train" || value == "validate" || value == "test" ||
                         value == "none");
      if (!word) {
        expect(!project.group_splits.contains(group),
               std::format("sets {}: the entry of '{}' says nothing", key, group));
        continue;
      }
      ++words;
      const auto found = project.group_splits.find(group);
      expect(found != project.group_splits.end() &&
                 found->second == set_named(value.get<std::string>()),
             std::format("sets {}: the entry of '{}' is {}", key, group, value.dump()));
    }
    expect(project.group_splits.size() == words,
           std::format("sets {}: {} entries read, expected {}", key, project.group_splits.size(),
                       words));
    std::vector<std::string> unread = project.unread_group_splits;
    std::sort(unread.begin(), unread.end());
    auto want_unread = spec.at("unread").get<std::vector<std::string>>();
    std::sort(want_unread.begin(), want_unread.end());
    expect(unread == want_unread, std::format("sets {}: the entries that say nothing", key));
    expect(project.gives_sets(), std::format("sets {}: the project gives sets", key));
  }

  // The rule by itself.
  using cascade::Split;
  const cascade::GroupSplits splits{{"a", Split::train}, {"a/b", std::nullopt}};
  expect(cascade::set_of_group(splits, "a") == Split::train &&
             cascade::set_of_group(splits, "a/c/d") == Split::train &&
             !cascade::set_of_group(splits, "a/b") && !cascade::set_of_group(splits, "a/b/c") &&
             !cascade::set_of_group(splits, "b") && !cascade::set_of_group(splits, "") &&
             !cascade::set_of_group(splits, "///") && !cascade::set_of_group({}, "a"),
         "set_of_group: an entry, the group above, none, no entry, no group");
  cascade::Project project;
  expect(!project.gives_sets(), "a project with no group_splits gives no sets");
  project.group_splits = {{"a", std::nullopt}};
  expect(!project.gives_sets(), "a project whose group_splits says only none gives no sets");
  project.group_splits = splits;
  expect(project.gives_sets(), "a project whose group_splits names a set gives sets");
}

// detect-train on the kit's scenes in groups, as a dry run: the sets are the
// project's, an image in no set has no part, and --split beside them is
// refused until --ignore-group-splits says which is meant.
void check_sets_dry_run(const fs::path& fixtures, const Json& spec) {
  cascade::TrainOptions options;
  options.project = to_utf8(fixtures / to_path(spec.at("file").get<std::string>()));
  options.metres = 12.0;
  options.pixels = 24;
  options.tile = 128;
  options.dry_run = true;
  options.progress = false;
  const Json& counts = spec.at("counts");
  const auto count = [&](const char* set, const char* what) {
    return counts.at(set).at(what).get<std::int64_t>();
  };
  {
    std::ostringstream log;
    const cascade::TrainResult result = cascade::run_detect_train(options, log);
    expect(result.by_group && result.left_out == count("none", "images") &&
               result.images == std::array<std::int64_t, 3>{count("train", "images"),
                                                            count("validate", "images"),
                                                            count("test", "images")} &&
               result.objects == std::array<std::int64_t, 3>{count("train", "labels"),
                                                             count("validate", "labels"),
                                                             count("test", "labels")},
           std::format("the scenes in groups: {} train, {} validate, {} test, {} left out",
                       result.images[0], result.images[1], result.images[2], result.left_out));
  }
  options.split = std::array<double, 3>{70.0, 15.0, 15.0};
  {
    std::ostringstream log;
    expect_error<std::invalid_argument>([&] { (void)cascade::run_detect_train(options, log); },
                                        "--ignore-group-splits",
                                        "--split beside a project's group_splits");
  }
  options.ignore_group_splits = true;
  for (const Json& dealt : spec.at("dealt")) {
    options.split = dealt.at("split").get<std::array<double, 3>>();
    options.seed = dealt.at("seed").get<std::uint64_t>();
    std::ostringstream log;
    const cascade::TrainResult result = cascade::run_detect_train(options, log);
    const Json& want = dealt.at("counts");
    expect(!result.by_group && result.left_out == 0 &&
               result.images == std::array<std::int64_t, 3>{want.at("train").get<std::int64_t>(),
                                                            want.at("validate").get<std::int64_t>(),
                                                            want.at("test").get<std::int64_t>()},
           std::format("the scenes in groups, dealt at {} seed {}: {} train, {} validate, {} "
                       "test",
                       dealt.at("split").dump(), options.seed, result.images[0],
                       result.images[1], result.images[2]));
  }
}

// Where an image goes once a detector is trained: the project's "none"
// first, then what the detector was trained with, then the project's set.
void check_image_splits() {
  using cascade::Split;
  using Sets = std::vector<std::optional<Split>>;
  using List = std::vector<std::size_t>;
  cascade::Project project;
  project.path = "p.geolabel";
  const auto add = [&](const char* path, std::optional<Split> set) {
    cascade::ProjectImage image;
    image.path = path;
    image.set = set;
    project.images.push_back(image);
  };
  add("kept.tif", Split::train);      // 0: the detector's train, and the project's
  add("moved.tif", Split::test);      // 1: the detector's train, the project's test
  add("dropped.tif", std::nullopt);   // 2: the detector's validate, in no set of the project's
  add("new.tif", Split::validate);    // 3: not the detector's, the project's validate
  add("new_none.tif", std::nullopt);  // 4: not the detector's, in no set
  project.group_splits = {{"g", Split::train}};
  cascade::DetectorMeta meta;
  meta.splits = {{"kept.tif", Split::train},
                 {"moved.tif", Split::train},
                 {"dropped.tif", Split::validate},
                 {"gone.tif", Split::test}};
  const std::optional<Split> none;

  for (const std::optional<Split>& new_split : {none, std::optional(Split::test)}) {
    const cascade::ImageSplits sets = cascade::image_splits(project, meta, true, new_split);
    expect(sets.split == Sets{Split::train, Split::train, none, Split::validate, none} &&
               sets.in_no_set == List{2, 4} && sets.by_project == List{3} &&
               sets.moved == List{1} && sets.unnamed.empty(),
           std::format("image_splits by group{}", new_split ? ", a new split given" : ""));
    const std::string notes = sets.notes(project, "det.h5");
    expect(notes.find("left out: 2 of 5\n") != std::string::npos &&
               notes.find("images det.h5 was not trained with, in the set the project gives "
                          "their group: 1\n") != std::string::npos &&
               notes.find("another set than det.h5 was trained with: 1.") != std::string::npos &&
               notes.find("moved.tif: train, the project says test") != std::string::npos &&
               notes.find("kept.tif") == std::string::npos,
           "image_splits by group: the notes: " + notes);
  }
  // Without the project's sets - not asked for, or not given - the detector's
  // file alone says, and the new split for what it does not name.
  for (int pass = 0; pass < 3; ++pass) {
    cascade::Project plain = project;
    if (pass == 1) {
      plain.group_splits.clear();
    } else if (pass == 2) {
      plain.group_splits = {{"g", none}};  // "none" alone gives no sets
    }
    const bool use = pass != 0;
    const std::string what = std::format("image_splits without sets (pass {})", pass);
    const cascade::ImageSplits refused = cascade::image_splits(plain, meta, use, none);
    expect(refused.split == Sets{Split::train, Split::train, Split::validate, none, none} &&
               refused.unnamed == List{3, 4} && refused.in_no_set.empty() &&
               refused.by_project.empty() && refused.moved.empty() &&
               refused.notes(plain, "det.h5").empty(),
           what + ": the images the detector does not name");
    const cascade::ImageSplits placed = cascade::image_splits(plain, meta, use, Split::test);
    expect(placed.split ==
                   Sets{Split::train, Split::train, Split::validate, Split::test, Split::test} &&
               placed.unnamed.empty() && placed.in_no_set.empty() && placed.moved.empty(),
           what + ": the new split");
  }
}

// ---- stretch, splits, radius, chips ------------------------------------------------------

void check_stretch(const fs::path& fixtures, const h5::File& h5, const Json& cases) {
  for (const Json& c : cases) {
    const std::string name = c.at("h5").get<std::string>();
    std::vector<hsize_t> shape;
    const auto values = read_array<double>(h5, name + "/values", H5T_NATIVE_DOUBLE, &shape);
    const auto expected = read_array<std::uint8_t>(h5, name + "/expected", H5T_NATIVE_UINT8);
    if (shape.size() != 3 || expected.size() != values.size()) {
      expect(false, name + ": the arrays' shapes");
      continue;
    }
    const auto pixels = static_cast<std::size_t>(shape[0] * shape[1]);
    const auto bands = static_cast<std::size_t>(shape[2]);
    const auto lo = c.at("lo").get<std::vector<double>>();
    const auto hi = c.at("hi").get<std::vector<double>>();
    for (std::size_t b = 0; b < bands; ++b) {
      std::vector<double> band(pixels);
      std::vector<double> sorted;
      for (std::size_t i = 0; i < pixels; ++i) {
        band[i] = values[i * bands + b];
        if (!std::isnan(band[i])) {
          sorted.push_back(band[i]);
        }
      }
      std::sort(sorted.begin(), sorted.end());
      const double p2 = cascade::percentile(sorted, 2.0);
      const double p98 = cascade::percentile(sorted, 98.0);
      expect(close(p2, lo[b], 1e-12) && close(p98, hi[b], 1e-12),
             std::format("{} band {}: percentiles {} and {}, expected {} and {}", name, b, p2,
                         p98, lo[b], hi[b]));
      std::vector<std::uint8_t> out(pixels);
      cascade::stretch_band(band, out);
      std::size_t wrong = 0;
      for (std::size_t i = 0; i < pixels; ++i) {
        wrong += out[i] != expected[i * bands + b] ? 1 : 0;
      }
      expect(wrong == 0, std::format("{} band {}: {} of {} values stretched wrong", name, b,
                                     wrong, pixels));
    }
    // The file itself, through the reader.
    const mic::image::Scene scene =
        mic::image::read(to_utf8(fixtures / to_path(c.at("file").get<std::string>())));
    const cascade::Bytes bytes = cascade::to_bytes(scene);
    expect(bytes.values == expected, name + ": the file read and turned to bytes");
  }
}

// The stretch finds its two percentiles without sorting the band, and for
// 16-bit values from a count of each: both must give, byte for byte, what
// the rule says worked out the long way - sort, two percentiles, the formula.
void check_stretch_shortcuts() {
  const auto plain = [](const std::vector<double>& band) {
    std::vector<double> sorted;
    for (const double v : band) {
      if (!std::isnan(v)) {
        sorted.push_back(v);
      }
    }
    std::sort(sorted.begin(), sorted.end());
    std::vector<std::uint8_t> out(band.size(), 0);
    if (sorted.empty()) {
      return out;
    }
    const double lo = cascade::percentile(sorted, 2.0);
    const double hi = cascade::percentile(sorted, 98.0);
    for (std::size_t i = 0; i < band.size(); ++i) {
      const double v = band[i];
      if (std::isnan(v)) {
        out[i] = 0;
      } else if (!(hi > lo)) {
        out[i] = v <= lo ? 0 : 255;
      } else {
        out[i] = static_cast<std::uint8_t>(
            std::clamp(std::nearbyint(255.0 * (v - lo) / (hi - lo)), 0.0, 255.0));
      }
    }
    return out;
  };
  mic::util::Rng rng(0x57E7C4ULL);
  // How a band's values are spread: `kind` picks one of the awkward ways.
  const auto value = [&](int kind) {
    switch (kind) {
      case 0:
        return std::floor(rng.uniform() * 65536.0);  // every level
      case 1:
        return std::floor(rng.uniform() * 4.0) * 1000.0;  // four values, many ties
      case 2:
        return 1234.0;  // one value
      case 3:
        return rng.uniform() < 0.97 ? 40000.0 : std::floor(rng.uniform() * 65536.0);
      default:
        return std::floor(1000.0 + rng.uniform() * rng.uniform() * 9000.0);
    }
  };
  const std::vector<std::size_t> sizes{1, 2, 3, 4, 15, 16, 17, 49, 50, 51, 52, 100, 101, 1000, 4999, 20000};
  std::size_t bands_checked = 0;
  for (const std::size_t pixels : sizes) {
    for (int kind = 0; kind < 5; ++kind) {
      for (const std::int64_t channels : {std::int64_t{1}, std::int64_t{3}}) {
        const auto c = static_cast<std::size_t>(channels);
        std::vector<double> values(pixels * c);
        for (double& v : values) {
          v = value(kind);
        }
        // 16-bit, through to_bytes.
        mic::image::Scene deep;
        deep.width = static_cast<std::int64_t>(pixels);
        deep.height = 1;
        deep.channels = channels;
        deep.type = mic::data::PixelType::uint16;
        deep.pixels.resize(values.size() * sizeof(std::uint16_t));
        // Floats, a tenth of them NaN, a level and a half apart so that
        // ties and halves both occur.
        mic::image::Scene real = deep;
        real.type = mic::data::PixelType::float32;
        real.pixels.resize(values.size() * sizeof(float));
        std::vector<double> real_values(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) {
          const auto stored = static_cast<std::uint16_t>(values[i]);
          std::memcpy(deep.pixels.data() + i * sizeof stored, &stored, sizeof stored);
          const float number = rng.uniform() < 0.1 ? std::numeric_limits<float>::quiet_NaN()
                                                   : static_cast<float>(values[i] * 1.5 - 300.0);
          std::memcpy(real.pixels.data() + i * sizeof number, &number, sizeof number);
          real_values[i] = number;
        }
        const cascade::Bytes deep_bytes = cascade::to_bytes(deep);
        const cascade::Bytes real_bytes = cascade::to_bytes(real);
        for (std::size_t b = 0; b < c; ++b) {
          std::vector<double> band(pixels);
          std::vector<double> real_band(pixels);
          std::vector<std::uint8_t> got(pixels);
          std::vector<std::uint8_t> real_got(pixels);
          for (std::size_t i = 0; i < pixels; ++i) {
            band[i] = values[i * c + b];
            real_band[i] = real_values[i * c + b];
            got[i] = deep_bytes.values[i * c + b];
            real_got[i] = real_bytes.values[i * c + b];
          }
          const std::string name =
              std::format("stretch of {} values, spread {}, band {} of {}", pixels, kind, b, c);
          expect(got == plain(band), name + ": 16-bit, from the counts");
          expect(real_got == plain(real_band), name + ": float with NaN, by selection");
          std::vector<std::uint8_t> direct(pixels);
          cascade::stretch_band(band, direct);
          expect(direct == plain(band), name + ": stretch_band");
          ++bands_checked;
        }
      }
    }
  }
  expect(bands_checked == sizes.size() * 5 * 4, "stretch shortcuts: every band checked");
}

// A tile is cut a row at a time, or in fixed steps through its bytes: for
// every symmetry, band count and place - inside the image, over its right
// and lower edges, larger than the image - the bytes must be those of the
// rule applied pixel by pixel.
void check_tiles() {
  mic::util::Rng rng(0x711E5ULL);
  std::size_t checked = 0;
  for (const std::int64_t channels : {std::int64_t{1}, std::int64_t{3}, std::int64_t{4}}) {
    cascade::Bytes image{37, 29, channels, {}};
    image.values.resize(static_cast<std::size_t>(37 * 29 * channels));
    for (std::uint8_t& value : image.values) {
      value = static_cast<std::uint8_t>(1 + rng.below(255));  // never the 0 of the padding
    }
    struct Place {
      std::int64_t x0, y0, size;
    };
    for (const Place& p : {Place{0, 0, 16}, Place{5, 7, 16}, Place{21, 13, 16}, Place{30, 20, 16},
                           Place{0, 0, 64}, Place{36, 28, 8}, Place{3, 2, 1}}) {
      for (int symmetry = 0; symmetry < 8; ++symmetry) {
        const auto bytes = static_cast<std::size_t>(p.size * p.size * channels);
        std::vector<std::uint8_t> want(bytes, 0);
        for (std::int64_t r = 0; r < p.size && p.y0 + r < image.height; ++r) {
          for (std::int64_t q = 0; q < p.size && p.x0 + q < image.width; ++q) {
            std::int64_t row = r;
            std::int64_t column = q;
            if ((symmetry & 4) != 0) {
              std::swap(row, column);
            }
            if ((symmetry & 1) != 0) {
              column = p.size - 1 - column;
            }
            if ((symmetry & 2) != 0) {
              row = p.size - 1 - row;
            }
            for (std::int64_t k = 0; k < channels; ++k) {
              want[static_cast<std::size_t>((row * p.size + column) * channels + k)] =
                  image.at(p.y0 + r, p.x0 + q, k);
            }
          }
        }
        std::vector<std::uint8_t> got(bytes, 0xAA);  // what was there before must not show
        cascade::cut_tile(image, p.x0, p.y0, p.size, symmetry, got);
        expect(got == want,
               std::format("a tile of {} at ({}, {}), symmetry {}, {} bands", p.size, p.x0, p.y0,
                           symmetry, channels));
        ++checked;
      }
    }
  }
  expect(checked == 3 * 7 * 8, "tiles: every case checked");
}

void check_splits(const Json& cases, const Json& invalid) {
  for (const Json& c : cases) {
    const auto paths = c.at("paths").get<std::vector<std::string>>();
    const auto shares = c.at("split").get<std::array<double, 3>>();
    const auto seed = c.at("seed").get<std::uint64_t>();
    std::vector<std::size_t> order;
    const std::vector<cascade::Split> got = splits_by_path(paths, shares, seed, &order);
    const std::string what = std::format("splits of {} at {} seed {}", paths.size(),
                                         c.at("split").dump(), seed);
    expect(order == c.at("byte_order").get<std::vector<std::size_t>>(), what + ": byte order");
    std::vector<std::string> names;
    std::array<std::int64_t, 3> counts{};
    for (const cascade::Split split : got) {
      names.emplace_back(split_text(split));
      counts[static_cast<std::size_t>(split)] += 1;
    }
    expect(names == c.at("expected").get<std::vector<std::string>>(), what);
    const Json& want = c.at("counts");
    expect(counts[0] == want.at("train").get<std::int64_t>() &&
               counts[1] == want.at("validate").get<std::int64_t>() &&
               counts[2] == want.at("test").get<std::int64_t>(),
           what + ": counts");
  }
  // Shares assign_splits itself refuses (the command line refuses the rest of
  // the invalid ones: tests/cli_test.cpp).
  for (const std::array<double, 3>& bad : std::vector<std::array<double, 3>>{
           {0.0, 50.0, 50.0}, {-1.0, 50.0, 51.0}, {70.0, -5.0, 35.0}, {0.0, 0.0, 0.0}}) {
    expect_error<std::invalid_argument>(
        [&] { (void)cascade::assign_splits(5, bad, 0); }, "",
        std::format("assign_splits refuses {},{},{}", bad[0], bad[1], bad[2]));
  }
  expect(invalid.size() >= 4, "the invalid --split values are listed");
}

void check_radius(const Json& radius) {
  for (const Json& c : radius.at("by_cells")) {
    const auto d = c.at("cells_across").get<std::int64_t>();
    const std::int64_t got = cascade::gaussian_radius(static_cast<double>(d));
    expect(got == c.at("radius").get<std::int64_t>(),
           std::format("the radius for {} cells across: {}, expected {}", d, got,
                       c.at("radius").get<std::int64_t>()));
  }
  for (const Json& c : radius.at("by_size")) {
    const std::int64_t got =
        cascade::object_radius(c.at("object_metres").get<double>(), c.at("metres").get<double>(),
                               c.at("pixels").get<std::int64_t>());
    expect(got == c.at("radius").get<std::int64_t>(),
           std::format("the radius for objects {} m across, {} px over {} m: {}, expected {}",
                       c.at("object_metres").get<double>(), c.at("pixels").get<std::int64_t>(),
                       c.at("metres").get<double>(), got, c.at("radius").get<std::int64_t>()));
  }
}

void check_chips(const h5::File& h5, const Json& cases) {
  for (const Json& c : cases) {
    const std::string name = c.at("h5").get<std::string>();
    cascade::Bytes image;
    image.width = c.at("width").get<std::int64_t>();
    image.height = c.at("height").get<std::int64_t>();
    image.channels = c.at("bands").get<std::int64_t>();
    image.values = read_array<std::uint8_t>(h5, name + "/image", H5T_NATIVE_UINT8);
    const auto expected = read_array<std::uint8_t>(h5, name + "/expected", H5T_NATIVE_UINT8);
    const auto size = c.at("pixels").get<std::int64_t>();
    const auto chip_bytes = static_cast<std::size_t>(size * size * image.channels);
    const Json& positions = c.at("positions");
    expect(expected.size() == chip_bytes * positions.size(), name + ": the expected chips");
    for (std::size_t k = 0; k < positions.size() && expected.size() >= (k + 1) * chip_bytes;
         ++k) {
      const double x = positions[k].at(0).get<double>();
      const double y = positions[k].at(1).get<double>();
      const cascade::Bytes chip = cascade::cut_chip(image, x, y, size);
      const std::vector<std::uint8_t> want(
          expected.begin() + static_cast<std::ptrdiff_t>(k * chip_bytes),
          expected.begin() + static_cast<std::ptrdiff_t>((k + 1) * chip_bytes));
      expect(chip.width == size && chip.height == size && chip.channels == image.channels &&
                 chip.values == want,
             std::format("{}: the {}-pixel chip at ({}, {}) of a {} x {} image", name, size, x,
                         y, image.width, image.height));
    }
  }
}

// ---- the detector's grid ----------------------------------------------------------------

void check_targets(const h5::File& h5, const Json& cases) {
  for (const Json& c : cases) {
    const std::string name = c.at("h5").get<std::string>();
    const std::string what = std::format("{} ({})", name, c.at("about").get<std::string>());
    const auto grid = c.at("grid").get<std::array<std::int64_t, 2>>();
    const auto classes = c.at("classes").get<std::int64_t>();
    const auto raw = read_array<double>(h5, name + "/points", H5T_NATIVE_DOUBLE);
    std::vector<cascade::Point> points;
    for (std::size_t i = 0; i + 2 < raw.size(); i += 3) {
      points.push_back({raw[i], raw[i + 1], static_cast<std::int32_t>(raw[i + 2])});
    }
    const std::int64_t radius = c.at("radius").get<std::int64_t>();
    expect(cascade::gaussian_radius(c.at("cells_across").get<double>()) == radius,
           what + ": the radius");
    cascade::Targets targets(classes, grid[0], grid[1]);
    cascade::draw_targets(points, radius, targets);
    const auto heat = read_array<float>(h5, name + "/heat", H5T_NATIVE_FLOAT);
    const auto offset = read_array<float>(h5, name + "/offset", H5T_NATIVE_FLOAT);
    const auto mask = read_array<std::uint8_t>(h5, name + "/mask", H5T_NATIVE_UINT8);
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < heat.size() && i < targets.heat.size(); ++i) {
      wrong += targets.heat[i] != heat[i] ? 1 : 0;
    }
    expect(heat.size() == targets.heat.size() && wrong == 0,
           std::format("{}: {} heat values wrong", what, wrong));
    expect(targets.offset == offset, what + ": the offsets");
    expect(targets.centre == mask, what + ": where an offset is taught");
    expect(targets.points == c.at("counted").get<std::int64_t>(),
           std::format("{}: {} points drawn, expected {}", what, targets.points,
                       c.at("counted").get<std::int64_t>()));
  }
}

// An image W x H of the given ground, resampled to W' x H' (no pixels).
cascade::GroundImage image_of(const Json& c, double metres_x, double metres_y) {
  const auto image = c.at("image").get<std::array<std::int64_t, 2>>();
  const auto resampled = c.at("resampled").get<std::array<std::int64_t, 2>>();
  cascade::GroundImage g;
  g.width = image[0];
  g.height = image[1];
  g.metres_x = metres_x;
  g.metres_y = metres_y;
  g.bytes.width = resampled[0];
  g.bytes.height = resampled[1];
  return g;
}

bool same_proposal(const cascade::GroundImage& g, const cascade::Proposal& p, const Json& want) {
  return p.class_index == want.at("class").get<std::int32_t>() &&
         p.score == static_cast<float>(want.at("score").get<double>()) &&
         p.x == want.at("resampled_x").get<double>() &&
         p.y == want.at("resampled_y").get<double>() &&
         g.from_ground_x(p.x) == want.at("x").get<double>() &&
         g.from_ground_y(p.y) == want.at("y").get<double>();
}

void check_proposals(const h5::File& h5, const Json& cases) {
  for (const Json& c : cases) {
    const std::string name = c.at("h5").get<std::string>();
    const std::string what = std::format("{} ({})", name, c.at("about").get<std::string>());
    const auto grid = c.at("grid").get<std::array<std::int64_t, 2>>();
    const auto classes = c.at("classes").get<std::int64_t>();
    const auto heat = read_array<float>(h5, name + "/heat", H5T_NATIVE_FLOAT);
    const auto offset = read_array<float>(h5, name + "/offset", H5T_NATIVE_FLOAT);
    const auto floor = static_cast<float>(c.at("floor").get<double>());
    const auto max_count = c.at("max_proposals").get<std::size_t>();

    const std::vector<cascade::Proposal> got =
        cascade::decode(heat, offset, classes, grid[0], grid[1], floor, max_count);
    const Json& expected = c.at("expected");
    expect(got.size() == expected.size(), std::format("{}: {} proposals, expected {}", what,
                                                      got.size(), expected.size()));
    const cascade::GroundImage plain = image_of(c, 1.0, 1.0);
    const std::vector<cascade::Proposal> placed = cascade::in_image(plain, got);
    for (std::size_t i = 0; i < got.size() && i < expected.size(); ++i) {
      expect(same_proposal(plain, got[i], expected[i]) &&
                 placed[i].x == expected[i].at("x").get<double>() &&
                 placed[i].y == expected[i].at("y").get<double>(),
             std::format("{}: proposal {} ({}, {}) class {} score {}, expected {}", what, i,
                         got[i].x, got[i].y, got[i].class_index, got[i].score,
                         expected[i].dump()));
    }

    const std::vector<cascade::Proposal> peaks =
        cascade::decode(heat, offset, classes, grid[0], grid[1], floor,
                        std::numeric_limits<std::size_t>::max());
    for (const Json& t : c.at("thinning")) {
      const auto mpp = t.at("metres_per_pixel").get<std::array<double, 2>>();
      const double radius = t.at("radius").get<double>();
      const auto count = t.at("max_count").get<std::size_t>();
      const std::string how = std::format("{}: thinned at {} m, {} m a pixel, at most {}", what,
                                          radius, t.at("metres_per_pixel").dump(), count);
      expect(peaks.size() == t.at("peaks").get<std::size_t>(),
             std::format("{}: {} peaks, expected {}", how, peaks.size(),
                         t.at("peaks").get<std::size_t>()));
      const cascade::GroundImage g = image_of(c, mpp[0], mpp[1]);
      const std::vector<cascade::Proposal> kept = cascade::thin(g, peaks, radius, count);
      const Json& want = t.at("expected");
      expect(kept.size() == want.size(),
             std::format("{}: {} kept, expected {}", how, kept.size(), want.size()));
      for (std::size_t i = 0; i < kept.size() && i < want.size(); ++i) {
        expect(same_proposal(g, kept[i], want[i]),
               std::format("{}: kept {} ({}, {}) score {}, expected {}", how, i, kept[i].x,
                           kept[i].y, kept[i].score, want[i].dump()));
      }
    }
  }
}

// ---- matching, the numbers, mining ------------------------------------------------------

struct CaseImage {
  double metres_x = 0.0;
  double metres_y = 0.0;
  std::vector<cascade::Proposal> proposals;  // in the case's (cell) order
  std::vector<double> scores;                // the same, in double
  std::vector<cascade::Point> objects;
};

// The indices of the proposals scoring at least `threshold`, the highest
// first, equal scores in the given order.
std::vector<std::size_t> highest_first(const CaseImage& image, double threshold) {
  std::vector<std::size_t> order;
  for (std::size_t i = 0; i < image.scores.size(); ++i) {
    if (image.scores[i] >= threshold) {
      order.push_back(i);
    }
  }
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return image.scores[a] > image.scores[b];
  });
  return order;
}

std::vector<cascade::Proposal> pick(const CaseImage& image, const std::vector<std::size_t>& order) {
  std::vector<cascade::Proposal> out;
  for (const std::size_t i : order) {
    out.push_back(image.proposals[i]);
  }
  return out;
}

void check_matching(const Json& cases) {
  for (const Json& c : cases) {
    const std::string about = c.at("about").get<std::string>();
    const double reach = c.at("match_metres").get<double>();
    std::vector<CaseImage> images;
    for (const Json& image : c.at("images")) {
      CaseImage one;
      one.metres_x = image.at("metres_per_pixel").at(0).get<double>();
      one.metres_y = image.at("metres_per_pixel").at(1).get<double>();
      for (const Json& p : image.at("proposals")) {
        one.proposals.push_back({p.at(0).get<double>(), p.at(1).get<double>(), 0,
                                 static_cast<float>(p.at(2).get<double>())});
        one.scores.push_back(p.at(2).get<double>());
      }
      for (const Json& o : image.at("objects")) {
        one.objects.push_back(
            {o.at(0).get<double>(), o.at(1).get<double>(), o.at(2).get<std::int32_t>()});
      }
      images.push_back(std::move(one));
    }

    // Which object each proposal finds.
    std::vector<cascade::Matched> matched;
    std::vector<std::vector<std::size_t>> orders;
    for (std::size_t n = 0; n < images.size(); ++n) {
      const CaseImage& image = images[n];
      const std::vector<std::size_t> order =
          highest_first(image, -std::numeric_limits<double>::infinity());
      const std::vector<std::int64_t> found = cascade::match(
          pick(image, order), image.objects, reach, image.metres_x, image.metres_y);
      std::vector<std::int64_t> by_cell(image.proposals.size(), -1);
      cascade::Matched m;
      m.objects = static_cast<std::int64_t>(image.objects.size());
      for (std::size_t i = 0; i < order.size(); ++i) {
        by_cell[order[i]] = found[i];
      }
      for (std::size_t i = 0; i < image.proposals.size(); ++i) {
        m.scores.push_back(image.proposals[i].score);
        m.found.push_back(by_cell[i] >= 0);
      }
      expect(by_cell == c.at("images").at(n).at("found").get<std::vector<std::int64_t>>(),
             std::format("{}: image {}: what each proposal found", about, n));
      matched.push_back(std::move(m));
      orders.push_back(order);
    }

    // The numbers at every threshold: those of the proposals scoring at least it.
    for (const Json& point : c.at("curve")) {
      const double threshold = point.at("threshold").get<double>();
      std::vector<cascade::Matched> above;
      for (std::size_t n = 0; n < images.size(); ++n) {
        cascade::Matched m;
        m.objects = matched[n].objects;
        for (std::size_t i = 0; i < images[n].scores.size(); ++i) {
          if (images[n].scores[i] >= threshold) {
            m.scores.push_back(matched[n].scores[i]);
            m.found.push_back(matched[n].found[i]);
          }
        }
        above.push_back(std::move(m));
      }
      const cascade::Evaluation e = cascade::evaluate(above, 1.0);
      expect(e.images == static_cast<std::int64_t>(images.size()) &&
                 e.objects == c.at("objects").get<std::int64_t>() &&
                 e.proposals == point.at("proposals").get<std::int64_t>() &&
                 close(e.recall, point.at("recall").get<double>(), 1e-12) &&
                 close(e.false_alarms, point.at("false_alarms_per_image").get<double>(), 1e-12) &&
                 close(e.average_precision, point.at("average_precision").get<double>(), 1e-12),
             std::format("{}: at {}: {} proposals, recall {}, false alarms {}, AP {}; expected {}",
                         about, threshold, e.proposals, e.recall, e.false_alarms,
                         e.average_precision, point.dump()));
    }
    for (const Json& target : c.at("recall_targets")) {
      const double recall_target = target.at("recall_target").get<double>();
      const cascade::Evaluation e = cascade::evaluate(matched, recall_target);
      const Json& want = target.at("threshold");
      expect(want.is_null() ? !e.threshold
                            : e.threshold && *e.threshold == static_cast<float>(want.get<double>()),
             std::format("{}: the threshold for recall {}: {}, expected {}", about, recall_target,
                         e.threshold ? std::to_string(*e.threshold) : "none", want.dump()));
    }

    // Mining.
    for (const Json& mining : c.at("mining")) {
      const double threshold = mining.at("threshold").get<double>();
      const auto max_negatives = mining.at("max_negatives").get<std::int64_t>();
      const double object_metres = mining.at("object_metres").get<double>();
      const auto hard_negative = mining.at("hard_negative").get<std::uint16_t>();
      const std::string how =
          std::format("{}: mining at {}, {} negatives, objects {} m", about, threshold,
                      max_negatives, object_metres);
      Json got = Json::array();
      for (std::size_t n = 0; n < images.size(); ++n) {
        const CaseImage& image = images[n];
        const std::vector<std::size_t> order = highest_first(image, threshold);
        const std::vector<cascade::Proposal> kept = pick(image, order);
        const std::vector<std::int64_t> found =
            cascade::match(kept, image.objects, reach, image.metres_x, image.metres_y);
        const std::vector<bool> near = cascade::within_reach(kept, image.objects, object_metres,
                                                             image.metres_x, image.metres_y);
        for (const cascade::MinedRow& row :
             cascade::mined_rows(found, near, image.objects, max_negatives, hard_negative)) {
          Json r;
          r["image"] = n;
          r["label"] = row.label;
          r["gt"] = row.kind != cascade::MinedKind::mistake;
          r["kind"] = static_cast<int>(row.kind);
          r["object"] = row.object;
          if (row.kind == cascade::MinedKind::missed) {
            const cascade::Point& object = image.objects[static_cast<std::size_t>(row.object)];
            r["proposal"] = -1;
            r["score"] = nullptr;
            r["x"] = object.x;
            r["y"] = object.y;
          } else {
            const std::size_t cell = order[static_cast<std::size_t>(row.proposal)];
            r["proposal"] = cell;
            r["score"] = image.scores[cell];
            r["x"] = image.proposals[cell].x;
            r["y"] = image.proposals[cell].y;
          }
          got.push_back(std::move(r));
        }
      }
      const Json& want = mining.at("rows");
      expect(got.size() == want.size(),
             std::format("{}: {} rows, expected {}", how, got.size(), want.size()));
      for (std::size_t i = 0; i < got.size() && i < want.size(); ++i) {
        expect(got[i] == want[i],
               std::format("{}: row {} {}, expected {}", how, i, got[i].dump(), want[i].dump()));
      }
    }
  }

  // better(): the rule that picks the best epoch.
  cascade::Evaluation met;
  met.threshold = 0.5F;
  met.false_alarms_at_threshold = 2.0;
  met.average_precision = 0.5;
  cascade::Evaluation missed;
  missed.recall = 0.99;
  missed.average_precision = 0.9;
  expect(cascade::better(met, missed) && !cascade::better(missed, met),
         "better: reaching the target beats not reaching it");
  cascade::Evaluation fewer = met;
  fewer.false_alarms_at_threshold = 1.0;
  fewer.average_precision = 0.1;
  expect(cascade::better(fewer, met), "better: fewer false alarms at the threshold");
  cascade::Evaluation sharper = met;
  sharper.average_precision = 0.6;
  expect(cascade::better(sharper, met), "better: equal false alarms, the higher AP");
  cascade::Evaluation more = missed;
  more.recall = 0.995;
  more.average_precision = 0.1;
  expect(cascade::better(more, missed), "better: not met, the higher recall at the floor");
  expect(!cascade::better(met, met), "better: equal numbers are not better");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: mic_cascade_test <fixtures directory>\n";
    return 2;
  }
  try {
    h5::quiet_errors();
    const fs::path fixtures = to_path(argv[1]);
    const fs::path dir = fixtures / "cascade";
    std::ifstream in(dir / "cascade_cases.json", std::ios::binary);
    if (!in) {
      throw std::runtime_error("cannot open " + to_utf8(dir / "cascade_cases.json"));
    }
    const Json cases = Json::parse(in);
    const h5::File h5 = h5::open_file(to_utf8(dir / "cascade_cases.h5"));

    for (const auto& [key, spec] : cases.at("projects").items()) {
      check_project(fixtures, key, spec);
    }
    check_loader(fixtures, cases.at("projects").at("learn"));
    check_refusals(fixtures, cases.at("refusals"));
    check_sets(fixtures, cases.at("sets"));
    check_sets_dry_run(fixtures, cases.at("sets").at("scenes"));
    check_image_splits();
    check_stretch(fixtures, h5, cases.at("stretch"));
    check_stretch_shortcuts();
    check_tiles();
    check_splits(cases.at("splits"), cases.at("invalid_splits"));
    check_radius(cases.at("radius"));
    check_chips(h5, cases.at("chips"));
    check_targets(h5, cases.at("targets"));
    check_proposals(h5, cases.at("proposals"));
    check_matching(cases.at("matching"));
  } catch (const std::exception& error) {
    std::cerr << "mic_cascade_test: " << error.what() << '\n';
    return 1;
  }
  std::cout << std::format("{} checks, {} failed\n", checks, failures);
  return failures == 0 ? 0 : 1;
}
