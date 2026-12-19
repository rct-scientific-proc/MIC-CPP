// Sliding-window detection: where the windows go, which are accepted, how
// they score against ground-truth points, and the analytics over all windows.
//
//   mic_detect_test <fixtures>
//
// The directory is the one mic_make_fixtures wrote (tests/kit/detect_cases.cpp):
// detect_cases.h5 holds made-up probabilities per window and what
// tests/kit/oracle_detect.cpp makes of them, and detect_gt_<n>.json the
// ground-truth file of each case. Scores, and the thresholds taken from
// them, must match exactly: each is one single-precision subtraction from 1.
// ROC areas are ratios of whole numbers, so they must match to rounding.
// Files this test writes go into <fixtures>/detect_test_scratch, removed at
// the end.
#include "detect/detect.h"
#include "h5/h5.h"
#include "util/path.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace h5 = mic::h5;
namespace detect = mic::detect;
namespace metrics = mic::metrics;
using Json = nlohmann::json;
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

bool close(double a, double b, double slack) { return std::abs(a - b) <= slack; }

using Positions = std::vector<std::int64_t>;

// ---- window grids ---------------------------------------------------------------------

void check_grids() {
  expect(detect::window_positions(100, 30, 30) == Positions({0, 30, 60, 70}),
         "the last window is pulled inward");
  expect(detect::window_positions(100, 50, 50) == Positions({0, 50}), "an exact fit");
  expect(detect::window_positions(101, 50, 50) == Positions({0, 50, 51}),
         "one pixel over adds a window");
  expect(detect::window_positions(30, 30, 7) == Positions({0}), "a window the image's size");
  expect(detect::window_positions(20, 30, 5) == Positions({0}),
         "a window larger than the image");
  expect(detect::window_positions(10, 4, 100) == Positions({0, 6}),
         "a stride longer than the image still covers the far edge");
  expect(detect::window_positions(5, 1, 1) == Positions({0, 1, 2, 3, 4}), "one-pixel windows");
  const std::vector<std::array<std::int64_t, 3>> refused = {
      {0, 4, 4}, {8, 0, 4}, {8, 4, 0}, {8, 4, -2}};
  for (const std::array<std::int64_t, 3>& bad : refused) {
    expect_error<std::invalid_argument>(
        [&] { detect::window_positions(bad[0], bad[1], bad[2]); }, "at least 1",
        std::format("window_positions({}, {}, {})", bad[0], bad[1], bad[2]));
  }

  const detect::Grid grid = detect::make_grid(10, 7, 4, 3, 4, 2);
  expect(grid.window_width == 4 && grid.window_height == 3, "the grid keeps the window size");
  expect(grid.x == Positions({0, 4, 6, 0, 4, 6, 0, 4, 6}) &&
             grid.y == Positions({0, 0, 0, 2, 2, 2, 4, 4, 4}) && grid.size() == 9,
         "windows run row by row");
  const detect::Grid small = detect::make_grid(5, 9, 8, 4, 3, 4);
  expect(small.window_width == 5 && small.window_height == 4 && small.x == Positions({0, 0, 0}) &&
             small.y == Positions({0, 4, 5}),
         "an image narrower than the window is covered at its own width");
}

// ---- the fixture cases ------------------------------------------------------------------

// A JSON id as the text mic keeps for it.
std::string id_text(const Json& id) {
  if (id.is_null()) {
    return {};
  }
  return id.is_string() ? id.get<std::string>() : id.dump();
}

struct Held {
  detect::Grid grid;
  std::vector<float> probs;
  detect::GtScore score;
};

void check_image(const std::string& what, const Json& spec, const Json& image,
                 const Json& expected, const h5::Group& group, std::size_t index,
                 const detect::GroundTruth& truth, const std::vector<std::string>& classes,
                 const metrics::Thresholds& thresholds, std::deque<Held>* held) {
  const auto width = image.at("width").get<std::int64_t>();
  const auto height = image.at("height").get<std::int64_t>();
  const auto name = image.at("name").get<std::string>();
  const auto window = spec.at("window").get<std::vector<std::int64_t>>();
  const auto stride = spec.at("stride").get<std::vector<std::int64_t>>();

  Held entry;
  entry.grid = detect::make_grid(width, height, window[0], window[1], stride[0], stride[1]);
  const detect::Grid& grid = entry.grid;
  const auto xs = expected.at("xs").get<Positions>();
  const auto ys = expected.at("ys").get<Positions>();
  const auto size = expected.at("window").get<Positions>();
  expect(grid.window_width == size[0] && grid.window_height == size[1],
         std::format("{}: windows of {}x{}, expected {}x{}", what, grid.window_width,
                     grid.window_height, size[0], size[1]));
  Positions want_x;
  Positions want_y;
  for (const std::int64_t y : ys) {
    for (const std::int64_t x : xs) {
      want_x.push_back(x);
      want_y.push_back(y);
    }
  }
  expect(grid.x == want_x && grid.y == want_y, what + ": window positions");
  expect(detect::window_positions(width, grid.window_width, stride[0]) == xs &&
             detect::window_positions(height, grid.window_height, stride[1]) == ys,
         what + ": positions along each axis");

  const h5::Dataset dataset = h5::open_dataset(group.get(), std::format("probs_{}", index));
  const h5::DatasetInfo info = h5::describe(dataset);
  entry.probs.resize(static_cast<std::size_t>(info.element_count()));
  h5::read_all(dataset, H5T_NATIVE_FLOAT, entry.probs.data());
  expect(info.shape.size() == 2 && info.shape[0] == grid.size() &&
             info.shape[1] == classes.size(),
         what + ": one row of probabilities per window");
  if (info.shape.size() != 2 || info.shape[0] != grid.size() ||
      info.shape[1] != classes.size()) {
    return;
  }
  const metrics::Probabilities probs{entry.probs, grid.size(), classes.size()};

  // detections
  const std::vector<detect::Detection> found = detect::detections(grid, probs, thresholds);
  const Json& want_found = expected.at("detections");
  expect(found.size() == want_found.size(),
         std::format("{}: {} detections, expected {}", what, found.size(), want_found.size()));
  if (found.size() == want_found.size()) {
    bool same = true;
    for (std::size_t i = 0; i < found.size(); ++i) {
      const Json& want = want_found[i];
      same = same && found[i].x == want[0].get<std::int64_t>() &&
             found[i].y == want[1].get<std::int64_t>() &&
             found[i].class_index == want[2].get<std::int32_t>() &&
             found[i].score == want[3].get<double>() &&
             found[i].w == grid.window_width && found[i].h == grid.window_height;
    }
    expect(same, what + ": the detections themselves");
  }

  // ground truth
  const detect::GtImage* labelled = truth.find(name);
  const Json& want_gt = expected.at("gt");
  expect((labelled != nullptr) == !want_gt.is_null(),
         std::format("{}: {} in the ground-truth file", what,
                     want_gt.is_null() ? "not expected" : "expected"));
  if (labelled == nullptr || want_gt.is_null()) {
    return;
  }
  entry.score = detect::score_ground_truth(*labelled, width, height, found, classes);
  const detect::GtScore& score = entry.score;
  expect(score.fp_windows == want_gt.at("fp_windows").get<std::int64_t>() &&
             score.scored == want_gt.at("scored").get<std::int64_t>() &&
             score.hit == want_gt.at("hit").get<std::int64_t>(),
         std::format("{}: {} FP windows, {}/{} hit; expected {}, {}/{}", what, score.fp_windows,
                     score.hit, score.scored, want_gt.at("fp_windows").get<std::int64_t>(),
                     want_gt.at("hit").get<std::int64_t>(),
                     want_gt.at("scored").get<std::int64_t>()));
  expect(score.unknown_classes == want_gt.at("unknown_classes").get<std::vector<std::string>>(),
         what + ": classes the model does not know");
  const Json& want_points = want_gt.at("points");
  expect(score.points.size() == want_points.size(),
         std::format("{}: {} points, expected {}", what, score.points.size(),
                     want_points.size()));
  if (score.points.size() == want_points.size()) {
    for (std::size_t i = 0; i < score.points.size(); ++i) {
      const detect::GtPoint& point = score.points[i];
      const Json& want = want_points[i];
      const Json& want_score = want.at("score");
      const bool same_score =
          want_score.is_null() ? !point.score.has_value()
                               : point.score.has_value() &&
                                     *point.score == want_score.get<double>();
      expect(point.id == id_text(want.at("id")) &&
                 point.class_name == want.at("class").get<std::string>() &&
                 close(point.x, want.at("x").get<double>(), 1e-9) &&
                 close(point.y, want.at("y").get<double>(), 1e-9) &&
                 point.hit == want.at("hit").get<bool>() &&
                 point.known == want.at("known").get<bool>() && same_score,
             std::format("{}: point {} ('{}', {} at {:.3f}, {:.3f}, hit {}, known {})", what, i,
                         point.id, point.class_name, point.x, point.y, point.hit, point.known));
    }
  }
  held->push_back(std::move(entry));
}

void check_analytics(const std::string& what, const std::optional<detect::Analytics>& got,
                     const Json& want, const std::vector<std::string>& classes) {
  expect(got.has_value() == !want.is_null(),
         std::format("{}: analytics {}", what, want.is_null() ? "not expected" : "expected"));
  if (!got || want.is_null()) {
    return;
  }
  expect(got->fp_counts == want.at("fp_counts").get<std::vector<std::int64_t>>(),
         what + ": false positives per image");
  expect(close(got->fp_mean, want.at("fp_mean").get<double>(), 1e-12) &&
             close(got->fp_std, want.at("fp_std").get<double>(), 1e-12),
         std::format("{}: FP mean {} and std {}", what, got->fp_mean, got->fp_std));
  expect(got->windows == want.at("windows").get<std::int64_t>() &&
             got->on_point == want.at("on_point").get<std::int64_t>(),
         std::format("{}: {} windows, {} on a point", what, got->windows, got->on_point));

  const Json& want_spec = want.at("spec_at_recall");
  expect(got->spec_at_recall.size() == want_spec.size(),
         std::format("{}: {} recall targets, expected {}", what, got->spec_at_recall.size(),
                     want_spec.size()));
  if (got->spec_at_recall.size() == want_spec.size()) {
    for (std::size_t i = 0; i < want_spec.size(); ++i) {
      const detect::SpecAtRecall& row = got->spec_at_recall[i];
      expect(close(row.target, want_spec[i].at("target").get<double>(), 1e-12) &&
                 row.threshold == want_spec[i].at("threshold").get<double>() &&
                 close(row.recall, want_spec[i].at("recall").get<double>(), 1e-12) &&
                 close(row.specificity, want_spec[i].at("specificity").get<double>(), 1e-12),
             std::format("{}: at {} recall: threshold {}, recall {}, specificity {}", what,
                         row.target, row.threshold, row.recall, row.specificity));
    }
  }

  const Json& want_classes = want.at("per_class");
  expect(got->per_class.size() == classes.size() - 1 &&
             got->per_class.size() == want_classes.size(),
         what + ": one summary per genuine class");
  if (got->per_class.size() == want_classes.size()) {
    for (std::size_t c = 0; c < want_classes.size(); ++c) {
      const detect::ClassSummary& row = got->per_class[c];
      const Json& row_want = want_classes[c];
      const Json& auc = row_want.at("auc");
      const bool same_auc = auc.is_null() ? !row.auc.has_value()
                                          : row.auc.has_value() &&
                                                close(*row.auc, auc.get<double>(), 1e-12);
      expect(row.name == row_want.at("class").get<std::string>() &&
                 row.points == row_want.at("points").get<std::int64_t>() &&
                 row.hit == row_want.at("hit").get<std::int64_t>() &&
                 row.classified == row_want.at("classified").get<std::int64_t>() &&
                 row.confused == row_want.at("confused").get<std::int64_t>() &&
                 row.rejected == row_want.at("rejected").get<std::int64_t>() && same_auc,
             std::format("{}: class {}: {} points, {} hit, {} classified, {} confused, {} "
                         "rejected, AUC {}",
                         what, row.name, row.points, row.hit, row.classified, row.confused,
                         row.rejected, row.auc ? std::format("{}", *row.auc) : "none"));
    }
  }

  const Json& want_confusions = want.at("confusions");
  expect(got->confusions.size() == want_confusions.size(),
         std::format("{}: {} confusion tables, expected {}", what, got->confusions.size(),
                     want_confusions.size()));
  if (got->confusions.size() == want_confusions.size()) {
    for (std::size_t i = 0; i < want_confusions.size(); ++i) {
      std::vector<std::int64_t> flat;
      for (const Json& row : want_confusions[i].at("matrix")) {
        for (const Json& cell : row) {
          flat.push_back(cell.get<std::int64_t>());
        }
      }
      expect(got->confusions[i].label == want_confusions[i].at("label").get<std::string>(),
             std::format("{}: confusion table '{}', expected '{}'", what,
                         got->confusions[i].label,
                         want_confusions[i].at("label").get<std::string>()));
      expect(got->confusions[i].counts == flat,
             std::format("{}: the counts of '{}'", what, got->confusions[i].label));
    }
  }
}

void check_cases(const fs::path& fixtures) {
  const h5::File file = h5::open_file(to_utf8(fixtures / "detect_cases.h5"));
  const std::vector<std::string> cases = h5::link_names(file.get());
  expect(cases.size() >= 7, std::format("detect_cases.h5 holds {} cases", cases.size()));
  int with_analytics = 0;
  int labelled = 0;
  for (const std::string& name : cases) {
    const h5::Group group = h5::open_group(file.get(), name);
    const Json spec = Json::parse(*h5::read_string_attribute(group.get(), "spec"));
    const Json expected = Json::parse(*h5::read_string_attribute(group.get(), "expected"));
    const auto classes = spec.at("classes").get<std::vector<std::string>>();
    metrics::Thresholds thresholds;
    thresholds.global = spec.at("threshold").get<double>();
    if (!spec.at("class_thresholds").is_null()) {
      thresholds.per_class = spec.at("class_thresholds").get<std::vector<double>>();
    }
    const detect::GroundTruth truth = detect::GroundTruth::load(
        to_utf8(fixtures / spec.at("gt_file").get<std::string>()));

    std::deque<Held> held;  // a deque: growing it leaves the earlier entries where they are
    const Json& images = spec.at("images");
    for (std::size_t i = 0; i < images.size(); ++i) {
      check_image(std::format("case {} image {}", name, i), spec, images[i],
                  expected.at("images").at(i), group, i, truth, classes, thresholds, &held);
    }
    std::vector<detect::ImageWindows> windows;
    for (const Held& entry : held) {
      windows.push_back(detect::ImageWindows{
          &entry.grid,
          metrics::Probabilities{entry.probs, entry.grid.size(), classes.size()},
          &entry.score});
    }
    labelled += static_cast<int>(held.size());
    const std::optional<detect::Analytics> analytics =
        detect::analyse(windows, classes, thresholds);
    with_analytics += analytics ? 1 : 0;
    check_analytics("case " + name, analytics, expected.at("analytics"), classes);
  }
  expect(with_analytics >= 6 && labelled >= 30,
         std::format("{} cases with analytics over {} labelled images", with_analytics,
                     labelled));
}

// ---- ground-truth files -----------------------------------------------------------------

void write_file(const fs::path& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary);
  out << text;
}

void check_ground_truth_files(const fs::path& scratch) {
  const std::string missing = to_utf8(scratch / "nothing_here.json");
  expect_error<std::runtime_error>([&] { detect::GroundTruth::load(missing); },
                                   "cannot read the ground-truth file", "a missing file");
  write_file(scratch / "broken.json", "{\"images\": [");
  expect_error<std::runtime_error>(
      [&] { detect::GroundTruth::load(to_utf8(scratch / "broken.json")); },
      "is not a ground-truth JSON file", "a file that is not JSON");

  for (const char* text : {"{}", "[]", "{\"images\": 3}", "{\"images\": []}", "7"}) {
    write_file(scratch / "empty.json", text);
    const detect::GroundTruth truth =
        detect::GroundTruth::load(to_utf8(scratch / "empty.json"));
    expect(truth.images() == 0 && truth.find("a.png") == nullptr,
           std::format("'{}' holds no images", text));
  }

  // Names: by the entry's name, by the last part of its path (either slash)
  // and that part's stem; letters without case; the first entry to claim a
  // name keeps it; an image asked for by name is found by its stem too.
  write_file(scratch / "names.json", R"({"images": [
    {"name": "First.PNG", "labels": [{"id": 1, "class_name": "a", "pixel_x": 0.5, "pixel_y": 0.5}]},
    {"path": "C:\\data\\Second.tif", "original_width": 400, "original_height": 300,
     "labels": [{"id": "s", "class_name": "b", "pixel_x": 200, "pixel_y": 150},
                {"class_name": "a", "pixel_x": 1.2, "pixel_y": 0.25},
                {"id": 3, "class_name": "a", "pixel_x": null, "pixel_y": 0.5},
                {"id": 4, "class_name": "a", "pixel_x": 0.5},
                "not a label"]},
    {"path": "/mnt/x/third.tar.png", "labels": []},
    {"name": "first.png", "labels": []},
    {"name": "stemmed", "labels": []},
    {"name": "", "path": "", "labels": []},
    "not an entry",
    {"labels": [{"id": 9, "class_name": "a", "pixel_x": 0.1, "pixel_y": 0.1}]}
  ]})");
  const detect::GroundTruth truth = detect::GroundTruth::load(to_utf8(scratch / "names.json"));
  expect(truth.images() == 7, std::format("{} entries are kept", truth.images()));
  const detect::GtImage* first = truth.find("first.png");
  expect(first != nullptr && first->labels.size() == 1 && first == truth.find("FIRST.png"),
         "the first entry of a name keeps it, whatever the case");
  expect(truth.find("first.tif") == nullptr, "a name is not matched by its stem");
  const detect::GtImage* second = truth.find("second.TIF");
  expect(second != nullptr && second == truth.find("Second.png") &&
             second == truth.find("second"),
         "a path is matched by its last part and by that part's stem");
  expect(truth.find("third.tar.png") != nullptr && truth.find("third.tar.jpg") != nullptr &&
             truth.find("third.png") == nullptr,
         "a stem loses the last extension only");
  expect(truth.find("stemmed.bmp") != nullptr, "an image is found by its stem");
  expect(truth.find("") == nullptr && truth.find("data") == nullptr &&
             truth.find("fourth.png") == nullptr,
         "names the file does not hold");

  if (second != nullptr) {
    expect(second->labels.size() == 4 && second->original_width == 400.0 &&
               second->original_height == 300.0 && second->labels[0].id == "s" &&
               second->labels[1].id.empty() && !second->labels[2].x.has_value() &&
               !second->labels[3].y.has_value(),
           "labels as the file gives them");
    // Pixels of a 400x300 original, read here at 200x150: the point lands in
    // the middle. The second label is a fraction in y but past 1.5 in
    // neither, so it stays a fraction; labels without both coordinates go.
    const std::vector<std::string> classes = {"a", "b", "hard_negative"};
    const std::vector<detect::Detection> found = {
        {64, 50, 64, 50, 1, 0.9},   // holds the 'b' point
        {64, 50, 64, 50, 0, 0.8},   // same window as 'a': no 'a' point in it
        {96, 60, 64, 50, 1, 0.95},  // holds it too, with a better score
        {0, 0, 10, 10, 1, 0.7},     // nothing there
    };
    const detect::GtScore score = detect::score_ground_truth(*second, 200, 150, found, classes);
    expect(score.points.size() == 2 && score.scored == 2 && score.hit == 1 &&
               score.fp_windows == 2 && score.unknown_classes.empty(),
           std::format("{} points, {}/{} hit, {} FP windows", score.points.size(), score.hit,
                       score.scored, score.fp_windows));
    if (score.points.size() == 2) {
      expect(close(score.points[0].x, 100.0, 1e-9) && close(score.points[0].y, 75.0, 1e-9) &&
                 score.points[0].hit && score.points[0].score.has_value() &&
                 close(*score.points[0].score, 0.95, 1e-12),
             "a point in pixels of the original, with the best score of its windows");
      expect(close(score.points[1].x, 240.0, 1e-9) && close(score.points[1].y, 37.5, 1e-9) &&
                 !score.points[1].hit && !score.points[1].score.has_value(),
             "a point given as fractions, outside every window of its class");
    }
    // The window's far edges are outside it.
    const std::vector<detect::Detection> edge = {{36, 25, 64, 50, 1, 0.6}};
    expect(detect::score_ground_truth(*second, 200, 150, edge, classes).hit == 0,
           "a point on a window's right or bottom edge is outside it");
    const std::vector<detect::Detection> corner = {{100, 75, 64, 50, 1, 0.6}};
    expect(detect::score_ground_truth(*second, 200, 150, corner, classes).hit == 1,
           "a point on a window's left and top edge is inside it");
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: mic_detect_test <fixtures directory>\n";
    return 2;
  }
  try {
    h5::quiet_errors();
    const fs::path fixtures = mic::util::to_path(argv[1]);
    const fs::path scratch = fixtures / "detect_test_scratch";
    std::error_code ignored;
    fs::remove_all(scratch, ignored);
    fs::create_directories(scratch);

    check_grids();
    check_cases(fixtures);
    check_ground_truth_files(scratch);

    fs::remove_all(scratch, ignored);
  } catch (const std::exception& error) {
    std::cerr << "mic_detect_test: " << error.what() << '\n';
    return 1;
  }
  std::cout << std::format("{} checks, {} failed\n", checks, failures);
  return failures == 0 ? 0 : 1;
}
