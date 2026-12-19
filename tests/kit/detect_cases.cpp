// The sliding-window detection cases (detect_test.cpp):
//
//   detect_cases.h5     one group per case, "0", "1", ...: made-up
//                       probabilities for every window of each image
//                       (probs_<i>, windows x classes, float32), the case
//                       itself as JSON (attribute "spec") and what must be
//                       made of it (attribute "expected")
//   detect_gt_<n>.json  the case's ground truth, a GeoLabeller export
//
// The expected answers are kit/oracle_detect's: the window grid of each
// image, its accepted windows, its points scored against them, and the
// analytics over every window of the images with ground truth.
//
// The cases: one threshold and per-class thresholds (with scores an ulp
// either side of them); windows larger than the image and strides that do
// not divide it; more than twenty images; ground truth that matches no image;
// points of classes the model does not know only; and probabilities in
// eighths, which tie everywhere - genuine classes equally likely, scores
// exactly at the threshold, equal scores across the recall cut and across
// the ROC - over points placed exactly on window edges.
#include "kit/h5w.h"
#include "kit/kit.h"
#include "kit/oracle_detect.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace mic::kit {

namespace {

namespace oracle = oracle_detect;

struct Case {
  std::vector<std::string> classes = {};  // hard_negative last
  double threshold = 0.5;
  std::vector<double> per_class = {};  // empty: `threshold` for every class
  int images = 0;
  std::array<int, 2> size{};         // each image is within 40 pixels of it
  std::array<int, 2> window{};
  std::array<int, 2> stride{};
  double sharp = 0.0;  // how strongly a window on a point leans to the point's class
  bool knife_edges = false;   // some scores an ulp from their threshold
  bool orphan = false;        // the export names no image of the case
  bool unknown_only = false;  // every point of a class the model does not know
  bool eighths = false;       // probabilities in eighths, points on window edges
};

std::vector<Case> cases() {
  return {
      {.classes = {"alpha", "beta", "hard_negative"}, .threshold = 0.55, .images = 4,
       .size = {200, 150}, .window = {64, 48}, .stride = {32, 24}, .sharp = 3.0},
      {.classes = {"alpha", "beta", "gamma", "hard_negative"}, .per_class = {0.4, 0.7, 0.55},
       .images = 6, .size = {333, 211}, .window = {100, 70}, .stride = {37, 70}, .sharp = 2.0,
       .knife_edges = true},
      // windows larger than some images, strides that do not divide evenly
      {.classes = {"only", "hard_negative"}, .images = 5, .size = {90, 130}, .window = {128, 96},
       .stride = {50, 17}, .sharp = 4.0},
      {.classes = {"alpha", "beta", "gamma", "delta", "hard_negative"}, .threshold = 0.6,
       .images = 24, .size = {160, 160}, .window = {40, 40}, .stride = {40, 40}, .sharp = 2.5},
      {.classes = {"alpha", "beta", "hard_negative"}, .images = 2, .size = {120, 80},
       .window = {40, 40}, .stride = {20, 20}, .sharp = 3.0, .orphan = true},
      {.classes = {"alpha", "beta", "hard_negative"}, .images = 3, .size = {120, 80},
       .window = {40, 40}, .stride = {20, 20}, .sharp = 3.0, .unknown_only = true},
      // windows side by side along the width, overlapping along the height
      {.classes = {"alpha", "beta", "gamma", "hard_negative"}, .images = 8, .size = {120, 90},
       .window = {40, 30}, .stride = {40, 15}, .eighths = true},
  };
}

// A point as the case means it, in pixels of the image, and the pixel_x and
// pixel_y the export gives for it.
struct Intended {
  std::string class_name;
  double x = 0.0;
  double y = 0.0;
  std::array<double, 2> written{};
};

// Whether a class name is one of the genuine classes (not hard_negative).
bool genuine(const std::vector<std::string>& classes, const std::string& name) {
  for (std::size_t c = 0; c + 1 < classes.size(); ++c) {
    if (classes[c] == name) {
      return true;
    }
  }
  return false;
}

std::size_t class_index(const std::vector<std::string>& classes, const std::string& name) {
  std::size_t c = 0;
  while (classes[c] != name) {
    ++c;
  }
  return c;
}

// A softmax row per window: mostly hard_negative, with the class of a point
// the window holds favoured.
std::vector<float> softmax_rows(Random& rng, const oracle::Windows& windows,
                                const std::vector<Intended>& points,
                                const std::vector<std::string>& classes, double sharp) {
  const std::size_t k = classes.size();
  std::vector<float> probs;
  for (std::size_t i = 0; i < windows.count(); ++i) {
    std::vector<double> logits(k);
    for (double& logit : logits) {
      logit = rng.normal();
    }
    logits[k - 1] += 1.5;
    for (const Intended& point : points) {
      if (genuine(classes, point.class_name) && windows.holds(i, point.x, point.y)) {
        logits[class_index(classes, point.class_name)] += sharp * rng.uniform() * 2.0;
      }
    }
    double largest = logits[0];
    for (const double logit : logits) {
      largest = logit > largest ? logit : largest;
    }
    double total = 0.0;
    for (double& logit : logits) {
      logit = std::exp(logit - largest);
      total += logit;
    }
    for (const double value : logits) {
      probs.push_back(static_cast<float>(value / total));
    }
  }
  return probs;
}

// Moves P(hard_negative) of some windows to one float below, at or above
// 1 - the threshold of the class each is predicted as, so that the score lands
// an ulp or so from the threshold, on either side; the genuine classes share
// the rest as before.
void onto_thresholds(Random& rng, std::vector<float>& probs, std::size_t classes,
                     const oracle::Thresholds& thresholds) {
  const std::size_t hn = classes - 1;
  for (std::size_t at = 0; at < probs.size(); at += classes) {
    if (!rng.chance(0.35)) {
      continue;
    }
    const std::span<float> row(probs.data() + at, classes);
    const double threshold = thresholds.of(oracle::predicted_class(row));
    float p = static_cast<float>(1.0 - threshold);
    const int step = rng.integer(-1, 2);
    p = step < 0 ? std::nextafter(p, 0.0F) : step > 0 ? std::nextafter(p, 1.0F) : p;
    double rest = 0.0;
    for (std::size_t c = 0; c < hn; ++c) {
      rest += row[c];
    }
    for (std::size_t c = 0; c < hn; ++c) {
      row[c] = static_cast<float>(row[c] / rest * (1.0 - static_cast<double>(p)));
    }
    row[hn] = p;
  }
}

// Rows in eighths: hard_negative takes some of the eight parts (fewer on a
// point), the genuine classes the others one by one, leaning to the class of
// a point the window holds. Equal probabilities and equal scores everywhere.
std::vector<float> eighth_rows(Random& rng, const oracle::Windows& windows,
                               const std::vector<Intended>& points,
                               const std::vector<std::string>& classes) {
  const std::size_t k = classes.size();
  std::vector<float> probs;
  for (std::size_t i = 0; i < windows.count(); ++i) {
    std::vector<int> parts(k, 0);
    int lean = -1;
    for (const Intended& point : points) {
      if (genuine(classes, point.class_name) && windows.holds(i, point.x, point.y)) {
        lean = static_cast<int>(class_index(classes, point.class_name));
      }
    }
    parts[k - 1] = lean >= 0 ? rng.integer(0, 6) : rng.integer(3, 9);
    for (int part = parts[k - 1]; part < 8; ++part) {
      ++parts[lean >= 0 && rng.chance(0.5) ? static_cast<std::size_t>(lean)
                                           : static_cast<std::size_t>(rng.integer(
                                                 0, static_cast<int>(k) - 1))];
    }
    for (const int share : parts) {
      probs.push_back(static_cast<float>(share) / 8.0F);
    }
  }
  return probs;
}

// How an image's entry in the export gives its points.
struct Export {
  bool pixels = false;  // in pixels of an original twice the size, else fractions
  std::int64_t width = 0;
  std::int64_t height = 0;

  // The pixel_x and pixel_y to write for a point at (x, y).
  [[nodiscard]] std::array<double, 2> values(double x, double y) const {
    if (pixels) {
      return {x * 2.0, y * 2.0};
    }
    return {x / static_cast<double>(width), y / static_cast<double>(height)};
  }
};

// The pixel_x and pixel_y that are read back as exactly (x, y), a point on
// pixel boundaries: values(x, y) or doubles a few steps from them. Nothing
// when there are none - a fraction times the image's size does not make
// every whole number.
std::optional<std::array<double, 2>> exactly(const Export& how, double x, double y) {
  Json entry = Json::object();
  if (how.pixels) {
    entry["original_width"] = how.width * 2;
    entry["original_height"] = how.height * 2;
  }
  const auto nudged = [](double v, int steps) {
    for (; steps > 0; --steps) {
      v = std::nextafter(v, 1e300);
    }
    for (; steps < 0; ++steps) {
      v = std::nextafter(v, -1e300);
    }
    return v;
  };
  const std::array<double, 2> ideal = how.values(x, y);
  const std::array<int, 7> steps = {0, 1, -1, 2, -2, 3, -3};  // the ideal values first
  for (const int dx : steps) {
    for (const int dy : steps) {
      const double vx = nudged(ideal[0], dx);
      const double vy = nudged(ideal[1], dy);
      const Json label = {{"pixel_x", vx}, {"pixel_y", vy}};
      const auto at = oracle::point_position(entry, label, how.width, how.height);
      if (at && (*at)[0] == x && (*at)[1] == y) {
        return std::array<double, 2>{vx, vy};
      }
    }
  }
  return std::nullopt;
}

// Points exactly on the edges of the windows: a window's top-left corner
// (inside it), the middle of its right edge and of its bottom edge (outside
// it, inside a neighbour that starts there), its bottom-right corner, the
// image's far edge (outside every window) and its origin. Each at a window
// for which the export can say exactly where the point is.
std::vector<Intended> edge_points(Random& rng, const oracle::Windows& windows, const Export& how,
                                  const std::vector<std::string>& classes) {
  const auto pick = [&](const std::vector<std::int64_t>& offsets) {
    return static_cast<double>(offsets[static_cast<std::size_t>(
        rng.integer(0, static_cast<int>(offsets.size())))]);
  };
  const auto w = static_cast<double>(windows.width);
  const auto h = static_cast<double>(windows.height);
  const auto image_width = static_cast<double>(how.width);
  const auto placed = [&](auto where) {
    for (int attempt = 0; attempt < 100; ++attempt) {
      const std::array<double, 2> at = where(pick(windows.xs), pick(windows.ys));
      if (const std::optional<std::array<double, 2>> written = exactly(how, at[0], at[1])) {
        const auto c = static_cast<std::size_t>(rng.integer(0, static_cast<int>(classes.size()) - 1));
        return Intended{classes[c], at[0], at[1], *written};
      }
    }
    throw std::runtime_error("the detect fixtures: no window edge the export can give exactly");
  };
  using At = std::array<double, 2>;
  return {
      placed([&](double left, double top) { return At{left, top}; }),
      placed([&](double left, double top) { return At{left + w, top + std::floor(h / 2.0)}; }),
      placed([&](double left, double top) { return At{left + std::floor(w / 2.0), top + h}; }),
      placed([&](double left, double top) { return At{left + w, top + h}; }),
      placed([&](double, double top) { return At{image_width, top}; }),
      placed([](double, double) { return At{0.0, 0.0}; }),
  };
}

Json point_json(const oracle::Point& point) {
  return {{"id", point.id},
          {"class", point.class_name},
          {"x", point.x},
          {"y", point.y},
          {"hit", point.hit},
          {"score", point.score ? Json(*point.score) : Json(nullptr)},
          {"known", point.known}};
}

Json analytics_json(const std::optional<oracle::Analytics>& analytics) {
  if (!analytics) {
    return nullptr;
  }
  Json spec = Json::array();
  for (const oracle::SpecAtRecall& row : analytics->spec_at_recall) {
    spec.push_back({{"target", row.target},
                    {"threshold", row.threshold},
                    {"recall", row.recall},
                    {"specificity", row.specificity}});
  }
  Json per_class = Json::array();
  for (const oracle::ClassSummary& row : analytics->per_class) {
    per_class.push_back({{"class", row.name},
                         {"points", row.points},
                         {"hit", row.hit},
                         {"classified", row.classified},
                         {"confused", row.confused},
                         {"rejected", row.rejected},
                         {"auc", row.auc ? Json(*row.auc) : Json(nullptr)}});
  }
  Json confusions = Json::array();
  for (const oracle::Confusion& table : analytics->confusions) {
    confusions.push_back({{"label", table.label}, {"matrix", table.matrix}});
  }
  return {{"fp_counts", analytics->fp_counts},
          {"fp_mean", analytics->fp_mean},
          {"fp_std", analytics->fp_std},
          {"windows", analytics->windows},
          {"on_point", analytics->on_point},
          {"spec_at_recall", spec},
          {"per_class", per_class},
          {"confusions", confusions}};
}

// One image of a case and what the oracle makes of it.
struct Image {
  std::string name;
  std::int64_t width = 0;
  std::int64_t height = 0;
  std::vector<Intended> points;
  oracle::Windows windows;
  std::vector<float> probs;
  std::vector<oracle::Found> found;
  bool labelled = false;
  oracle::PointScore gt;
};

struct Totals {
  std::size_t images = 0;
  std::size_t labelled = 0;
  std::size_t windows = 0;
};

void write_case(const fs::path& out, const h5w::File& file, std::size_t number,
                const Case& spec, Random& rng, Totals& totals) {
  const std::vector<std::string>& classes = spec.classes;
  const std::size_t hn = classes.size() - 1;
  oracle::Thresholds thresholds;
  thresholds.global = spec.threshold;
  thresholds.per_class = spec.per_class;

  std::vector<Image> images(static_cast<std::size_t>(spec.images));
  Json entries = Json::array();
  for (std::size_t i = 0; i < images.size(); ++i) {
    Image& image = images[i];
    image.width = spec.size[0] + rng.integer(-40, 41);
    image.height = spec.size[1] + rng.integer(-40, 41);
    image.name = i % 3 == 0 ? std::format("Scene_{}_{:02d}.TIF", number, i)
                            : std::format("scene_{}_{:02d}.png", number, i);
    image.windows = oracle::windows_of(image.width, image.height, spec.window[0], spec.window[1],
                                       spec.stride[0], spec.stride[1]);
    // Every fourth image (from the second) gives its points in pixels.
    const Export how{i % 4 == 1, image.width, image.height};
    const int count = rng.integer(0, 7);
    for (int j = 0; j < count; ++j) {
      std::string name = rng.uniform() > 0.15 ? classes[static_cast<std::size_t>(
                                                    rng.integer(0, static_cast<int>(hn)))]
                                              : "unlabelled thing";
      if (spec.unknown_only) {
        name = "unlabelled thing";
      }
      const double x = rng.uniform(0.0, static_cast<double>(image.width));
      const double y = rng.uniform(0.0, static_cast<double>(image.height));
      image.points.push_back({name, x, y, how.values(x, y)});
    }
    if (spec.eighths) {
      for (const Intended& point : edge_points(rng, image.windows, how, classes)) {
        image.points.push_back(point);
      }
    }
    // In the export: one entry with no labels, one without the list at all.
    const bool no_labels = spec.eighths && i == 2;
    const bool no_list = spec.eighths && i == 5;
    if (no_labels || no_list) {
      image.points.clear();
    }

    // Three images in four go into the export: some in pixels of an
    // original twice the size, some named by their path alone, some by
    // their stem; labels with ids of every kind, and one without both
    // coordinates.
    if (i % 4 == 3 && !spec.orphan) {
      continue;
    }
    Json labels = Json::array();
    for (std::size_t j = 0; j < image.points.size(); ++j) {
      const Intended& point = image.points[j];
      const std::array<Json, 4> ids = {Json(j), Json(std::format("pt-{}", j)), Json(nullptr),
                                       Json(2.5)};
      labels.push_back({{"id", ids[j % 4]},
                        {"class_name", point.class_name},
                        {"pixel_x", point.written[0]},
                        {"pixel_y", point.written[1]}});
    }
    if (!no_labels) {
      labels.push_back(
          {{"id", 99}, {"class_name", classes[0]}, {"pixel_x", nullptr}, {"pixel_y", 0.5}});
    }
    Json entry = Json::object();
    if (!no_list) {
      entry["labels"] = labels;
    }
    const std::string listed = spec.orphan ? "elsewhere_" + image.name : image.name;
    std::string lower = listed;
    for (char& c : lower) {
      c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    }
    if (i % 3 == 0) {
      entry["path"] = "D:\\labelling\\export\\" + lower;
    } else if (i % 3 == 1) {
      std::string stem = listed.substr(0, listed.rfind('.'));
      for (char& c : stem) {
        c = c >= 'a' && c <= 'z' ? static_cast<char>(c - 'a' + 'A') : c;
      }
      entry["name"] = stem;
    } else {
      entry["name"] = listed;
      entry["path"] = "/mnt/labels/" + listed;
    }
    if (how.pixels) {
      entry["original_width"] = image.width * 2;
      entry["original_height"] = image.height * 2;
    }
    entries.push_back(entry);
  }

  // The export as it is written, and as it is read back: the oracle works
  // from what the file says.
  const std::string gt_file = std::format("detect_gt_{}.json", number);
  const std::string text = Json{{"images", entries}}.dump(1);
  write_text(out / gt_file, text + "\n");
  const Json document = Json::parse(text);

  const h5w::Group group = h5w::group(file.get(), std::to_string(number));
  Json spec_images = Json::array();
  Json expected_images = Json::array();
  std::vector<oracle::Labelled> labelled;
  for (std::size_t i = 0; i < images.size(); ++i) {
    Image& image = images[i];
    image.probs = spec.eighths ? eighth_rows(rng, image.windows, image.points, classes)
                               : softmax_rows(rng, image.windows, image.points, classes,
                                              spec.sharp);
    if (spec.knife_edges) {
      onto_thresholds(rng, image.probs, classes.size(), thresholds);
    }
    h5w::numbers(group.get(), std::format("probs_{}", i), image.probs,
                 {static_cast<hsize_t>(image.windows.count()),
                  static_cast<hsize_t>(classes.size())});
    image.found = oracle::detections(image.windows, image.probs, classes.size(), thresholds);
    const Json* entry = oracle::ground_truth_entry(document, image.name);
    Json gt = nullptr;
    if (entry != nullptr) {
      image.labelled = true;
      image.gt = oracle::score_points(*entry, image.width, image.height, image.found, classes);
      Json points = Json::array();
      for (const oracle::Point& point : image.gt.points) {
        points.push_back(point_json(point));
      }
      gt = {{"points", points},
            {"fp_windows", image.gt.fp_windows},
            {"scored", image.gt.scored},
            {"hit", image.gt.hit},
            {"unknown_classes", image.gt.unknown_classes}};
    }
    Json found = Json::array();
    for (const oracle::Found& window : image.found) {
      found.push_back({window.x, window.y, window.class_index, window.score});
    }
    spec_images.push_back(
        {{"name", image.name}, {"width", image.width}, {"height", image.height}});
    expected_images.push_back({{"xs", image.windows.xs},
                               {"ys", image.windows.ys},
                               {"window", Json::array({image.windows.width, image.windows.height})},
                               {"detections", found},
                               {"gt", gt}});
    ++totals.images;
    totals.windows += image.windows.count();
  }
  // Only now that the images are all made: the analytics hold pointers into them.
  for (const Image& image : images) {
    if (image.labelled) {
      labelled.push_back(oracle::Labelled{&image.windows, image.probs, &image.gt});
      ++totals.labelled;
    }
  }

  const Json case_spec = {
      {"classes", classes},
      {"threshold", spec.threshold},
      {"class_thresholds", spec.per_class.empty() ? Json(nullptr) : Json(spec.per_class)},
      {"window", Json::array({spec.window[0], spec.window[1]})},
      {"stride", Json::array({spec.stride[0], spec.stride[1]})},
      {"gt_file", gt_file},
      {"images", spec_images}};
  const Json expected = {
      {"images", expected_images},
      {"analytics", analytics_json(oracle::analytics(labelled, classes, thresholds))}};
  h5w::attr_text(group.get(), "spec", case_spec.dump());
  h5w::attr_text(group.get(), "expected", expected.dump());
}

}  // namespace

std::string write_detect_fixtures(const fs::path& out, std::uint64_t seed) {
  const std::vector<Case> all = cases();
  const h5w::File file = h5w::create(to_utf8(out / "detect_cases.h5"));
  Totals totals;
  for (std::size_t number = 0; number < all.size(); ++number) {
    Random rng(seed * 1000 + number);  // a case of its own: adding one changes no other
    write_case(out, file, number, all[number], rng, totals);
  }
  return std::format("{} detection cases: {} images ({} with ground truth), {} windows",
                     all.size(), totals.images, totals.labelled, totals.windows);
}

}  // namespace mic::kit
