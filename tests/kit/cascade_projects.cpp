// The cascade's GeoLabeller projects and what mic must read from them (see
// cascade_fixtures.cpp for the files and the choices made).
#include "kit/cascade_projects.h"

#include "kit/h5w.h"
#include "kit/image_files.h"
#include "kit/oracle_cascade.h"

#include <tiffio.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mic::kit::cascade {

namespace {

namespace oracle = oracle_cascade;
using oracle::Xoshiro;

const std::vector<std::string> kClasses = {"disc", "square", "cross"};

// The learn project's design: chips of 12 m at 24 pixels (2 pixels a metre),
// objects 6 m across (12 resampled pixels, D = 3 cells), tiles of 128.
constexpr double kLearnMetres = 12.0;
constexpr std::int64_t kLearnPixels = 24;
constexpr double kObjectMetres = 6.0;
constexpr std::int64_t kLearnTile = 128;
constexpr int kScenes = 12;
constexpr int kPerClass = 3;
constexpr int kDecoys = 4;

// The edge project's chip sizes and the --gsd its cases use.
const std::vector<std::pair<double, std::int64_t>> kEdgePairs = {
    {12.0, 24}, {16.0, 32}, {16.0, 16}, {10.0, 25}, {40.0, 6}};
constexpr double kEdgeGsd = 0.375;

std::string generic_utf8(const fs::path& path) {
  const std::u8string text = path.generic_u8string();
  return std::string(text.begin(), text.end());
}

std::string uuid(Xoshiro& rng) {
  const std::uint64_t a = rng.next();
  const std::uint64_t b = rng.next();
  return std::format("{:08x}-{:04x}-4{:03x}-{:04x}-{:012x}", a >> 32, (a >> 16) & 0xFFFFU,
                     a & 0xFFFU, ((b >> 48) & 0x3FFFU) | 0x8000U, b & 0xFFFFFFFFFFFFULL);
}

// ---- image files ----------------------------------------------------------------------

template <class T>
std::vector<std::uint8_t> machine_bytes(const std::vector<T>& values) {
  std::vector<std::uint8_t> bytes(values.size() * sizeof(T));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return bytes;
}

// A plain TIFF: mic reads the georeferencing from the project, not the tags.
void write_image(const fs::path& path, std::int64_t width, std::int64_t height,
                 std::int64_t bands, const std::string& dtype, const std::vector<double>& values) {
  TiffImage image;
  image.width = static_cast<std::uint32_t>(width);
  image.height = static_cast<std::uint32_t>(height);
  image.samples = static_cast<std::uint16_t>(bands);
  image.photometric = bands == 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK;
  image.rows_per_strip = 16;
  if (dtype == "uint8") {
    std::vector<std::uint8_t> data;
    for (const double value : values) {
      data.push_back(static_cast<std::uint8_t>(value));
    }
    image.data = data;
  } else if (dtype == "uint16") {
    image.bits = 16;
    std::vector<std::uint16_t> data;
    for (const double value : values) {
      data.push_back(static_cast<std::uint16_t>(value));
    }
    image.data = machine_bytes(data);
  } else {
    image.bits = 32;
    image.sample_format = SAMPLEFORMAT_IEEEFP;
    std::vector<float> data;
    for (const double value : values) {
      data.push_back(static_cast<float>(value));
    }
    image.data = machine_bytes(data);
  }
  fs::create_directories(path.parent_path());
  write_tiff(path, image);
}

// ---- the ground and its texture -------------------------------------------------------

// Value noise over the ground: random values on a square lattice `spacing`
// metres apart, blended smoothly between.
class Noise {
 public:
  Noise(Xoshiro& rng, double spacing, double width_m, double height_m) : spacing_(spacing) {
    columns_ = static_cast<std::int64_t>(width_m / spacing) + 3;
    const std::int64_t rows = static_cast<std::int64_t>(height_m / spacing) + 3;
    values_.resize(static_cast<std::size_t>(columns_ * rows));
    for (double& value : values_) {
      value = rng.uniform();
    }
  }

  [[nodiscard]] double at(double gx, double gy) const {
    const double fx = gx / spacing_;
    const double fy = gy / spacing_;
    const auto ix = static_cast<std::int64_t>(std::floor(fx));
    const auto iy = static_cast<std::int64_t>(std::floor(fy));
    double tx = fx - static_cast<double>(ix);
    double ty = fy - static_cast<double>(iy);
    tx = tx * tx * (3.0 - 2.0 * tx);
    ty = ty * ty * (3.0 - 2.0 * ty);
    const auto v = [&](std::int64_t x, std::int64_t y) {
      return values_[static_cast<std::size_t>(y * columns_ + x)];
    };
    const double top = v(ix, iy) + (v(ix + 1, iy) - v(ix, iy)) * tx;
    const double bottom = v(ix, iy + 1) + (v(ix + 1, iy + 1) - v(ix, iy + 1)) * tx;
    return top + (bottom - top) * ty;
  }

 private:
  double spacing_;
  std::int64_t columns_ = 0;
  std::vector<double> values_;
};

using Colour = std::array<double, 3>;

// One shape on the ground: an object of a class, or a decoy.
struct Shape {
  std::string form;  // "disc", "square", "cross" or "ring"
  Colour colour{};
  double x = 0.0;  // centre, in the image's pixels
  double y = 0.0;
  double angle = 0.0;
  std::int32_t class_index = -1;  // -1: a decoy
};

// Whether a point (u, v) metres from a shape's centre, in its own turned
// frame, is on it. Every form is about 6 m across.
bool covers(const std::string& form, double u, double v) {
  const double r2 = u * u + v * v;
  if (form == "disc") {
    return r2 <= 9.0;
  }
  if (form == "ring") {
    return r2 <= 9.0 && r2 >= 1.7 * 1.7;
  }
  if (form == "square") {
    return std::fabs(u) <= 2.7 && std::fabs(v) <= 2.7;
  }
  return (std::fabs(u) <= 3.0 && std::fabs(v) <= 1.0) ||
         (std::fabs(u) <= 1.0 && std::fabs(v) <= 3.0);  // cross
}

struct Canvas {
  std::int64_t width = 0;
  std::int64_t height = 0;
  std::vector<double> rgb;  // (height, width, 3), 0..255

  double& at(std::int64_t x, std::int64_t y, std::int64_t c) {
    return rgb[static_cast<std::size_t>((y * width + x) * 3 + c)];
  }
};

// Paints a shape with its edge antialiased: 4 x 4 samples a pixel.
void paint(Canvas& canvas, const Shape& shape, double gsd) {
  const double reach = 4.5 / gsd;
  const double cosine = std::cos(shape.angle);
  const double sine = std::sin(shape.angle);
  const auto x0 = std::max<std::int64_t>(0, static_cast<std::int64_t>(shape.x - reach));
  const auto x1 = std::min(canvas.width - 1, static_cast<std::int64_t>(shape.x + reach) + 1);
  const auto y0 = std::max<std::int64_t>(0, static_cast<std::int64_t>(shape.y - reach));
  const auto y1 = std::min(canvas.height - 1, static_cast<std::int64_t>(shape.y + reach) + 1);
  for (std::int64_t py = y0; py <= y1; ++py) {
    for (std::int64_t px = x0; px <= x1; ++px) {
      int on = 0;
      for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
          // pixel i covers [i, i + 1): the samples at quarter steps inside it
          const double dx = (static_cast<double>(px) + (a + 0.5) / 4.0 - shape.x) * gsd;
          const double dy = (static_cast<double>(py) + (b + 0.5) / 4.0 - shape.y) * gsd;
          on += covers(shape.form, cosine * dx + sine * dy, -sine * dx + cosine * dy) ? 1 : 0;
        }
      }
      const double alpha = on / 16.0;
      for (std::int64_t c = 0; c < 3; ++c) {
        double& value = canvas.at(px, py, c);
        value = (1.0 - alpha) * value + alpha * shape.colour[static_cast<std::size_t>(c)];
      }
    }
  }
}

// ---- the learn project ----------------------------------------------------------------

const std::array<Colour, 3> kClassColours = {Colour{205.0, 45.0, 40.0},    // disc: red
                                             Colour{45.0, 75.0, 200.0},    // square: blue
                                             Colour{235.0, 205.0, 45.0}};  // cross: yellow
const Colour kDecoyGrey = {215.0, 215.0, 208.0};

struct Scene {
  std::string name;
  double gsd = 0.5;
  std::int64_t width = 0;
  std::int64_t height = 0;
  double ground_width = 0.0;  // geodesic_width_m, _height_m
  double ground_height = 0.0;
  std::int64_t epsg = 32617;
  double east = 0.0;
  double north = 0.0;
  std::vector<Shape> shapes;  // in the order the labels go
  std::vector<double> rgb;
};

// The geodesic size: the affine's extent times a scale factor near 1, as a
// projected grid and the ground differ, to the millimetre - nudged off any
// size whose resampled extent would lie within rounding of a half.
double geodesic(std::int64_t pixels, double gsd, double factor) {
  double metres = std::round(static_cast<double>(pixels) * gsd * factor * 1000.0) / 1000.0;
  for (;;) {
    const double resampled = oracle::resampled_exact(
        pixels, metres / static_cast<double>(pixels), kLearnPixels, kLearnMetres);
    if (std::fabs(resampled - std::floor(resampled) - 0.5) >= 1e-6) {
      return metres;
    }
    metres = std::round(metres * 1000.0 + 1.0) / 1000.0;
  }
}

Scene make_scene(Xoshiro& rng, int number) {
  Scene scene;
  scene.name = std::format("scene_{:02d}", number + 1);
  scene.gsd = std::array<double, 3>{0.4, 0.5, 0.6}[static_cast<std::size_t>(number % 3)];
  scene.width = std::llround(rng.uniform(100.0, 136.0) / scene.gsd);
  scene.height = std::llround(rng.uniform(96.0, 130.0) / scene.gsd);
  const double factor = rng.uniform(1.0001, 1.0005);
  scene.ground_width = geodesic(scene.width, scene.gsd, factor);
  scene.ground_height = geodesic(scene.height, scene.gsd, factor);
  scene.epsg = std::array<std::int64_t, 3>{32617, 32633, 32650}[static_cast<std::size_t>(
      number % 3)];
  scene.east = static_cast<double>(rng.integer(400000, 600000));
  scene.north = static_cast<double>(rng.integer(4000000, 5000000));
  const double width_m = static_cast<double>(scene.width) * scene.gsd;
  const double height_m = static_cast<double>(scene.height) * scene.gsd;

  // The shapes: three of each class and four decoys - two of a class's form
  // in grey, two rings in a class's colour - at least 13 m apart and 5 m
  // from the edges, in a random order.
  std::vector<Shape> shapes;
  for (int c = 0; c < 3; ++c) {
    for (int k = 0; k < kPerClass; ++k) {
      Shape shape;
      shape.form = kClasses[static_cast<std::size_t>(c)];
      shape.colour = kClassColours[static_cast<std::size_t>(c)];
      shape.class_index = c;
      shapes.push_back(shape);
    }
  }
  for (int k = 0; k < kDecoys; ++k) {
    Shape shape;
    if (k < 2) {
      shape.form = kClasses[static_cast<std::size_t>(rng.integer(0, 3))];
      shape.colour = kDecoyGrey;
    } else {
      shape.form = "ring";
      shape.colour = kClassColours[static_cast<std::size_t>(rng.integer(0, 3))];
    }
    shapes.push_back(shape);
  }
  rng.shuffle(shapes);
  std::vector<std::array<double, 2>> placed;  // metres
  for (Shape& shape : shapes) {
    for (int attempt = 0;; ++attempt) {
      if (attempt > 10000) {
        throw std::logic_error("make_scene: no room for the shapes");
      }
      const double gx = rng.uniform(5.0, width_m - 5.0);
      const double gy = rng.uniform(5.0, height_m - 5.0);
      bool clear = true;
      for (const auto& other : placed) {
        clear = clear && std::hypot(gx - other[0], gy - other[1]) >= 13.0;
      }
      if (clear) {
        placed.push_back({gx, gy});
        shape.x = gx / scene.gsd;
        shape.y = gy / scene.gsd;
        break;
      }
    }
    shape.angle = rng.uniform(0.0, std::numbers::pi);
    for (double& channel : shape.colour) {
      channel = std::clamp(channel + rng.uniform(-12.0, 12.0), 0.0, 255.0);
    }
  }
  scene.shapes = shapes;

  // The ground: grass and soil mixed by value noise at 16, 6 and 2 m, its
  // brightness by noise at 9 m, then dark bushes 1-4 m across.
  Canvas canvas{scene.width, scene.height,
                std::vector<double>(static_cast<std::size_t>(scene.width * scene.height * 3))};
  const Noise coarse(rng, 16.0, width_m, height_m);
  const Noise middle(rng, 6.0, width_m, height_m);
  const Noise fine(rng, 2.0, width_m, height_m);
  const Noise light(rng, 9.0, width_m, height_m);
  const Colour grass = {78.0, 110.0, 52.0};
  const Colour soil = {132.0, 106.0, 72.0};
  for (std::int64_t py = 0; py < scene.height; ++py) {
    for (std::int64_t px = 0; px < scene.width; ++px) {
      const double gx = (static_cast<double>(px) + 0.5) * scene.gsd;
      const double gy = (static_cast<double>(py) + 0.5) * scene.gsd;
      const double mix =
          0.6 * coarse.at(gx, gy) + 0.3 * middle.at(gx, gy) + 0.1 * fine.at(gx, gy);
      const double brightness = 0.85 + 0.3 * light.at(gx, gy);
      for (std::int64_t c = 0; c < 3; ++c) {
        const auto k = static_cast<std::size_t>(c);
        canvas.at(px, py, c) = (grass[k] + (soil[k] - grass[k]) * mix) * brightness;
      }
    }
  }
  for (int bush = 0; bush < 25; ++bush) {
    const double bx = rng.uniform(0.0, width_m);
    const double by = rng.uniform(0.0, height_m);
    const double radius = rng.uniform(0.5, 2.0);
    for (std::int64_t py = 0; py < scene.height; ++py) {
      for (std::int64_t px = 0; px < scene.width; ++px) {
        const double gx = (static_cast<double>(px) + 0.5) * scene.gsd;
        const double gy = (static_cast<double>(py) + 0.5) * scene.gsd;
        const double d = std::hypot(gx - bx, gy - by);
        if (d < radius + 0.5) {
          const double alpha = 0.75 * std::clamp((radius + 0.5 - d) / 0.5, 0.0, 1.0);
          const Colour dark = {52.0, 76.0, 40.0};
          for (std::int64_t c = 0; c < 3; ++c) {
            double& value = canvas.at(px, py, c);
            value = (1.0 - alpha) * value + alpha * dark[static_cast<std::size_t>(c)];
          }
        }
      }
    }
  }
  for (const Shape& shape : scene.shapes) {
    paint(canvas, shape, scene.gsd);
  }
  for (double& value : canvas.rgb) {  // the sensor's noise
    value = std::clamp(std::round(value + 3.0 * rng.normal()), 0.0, 255.0);
  }
  scene.rgb = canvas.rgb;
  return scene;
}

// ---- project entries ------------------------------------------------------------------

// A label as GeoLabeller writes it. `review`: absent when nullopt.
Json label_entry(Xoshiro& rng, std::int64_t id, const std::string& class_name, double px,
                 double py, const std::optional<Json>& review = std::nullopt) {
  Json label = {{"id", id},
                {"unique_id", uuid(rng)},
                {"class_name", class_name},
                {"pixel_x", px},
                {"pixel_y", py},
                {"object_id", uuid(rng)}};
  if (review) {
    label["review"] = *review;
  }
  return label;
}

Json project_file(const Json& images, std::int64_t next_id) {
  return {{"version", "5.3"},
          {"classes", kClasses},
          {"images", images},
          {"waypoints", Json::array()},
          {"_next_id", next_id},
          {"_next_waypoint_id", 1}};
}

Json geodesic_members(double width_m, double height_m) {
  return {{"geodesic_width_m", width_m}, {"geodesic_height_m", height_m}};
}

Json affine_members(double a, double e, std::int64_t epsg) {
  return {{"affine_coeffs", {a, 0.0, 500000.0, 0.0, e, 4500000.0}}, {"crs_epsg", epsg}};
}

// What the kit wrote for one entry of a project.
struct Written {
  fs::path file;  // absolute
  std::int64_t width = 0;
  std::int64_t height = 0;
  std::int64_t bands = 3;
  std::string dtype = "uint8";
};

struct ProjectContext {
  fs::path root;    // the fixtures directory, absolute
  fs::path folder;  // the project's folder
  std::vector<fs::path> images_folders;
  std::optional<double> gsd;
  std::vector<std::pair<double, std::int64_t>> pairs;  // (metres, pixels)
};

std::string relative_name(const fs::path& path, const fs::path& root) {
  return generic_utf8(path.lexically_normal().lexically_relative(root));
}

// What mic must read from one entry: worked out by the oracles from the
// entry as written and the file's size, and checked against where the kit
// put the file.
Json image_record(const Json& entry, std::size_t index, const Written& written,
                  const ProjectContext& context) {
  const std::string named = entry.at("path").get<std::string>();
  const auto resolved = oracle::resolve(named, context.folder, context.images_folders);
  if (!resolved || resolved->path.lexically_normal() != written.file.lexically_normal()) {
    throw std::logic_error("the kit's design and its resolution of " + named + " differ");
  }
  const oracle::Labels labels =
      oracle::labels_of(entry, kClasses, written.width, written.height);
  Json kept = Json::array();
  for (const oracle::Point& point : labels.kept) {
    kept.push_back(
        {{"x", point.x}, {"y", point.y}, {"class", point.class_index}, {"label", point.label}});
  }
  Json record = {{"index", index},
                 {"name", entry.at("name")},
                 {"path", named},
                 {"file", relative_name(written.file, context.root)},
                 {"found", resolved->how},
                 {"width", written.width},
                 {"height", written.height},
                 {"bands", written.bands},
                 {"dtype", written.dtype},
                 {"labels_as", labels.fractions ? "fractions" : "pixels"},
                 {"labels", kept},
                 {"rejected", labels.rejected},
                 {"unknown_class", labels.unknown_class}};

  const auto ground = oracle::ground_of(entry, written.width, written.height, std::nullopt);
  const auto with_gsd = oracle::ground_of(entry, written.width, written.height, context.gsd);
  if (ground) {
    record["ground"] = {{"source", ground->source},
                        {"metres_per_pixel", {ground->x, ground->y}},
                        {"needs_gsd", false}};
  } else {
    std::string why = "no geodesic size and no affine";
    if (entry.contains("affine_coeffs")) {
      why = std::format("no geodesic size, and crs_epsg {} is not a UTM zone",
                        entry.at("crs_epsg").get<std::int64_t>());
    }
    record["ground"] = {{"source", nullptr}, {"metres_per_pixel", nullptr},
                        {"needs_gsd", true},  {"why", why}};
    if (with_gsd) {
      record["ground"]["with_gsd"] = {with_gsd->x, with_gsd->y};
    }
  }
  Json sizes = Json::array();
  if (with_gsd) {
    for (const auto& [metres, pixels] : context.pairs) {
      const double w = oracle::resampled_exact(written.width, with_gsd->x, pixels, metres);
      const double h = oracle::resampled_exact(written.height, with_gsd->y, pixels, metres);
      if (oracle::near_half(w) || oracle::near_half(h)) {
        throw std::logic_error("a resampled size within rounding of a half: " + named);
      }
      const std::int64_t width =
          oracle::resampled_size(written.width, with_gsd->x, pixels, metres);
      const std::int64_t height =
          oracle::resampled_size(written.height, with_gsd->y, pixels, metres);
      sizes.push_back({{"metres", metres},
                       {"pixels", pixels},
                       {"width", width},
                       {"height", height},
                       {"width_exact", w},
                       {"height_exact", h},
                       {"tie", w - std::floor(w) == 0.5 || h - std::floor(h) == 0.5}});
    }
  }
  record["resampled"] = sizes;
  return record;
}

// The splits of a project's images, for a few shares and seeds.
Json project_splits(const Json& project) {
  std::vector<std::string> paths;
  for (const Json& entry : project.at("images")) {
    paths.push_back(entry.at("path").get<std::string>());
  }
  Json out = Json::array();
  const std::vector<std::pair<std::array<std::int64_t, 3>, std::uint64_t>> draws = {
      {{70, 15, 15}, 0}, {{50, 25, 25}, 7}, {{80, 20, 0}, 1}};
  for (const auto& [shares, seed] : draws) {
    const oracle::SplitDraw draw =
        oracle::split_images(paths, shares[0], shares[1], shares[2], seed);
    Json names = Json::array();
    for (const std::uint8_t split : draw.split) {
      names.push_back(oracle::split_name(split));
    }
    out.push_back({{"split", shares},
                   {"seed", seed},
                   {"expected", names},
                   {"counts",
                    {{"train", draw.counts.train},
                     {"validate", draw.counts.validate},
                     {"test", draw.counts.test}}}});
  }
  return out;
}

Json write_learn(const fs::path& root, Xoshiro& rng, Json& document) {
  const fs::path folder = root / "cascade" / "learn";
  fs::create_directories(folder / "imagery");
  std::vector<Scene> scenes;
  for (int number = 0; number < kScenes; ++number) {
    scenes.push_back(make_scene(rng, number));
  }

  // The entries, and truth.json: every shape of every scene.
  std::int64_t id = 1;
  std::vector<Json> entries;
  Json truth = Json::array();
  for (std::size_t s = 0; s < scenes.size(); ++s) {
    const Scene& scene = scenes[s];
    const fs::path file = folder / "imagery" / (scene.name + ".tif");
    write_image(file, scene.width, scene.height, 3, "uint8", scene.rgb);
    Json labels = Json::array();
    int decoy = 0;
    for (const Shape& shape : scene.shapes) {
      const double fx = shape.x / static_cast<double>(scene.width);
      const double fy = shape.y / static_cast<double>(scene.height);
      Json truth_entry = {{"image", scene.name + ".tif"},
                          {"x", shape.x},
                          {"y", shape.y},
                          {"class", shape.class_index >= 0
                                        ? kClasses[static_cast<std::size_t>(shape.class_index)]
                                        : std::string("decoy")},
                          {"form", shape.form},
                          {"decoy", shape.class_index < 0},
                          {"labelled", shape.class_index >= 0},
                          {"side_m", kObjectMetres}};
      if (shape.class_index >= 0) {
        // now and then a review GeoLabeller wrote: any but "rejected" keeps it
        const std::optional<Json> review =
            rng.chance(0.2) ? std::optional<Json>(Json("accepted")) : std::nullopt;
        labels.push_back(label_entry(
            rng, id++, kClasses[static_cast<std::size_t>(shape.class_index)], fx, fy, review));
      } else {
        // Two decoys carry a label mic must leave out: one rejected, one of
        // a class the project does not have.
        if (s == 1 && decoy == 0) {
          labels.push_back(label_entry(rng, id++, "disc", fx, fy, Json("rejected")));
          truth_entry["left_out_label"] = "rejected";
        }
        if (s == 4 && decoy == 1) {
          labels.push_back(label_entry(rng, id++, "boulder", fx, fy));
          truth_entry["left_out_label"] = "unknown class";
        }
        ++decoy;
      }
      truth.push_back(truth_entry);
    }
    Json entry = {{"path", generic_utf8(file)},
                  {"name", scene.name},
                  {"group", "survey"},
                  {"original_width", scene.width},
                  {"original_height", scene.height},
                  {"reader", {{"tif", "default"}}},
                  {"affine_coeffs",
                   {scene.gsd, 0.0, scene.east, 0.0, -scene.gsd, scene.north}},
                  {"crs_epsg", scene.epsg},
                  {"geodesic_width_m", scene.ground_width},
                  {"geodesic_height_m", scene.ground_height},
                  {"labels", labels}};
    entries.push_back(entry);
  }
  // The project lists the scenes in an order of its own: byte order is mic's.
  std::vector<std::size_t> order(scenes.size());
  for (std::size_t i = 0; i < order.size(); ++i) {
    order[i] = i;
  }
  rng.shuffle(order);
  Json images = Json::array();
  for (const std::size_t i : order) {
    images.push_back(entries[i]);
  }
  const Json project = project_file(images, id);
  document = project;
  write_json(folder / "learn.geolabel", project);
  write_json(folder / "truth.json", truth);

  ProjectContext context{root, folder, {}, std::nullopt, {{kLearnMetres, kLearnPixels}}};
  Json records = Json::array();
  std::int64_t objects = 0;
  for (std::size_t n = 0; n < order.size(); ++n) {
    const Scene& scene = scenes[order[n]];
    const Written written{folder / "imagery" / (scene.name + ".tif"), scene.width, scene.height,
                          3, "uint8"};
    records.push_back(image_record(images[n], n, written, context));
    objects += static_cast<std::int64_t>(records.back().at("labels").size());
  }
  const oracle::Radius radius = oracle::gaussian_radius(
      oracle::cells_across(kObjectMetres, kLearnPixels, kLearnMetres));
  return {{"file", relative_name(folder / "learn.geolabel", root)},
          {"truth", relative_name(folder / "truth.json", root)},
          {"classes", kClasses},
          {"design",
           {{"metres", kLearnMetres},
            {"pixels", kLearnPixels},
            {"object_metres", kObjectMetres},
            {"object_pixels_resampled", kObjectMetres * static_cast<double>(kLearnPixels) /
                                            kLearnMetres},
            {"cells_across", oracle::cells_across(kObjectMetres, kLearnPixels, kLearnMetres)},
            {"radius", radius.r},
            {"match_metres", kObjectMetres / 2.0},
            {"tile", kLearnTile},
            {"metres_per_pixel", {0.4, 0.5, 0.6}},
            {"objects_per_image", 3 * kPerClass},
            {"decoys_per_image", kDecoys}}},
          {"bands", 3},
          {"needs_gsd", false},
          {"gsd", nullptr},
          {"images_folders", Json::array()},
          {"objects", objects},
          {"images", records},
          {"splits", project_splits(project)}};
}

// ---- the edge project -----------------------------------------------------------------

struct EdgeImage {
  std::string name;
  fs::path file;       // where the kit writes it
  std::string named;   // the path the project gives
  Written written;
  Json members;        // original size, ground
  Json labels;
  std::vector<double> values;  // (height, width, bands)
};

// Smooth bytes with a little noise.
std::vector<double> plain_bytes(Xoshiro& rng, std::int64_t width, std::int64_t height) {
  std::vector<double> values;
  const double fx = rng.uniform(0.05, 0.2);
  const double fy = rng.uniform(0.05, 0.2);
  for (std::int64_t y = 0; y < height; ++y) {
    for (std::int64_t x = 0; x < width; ++x) {
      for (int c = 0; c < 3; ++c) {
        const double wave = 128.0 + 90.0 * std::sin(fx * static_cast<double>(x) +
                                                    fy * static_cast<double>(y) + 2.0 * c);
        values.push_back(std::clamp(std::round(wave + 6.0 * rng.normal()), 0.0, 255.0));
      }
    }
  }
  return values;
}

// uint16, three bands: a wide spread with outliers at both ends; a plateau
// (its 2nd and 98th percentiles equal: 0 at or below, 255 above); and the
// whole numbers 100 to 106, whose stretch lands on halves (42.5, 127.5, 212.5).
std::vector<double> u16_values(Xoshiro& rng, std::int64_t width, std::int64_t height) {
  const auto pixels = static_cast<std::size_t>(width * height);
  std::vector<double> values(pixels * 3);
  std::vector<std::size_t> order(pixels);
  for (std::size_t i = 0; i < pixels; ++i) {
    order[i] = i;
  }
  rng.shuffle(order);
  for (std::size_t i = 0; i < pixels; ++i) {
    double wide = static_cast<double>(rng.integer(1000, 60001));
    if (rng.chance(0.01)) {
      wide = 0.0;
    } else if (rng.chance(0.01)) {
      wide = 65535.0;
    }
    values[i * 3] = wide;
    values[i * 3 + 1] = 5000.0;
    values[i * 3 + 2] = static_cast<double>(rng.integer(100, 107));
  }
  for (std::size_t k = 0; k < 20; ++k) {
    values[order[k] * 3 + 1] = 100.0;
    values[order[20 + k] * 3 + 1] = 9000.0;
  }
  return values;
}

// float32, three bands, every value a multiple of 1/16 (so that a
// difference of two is exact in float32 as in double) or NaN: scattered
// values with one in twenty NaN; a slope with a row of NaN; and NaN but for
// seven pixels.
std::vector<double> f32_values(Xoshiro& rng, std::int64_t width, std::int64_t height) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> values;
  std::vector<std::size_t> few;
  for (int k = 0; k < 7; ++k) {
    few.push_back(static_cast<std::size_t>(rng.integer(0, width * height)));
  }
  for (std::int64_t y = 0; y < height; ++y) {
    for (std::int64_t x = 0; x < width; ++x) {
      const auto pixel = static_cast<std::size_t>(y * width + x);
      values.push_back(rng.chance(0.05) ? nan
                                        : static_cast<double>(rng.integer(-800, 801)) / 16.0);
      values.push_back(y == 7 || rng.chance(0.02)
                           ? nan
                           : static_cast<double>(3 * x + 2 * y) / 16.0 - 20.0);
      const bool kept = std::find(few.begin(), few.end(), pixel) != few.end();
      values.push_back(kept ? static_cast<double>(rng.integer(-160, 161)) / 16.0 : nan);
    }
  }
  return values;
}

Json write_edge(const fs::path& root, Xoshiro& rng, hid_t h5, Json& stretch_cases) {
  const fs::path cascade = root / "cascade";
  const fs::path folder = cascade / "edge";
  const fs::path extra = cascade / "edge_extra";
  const fs::path extra2 = cascade / "edge_extra2";
  const fs::path gone = cascade / "gone";  // never written
  std::int64_t id = 1;
  const auto lab = [&](const std::string& class_name, double px, double py,
                       const std::optional<Json>& review = std::nullopt) {
    return label_entry(rng, id++, class_name, px, py, review);
  };
  const auto original = [](std::int64_t w, std::int64_t h) {
    return Json{{"original_width", w}, {"original_height", h}};
  };
  const auto merged = [](Json a, const Json& b) {
    a.update(b);
    return a;
  };

  std::vector<EdgeImage> images;
  const auto add = [&](const std::string& name, const fs::path& file, const std::string& named,
                       std::int64_t width, std::int64_t height, const std::string& dtype,
                       const Json& members, const Json& labels) {
    EdgeImage image;
    image.name = name;
    image.file = file;
    image.named = named;
    image.written = Written{file, width, height, 3, dtype};
    image.members = members;
    image.labels = labels;
    images.push_back(image);
  };

  // An image as named, with labels at every corner and edge, and the labels
  // mic leaves out: rejected, of unknown classes (case matters), both at once.
  add("plain", folder / "imagery" / "plain.tif", generic_utf8(folder / "imagery" / "plain.tif"),
      48, 40, "uint8",
      merged(merged(original(48, 40), geodesic_members(24.0, 20.0)),
             affine_members(0.3, -0.3, 32617)),  // the geodesic size wins over the affine
      Json::array({lab("disc", 0.5, 0.5), lab("square", 0.0, 0.0), lab("cross", 1.0, 1.0),
                   lab("disc", 1.0, 0.0), lab("square", 0.0, 1.0), lab("cross", 0.5, 0.0),
                   lab("disc", 0.0, 0.375), lab("square", 1.0, 0.6), lab("cross", 0.25, 1.0),
                   lab("disc", 0.3, 0.3, Json("rejected")), lab("boulder", 0.7, 0.7),
                   lab("Disc", 0.2, 0.8), lab("square", 0.6, 0.2, Json("accepted")),
                   lab("cross", 0.4, 0.9, Json("Rejected")),
                   lab("disc", 0.8, 0.4, Json(nullptr)),
                   lab("boulder", 0.9, 0.9, Json("rejected"))}));
  // A relative path: found under the project's folder.
  add("relative", folder / "imagery" / "relative.tif", "imagery/relative.tif", 44, 36, "uint8",
      merged(original(44, 36), geodesic_members(17.6, 14.4)),
      Json::array({lab("square", 0.25, 0.75), lab("cross", 0.999, 0.001)}));
  // Paths that no longer exist, found by the file's name in the project's folder.
  add("byname", folder / "byname.tif", generic_utf8(folder / "moved" / "byname.tif"), 40, 40,
      "uint8", merged(original(40, 40), geodesic_members(20.0, 20.0)),
      Json::array({lab("disc", 0.125, 0.875)}));
  add("byname_relative", folder / "byname_relative.tif", "old/byname_relative.tif", 36, 30,
      "uint8", merged(original(36, 30), geodesic_members(18.0, 15.0)),
      Json::array({lab("cross", 0.5, 0.5, Json("rejected")), lab("cross", 0.75, 0.25)}));
  // Found only in an --images folder: the first given that has it (the
  // second folder has another file of the same name, of another size).
  add("elsewhere", extra / "elsewhere.tif", generic_utf8(gone / "elsewhere.tif"), 50, 30,
      "uint8", merged(original(50, 30), geodesic_members(25.0, 15.0)),
      Json::array({lab("disc", 0.1, 0.2), lab("square", 0.9, 0.8)}));
  add("second", extra2 / "second.tif", generic_utf8(gone / "second.tif"), 32, 32, "uint8",
      merged(original(32, 32), geodesic_members(16.0, 16.0)),
      Json::array({lab("square", 0.5, 0.25)}));
  // No original size (missing, or 0): labels in pixels, edges included.
  add("nosize", folder / "imagery" / "nosize.tif",
      generic_utf8(folder / "imagery" / "nosize.tif"), 40, 30, "uint8",
      geodesic_members(20.0, 15.0),
      Json::array({lab("disc", 0.0, 0.0), lab("square", 40.0, 30.0), lab("cross", 12.5, 7.25),
                   lab("disc", 39.999, 0.5), lab("square", 20.0, 15.0, Json("rejected"))}));
  add("zerosize", folder / "imagery" / "zerosize.tif",
      generic_utf8(folder / "imagery" / "zerosize.tif"), 36, 28, "uint8",
      merged(original(0, 0), geodesic_members(18.0, 14.0)),
      Json::array({lab("cross", 1.0, 1.0), lab("disc", 35.5, 27.5)}));
  // Ground from a UTM affine only: |a| and |e| (signs either way), zones at
  // both ends of both ranges; a UTF-8 file name.
  const fs::path utf8_name = from_utf8("caf\xC3\xA9_utm.tif");
  add("utm", folder / "imagery" / utf8_name, generic_utf8(folder / "imagery" / utf8_name), 40,
      32, "uint8",
      merged(original(40, 32), affine_members(0.25, -0.25, 32633)),
      Json::array({lab("disc", 0.5, 0.5), lab("cross", 1.0, 0.5)}));
  add("utm_south", folder / "imagery" / "utm_south.tif",
      generic_utf8(folder / "imagery" / "utm_south.tif"), 30, 30, "uint8",
      merged(original(30, 30), affine_members(-0.5, 0.5, 32760)),
      Json::array({lab("square", 0.5, 0.5)}));
  add("utm_first", folder / "imagery" / "utm_first.tif",
      generic_utf8(folder / "imagery" / "utm_first.tif"), 30, 20, "uint8",
      merged(original(30, 20), affine_members(0.6, -0.6, 32601)),
      Json::array({lab("cross", 0.5, 0.5)}));
  // No ground size: mic needs --gsd.
  add("noground", folder / "imagery" / "noground.tif",
      generic_utf8(folder / "imagery" / "noground.tif"), 30, 24, "uint8", original(30, 24),
      Json::array({lab("disc", 0.5, 0.5)}));
  add("webmerc", folder / "imagery" / "webmerc.tif",
      generic_utf8(folder / "imagery" / "webmerc.tif"), 30, 24, "uint8",
      merged(original(30, 24), affine_members(0.5, -0.5, 3857)),
      Json::array({lab("square", 0.0, 1.0)}));
  add("ups", folder / "imagery" / "ups.tif", generic_utf8(folder / "imagery" / "ups.tif"), 24,
      24, "uint8", merged(original(24, 24), affine_members(0.5, -0.5, 32661)),
      Json::array({lab("cross", 0.5, 0.5)}));
  add("zone_gap", folder / "imagery" / "zone_gap.tif",
      generic_utf8(folder / "imagery" / "zone_gap.tif"), 24, 20, "uint8",
      merged(original(24, 20), affine_members(0.5, -0.5, 32700)),
      Json::array({lab("disc", 0.25, 0.25)}));
  // Different metres a pixel across and down.
  add("aniso", folder / "imagery" / "aniso.tif", generic_utf8(folder / "imagery" / "aniso.tif"),
      60, 40, "uint8", merged(original(60, 40), geodesic_members(30.0, 24.0)),
      Json::array({lab("square", 0.5, 0.5), lab("disc", 1.0, 0.0)}));
  // To be stretched to bytes.
  add("u16", folder / "imagery" / "u16.tif", generic_utf8(folder / "imagery" / "u16.tif"), 48,
      40, "uint16", merged(original(48, 40), geodesic_members(24.0, 20.0)),
      Json::array({lab("disc", 0.5, 0.5), lab("cross", 0.0, 0.5)}));
  add("f32", folder / "imagery" / "f32.tif", generic_utf8(folder / "imagery" / "f32.tif"), 48,
      40, "float32", merged(original(48, 40), geodesic_members(19.2, 16.0)),
      Json::array({lab("square", 0.5, 0.5)}));
  // The file is smaller than GeoLabeller's original: fractions are of the
  // size read.
  add("resized", folder / "imagery" / "resized.tif",
      generic_utf8(folder / "imagery" / "resized.tif"), 60, 40, "uint8",
      merged(original(120, 80), geodesic_members(30.0, 20.0)),
      Json::array({lab("disc", 0.5, 0.5), lab("square", 1.0, 1.0), lab("cross", 0.1, 0.9)}));
  // Small enough that a coarse ground resolution makes it a pixel.
  add("tiny", folder / "imagery" / "tiny.tif", generic_utf8(folder / "imagery" / "tiny.tif"), 8,
      6, "uint8", merged(original(8, 6), geodesic_members(4.0, 3.0)),
      Json::array({lab("disc", 0.5, 0.5)}));

  // The files.
  for (EdgeImage& image : images) {
    const std::int64_t w = image.written.width;
    const std::int64_t h = image.written.height;
    if (image.written.dtype == "uint16") {
      image.values = u16_values(rng, w, h);
    } else if (image.written.dtype == "float32") {
      image.values = f32_values(rng, w, h);
    } else {
      image.values = plain_bytes(rng, w, h);
    }
    write_image(image.file, w, h, 3, image.written.dtype, image.values);
  }
  // The decoy in the second images folder: same name, another size.
  write_image(extra2 / "elsewhere.tif", 30, 50, 3, "uint8", plain_bytes(rng, 30, 50));

  Json entries = Json::array();
  for (const EdgeImage& image : images) {
    Json entry = {{"path", image.named}, {"name", image.name}, {"group", "edge"}};
    entry.update(image.members);
    entry["labels"] = image.labels;
    entries.push_back(entry);
  }
  const Json project = project_file(entries, id);
  write_json(folder / "edge.geolabel", project);

  ProjectContext context{root, folder, {extra, extra2}, kEdgeGsd, kEdgePairs};
  Json records = Json::array();
  for (std::size_t n = 0; n < images.size(); ++n) {
    records.push_back(image_record(entries[n], n, images[n].written, context));
  }

  // The stretch of the two images that are not bytes.
  const h5w::Group group = h5w::group(h5, "stretch");
  for (std::size_t n = 0; n < images.size(); ++n) {
    const EdgeImage& image = images[n];
    if (image.written.dtype == "uint8") {
      continue;
    }
    const std::int64_t w = image.written.width;
    const std::int64_t h = image.written.height;
    const oracle::Stretched stretched = oracle::stretch(image.values, h, w, 3);
    const h5w::Group one = h5w::group(group.get(), image.name);
    const std::vector<hsize_t> shape = {static_cast<hsize_t>(h), static_cast<hsize_t>(w), 3};
    put(one.get(), "values", image.values, shape);
    put(one.get(), "expected", stretched.bytes, shape);
    stretch_cases.push_back({{"image", n},
                             {"file", relative_name(image.file, root)},
                             {"dtype", image.written.dtype},
                             {"h5", "stretch/" + image.name},
                             {"lo", stretched.lo},
                             {"hi", stretched.hi}});
  }

  Json pairs = Json::array();
  for (const auto& [metres, pixels] : kEdgePairs) {
    pairs.push_back({metres, pixels});
  }
  return {{"file", relative_name(folder / "edge.geolabel", root)},
          {"classes", kClasses},
          {"bands", 3},
          {"needs_gsd", true},
          {"gsd", kEdgeGsd},
          {"images_folders", {relative_name(extra, root), relative_name(extra2, root)}},
          {"pairs", pairs},
          {"images", records},
          {"splits", project_splits(project)}};
}

// ---- projects mic must refuse ---------------------------------------------------------

Json write_refusals(const fs::path& root, Xoshiro& rng) {
  const fs::path folder = root / "cascade" / "refuse";
  fs::create_directories(folder);
  write_image(folder / "present.tif", 20, 20, 3, "uint8", plain_bytes(rng, 20, 20));
  std::vector<double> grey;
  for (int i = 0; i < 20 * 20; ++i) {
    grey.push_back(static_cast<double>(rng.integer(0, 256)));
  }
  write_image(folder / "grey.tif", 20, 20, 1, "uint8", grey);
  const Json ground = geodesic_members(10.0, 10.0);
  const auto entry = [&](const fs::path& path, const std::string& name) {
    Json e = {{"path", generic_utf8(path)}, {"name", name}, {"group", "refuse"},
              {"original_width", 20}, {"original_height", 20}};
    e.update(ground);
    e["labels"] = Json::array({label_entry(rng, 1, "disc", 0.5, 0.5)});
    return e;
  };
  const fs::path nowhere = root / "cascade" / "gone" / "nowhere.tif";
  write_json(folder / "missing.geolabel",
             project_file(Json::array({entry(folder / "present.tif", "present"),
                                       entry(nowhere, "nowhere")}),
                          2));
  write_json(folder / "bands.geolabel",
             project_file(Json::array({entry(folder / "present.tif", "present"),
                                       entry(folder / "grey.tif", "grey")}),
                          2));
  return Json::array(
      {{{"file", relative_name(folder / "missing.geolabel", root)},
        {"why", "an image found nowhere (as named, by name in the project folder, no --images)"},
        {"names", generic_utf8(nowhere)}},
       {{"file", relative_name(folder / "bands.geolabel", root)},
        {"why", "images with different numbers of bands (3 and 1)"},
        {"names", generic_utf8(folder / "grey.tif")}}});
}

// ---- sets by group --------------------------------------------------------------------

// A group as an image's entry has it, and the set it is meant to be in:
// written down here by hand, and held against the oracle's reading of
// group_splits.
struct Grouped {
  Json group;          // text; null
  bool member = true;  // false: the entry has no "group" at all
  const char* set = "none";
};

void put_group(Json& entry, const Grouped& grouped) {
  if (grouped.member) {
    entry["group"] = grouped.group;
  } else {
    entry.erase("group");
  }
}

// The entry's set by the oracle, which must be the one designed.
std::string checked_set(const Json& project, const Json& entry, const Grouped& grouped) {
  const std::string set = oracle::set_of(project, entry);
  if (set != grouped.set) {
    throw std::logic_error(std::format("the kit's design and its reading of group_splits "
                                       "differ: {} in {}, designed {}",
                                       set, entry.value("group", Json()).dump(), grouped.set));
  }
  return set;
}

Json unread_entries(const Json& group_splits) {
  Json unread = Json::array();
  for (const auto& [group, value] : group_splits.items()) {
    const bool word = value.is_string() &&
                      (value == "train" || value == "validate" || value == "test" ||
                       value == "none");
    if (!word) {
      unread.push_back(group);
    }
  }
  return unread;
}

// sets/sets.geolabel: the learn project's scenes, each in a group, with a
// group_splits. sets/rules.geolabel: images that are nowhere, one for each
// turn of the rule.
Json write_sets(const fs::path& root, const Json& learn, const Json& learn_spec) {
  const fs::path folder = root / "cascade" / "sets";
  fs::create_directories(folder);

  // ---- the scenes
  Json scene_splits = Json::object();
  scene_splits["survey"] = "train";
  scene_splits["survey/east"] = "training";  // no word of the four
  scene_splits["survey/north"] = "validate";
  scene_splits["survey/north/rejects"] = "none";
  scene_splits["survey/north/rejects/kept"] = "test";
  scene_splits["wrecks"] = "test";
  scene_splits["wrecks/shallow"] = 3;  // not text
  const std::vector<std::pair<std::string, Grouped>> scenes = {
      {"scene_01", {"survey", true, "train"}},
      {"scene_02", {"survey/south", true, "train"}},
      {"scene_03", {"survey/south/pass_2/deep", true, "train"}},
      {"scene_04", {"/survey/south/", true, "train"}},
      {"scene_05", {"survey/east", true, "train"}},
      {"scene_06", {"survey/north", true, "validate"}},
      {"scene_07", {"survey/north/pass_2", true, "validate"}},
      {"scene_08", {"survey/north/rejects", true, "none"}},
      {"scene_09", {"survey/north/rejects/kept", true, "test"}},
      {"scene_10", {"wrecks/shallow", true, "test"}},
      {"scene_11", {"surveyor", true, "none"}},
      {"scene_12", {nullptr, false, "none"}}};
  Json project = learn;
  project["version"] = "5.4";
  project["group_splits"] = scene_splits;
  Json records = Json::array();
  Json counts = Json::object();
  for (const char* set : {"train", "validate", "test", "none"}) {
    counts[set] = {{"images", 0}, {"labels", 0}};
  }
  for (std::size_t n = 0; n < project.at("images").size(); ++n) {
    Json& entry = project["images"][n];
    const std::string name = entry.at("name").get<std::string>();
    const auto designed = std::find_if(scenes.begin(), scenes.end(),
                                       [&](const auto& scene) { return scene.first == name; });
    if (designed == scenes.end()) {
      throw std::logic_error("the sets project has no group for " + name);
    }
    put_group(entry, designed->second);
    const std::string set = checked_set(project, entry, designed->second);
    const std::size_t labels = learn_spec.at("images").at(n).at("labels").size();
    records.push_back({{"index", n},
                       {"name", name},
                       {"path", entry.at("path")},
                       {"group", designed->second.member ? designed->second.group : Json()},
                       {"set", set},
                       {"labels", labels}});
    counts[set]["images"] = counts[set]["images"].get<std::size_t>() + 1;
    counts[set]["labels"] = counts[set]["labels"].get<std::size_t>() + labels;
  }
  write_json(folder / "sets.geolabel", project);

  // ---- the rule, turn by turn
  Json rule_splits = Json::object();
  rule_splits["a"] = "train";
  rule_splits["a/b"] = "validate";
  rule_splits["a/b/c"] = "none";
  rule_splits["a/b/c/d"] = "test";
  rule_splits["a/x"] = "Train";                  // the words are lower case
  rule_splits["a/y"] = nullptr;                  // not text
  rule_splits["a/z"] = Json::array({"test"});    // not text
  rule_splits["t"] = "test";
  rule_splits["t/"] = "train";      // a path written with a slash at its end is no group's
  rule_splits["/u"] = "validate";   // nor one with a slash at its start
  rule_splits["v//w"] = "validate"; // a name that is empty is a name
  rule_splits[""] = "train";        // no group is no group
  rule_splits["n"] = "none";        // none under no set
  rule_splits["n/in"] = "validate";
  rule_splits["caf\xC3\xA9/\xC3\xA9t\xC3\xA9"] = "test";
  const std::vector<Grouped> rules = {
      {"a", true, "train"},                  // its own entry
      {"a/b", true, "validate"},             // its own, not the group's above
      {"a/b/c", true, "none"},               // "none"
      {"a/b/c/d", true, "test"},             // a set again under "none"
      {"a/b/c/e", true, "none"},             // "none" from above: the search stops at it
      {"a/b/c/d/e/f", true, "test"},         // two groups above
      {"a/q", true, "train"},                // the group above
      {"a/b/q/r", true, "validate"},         // the nearest above, not the first
      {"a/x", true, "train"},                // an entry that says nothing is passed over
      {"a/y", true, "train"},
      {"a/z", true, "train"},
      {"A", true, "none"},                   // case matters
      {"ab", true, "none"},                  // a name that begins as another does
      {" a", true, "none"},                  // nothing is trimmed but '/'
      {"t", true, "test"},
      {"t/", true, "test"},                  // slashes at the ends are not part of the path
      {"/t", true, "test"},
      {"//t//", true, "test"},
      {"a/b/", true, "validate"},
      {"u", true, "none"},                   // "/u" is no entry for u
      {"/u", true, "none"},
      {"v//w", true, "validate"},            // the path as written, the middle untouched
      {"v//w/x", true, "validate"},
      {"v/w", true, "none"},
      {"a//b", true, "train"},               // cut to "a/" (no entry), then to "a"
      {"", true, "none"},                    // no group, whatever "" is given
      {"/", true, "none"},
      {nullptr, false, "none"},              // no "group" member
      {nullptr, true, "none"},               // "group": null
      {"n", true, "none"},
      {"n/in", true, "validate"},            // a set under a "none" with nothing above
      {"n/out", true, "none"},
      {"caf\xC3\xA9/\xC3\xA9t\xC3\xA9/x", true, "test"},  // UTF-8, byte for byte
      {"caf\xC3\xA9", true, "none"},
      {"cafe/ete", true, "none"}};
  Json rule_images = Json::array();
  for (std::size_t k = 0; k < rules.size(); ++k) {
    Json entry = {{"path", std::format("nowhere/rule_{:02d}.tif", k + 1)},
                  {"name", std::format("rule_{:02d}", k + 1)},
                  {"labels", Json::array()}};
    put_group(entry, rules[k]);
    rule_images.push_back(entry);
  }
  Json rule_project = project_file(rule_images, 1);
  rule_project["version"] = "5.4";
  rule_project["group_splits"] = rule_splits;
  Json rule_records = Json::array();
  for (std::size_t k = 0; k < rules.size(); ++k) {
    const Json& entry = rule_project.at("images").at(k);
    rule_records.push_back({{"index", k},
                            {"path", entry.at("path")},
                            {"group", rules[k].member ? rules[k].group : Json()},
                            {"has_group", rules[k].member},
                            {"set", checked_set(rule_project, entry, rules[k])}});
  }
  write_json(folder / "rules.geolabel", rule_project);

  return {{"scenes",
           {{"file", relative_name(folder / "sets.geolabel", root)},
            {"group_splits", scene_splits},
            {"unread", unread_entries(scene_splits)},
            {"images", records},
            {"counts", counts},
            {"dealt", project_splits(project)}}},
          {"rules",
           {{"file", relative_name(folder / "rules.geolabel", root)},
            {"group_splits", rule_splits},
            {"unread", unread_entries(rule_splits)},
            {"images", rule_records}}}};
}

}  // namespace

Json write_projects(const fs::path& fixtures, hid_t h5, std::uint64_t seed) {
  const fs::path root = fs::absolute(fixtures).lexically_normal();
  Xoshiro rng(seed ^ 0xC45CADEULL);
  Json stretch = Json::array();
  Json learn;  // the learn project as written
  Json projects = {{"learn", write_learn(root, rng, learn)}};
  projects["edge"] = write_edge(root, rng, h5, stretch);
  const Json refusals = write_refusals(root, rng);
  // The sets projects draw nothing: the ones before them stay as they were.
  const Json sets = write_sets(root, learn, projects.at("learn"));
  return {{"projects", projects}, {"refusals", refusals}, {"stretch", stretch}, {"sets", sets}};
}

}  // namespace mic::kit::cascade
