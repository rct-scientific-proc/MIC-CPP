// The cascade's made-up cases and their answers (see cascade_fixtures.cpp
// for the layout): splits, the Gaussian radius, chips, targets, proposals,
// and proposals against labels.
#include "kit/cascade_projects.h"

#include "kit/h5w.h"
#include "kit/oracle_cascade.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace mic::kit::cascade {

namespace {

namespace oracle = oracle_cascade;
using oracle::Xoshiro;

hsize_t dim(std::int64_t n) { return static_cast<hsize_t>(n); }

// ---- splits ---------------------------------------------------------------------------

// Paths whose byte order is not the order a person would sort them in:
// upper case before lower, "img10" before "img2", UTF-8 after ASCII,
// absolute and relative mixed.
std::vector<std::string> made_up_paths(Xoshiro& rng, std::int64_t n) {
  const std::vector<std::string> folders = {"C:/survey/", "/data/", "imagery/", "",
                                            "D:/Bilder/caf\xC3\xA9/"};
  const std::vector<std::string> stems = {"img{}", "IMG_{}", "scene_{:02}", "\xC3\xA9t\xC3\xA9_{}",
                                          "Zebra{}"};
  const std::vector<std::string> extensions = {".tif", ".TIF", ".png"};
  std::vector<std::string> paths;
  while (static_cast<std::int64_t>(paths.size()) < n) {
    const std::string& folder = folders[static_cast<std::size_t>(rng.integer(0, 5))];
    const std::string& stem = stems[static_cast<std::size_t>(rng.integer(0, 5))];
    const std::int64_t number = rng.integer(1, 3 * n + 3);
    const std::string& extension = extensions[static_cast<std::size_t>(rng.integer(0, 3))];
    const std::string path = folder + std::vformat(stem, std::make_format_args(number)) + extension;
    bool fresh = true;
    for (const std::string& other : paths) {
      fresh = fresh && other != path;
    }
    if (fresh) {
      paths.push_back(path);
    }
  }
  return paths;
}

Json split_cases(Xoshiro& rng) {
  struct Case {
    std::int64_t n;
    std::array<std::int64_t, 3> shares;
    std::uint64_t seed;
  };
  const std::vector<Case> cases = {
      {1, {70, 15, 15}, 0},    {2, {70, 15, 15}, 0},     {3, {70, 15, 15}, 0},
      {4, {70, 15, 15}, 0},    {10, {70, 15, 15}, 0},    {10, {70, 15, 15}, 1},
      {30, {70, 15, 15}, 0},   {50, {70, 15, 15}, 3},    {7, {80, 20, 0}, 0},
      {5, {1, 1, 1}, 0},       {2, {10, 45, 45}, 0},     {1, {1, 99, 0}, 0},
      {3, {1, 1, 1}, 2},       {2, {1, 1, 1}, 0},        {4, {1, 3, 4}, 0},
      {6, {2, 1, 1}, 5},       {12, {100, 0, 0}, 0},     {9, {70, 0, 30}, 0},
      {1, {70, 0, 30}, 0},     {25, {60, 20, 20}, 12345}, {40, {70, 15, 15}, 2147483647},
      {100, {70, 15, 15}, 42}, {200, {70, 15, 15}, 0}};
  Json out = Json::array();
  for (const Case& c : cases) {
    const std::vector<std::string> paths = made_up_paths(rng, c.n);
    const oracle::SplitDraw draw =
        oracle::split_images(paths, c.shares[0], c.shares[1], c.shares[2], c.seed);
    Json names = Json::array();
    for (const std::uint8_t split : draw.split) {
      names.push_back(oracle::split_name(split));
    }
    out.push_back({{"n", c.n},
                   {"split", c.shares},
                   {"seed", c.seed},
                   {"paths", paths},
                   {"byte_order", draw.byte_order},
                   {"shuffled", draw.shuffled},
                   {"expected", names},
                   {"counts",
                    {{"train", draw.counts.train},
                     {"validate", draw.counts.validate},
                     {"test", draw.counts.test}}}});
  }
  return out;
}

// ---- the radius -----------------------------------------------------------------------

Json radius_table() {
  Json radii = Json::array();
  for (std::int64_t d = 1; d <= 40; ++d) {
    const oracle::Radius r = oracle::gaussian_radius(d);
    if (oracle::near_whole(std::min({r.r1, r.r2, r.r3}))) {
      throw std::logic_error("a radius within rounding of a whole number");
    }
    radii.push_back({{"cells_across", d},
                     {"r1", r.r1},
                     {"r2", r.r2},
                     {"r3", r.r3},
                     {"radius", r.r},
                     {"sigma", r.sigma}});
  }
  struct Size {
    double object_metres;
    double metres;
    std::int64_t pixels;
  };
  const std::vector<Size> sizes = {{6.0, 12.0, 24}, {8.0, 12.0, 24}, {5.0, 10.0, 25},
                                   {8.0, 16.0, 32}, {3.5, 7.0, 9},   {16.0, 16.0, 32},
                                   {0.5, 12.0, 24}, {6.0, 12.0, 32}, {7.5, 15.0, 16},
                                   {2.0, 12.0, 24}, {20.0, 12.0, 24}};
  Json cells = Json::array();
  for (const Size& size : sizes) {
    const double exact = size.object_metres * static_cast<double>(size.pixels) / size.metres / 4.0;
    if (oracle::near_whole(exact)) {
      throw std::logic_error("cells across within rounding of a whole number");
    }
    const std::int64_t d = oracle::cells_across(size.object_metres, size.pixels, size.metres);
    cells.push_back({{"object_metres", size.object_metres},
                     {"metres", size.metres},
                     {"pixels", size.pixels},
                     {"cells_across", d},
                     {"radius", oracle::gaussian_radius(d).r}});
  }
  return {{"by_cells", radii}, {"by_size", cells}};
}

// ---- chips ----------------------------------------------------------------------------

Json chip_cases(Xoshiro& rng, hid_t h5) {
  struct Case {
    std::int64_t width;
    std::int64_t height;
    std::int64_t bands;
    std::int64_t pixels;
    std::vector<std::array<double, 2>> positions;
  };
  const std::vector<Case> cases = {
      // inside, at each corner, on the far edges (x = W'), outside
      {9, 7, 3, 4,
       {{4.5, 3.5}, {0.0, 0.0}, {8.99, 6.99}, {9.0, 7.0}, {-0.5, 3.0}, {4.2, 0.0}, {0.0, 6.5},
        {8.5, 0.5}}},
      // far larger than the image: mirrored again and again
      {5, 3, 1, 24, {{2.5, 1.5}, {0.0, 0.0}, {4.9, 2.9}}},
      // an odd side: P / 2 rounded down
      {12, 10, 3, 5, {{6.0, 5.0}, {0.5, 0.5}, {11.5, 9.5}, {12.0, 10.0}, {-1.25, -0.75},
                      {6.999, 4.001}}},
      {1, 1, 3, 3, {{0.5, 0.5}, {0.0, 0.0}, {1.0, 1.0}}},
      {16, 16, 4, 8, {{8.0, 8.0}, {0.0, 15.5}, {15.9, 0.0}, {3.5, 12.25}}},
      {7, 11, 1, 7, {{3.5, 5.5}, {0.0, 0.0}, {6.99, 10.99}}},
  };
  const h5w::Group group = h5w::group(h5, "chips");
  Json out = Json::array();
  for (std::size_t n = 0; n < cases.size(); ++n) {
    const Case& c = cases[n];
    std::vector<std::uint8_t> image;
    for (std::int64_t i = 0; i < c.width * c.height * c.bands; ++i) {
      image.push_back(static_cast<std::uint8_t>(rng.integer(0, 256)));
    }
    std::vector<std::uint8_t> chips;
    std::vector<double> positions;
    Json listed = Json::array();
    for (const auto& [x, y] : c.positions) {
      const std::vector<std::uint8_t> one =
          oracle::chip(image, c.height, c.width, c.bands, x, y, c.pixels);
      chips.insert(chips.end(), one.begin(), one.end());
      positions.push_back(x);
      positions.push_back(y);
      listed.push_back({x, y});
    }
    const std::string name = std::format("{:02d}", n);
    const h5w::Group one = h5w::group(group.get(), name);
    put(one.get(), "image", image, {dim(c.height), dim(c.width), dim(c.bands)});
    put(one.get(), "positions", positions, {dim(std::ssize(c.positions)), 2});
    put(one.get(), "expected", chips,
                 {dim(std::ssize(c.positions)), dim(c.pixels), dim(c.pixels), dim(c.bands)});
    out.push_back({{"h5", "chips/" + name},
                   {"width", c.width},
                   {"height", c.height},
                   {"bands", c.bands},
                   {"pixels", c.pixels},
                   {"positions", listed}});
  }
  return out;
}

// ---- targets --------------------------------------------------------------------------

Json target_cases(Xoshiro& rng, hid_t h5) {
  struct Case {
    std::int64_t tile;
    std::int64_t classes;
    std::int64_t cells_across;
    std::vector<oracle::TilePoint> points;
    std::string about;
  };
  const double just_below = 0x1.0p-20;  // exact: a point a hair before a cell's border
  std::vector<Case> cases;
  cases.push_back(
      {64, 3, 4,
       {{10.0, 10.0, 0},          // cell (2, 2), offset (0.5, 0.5)
        {12.0, 10.5, 0},          // the next cell: two Gaussians of one class overlap
        {8.0, 8.0, 1},            // cell (2, 2) again, another class: its offset is not kept
        {11.0, 9.0, 0},           // cell (2, 2) a third time, the first's class
        {0.0, 0.0, 2},            // the first cell
        {63.999, 63.999, 2},      // the last cell
        {64.0, 20.0, 1},          // outside: the cell past the last
        {-0.001, 30.0, 1},        // outside: before the first
        {32.0 - just_below, 32.0, 2},  // either side of a border
        {2.0, 66.0, 0}},          // outside, below
       "r = 1: overlaps, shared cells, the grid's edges, points outside"});
  cases.push_back({32, 3, 3,
                   {{1.0, 1.0, 0}, {5.0, 1.0, 0}, {16.0, 16.0, 1}, {31.9, 31.9, 2},
                    {31.9, 0.1, 1}},
                   "r = 0: single cells"});
  {
    Case c{64, 2, 8, {}, "r = 2: random points, some close together, some just outside"};
    for (int k = 0; k < 10; ++k) {
      c.points.push_back({rng.uniform(0.0, 64.0), rng.uniform(0.0, 64.0),
                          static_cast<std::int32_t>(rng.integer(0, 2))});
    }
    c.points.push_back({c.points[0].x + 3.0, c.points[0].y + 2.0, c.points[0].class_index});
    c.points.push_back({c.points[1].x - 5.0, c.points[1].y, 1 - c.points[1].class_index});
    c.points.push_back({-2.0, 10.0, 0});   // outside: its Gaussian would reach in
    c.points.push_back({66.0, 66.0, 1});
    c.points.push_back({30.0, 64.5, 0});
    cases.push_back(c);
  }
  {
    Case c{128, 3, 15, {}, "r = 4: clusters of overlapping Gaussians"};
    for (int cluster = 0; cluster < 4; ++cluster) {
      const double cx = rng.uniform(8.0, 120.0);
      const double cy = rng.uniform(8.0, 120.0);
      for (int k = 0; k < 4; ++k) {
        c.points.push_back({cx + rng.uniform(-10.0, 10.0), cy + rng.uniform(-10.0, 10.0),
                            static_cast<std::int32_t>(rng.integer(0, 3))});
      }
    }
    c.points.push_back({-8.0, 50.0, 0});
    c.points.push_back({50.0, 130.0, 2});
    cases.push_back(c);
  }
  {
    Case c{64, 1, 11, {}, "r = 3: points on and a hair before cell borders"};
    for (int k = 1; k < 8; ++k) {
      const double border = 8.0 * k;
      c.points.push_back({border, border, 0});
      c.points.push_back({border - just_below, 63.0 - border, 0});
    }
    c.points.push_back({64.0 - just_below, 64.0 - just_below, 0});
    cases.push_back(c);
  }

  const h5w::Group group = h5w::group(h5, "targets");
  Json out = Json::array();
  for (std::size_t n = 0; n < cases.size(); ++n) {
    const Case& c = cases[n];
    const std::int64_t cells = c.tile / 4;
    const oracle::Radius radius = oracle::gaussian_radius(c.cells_across);
    const oracle::Targets t = oracle::targets(c.points, c.classes, cells, cells, radius.r);
    std::vector<double> points;
    Json listed = Json::array();
    Json per_point = Json::array();
    for (std::size_t k = 0; k < c.points.size(); ++k) {
      const oracle::TilePoint& p = c.points[k];
      points.insert(points.end(), {p.x, p.y, static_cast<double>(p.class_index)});
      listed.push_back({p.x, p.y, p.class_index});
      per_point.push_back({{"cell", t.cells[k]},
                           {"in_grid", t.in_grid[k] != 0},
                           {"offset", t.offsets[k]},
                           {"offset_kept", t.offset_kept[k] != 0}});
    }
    const std::string name = std::format("{:02d}", n);
    const h5w::Group one = h5w::group(group.get(), name);
    put(one.get(), "points", points, {dim(std::ssize(c.points)), 3});
    put(one.get(), "heat", t.heat, {dim(c.classes), dim(cells), dim(cells)});
    put(one.get(), "offset", t.offset, {2, dim(cells), dim(cells)});
    put(one.get(), "mask", t.mask, {dim(cells), dim(cells)});
    out.push_back({{"h5", "targets/" + name},
                   {"about", c.about},
                   {"tile", c.tile},
                   {"classes", c.classes},
                   {"cells_across", c.cells_across},
                   {"radius", radius.r},
                   {"sigma", radius.sigma},
                   {"grid", {cells, cells}},
                   {"points", listed},
                   {"counted", t.counted},
                   {"per_point", per_point}});
  }
  return out;
}

// ---- proposals ------------------------------------------------------------------------

// Proposals thinned to one an object: the ground a pixel of the image covers,
// the radius and the most kept.
struct Thinning {
  double metres_x = 1.0;
  double metres_y = 1.0;
  double radius = 0.0;
  std::int64_t max_count = 1000;
};

struct ProposalCase {
  std::string about;
  std::int64_t classes = 1;
  std::int64_t height = 0;  // cells
  std::int64_t width = 0;
  std::vector<float> heat;
  std::vector<float> offset;
  double floor = 0.05;
  std::int64_t max_proposals = 1000;
  oracle::Scale scale;
  std::vector<Thinning> thinnings;
};

// Every peak placed by hand on an 8 x 10 grid (K = 2) over a background
// below the floor: a plateau of two, a run of three with a higher diagonal
// neighbour at one end, peaks at corners and edges, one in the padding,
// classes equal in one cell, a cell beaten by a neighbour one float
// higher, a score exactly at the floor and one a float below it.
ProposalCase hand_made(Xoshiro& rng) {
  ProposalCase c;
  c.about = "hand-made peaks";
  c.classes = 2;
  c.height = 8;
  c.width = 10;
  c.floor = 0.25;
  c.scale = {74, 60, 37, 30};  // padded to 40 x 32: column 9 and row 7 reach past the image
  const auto cells = static_cast<std::size_t>(c.height * c.width);
  c.heat.resize(2 * cells);
  for (float& value : c.heat) {
    value = static_cast<float>(rng.uniform(0.0, 0.2));
  }
  c.offset.resize(2 * cells);
  for (float& value : c.offset) {
    value = static_cast<float>(rng.uniform(-0.3, 1.3));
  }
  const auto set = [&](std::int64_t row, std::int64_t col, float class0, float class1, float ox,
                       float oy) {
    const auto cell = static_cast<std::size_t>(row * c.width + col);
    c.heat[cell] = class0;
    c.heat[cells + cell] = class1;
    c.offset[cell] = ox;
    c.offset[cells + cell] = oy;
  };
  set(1, 1, 0.8F, 0.1F, 0.5F, 0.5F);  // a plateau of two
  set(1, 2, 0.8F, 0.1F, -0.25F, 1.25F);
  set(6, 8, 0.1F, 0.8F, 0.5F, 0.5F);  // and a third cell of that score, apart
  set(0, 4, 0.1F, 0.4F, 0.5F, 0.0F);  // a run of three
  set(0, 5, 0.1F, 0.4F, 0.5F, 0.0F);
  set(0, 6, 0.1F, 0.4F, 0.5F, 0.0F);
  set(1, 7, 0.45F, 0.1F, 0.5F, 0.5F);  // higher than the run's end, diagonally
  set(0, 9, 0.1F, 0.6F, 0.05F, 0.5F);  // the top right corner, in the image
  set(4, 9, 0.7F, 0.1F, 0.6F, 0.5F);   // the right edge, in the padding (x' = 38.4)
  set(6, 5, 0.9F, 0.9F, 0.5F, 0.5F);   // classes equal: the first
  set(5, 2, 0.3F, 0.35F, 0.5F, 0.5F);  // the second class higher
  set(3, 5, 0.5F, 0.1F, 0.5F, 0.5F);   // beaten by its neighbour, one float higher
  set(3, 6, std::nextafter(0.5F, 1.0F), 0.1F, 0.5F, 0.5F);
  set(7, 0, 0.1F, 0.25F, 0.5F, 0.25F);  // exactly the floor, bottom left
  set(3, 1, std::nextafter(0.25F, 0.0F), 0.1F, 0.5F, 0.5F);  // a float below it
  // Two pixels of the image a resampled pixel: 0.5 m a pixel is a metre a
  // resampled pixel. The plateau's two peaks are 3 m apart on the ground.
  c.thinnings = {{0.5, 0.5, 0.0, 1000}, {0.5, 0.5, 3.0, 1000}, {0.4, 0.6, 6.0, 1000},
                 {0.5, 0.5, 30.0, 2}};
  return c;
}

// Smooth bumps of each class over low noise.
ProposalCase bumps(Xoshiro& rng) {
  ProposalCase c;
  c.about = "random bumps";
  c.classes = 3;
  c.height = 16;
  c.width = 24;
  c.floor = 0.05;
  c.scale = {120, 81, 90, 61};
  const auto cells = static_cast<std::size_t>(c.height * c.width);
  c.heat.assign(3 * cells, 0.0F);
  std::vector<double> heat(3 * cells, 0.0);
  for (double& value : heat) {
    value = rng.uniform(0.0, 0.03);
  }
  for (int bump = 0; bump < 14; ++bump) {
    const auto k = static_cast<std::size_t>(rng.integer(0, 3));
    const double cx = rng.uniform(0.0, static_cast<double>(c.width));
    const double cy = rng.uniform(0.0, static_cast<double>(c.height));
    const double peak = rng.uniform(0.04, 0.95);
    const double spread = rng.uniform(0.6, 1.8);
    for (std::int64_t row = 0; row < c.height; ++row) {
      for (std::int64_t col = 0; col < c.width; ++col) {
        const double d2 = (static_cast<double>(col) - cx) * (static_cast<double>(col) - cx) +
                          (static_cast<double>(row) - cy) * (static_cast<double>(row) - cy);
        double& value = heat[k * cells + static_cast<std::size_t>(row * c.width + col)];
        value = std::max(value, peak * std::exp(-d2 / (2.0 * spread * spread)));
      }
    }
  }
  for (std::size_t i = 0; i < heat.size(); ++i) {
    c.heat[i] = static_cast<float>(heat[i]);
  }
  for (int k = 0; k < 2 * static_cast<int>(cells); ++k) {
    c.offset.push_back(static_cast<float>(rng.uniform(-0.2, 1.2)));
  }
  c.thinnings = {{0.75, 0.75, 4.0, 1000}, {0.6, 0.45, 7.5, 1000}, {0.75, 0.75, 4.0, 4}};
  return c;
}

// Scores in eighths: plateaus and ties everywhere.
ProposalCase eighths(Xoshiro& rng) {
  ProposalCase c;
  c.about = "scores in eighths";
  c.classes = 2;
  c.height = 8;
  c.width = 8;
  c.floor = 0.125;
  c.scale = {57, 64, 30, 32};
  const auto cells = static_cast<std::size_t>(c.height * c.width);
  for (std::size_t i = 0; i < 2 * cells; ++i) {
    c.heat.push_back(static_cast<float>(rng.integer(0, 9)) / 8.0F);
    c.offset.push_back(static_cast<float>(rng.integer(0, 9)) / 8.0F);
  }
  c.thinnings = {{0.5, 0.5, 2.0, 1000}, {0.5, 0.5, 5.5, 1000}};
  return c;
}

Json proposal_cases(Xoshiro& rng, hid_t h5) {
  std::vector<ProposalCase> cases;
  cases.push_back(hand_made(rng));
  cases.push_back(cases.back());
  cases.back().about = "hand-made peaks, at most 3: the cut falls in a tie";
  cases.back().max_proposals = 3;
  cases.push_back(bumps(rng));
  cases.push_back(cases.back());
  cases.back().about = "random bumps, at most 5";
  cases.back().max_proposals = 5;
  cases.push_back(eighths(rng));
  {
    ProposalCase zero;
    zero.about = "all zero at a floor of 0: every cell a peak, in cell order";
    zero.classes = 2;
    zero.height = 8;
    zero.width = 8;
    zero.floor = 0.0;
    zero.scale = {64, 64, 32, 32};
    zero.heat.assign(2 * 64, 0.0F);
    zero.offset.assign(2 * 64, 0.5F);
    // Cells 4 resampled pixels apart, 8 image pixels: 4 m at 0.5 m a pixel;
    // a radius of exactly 4 m takes every other cell of every other row.
    zero.thinnings = {{0.5, 0.5, 4.0, 1000}, {0.5, 0.5, 3.0, 10}};
    cases.push_back(zero);
  }

  const h5w::Group group = h5w::group(h5, "proposals");
  Json out = Json::array();
  for (std::size_t n = 0; n < cases.size(); ++n) {
    const ProposalCase& c = cases[n];
    // A floor whose nearest float lies below it would let a score equal to
    // that float pass in single precision and fail in double: none such.
    const auto nearest = static_cast<float>(c.floor);
    if (static_cast<double>(nearest) < c.floor) {
      for (const float value : c.heat) {
        if (value == nearest) {
          throw std::logic_error("a score at the float below the floor");
        }
      }
    }
    const std::vector<oracle::Proposal> found = oracle::proposals(
        c.heat, c.offset, c.classes, c.height, c.width, c.floor, c.max_proposals, c.scale);
    Json expected = Json::array();
    for (const oracle::Proposal& p : found) {
      expected.push_back({{"col", p.col},
                          {"row", p.row},
                          {"class", p.class_index},
                          {"score", p.score},
                          {"resampled_x", p.resampled_x},
                          {"resampled_y", p.resampled_y},
                          {"x", p.x},
                          {"y", p.y},
                          {"in_image", p.in_image}});
    }
    // Every peak, for thinning: what mic thins is the uncut list.
    const std::vector<oracle::Proposal> peaks =
        oracle::proposals(c.heat, c.offset, c.classes, c.height, c.width, c.floor,
                          std::numeric_limits<std::int64_t>::max(), c.scale);
    Json thinnings = Json::array();
    for (const Thinning& t : c.thinnings) {
      // No distance within rounding of the radius but those exactly at it.
      for (const oracle::Proposal& a : peaks) {
        for (const oracle::Proposal& b : peaks) {
          const double dx = (a.x - b.x) * t.metres_x;
          const double dy = (a.y - b.y) * t.metres_y;
          const double d = std::sqrt(dx * dx + dy * dy);
          if (d != t.radius && std::fabs(d - t.radius) < 1e-9) {
            throw std::logic_error("two peaks within rounding of the thinning radius");
          }
        }
      }
      Json kept = Json::array();
      for (const std::size_t i : oracle::thin(peaks, t.metres_x, t.metres_y, t.radius,
                                              t.max_count)) {
        const oracle::Proposal& p = peaks[i];
        kept.push_back({{"col", p.col},
                        {"row", p.row},
                        {"class", p.class_index},
                        {"score", p.score},
                        {"resampled_x", p.resampled_x},
                        {"resampled_y", p.resampled_y},
                        {"x", p.x},
                        {"y", p.y}});
      }
      thinnings.push_back({{"metres_per_pixel", {t.metres_x, t.metres_y}},
                           {"radius", t.radius},
                           {"max_count", t.max_count},
                           {"peaks", peaks.size()},
                           {"expected", kept}});
    }
    const std::string name = std::format("{:02d}", n);
    const h5w::Group one = h5w::group(group.get(), name);
    put(one.get(), "heat", c.heat, {dim(c.classes), dim(c.height), dim(c.width)});
    put(one.get(), "offset", c.offset, {2, dim(c.height), dim(c.width)});
    out.push_back({{"h5", "proposals/" + name},
                   {"about", c.about},
                   {"classes", c.classes},
                   {"grid", {c.height, c.width}},
                   {"floor", c.floor},
                   {"max_proposals", c.max_proposals},
                   {"image", {c.scale.width, c.scale.height}},
                   {"resampled", {c.scale.resampled_width, c.scale.resampled_height}},
                   {"expected", expected},
                   {"thinning", thinnings}});
  }
  return out;
}

// ---- proposals against the labels -----------------------------------------------------

struct MatchCase {
  std::string about;
  double reach = 3.0;
  std::vector<oracle::ImageRun> images;
  std::vector<double> recall_targets;
  struct Mining {
    double threshold = 0.1;
    std::int64_t max_negatives = 500;
    double object_metres = 6.0;
  };
  std::vector<Mining> minings;
};

MatchCase hand_made_matches() {
  MatchCase c;
  c.about = "hand-made: ties in score and distance, reach exactly, found objects passed over";
  c.reach = 2.5;
  // Square pixels of 0.25 m: a reach of 10 pixels.
  oracle::ImageRun square;
  square.metres_x = 0.25;
  square.metres_y = 0.25;
  square.objects = {{40.0, 40.0, 0}, {48.0, 40.0, 1}, {100.0, 100.0, 2},
                    {160.0, 40.0, 0}, {200.0, 200.0, 1}, {300.0, 40.0, 2}};
  square.proposals = {
      {44.0, 40.0, 0.9},    // 1 m from objects 0 and 1: the first
      {45.0, 40.0, 0.9},    // the same score, after it: object 1
      {106.0, 108.0, 0.8},  // 10 pixels from object 2 (6, 8): exactly the reach
      {100.0, 100.0, 0.7},  // on object 2, found already: nothing
      {166.0, 48.25, 0.3},  // 2.55 m from object 3: out of reach
      {160.0, 40.0, 0.05},  // on object 3, at the lowest score
      {300.0, 30.0, 0.6},   // 2.5 m above object 5
      {500.0, 500.0, 0.6}}; // the same score: nothing near
  // Pixels 0.5 m across and 0.25 m down: the nearer object on the ground is
  // the farther in pixels.
  oracle::ImageRun oblong;
  oblong.metres_x = 0.5;
  oblong.metres_y = 0.25;
  oblong.objects = {{54.0, 50.0, 1}, {50.0, 57.0, 2}};
  oblong.proposals = {{50.0, 50.0, 0.75}, {50.0, 50.5, 0.4}};
  // No objects; no proposals.
  oracle::ImageRun empty;
  empty.metres_x = 0.5;
  empty.metres_y = 0.5;
  empty.proposals = {{10.0, 10.0, 0.9}, {20.0, 20.0, 0.2}};
  oracle::ImageRun unseen;
  unseen.metres_x = 0.5;
  unseen.metres_y = 0.5;
  unseen.objects = {{10.0, 10.0, 0}, {30.0, 30.0, 1}};
  c.images = {square, oblong, empty, unseen};
  c.recall_targets = {0.0, 0.3, 0.5, 0.7, 0.71, 0.98};
  // At 2 m, the proposal on object 2 found already, and the one beside
  // object 3, are on objects; at 0.5 m only the first.
  c.minings = {{0.1, 2, 2.75}, {0.5, 1, 0.5}, {0.05, 100, 0.25}};
  return c;
}

// Objects at random, most with a proposal near them, and false alarms;
// scores on a coarse grid (ties within and across images) or continuous.
MatchCase random_matches(Xoshiro& rng, int images, bool coarse) {
  MatchCase c;
  c.about = coarse ? "random, scores in twentieths" : "random, continuous scores";
  c.reach = 3.0;
  for (int n = 0; n < images; ++n) {
    oracle::ImageRun image;
    const std::array<double, 3> sizes = {0.4, 0.5, 0.6};
    image.metres_x = sizes[static_cast<std::size_t>(rng.integer(0, 3))];
    image.metres_y = rng.chance(0.3) ? sizes[static_cast<std::size_t>(rng.integer(0, 3))]
                                     : image.metres_x;
    const auto score = [&] {
      return coarse ? static_cast<double>(rng.integer(1, 21)) / 20.0 : rng.uniform(0.01, 1.0);
    };
    const std::int64_t objects = n == 0 ? 0 : rng.integer(8, 16);
    for (std::int64_t k = 0; k < objects; ++k) {
      image.objects.push_back({rng.uniform(0.0, 300.0), rng.uniform(0.0, 300.0),
                               static_cast<std::int32_t>(rng.integer(0, 3))});
    }
    std::vector<oracle::Scored> proposals;
    for (const oracle::Object& object : image.objects) {
      if (rng.chance(0.8)) {
        proposals.push_back({object.x + rng.normal() * 1.5 / image.metres_x,
                             object.y + rng.normal() * 1.5 / image.metres_y, score()});
      }
    }
    for (std::int64_t k = rng.integer(5, 11); k > 0; --k) {
      proposals.push_back({rng.uniform(0.0, 300.0), rng.uniform(0.0, 300.0), score()});
    }
    rng.shuffle(proposals);  // the order of their cells
    image.proposals = proposals;
    c.images.push_back(image);
  }
  c.recall_targets = {0.25, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.98, 1.0};
  c.minings = {{0.1, 3, 4.0}, {0.1, 3, 0.75}};
  return c;
}

Json number_or_null(double value) { return std::isnan(value) ? Json(nullptr) : Json(value); }

Json match_cases(Xoshiro& rng) {
  const std::vector<MatchCase> cases = {hand_made_matches(), random_matches(rng, 5, true),
                                        random_matches(rng, 6, false)};
  Json out = Json::array();
  for (const MatchCase& c : cases) {
    // No distance within rounding of the reach but those exactly at it.
    for (const oracle::ImageRun& image : c.images) {
      for (const oracle::Scored& p : image.proposals) {
        for (const oracle::Object& o : image.objects) {
          const double dx = (p.x - o.x) * image.metres_x;
          const double dy = (p.y - o.y) * image.metres_y;
          const double d = std::sqrt(dx * dx + dy * dy);
          if (d != c.reach && std::fabs(d - c.reach) < 1e-9) {
            throw std::logic_error("a distance within rounding of the reach");
          }
          for (const MatchCase::Mining& m : c.minings) {
            if (d != m.object_metres && std::fabs(d - m.object_metres) < 1e-9) {
              throw std::logic_error("a distance within rounding of object_metres");
            }
          }
        }
      }
    }
    Json images = Json::array();
    std::int64_t objects = 0;
    for (const oracle::ImageRun& image : c.images) {
      Json proposals = Json::array();
      for (const oracle::Scored& p : image.proposals) {
        proposals.push_back({p.x, p.y, p.score});
      }
      Json listed = Json::array();
      for (const oracle::Object& o : image.objects) {
        listed.push_back({o.x, o.y, o.class_index});
      }
      images.push_back({{"metres_per_pixel", {image.metres_x, image.metres_y}},
                        {"proposals", proposals},
                        {"objects", listed},
                        {"found", oracle::match(image, c.reach)}});
      objects += std::ssize(image.objects);
    }
    const std::vector<oracle::CurvePoint> points = oracle::curve(c.images, c.reach);
    Json curve = Json::array();
    for (const oracle::CurvePoint& p : points) {
      curve.push_back({{"threshold", p.threshold},
                       {"proposals", p.proposals},
                       {"found", p.found},
                       {"recall", p.recall},
                       {"false_alarms_per_image", p.false_alarms_per_image},
                       {"average_precision", p.average_precision}});
    }
    Json targets = Json::array();
    for (const double target : c.recall_targets) {
      const std::optional<double> threshold = oracle::threshold_for(points, target);
      targets.push_back({{"recall_target", target},
                         {"threshold", threshold ? Json(*threshold) : Json(nullptr)}});
    }
    Json minings = Json::array();
    for (const MatchCase::Mining& m : c.minings) {
      Json rows = Json::array();
      for (const oracle::MinedRow& row :
           oracle::mine(c.images, c.reach, m.threshold, m.max_negatives, m.object_metres, 3)) {
        rows.push_back({{"image", row.image},
                        {"x", row.x},
                        {"y", row.y},
                        {"label", row.label},
                        {"gt", row.gt},
                        {"score", number_or_null(row.score)},
                        {"kind", row.kind},
                        {"proposal", row.proposal},
                        {"object", row.object}});
      }
      minings.push_back({{"threshold", m.threshold},
                         {"max_negatives", m.max_negatives},
                         {"object_metres", m.object_metres},
                         {"hard_negative", 3},
                         {"rows", rows}});
    }
    out.push_back({{"about", c.about},
                   {"match_metres", c.reach},
                   {"images", images},
                   {"objects", objects},
                   {"curve", curve},
                   {"recall_targets", targets},
                   {"mining", minings}});
  }
  return out;
}

}  // namespace

Json write_cases(hid_t h5, std::uint64_t seed) {
  Xoshiro rng(seed ^ 0xCA5E5ULL);
  Json out;
  out["splits"] = split_cases(rng);
  out["invalid_splits"] = {"0,50,50", "-1,50,51", "70,-5,35", "0,0,0", "70,15", "70,15,15,0"};
  out["radius"] = radius_table();
  out["chips"] = chip_cases(rng, h5);
  out["targets"] = target_cases(rng, h5);
  out["proposals"] = proposal_cases(rng, h5);
  out["matching"] = match_cases(rng);
  return out;
}

}  // namespace mic::kit::cascade
