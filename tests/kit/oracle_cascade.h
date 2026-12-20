// The detection cascade (cascade.md) worked out by hand: which file a
// project's image is, which of its labels count and where they lie, how big
// it is at the ground resolution, which split it falls in, its bytes after
// the 2-98 stretch, the chips cut from it, what the detector is taught and
// what it proposes, and how its proposals score against the labels. Each
// rule is a loop over its definition - an order statistic counted out
// rather than sorted for, the highest of what is left picked out again and
// again, a mirrored index walked back into the image one reflection at a
// time - and nothing of mic's is used, not even its random numbers: the
// generator below is written from the published definitions.
//
// Where cascade.md leaves a detail open the choice made here is named where
// it is used, and gathered in cascade_fixtures.cpp's header.
#pragma once

#include "kit/kit.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace mic::kit::oracle_cascade {

// ---- random numbers -------------------------------------------------------------------

// xoshiro256** (Blackman and Vigna), its four words filled by splitmix64
// from the seed: the generator mic's src/util/rng.h names, written again
// from the published definitions, with the same uniform draw below n
// (rejection of the incomplete last block of n) and the same shuffle
// (Fisher and Yates from the back), so that a seed shuffles as mic does.
class Xoshiro {
 public:
  explicit Xoshiro(std::uint64_t seed);

  std::uint64_t next();
  std::uint64_t below(std::uint64_t n);  // n > 0
  // The kit's own draws for making test data (mic has no part in these).
  double uniform();                       // [0, 1)
  double uniform(double low, double high);
  std::int64_t integer(std::int64_t low, std::int64_t high);  // [low, high)
  double normal();                        // Box and Muller
  bool chance(double p) { return uniform() < p; }

  template <class T>
  void shuffle(std::vector<T>& values) {
    for (std::size_t i = values.size(); i > 1; --i) {
      const auto j = static_cast<std::size_t>(below(i));
      T held = values[i - 1];
      values[i - 1] = values[j];
      values[j] = held;
    }
  }

 private:
  std::array<std::uint64_t, 4> state_{};
};

// ---- rounding -------------------------------------------------------------------------

// To the nearest whole number, a half to the even one.
std::int64_t round_half_even(double value);
// p / q to the nearest whole number, a half to the even one, exactly
// (p >= 0, q > 0).
std::int64_t round_half_even_ratio(std::int64_t p, std::int64_t q);
// Within 1e-9 of a half (an integer) without being one: a value whose
// rounding (truncation) another order of the same arithmetic could change.
// The cases are built so that none of theirs is.
bool near_half(double value);
bool near_whole(double value);

// ---- the project file -----------------------------------------------------------------

// Byte order of UTF-8 text: the bytes compared as unsigned numbers, a
// prefix first.
bool byte_less(std::string_view a, std::string_view b);

// Where an image of the project is (cascade.md's table): its path as named;
// for a relative path, the same path under the project's folder; the file's
// name in the project's folder; then in each images folder in turn. A
// relative path is not tried against the working directory: the answer must
// not depend on where a test runs from (see cascade_fixtures.cpp).
struct Resolved {
  fs::path path;
  std::string how;  // "as named", "under the project folder", "by name in the
                    // project folder", "by name in images folder <i>"
};
std::optional<Resolved> resolve(const std::string& named, const fs::path& project_folder,
                                const std::vector<fs::path>& images_folders);

// A label kept, in the image's own pixels.
struct Point {
  double x = 0.0;
  double y = 0.0;
  std::int32_t class_index = 0;
  std::size_t label = 0;  // its index in the image's labels[]
};
struct Labels {
  bool fractions = false;  // the original size is known: positions are fractions of it
  std::vector<Point> kept;
  std::int64_t rejected = 0;       // review "rejected" (whatever the class)
  std::int64_t unknown_class = 0;  // not rejected, of a class not in `classes`
};
// An image entry's labels, the image read `width` x `height` pixels. A label
// both rejected and of an unknown class counts as rejected.
Labels labels_of(const Json& image, const std::vector<std::string>& classes, std::int64_t width,
                 std::int64_t height);

// EPSG 32601-32660 and 32701-32760.
bool utm(std::int64_t epsg);

// Metres a pixel across and down, and where they came from: "geodesic"
// (geodesic_width_m / width, geodesic_height_m / height), "affine" (|a|, |e|
// of a UTM zone's affine), "gsd" (the --gsd given) - or nothing.
struct Ground {
  double x = 0.0;
  double y = 0.0;
  std::string source;
};
std::optional<Ground> ground_of(const Json& image, std::int64_t width, std::int64_t height,
                                std::optional<double> gsd);

// round_half_even(size * metres_per_pixel * pixels / metres), left to right
// in double, at least 1.
double resampled_exact(std::int64_t size, double metres_per_pixel, std::int64_t pixels,
                       double metres);
std::int64_t resampled_size(std::int64_t size, double metres_per_pixel, std::int64_t pixels,
                            double metres);

// ---- splits ---------------------------------------------------------------------------

constexpr std::uint8_t kTrain = 0;
constexpr std::uint8_t kValidate = 1;
constexpr std::uint8_t kTest = 2;
const char* split_name(std::uint8_t split);

struct SplitCounts {
  std::int64_t train = 0;
  std::int64_t validate = 0;
  std::int64_t test = 0;
};
// How many of n images (n >= 1) each split takes for shares t, v, s (whole
// numbers: t > 0, v, s >= 0).
SplitCounts split_counts(std::int64_t n, std::int64_t t, std::int64_t v, std::int64_t s);

struct SplitDraw {
  std::vector<std::size_t> byte_order;  // the paths' indices in byte order
  std::vector<std::size_t> shuffled;    // the same, shuffled
  std::vector<std::uint8_t> split;      // each path's split, in the paths' order
  SplitCounts counts;
};
// `paths` in the project's order. Equal paths keep the project's order.
SplitDraw split_images(const std::vector<std::string>& paths, std::int64_t t, std::int64_t v,
                       std::int64_t s, std::uint64_t seed);

// ---- sets by group --------------------------------------------------------------------

// The set GeoLabeller's group_splits gives an image of a project - "train",
// "validate" or "test", or "none" when it is in no set - as the reader in
// GeoLabeller's ICD (3.13) works it out, line for line: the entry for the
// image's group with the slashes at its ends taken off, else for that path
// cut back one '/' at a time; an entry that is not one of the four words is
// passed over. `project` is the project document, `image` one of its images.
// A group that is not text is no group.
std::string set_of(const Json& project, const Json& image);

// ---- pixels ---------------------------------------------------------------------------

// numpy's percentile, method "linear", of values none of which is NaN, in
// numpy's own arithmetic (cascade.md, and its lerp: from the upper value
// when the fraction is a half or more).
double percentile(const std::vector<double>& values, double p);

// The 2-98 stretch of a (height, width, bands) image to bytes, band by band.
struct Stretched {
  std::vector<std::uint8_t> bytes;
  std::vector<double> lo;  // each band's 2nd percentile
  std::vector<double> hi;  // and 98th
};
Stretched stretch(const std::vector<double>& values, std::int64_t height, std::int64_t width,
                  std::int64_t bands);

// numpy's "symmetric" padding, an index at a time: reflected about the
// nearer edge (the edge pixel repeated) until it lies in [0, size).
std::int64_t mirror(std::int64_t index, std::int64_t size);
// The P x P chip around (x, y) of a (height, width, bands) byte image:
// (P, P, bands).
std::vector<std::uint8_t> chip(const std::vector<std::uint8_t>& image, std::int64_t height,
                               std::int64_t width, std::int64_t bands, double x, double y,
                               std::int64_t pixels);

// ---- what the detector is taught ------------------------------------------------------

// D = ceil(object_metres * pixels / metres / 4), left to right in double.
std::int64_t cells_across(double object_metres, std::int64_t pixels, double metres);

// CenterNet's gaussian_radius for a D x D object at an overlap of 0.7, in
// the form of its reference code (each root over 2), and the sigma drawn with.
struct Radius {
  double r1 = 0.0;
  double r2 = 0.0;
  double r3 = 0.0;
  std::int64_t r = 0;  // max(0, trunc(min(r1, r2, r3)))
  double sigma = 0.0;  // (2r + 1) / 6
};
Radius gaussian_radius(std::int64_t cells);

// A labelled point in a tile's resampled pixels.
struct TilePoint {
  double x = 0.0;
  double y = 0.0;
  std::int32_t class_index = 0;
};
struct Targets {
  std::int64_t classes = 0;
  std::int64_t height = 0;  // cells
  std::int64_t width = 0;
  std::vector<float> heat;    // (classes, height, width)
  std::vector<float> offset;  // (2, height, width): x, then y
  std::vector<std::uint8_t> mask;  // (height, width): 1 at a counted point's cell
  std::int64_t counted = 0;        // the points in the grid
  // For each point: its cell (j, i), whether it is in the grid, and whether
  // its offset is the one its cell holds (the first point of the cell).
  std::vector<std::array<std::int64_t, 2>> cells;
  std::vector<std::uint8_t> in_grid;
  std::vector<std::uint8_t> offset_kept;
  std::vector<std::array<double, 2>> offsets;  // x / 4 - j, y / 4 - i
};
// A point whose cell lies outside the grid is left out entirely (no
// Gaussian, not counted); two in one cell both draw and count, the first
// keeps its offset.
Targets targets(const std::vector<TilePoint>& points, std::int64_t classes, std::int64_t height,
                std::int64_t width, std::int64_t radius);

// ---- what it proposes -----------------------------------------------------------------

// The image and its resampled size, to map positions back.
struct Scale {
  std::int64_t width = 0;
  std::int64_t height = 0;
  std::int64_t resampled_width = 0;
  std::int64_t resampled_height = 0;
};
struct Proposal {
  std::int64_t col = 0;  // the cell, j
  std::int64_t row = 0;  // and i
  std::int32_t class_index = 0;
  float score = 0.0F;
  double resampled_x = 0.0;  // (j + offset_x) * 4
  double resampled_y = 0.0;
  double x = 0.0;            // resampled_x * width / resampled_width
  double y = 0.0;
  // Whether (resampled_x, resampled_y) lies in [0, W') x [0, H'): a peak in
  // the zero padding (to a multiple of 32) lies outside. cascade.md keeps
  // such proposals (it drops none); this says which they are.
  bool in_image = false;
};
// heat (classes, height, width), offset (2, height, width). The highest
// first, equal scores in cell order (row by row), at most `max_proposals`.
std::vector<Proposal> proposals(const std::vector<float>& heat, const std::vector<float>& offset,
                                std::int64_t classes, std::int64_t height, std::int64_t width,
                                double floor, std::int64_t max_proposals, const Scale& scale);

// One proposal an object (cascade.md, "What it proposes"): of `peaks`, in
// the order proposals() gives them, those in the image and each farther than
// `radius` metres on the ground from every one taken before it - (dx *
// metres_x, dy * metres_y) in the image's own pixels, sqrt in double, the
// radius included in "near"; at most max_count. A radius of 0 drops none for
// nearness. Their indices into `peaks`.
std::vector<std::size_t> thin(const std::vector<Proposal>& peaks, double metres_x,
                              double metres_y, double radius, std::int64_t max_count);

// ---- proposals against the labels -----------------------------------------------------

// A proposal in the image's own pixels. An image's proposals are listed in
// the order of their cells, row by row: equal scores are taken in list order.
struct Scored {
  double x = 0.0;
  double y = 0.0;
  double score = 0.0;
};
// A labelled object, in project order.
struct Object {
  double x = 0.0;
  double y = 0.0;
  std::int32_t class_index = 0;
};
struct ImageRun {
  std::vector<Scored> proposals;
  std::vector<Object> objects;
  double metres_x = 1.0;  // metres a pixel across
  double metres_y = 1.0;  // and down
};

// The object each proposal finds (its index), or -1: the proposals from the
// highest score down, each to the nearest object within `reach` metres
// (inclusive) that none before it found, the first of equally near ones.
std::vector<std::int64_t> match(const ImageRun& image, double reach);

// The numbers at one threshold: over the proposals scoring at least it, of
// every image together.
struct CurvePoint {
  double threshold = 0.0;
  std::int64_t proposals = 0;
  std::int64_t found = 0;  // of those, the ones that found an object
  double recall = 0.0;     // found / objects
  double false_alarms_per_image = 0.0;  // (proposals - found) / images
  // (1 / objects) * the sum, over those that found an object, of the
  // precision at that one's score: equal scores count as one rank.
  double average_precision = 0.0;
};
// One point for every distinct proposal score, the highest first. The
// objects must not all be zero.
std::vector<CurvePoint> curve(const std::vector<ImageRun>& images, double reach);
// The highest proposal score at which recall reaches the target: nothing
// when it never does.
std::optional<double> threshold_for(const std::vector<CurvePoint>& points, double recall_target);

// ---- mining ---------------------------------------------------------------------------

struct MinedRow {
  std::size_t image = 0;
  double x = 0.0;  // the chip's centre, in the image's pixels
  double y = 0.0;
  std::int32_t label = 0;  // the object's class, or `hard_negative`
  bool gt = false;
  double score = 0.0;  // the proposal's; NaN for a missed object
  std::uint8_t kind = 0;  // 0 found, 1 mistake, 2 missed
  std::int64_t proposal = -1;  // its index in the image's proposals, or -1
  std::int64_t object = -1;    // the object found or missed, or -1
};
// The rows mining makes of the images' proposals at `threshold`: image by
// image, the proposals from the highest score down (a found object's row,
// or a mistake's while the image has had fewer than max_negatives - unless
// it lies within object_metres of an object, found or not, on the ground,
// which leaves it out), then the objects no proposal found, in project
// order.
std::vector<MinedRow> mine(const std::vector<ImageRun>& images, double reach, double threshold,
                           std::int64_t max_negatives, double object_metres,
                           std::int32_t hard_negative);

}  // namespace mic::kit::oracle_cascade
