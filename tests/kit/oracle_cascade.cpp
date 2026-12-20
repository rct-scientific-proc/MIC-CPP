#include "kit/oracle_cascade.h"

#include <cmath>
#include <format>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace mic::kit::oracle_cascade {

namespace {

std::uint64_t rotate_left(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

// splitmix64 (Steele, Lea and Flood): the state steps by the golden gamma,
// and the output is the new state mixed.
std::uint64_t splitmix64(std::uint64_t& state) {
  state += 0x9E3779B97F4A7C15ULL;
  std::uint64_t z = state;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

double number_of(const Json& object, const char* key, bool& present) {
  const auto found = object.find(key);
  present = found != object.end() && found->is_number();
  return present ? found->get<double>() : 0.0;
}

// The k-th smallest (from 0) of the values, counted out: the value with
// fewer than k + 1 below it and at least k + 1 at or below it.
double kth_smallest(const std::vector<double>& values, std::size_t k) {
  for (const double candidate : values) {
    std::size_t below = 0;
    std::size_t equal = 0;
    for (const double value : values) {
      below += value < candidate ? 1 : 0;
      equal += value == candidate ? 1 : 0;
    }
    if (below <= k && k < below + equal) {
      return candidate;
    }
  }
  throw std::logic_error("kth_smallest: no such value");
}

// The order a list of scores is taken in: the highest first, equal ones in
// list order - the highest of those not yet taken, picked out again and again.
std::vector<std::size_t> highest_first(const std::vector<double>& scores) {
  std::vector<std::size_t> order;
  std::vector<bool> taken(scores.size(), false);
  for (std::size_t round = 0; round < scores.size(); ++round) {
    std::size_t best = scores.size();
    for (std::size_t i = 0; i < scores.size(); ++i) {
      if (!taken[i] && (best == scores.size() || scores[i] > scores[best])) {
        best = i;
      }
    }
    taken[best] = true;
    order.push_back(best);
  }
  return order;
}

}  // namespace

// ---- random numbers -------------------------------------------------------------------

Xoshiro::Xoshiro(std::uint64_t seed) {
  for (std::uint64_t& word : state_) {
    word = splitmix64(seed);
  }
}

std::uint64_t Xoshiro::next() {
  const std::uint64_t result = rotate_left(state_[1] * 5, 7) * 9;
  const std::uint64_t shifted = state_[1] << 17;
  state_[2] ^= state_[0];
  state_[3] ^= state_[1];
  state_[1] ^= state_[2];
  state_[0] ^= state_[3];
  state_[2] ^= shifted;
  state_[3] = rotate_left(state_[3], 45);
  return result;
}

std::uint64_t Xoshiro::below(std::uint64_t n) {
  // The draws in the last, incomplete block of n values are drawn again.
  const std::uint64_t whole_blocks = std::numeric_limits<std::uint64_t>::max() / n * n;
  for (;;) {
    const std::uint64_t value = next();
    if (value < whole_blocks) {
      return value % n;
    }
  }
}

double Xoshiro::uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }

double Xoshiro::uniform(double low, double high) { return low + (high - low) * uniform(); }

std::int64_t Xoshiro::integer(std::int64_t low, std::int64_t high) {
  return low + static_cast<std::int64_t>(below(static_cast<std::uint64_t>(high - low)));
}

double Xoshiro::normal() {
  const double radius = std::sqrt(-2.0 * std::log(1.0 - uniform()));
  return radius * std::cos(2.0 * std::numbers::pi * uniform());
}

// ---- rounding -------------------------------------------------------------------------

std::int64_t round_half_even(double value) {
  const double whole = std::floor(value);
  const double part = value - whole;  // exact for the magnitudes here
  auto result = static_cast<std::int64_t>(whole);
  if (part > 0.5 || (part == 0.5 && result % 2 != 0)) {
    ++result;
  }
  return result;
}

std::int64_t round_half_even_ratio(std::int64_t p, std::int64_t q) {
  if (p < 0 || q <= 0) {
    throw std::invalid_argument("round_half_even_ratio: p >= 0 and q > 0");
  }
  std::int64_t whole = p / q;
  const std::int64_t twice_rest = 2 * (p % q);
  if (twice_rest > q || (twice_rest == q && whole % 2 != 0)) {
    ++whole;
  }
  return whole;
}

bool near_half(double value) {
  const double part = value - std::floor(value);
  return part != 0.5 && std::fabs(part - 0.5) < 1e-9;
}

bool near_whole(double value) {
  const double part = value - std::floor(value);
  return part != 0.0 && (part < 1e-9 || part > 1.0 - 1e-9);
}

// ---- the project file -----------------------------------------------------------------

bool byte_less(std::string_view a, std::string_view b) {
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
    const auto x = static_cast<unsigned char>(a[i]);
    const auto y = static_cast<unsigned char>(b[i]);
    if (x != y) {
      return x < y;
    }
  }
  return a.size() < b.size();
}

std::optional<Resolved> resolve(const std::string& named, const fs::path& project_folder,
                                const std::vector<fs::path>& images_folders) {
  const fs::path path = from_utf8(named);
  const auto there = [](const fs::path& candidate) {
    std::error_code ignored;
    return fs::is_regular_file(candidate, ignored);
  };
  if (path.is_absolute() && there(path)) {
    return Resolved{path, "as named"};
  }
  if (path.is_relative() && there(project_folder / path)) {
    return Resolved{project_folder / path, "under the project folder"};
  }
  const fs::path name = path.filename();
  if (!name.empty() && there(project_folder / name)) {
    return Resolved{project_folder / name, "by name in the project folder"};
  }
  for (std::size_t i = 0; i < images_folders.size(); ++i) {
    if (!name.empty() && there(images_folders[i] / name)) {
      return Resolved{images_folders[i] / name, std::format("by name in images folder {}", i)};
    }
  }
  return std::nullopt;
}

Labels labels_of(const Json& image, const std::vector<std::string>& classes, std::int64_t width,
                 std::int64_t height) {
  bool has_width = false;
  bool has_height = false;
  const double original_width = number_of(image, "original_width", has_width);
  const double original_height = number_of(image, "original_height", has_height);
  Labels out;
  out.fractions = has_width && has_height && original_width != 0.0 && original_height != 0.0;
  const auto labels = image.find("labels");
  if (labels == image.end()) {
    return out;
  }
  for (std::size_t i = 0; i < labels->size(); ++i) {
    const Json& label = (*labels)[i];
    const auto review = label.find("review");
    if (review != label.end() && review->is_string() && review->get<std::string>() == "rejected") {
      ++out.rejected;
      continue;
    }
    const auto name = label.find("class_name");
    std::int64_t index = -1;
    for (std::size_t c = 0; c < classes.size(); ++c) {
      if (name != label.end() && name->is_string() && name->get<std::string>() == classes[c]) {
        index = static_cast<std::int64_t>(c);
        break;
      }
    }
    if (index < 0) {
      ++out.unknown_class;
      continue;
    }
    const double px = label.at("pixel_x").get<double>();
    const double py = label.at("pixel_y").get<double>();
    Point point;
    point.x = out.fractions ? px * static_cast<double>(width) : px;
    point.y = out.fractions ? py * static_cast<double>(height) : py;
    point.class_index = static_cast<std::int32_t>(index);
    point.label = i;
    out.kept.push_back(point);
  }
  return out;
}

bool utm(std::int64_t epsg) {
  return (epsg >= 32601 && epsg <= 32660) || (epsg >= 32701 && epsg <= 32760);
}

std::optional<Ground> ground_of(const Json& image, std::int64_t width, std::int64_t height,
                                std::optional<double> gsd) {
  bool has_width = false;
  bool has_height = false;
  const double ground_width = number_of(image, "geodesic_width_m", has_width);
  const double ground_height = number_of(image, "geodesic_height_m", has_height);
  if (has_width && has_height) {
    return Ground{ground_width / static_cast<double>(width),
                  ground_height / static_cast<double>(height), "geodesic"};
  }
  const auto affine = image.find("affine_coeffs");
  const auto crs = image.find("crs_epsg");
  if (affine != image.end() && affine->is_array() && affine->size() == 6 && crs != image.end() &&
      crs->is_number_integer() && utm(crs->get<std::int64_t>())) {
    return Ground{std::fabs((*affine)[0].get<double>()), std::fabs((*affine)[4].get<double>()),
                  "affine"};
  }
  if (gsd) {
    return Ground{*gsd, *gsd, "gsd"};
  }
  return std::nullopt;
}

double resampled_exact(std::int64_t size, double metres_per_pixel, std::int64_t pixels,
                       double metres) {
  return static_cast<double>(size) * metres_per_pixel * static_cast<double>(pixels) / metres;
}

std::int64_t resampled_size(std::int64_t size, double metres_per_pixel, std::int64_t pixels,
                            double metres) {
  const std::int64_t rounded =
      round_half_even(resampled_exact(size, metres_per_pixel, pixels, metres));
  return rounded < 1 ? 1 : rounded;
}

// ---- splits ---------------------------------------------------------------------------

const char* split_name(std::uint8_t split) {
  return split == kTrain ? "train" : split == kValidate ? "validate" : "test";
}

SplitCounts split_counts(std::int64_t n, std::int64_t t, std::int64_t v, std::int64_t s) {
  if (n < 1 || t <= 0 || v < 0 || s < 0) {
    throw std::invalid_argument("split_counts: n >= 1, t > 0, v >= 0, s >= 0");
  }
  const std::int64_t total = t + v + s;
  SplitCounts counts;
  counts.validate = round_half_even_ratio(n * v, total);
  counts.test = round_half_even_ratio(n * s, total);
  const auto training = [&] { return n - counts.validate - counts.test; };
  if (v > 0 && counts.validate == 0 && training() >= 2) {
    ++counts.validate;
  }
  if (s > 0 && counts.test == 0 && training() >= 2) {
    ++counts.test;
  }
  while (training() <= 0) {
    if (counts.test > 0) {
      --counts.test;
    } else {
      --counts.validate;
    }
  }
  counts.train = training();
  return counts;
}

SplitDraw split_images(const std::vector<std::string>& paths, std::int64_t t, std::int64_t v,
                       std::int64_t s, std::uint64_t seed) {
  const std::size_t n = paths.size();
  SplitDraw draw;
  // Each path's place in byte order: the paths before it, and the equal
  // ones earlier in the project.
  draw.byte_order.assign(n, 0);
  for (std::size_t i = 0; i < n; ++i) {
    std::size_t place = 0;
    for (std::size_t j = 0; j < n; ++j) {
      if (byte_less(paths[j], paths[i]) || (j < i && paths[j] == paths[i])) {
        ++place;
      }
    }
    draw.byte_order[place] = i;
  }
  draw.shuffled = draw.byte_order;
  Xoshiro rng(seed);
  rng.shuffle(draw.shuffled);
  draw.counts = split_counts(static_cast<std::int64_t>(n), t, v, s);
  draw.split.assign(n, kTrain);
  for (std::size_t k = 0; k < n; ++k) {
    const auto at = static_cast<std::int64_t>(k);
    draw.split[draw.shuffled[k]] = at < draw.counts.train ? kTrain
                                   : at < draw.counts.train + draw.counts.validate ? kValidate
                                                                                    : kTest;
  }
  return draw;
}

// ---- sets by group --------------------------------------------------------------------

std::string set_of(const Json& project, const Json& image) {
  const Json none = Json::object();
  const Json& sets = project.contains("group_splits") && project.at("group_splits").is_object()
                         ? project.at("group_splits")
                         : none;
  std::string path;
  if (image.contains("group") && image.at("group").is_string()) {
    path = image.at("group").get<std::string>();
  }
  // path.strip("/")
  std::size_t first = 0;
  while (first < path.size() && path[first] == '/') {
    ++first;
  }
  std::size_t last = path.size();
  while (last > first && path[last - 1] == '/') {
    --last;
  }
  path = path.substr(first, last - first);
  while (!path.empty()) {
    if (sets.contains(path) && sets.at(path).is_string()) {
      const std::string word = sets.at(path).get<std::string>();
      if (word == "train" || word == "validate" || word == "test" || word == "none") {
        return word;
      }
    }
    // path.rpartition("/")[0]
    const std::size_t cut = path.rfind('/');
    path = cut == std::string::npos ? std::string() : path.substr(0, cut);
  }
  return "none";
}

// ---- pixels ---------------------------------------------------------------------------

double percentile(const std::vector<double>& values, double p) {
  if (values.empty()) {
    throw std::invalid_argument("percentile of no values");
  }
  const double position = (p / 100.0) * static_cast<double>(values.size() - 1);
  const double lower = std::floor(position);
  const auto below = static_cast<std::size_t>(lower);
  const std::size_t above = below + 1 < values.size() ? below + 1 : values.size() - 1;
  const double t = position - lower;
  const double a = kth_smallest(values, below);
  const double b = kth_smallest(values, above);
  const double diff = b - a;
  return t >= 0.5 ? b - diff * (1.0 - t) : a + diff * t;
}

Stretched stretch(const std::vector<double>& values, std::int64_t height, std::int64_t width,
                  std::int64_t bands) {
  const auto pixels = static_cast<std::size_t>(height * width);
  const auto count = static_cast<std::size_t>(bands);
  Stretched out;
  out.bytes.assign(values.size(), 0);
  for (std::size_t band = 0; band < count; ++band) {
    std::vector<double> present;
    for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
      const double value = values[pixel * count + band];
      if (!std::isnan(value)) {
        present.push_back(value);
      }
    }
    const double lo = percentile(present, 2.0);
    const double hi = percentile(present, 98.0);
    out.lo.push_back(lo);
    out.hi.push_back(hi);
    for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
      const double value = values[pixel * count + band];
      std::int64_t level = 0;
      if (std::isnan(value)) {
        level = 0;
      } else if (hi <= lo) {
        level = value <= lo ? 0 : 255;
      } else {
        level = round_half_even(255.0 * (value - lo) / (hi - lo));
        level = level < 0 ? 0 : level > 255 ? 255 : level;
      }
      out.bytes[pixel * count + band] = static_cast<std::uint8_t>(level);
    }
  }
  return out;
}

std::int64_t mirror(std::int64_t index, std::int64_t size) {
  while (index < 0 || index >= size) {
    index = index < 0 ? -1 - index : 2 * size - 1 - index;
  }
  return index;
}

std::vector<std::uint8_t> chip(const std::vector<std::uint8_t>& image, std::int64_t height,
                               std::int64_t width, std::int64_t bands, double x, double y,
                               std::int64_t pixels) {
  const auto left = static_cast<std::int64_t>(std::floor(x)) - pixels / 2;
  const auto top = static_cast<std::int64_t>(std::floor(y)) - pixels / 2;
  std::vector<std::uint8_t> out;
  out.reserve(static_cast<std::size_t>(pixels * pixels * bands));
  for (std::int64_t row = 0; row < pixels; ++row) {
    const std::int64_t source_row = mirror(top + row, height);
    for (std::int64_t col = 0; col < pixels; ++col) {
      const std::int64_t source_col = mirror(left + col, width);
      for (std::int64_t band = 0; band < bands; ++band) {
        out.push_back(image[static_cast<std::size_t>((source_row * width + source_col) * bands +
                                                     band)]);
      }
    }
  }
  return out;
}

// ---- what the detector is taught ------------------------------------------------------

std::int64_t cells_across(double object_metres, std::int64_t pixels, double metres) {
  const double cells = object_metres * static_cast<double>(pixels) / metres / 4.0;
  return static_cast<std::int64_t>(std::ceil(cells));
}

Radius gaussian_radius(std::int64_t cells) {
  // gaussian_radius((D, D), min_overlap=0.7) of CenterNet's reference code.
  const double height = static_cast<double>(cells);
  const double width = height;
  const double overlap = 0.7;

  const double a1 = 1.0;
  const double b1 = height + width;
  const double c1 = width * height * (1.0 - overlap) / (1.0 + overlap);
  const double r1 = (b1 + std::sqrt(b1 * b1 - 4.0 * a1 * c1)) / 2.0;

  const double a2 = 4.0;
  const double b2 = 2.0 * (height + width);
  const double c2 = (1.0 - overlap) * width * height;
  const double r2 = (b2 + std::sqrt(b2 * b2 - 4.0 * a2 * c2)) / 2.0;

  const double a3 = 4.0 * overlap;
  const double b3 = -2.0 * overlap * (height + width);
  const double c3 = (overlap - 1.0) * width * height;
  const double r3 = (b3 + std::sqrt(b3 * b3 - 4.0 * a3 * c3)) / 2.0;

  Radius out{r1, r2, r3, 0, 0.0};
  double least = r1;
  least = r2 < least ? r2 : least;
  least = r3 < least ? r3 : least;
  out.r = least > 0.0 ? static_cast<std::int64_t>(std::trunc(least)) : 0;
  out.sigma = static_cast<double>(2 * out.r + 1) / 6.0;
  return out;
}

Targets targets(const std::vector<TilePoint>& points, std::int64_t classes, std::int64_t height,
                std::int64_t width, std::int64_t radius) {
  Targets out;
  out.classes = classes;
  out.height = height;
  out.width = width;
  const auto cells = static_cast<std::size_t>(height * width);
  out.heat.assign(static_cast<std::size_t>(classes) * cells, 0.0F);
  out.offset.assign(2 * cells, 0.0F);
  out.mask.assign(cells, 0);
  const double sigma = static_cast<double>(2 * radius + 1) / 6.0;
  for (const TilePoint& point : points) {
    const auto j = static_cast<std::int64_t>(std::floor(point.x / 4.0));
    const auto i = static_cast<std::int64_t>(std::floor(point.y / 4.0));
    const bool inside = j >= 0 && j < width && i >= 0 && i < height;
    out.cells.push_back({j, i});
    out.in_grid.push_back(inside ? 1 : 0);
    out.offsets.push_back({point.x / 4.0 - static_cast<double>(j),
                           point.y / 4.0 - static_cast<double>(i)});
    if (!inside) {
      out.offset_kept.push_back(0);
      continue;
    }
    ++out.counted;
    for (std::int64_t dy = -radius; dy <= radius; ++dy) {
      for (std::int64_t dx = -radius; dx <= radius; ++dx) {
        const std::int64_t row = i + dy;
        const std::int64_t col = j + dx;
        if (row < 0 || row >= height || col < 0 || col >= width) {
          continue;
        }
        const auto value = static_cast<float>(
            std::exp(-static_cast<double>(dx * dx + dy * dy) / (2.0 * sigma * sigma)));
        float& held = out.heat[static_cast<std::size_t>((point.class_index * height + row) *
                                                            width + col)];
        held = value > held ? value : held;
      }
    }
    const auto cell = static_cast<std::size_t>(i * width + j);
    if (out.mask[cell] == 0) {
      out.mask[cell] = 1;
      out.offset[cell] = static_cast<float>(out.offsets.back()[0]);
      out.offset[cells + cell] = static_cast<float>(out.offsets.back()[1]);
      out.offset_kept.push_back(1);
    } else {
      out.offset_kept.push_back(0);
    }
  }
  return out;
}

// ---- what it proposes -----------------------------------------------------------------

std::vector<Proposal> proposals(const std::vector<float>& heat, const std::vector<float>& offset,
                                std::int64_t classes, std::int64_t height, std::int64_t width,
                                double floor, std::int64_t max_proposals, const Scale& scale) {
  const auto cells = static_cast<std::size_t>(height * width);
  // Each cell's highest class score and the first class that has it.
  std::vector<float> best(cells, 0.0F);
  std::vector<std::int32_t> best_class(cells, 0);
  for (std::size_t cell = 0; cell < cells; ++cell) {
    best[cell] = heat[cell];
    for (std::int64_t c = 1; c < classes; ++c) {
      const float value = heat[static_cast<std::size_t>(c) * cells + cell];
      if (value > best[cell]) {
        best[cell] = value;
        best_class[cell] = static_cast<std::int32_t>(c);
      }
    }
  }
  // The peaks: no neighbour strictly higher, and at least the floor.
  std::vector<Proposal> peaks;
  std::vector<double> scores;
  for (std::int64_t row = 0; row < height; ++row) {
    for (std::int64_t col = 0; col < width; ++col) {
      const float score = best[static_cast<std::size_t>(row * width + col)];
      bool peak = static_cast<double>(score) >= floor;
      for (std::int64_t dy = -1; dy <= 1 && peak; ++dy) {
        for (std::int64_t dx = -1; dx <= 1 && peak; ++dx) {
          const std::int64_t r = row + dy;
          const std::int64_t c = col + dx;
          if ((dx != 0 || dy != 0) && r >= 0 && r < height && c >= 0 && c < width &&
              best[static_cast<std::size_t>(r * width + c)] > score) {
            peak = false;
          }
        }
      }
      if (!peak) {
        continue;
      }
      const auto cell = static_cast<std::size_t>(row * width + col);
      Proposal p;
      p.col = col;
      p.row = row;
      p.class_index = best_class[cell];
      p.score = score;
      p.resampled_x = (static_cast<double>(col) + static_cast<double>(offset[cell])) * 4.0;
      p.resampled_y = (static_cast<double>(row) + static_cast<double>(offset[cells + cell])) * 4.0;
      p.x = p.resampled_x * static_cast<double>(scale.width) /
            static_cast<double>(scale.resampled_width);
      p.y = p.resampled_y * static_cast<double>(scale.height) /
            static_cast<double>(scale.resampled_height);
      p.in_image = p.resampled_x >= 0.0 &&
                   p.resampled_x < static_cast<double>(scale.resampled_width) &&
                   p.resampled_y >= 0.0 &&
                   p.resampled_y < static_cast<double>(scale.resampled_height);
      peaks.push_back(p);
      scores.push_back(static_cast<double>(score));
    }
  }
  std::vector<Proposal> out;
  for (const std::size_t i : highest_first(scores)) {
    if (static_cast<std::int64_t>(out.size()) >= max_proposals) {
      break;
    }
    out.push_back(peaks[i]);
  }
  return out;
}

// ---- proposals against the labels -----------------------------------------------------

std::vector<std::int64_t> match(const ImageRun& image, double reach) {
  std::vector<double> scores;
  for (const Scored& p : image.proposals) {
    scores.push_back(p.score);
  }
  std::vector<std::int64_t> found(image.proposals.size(), -1);
  std::vector<bool> taken(image.objects.size(), false);
  for (const std::size_t i : highest_first(scores)) {
    const Scored& p = image.proposals[i];
    std::int64_t nearest = -1;
    double nearest_distance = 0.0;
    for (std::size_t k = 0; k < image.objects.size(); ++k) {
      if (taken[k]) {
        continue;
      }
      const double dx = (p.x - image.objects[k].x) * image.metres_x;
      const double dy = (p.y - image.objects[k].y) * image.metres_y;
      const double distance = std::sqrt(dx * dx + dy * dy);
      if (distance <= reach && (nearest < 0 || distance < nearest_distance)) {
        nearest = static_cast<std::int64_t>(k);
        nearest_distance = distance;
      }
    }
    if (nearest >= 0) {
      taken[static_cast<std::size_t>(nearest)] = true;
      found[i] = nearest;
    }
  }
  return found;
}

std::vector<CurvePoint> curve(const std::vector<ImageRun>& images, double reach) {
  std::vector<double> scores;
  std::vector<bool> found;
  std::int64_t objects = 0;
  for (const ImageRun& image : images) {
    const std::vector<std::int64_t> matched = match(image, reach);
    for (std::size_t i = 0; i < image.proposals.size(); ++i) {
      scores.push_back(image.proposals[i].score);
      found.push_back(matched[i] >= 0);
    }
    objects += static_cast<std::int64_t>(image.objects.size());
  }
  if (objects == 0) {
    throw std::invalid_argument("curve: no objects");
  }
  // The distinct scores, the highest first: the highest below the last, again and again.
  std::vector<double> thresholds;
  for (;;) {
    bool any = false;
    double next = 0.0;
    for (const double score : scores) {
      if ((thresholds.empty() || score < thresholds.back()) && (!any || score > next)) {
        next = score;
        any = true;
      }
    }
    if (!any) {
      break;
    }
    thresholds.push_back(next);
  }
  std::vector<CurvePoint> out;
  double precision_sum = 0.0;  // over the proposals so far that found an object
  for (const double threshold : thresholds) {
    CurvePoint point;
    point.threshold = threshold;
    std::int64_t found_here = 0;  // found by proposals scoring exactly the threshold
    for (std::size_t i = 0; i < scores.size(); ++i) {
      if (scores[i] >= threshold) {
        ++point.proposals;
        point.found += found[i] ? 1 : 0;
      }
      if (scores[i] == threshold && found[i]) {
        ++found_here;
      }
    }
    const double precision =
        static_cast<double>(point.found) / static_cast<double>(point.proposals);
    precision_sum += static_cast<double>(found_here) * precision;
    point.recall = static_cast<double>(point.found) / static_cast<double>(objects);
    point.false_alarms_per_image = static_cast<double>(point.proposals - point.found) /
                                   static_cast<double>(images.size());
    point.average_precision = precision_sum / static_cast<double>(objects);
    out.push_back(point);
  }
  return out;
}

std::optional<double> threshold_for(const std::vector<CurvePoint>& points, double recall_target) {
  std::optional<double> best;
  for (const CurvePoint& point : points) {
    if (point.recall >= recall_target && (!best || point.threshold > *best)) {
      best = point.threshold;
    }
  }
  return best;
}

// ---- mining ---------------------------------------------------------------------------

std::vector<std::size_t> thin(const std::vector<Proposal>& peaks, double metres_x,
                              double metres_y, double radius, std::int64_t max_count) {
  std::vector<std::size_t> taken;
  for (std::size_t i = 0; i < peaks.size(); ++i) {
    if (std::ssize(taken) >= max_count) {
      break;
    }
    if (!peaks[i].in_image) {
      continue;
    }
    bool near = false;
    for (const std::size_t k : taken) {
      const double dx = (peaks[i].x - peaks[k].x) * metres_x;
      const double dy = (peaks[i].y - peaks[k].y) * metres_y;
      near = near || (radius > 0.0 && std::sqrt(dx * dx + dy * dy) <= radius);
    }
    if (!near) {
      taken.push_back(i);
    }
  }
  return taken;
}

std::vector<MinedRow> mine(const std::vector<ImageRun>& images, double reach, double threshold,
                           std::int64_t max_negatives, double object_metres,
                           std::int32_t hard_negative) {
  std::vector<MinedRow> rows;
  for (std::size_t n = 0; n < images.size(); ++n) {
    const ImageRun& image = images[n];
    ImageRun kept = image;
    kept.proposals.clear();
    std::vector<std::size_t> index;  // into the image's proposals
    for (std::size_t i = 0; i < image.proposals.size(); ++i) {
      if (image.proposals[i].score >= threshold) {
        kept.proposals.push_back(image.proposals[i]);
        index.push_back(i);
      }
    }
    const std::vector<std::int64_t> matched = match(kept, reach);
    std::vector<double> scores;
    for (const Scored& p : kept.proposals) {
      scores.push_back(p.score);
    }
    std::vector<bool> missed(image.objects.size(), true);
    std::int64_t negatives = 0;
    for (const std::size_t i : highest_first(scores)) {
      const Scored& p = kept.proposals[i];
      MinedRow row;
      row.image = n;
      row.x = p.x;
      row.y = p.y;
      row.score = p.score;
      row.proposal = static_cast<std::int64_t>(index[i]);
      if (matched[i] >= 0) {
        const auto k = static_cast<std::size_t>(matched[i]);
        missed[k] = false;
        row.label = image.objects[k].class_index;
        row.gt = true;
        row.kind = 0;
        row.object = matched[i];
        rows.push_back(row);
      } else {
        // On an object, found or not: neither the object nor ground.
        bool on_object = false;
        for (const Object& object : image.objects) {
          const double dx = (p.x - object.x) * image.metres_x;
          const double dy = (p.y - object.y) * image.metres_y;
          on_object = on_object || std::sqrt(dx * dx + dy * dy) <= object_metres;
        }
        if (on_object || negatives >= max_negatives) {
          continue;
        }
        ++negatives;
        row.label = hard_negative;
        row.gt = false;
        row.kind = 1;
        rows.push_back(row);
      }
    }
    for (std::size_t k = 0; k < image.objects.size(); ++k) {
      if (missed[k]) {
        MinedRow row;
        row.image = n;
        row.x = image.objects[k].x;
        row.y = image.objects[k].y;
        row.label = image.objects[k].class_index;
        row.gt = true;
        row.score = std::numeric_limits<double>::quiet_NaN();
        row.kind = 2;
        row.object = static_cast<std::int64_t>(k);
        rows.push_back(row);
      }
    }
  }
  return rows;
}

}  // namespace mic::kit::oracle_cascade
