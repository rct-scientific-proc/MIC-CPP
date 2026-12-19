#include "cascade/raster.h"

#include "util/rng.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace mic::cascade {

namespace {

// Nearest whole number, a half to the even one (the default rounding mode).
double round_even(double value) { return std::nearbyint(value); }

// Where the p-th percentile of n sorted values lies: between the values at
// `below` and `above`, `fraction` of the way from the first.
struct Rank {
  std::size_t below = 0;
  std::size_t above = 0;
  double fraction = 0.0;
};

Rank rank_of(std::size_t n, double p) {
  const double position = p / 100.0 * static_cast<double>(n - 1);
  Rank rank;
  rank.below = static_cast<std::size_t>(std::floor(position));
  rank.above = std::min(rank.below + 1, n - 1);
  rank.fraction = position - static_cast<double>(rank.below);
  return rank;
}

// numpy's lerp: a + (b - a) * t, and b - (b - a) * (1 - t) past the middle.
double between(double a, double b, double fraction) {
  const double difference = b - a;
  return fraction >= 0.5 ? b - difference * (1.0 - fraction) : a + difference * fraction;
}

// The level of a value that is not NaN, for the band's two percentiles.
std::uint8_t level_of(double v, double lo, double hi) {
  if (!(hi > lo)) {
    return v <= lo ? 0 : 255;
  }
  const double level = round_even(255.0 * (v - lo) / (hi - lo));
  return static_cast<std::uint8_t>(std::clamp(level, 0.0, 255.0));
}

struct Limits {
  double lo = 0.0;
  double hi = 0.0;
};

// The 2nd and 98th percentiles of the values (not empty, none NaN), which
// are left in another order. Four of the sorted values decide the two, and
// they are found without sorting the rest: the value at a rank by
// selection, the one after it as the least of those above.
Limits limits_of(std::vector<double>& values) {
  const std::size_t n = values.size();
  if (n < 16) {
    std::sort(values.begin(), values.end());
    return {percentile(values, 2.0), percentile(values, 98.0)};
  }
  // From 3 values on: low.above = low.below + 1 <= high.below, and
  // high.above = high.below + 1.
  const Rank low = rank_of(n, 2.0);
  const Rank high = rank_of(n, 98.0);
  const auto begin = values.begin();
  const auto at = [&](std::size_t rank) { return begin + static_cast<std::ptrdiff_t>(rank); };
  std::nth_element(begin, at(high.below), values.end());
  const double high_below = values[high.below];
  const double high_above = *std::min_element(at(high.above), values.end());
  if (low.above < high.below) {
    std::nth_element(begin, at(low.above), at(high.below));
  }
  const double low_above = values[low.above];
  const double low_below = *std::max_element(begin, at(low.above));
  return {between(low_below, low_above, low.fraction),
          between(high_below, high_above, high.fraction)};
}

// A band of 16-bit values, every `step`-th of `source` (native byte order),
// into every `step`-th byte of out: stretch_band's rule, with the two
// percentiles read off a count of each value and each value's level worked
// out once.
void stretch_uint16(const std::byte* source, std::size_t pixels, std::size_t step,
                    std::uint8_t* out) {
  constexpr std::size_t kValues = 65536;
  std::vector<std::size_t> counts(kValues, 0);
  for (std::size_t i = 0; i < pixels; ++i) {
    std::uint16_t value = 0;
    std::memcpy(&value, source + i * step * sizeof value, sizeof value);
    ++counts[value];
  }
  // The sorted value at each of the four ranks, which come in rising order.
  const Rank low = rank_of(pixels, 2.0);
  const Rank high = rank_of(pixels, 98.0);
  const std::array<std::size_t, 4> ranks{low.below, low.above, high.below, high.above};
  std::array<double, 4> found{};
  std::size_t value = 0;
  std::size_t passed = counts[0];  // how many values are at most `value`
  for (std::size_t k = 0; k < ranks.size(); ++k) {
    while (passed <= ranks[k]) {
      passed += counts[++value];
    }
    found[k] = static_cast<double>(value);
  }
  const double lo = between(found[0], found[1], low.fraction);
  const double hi = between(found[2], found[3], high.fraction);
  std::vector<std::uint8_t> levels(kValues);
  for (std::size_t v = 0; v < kValues; ++v) {
    levels[v] = counts[v] == 0 ? std::uint8_t{0} : level_of(static_cast<double>(v), lo, hi);
  }
  for (std::size_t i = 0; i < pixels; ++i) {
    std::uint16_t stored = 0;
    std::memcpy(&stored, source + i * step * sizeof stored, sizeof stored);
    out[i * step] = levels[stored];
  }
}

}  // namespace

double percentile(std::span<const double> sorted, double p) {
  if (sorted.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const Rank rank = rank_of(sorted.size(), p);
  return between(sorted[rank.below], sorted[rank.above], rank.fraction);
}

void stretch_band(std::span<const double> values, std::span<std::uint8_t> out) {
  std::vector<double> present;
  present.reserve(values.size());
  for (const double value : values) {
    if (!std::isnan(value)) {
      present.push_back(value);
    }
  }
  if (present.empty()) {
    std::fill(out.begin(), out.end(), std::uint8_t{0});
    return;
  }
  const Limits limits = limits_of(present);
  for (std::size_t i = 0; i < values.size(); ++i) {
    const double v = values[i];
    out[i] = std::isnan(v) ? std::uint8_t{0} : level_of(v, limits.lo, limits.hi);
  }
}

Bytes to_bytes(const image::Scene& scene) {
  Bytes bytes{scene.width, scene.height, scene.channels, {}};
  const auto pixels = static_cast<std::size_t>(scene.width * scene.height);
  const auto channels = static_cast<std::size_t>(scene.channels);
  bytes.values.resize(pixels * channels);
  if (scene.type == data::PixelType::uint8) {
    std::memcpy(bytes.values.data(), scene.pixels.data(), bytes.values.size());
    return bytes;
  }
  if (pixels == 0) {
    return bytes;
  }
  if (scene.type == data::PixelType::uint16) {
    for (std::size_t c = 0; c < channels; ++c) {
      stretch_uint16(scene.pixels.data() + c * sizeof(std::uint16_t), pixels, channels,
                     bytes.values.data() + c);
    }
    return bytes;
  }
  std::vector<double> band(pixels);
  std::vector<std::uint8_t> stretched(pixels);
  for (std::size_t c = 0; c < channels; ++c) {
    for (std::size_t i = 0; i < pixels; ++i) {
      float value = 0.0F;
      std::memcpy(&value, scene.pixels.data() + (i * channels + c) * sizeof value, sizeof value);
      band[i] = value;
    }
    stretch_band(band, stretched);
    for (std::size_t i = 0; i < pixels; ++i) {
      bytes.values[i * channels + c] = stretched[i];
    }
  }
  return bytes;
}

std::pair<std::int64_t, std::int64_t> resampled_size(std::int64_t width, std::int64_t height,
                                                     double metres_x, double metres_y,
                                                     double metres, std::int64_t pixels) {
  const auto side = [&](std::int64_t size, double metres_a_pixel) {
    const double value =
        round_even(static_cast<double>(size) * metres_a_pixel * static_cast<double>(pixels) / metres);
    if (!std::isfinite(value) || value > 1e9) {
      throw std::invalid_argument("an image resampled to that ground resolution is too large");
    }
    return std::max<std::int64_t>(1, static_cast<std::int64_t>(value));
  };
  return {side(width, metres_x), side(height, metres_y)};
}

void cut_tile(const Bytes& image, std::int64_t x0, std::int64_t y0, std::int64_t size,
              int symmetry, std::span<std::uint8_t> out) {
  std::fill(out.begin(), out.end(), std::uint8_t{0});
  const std::int64_t rows = std::min(size, image.height - y0);
  const std::int64_t columns = std::min(size, image.width - x0);
  const std::int64_t c = image.channels;
  // Where the tile's pixel (r, q) lands in out.
  const auto place = [&](std::int64_t r, std::int64_t q) {
    std::int64_t row = r;
    std::int64_t column = q;
    if ((symmetry & 4) != 0) {
      std::swap(row, column);
    }
    if ((symmetry & 1) != 0) {
      column = size - 1 - column;
    }
    if ((symmetry & 2) != 0) {
      row = size - 1 - row;
    }
    return (row * size + column) * c;
  };
  // One pixel on along the image's row is the same step through out all the
  // way: a pixel on, a pixel back, or a row up or down. Where it is a pixel
  // on, the row is copied whole.
  const std::int64_t step = place(0, 1) - place(0, 0);
  if (columns <= 0) {
    return;
  }
  std::uint8_t* const target = out.data();
  for (std::int64_t r = 0; r < rows; ++r) {
    const std::uint8_t* source = image.values.data() + ((y0 + r) * image.width + x0) * c;
    std::int64_t at = place(r, 0);
    if (step == c) {
      std::memcpy(target + at, source, static_cast<std::size_t>(columns * c));
    } else if (c == 3) {
      for (std::int64_t q = 0; q < columns; ++q, source += 3, at += step) {
        target[at] = source[0];
        target[at + 1] = source[1];
        target[at + 2] = source[2];
      }
    } else {
      for (std::int64_t q = 0; q < columns; ++q, source += c, at += step) {
        for (std::int64_t k = 0; k < c; ++k) {
          target[at + k] = source[k];
        }
      }
    }
  }
}

std::int64_t mirror(std::int64_t i, std::int64_t n) noexcept {
  const std::int64_t period = 2 * n;
  std::int64_t r = i % period;
  if (r < 0) {
    r += period;
  }
  return r < n ? r : period - 1 - r;
}

void cut_chip_into(const Bytes& image, double x, double y, std::int64_t size,
                   std::span<std::uint8_t> out) {
  const auto left = static_cast<std::int64_t>(std::floor(x)) - size / 2;
  const auto top = static_cast<std::int64_t>(std::floor(y)) - size / 2;
  const auto channels = static_cast<std::size_t>(image.channels);
  std::vector<std::int64_t> columns(static_cast<std::size_t>(size));
  for (std::int64_t k = 0; k < size; ++k) {
    columns[static_cast<std::size_t>(k)] = mirror(left + k, image.width);
  }
  std::size_t at = 0;
  for (std::int64_t r = 0; r < size; ++r) {
    const std::int64_t row = mirror(top + r, image.height);
    const std::uint8_t* source = image.values.data() + static_cast<std::size_t>(row * image.width) * channels;
    for (const std::int64_t column : columns) {
      std::memcpy(out.data() + at, source + static_cast<std::size_t>(column) * channels, channels);
      at += channels;
    }
  }
}

Bytes cut_chip(const Bytes& image, double x, double y, std::int64_t size) {
  Bytes chip{size, size, image.channels, {}};
  chip.values.resize(static_cast<std::size_t>(size * size * image.channels));
  cut_chip_into(image, x, y, size, chip.values);
  return chip;
}

const char* split_name(Split split) noexcept {
  switch (split) {
    case Split::train:
      return "train";
    case Split::validate:
      return "validate";
    case Split::test:
      return "test";
  }
  return "?";
}

std::vector<Split> assign_splits(std::size_t n, const std::array<double, 3>& shares,
                                 std::uint64_t seed) {
  const double train = shares[0];
  const double validate = shares[1];
  const double test = shares[2];
  if (!(train > 0.0) || !(validate >= 0.0) || !(test >= 0.0) || !std::isfinite(train) ||
      !std::isfinite(validate) || !std::isfinite(test)) {
    throw std::invalid_argument(
        "the split's shares: train above 0, validate and test at least 0");
  }
  const double total = train + validate + test;
  const auto count = static_cast<std::int64_t>(n);
  auto nv = static_cast<std::int64_t>(round_even(static_cast<double>(count) * validate / total));
  auto ns = static_cast<std::int64_t>(round_even(static_cast<double>(count) * test / total));
  if (validate > 0.0 && nv == 0 && count - nv - ns >= 2) {
    ++nv;
  }
  if (test > 0.0 && ns == 0 && count - nv - ns >= 2) {
    ++ns;
  }
  while (count > 0 && count - nv - ns < 1) {
    if (ns > 0) {
      --ns;
    } else {
      --nv;
    }
  }
  std::vector<std::size_t> order(n);
  for (std::size_t i = 0; i < n; ++i) {
    order[i] = i;
  }
  util::Rng rng(seed);
  rng.shuffle(order);
  std::vector<Split> splits(n, Split::train);
  const auto first_validate = static_cast<std::size_t>(count - nv - ns);
  for (std::size_t k = first_validate; k < n; ++k) {
    splits[order[k]] = k < first_validate + static_cast<std::size_t>(nv) ? Split::validate : Split::test;
  }
  return splits;
}

}  // namespace mic::cascade
