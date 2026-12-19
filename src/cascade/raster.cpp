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

}  // namespace

double percentile(std::span<const double> sorted, double p) {
  if (sorted.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const double position = p / 100.0 * static_cast<double>(sorted.size() - 1);
  const auto below = static_cast<std::size_t>(std::floor(position));
  const std::size_t above = std::min(below + 1, sorted.size() - 1);
  const double fraction = position - static_cast<double>(below);
  // numpy's lerp: a + (b - a) * t, and b - (b - a) * (1 - t) past the middle.
  const double a = sorted[below];
  const double b = sorted[above];
  const double difference = b - a;
  return fraction >= 0.5 ? b - difference * (1.0 - fraction) : a + difference * fraction;
}

void stretch_band(std::span<const double> values, std::span<std::uint8_t> out) {
  std::vector<double> sorted;
  sorted.reserve(values.size());
  for (const double value : values) {
    if (!std::isnan(value)) {
      sorted.push_back(value);
    }
  }
  if (sorted.empty()) {
    std::fill(out.begin(), out.end(), std::uint8_t{0});
    return;
  }
  std::sort(sorted.begin(), sorted.end());
  const double lo = percentile(sorted, 2.0);
  const double hi = percentile(sorted, 98.0);
  for (std::size_t i = 0; i < values.size(); ++i) {
    const double v = values[i];
    if (std::isnan(v)) {
      out[i] = 0;
    } else if (!(hi > lo)) {
      out[i] = v <= lo ? 0 : 255;
    } else {
      const double level = round_even(255.0 * (v - lo) / (hi - lo));
      out[i] = static_cast<std::uint8_t>(std::clamp(level, 0.0, 255.0));
    }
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
  std::vector<double> band(pixels);
  std::vector<std::uint8_t> stretched(pixels);
  for (std::size_t c = 0; c < channels; ++c) {
    for (std::size_t i = 0; i < pixels; ++i) {
      const std::size_t at = i * channels + c;
      if (scene.type == data::PixelType::uint16) {
        std::uint16_t value = 0;
        std::memcpy(&value, scene.pixels.data() + at * sizeof value, sizeof value);
        band[i] = value;
      } else {
        float value = 0.0F;
        std::memcpy(&value, scene.pixels.data() + at * sizeof value, sizeof value);
        band[i] = value;
      }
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
