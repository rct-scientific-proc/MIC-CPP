#include "kit/oracle_resize.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace mic::kit {

namespace {

// The triangle, as PyTorch writes it for an argument of type T: 1 - |x|
// inside (-1, 1), worked out in double and returned in T.
template <class T>
T triangle(T x) {
  x = std::abs(x);
  return x < 1.0 ? static_cast<T>(1.0 - static_cast<double>(x)) : T(0);
}

// One output value: the taps' input values times their weights, summed in T
// in the order of the taps. at(k) is the value at input position k.
template <class T, class At>
T weighted_sum(const Taps<T>& taps, const At& at) {
  T sum = at(taps.first) * taps.weights[0];
  for (std::size_t j = 1; j < taps.weights.size(); ++j) {
    sum += at(taps.first + static_cast<std::int64_t>(j)) * taps.weights[j];
  }
  return sum;
}

}  // namespace

template <class T>
std::vector<Taps<T>> resize_taps(std::int64_t in, std::int64_t out) {
  if (in < 1 || out < 1) {
    throw std::invalid_argument("resize_taps: an axis must have at least one position");
  }
  // Every expression below has the types of PyTorch's: T where it has
  // scalar_t, double where a literal like 0.5 makes it double. That is what
  // makes the weights its weights to the last bit.
  const T scale = static_cast<T>(in) / static_cast<T>(out);
  const T support = scale >= 1.0 ? scale : T(1);
  const T invscale = scale >= 1.0 ? static_cast<T>(1.0 / static_cast<double>(scale)) : T(1);
  // The most taps a position can have; rounding may make the bounds below
  // one wider, and PyTorch cuts them to this.
  const auto most = static_cast<std::int64_t>(std::ceil(static_cast<double>(support))) * 2 + 1;

  std::vector<Taps<T>> all(static_cast<std::size_t>(out));
  for (std::int64_t i = 0; i < out; ++i) {
    const T center = static_cast<T>(static_cast<double>(scale) * (static_cast<double>(i) + 0.5));
    const std::int64_t first = std::max(
        static_cast<std::int64_t>(static_cast<double>(center - support) + 0.5), std::int64_t{0});
    const std::int64_t end = std::min(
        static_cast<std::int64_t>(static_cast<double>(center + support) + 0.5), in);
    const std::int64_t size = std::clamp(end - first, std::int64_t{0}, most);

    Taps<T>& taps = all[static_cast<std::size_t>(i)];
    taps.first = first;
    T total = 0;
    for (std::int64_t j = 0; j < size; ++j) {
      // (j + first - center + 0.5) * invscale: the distance from the centre
      // of input position j + first, in units of the support.
      const T offset = static_cast<T>(j + first) - center;
      const T w = triangle(
          static_cast<T>((static_cast<double>(offset) + 0.5) * static_cast<double>(invscale)));
      taps.weights.push_back(w);
      total += w;
    }
    if (total != 0.0) {
      for (T& w : taps.weights) {
        w /= total;
      }
    }
    if (taps.weights.empty()) {
      throw std::logic_error("resize_taps: an output position without taps");
    }
  }
  return all;
}

template <class T>
std::vector<T> resize_layer(const T* in, std::int64_t height, std::int64_t width,
                            std::int64_t step, std::int64_t out_height, std::int64_t out_width) {
  const auto index = [](std::int64_t row, std::int64_t columns, std::int64_t column) {
    return static_cast<std::size_t>(row * columns + column);
  };

  // The width first: each row becomes out_width values, stored in T.
  std::vector<T> rows(static_cast<std::size_t>(height * out_width));
  if (out_width == width) {
    for (std::int64_t y = 0; y < height; ++y) {
      for (std::int64_t x = 0; x < width; ++x) {
        rows[index(y, width, x)] = in[index(y, width, x) * static_cast<std::size_t>(step)];
      }
    }
  } else {
    const std::vector<Taps<T>> across = resize_taps<T>(width, out_width);
    for (std::int64_t y = 0; y < height; ++y) {
      for (std::int64_t x = 0; x < out_width; ++x) {
        rows[index(y, out_width, x)] =
            weighted_sum(across[static_cast<std::size_t>(x)], [&](std::int64_t k) {
              return in[index(y, width, k) * static_cast<std::size_t>(step)];
            });
      }
    }
  }
  if (out_height == height) {
    return rows;
  }

  // Then the height, over the rows the width pass left.
  const std::vector<Taps<T>> down = resize_taps<T>(height, out_height);
  std::vector<T> out(static_cast<std::size_t>(out_height * out_width));
  for (std::int64_t y = 0; y < out_height; ++y) {
    for (std::int64_t x = 0; x < out_width; ++x) {
      out[index(y, out_width, x)] = weighted_sum(
          down[static_cast<std::size_t>(y)],
          [&](std::int64_t k) { return rows[index(k, out_width, x)]; });
    }
  }
  return out;
}

template <class T>
std::vector<T> resize_images(const std::vector<T>& in, std::int64_t count, std::int64_t height,
                             std::int64_t width, std::int64_t channels, std::int64_t out_height,
                             std::int64_t out_width) {
  const auto in_size = static_cast<std::size_t>(height * width * channels);
  const auto out_size = static_cast<std::size_t>(out_height * out_width * channels);
  if (in.size() != static_cast<std::size_t>(count) * in_size) {
    throw std::invalid_argument("resize_images: the values are not count images of that size");
  }
  std::vector<T> out(static_cast<std::size_t>(count) * out_size);
  for (std::int64_t n = 0; n < count; ++n) {
    for (std::int64_t c = 0; c < channels; ++c) {
      const std::vector<T> layer =
          resize_layer(in.data() + static_cast<std::size_t>(n) * in_size + c, height, width,
                       channels, out_height, out_width);
      T* const to = out.data() + static_cast<std::size_t>(n) * out_size + c;
      for (std::size_t k = 0; k < layer.size(); ++k) {
        to[k * static_cast<std::size_t>(channels)] = layer[k];
      }
    }
  }
  return out;
}

template std::vector<Taps<float>> resize_taps<float>(std::int64_t, std::int64_t);
template std::vector<Taps<double>> resize_taps<double>(std::int64_t, std::int64_t);
template std::vector<float> resize_layer<float>(const float*, std::int64_t, std::int64_t,
                                                std::int64_t, std::int64_t, std::int64_t);
template std::vector<double> resize_layer<double>(const double*, std::int64_t, std::int64_t,
                                                  std::int64_t, std::int64_t, std::int64_t);
template std::vector<float> resize_images<float>(const std::vector<float>&, std::int64_t,
                                                 std::int64_t, std::int64_t, std::int64_t,
                                                 std::int64_t, std::int64_t);
template std::vector<double> resize_images<double>(const std::vector<double>&, std::int64_t,
                                                   std::int64_t, std::int64_t, std::int64_t,
                                                   std::int64_t, std::int64_t);

}  // namespace mic::kit
