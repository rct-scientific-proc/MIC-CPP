// The preprocessing cases (preprocess_cases.h5): small batches of stored
// images of every pixel type and band count, at a size the model's input is
// enlarged from, reduced from, both at once, changed along one axis only, or
// not resized from - each with the tensor mic's preprocessing
// (engine/preprocess.h) must make of it:
//
//   uint8 / 255, uint16 / 65535, float16 widened, float32 as it is, each
//       the nearest float32 to that value
//   one band repeated to three
//   the bilinear resize with antialiasing to the model's input size, in
//       float32 (kit/oracle_resize.h), left out when the size is that already
//   with ImageNet normalisation, (x - mean) / std in float32
//
// One group per case, named for what it holds:
//   stored      (N, H, W, C) in the pixel type
//   expected    (N, C', height, width) float32, where C' is 3 for one band
//   attributes  height, width: the model's input size; imagenet_norm: 0 or 1
#include "kit/h5w.h"
#include "kit/kit.h"
#include "kit/oracle_resize.h"

#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <string>
#include <vector>

namespace mic::kit {

namespace {

constexpr std::int64_t kImages = 3;
constexpr std::array<float, 3> kMean = {0.485F, 0.456F, 0.406F};
constexpr std::array<float, 3> kStd = {0.229F, 0.224F, 0.225F};

struct Size {
  std::int64_t height;
  std::int64_t width;
};

// Random images in [0, 1], (N, H, W, C): each value the mean of a random
// one and of those above it and to its left (wrapping round), so that
// neighbours are alike, the way they are in a picture. One value in fifty is
// 0 or 1 exactly.
std::vector<double> smooth_images(Size size, std::int64_t channels, Random& rng) {
  const std::int64_t height = size.height;
  const std::int64_t width = size.width;
  std::vector<double> base(static_cast<std::size_t>(kImages * height * width * channels));
  for (double& value : base) {
    value = rng.uniform();
  }
  const auto at = [&](std::int64_t n, std::int64_t y, std::int64_t x, std::int64_t c) {
    return static_cast<std::size_t>(((n * height + y) * width + x) * channels + c);
  };
  std::vector<double> smooth(base.size());
  for (std::int64_t n = 0; n < kImages; ++n) {
    for (std::int64_t y = 0; y < height; ++y) {
      for (std::int64_t x = 0; x < width; ++x) {
        for (std::int64_t c = 0; c < channels; ++c) {
          const double above = base[at(n, (y + height - 1) % height, x, c)];
          const double left = base[at(n, y, (x + width - 1) % width, c)];
          smooth[at(n, y, x, c)] = (base[at(n, y, x, c)] + above + left) / 3.0;
        }
      }
    }
  }
  for (double& value : smooth) {
    if (rng.chance(0.02)) {
      value = rng.chance(0.5) ? 0.0 : 1.0;
    }
  }
  return smooth;
}

// Images as a file stores them: the elements' bytes, little-endian, and the
// float32 value preprocessing starts each from.
struct Stored {
  std::vector<std::uint8_t> bytes;
  std::vector<float> scaled;
};

Stored store(const std::vector<double>& values, const std::string& dtype) {
  Stored out;
  out.scaled.reserve(values.size());
  const auto put = [&](const auto& element) {
    const auto* const at = reinterpret_cast<const std::uint8_t*>(&element);
    out.bytes.insert(out.bytes.end(), at, at + sizeof element);
  };
  for (const double value : values) {
    if (dtype == "uint8") {
      const auto level = static_cast<std::uint8_t>(std::lround(value * 255.0));
      out.bytes.push_back(level);
      out.scaled.push_back(static_cast<float>(level / 255.0));
    } else if (dtype == "uint16") {
      const auto level = static_cast<std::uint16_t>(std::lround(value * 65535.0));
      put(level);
      out.scaled.push_back(static_cast<float>(level / 65535.0));
    } else if (dtype == "float16") {
      const std::uint16_t half = to_half(static_cast<float>(value));
      put(half);
      out.scaled.push_back(from_half(half));
    } else {
      const auto single = static_cast<float>(value);
      put(single);
      out.scaled.push_back(single);
    }
  }
  return out;
}

// What preprocessing makes of the stored images: (N, C', height, width).
std::vector<float> preprocessed(const Stored& stored, Size size, std::int64_t channels,
                                Size model, bool imagenet_norm) {
  // The model's channels, still (N, H, W, C'): one band repeated to three.
  const std::int64_t bands = channels == 1 ? 3 : channels;
  std::vector<float> x;
  x.reserve(stored.scaled.size() / static_cast<std::size_t>(channels) *
            static_cast<std::size_t>(bands));
  for (std::size_t pixel = 0; pixel < stored.scaled.size();
       pixel += static_cast<std::size_t>(channels)) {
    for (std::int64_t c = 0; c < bands; ++c) {
      x.push_back(stored.scaled[pixel + static_cast<std::size_t>(channels == 1 ? 0 : c)]);
    }
  }
  if (size.height != model.height || size.width != model.width) {
    x = resize_images(x, kImages, size.height, size.width, bands, model.height, model.width);
  }
  // To (N, C', height, width), normalised.
  std::vector<float> out(x.size());
  for (std::int64_t n = 0; n < kImages; ++n) {
    for (std::int64_t y = 0; y < model.height; ++y) {
      for (std::int64_t xx = 0; xx < model.width; ++xx) {
        for (std::int64_t c = 0; c < bands; ++c) {
          float value = x[static_cast<std::size_t>(((n * model.height + y) * model.width + xx) *
                                                       bands + c)];
          if (imagenet_norm) {
            value = (value - kMean[static_cast<std::size_t>(c)]) /
                    kStd[static_cast<std::size_t>(c)];
          }
          out[static_cast<std::size_t>(((n * bands + c) * model.height + y) * model.width +
                                       xx)] = value;
        }
      }
    }
  }
  return out;
}

}  // namespace

std::string write_preprocess_fixtures(const fs::path& out, std::uint64_t seed) {
  struct Resize {
    Size stored;
    Size model;
  };
  const std::vector<Resize> resizes = {
      {{40, 36}, {40, 36}},  // the model's size already: no resize
      {{32, 36}, {72, 60}},  // enlarged
      {{80, 72}, {48, 40}},  // reduced
      {{60, 44}, {40, 64}},  // reduced in height, enlarged in width
      {{36, 45}, {36, 32}},  // the width alone reduced
      {{75, 67}, {18, 16}},  // reduced about four times: a wide filter
  };
  Random rng(seed);
  const h5w::File file = h5w::create(to_utf8(out / "preprocess_cases.h5"));
  int count = 0;
  for (const char* const dtype : {"uint8", "uint16", "float16", "float32"}) {
    const h5w::Datatype type = h5w::image_type(dtype);
    for (const std::int64_t channels : {1, 2, 3, 4}) {
      for (const Resize& resize : resizes) {
        // ImageNet's statistics are for three channels: a model input of
        // another count cannot be normalised with them.
        const int norms = channels == 1 || channels == 3 ? 2 : 1;
        for (int norm = 0; norm < norms; ++norm) {
          const Stored stored = store(smooth_images(resize.stored, channels, rng), dtype);
          const std::vector<float> expected =
              preprocessed(stored, resize.stored, channels, resize.model, norm != 0);

          const h5w::Group group = h5w::group(
              file.get(), std::format("case_{:03d}_{}_{}ch_{}x{}_to_{}x{}{}", count, dtype,
                                      channels, resize.stored.height, resize.stored.width,
                                      resize.model.height, resize.model.width,
                                      norm != 0 ? "_norm" : ""));
          // The bytes are little-endian, as the stored type is: no conversion.
          h5w::dataset(group.get(), "stored", type.get(), type.get(),
                       {static_cast<hsize_t>(kImages), static_cast<hsize_t>(resize.stored.height),
                        static_cast<hsize_t>(resize.stored.width),
                        static_cast<hsize_t>(channels)},
                       stored.bytes.data());
          h5w::numbers(group.get(), "expected", expected,
                       {static_cast<hsize_t>(kImages),
                        static_cast<hsize_t>(channels == 1 ? 3 : channels),
                        static_cast<hsize_t>(resize.model.height),
                        static_cast<hsize_t>(resize.model.width)});
          h5w::attr(group.get(), "height", resize.model.height);
          h5w::attr(group.get(), "width", resize.model.width);
          h5w::attr(group.get(), "imagenet_norm", std::int64_t{norm});
          ++count;
        }
      }
    }
  }
  return std::format("{} preprocessing cases", count);
}

}  // namespace mic::kit
