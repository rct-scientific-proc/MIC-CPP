#include "kit/oracle_image.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace mic::kit {

double luma(double r, double g, double b, const std::string& dtype) {
  if (dtype == "float32") {
    return static_cast<double>(static_cast<float>(0.299 * r + 0.587 * g + 0.114 * b));
  }
  const auto weighed = static_cast<std::uint64_t>(r) * 19595U +
                       static_cast<std::uint64_t>(g) * 38470U +
                       static_cast<std::uint64_t>(b) * 7471U;
  return static_cast<double>((weighed + 32768U) / 65536U);
}

Picture for_three_channel_model(const Picture& scene, bool grayscale) {
  const bool alpha = scene.channels == 2 || scene.channels == 4;
  const std::size_t bands = alpha ? scene.channels - 1 : scene.channels;
  if (bands != 1 && bands != 3) {
    throw std::invalid_argument("a three-channel model takes one band or three");
  }
  const std::size_t out_bands = grayscale ? 1 : bands;
  Picture out(scene.height, scene.width, out_bands, scene.dtype);
  for (std::size_t pixel = 0; pixel < scene.pixels(); ++pixel) {
    if (bands == 3 && grayscale) {
      out.at(pixel, 0) =
          luma(scene.at(pixel, 0), scene.at(pixel, 1), scene.at(pixel, 2), scene.dtype);
      continue;
    }
    for (std::size_t band = 0; band < out_bands; ++band) {
      out.at(pixel, band) = scene.at(pixel, band);
    }
  }
  return out;
}

}  // namespace mic::kit
