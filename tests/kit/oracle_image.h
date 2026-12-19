// What mic must make of an image file, worked out from the values the kit
// wrote into it: the pixels mic::image::read returns, and the scene a model
// is given (mic::image::for_model). Plain loops over the documented rules of
// src/image/image.h; none of mic's image code is used.
#pragma once

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace mic::kit {

// An image as mic holds a scene: (height, width, channels) values, row by
// row, of the type named by `dtype` - uint8, uint16 or float32. Every
// value is held as a double, which holds each of those exactly.
struct Picture {
  std::size_t height = 0;
  std::size_t width = 0;
  std::size_t channels = 0;
  std::string dtype = "uint8";
  std::vector<double> values;

  Picture() = default;
  Picture(std::size_t h, std::size_t w, std::size_t c, std::string type)
      : height(h), width(w), channels(c), dtype(std::move(type)), values(h * w * c, 0.0) {}

  [[nodiscard]] std::size_t pixels() const { return height * width; }
  double& at(std::size_t pixel, std::size_t channel) { return values[pixel * channels + channel]; }
  [[nodiscard]] double at(std::size_t pixel, std::size_t channel) const {
    return values[pixel * channels + channel];
  }
};

// ITU-R 601 luma of one colour. Integers (uint8, uint16) in 16-bit fixed
// point - the weights 19595, 38470 and 7471, which sum to 65536 - rounded to
// the nearest level, halves up: the luma src/image/image.h documents.
// Floats: 0.299 r + 0.587 g + 0.114 b, as a float32.
double luma(double r, double g, double b, const std::string& dtype);

// The scene a network of three input channels is given, by the rules of
// mic::image::for_model: a last channel of alpha (two or four channels) is
// dropped, leaving one band or three; `grayscale` turns three into one by
// luma(). One band stays one band (the engine repeats it to three). Throws
// for other band counts, which such a model refuses.
Picture for_three_channel_model(const Picture& scene, bool grayscale);

}  // namespace mic::kit
