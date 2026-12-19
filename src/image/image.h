// Whole images off the disk, for sliding-window inference.
//
//   PNG, BMP    stb_image
//   JPEG        libjpeg-turbo (accurate DCT, as Pillow decodes)
//   TIFF        libtiff: strips or tiles, any compression libtiff was built
//               with, any number of bands, 8/16/32-bit integers and floats,
//               chunky or planar. GeoTIFFs are TIFFs; their georeferencing
//               is not read.
//
// The format is told from the file's first bytes, not from its name. No
// LibTorch and no HDF5 here.
#pragma once

#include "data/snippet_file.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mic::image {

// A file that cannot be read as an image, or does not fit the model.
class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct Scene {
  std::int64_t width = 0;
  std::int64_t height = 0;
  std::int64_t channels = 0;
  // uint8, uint16 or float32: the three a dataset file's images are scaled
  // from (a float16 dataset has no image-file counterpart).
  data::PixelType type = data::PixelType::uint8;
  // (height, width, channels) values in the machine's byte order.
  std::vector<std::byte> pixels;

  [[nodiscard]] data::ImageFormat format() const noexcept {
    return data::ImageFormat{height, width, channels, type};
  }
};

// Lower-case extensions a directory is scanned for: .bmp .jpeg .jpg .png
// .tif .tiff
const std::vector<std::string>& extensions();
// True when the path's extension is one of extensions(), whatever its case.
bool has_image_extension(std::string_view path);

// Every band of the file's first image at the depth it is stored in:
//   8-bit integers                     uint8
//   deeper integers                    uint16, values clipped to 0..65535
//   32- and 64-bit floats              float32
// A palette is expanded to RGB, and min-is-white is turned over so that 0 is
// black. Alpha, where there is some, is one more channel. Throws Error with
// the path in the message.
Scene read(const std::string& path);

// The scene as a network with `in_channels` inputs takes it.
//
// A three-channel network (dataset files of one or three bands): alpha is
// dropped, leaving one band or three, and `grayscale` turns three into one
// (ITU-R 601 luma, as Pillow's convert("L")). One band is fed as it is; the
// engine repeats it to three, as it does for a one-band dataset file.
//
// Any other network: the scene must have exactly `in_channels` bands, and
// `grayscale` is refused.
//
// Throws Error naming the path when the bands do not fit.
Scene for_model(Scene scene, int in_channels, bool grayscale, const std::string& path);

}  // namespace mic::image
