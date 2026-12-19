// Image files in the forms a scene comes in, written from values the caller
// holds, so that what a reader must find in each is known exactly:
//
//   PNG   8-bit grey, grey + alpha, RGB and RGBA through stb_image_write;
//         every other form (1 to 16 bits a sample, palettes, transparency)
//         through png_file, a plain encoder - chunks, CRC-32, a zlib stream,
//         the rows under each of the five filters in turn
//   BMP   24-bit through stb_image_write; 8-bit with a palette by hand
//   JPEG  libjpeg-turbo's TurboJPEG
//   TIFF  libtiff
//
// Each returns the file's bytes (write them with write_bytes), except TIFF,
// which libtiff writes itself. Nothing here reads a file back.
#pragma once

#include "kit/kit.h"

#include <array>
#include <cstdint>
#include <vector>

namespace mic::kit {

using Rgb = std::array<std::uint8_t, 3>;

// ---- PNG ----------------------------------------------------------------------------
// stb_image_write: 8 bits a sample, 1 to 4 channels (grey, grey + alpha,
// RGB, RGBA), (height, width, channels) row by row.
std::vector<std::uint8_t> png_stb(const std::vector<std::uint8_t>& pixels, int width,
                                  int height, int channels);

// The colour types of the PNG specification.
enum class PngColour : std::uint8_t { grey = 0, rgb = 2, palette = 3, grey_alpha = 4, rgba = 6 };

struct PngImage {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  PngColour colour = PngColour::grey;
  int bit_depth = 8;  // 1, 2, 4, 8 or 16 (palettes: up to 8)
  // One value per sample, (height, width, samples) row by row: palette
  // indices for a palette image, else values below 2^bit_depth.
  std::vector<std::uint16_t> samples;
  std::vector<Rgb> palette;               // PLTE
  std::vector<std::uint8_t> transparency;  // tRNS: alpha of the first palette entries
};
std::vector<std::uint8_t> png_file(const PngImage& image);

// ---- BMP ----------------------------------------------------------------------------
// stb_image_write: 24-bit, from (height, width, 3) RGB.
std::vector<std::uint8_t> bmp_stb_rgb(const std::vector<std::uint8_t>& rgb, int width,
                                      int height);
// 8 bits a pixel, an index into `palette` (at most 256 colours), rows bottom
// up and padded to four bytes, as BMP stores them.
std::vector<std::uint8_t> bmp_file_8bit(const std::vector<std::uint8_t>& indices, int width,
                                        int height, const std::vector<Rgb>& palette);

// ---- JPEG ---------------------------------------------------------------------------
enum class JpegPixels { grey, rgb, cmyk };
struct JpegOptions {
  int quality = 90;
  bool subsample = true;  // colour at half resolution both ways (4:2:0), else 4:4:4
  bool progressive = false;
};
// `pixels` hold 1, 3 or 4 bytes a pixel. CMYK is written as a CMYK JPEG
// (Adobe's marker, no colour transform), the values as given: Adobe's
// convention, which readers follow, stores 255 - ink.
std::vector<std::uint8_t> jpeg_file(const std::vector<std::uint8_t>& pixels, int width,
                                    int height, JpegPixels kind, const JpegOptions& options);

// ---- TIFF ---------------------------------------------------------------------------
// The tags take libtiff's values (tiffio.h).
struct TiffImage {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint16_t samples = 1;  // per pixel
  std::uint16_t bits = 8;     // per sample
  std::uint16_t sample_format = 1;  // SAMPLEFORMAT_UINT
  std::uint16_t photometric = 1;    // PHOTOMETRIC_MINISBLACK
  std::uint16_t compression = 1;    // COMPRESSION_NONE
  std::uint16_t alpha = 0;          // trailing samples that are unassociated alpha
  std::uint16_t ink_set = 0;        // INKSET_CMYK for a separated image; 0: no tag
  std::vector<std::uint16_t> colormap;  // a palette's red, then green, then blue
  int jpeg_quality = 0;                 // for COMPRESSION_JPEG
  // YCbCr: the file holds JPEG-compressed YCbCr, which libtiff makes from
  // the RGB given.
  bool ycbcr = false;
  std::uint32_t rows_per_strip = 8;
  // The rows, each packed to whole bytes, samples in the machine's order.
  std::vector<std::uint8_t> data;
};
void write_tiff(const fs::path& path, const TiffImage& image);

}  // namespace mic::kit
