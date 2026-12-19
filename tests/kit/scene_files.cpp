// The image files a scene comes in (group "images"), and what mic must make
// of each - read by tests/image_test.cpp.
//
//   scenes/<name>    one file in each form below, all 53 x 37 pixels; and
//                    three files that are not images
//   scene_cases.h5   a group per image file, "00", "01", ...:
//                      attribute file       "scenes/<name>"
//                      attribute tolerance  the largest difference allowed
//                                           between a value read and the
//                                           value expected: 0, but for
//                                           JPEG data and CMYK (below)
//                      native (H, W, C)     the pixels mic::image::read must
//                                           return, in their type
//                      model, model_gray    what mic::image::for_model gives
//                                           a three-channel model, without
//                                           and with --grayscale
//                    and the attribute "unreadable": a JSON list of files
//                    that are not images, one of them missing
//
// The pixels expected are the ones encoded (kit/image_files.h), turned into
// what mic's reader promises (src/image/image.h): every band at its stored
// depth, a palette looked up (with alpha where the PNG gives some), 1-bit
// grey spread to 0 and 255, BMP as RGB, CMYK as RGB, integers deeper than 16
// bits clipped to 0..65535; for the model, kit/oracle_image.h.
//
// JPEG is lossy, so its files are held to the picture encoded within a
// bound: the largest error libjpeg-turbo's encoder and decoder (accurate
// DCT, smooth upsampling) make at the file's settings, plus two levels. Its
// pictures are the waves without the noise, most of which JPEG would throw
// away. Grey then keeps within a level; colour at 4:4:4 within a few;
// colour subsampled to 4:2:0 loses most, up to a dozen levels of red or blue
// where the colour changes fastest. A decoder gone wrong - channels swapped,
// colour left as YCbCr, rows skewed - misses by tens of levels or more.
#include "kit/h5w.h"
#include "kit/image_files.h"
#include "kit/kit.h"
#include "kit/oracle_image.h"

#include <tiffio.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <string>
#include <vector>

namespace mic::kit {

namespace {

constexpr std::size_t kHeight = 37;  // odd sizes: a half-size colour plane,
constexpr std::size_t kWidth = 53;   // padded rows and part-filled bytes all show
constexpr int kW = static_cast<int>(kWidth);
constexpr int kH = static_cast<int>(kHeight);
constexpr auto kHeight32 = static_cast<std::uint32_t>(kHeight);

// Smooth structure under a little noise, in [0, 1]: a slanted wave per
// channel plus normal noise (of 0.02 unless `noise` says otherwise) - what
// survives JPEG with small errors and still leaves neighbours apart.
std::vector<double> wave(Random& rng, std::size_t channels, double noise = 0.02) {
  struct Plane {
    double fx;
    double fy;
    double phase;
  };
  std::vector<Plane> planes;
  for (std::size_t c = 0; c < channels; ++c) {
    const double fx = rng.uniform(0.02, 0.09);
    const double fy = rng.uniform(0.02, 0.09);
    planes.push_back({fx, fy, rng.uniform(0.0, 6.28)});
  }
  std::vector<double> values(kHeight * kWidth * channels);
  for (std::size_t y = 0; y < kHeight; ++y) {
    for (std::size_t x = 0; x < kWidth; ++x) {
      for (std::size_t c = 0; c < channels; ++c) {
        const Plane& p = planes[c];
        values[(y * kWidth + x) * channels + c] =
            0.5 + 0.4 * std::sin(p.fx * static_cast<double>(x) + p.fy * static_cast<double>(y) +
                                 p.phase + static_cast<double>(c));
      }
    }
  }
  for (double& value : values) {
    value = std::clamp(value + rng.normal(0.0, noise), 0.0, 1.0);
  }
  return values;
}

// A wave in whole levels of 0..top, as a picture of `dtype`.
Picture levels(Random& rng, std::size_t channels, double top, const std::string& dtype,
               double noise = 0.02) {
  Picture picture(kHeight, kWidth, channels, dtype);
  picture.values = wave(rng, channels, noise);
  for (double& value : picture.values) {
    value = std::round(value * top);
  }
  return picture;
}

// The channels of `a`, then those of `b`, pixel by pixel.
Picture stacked(const Picture& a, const Picture& b) {
  Picture out(a.height, a.width, a.channels + b.channels, a.dtype);
  for (std::size_t pixel = 0; pixel < a.pixels(); ++pixel) {
    for (std::size_t c = 0; c < a.channels; ++c) {
      out.at(pixel, c) = a.at(pixel, c);
    }
    for (std::size_t c = 0; c < b.channels; ++c) {
      out.at(pixel, a.channels + c) = b.at(pixel, c);
    }
  }
  return out;
}

// One band repeated three times: what a reader that only gives colour (BMP,
// libtiff's RGBA interface) makes of grey.
Picture as_rgb(const Picture& gray) { return stacked(stacked(gray, gray), gray); }

template <class T>
std::vector<T> values_as(const Picture& picture) {
  std::vector<T> out(picture.values.size());
  std::transform(picture.values.begin(), picture.values.end(), out.begin(),
                 [](double value) { return static_cast<T>(value); });
  return out;
}

// The values as the machine stores them, for libtiff.
template <class T>
std::vector<std::uint8_t> machine_bytes(const std::vector<T>& values) {
  std::vector<std::uint8_t> bytes(values.size() * sizeof(T));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return bytes;
}

std::vector<std::uint8_t> bytes8(const Picture& picture) {
  return values_as<std::uint8_t>(picture);
}

std::vector<std::uint16_t> samples16(const Picture& picture) {
  return values_as<std::uint16_t>(picture);
}

// Colours looked up in a palette, with alpha from `alpha` when it is given
// (the first entries; the rest are opaque).
Picture looked_up(const std::vector<std::uint8_t>& indices, const std::vector<Rgb>& palette,
                  const std::vector<std::uint8_t>* alpha = nullptr) {
  Picture out(kHeight, kWidth, alpha == nullptr ? 3 : 4, "uint8");
  for (std::size_t pixel = 0; pixel < indices.size(); ++pixel) {
    const std::uint8_t index = indices[pixel];
    for (std::size_t c = 0; c < 3; ++c) {
      out.at(pixel, c) = palette[index][c];
    }
    if (alpha != nullptr) {
      out.at(pixel, 3) = index < alpha->size() ? (*alpha)[index] : 255.0;
    }
  }
  return out;
}

// Rows of one bit a pixel, the high bit first, each row whole bytes.
std::vector<std::uint8_t> packed_bits(const std::vector<bool>& bits) {
  const std::size_t row_bytes = (kWidth + 7) / 8;
  std::vector<std::uint8_t> out(row_bytes * kHeight, 0);
  for (std::size_t y = 0; y < kHeight; ++y) {
    for (std::size_t x = 0; x < kWidth; ++x) {
      if (bits[y * kWidth + x]) {
        out[y * row_bytes + x / 8] |= static_cast<std::uint8_t>(0x80U >> (x % 8));
      }
    }
  }
  return out;
}

void store(hid_t group, const std::string& name, const Picture& picture) {
  const std::vector<hsize_t> shape = {picture.height, picture.width, picture.channels};
  if (picture.dtype == "uint8") {
    h5w::numbers(group, name, values_as<std::uint8_t>(picture), shape);
  } else if (picture.dtype == "uint16") {
    h5w::numbers(group, name, values_as<std::uint16_t>(picture), shape);
  } else {
    h5w::numbers(group, name, values_as<float>(picture), shape);
  }
}

// CMYK inks - cyan, magenta and yellow the complements of a colour picture,
// black from 0 to 100 after a grey one - and the colours they make on
// screen: (255 - ink) (255 - black) / 255, rounded.
struct Cmyk {
  Picture inks;
  Picture rgb;
};

Cmyk cmyk_of(const Picture& rgb, const Picture& gray) {
  Cmyk out{Picture(kHeight, kWidth, 4, "uint8"), Picture(kHeight, kWidth, 3, "uint8")};
  for (std::size_t pixel = 0; pixel < rgb.pixels(); ++pixel) {
    const double black = std::round(gray.values[pixel] * 100.0 / 255.0);
    for (std::size_t c = 0; c < 3; ++c) {
      out.inks.at(pixel, c) = 255.0 - rgb.at(pixel, c);
      out.rgb.at(pixel, c) = std::round(rgb.at(pixel, c) * (255.0 - black) / 255.0);
    }
    out.inks.at(pixel, 3) = black;
  }
  return out;
}

struct Case {
  std::string name;
  Picture native;
  int tolerance = 0;
};

}  // namespace

std::string write_image_fixtures(const fs::path& out, std::uint64_t seed) {
  const fs::path scenes = out / "scenes";
  fs::remove_all(scenes);
  fs::create_directories(scenes);
  Random rng(seed);

  // ---- the pictures -------------------------------------------------------------------
  const Picture rgb = levels(rng, 3, 255.0, "uint8");
  const Picture gray = levels(rng, 1, 255.0, "uint8");
  const Picture alpha = levels(rng, 1, 255.0, "uint8");
  const Picture deep = levels(rng, 1, 65535.0, "uint16");
  const Picture deep_rgb = levels(rng, 3, 65535.0, "uint16");
  Picture real(kHeight, kWidth, 1, "float32");
  real.values = wave(rng, 1);
  for (double& value : real.values) {  // below 0 and above 1, as float32 holds it
    value = static_cast<double>(static_cast<float>(value * 1.5 - 0.2));
  }
  // 32-bit integers from -9000 to 81000: mic clips them to 0..65535
  std::vector<std::int32_t> wide(kHeight * kWidth);
  {
    const std::vector<double> unit = wave(rng, 1);
    std::transform(unit.begin(), unit.end(), wide.begin(),
                   [](double value) { return static_cast<std::int32_t>(value * 90000 - 9000); });
  }
  Picture wide_clipped(kHeight, kWidth, 1, "uint16");
  std::transform(wide.begin(), wide.end(), wide_clipped.values.begin(),
                 [](std::int32_t value) { return std::clamp(value, 0, 65535); });

  // 64 colours of the RGB picture, each a pixel's own, so every entry is
  // used; each pixel takes the nearest entry (the first of equals).
  std::vector<Rgb> palette;
  while (palette.size() < 64) {
    const std::size_t pixel = rng.below(rgb.pixels());
    const Rgb colour = {static_cast<std::uint8_t>(rgb.at(pixel, 0)),
                        static_cast<std::uint8_t>(rgb.at(pixel, 1)),
                        static_cast<std::uint8_t>(rgb.at(pixel, 2))};
    if (std::find(palette.begin(), palette.end(), colour) == palette.end()) {
      palette.push_back(colour);
    }
  }
  std::vector<std::uint8_t> indices(rgb.pixels());
  for (std::size_t pixel = 0; pixel < rgb.pixels(); ++pixel) {
    double best = std::numeric_limits<double>::infinity();
    for (std::size_t entry = 0; entry < palette.size(); ++entry) {
      double distance = 0.0;
      for (std::size_t c = 0; c < 3; ++c) {
        const double d = rgb.at(pixel, c) - palette[entry][c];
        distance += d * d;
      }
      if (distance < best) {
        best = distance;
        indices[pixel] = static_cast<std::uint8_t>(entry);
      }
    }
  }
  // the first six entries see-through in part, the fourth wholly; the rest opaque
  const std::vector<std::uint8_t> see_through = {255, 160, 96, 0, 32, 224};
  const std::vector<Rgb> grey_ramp = [] {
    std::vector<Rgb> ramp(256);
    for (std::size_t i = 0; i < ramp.size(); ++i) {
      const auto v = static_cast<std::uint8_t>(i);
      ramp[i] = {v, v, v};
    }
    return ramp;
  }();

  // bilevel: white where the grey picture is above the middle
  std::vector<bool> white(gray.pixels());
  Picture bilevel(kHeight, kWidth, 1, "uint8");
  for (std::size_t pixel = 0; pixel < gray.pixels(); ++pixel) {
    white[pixel] = gray.values[pixel] > 127;
    bilevel.values[pixel] = white[pixel] ? 255.0 : 0.0;
  }

  // JPEG gets the same kind of waves without the noise, most of which it
  // would throw away: so its error bounds stay tight.
  const Picture soft_rgb = levels(rng, 3, 255.0, "uint8", 0.0);
  const Picture soft_gray = levels(rng, 1, 255.0, "uint8", 0.0);

  const Cmyk cmyk = cmyk_of(rgb, alpha);
  const Cmyk soft_cmyk = cmyk_of(soft_rgb, soft_gray);
  Picture adobe_inks = soft_cmyk.inks;  // a CMYK JPEG stores 255 - ink (Adobe's convention)
  for (double& value : adobe_inks.values) {
    value = 255.0 - value;
  }

  const Picture rgba = stacked(rgb, alpha);
  const Picture gray_alpha = stacked(gray, alpha);
  const std::vector<std::uint8_t> rgb_bytes = bytes8(rgb);
  const std::vector<std::uint8_t> gray_bytes = bytes8(gray);

  // ---- the files ----------------------------------------------------------------------
  std::vector<Case> cases;
  const auto file = [&](const std::string& name, const std::vector<std::uint8_t>& bytes,
                        const Picture& native, int tolerance) {
    write_bytes(scenes / name, bytes);
    cases.push_back({name, native, tolerance});
  };
  const auto png = [&](PngColour colour, int depth, std::vector<std::uint16_t> samples,
                       std::vector<Rgb> colours = {}, std::vector<std::uint8_t> trns = {}) {
    PngImage image;
    image.width = static_cast<std::uint32_t>(kWidth);
    image.height = kHeight32;
    image.colour = colour;
    image.bit_depth = depth;
    image.samples = std::move(samples);
    image.palette = std::move(colours);
    image.transparency = std::move(trns);
    return png_file(image);
  };
  const std::vector<std::uint16_t> index_samples(indices.begin(), indices.end());

  file("gray8.png", png_stb(gray_bytes, kW, kH, 1), gray, 0);
  file("rgb8.png", png_stb(rgb_bytes, kW, kH, 3), rgb, 0);
  file("rgba8.png", png_stb(bytes8(rgba), kW, kH, 4), rgba, 0);
  file("gray_alpha8.png", png_stb(bytes8(gray_alpha), kW, kH, 2), gray_alpha, 0);
  file("palette.png", png(PngColour::palette, 8, index_samples, palette),
       looked_up(indices, palette), 0);
  file("palette_transparent.png", png(PngColour::palette, 8, index_samples, palette, see_through),
       looked_up(indices, palette, &see_through), 0);
  {
    std::vector<std::uint16_t> bits(white.begin(), white.end());
    file("bilevel.png", png(PngColour::grey, 1, bits), bilevel, 0);
  }
  file("gray16.png", png(PngColour::grey, 16, samples16(deep)), deep, 0);
  file("rgb16.png", png(PngColour::rgb, 16, samples16(deep_rgb)), deep_rgb, 0);

  // JPEG: the picture encoded, give or take the compression's error (the
  // bounds: the header comment)
  const std::vector<std::uint8_t> soft_rgb_bytes = bytes8(soft_rgb);
  const std::vector<std::uint8_t> soft_gray_bytes = bytes8(soft_gray);
  JpegOptions options{90, true, false};
  file("rgb.jpg", jpeg_file(soft_rgb_bytes, kW, kH, JpegPixels::rgb, options), soft_rgb, 12);
  options = {95, false, false};
  file("rgb_444.jpg", jpeg_file(soft_rgb_bytes, kW, kH, JpegPixels::rgb, options), soft_rgb, 6);
  options = {85, true, true};
  file("rgb_progressive.jpg", jpeg_file(soft_rgb_bytes, kW, kH, JpegPixels::rgb, options),
       soft_rgb, 13);
  options = {90, true, false};
  file("gray.jpg", jpeg_file(soft_gray_bytes, kW, kH, JpegPixels::grey, options), soft_gray, 3);
  // CMYK through Adobe's convention, then (255 - ink) (255 - black) / 255
  options = {95, false, false};
  file("cmyk.jpg", jpeg_file(bytes8(adobe_inks), kW, kH, JpegPixels::cmyk, options),
       soft_cmyk.rgb, 4);

  // BMP: always read as RGB
  file("rgb.bmp", bmp_stb_rgb(rgb_bytes, kW, kH), rgb, 0);
  file("gray.bmp", bmp_file_8bit(gray_bytes, kW, kH, grey_ramp), as_rgb(gray), 0);
  file("palette.bmp", bmp_file_8bit(indices, kW, kH, palette), looked_up(indices, palette), 0);

  // TIFF
  const auto tiff = [&](const std::string& name, TiffImage image, const Picture& native,
                        int tolerance) {
    image.width = static_cast<std::uint32_t>(kWidth);
    image.height = kHeight32;
    write_tiff(scenes / name, image);
    cases.push_back({name, native, tolerance});
  };
  const auto rgb_tiff = [&](std::uint16_t compression, std::uint32_t rows) {
    TiffImage image;
    image.samples = 3;
    image.photometric = PHOTOMETRIC_RGB;
    image.compression = compression;
    image.rows_per_strip = rows;
    image.data = rgb_bytes;
    return image;
  };
  tiff("rgb8.tif", rgb_tiff(COMPRESSION_NONE, 8), rgb, 0);
  tiff("rgb8_lzw.tif", rgb_tiff(COMPRESSION_LZW, 5), rgb, 0);
  tiff("rgb8_deflate.tif", rgb_tiff(COMPRESSION_ADOBE_DEFLATE, kHeight32), rgb, 0);
  tiff("rgb8_packbits.tif", rgb_tiff(COMPRESSION_PACKBITS, 3), rgb, 0);
  {
    TiffImage image = rgb_tiff(COMPRESSION_JPEG, 16);  // YCbCr at half size: 16-row strips
    image.ycbcr = true;
    image.jpeg_quality = 90;
    image.data = soft_rgb_bytes;
    tiff("rgb8_jpeg.tif", image, soft_rgb, 15);
  }
  {
    TiffImage image;
    image.data = gray_bytes;
    tiff("gray8.tif", image, gray, 0);
    image.compression = COMPRESSION_JPEG;
    image.jpeg_quality = 90;
    image.data = soft_gray_bytes;
    tiff("gray8_jpeg.tif", image, soft_gray, 3);
  }
  {
    TiffImage image = rgb_tiff(COMPRESSION_NONE, 8);
    image.samples = 4;
    image.alpha = 1;
    image.data = bytes8(rgba);
    tiff("rgba8.tif", image, rgba, 0);
  }
  {
    TiffImage image;
    image.samples = 2;
    image.alpha = 1;
    image.data = bytes8(gray_alpha);
    tiff("gray_alpha8.tif", image, gray_alpha, 0);
  }
  {
    TiffImage image;
    image.photometric = PHOTOMETRIC_PALETTE;
    image.colormap.assign(3 * 256, 0);
    for (std::size_t entry = 0; entry < palette.size(); ++entry) {
      for (std::size_t c = 0; c < 3; ++c) {  // 16-bit entries: v * 257 is v in the high byte
        image.colormap[c * 256 + entry] = static_cast<std::uint16_t>(palette[entry][c] * 257);
      }
    }
    image.data = indices;
    tiff("palette.tif", image, looked_up(indices, palette), 0);
  }
  {
    // the fax convention: 1-bit, min-is-white (a set bit is black), Group 4
    TiffImage image;
    image.bits = 1;
    image.photometric = PHOTOMETRIC_MINISWHITE;
    image.compression = COMPRESSION_CCITTFAX4;
    image.rows_per_strip = kHeight32;
    std::vector<bool> black(white.size());
    std::transform(white.begin(), white.end(), black.begin(), [](bool w) { return !w; });
    image.data = packed_bits(black);
    tiff("bilevel_group4.tif", image, as_rgb(bilevel), 0);
  }
  {
    TiffImage image;
    image.bits = 16;
    image.data = machine_bytes(samples16(deep));
    tiff("gray16.tif", image, deep, 0);
    image.compression = COMPRESSION_ADOBE_DEFLATE;
    tiff("gray16_deflate.tif", image, deep, 0);
  }
  {
    TiffImage image;
    image.bits = 32;
    image.sample_format = SAMPLEFORMAT_IEEEFP;
    image.data = machine_bytes(values_as<float>(real));
    tiff("float32.tif", image, real, 0);
    image.sample_format = SAMPLEFORMAT_INT;
    image.data = machine_bytes(wide);
    tiff("int32.tif", image, wide_clipped, 0);
  }
  {
    TiffImage image;
    image.samples = 4;
    image.photometric = PHOTOMETRIC_SEPARATED;
    image.ink_set = INKSET_CMYK;
    image.data = bytes8(cmyk.inks);
    // the product rounded here, cut by some readers: one level either way
    tiff("cmyk.tif", image, cmyk.rgb, 1);
  }

  // ---- what to expect -------------------------------------------------------------------
  const h5w::File h5 = h5w::create(to_utf8(out / "scene_cases.h5"));
  for (std::size_t number = 0; number < cases.size(); ++number) {
    const Case& c = cases[number];
    const h5w::Group group = h5w::group(h5.get(), std::format("{:02}", number));
    h5w::attr_text(group.get(), "file", "scenes/" + c.name);
    h5w::attr<std::int64_t>(group.get(), "tolerance", c.tolerance);
    store(group.get(), "native", c.native);
    store(group.get(), "model", for_three_channel_model(c.native, false));
    store(group.get(), "model_gray", for_three_channel_model(c.native, true));
  }

  // not images, whatever their names say
  write_text(scenes / "text.png", "this is not a picture\n");
  write_bytes(scenes / "empty.tif", {});
  {
    std::vector<std::uint8_t> bytes = read_bytes(scenes / "rgb8.png");
    bytes.resize(200);
    write_bytes(scenes / "cut_short.png", bytes);
  }
  h5w::attr_text(h5.get(), "unreadable",
                 Json::array({"scenes/text.png", "scenes/empty.tif", "scenes/cut_short.png",
                              "scenes/missing.png"})
                     .dump());
  return std::format("{} image files in scenes/ and what mic must read from each, 3 that "
                     "are not images",
                     cases.size());
}

}  // namespace mic::kit
