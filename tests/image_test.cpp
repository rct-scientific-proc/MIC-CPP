// The image reader: what it makes of files in every form a scene comes in,
// what it refuses, and how a scene is fitted to a model's input.
//
//   mic_image_test <fixtures>
//
// The directory is the one cpp/tests/make_model_fixtures.py wrote: scenes/
// holds files written by Pillow and scene_cases.h5 the pixels expected from
// each. TIFFs in the forms Pillow does not write (tiles, separate planes,
// many bands, deep integers, floats) are written here with libtiff and read
// back. Files this test writes go into <fixtures>/image_test_scratch,
// removed at the end.
#include "h5/h5.h"
#include "image/image.h"
#include "util/path.h"

#include <nlohmann/json.hpp>
#include <tiffio.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace h5 = mic::h5;
namespace image = mic::image;
using Json = nlohmann::json;
using mic::data::PixelType;
using mic::util::to_utf8;

int failures = 0;
int checks = 0;

void expect(bool condition, const std::string& what) {
  ++checks;
  if (!condition) {
    ++failures;
    std::cout << "FAIL " << what << '\n';
  }
}

// Runs action, which must throw image::Error whose message contains `text`.
template <class Action>
void expect_error(Action&& action, const std::string& text, const std::string& what) {
  try {
    action();
    expect(false, what + ": no error");
  } catch (const image::Error& error) {
    expect(std::string(error.what()).find(text) != std::string::npos,
           std::format("{}: error '{}' does not mention '{}'", what, error.what(), text));
  } catch (const std::exception& error) {
    expect(false, std::format("{}: another kind of error: {}", what, error.what()));
  }
}

template <class T>
T load(const std::byte* at) {
  T value;
  std::memcpy(&value, at, sizeof(T));
  return value;
}

template <class T>
void save(std::byte* at, T value) {
  std::memcpy(at, &value, sizeof(T));
}

// Value `index` of a scene, counting through (row, column, band).
double value_at(const image::Scene& scene, std::size_t index) {
  const std::byte* at = scene.pixels.data() + index * mic::data::pixel_bytes(scene.type);
  switch (scene.type) {
    case PixelType::uint8:
      return static_cast<double>(load<std::uint8_t>(at));
    case PixelType::uint16:
      return static_cast<double>(load<std::uint16_t>(at));
    default:
      return static_cast<double>(load<float>(at));
  }
}

bool well_formed(const image::Scene& scene) {
  return scene.width > 0 && scene.height > 0 && scene.channels > 0 &&
         scene.pixels.size() == scene.format().bytes_per_image();
}

// ---- files written by Pillow ------------------------------------------------------

struct Stored {
  std::vector<double> values;
  std::vector<hsize_t> shape;
  std::string dtype;
};

Stored read_stored(hid_t group, const std::string& name) {
  const h5::Dataset dataset = h5::open_dataset(group, name);
  const h5::DatasetInfo info = h5::describe(dataset);
  Stored stored;
  stored.shape = info.shape;
  stored.dtype = info.dtype;
  stored.values.resize(static_cast<std::size_t>(info.element_count()));
  h5::read_all(dataset, H5T_NATIVE_DOUBLE, stored.values.data());
  return stored;
}

// A scene against an (H, W, C) array of the fixtures.
//
// as_fed: the array is what the Python loader feeds a three-channel network,
// which differs from mic's scene in form and not in content - one band is
// written out three times, and 16-bit values are already divided by 65535
// (mic's engine does both on the device).
void compare(const image::Scene& scene, const Stored& want, double tolerance, bool as_fed,
             const std::string& what) {
  if (!well_formed(scene) || want.shape.size() != 3) {
    expect(false, what + ": malformed scene or fixture");
    return;
  }
  const auto height = static_cast<std::int64_t>(want.shape[0]);
  const auto width = static_cast<std::int64_t>(want.shape[1]);
  const auto channels = static_cast<std::int64_t>(want.shape[2]);
  expect(scene.height == height && scene.width == width,
         std::format("{}: {}x{}, expected {}x{}", what, scene.width, scene.height, width,
                     height));
  const bool repeated = as_fed && scene.channels == 1 && channels == 3;
  expect(scene.channels == channels || repeated,
         std::format("{}: {} channels, expected {}", what, scene.channels, channels));
  const std::string type(mic::data::pixel_type_name(scene.type));
  const bool scaled = as_fed && scene.type == PixelType::uint16 && want.dtype == "float32";
  expect(type == want.dtype || scaled,
         std::format("{}: values are {}, expected {}", what, type, want.dtype));
  if (scene.height != height || scene.width != width ||
      !(scene.channels == channels || repeated) || !(type == want.dtype || scaled)) {
    return;
  }

  const auto pixels = static_cast<std::size_t>(height * width);
  const auto bands = static_cast<std::size_t>(channels);
  double worst = 0.0;
  std::size_t wrong = 0;
  for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
    for (std::size_t band = 0; band < bands; ++band) {
      double got = value_at(scene, repeated ? pixel : pixel * bands + band);
      if (scaled) {
        got = static_cast<double>(static_cast<float>(got) / 65535.0F);
      }
      const double difference = std::abs(got - want.values[pixel * bands + band]);
      worst = std::max(worst, difference);
      wrong += difference > tolerance + (scaled ? 1e-7 : 0.0) ? 1U : 0U;
    }
  }
  expect(wrong == 0, std::format("{}: {} of {} values differ by more than {} (largest "
                                 "difference {})",
                                 what, wrong, pixels * bands, tolerance, worst));
}

void check_pillow_files(const fs::path& fixtures) {
  const h5::File file = h5::open_file(to_utf8(fixtures / "scene_cases.h5"));
  const std::vector<std::string> cases = h5::link_names(file.get());
  expect(cases.size() >= 30, std::format("scene_cases.h5 holds {} cases", cases.size()));
  for (const std::string& name : cases) {
    const h5::Group group = h5::open_group(file.get(), name);
    const std::string relative = *h5::read_string_attribute(group.get(), "file");
    const auto tolerance =
        static_cast<double>(*h5::read_integer_attribute(group.get(), "tolerance"));
    const auto gray_tolerance =
        static_cast<double>(*h5::read_integer_attribute(group.get(), "gray_tolerance"));
    const std::string path = to_utf8(fixtures / relative);
    try {
      const image::Scene scene = image::read(path);
      compare(scene, read_stored(group.get(), "native"), tolerance, false,
              relative + " as read");
      compare(image::for_model(scene, 3, false, path), read_stored(group.get(), "model"),
              tolerance, true, relative + " for a 3-channel model");
      compare(image::for_model(scene, 3, true, path), read_stored(group.get(), "model_gray"),
              gray_tolerance, true, relative + " with --grayscale");
    } catch (const std::exception& error) {
      expect(false, std::format("{}: {}", relative, error.what()));
    }
  }

  const Json unreadable = Json::parse(*h5::read_string_attribute(file.get(), "unreadable"));
  expect(unreadable.size() == 4, "four files that are not images are listed");
  for (const Json& entry : unreadable) {
    const auto relative = entry.get<std::string>();
    const std::string path = to_utf8(fixtures / relative);
    expect_error([&] { image::read(path); }, path, relative + " is refused");
  }
  expect_error([&] { image::read(to_utf8(fixtures / "scenes" / "missing.png")); },
               "cannot open the file", "a file that is not there");
  expect_error([&] { image::read(to_utf8(fixtures / "scenes" / "text.png")); },
               "not an image this program reads", "text named .png");
}

// ---- TIFFs written here ------------------------------------------------------------

struct TiffCloser {
  void operator()(TIFF* tiff) const noexcept { TIFFClose(tiff); }
};
using TiffFile = std::unique_ptr<TIFF, TiffCloser>;

TiffFile create_tiff(const fs::path& path, const char* mode) {
#ifdef _WIN32
  TIFF* tiff = TIFFOpenW(path.c_str(), mode);
#else
  TIFF* tiff = TIFFOpen(path.c_str(), mode);
#endif
  if (tiff == nullptr) {
    throw std::runtime_error(std::format("cannot create {}", to_utf8(path)));
  }
  return TiffFile(tiff);
}

enum class Kind { u8, i8, u16, i16, u32, i32, u64, i64, f32, f64 };

std::size_t kind_bytes(Kind kind) {
  switch (kind) {
    case Kind::u8:
    case Kind::i8:
      return 1;
    case Kind::u16:
    case Kind::i16:
      return 2;
    case Kind::u32:
    case Kind::i32:
    case Kind::f32:
      return 4;
    default:
      return 8;
  }
}

std::uint16_t kind_format(Kind kind) {
  switch (kind) {
    case Kind::i8:
    case Kind::i16:
    case Kind::i32:
    case Kind::i64:
      return SAMPLEFORMAT_INT;
    case Kind::f32:
    case Kind::f64:
      return SAMPLEFORMAT_IEEEFP;
    default:
      return SAMPLEFORMAT_UINT;
  }
}

// The value stored at (x, y, band): scattered over the type's range, and for
// the integers deeper than 16 bits well outside 0..65535 too.
double source(Kind kind, std::uint32_t x, std::uint32_t y, std::uint32_t band) {
  std::uint32_t h = (x * 73856093U) ^ (y * 19349663U) ^ (band * 83492791U);
  h ^= h >> 13U;
  h *= 0x5bd1e995U;
  h ^= h >> 15U;
  switch (kind) {
    case Kind::u8:
      return static_cast<double>(h % 256U);
    case Kind::i8:
      return static_cast<double>(h % 256U) - 128.0;
    case Kind::u16:
      return static_cast<double>(h % 65536U);
    case Kind::i16:
      return static_cast<double>(h % 65536U) - 32768.0;
    case Kind::u32:
      return static_cast<double>(h % 200000U);
    case Kind::i32:
      return static_cast<double>(h % 300000U) - 100000.0;
    case Kind::u64:
      return h % 3U == 0 ? static_cast<double>(h % 60000U)
                         : static_cast<double>(h % 200000U) * 100000.0;
    case Kind::i64:
      return h % 3U == 0 ? static_cast<double>(h % 60000U)
                         : (static_cast<double>(h % 200000U) - 100000.0) * 100000.0;
    case Kind::f32:
      return static_cast<double>(static_cast<float>(static_cast<double>(h % 20001U) / 7.0 -
                                                    1000.0));
    default:
      return static_cast<double>(h % 20001U) / 7.0 - 1000.0;
  }
}

void put(std::byte* at, Kind kind, double value) {
  switch (kind) {
    case Kind::u8:
      save(at, static_cast<std::uint8_t>(value));
      break;
    case Kind::i8:
      save(at, static_cast<std::int8_t>(value));
      break;
    case Kind::u16:
      save(at, static_cast<std::uint16_t>(value));
      break;
    case Kind::i16:
      save(at, static_cast<std::int16_t>(value));
      break;
    case Kind::u32:
      save(at, static_cast<std::uint32_t>(value));
      break;
    case Kind::i32:
      save(at, static_cast<std::int32_t>(value));
      break;
    case Kind::u64:
      save(at, static_cast<std::uint64_t>(value));
      break;
    case Kind::i64:
      save(at, static_cast<std::int64_t>(value));
      break;
    case Kind::f32:
      save(at, static_cast<float>(value));
      break;
    default:
      save(at, value);
      break;
  }
}

struct TiffCase {
  std::string name;
  Kind kind = Kind::u8;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint16_t bands = 1;
  std::uint16_t photometric = PHOTOMETRIC_MINISBLACK;
  std::uint16_t planar = PLANARCONFIG_CONTIG;
  std::uint16_t compression = COMPRESSION_NONE;
  std::uint16_t predictor = 0;     // 0: the tag is left out
  std::uint32_t tile_width = 0;    // 0: strips
  std::uint32_t tile_height = 0;
  std::uint32_t rows_per_strip = 8;
  const char* mode = "w";          // "w8": BigTIFF
};

// Writes the file: sample (x, y, band) holds source(kind, x, y, band).
void write_tiff(const fs::path& path, const TiffCase& c) {
  const std::size_t value = kind_bytes(c.kind);
  const bool separate = c.planar == PLANARCONFIG_SEPARATE;
  const TiffFile owner = create_tiff(path, c.mode);
  TIFF* tiff = owner.get();
  TIFFSetField(tiff, TIFFTAG_IMAGEWIDTH, c.width);
  TIFFSetField(tiff, TIFFTAG_IMAGELENGTH, c.height);
  TIFFSetField(tiff, TIFFTAG_BITSPERSAMPLE, static_cast<int>(value * 8));
  TIFFSetField(tiff, TIFFTAG_SAMPLESPERPIXEL, static_cast<int>(c.bands));
  TIFFSetField(tiff, TIFFTAG_SAMPLEFORMAT, static_cast<int>(kind_format(c.kind)));
  TIFFSetField(tiff, TIFFTAG_PHOTOMETRIC, static_cast<int>(c.photometric));
  TIFFSetField(tiff, TIFFTAG_PLANARCONFIG, static_cast<int>(c.planar));
  TIFFSetField(tiff, TIFFTAG_COMPRESSION, static_cast<int>(c.compression));
  TIFFSetField(tiff, TIFFTAG_ORIENTATION, static_cast<int>(ORIENTATION_TOPLEFT));
  if (c.predictor != 0) {
    TIFFSetField(tiff, TIFFTAG_PREDICTOR, static_cast<int>(c.predictor));
  }
  const int colour = c.photometric == PHOTOMETRIC_RGB ? 3 : 1;
  std::vector<std::uint16_t> extra(
      static_cast<std::size_t>(std::max(0, static_cast<int>(c.bands) - colour)),
      static_cast<std::uint16_t>(EXTRASAMPLE_UNSPECIFIED));
  if (!extra.empty()) {
    TIFFSetField(tiff, TIFFTAG_EXTRASAMPLES, static_cast<int>(extra.size()), extra.data());
  }

  const auto failed = [&](const char* step) {
    return std::runtime_error(std::format("{}: {} failed", to_utf8(path), step));
  };
  if (c.tile_width == 0) {
    TIFFSetField(tiff, TIFFTAG_ROWSPERSTRIP, c.rows_per_strip);
    const std::uint32_t planes = separate ? c.bands : 1U;
    const std::uint32_t per_row = separate ? 1U : c.bands;
    std::vector<std::byte> row(static_cast<std::size_t>(c.width) * per_row * value);
    for (std::uint32_t plane = 0; plane < planes; ++plane) {
      for (std::uint32_t y = 0; y < c.height; ++y) {
        for (std::uint32_t x = 0; x < c.width; ++x) {
          for (std::uint32_t k = 0; k < per_row; ++k) {
            put(row.data() + (static_cast<std::size_t>(x) * per_row + k) * value, c.kind,
                source(c.kind, x, y, separate ? plane : k));
          }
        }
        if (TIFFWriteScanline(tiff, row.data(), y, static_cast<std::uint16_t>(plane)) != 1) {
          throw failed("TIFFWriteScanline");
        }
      }
    }
  } else {
    TIFFSetField(tiff, TIFFTAG_TILEWIDTH, c.tile_width);
    TIFFSetField(tiff, TIFFTAG_TILELENGTH, c.tile_height);
    const std::uint32_t planes = separate ? c.bands : 1U;
    const std::uint32_t per_pixel = separate ? 1U : c.bands;
    std::vector<std::byte> tile(static_cast<std::size_t>(TIFFTileSize(tiff)));
    for (std::uint32_t plane = 0; plane < planes; ++plane) {
      for (std::uint32_t top = 0; top < c.height; top += c.tile_height) {
        for (std::uint32_t left = 0; left < c.width; left += c.tile_width) {
          std::fill(tile.begin(), tile.end(), std::byte{0});
          for (std::uint32_t y = top; y < std::min(top + c.tile_height, c.height); ++y) {
            for (std::uint32_t x = left; x < std::min(left + c.tile_width, c.width); ++x) {
              for (std::uint32_t k = 0; k < per_pixel; ++k) {
                const std::size_t at =
                    ((static_cast<std::size_t>(y - top) * c.tile_width + (x - left)) *
                         per_pixel +
                     k) *
                    value;
                put(tile.data() + at, c.kind, source(c.kind, x, y, separate ? plane : k));
              }
            }
          }
          if (TIFFWriteTile(tiff, tile.data(), left, top, 0,
                            static_cast<std::uint16_t>(plane)) < 0) {
            throw failed("TIFFWriteTile");
          }
        }
      }
    }
  }
  if (TIFFWriteDirectory(tiff) != 1) {
    throw failed("TIFFWriteDirectory");
  }
}

// The scene mic must read from a file write_tiff wrote.
image::Scene expected_scene(const TiffCase& c) {
  image::Scene scene;
  scene.width = c.width;
  scene.height = c.height;
  scene.channels = c.bands;
  const bool is_float = c.kind == Kind::f32 || c.kind == Kind::f64;
  scene.type = is_float ? PixelType::float32
                        : (kind_bytes(c.kind) == 1 ? PixelType::uint8 : PixelType::uint16);
  const bool invert = c.photometric == PHOTOMETRIC_MINISWHITE;
  const std::size_t value = mic::data::pixel_bytes(scene.type);
  scene.pixels.resize(static_cast<std::size_t>(c.width) * c.height * c.bands * value);
  std::byte* out = scene.pixels.data();
  for (std::uint32_t y = 0; y < c.height; ++y) {
    for (std::uint32_t x = 0; x < c.width; ++x) {
      for (std::uint32_t band = 0; band < c.bands; ++band, out += value) {
        const double stored = source(c.kind, x, y, band);
        switch (scene.type) {
          case PixelType::uint8: {
            const double kept = std::clamp(stored, 0.0, 255.0);
            save(out, static_cast<std::uint8_t>(invert ? 255.0 - kept : kept));
            break;
          }
          case PixelType::uint16: {
            const double kept = std::clamp(stored, 0.0, 65535.0);
            save(out, static_cast<std::uint16_t>(invert ? 65535.0 - kept : kept));
            break;
          }
          default:
            save(out, static_cast<float>(stored));
            break;
        }
      }
    }
  }
  return scene;
}

void expect_same(const image::Scene& got, const image::Scene& want, const std::string& what) {
  expect(got.width == want.width && got.height == want.height &&
             got.channels == want.channels,
         std::format("{}: {}x{}x{}, expected {}x{}x{}", what, got.width, got.height,
                     got.channels, want.width, want.height, want.channels));
  expect(got.type == want.type,
         std::format("{}: values are {}, expected {}", what,
                     mic::data::pixel_type_name(got.type),
                     mic::data::pixel_type_name(want.type)));
  if (got.type != want.type || got.pixels.size() != want.pixels.size()) {
    expect(got.pixels.size() == want.pixels.size(), what + ": the size of the pixel data");
    return;
  }
  const std::size_t count = want.pixels.size() / mic::data::pixel_bytes(want.type);
  std::size_t wrong = 0;
  std::string first;
  for (std::size_t i = 0; i < count; ++i) {
    const double a = value_at(got, i);
    const double b = value_at(want, i);
    if (a != b) {
      if (wrong == 0) {
        first = std::format("value {} is {}, expected {}", i, a, b);
      }
      ++wrong;
    }
  }
  expect(wrong == 0, std::format("{}: {} of {} values differ ({})", what, wrong, count, first));
}

void check_written_tiffs(const fs::path& scratch) {
  const std::uint16_t lzw = COMPRESSION_LZW;
  const std::uint16_t deflate = COMPRESSION_ADOBE_DEFLATE;
  const std::uint16_t rgb = PHOTOMETRIC_RGB;
  const std::uint16_t black = PHOTOMETRIC_MINISBLACK;
  const std::uint16_t white = PHOTOMETRIC_MINISWHITE;
  const std::uint16_t chunky = PLANARCONFIG_CONTIG;
  const std::uint16_t planes = PLANARCONFIG_SEPARATE;
  // name, kind, width, height, bands, photometric, planar, compression,
  // predictor, tile width, tile height, rows per strip, mode
  std::vector<TiffCase> cases = {
      {"tiled_rgb8.tif", Kind::u8, 70, 45, 3, rgb, chunky, deflate, 0, 32, 16, 8, "w"},
      {"tiled_rgb8_exact.tif", Kind::u8, 64, 32, 3, rgb, chunky, lzw, 2, 32, 16, 8, "w"},
      {"planar_rgb8.tif", Kind::u8, 41, 29, 3, rgb, planes, COMPRESSION_NONE, 0, 0, 0, 7, "w"},
      {"planar_rgb8_packbits.tif", Kind::u8, 41, 29, 3, rgb, planes, COMPRESSION_PACKBITS, 0,
       0, 0, 29, "w"},
      {"planar_tiled_u16_4band.tif", Kind::u16, 50, 37, 4, black, planes, lzw, 2, 16, 16, 8,
       "w"},
      {"u16_5band.tif", Kind::u16, 33, 21, 5, black, chunky, deflate, 2, 0, 0, 4, "w"},
      {"u16_8band_tiled.tif", Kind::u16, 40, 40, 8, black, chunky, COMPRESSION_NONE, 0, 16, 32,
       8, "w"},
      {"rgb16.tif", Kind::u16, 31, 17, 3, rgb, chunky, lzw, 0, 0, 0, 1, "w"},
      {"rgb16_alpha.tif", Kind::u16, 31, 17, 4, rgb, chunky, COMPRESSION_NONE, 0, 0, 0, 17,
       "w"},
      {"f32_4band.tif", Kind::f32, 37, 23, 4, black, chunky, deflate, 3, 0, 0, 8, "w"},
      {"f32_3band_planar_tiled.tif", Kind::f32, 48, 20, 3, black, planes, lzw, 0, 16, 16, 8,
       "w"},
      {"f32_rgb.tif", Kind::f32, 20, 20, 3, rgb, chunky, COMPRESSION_NONE, 0, 0, 0, 8, "w"},
      {"f64.tif", Kind::f64, 25, 19, 1, black, chunky, deflate, 0, 0, 0, 8, "w"},
      {"f64_2band_tiled.tif", Kind::f64, 25, 19, 2, black, chunky, COMPRESSION_NONE, 0, 16, 16,
       8, "w"},
      {"miniswhite8.tif", Kind::u8, 30, 22, 1, white, chunky, COMPRESSION_NONE, 0, 0, 0, 8,
       "w"},
      {"miniswhite16.tif", Kind::u16, 30, 22, 1, white, chunky, lzw, 0, 0, 0, 8, "w"},
      {"miniswhite8_tiled.tif", Kind::u8, 30, 22, 1, white, chunky, deflate, 0, 16, 16, 8,
       "w"},
      {"int8.tif", Kind::i8, 30, 22, 1, black, chunky, COMPRESSION_NONE, 0, 0, 0, 8, "w"},
      {"int16.tif", Kind::i16, 30, 22, 1, black, chunky, deflate, 2, 0, 0, 8, "w"},
      {"int16_3band_planar.tif", Kind::i16, 30, 22, 3, black, planes, COMPRESSION_NONE, 0, 0,
       0, 5, "w"},
      {"uint32.tif", Kind::u32, 30, 22, 1, black, chunky, lzw, 0, 0, 0, 8, "w"},
      {"int32_2band.tif", Kind::i32, 30, 22, 2, black, chunky, COMPRESSION_NONE, 0, 0, 0, 8,
       "w"},
      {"uint64.tif", Kind::u64, 18, 12, 1, black, chunky, COMPRESSION_NONE, 0, 0, 0, 8, "w"},
      {"int64.tif", Kind::i64, 18, 12, 1, black, chunky, deflate, 0, 0, 0, 8, "w"},
      {"big_u16.tif", Kind::u16, 45, 33, 1, black, chunky, COMPRESSION_NONE, 0, 0, 0, 8, "w8"},
      {"big_tiled_f32_6band.tif", Kind::f32, 45, 33, 6, black, planes, deflate, 3, 32, 32, 8,
       "w8"},
      {"one_pixel.tif", Kind::u16, 1, 1, 1, black, chunky, COMPRESSION_NONE, 0, 0, 0, 1, "w"},
      {"one_row.tif", Kind::u8, 300, 1, 3, rgb, chunky, COMPRESSION_NONE, 0, 0, 0, 1, "w"},
      {"one_column.tif", Kind::f32, 1, 200, 1, black, chunky, COMPRESSION_NONE, 0, 0, 0, 64,
       "w"},
  };
  if (TIFFIsCODECConfigured(COMPRESSION_ZSTD) != 0) {
    cases.push_back({"zstd_u16_3band.tif", Kind::u16, 40, 30, 3, black, chunky,
                     COMPRESSION_ZSTD, 2, 0, 0, 8, "w"});
  } else {
    std::cout << "note: this libtiff has no zstd; that case is skipped\n";
  }

  for (const TiffCase& c : cases) {
    const fs::path path = scratch / c.name;
    try {
      write_tiff(path, c);
      expect_same(image::read(to_utf8(path)), expected_scene(c), c.name);
    } catch (const std::exception& error) {
      expect(false, std::format("{}: {}", c.name, error.what()));
    }
  }

  // Four bits a sample: not plain bytes, so it comes back as 8-bit RGB with
  // the sixteen levels spread over 0..255.
  {
    const fs::path path = scratch / "gray4.tif";
    const std::uint32_t width = 21;
    const std::uint32_t height = 9;
    image::Scene want;
    want.width = width;
    want.height = height;
    want.channels = 3;
    want.type = PixelType::uint8;
    want.pixels.resize(static_cast<std::size_t>(width) * height * 3);
    {
      const TiffFile owner = create_tiff(path, "w");
      TIFF* tiff = owner.get();
      TIFFSetField(tiff, TIFFTAG_IMAGEWIDTH, width);
      TIFFSetField(tiff, TIFFTAG_IMAGELENGTH, height);
      TIFFSetField(tiff, TIFFTAG_BITSPERSAMPLE, 4);
      TIFFSetField(tiff, TIFFTAG_SAMPLESPERPIXEL, 1);
      TIFFSetField(tiff, TIFFTAG_PHOTOMETRIC, static_cast<int>(PHOTOMETRIC_MINISBLACK));
      TIFFSetField(tiff, TIFFTAG_PLANARCONFIG, static_cast<int>(PLANARCONFIG_CONTIG));
      TIFFSetField(tiff, TIFFTAG_COMPRESSION, static_cast<int>(COMPRESSION_NONE));
      TIFFSetField(tiff, TIFFTAG_ROWSPERSTRIP, height);
      std::vector<std::uint8_t> row((width + 1) / 2);
      for (std::uint32_t y = 0; y < height; ++y) {
        std::fill(row.begin(), row.end(), std::uint8_t{0});
        for (std::uint32_t x = 0; x < width; ++x) {
          const auto level = static_cast<std::uint8_t>((x * 7U + y * 3U) % 16U);
          row[x / 2] = static_cast<std::uint8_t>(row[x / 2] | (x % 2 == 0 ? level << 4U : level));
          for (std::size_t band = 0; band < 3; ++band) {
            want.pixels[(static_cast<std::size_t>(y) * width + x) * 3 + band] =
                static_cast<std::byte>(level * 17U);
          }
        }
        TIFFWriteScanline(tiff, row.data(), y, 0);
      }
    }
    try {
      expect_same(image::read(to_utf8(path)), want, "gray4.tif");
    } catch (const std::exception& error) {
      expect(false, std::format("gray4.tif: {}", error.what()));
    }
  }

  // Half-precision floats: no reader for them, and said so.
  {
    const fs::path path = scratch / "float16.tif";
    {
      const TiffFile owner = create_tiff(path, "w");
      TIFF* tiff = owner.get();
      TIFFSetField(tiff, TIFFTAG_IMAGEWIDTH, std::uint32_t{8});
      TIFFSetField(tiff, TIFFTAG_IMAGELENGTH, std::uint32_t{4});
      TIFFSetField(tiff, TIFFTAG_BITSPERSAMPLE, 16);
      TIFFSetField(tiff, TIFFTAG_SAMPLESPERPIXEL, 1);
      TIFFSetField(tiff, TIFFTAG_SAMPLEFORMAT, static_cast<int>(SAMPLEFORMAT_IEEEFP));
      TIFFSetField(tiff, TIFFTAG_PHOTOMETRIC, static_cast<int>(PHOTOMETRIC_MINISBLACK));
      TIFFSetField(tiff, TIFFTAG_ROWSPERSTRIP, std::uint32_t{4});
      std::vector<std::uint16_t> row(8, std::uint16_t{0x3c00});
      for (std::uint32_t y = 0; y < 4; ++y) {
        TIFFWriteScanline(tiff, row.data(), y, 0);
      }
    }
    expect_error([&] { image::read(to_utf8(path)); },
                 "16-bit floating-point TIFFs are not supported", "a half-precision TIFF");
  }

  // A TIFF cut short, at two places: in the pixel data's directory and in
  // the header itself.
  {
    const TiffCase whole{"whole.tif", Kind::u16, 64, 64, 3, PHOTOMETRIC_MINISBLACK,
                         PLANARCONFIG_CONTIG, COMPRESSION_NONE, 0, 0, 0, 8, "w"};
    write_tiff(scratch / whole.name, whole);
    std::ifstream in(scratch / whole.name, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
    for (const std::size_t keep : {bytes.size() / 2, std::size_t{6}}) {
      const fs::path path = scratch / std::format("cut_{}.tif", keep);
      std::ofstream(path, std::ios::binary)
          .write(bytes.data(), static_cast<std::streamsize>(keep));
      expect_error([&] { image::read(to_utf8(path)); }, to_utf8(path),
                   std::format("a TIFF cut to {} bytes", keep));
    }
  }
}

// ---- names -----------------------------------------------------------------------

void check_names(const fs::path& fixtures, const fs::path& scratch) {
  expect(image::extensions().size() == 6, "six extensions are scanned for");
  for (const char* name : {"a.png", "B.PNG", "c.TiFf", "d.tif", "e.jpeg", "f.JPG", "g.bmp",
                           "dir.v2/h.png", "两个.tif"}) {
    expect(image::has_image_extension(name), std::format("{} is an image name", name));
  }
  for (const char* name : {"a.txt", "png", "b.png.bak", "c.h5", "dir.png/readme", ".png", ""}) {
    expect(!image::has_image_extension(name), std::format("'{}' is not an image name", name));
  }

  // What a file is comes from its bytes: a JPEG named .png is read as a JPEG,
  // and names outside ASCII open like any other.
  struct Copy {
    const char* from;
    std::u8string to;
  };
  const std::vector<Copy> copies = {{"rgb.jpg", u8"really_a_jpeg.png"},
                                    {"rgb8.png", u8"señal_ß.png"},
                                    {"gray16.tif", u8"场景 16.tif"},
                                    {"rgb8_lzw.tif", u8"no_extension"}};
  for (const Copy& copy : copies) {
    const fs::path from = fixtures / "scenes" / copy.from;
    const fs::path to = scratch / fs::path(copy.to);
    try {
      fs::copy_file(from, to, fs::copy_options::overwrite_existing);
      expect_same(image::read(to_utf8(to)), image::read(to_utf8(from)),
                  std::format("{} under another name", copy.from));
    } catch (const std::exception& error) {
      expect(false, std::format("{} under another name: {}", copy.from, error.what()));
    }
  }
}

// ---- fitting a scene to a model -------------------------------------------------------

template <class T>
image::Scene make_scene(std::int64_t width, std::int64_t height, std::int64_t channels,
                        PixelType type, const std::vector<T>& values) {
  image::Scene scene;
  scene.width = width;
  scene.height = height;
  scene.channels = channels;
  scene.type = type;
  scene.pixels.resize(values.size() * sizeof(T));
  std::memcpy(scene.pixels.data(), values.data(), scene.pixels.size());
  return scene;
}

template <class T>
std::vector<T> values_of(const image::Scene& scene) {
  std::vector<T> values(scene.pixels.size() / sizeof(T));
  std::memcpy(values.data(), scene.pixels.data(), values.size() * sizeof(T));
  return values;
}

void check_for_model() {
  using U8 = std::vector<std::uint8_t>;
  using U16 = std::vector<std::uint16_t>;
  using F32 = std::vector<float>;
  const std::string path = "scene.tif";

  // three-channel models: alpha goes, one band or three stay
  const image::Scene rgba = make_scene<std::uint8_t>(
      2, 1, 4, PixelType::uint8, {10, 20, 30, 255, 40, 50, 60, 0});
  image::Scene fitted = image::for_model(rgba, 3, false, path);
  expect(fitted.channels == 3 && fitted.width == 2 && fitted.height == 1 &&
             values_of<std::uint8_t>(fitted) == U8({10, 20, 30, 40, 50, 60}),
         "RGBA loses its alpha");
  const image::Scene gray_alpha =
      make_scene<std::uint16_t>(1, 2, 2, PixelType::uint16, {1000, 65535, 2000, 7});
  fitted = image::for_model(gray_alpha, 3, false, path);
  expect(fitted.channels == 1 && fitted.type == PixelType::uint16 &&
             values_of<std::uint16_t>(fitted) == U16({1000, 2000}),
         "grey with alpha keeps its grey");
  const image::Scene gray = make_scene<std::uint8_t>(3, 1, 1, PixelType::uint8, {1, 2, 3});
  fitted = image::for_model(gray, 3, false, path);
  expect(fitted.channels == 1 && values_of<std::uint8_t>(fitted) == U8({1, 2, 3}),
         "one band is passed as it is");
  fitted = image::for_model(gray, 3, true, path);
  expect(fitted.channels == 1 && values_of<std::uint8_t>(fitted) == U8({1, 2, 3}),
         "--grayscale leaves one band alone");

  // --grayscale: ITU-R 601 luma, rounded as Pillow rounds it
  const image::Scene colours = make_scene<std::uint8_t>(
      5, 1, 3, PixelType::uint8,
      {255, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0});
  fitted = image::for_model(colours, 3, true, path);
  expect(fitted.channels == 1 && fitted.type == PixelType::uint8 &&
             values_of<std::uint8_t>(fitted) == U8({255, 76, 150, 29, 0}),
         "luma of white, red, green, blue and black");
  fitted = image::for_model(rgba, 3, true, path);
  expect(fitted.channels == 1 && values_of<std::uint8_t>(fitted) == U8({18, 48}),
         "luma of RGBA ignores the alpha");
  const image::Scene deep = make_scene<std::uint16_t>(
      3, 1, 3, PixelType::uint16, {65535, 65535, 65535, 65535, 0, 0, 1000, 2000, 3000});
  fitted = image::for_model(deep, 3, true, path);
  expect(fitted.channels == 1 && fitted.type == PixelType::uint16 &&
             values_of<std::uint16_t>(fitted) == U16({65535, 19595, 1815}),
         "luma of 16-bit colour stays 16-bit");
  const image::Scene real =
      make_scene<float>(2, 1, 3, PixelType::float32, {1.0F, 1.0F, 1.0F, 0.5F, -2.0F, 4.0F});
  fitted = image::for_model(real, 3, true, path);
  const F32 real_luma = values_of<float>(fitted);
  expect(fitted.channels == 1 && fitted.type == PixelType::float32 && real_luma.size() == 2 &&
             std::abs(real_luma[0] - 1.0F) < 1e-6F &&
             std::abs(real_luma[1] - (0.299F * 0.5F - 0.587F * 2.0F + 0.114F * 4.0F)) < 1e-6F,
         "luma of float colour");
  fitted = image::for_model(deep, 3, false, path);
  expect(fitted.channels == 3 && fitted.type == PixelType::uint16 &&
             values_of<std::uint16_t>(fitted) == values_of<std::uint16_t>(deep),
         "16-bit colour is passed at full depth");

  const image::Scene five = make_scene<std::uint8_t>(1, 1, 5, PixelType::uint8, {1, 2, 3, 4, 5});
  expect_error([&] { image::for_model(five, 3, false, path); },
               "scene.tif: 5 bands, but the checkpoint takes one-band or three-band images",
               "five bands for a three-channel model");

  // other models: exactly their band count, nothing dropped
  fitted = image::for_model(five, 5, false, path);
  expect(fitted.channels == 5 && values_of<std::uint8_t>(fitted) == U8({1, 2, 3, 4, 5}),
         "five bands for a five-band model");
  fitted = image::for_model(rgba, 4, false, path);
  expect(fitted.channels == 4 && values_of<std::uint8_t>(fitted) == values_of<std::uint8_t>(rgba),
         "four bands for a four-band model: the fourth is a band, not alpha");
  expect_error([&] { image::for_model(colours, 4, false, path); },
               "scene.tif: 3 band(s), but the checkpoint was trained on 4-channel snippets",
               "three bands for a four-band model");
  expect_error([&] { image::for_model(gray, 2, false, path); },
               "1 band(s), but the checkpoint was trained on 2-channel snippets",
               "one band for a two-band model");
  expect_error([&] { image::for_model(rgba, 4, true, path); },
               "--grayscale applies to 3-channel models", "--grayscale for a four-band model");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: mic_image_test <fixtures directory>\n";
    return 2;
  }
  try {
    h5::quiet_errors();
    const fs::path fixtures = mic::util::to_path(argv[1]);
    const fs::path scratch = fixtures / "image_test_scratch";
    std::error_code ignored;
    fs::remove_all(scratch, ignored);
    fs::create_directories(scratch);

    check_pillow_files(fixtures);
    check_written_tiffs(scratch);
    check_names(fixtures, scratch);
    check_for_model();

    fs::remove_all(scratch, ignored);
  } catch (const std::exception& error) {
    std::cerr << "mic_image_test: " << error.what() << '\n';
    return 1;
  }
  std::cout << std::format("{} checks, {} failed\n", checks, failures);
  return failures == 0 ? 0 : 1;
}
