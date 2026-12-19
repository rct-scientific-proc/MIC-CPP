#include "image/image.h"

#include "util/path.h"

#define STBI_NO_STDIO
#include <stb_image.h>
#include <tiffio.h>
#include <turbojpeg.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <utility>

namespace mic::image {

namespace {

using data::PixelType;
using FileBytes = std::vector<unsigned char>;

Scene make_scene(std::int64_t width, std::int64_t height, std::int64_t channels,
                 PixelType type) {
  Scene scene;
  scene.width = width;
  scene.height = height;
  scene.channels = channels;
  scene.type = type;
  scene.pixels.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) *
                      static_cast<std::size_t>(channels) * data::pixel_bytes(type));
  return scene;
}

template <class T>
T load(const std::byte* at) {
  T value;
  std::memcpy(&value, at, sizeof value);
  return value;
}

template <class T>
void save(std::byte* at, T value) {
  std::memcpy(at, &value, sizeof value);
}

// ---- what kind of file ----------------------------------------------------------

enum class Kind { png, jpeg, bmp, tiff, unknown };

Kind sniff(const std::array<unsigned char, 8>& head, std::size_t length) {
  const auto starts = [&](std::initializer_list<unsigned char> magic) {
    return length >= magic.size() && std::equal(magic.begin(), magic.end(), head.begin());
  };
  if (starts({0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A})) {
    return Kind::png;
  }
  if (starts({0xFF, 0xD8, 0xFF})) {
    return Kind::jpeg;
  }
  // classic TIFF and BigTIFF, in either byte order
  if (starts({'I', 'I', 0x2A, 0x00}) || starts({'M', 'M', 0x00, 0x2A}) ||
      starts({'I', 'I', 0x2B, 0x00}) || starts({'M', 'M', 0x00, 0x2B})) {
    return Kind::tiff;
  }
  if (starts({'B', 'M'})) {
    return Kind::bmp;
  }
  return Kind::unknown;
}

FileBytes read_file(const std::string& path) {
  std::ifstream in(util::to_path(path), std::ios::binary | std::ios::ate);
  if (!in) {
    throw Error(std::format("{}: cannot open the file", path));
  }
  const std::streamoff size = in.tellg();
  in.seekg(0);
  FileBytes bytes(static_cast<std::size_t>(std::max<std::streamoff>(size, 0)));
  in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  if (!in) {
    throw Error(std::format("{}: cannot read the file", path));
  }
  return bytes;
}

// ---- PNG and BMP (and the JPEGs libjpeg-turbo's simple interface leaves out) ------

Scene read_stb(const FileBytes& file, const std::string& path) {
  if (file.size() > static_cast<std::size_t>(INT_MAX)) {
    throw Error(std::format("{}: the file is larger than 2 GB, which this decoder cannot take",
                            path));
  }
  const int length = static_cast<int>(file.size());
  int width = 0;
  int height = 0;
  int channels = 0;
  const bool deep = stbi_is_16_bit_from_memory(file.data(), length) != 0;
  void* decoded = deep ? static_cast<void*>(stbi_load_16_from_memory(file.data(), length, &width,
                                                                     &height, &channels, 0))
                       : static_cast<void*>(stbi_load_from_memory(file.data(), length, &width,
                                                                  &height, &channels, 0));
  if (decoded == nullptr) {
    throw Error(std::format("{}: cannot decode the image ({})", path, stbi_failure_reason()));
  }
  const std::unique_ptr<void, void (*)(void*)> owner(decoded, stbi_image_free);
  Scene scene = make_scene(width, height, channels, deep ? PixelType::uint16 : PixelType::uint8);
  std::memcpy(scene.pixels.data(), decoded, scene.pixels.size());
  return scene;
}

// ---- JPEG ----------------------------------------------------------------------------

Scene read_jpeg(const FileBytes& file, const std::string& path) {
  struct Decoder {
    tjhandle handle = tjInitDecompress();
    Decoder() = default;
    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;
    ~Decoder() {
      if (handle != nullptr) {
        tjDestroy(handle);
      }
    }
  } const decoder;
  if (decoder.handle == nullptr) {
    throw Error(std::format("{}: the JPEG decoder did not start", path));
  }
  const auto size = static_cast<unsigned long>(file.size());
  int width = 0;
  int height = 0;
  int subsampling = 0;
  int colorspace = 0;
  if (tjDecompressHeader3(decoder.handle, file.data(), size, &width, &height, &subsampling,
                          &colorspace) != 0) {
    throw Error(std::format("{}: not a JPEG this program reads ({})", path,
                            tjGetErrorStr2(decoder.handle)));
  }
  if (colorspace == TJCS_CMYK || colorspace == TJCS_YCCK) {
    return read_stb(file, path);  // four inks: stb converts those to RGB
  }
  const bool gray = colorspace == TJCS_GRAY;
  Scene scene = make_scene(width, height, gray ? 1 : 3, PixelType::uint8);
  // The accurate inverse DCT and smooth chroma upsampling: libjpeg's defaults,
  // and so what Pillow decodes with.
  const int status = tjDecompress2(decoder.handle, file.data(), size,
                                   reinterpret_cast<unsigned char*>(scene.pixels.data()), width,
                                   0, height, gray ? TJPF_GRAY : TJPF_RGB, TJFLAG_ACCURATEDCT);
  if (status != 0) {
    const std::string why = tjGetErrorStr2(decoder.handle);
    if (tjGetErrorCode(decoder.handle) != TJERR_WARNING) {
      throw Error(std::format("{}: cannot decode the JPEG ({})", path, why));
    }
    // A warning leaves a picture - but when it says the data ran out, a
    // picture whose rest is grey, which would be scored as if it were whole.
    // Pillow refuses such a file as well.
    if (why.find("remature end") != std::string::npos) {
      throw Error(std::format("{}: the JPEG is cut short ({})", path, why));
    }
  }
  return scene;
}

// ---- TIFF ----------------------------------------------------------------------------

struct TiffCloser {
  void operator()(TIFF* tiff) const noexcept { TIFFClose(tiff); }
};
using TiffHandle = std::unique_ptr<TIFF, TiffCloser>;

// libtiff reports through these. The first error is kept for the message;
// warnings (unknown tags, mostly - every GeoTIFF has some) are dropped.
int keep_tiff_error(TIFF* /*tiff*/, void* user, const char* /*module*/, const char* format,
                    va_list arguments) {
  auto* text = static_cast<std::string*>(user);
  if (text != nullptr && text->empty()) {
    std::array<char, 512> buffer{};
    std::vsnprintf(buffer.data(), buffer.size(), format, arguments);
    *text = buffer.data();
  }
  return 1;
}

int drop_tiff_warning(TIFF* /*tiff*/, void* /*user*/, const char* /*module*/,
                      const char* /*format*/, va_list /*arguments*/) {
  return 1;
}

TiffHandle open_tiff(const std::string& path, std::string* problem) {
  TIFFOpenOptions* options = TIFFOpenOptionsAlloc();
  if (options == nullptr) {
    throw Error(std::format("{}: out of memory opening the TIFF", path));
  }
  TIFFOpenOptionsSetErrorHandlerExtR(options, keep_tiff_error, problem);
  TIFFOpenOptionsSetWarningHandlerExtR(options, drop_tiff_warning, nullptr);
#ifdef _WIN32
  TIFF* tiff = TIFFOpenWExt(util::to_path(path).c_str(), "r", options);
#else
  TIFF* tiff = TIFFOpenExt(path.c_str(), "r", options);
#endif
  TIFFOpenOptionsFree(options);
  if (tiff == nullptr) {
    throw Error(std::format("{}: cannot open the TIFF{}", path,
                            problem->empty() ? "" : " (" + *problem + ")"));
  }
  return TiffHandle(tiff);
}

// How one sample is stored in a decoded strip or tile, and what it becomes.
struct Samples {
  std::uint16_t bits = 8;                    // 8, 16, 32 or 64
  std::uint16_t format = SAMPLEFORMAT_UINT;  // UINT, INT or IEEEFP
  bool invert = false;                       // min-is-white
  PixelType out = PixelType::uint8;
};

std::uint16_t clip16(long long value) {
  return static_cast<std::uint16_t>(std::clamp<long long>(value, 0, 65535));
}

std::uint16_t clip16(unsigned long long value) {
  return static_cast<std::uint16_t>(std::min<unsigned long long>(value, 65535));
}

std::uint16_t integer_sample(const std::byte* at, const Samples& samples) {
  const bool is_signed = samples.format == SAMPLEFORMAT_INT;
  switch (samples.bits) {
    case 16:
      return is_signed ? clip16(static_cast<long long>(load<std::int16_t>(at)))
                       : load<std::uint16_t>(at);
    case 32:
      return is_signed ? clip16(static_cast<long long>(load<std::int32_t>(at)))
                       : clip16(static_cast<unsigned long long>(load<std::uint32_t>(at)));
    default:
      return is_signed ? clip16(static_cast<long long>(load<std::int64_t>(at)))
                       : clip16(static_cast<unsigned long long>(load<std::uint64_t>(at)));
  }
}

// Copies `count` samples into the scene, the first at `out` and each next one
// `step` values further on (1 for chunky data, the band count for one plane).
void store(const std::byte* in, std::size_t count, const Samples& samples, std::byte* out,
           std::size_t step) {
  const std::size_t in_bytes = samples.bits / 8U;
  switch (samples.out) {
    case PixelType::uint8: {
      const bool is_signed = samples.format == SAMPLEFORMAT_INT;
      if (!samples.invert && !is_signed && step == 1) {
        std::memcpy(out, in, count);
        return;
      }
      for (std::size_t i = 0; i < count; ++i) {
        auto value = load<std::uint8_t>(in + i);
        if (is_signed && value > 127) {
          value = 0;  // a negative int8
        }
        save<std::uint8_t>(out + i * step,
                           samples.invert ? static_cast<std::uint8_t>(255 - value) : value);
      }
      return;
    }
    case PixelType::uint16:
      for (std::size_t i = 0; i < count; ++i) {
        const std::uint16_t value = integer_sample(in + i * in_bytes, samples);
        save<std::uint16_t>(out + i * step * 2,
                            samples.invert ? static_cast<std::uint16_t>(65535 - value) : value);
      }
      return;
    default:
      for (std::size_t i = 0; i < count; ++i) {
        const float value = samples.bits == 32
                                ? load<float>(in + i * in_bytes)
                                : static_cast<float>(load<double>(in + i * in_bytes));
        save<float>(out + i * step * 4, value);
      }
      return;
  }
}

[[noreturn]] void tiff_failed(const std::string& path, const std::string& problem) {
  throw Error(std::format("{}: cannot read the TIFF's pixels{}", path,
                          problem.empty() ? "" : " (" + problem + ")"));
}

// Strips or tiles decoded by libtiff and copied over sample by sample: no
// colour conversion, every band kept.
Scene read_tiff_samples(TIFF* tiff, const std::string& path, const std::string& problem,
                        std::uint32_t width, std::uint32_t height, std::uint16_t bands,
                        bool planar, const Samples& samples) {
  Scene scene = make_scene(width, height, bands, samples.out);
  const std::size_t in_bytes = samples.bits / 8U;
  const std::size_t out_bytes = data::pixel_bytes(samples.out);
  // values of one row of the scene, and of one row as a strip or tile holds it
  const std::size_t scene_row = static_cast<std::size_t>(width) * bands;
  const std::size_t planes = planar ? bands : 1U;
  const std::size_t per_pixel = planar ? 1U : bands;
  const std::size_t step = planar ? bands : 1U;
  const auto target = [&](std::size_t row, std::size_t column, std::size_t plane) {
    return scene.pixels.data() + ((row * scene_row) + (column * bands) + plane) * out_bytes;
  };

  if (TIFFIsTiled(tiff) != 0) {
    std::uint32_t tile_width = 0;
    std::uint32_t tile_height = 0;
    TIFFGetField(tiff, TIFFTAG_TILEWIDTH, &tile_width);
    TIFFGetField(tiff, TIFFTAG_TILELENGTH, &tile_height);
    const tmsize_t tile_size = TIFFTileSize(tiff);
    if (tile_width == 0 || tile_height == 0 || tile_size <= 0 ||
        static_cast<std::size_t>(tile_size) <
            static_cast<std::size_t>(tile_width) * tile_height * per_pixel * in_bytes) {
      tiff_failed(path, problem.empty() ? "its tile size makes no sense" : problem);
    }
    std::vector<std::byte> tile(static_cast<std::size_t>(tile_size));
    // Counted in 64 bits: a position near the top of 32 bits plus a tile
    // would come round to the start again, and the loop never end.
    for (std::size_t plane = 0; plane < planes; ++plane) {
      for (std::uint64_t top = 0; top < height; top += tile_height) {
        for (std::uint64_t left = 0; left < width; left += tile_width) {
          const std::uint32_t index =
              TIFFComputeTile(tiff, static_cast<std::uint32_t>(left),
                              static_cast<std::uint32_t>(top), 0,
                              static_cast<std::uint16_t>(plane));
          if (TIFFReadEncodedTile(tiff, index, tile.data(), tile_size) < 0) {
            tiff_failed(path, problem);
          }
          const auto rows = static_cast<std::size_t>(std::min<std::uint64_t>(tile_height, height - top));
          const auto columns =
              static_cast<std::size_t>(std::min<std::uint64_t>(tile_width, width - left));
          for (std::size_t row = 0; row < rows; ++row) {
            store(tile.data() + row * tile_width * per_pixel * in_bytes, columns * per_pixel,
                  samples, target(top + row, left, plane), step);
          }
        }
      }
    }
    return scene;
  }

  std::uint32_t rows_per_strip = 0;
  TIFFGetFieldDefaulted(tiff, TIFFTAG_ROWSPERSTRIP, &rows_per_strip);
  rows_per_strip = std::clamp<std::uint32_t>(rows_per_strip, 1, height);
  const tmsize_t strip_size = TIFFStripSize(tiff);
  if (strip_size <= 0) {
    tiff_failed(path, problem.empty() ? "its strip size makes no sense" : problem);
  }
  std::vector<std::byte> strip(static_cast<std::size_t>(strip_size));
  for (std::size_t plane = 0; plane < planes; ++plane) {
    for (std::uint64_t top = 0; top < height; top += rows_per_strip) {
      const auto rows =
          static_cast<std::size_t>(std::min<std::uint64_t>(rows_per_strip, height - top));
      const std::size_t values = rows * width * per_pixel;
      const std::uint32_t index = TIFFComputeStrip(tiff, static_cast<std::uint32_t>(top),
                                                   static_cast<std::uint16_t>(plane));
      const tmsize_t got = TIFFReadEncodedStrip(tiff, index, strip.data(), strip_size);
      if (got < 0) {
        tiff_failed(path, problem);
      }
      if (static_cast<std::size_t>(got) < values * in_bytes) {
        tiff_failed(path, "a strip is shorter than its rows");
      }
      store(strip.data(), values, samples, target(top, 0, plane), step);
    }
  }
  return scene;
}

// Everything else libtiff can turn into a picture: palettes, bilevel and
// 2- and 4-bit images, CMYK, Lab, YCbCr. Comes out as 8-bit RGB.
Scene read_tiff_as_rgb(TIFF* tiff, const std::string& path, std::uint32_t width,
                       std::uint32_t height) {
  std::array<char, 1024> message{};
  if (TIFFRGBAImageOK(tiff, message.data()) == 0) {
    throw Error(std::format("{}: not a TIFF this program reads ({})", path, message.data()));
  }
  TIFFRGBAImage image;
  if (TIFFRGBAImageBegin(&image, tiff, 1, message.data()) == 0) {
    throw Error(std::format("{}: cannot read the TIFF ({})", path, message.data()));
  }
  image.req_orientation = ORIENTATION_TOPLEFT;
  std::vector<std::uint32_t> raster(static_cast<std::size_t>(width) * height);
  const int read = TIFFRGBAImageGet(&image, raster.data(), width, height);
  TIFFRGBAImageEnd(&image);
  if (read == 0) {
    throw Error(std::format("{}: cannot read the TIFF's pixels", path));
  }
  Scene scene = make_scene(width, height, 3, PixelType::uint8);
  std::byte* out = scene.pixels.data();
  for (const std::uint32_t pixel : raster) {
    *out++ = static_cast<std::byte>(TIFFGetR(pixel));
    *out++ = static_cast<std::byte>(TIFFGetG(pixel));
    *out++ = static_cast<std::byte>(TIFFGetB(pixel));
  }
  return scene;
}

Scene read_tiff(const std::string& path) {
  std::string problem;  // outlives the handle: libtiff writes its errors here
  const TiffHandle tiff = open_tiff(path, &problem);

  std::uint32_t width = 0;
  std::uint32_t height = 0;
  if (TIFFGetField(tiff.get(), TIFFTAG_IMAGEWIDTH, &width) == 0 ||
      TIFFGetField(tiff.get(), TIFFTAG_IMAGELENGTH, &height) == 0 || width == 0 ||
      height == 0) {
    throw Error(std::format("{}: the TIFF does not give its size", path));
  }
  std::uint16_t bits = 1;
  std::uint16_t bands = 1;
  std::uint16_t format = SAMPLEFORMAT_UINT;
  std::uint16_t planar = PLANARCONFIG_CONTIG;
  std::uint16_t compression = COMPRESSION_NONE;
  std::uint16_t photometric = PHOTOMETRIC_MINISBLACK;
  TIFFGetFieldDefaulted(tiff.get(), TIFFTAG_BITSPERSAMPLE, &bits);
  TIFFGetFieldDefaulted(tiff.get(), TIFFTAG_SAMPLESPERPIXEL, &bands);
  TIFFGetFieldDefaulted(tiff.get(), TIFFTAG_SAMPLEFORMAT, &format);
  TIFFGetFieldDefaulted(tiff.get(), TIFFTAG_PLANARCONFIG, &planar);
  TIFFGetFieldDefaulted(tiff.get(), TIFFTAG_COMPRESSION, &compression);
  TIFFGetField(tiff.get(), TIFFTAG_PHOTOMETRIC, &photometric);
  if (format == SAMPLEFORMAT_VOID) {
    format = SAMPLEFORMAT_UINT;  // "untyped data": every writer that says so means unsigned
  }

  // JPEG-compressed colour is stored as YCbCr; libtiff hands back RGB on request.
  if (compression == COMPRESSION_JPEG && photometric == PHOTOMETRIC_YCBCR &&
      planar == PLANARCONFIG_CONTIG) {
    TIFFSetField(tiff.get(), TIFFTAG_JPEGCOLORMODE, JPEGCOLORMODE_RGB);
    photometric = PHOTOMETRIC_RGB;
  }

  const bool whole_bytes = bits == 8 || bits == 16 || bits == 32 || bits == 64;
  const bool is_float = format == SAMPLEFORMAT_IEEEFP;
  const bool is_integer = format == SAMPLEFORMAT_UINT || format == SAMPLEFORMAT_INT;
  const bool plain = photometric == PHOTOMETRIC_MINISBLACK ||
                     photometric == PHOTOMETRIC_MINISWHITE || photometric == PHOTOMETRIC_RGB;
  if (is_float && bits != 32 && bits != 64) {
    throw Error(std::format("{}: {}-bit floating-point TIFFs are not supported", path, bits));
  }
  if (!(whole_bytes && plain && (is_float || is_integer))) {
    return read_tiff_as_rgb(tiff.get(), path, width, height);
  }

  Samples samples;
  samples.bits = bits;
  samples.format = format;
  samples.invert = photometric == PHOTOMETRIC_MINISWHITE && !is_float;
  samples.out = is_float ? PixelType::float32
                         : (bits == 8 ? PixelType::uint8 : PixelType::uint16);
  return read_tiff_samples(tiff.get(), path, problem, width, height, bands,
                           planar == PLANARCONFIG_SEPARATE && bands > 1, samples);
}

// ---- channels ----------------------------------------------------------------------

// The first `keep` channels of every pixel.
Scene first_channels(const Scene& scene, std::int64_t keep) {
  Scene out = make_scene(scene.width, scene.height, keep, scene.type);
  const std::size_t value = data::pixel_bytes(scene.type);
  const std::size_t from = static_cast<std::size_t>(scene.channels) * value;
  const std::size_t to = static_cast<std::size_t>(keep) * value;
  const std::size_t pixels =
      static_cast<std::size_t>(scene.width) * static_cast<std::size_t>(scene.height);
  for (std::size_t i = 0; i < pixels; ++i) {
    std::memcpy(out.pixels.data() + i * to, scene.pixels.data() + i * from, to);
  }
  return out;
}

// Three bands to one: ITU-R 601 luma, in Pillow's fixed-point form for
// integers (its weights sum to 65536).
Scene luma(const Scene& scene) {
  Scene out = make_scene(scene.width, scene.height, 1, scene.type);
  const std::size_t pixels =
      static_cast<std::size_t>(scene.width) * static_cast<std::size_t>(scene.height);
  const std::byte* in = scene.pixels.data();
  std::byte* to = out.pixels.data();
  const auto fixed = [](std::uint64_t r, std::uint64_t g, std::uint64_t b) {
    return (r * 19595U + g * 38470U + b * 7471U + 0x8000U) >> 16U;
  };
  switch (scene.type) {
    case PixelType::uint8:
      for (std::size_t i = 0; i < pixels; ++i) {
        save<std::uint8_t>(to + i, static_cast<std::uint8_t>(fixed(
                                       load<std::uint8_t>(in + i * 3),
                                       load<std::uint8_t>(in + i * 3 + 1),
                                       load<std::uint8_t>(in + i * 3 + 2))));
      }
      break;
    case PixelType::uint16:
      for (std::size_t i = 0; i < pixels; ++i) {
        save<std::uint16_t>(to + i * 2, static_cast<std::uint16_t>(fixed(
                                            load<std::uint16_t>(in + i * 6),
                                            load<std::uint16_t>(in + i * 6 + 2),
                                            load<std::uint16_t>(in + i * 6 + 4))));
      }
      break;
    default:
      for (std::size_t i = 0; i < pixels; ++i) {
        save<float>(to + i * 4, 0.299F * load<float>(in + i * 12) +
                                    0.587F * load<float>(in + i * 12 + 4) +
                                    0.114F * load<float>(in + i * 12 + 8));
      }
      break;
  }
  return out;
}

}  // namespace

const std::vector<std::string>& extensions() {
  static const std::vector<std::string> list = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"};
  return list;
}

bool has_image_extension(std::string_view path) {
  std::string extension = util::to_utf8(util::to_path(path).extension());
  std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  const std::vector<std::string>& list = extensions();
  return std::find(list.begin(), list.end(), extension) != list.end();
}

Scene read(const std::string& path) {
  std::array<unsigned char, 8> head{};
  std::size_t length = 0;
  {
    std::ifstream in(util::to_path(path), std::ios::binary);
    if (!in) {
      throw Error(std::format("{}: cannot open the file", path));
    }
    in.read(reinterpret_cast<char*>(head.data()), static_cast<std::streamsize>(head.size()));
    length = static_cast<std::size_t>(in.gcount());
  }
  switch (sniff(head, length)) {
    case Kind::tiff:
      return read_tiff(path);
    case Kind::jpeg:
      return read_jpeg(read_file(path), path);
    case Kind::png:
    case Kind::bmp:
      return read_stb(read_file(path), path);
    default:
      throw Error(std::format(
          "{}: not an image this program reads (PNG, JPEG, BMP and TIFF are)", path));
  }
}

Scene for_model(Scene scene, int in_channels, bool grayscale, const std::string& path) {
  if (in_channels != 3) {
    if (grayscale) {
      throw Error(std::format(
          "--grayscale applies to 3-channel models; this checkpoint takes {}-band input",
          in_channels));
    }
    if (scene.channels != in_channels) {
      throw Error(std::format(
          "{}: {} band(s), but the checkpoint was trained on {}-channel snippets", path,
          scene.channels, in_channels));
    }
    return scene;
  }
  if (scene.channels == 2 || scene.channels == 4) {
    scene = first_channels(scene, scene.channels - 1);  // the last one is alpha
  }
  if (scene.channels != 1 && scene.channels != 3) {
    throw Error(std::format(
        "{}: {} bands, but the checkpoint takes one-band or three-band images", path,
        scene.channels));
  }
  return grayscale && scene.channels == 3 ? luma(scene) : scene;
}

}  // namespace mic::image
