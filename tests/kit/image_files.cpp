#include "kit/image_files.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#include <tiffio.h>
#include <turbojpeg.h>
#include <zlib.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>

namespace mic::kit {

namespace {

// stb_image_write hands its output over in pieces.
void append_to(void* context, void* data, int size) {
  auto* out = static_cast<std::vector<std::uint8_t>*>(context);
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  out->insert(out->end(), bytes, bytes + size);
}

void put_be32(std::vector<std::uint8_t>& out, std::uint32_t value) {
  for (int shift = 24; shift >= 0; shift -= 8) {
    out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFFU));
  }
}

void put_le16(std::vector<std::uint8_t>& out, std::uint32_t value) {
  out.push_back(static_cast<std::uint8_t>(value & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((value >> 8) & 0xFFU));
}

void put_le32(std::vector<std::uint8_t>& out, std::uint32_t value) {
  put_le16(out, value & 0xFFFFU);
  put_le16(out, value >> 16);
}

// A PNG chunk: length, type, data, and the CRC-32 of type and data.
void chunk(std::vector<std::uint8_t>& out, const char (&type)[5],
           const std::vector<std::uint8_t>& data) {
  put_be32(out, static_cast<std::uint32_t>(data.size()));
  const std::size_t start = out.size();
  out.insert(out.end(), type, type + 4);
  out.insert(out.end(), data.begin(), data.end());
  const uLong crc = crc32(crc32(0L, Z_NULL, 0), out.data() + start,
                          static_cast<uInt>(out.size() - start));
  put_be32(out, static_cast<std::uint32_t>(crc));
}

int samples_per_pixel(PngColour colour) {
  switch (colour) {
    case PngColour::rgb:
      return 3;
    case PngColour::grey_alpha:
      return 2;
    case PngColour::rgba:
      return 4;
    default:
      return 1;
  }
}

std::uint8_t paeth(int a, int b, int c) {
  const int p = a + b - c;
  const int pa = std::abs(p - a);
  const int pb = std::abs(p - b);
  const int pc = std::abs(p - c);
  if (pa <= pb && pa <= pc) {
    return static_cast<std::uint8_t>(a);
  }
  return static_cast<std::uint8_t>(pb <= pc ? b : c);
}

}  // namespace

// ---- PNG ----------------------------------------------------------------------------

std::vector<std::uint8_t> png_stb(const std::vector<std::uint8_t>& pixels, int width,
                                  int height, int channels) {
  std::vector<std::uint8_t> out;
  if (pixels.size() != static_cast<std::size_t>(width) * height * channels ||
      stbi_write_png_to_func(append_to, &out, width, height, channels, pixels.data(),
                             width * channels) == 0) {
    throw std::runtime_error("stb_image_write could not write the PNG");
  }
  return out;
}

std::vector<std::uint8_t> png_file(const PngImage& image) {
  const int spp = samples_per_pixel(image.colour);
  const int depth = image.bit_depth;
  const bool palette = image.colour == PngColour::palette;
  const bool depth_ok = depth == 1 || depth == 2 || depth == 4 || depth == 8 ||
                        (depth == 16 && !palette);
  const std::size_t count = static_cast<std::size_t>(image.width) * image.height * spp;
  if (!depth_ok || image.samples.size() != count || (palette && image.palette.empty()) ||
      image.palette.size() > 256 || image.transparency.size() > image.palette.size()) {
    throw std::invalid_argument("png_file: the image does not describe a PNG");
  }
  const auto limit = palette ? image.palette.size() : (std::size_t{1} << depth);
  for (const std::uint16_t value : image.samples) {
    if (value >= limit) {
      throw std::invalid_argument("png_file: a sample out of range");
    }
  }

  // The rows as the file holds them before filtering: samples packed from
  // the high bits down, 16-bit samples big-endian, each row whole bytes.
  const std::size_t bits_per_pixel = static_cast<std::size_t>(spp) * depth;
  const std::size_t row_bytes = (image.width * bits_per_pixel + 7) / 8;
  std::vector<std::uint8_t> raw(row_bytes * image.height, 0);
  const std::size_t row_samples = static_cast<std::size_t>(image.width) * spp;
  for (std::size_t y = 0; y < image.height; ++y) {
    std::uint8_t* row = raw.data() + y * row_bytes;
    for (std::size_t i = 0; i < row_samples; ++i) {
      const std::uint16_t value = image.samples[y * row_samples + i];
      if (depth == 16) {
        row[2 * i] = static_cast<std::uint8_t>(value >> 8);
        row[2 * i + 1] = static_cast<std::uint8_t>(value & 0xFFU);
      } else if (depth == 8) {
        row[i] = static_cast<std::uint8_t>(value);
      } else {
        const std::size_t bit = i * static_cast<std::size_t>(depth);
        const auto shift = static_cast<int>(8 - depth - static_cast<int>(bit % 8));
        row[bit / 8] = static_cast<std::uint8_t>(row[bit / 8] | (value << shift));
      }
    }
  }

  // Row y under filter y mod 5 (none, sub, up, average, Paeth), so that a
  // reader meets every filter at every depth. "Before" is a whole pixel back,
  // or a byte for pixels smaller than one.
  const std::size_t back = std::max<std::size_t>(1, bits_per_pixel / 8);
  std::vector<std::uint8_t> filtered;
  filtered.reserve((row_bytes + 1) * image.height);
  const std::vector<std::uint8_t> zeros(row_bytes, 0);
  for (std::size_t y = 0; y < image.height; ++y) {
    const std::uint8_t* row = raw.data() + y * row_bytes;
    const std::uint8_t* above = y == 0 ? zeros.data() : raw.data() + (y - 1) * row_bytes;
    const auto filter = static_cast<std::uint8_t>(y % 5);
    filtered.push_back(filter);
    for (std::size_t i = 0; i < row_bytes; ++i) {
      const int a = i >= back ? row[i - back] : 0;
      const int b = above[i];
      const int c = i >= back ? above[i - back] : 0;
      int predicted = 0;
      switch (filter) {
        case 1:
          predicted = a;
          break;
        case 2:
          predicted = b;
          break;
        case 3:
          predicted = (a + b) / 2;
          break;
        case 4:
          predicted = paeth(a, b, c);
          break;
        default:
          break;
      }
      filtered.push_back(static_cast<std::uint8_t>((row[i] - predicted) & 0xFF));
    }
  }

  uLongf packed_size = compressBound(static_cast<uLong>(filtered.size()));
  std::vector<std::uint8_t> packed(packed_size);
  if (compress2(packed.data(), &packed_size, filtered.data(), static_cast<uLong>(filtered.size()),
                9) != Z_OK) {
    throw std::runtime_error("png_file: zlib could not compress the rows");
  }
  packed.resize(packed_size);

  std::vector<std::uint8_t> out = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  std::vector<std::uint8_t> header;
  put_be32(header, image.width);
  put_be32(header, image.height);
  header.push_back(static_cast<std::uint8_t>(depth));
  header.push_back(static_cast<std::uint8_t>(image.colour));
  header.insert(header.end(), {0, 0, 0});  // deflate, adaptive filters, no interlace
  chunk(out, "IHDR", header);
  if (!image.palette.empty()) {
    std::vector<std::uint8_t> colours;
    for (const Rgb& colour : image.palette) {
      colours.insert(colours.end(), colour.begin(), colour.end());
    }
    chunk(out, "PLTE", colours);
  }
  if (!image.transparency.empty()) {
    chunk(out, "tRNS", image.transparency);
  }
  // The stream in several IDAT chunks, which a reader must join.
  constexpr std::size_t kPiece = 1000;
  for (std::size_t at = 0; at < packed.size(); at += kPiece) {
    const auto end = packed.begin() + static_cast<std::ptrdiff_t>(
                                          std::min(packed.size(), at + kPiece));
    chunk(out, "IDAT", std::vector<std::uint8_t>(packed.begin() + static_cast<std::ptrdiff_t>(at),
                                                 end));
  }
  chunk(out, "IEND", {});
  return out;
}

// ---- BMP ----------------------------------------------------------------------------

std::vector<std::uint8_t> bmp_stb_rgb(const std::vector<std::uint8_t>& rgb, int width,
                                      int height) {
  std::vector<std::uint8_t> out;
  if (rgb.size() != static_cast<std::size_t>(width) * height * 3 ||
      stbi_write_bmp_to_func(append_to, &out, width, height, 3, rgb.data()) == 0) {
    throw std::runtime_error("stb_image_write could not write the BMP");
  }
  return out;
}

std::vector<std::uint8_t> bmp_file_8bit(const std::vector<std::uint8_t>& indices, int width,
                                        int height, const std::vector<Rgb>& palette) {
  if (indices.size() != static_cast<std::size_t>(width) * height || palette.empty() ||
      palette.size() > 256 ||
      std::any_of(indices.begin(), indices.end(),
                  [&](std::uint8_t index) { return index >= palette.size(); })) {
    throw std::invalid_argument("bmp_file_8bit: the image does not describe a BMP");
  }
  const auto stride = static_cast<std::uint32_t>((width + 3) / 4 * 4);
  const auto colours = static_cast<std::uint32_t>(palette.size());
  const std::uint32_t offset = 14 + 40 + 4 * colours;
  const std::uint32_t data_size = stride * static_cast<std::uint32_t>(height);

  std::vector<std::uint8_t> out = {'B', 'M'};
  put_le32(out, offset + data_size);  // the file's size
  put_le32(out, 0);                   // reserved
  put_le32(out, offset);              // where the pixels start
  put_le32(out, 40);                  // BITMAPINFOHEADER
  put_le32(out, static_cast<std::uint32_t>(width));
  put_le32(out, static_cast<std::uint32_t>(height));  // positive: the bottom row first
  put_le16(out, 1);                                   // planes
  put_le16(out, 8);                                   // bits a pixel
  put_le32(out, 0);                                   // BI_RGB: not compressed
  put_le32(out, data_size);
  put_le32(out, 2835);  // 72 dots an inch, both ways
  put_le32(out, 2835);
  put_le32(out, colours);  // colours used
  put_le32(out, colours);  // colours that matter
  for (const Rgb& colour : palette) {
    out.insert(out.end(), {colour[2], colour[1], colour[0], 0});  // blue, green, red
  }
  for (int y = height - 1; y >= 0; --y) {
    const auto row = indices.begin() + static_cast<std::ptrdiff_t>(y) * width;
    out.insert(out.end(), row, row + width);
    out.insert(out.end(), stride - static_cast<std::uint32_t>(width), 0);
  }
  return out;
}

// ---- JPEG ---------------------------------------------------------------------------

std::vector<std::uint8_t> jpeg_file(const std::vector<std::uint8_t>& pixels, int width,
                                    int height, JpegPixels kind, const JpegOptions& options) {
  const int bytes = kind == JpegPixels::grey ? 1 : (kind == JpegPixels::rgb ? 3 : 4);
  if (pixels.size() != static_cast<std::size_t>(width) * height * bytes) {
    throw std::invalid_argument("jpeg_file: the pixels do not fill the image");
  }
  struct Encoder {
    tjhandle handle = tj3Init(TJINIT_COMPRESS);
    Encoder() = default;
    Encoder(const Encoder&) = delete;
    Encoder& operator=(const Encoder&) = delete;
    ~Encoder() { tj3Destroy(handle); }
  } const encoder;
  if (encoder.handle == nullptr) {
    throw std::runtime_error("TurboJPEG did not start");
  }
  const int format =
      kind == JpegPixels::grey ? TJPF_GRAY : (kind == JpegPixels::rgb ? TJPF_RGB : TJPF_CMYK);
  const int subsampling = kind == JpegPixels::grey
                              ? TJSAMP_GRAY
                              : (options.subsample ? TJSAMP_420 : TJSAMP_444);
  const bool set = tj3Set(encoder.handle, TJPARAM_QUALITY, options.quality) == 0 &&
                   tj3Set(encoder.handle, TJPARAM_SUBSAMP, subsampling) == 0 &&
                   tj3Set(encoder.handle, TJPARAM_PROGRESSIVE, options.progressive ? 1 : 0) == 0 &&
                   (kind != JpegPixels::cmyk ||
                    tj3Set(encoder.handle, TJPARAM_COLORSPACE, TJCS_CMYK) == 0);
  unsigned char* jpeg = nullptr;
  std::size_t size = 0;
  if (!set || tj3Compress8(encoder.handle, pixels.data(), width, 0, height, format, &jpeg,
                           &size) != 0) {
    tj3Free(jpeg);
    throw std::runtime_error(
        std::format("TurboJPEG could not write the JPEG: {}", tj3GetErrorStr(encoder.handle)));
  }
  std::vector<std::uint8_t> out(jpeg, jpeg + size);
  tj3Free(jpeg);
  return out;
}

// ---- TIFF ---------------------------------------------------------------------------

void write_tiff(const fs::path& path, const TiffImage& image) {
  struct Closer {
    void operator()(TIFF* tiff) const noexcept { TIFFClose(tiff); }
  };
#ifdef _WIN32
  const std::unique_ptr<TIFF, Closer> owner(TIFFOpenW(path.c_str(), "w"));
#else
  const std::unique_ptr<TIFF, Closer> owner(TIFFOpen(path.c_str(), "w"));
#endif
  TIFF* tiff = owner.get();
  if (tiff == nullptr) {
    throw std::runtime_error("cannot create " + to_utf8(path));
  }
  const auto failed = [&](const char* step) {
    return std::runtime_error(std::format("{}: {} failed", to_utf8(path), step));
  };
  const std::size_t row_bytes =
      (static_cast<std::size_t>(image.width) * image.samples * image.bits + 7) / 8;
  if (image.data.size() != row_bytes * image.height) {
    throw std::invalid_argument(to_utf8(path) + ": the data does not fill the image");
  }

  bool ok = TIFFSetField(tiff, TIFFTAG_IMAGEWIDTH, image.width) == 1 &&
            TIFFSetField(tiff, TIFFTAG_IMAGELENGTH, image.height) == 1 &&
            TIFFSetField(tiff, TIFFTAG_BITSPERSAMPLE, static_cast<int>(image.bits)) == 1 &&
            TIFFSetField(tiff, TIFFTAG_SAMPLESPERPIXEL, static_cast<int>(image.samples)) == 1 &&
            TIFFSetField(tiff, TIFFTAG_SAMPLEFORMAT, static_cast<int>(image.sample_format)) == 1 &&
            TIFFSetField(tiff, TIFFTAG_PLANARCONFIG, static_cast<int>(PLANARCONFIG_CONTIG)) == 1 &&
            TIFFSetField(tiff, TIFFTAG_ORIENTATION, static_cast<int>(ORIENTATION_TOPLEFT)) == 1 &&
            TIFFSetField(tiff, TIFFTAG_COMPRESSION, static_cast<int>(image.compression)) == 1 &&
            TIFFSetField(tiff, TIFFTAG_PHOTOMETRIC,
                         static_cast<int>(image.ycbcr ? PHOTOMETRIC_YCBCR : image.photometric)) ==
                1 &&
            TIFFSetField(tiff, TIFFTAG_ROWSPERSTRIP, image.rows_per_strip) == 1;
  if (image.alpha > 0) {
    const std::vector<std::uint16_t> extra(image.alpha,
                                           static_cast<std::uint16_t>(EXTRASAMPLE_UNASSALPHA));
    ok = ok && TIFFSetField(tiff, TIFFTAG_EXTRASAMPLES, static_cast<int>(extra.size()),
                            extra.data()) == 1;
  }
  if (image.ink_set != 0) {
    ok = ok && TIFFSetField(tiff, TIFFTAG_INKSET, static_cast<int>(image.ink_set)) == 1;
  }
  if (!image.colormap.empty()) {
    const std::size_t size = std::size_t{1} << image.bits;
    if (image.colormap.size() != 3 * size) {
      throw std::invalid_argument(to_utf8(path) + ": a colour map of the wrong size");
    }
    ok = ok && TIFFSetField(tiff, TIFFTAG_COLORMAP, image.colormap.data(),
                            image.colormap.data() + size, image.colormap.data() + 2 * size) == 1;
  }
  if (image.compression == COMPRESSION_JPEG) {
    ok = ok && TIFFSetField(tiff, TIFFTAG_JPEGQUALITY, image.jpeg_quality) == 1;
    if (image.ycbcr) {  // set after the photometric tag: RGB in, YCbCr stored
      ok = ok && TIFFSetField(tiff, TIFFTAG_JPEGCOLORMODE,
                              static_cast<int>(JPEGCOLORMODE_RGB)) == 1;
    }
  }
  if (!ok) {
    throw failed("TIFFSetField");
  }

  std::vector<std::uint8_t> strip(row_bytes * image.rows_per_strip);
  for (std::uint32_t top = 0, index = 0; top < image.height;
       top += image.rows_per_strip, ++index) {
    const std::size_t rows = std::min(image.rows_per_strip, image.height - top);
    std::copy_n(image.data.begin() + static_cast<std::ptrdiff_t>(top * row_bytes),
                rows * row_bytes, strip.begin());
    if (TIFFWriteEncodedStrip(tiff, index, strip.data(),
                              static_cast<tmsize_t>(rows * row_bytes)) < 0) {
      throw failed("TIFFWriteEncodedStrip");
    }
  }
  if (TIFFWriteDirectory(tiff) != 1) {
    throw failed("TIFFWriteDirectory");
  }
}

}  // namespace mic::kit
