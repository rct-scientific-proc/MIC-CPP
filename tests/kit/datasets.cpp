// The dataset files: every way mic has to read one, and every way one can be
// broken. Written with h5py's conventions (kit/h5w.h), described from the
// arrays written (kit/snippets.h).
//
//   valid files       every image dtype and band count, contiguous, chunked,
//                     gzip, shuffle, fletcher32, LZF, big-endian, another
//                     writer's column types, one without a test split, one of
//                     five rows; everything a writer may add around the
//                     snippets (u8_extras.h5); references and soft links
//                     (u8_refs.h5)
//   invalid files     one per rule of h5_format.md broken, with the text the
//                     refusal must contain
//   optimize refused  valid files `mic optimize-h5` must still refuse
//   expected.json     {"valid": {name: describe()}, "invalid": {name: text},
//                      "optimize": {"refused": {name: text}}}
#include "kit/h5w.h"
#include "kit/kit.h"
#include "kit/snippets.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace mic::kit {

namespace {

constexpr hsize_t kHeight = 12;  // not square, so a swapped axis shows
constexpr hsize_t kWidth = 10;
const std::vector<std::string> kClasses = {"alpha", "beta", "gamma", "hard_negative"};

// labels, gt and split for n rows, interleaved so that a split's rows are not
// one consecutive run. Every class is present.
void columns(Snippets& s, std::size_t n, Random& rng, bool test_rows = true) {
  s.labels.resize(n);
  s.gt.resize(n);
  s.split.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    s.labels[i] = static_cast<std::uint16_t>(i < kClasses.size() ? i : rng.below(kClasses.size()));
    s.gt[i] = s.labels[i] != kClasses.size() - 1 ? 1 : 0;
    const double u = rng.uniform();
    s.split[i] = static_cast<std::uint8_t>(test_rows ? (u < 0.6 ? 0 : u < 0.8 ? 1 : 2)
                                                     : (u < 0.7 ? 0 : 1));
  }
  s.classes = kClasses;
}

// Random pixels of every value: each a random byte, then turned into the
// type (kit/snippets.h: append_element).
Images pixels(std::size_t n, hsize_t channels, const std::string& dtype, Random& rng,
              bool big_endian = false) {
  Images images{dtype, big_endian, {n, kHeight, kWidth, channels}, {}};
  const std::size_t count = n * kHeight * kWidth * channels;
  images.bytes.reserve(count * images.element_size());
  for (std::size_t i = 0; i < count; ++i) {
    const auto value = static_cast<std::uint8_t>(rng.below(256));
    const auto extra = static_cast<std::uint16_t>(dtype == "uint16" ? rng.below(3) : 0);
    append_element(images.bytes, dtype, value, extra);
  }
  return images;
}

// Images an LZF compressor finds something in - flat areas (long runs),
// tiles (short repeats), ramps, noise (literals), and whole images repeated a
// few rows on (references far back in a chunk). A chunk LZF cannot shrink is
// stored as it is, so random pixels alone would never reach a decoder.
Images structured_pixels(std::size_t n, hsize_t channels, const std::string& dtype,
                         Random& rng) {
  const std::size_t size = kHeight * kWidth * channels;
  std::vector<std::uint8_t> base(n * size);
  const auto at = [&](std::size_t image, hsize_t y, hsize_t x, hsize_t c) -> std::uint8_t& {
    return base[image * size + (y * kWidth + x) * channels + c];
  };
  for (std::size_t i = 0; i < n; ++i) {
    switch (i % 5) {
      case 0: {
        std::fill_n(base.begin() + static_cast<std::ptrdiff_t>(i * size), size,
                    static_cast<std::uint8_t>(rng.below(256)));
        break;
      }
      case 1: {
        std::vector<std::uint8_t> tile(2 * 3 * channels);
        for (std::uint8_t& v : tile) {
          v = static_cast<std::uint8_t>(rng.below(256));
        }
        for (hsize_t y = 0; y < kHeight; ++y) {
          for (hsize_t x = 0; x < kWidth; ++x) {
            for (hsize_t c = 0; c < channels; ++c) {
              at(i, y, x, c) = tile[((y % 2) * 3 + x % 3) * channels + c];
            }
          }
        }
        break;
      }
      case 2: {
        for (hsize_t y = 0; y < kHeight; ++y) {
          for (hsize_t x = 0; x < kWidth; ++x) {
            for (hsize_t c = 0; c < channels; ++c) {
              at(i, y, x, c) = static_cast<std::uint8_t>(x * 255 / (kWidth - 1));
            }
          }
        }
        break;
      }
      case 3: {
        for (std::size_t k = 0; k < size; ++k) {
          base[i * size + k] = static_cast<std::uint8_t>(rng.below(256));
        }
        break;
      }
      default: {
        for (std::size_t k = 0; k < size; ++k) {
          base[i * size + k] = i >= 4 ? base[(i - 4) * size + k] : 7;
        }
        for (hsize_t y = 0; y < 3; ++y) {
          for (hsize_t x = 0; x < kWidth; ++x) {
            for (hsize_t c = 0; c < channels; ++c) {
              at(i, y, x, c) = static_cast<std::uint8_t>(rng.below(256));
            }
          }
        }
        break;
      }
    }
  }
  for (std::size_t i = 19; i < n; i += 23) {  // 16 rows back: thousands of bytes
    std::copy_n(base.begin() + static_cast<std::ptrdiff_t>((i - 16) * size), size,
                base.begin() + static_cast<std::ptrdiff_t>(i * size));
  }
  Images images{dtype, false, {n, kHeight, kWidth, channels}, {}};
  for (const std::uint8_t value : base) {
    append_element(images.bytes, dtype, value);
  }
  return images;
}

h5w::Layout chunks_of(hsize_t images, hsize_t channels) {
  h5w::Layout layout;
  layout.chunk = {images, kHeight, kWidth, channels};
  return layout;
}

struct Expected {
  Json valid = Json::object();
  Json invalid = Json::object();
  Json refused = Json::object();
};

// ---- valid files -------------------------------------------------------------------
void make_valid(const fs::path& out, Random& rng, Expected& expected) {
  struct Spec {
    const char* name;
    hsize_t channels;
    const char* dtype;
    bool big_endian = false;
    std::size_t n = 157;
    bool test_rows = true;
    h5w::Layout layout = {};
    std::function<void(Snippets&)> extra = nullptr;
  };
  const auto rated_and_curated = [&rng](Snippets& s) {
    const std::size_t n = s.labels.size();
    std::vector<std::uint8_t> confidence(n);
    std::vector<std::uint8_t> removed(n);
    for (std::size_t i = 0; i < n; ++i) {
      confidence[i] = s.gt[i] != 0 ? static_cast<std::uint8_t>(rng.below(6)) : 0;
    }
    for (std::size_t i = 0; i < n; ++i) {
      removed[i] = i >= kClasses.size() && rng.chance(0.1) ? 1 : 0;
    }
    s.confidence = confidence;
    s.removed = removed;
  };
  h5w::Layout gzip_1 = chunks_of(1, 3);
  gzip_1.gzip = 4;
  h5w::Layout gzip_shuffle_16 = chunks_of(16, 1);
  gzip_shuffle_16.gzip = 4;
  gzip_shuffle_16.shuffle = true;
  h5w::Layout f16_gzip = chunks_of(1, 3);
  f16_gzip.gzip = 1;
  h5w::Layout fletcher = chunks_of(4, 3);
  fletcher.fletcher32 = true;

  const std::vector<Spec> specs = {
      {"u8_rgb.h5", 3, "uint8", false, 157, true, {}, rated_and_curated},
      {"u8_gray.h5", 1, "uint8"},
      {"u16_2band.h5", 2, "uint16"},
      {"f16_rgb.h5", 3, "float16"},
      {"f32_4band.h5", 4, "float32"},
      {"u8_rgb_gzip.h5", 3, "uint8", false, 157, true, gzip_1},
      {"u16_gzip_shuffle_16.h5", 1, "uint16", false, 157, true, gzip_shuffle_16},
      {"f16_gzip.h5", 3, "float16", false, 157, true, f16_gzip},
      {"f32_chunked.h5", 3, "float32", false, 157, true, chunks_of(8, 3)},
      {"u8_fletcher32.h5", 3, "uint8", false, 157, true, fletcher},
      {"u16_big_endian.h5", 3, "uint16", true},
      {"f32_big_endian.h5", 1, "float32", true},
      {"u8_other_writer.h5", 3, "uint8"},
      {"u8_no_test_split.h5", 3, "uint8", false, 157, false},
      {"u8_one_row_batches.h5", 3, "uint8", false, 5},
  };
  for (const Spec& spec : specs) {
    Snippets s;
    columns(s, spec.n, rng, spec.test_rows);
    s.images = pixels(spec.n, spec.channels, spec.dtype, rng, spec.big_endian);
    s.layout = spec.layout;
    if (spec.extra) {
      spec.extra(s);
    }
    const fs::path path = out / spec.name;
    write_snippets(path, s);
    if (std::string(spec.name) == "u8_other_writer.h5") {
      // Another writer's conventions: fixed-length class names, gt as 0/1
      // bytes, wider integers than the format asks for.
      const h5w::File file = h5w::reopen(to_utf8(path));
      for (const char* name : {"classes", "gt", "labels", "split"}) {
        h5w::remove(file.get(), name);
      }
      h5w::fixed_texts(file.get(), "classes", kClasses, 13);
      h5w::numbers(file.get(), "gt", s.gt);
      h5w::numbers(file.get(), "labels",
                   std::vector<std::int64_t>(s.labels.begin(), s.labels.end()));
      h5w::numbers(file.get(), "split", std::vector<std::int32_t>(s.split.begin(), s.split.end()));
    }
    expected.valid[spec.name] = describe(s);
  }
}

// ---- invalid files ----------------------------------------------------------------------
void make_invalid(const fs::path& out, Random& rng, Expected& expected) {
  const std::size_t n = 40;
  const auto base = [&](const std::string& name, const std::string& error,
                        const std::function<void(Snippets&)>& change_images,
                        const std::function<void(hid_t, Snippets&)>& mutate,
                        const std::vector<std::string>& classes = kClasses) {
    Snippets s;
    columns(s, n, rng);
    s.classes = classes;
    s.images = pixels(n, 3, "uint8", rng);
    if (change_images) {
      change_images(s);
    }
    const fs::path path = out / name;
    write_snippets(path, s);
    if (mutate) {
      const h5w::File file = h5w::reopen(to_utf8(path));
      mutate(file.get(), s);
    }
    expected.invalid[name] = error;
  };
  const auto images_of = [&rng](const std::string& dtype) {
    return [&rng, dtype](Snippets& s) { s.images = pixels(40, 3, dtype, rng); };
  };

  base("bad_missing_gt.h5", "missing dataset 'gt'", nullptr,
       [](hid_t f, Snippets&) { h5w::remove(f, "gt"); });
  base("bad_labels_length.h5", "'labels' length 39 != images length 40", nullptr,
       [](hid_t f, Snippets&) {
         h5w::remove(f, "labels");
         h5w::numbers(f, "labels", std::vector<std::uint16_t>(39, 0));
       });
  base("bad_images_rank.h5", "images must be (N, H, W, C)",
       [&rng](Snippets& s) {
         Images flat = pixels(40, 3, "uint8", rng);
         Images rank3{"uint8", false, {40, kHeight, kWidth}, {}};
         for (std::size_t i = 0; i < flat.bytes.size(); i += 3) {
           rank3.bytes.push_back(flat.bytes[i]);
         }
         s.images = rank3;
       },
       nullptr);
  base("bad_images_int16.h5", "images dtype int16 unsupported", images_of("int16"), nullptr);
  base("bad_images_float64.h5", "images dtype float64 unsupported", images_of("float64"),
       nullptr);
  base("bad_float_range.h5", "must be scaled to the range 0 to 1",
       [&rng](Snippets& s) {
         const Images bytes = pixels(40, 3, "uint8", rng);
         s.images = Images{"float32", false, bytes.shape, {}};
         for (const std::uint8_t value : bytes.bytes) {
           const auto element = static_cast<float>(value);
           const auto* const at = reinterpret_cast<const std::uint8_t*>(&element);
           s.images.bytes.insert(s.images.bytes.end(), at, at + sizeof element);
         }
       },
       nullptr);
  base("bad_float_nan.h5", "NaN or infinite",
       [&rng](Snippets& s) {
         s.images = pixels(40, 3, "float32", rng);
         const float nan = std::numeric_limits<float>::quiet_NaN();
         const std::size_t index = ((0 * kHeight + 3) * kWidth + 4) * 3 + 1;
         std::memcpy(s.images.bytes.data() + index * sizeof(float), &nan, sizeof nan);
       },
       nullptr);
  base("bad_last_class.h5", "last class must be 'hard_negative', got 'gamma'", nullptr, nullptr,
       {"alpha", "beta", "hard_negative", "gamma"});
  base("bad_classes_numbers.h5", "'classes' must hold strings", nullptr, [](hid_t f, Snippets&) {
    h5w::remove(f, "classes");
    h5w::numbers(f, "classes", std::vector<std::int64_t>{0, 1, 2, 3});
  });
  base("bad_label_range.h5", "label index out of range of classes: row 7 has label 9", nullptr,
       [](hid_t f, Snippets& s) {
         s.labels[7] = 9;
         s.gt[7] = 1;
         h5w::remove(f, "labels");
         h5w::remove(f, "gt");
         h5w::numbers(f, "labels", s.labels);
         h5w::bools(f, "gt", s.gt);
       });
  base("bad_split_value.h5", "split contains values outside {0, 1, 2}: row 11 has 3", nullptr,
       [](hid_t f, Snippets& s) {
         s.split[11] = 3;
         h5w::remove(f, "split");
         h5w::numbers(f, "split", s.split);
       });
  base("bad_gt_inconsistent.h5", "gt flag inconsistent with 'hard_negative' labels: row 5",
       nullptr, [](hid_t f, Snippets& s) {
         s.gt[5] = s.gt[5] != 0 ? 0 : 1;
         h5w::remove(f, "gt");
         h5w::bools(f, "gt", s.gt);
       });
  base("bad_removed_length.h5", "'removed' length 38 != images length 40", nullptr,
       [](hid_t f, Snippets&) { h5w::bools(f, "removed", std::vector<std::uint8_t>(38, 0)); });
  base("bad_confidence_range.h5", "'confidence' must hold 0 (unrated) or 1..5, found 0..7",
       nullptr, [](hid_t f, Snippets&) {
         std::vector<std::uint8_t> confidence(40, 0);
         confidence[3] = 7;
         h5w::numbers(f, "confidence", confidence);
       });
  // A filter no build of HDF5 here has (32001 is Blosc's number), flagged
  // optional: the chunks are stored unfiltered, but the pipeline names it.
  base("bad_filter.h5", "compressed with filter32001, a filter this program does not have",
       [](Snippets& s) {
         s.layout = chunks_of(1, 3);
         s.layout.unknown_filter = 32001;
       },
       nullptr);

  std::string junk;
  for (int i = 0; i < 40; ++i) {
    junk += "this is not an HDF5 file\n";
  }
  write_text(out / "bad_not_hdf5.h5", junk);
  expected.invalid["bad_not_hdf5.h5"] = "cannot open";

  {
    // A class name in Latin-1. A generator of its own: the files made after
    // this one stay as they were.
    Random own(0xC1A55E5ULL);
    Snippets s;
    columns(s, n, own);
    s.classes = {"alpha", "b\xE9ta", "gamma", "hard_negative"};
    s.images = pixels(n, 3, "uint8", own);
    write_snippets(out / "bad_class_utf8.h5", s);
    expected.invalid["bad_class_utf8.h5"] =
        "'classes' holds a name that is not UTF-8 text: class 1";
  }
}

// ---- valid files added later: LZF, extras, references ---------------------------------
void make_more_valid(const fs::path& out, Random& rng, Expected& expected) {
  const auto lzf = [&](const char* name, hsize_t channels, const char* dtype, hsize_t per_chunk,
                       bool shuffle) {
    const std::size_t n = 203;
    Snippets s;
    columns(s, n, rng);
    s.images = structured_pixels(n, channels, dtype, rng);
    s.layout = chunks_of(per_chunk, channels);
    s.layout.lzf = true;
    s.layout.shuffle = shuffle;
    const fs::path path = out / name;
    write_snippets(path, s);
    const h5w::ChunkCount count = h5w::chunk_count(to_utf8(path), "images");
    // Both kinds must be there: decoded chunks, and ones stored as they were.
    if (count.filtered < 3) {
      throw std::runtime_error(std::format("{}: only {} chunks went through LZF", name,
                                           count.filtered));
    }
    expected.valid[name] = describe(s);
  };
  lzf("u8_lzf.h5", 3, "uint8", 1, false);  // per-image chunks, some left raw
  lzf("u8_lzf_32.h5", 3, "uint8", 32, false);  // 11 kB chunks: far references
  lzf("u16_lzf_shuffle.h5", 2, "uint16", 8, true);
  lzf("f32_lzf.h5", 1, "float32", 16, false);

  // ---- everything a writer may add around the snippets ----
  {
    const std::size_t n = 90;
    const std::size_t masks = 40;
    Snippets s;
    columns(s, n, rng);
    s.images = pixels(n, 3, "uint8", rng);
    std::vector<std::uint8_t> confidence(n);
    for (std::size_t i = 0; i < n; ++i) {
      confidence[i] = s.gt[i] != 0 ? static_cast<std::uint8_t>(rng.below(6)) : 0;
    }
    std::vector<std::uint8_t> removed(n);
    std::vector<std::int32_t> removed_rows;
    for (std::size_t i = 0; i < n; ++i) {
      removed[i] = i >= kClasses.size() && rng.chance(0.15) ? 1 : 0;
      if (removed[i] != 0) {
        removed_rows.push_back(static_cast<std::int32_t>(i));
      }
    }
    if (removed_rows.size() < 6) {
      throw std::runtime_error("u8_extras.h5: fewer than six removed rows to put masks on");
    }
    s.confidence = confidence;
    s.removed = removed;
    const fs::path path = out / "u8_extras.h5";
    write_snippets(path, s);
    expected.valid["u8_extras.h5"] = describe(s);

    const h5w::File file = h5w::reopen(to_utf8(path));
    const hid_t f = file.get();
    // aligned to the rows, of every kind of element
    std::vector<std::string> object_ids;
    std::vector<std::string> tags;
    for (std::size_t i = 0; i < n; ++i) {
      object_ids.push_back(std::format("obj-{:04d}-\u00e9", i));
      tags.push_back(std::format("t{:02d}", i % 7));
    }
    h5w::texts(f, "object_ids", object_ids);
    h5w::fixed_texts(f, "source_tag", tags, 6);
    std::vector<double> locations(n * 2);
    for (double& v : locations) {
      v = rng.uniform() * 1000.0;
    }
    h5w::numbers(f, "locations", locations, {n, 2});
    std::vector<float> orientation(n);
    for (float& v : orientation) {
      v = static_cast<float>(rng.uniform() * 360.0);
    }
    h5w::numbers(f, "orientation_deg", orientation);
    std::vector<std::uint8_t> filled(n);
    for (std::uint8_t& v : filled) {
      v = rng.chance(0.3) ? 1 : 0;
    }
    h5w::bools(f, "nodata_filled", filled);
    std::vector<std::int32_t> counter(n);
    for (std::size_t i = 0; i < n; ++i) {
      counter[i] = static_cast<std::int32_t>(i) * 1000 - 7;
    }
    h5w::numbers(f, "big_counter", counter, {}, H5T_STD_I32BE);
    {
      struct Pair {
        std::uint16_t a;
        float b;
      };
      std::vector<Pair> pairs(n);
      for (std::size_t i = 0; i < n; ++i) {
        pairs[i] = {static_cast<std::uint16_t>(i * 3), static_cast<float>(rng.uniform())};
      }
      const h5w::Datatype stored(H5Tcreate(H5T_COMPOUND, 6));
      H5Tinsert(stored.get(), "a", 0, H5T_STD_U16LE);
      H5Tinsert(stored.get(), "b", 2, H5T_IEEE_F32LE);
      const h5w::Datatype memory(H5Tcreate(H5T_COMPOUND, sizeof(Pair)));
      H5Tinsert(memory.get(), "a", offsetof(Pair, a), H5T_NATIVE_UINT16);
      H5Tinsert(memory.get(), "b", offsetof(Pair, b), H5T_NATIVE_FLOAT);
      h5w::dataset(f, "pair", stored.get(), memory.get(), {n}, pairs.data());
    }
    {
      std::vector<std::vector<std::int32_t>> rows(n);
      std::vector<hvl_t> ragged(n);
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = 0; k < i % 4; ++k) {
          rows[i].push_back(static_cast<std::int32_t>(k + i));
        }
        ragged[i].len = rows[i].size();
        ragged[i].p = rows[i].empty() ? nullptr : rows[i].data();
      }
      const h5w::Datatype stored(H5Tvlen_create(H5T_STD_I32LE));
      const h5w::Datatype memory(H5Tvlen_create(H5T_NATIVE_INT32));
      h5w::dataset(f, "ragged", stored.get(), memory.get(), {n}, ragged.data());
    }
    std::vector<std::int16_t> tile_xy(n * 3 * 2);
    for (std::int16_t& v : tile_xy) {
      v = static_cast<std::int16_t>(rng.integer(-500, 500));
    }
    h5w::numbers(f, "tile_xy", tile_xy, {n, 3, 2});
    {
      std::vector<std::uint32_t> values(n);
      for (std::size_t i = 0; i < n; ++i) {
        values[i] = static_cast<std::uint32_t>(i * 11);
      }
      h5w::Layout layout;
      layout.chunk = {16};
      layout.gzip = 4;
      h5w::numbers(f, "row_gzip", values, {}, -1, layout);
    }
    // not aligned to the rows
    h5w::text(f, "notes", "exported for the rewrite tests");
    std::vector<float> lookup(n + 3);
    for (std::size_t i = 0; i < lookup.size(); ++i) {
      lookup[i] = static_cast<float>(static_cast<double>(i) / static_cast<double>(n + 2));
    }
    h5w::numbers(f, "lookup", lookup);
    {
      std::vector<std::uint8_t> palette(7 * 3);
      for (std::uint8_t& v : palette) {
        v = static_cast<std::uint8_t>(rng.below(256));
      }
      h5w::Layout layout;
      layout.chunk = {7, 3};
      layout.gzip = 4;
      h5w::numbers(f, "palette", palette, {7, 3}, -1, layout);
    }
    {
      const h5w::Group exported = h5w::group(f, "export");
      h5w::numbers(exported.get(), "settings", std::vector<std::int16_t>{3, 1, 4, 1, 5});
      h5w::attr_text(exported.get(), "tool", "GeoLabeller");
      const h5w::Group nested = h5w::group(exported.get(), "nested");
      h5w::scalar(nested.get(), "deep", 2.5);
    }
    // the mask table: some masks on removed rows, two that point nowhere
    std::vector<std::int32_t> sample(masks);
    for (std::size_t i = 0; i < masks; ++i) {
      sample[i] = static_cast<std::int32_t>(rng.below(n));
    }
    std::copy_n(removed_rows.begin(), 6, sample.begin());
    sample[6] = -1;
    sample[7] = static_cast<std::int32_t>(n + 5);
    std::vector<std::uint8_t> mask_pixels(masks * kHeight * kWidth);
    for (std::uint8_t& v : mask_pixels) {
      v = rng.chance(0.4) ? 1 : 0;
    }
    h5w::bools(f, "mask_pixels", mask_pixels, {masks, kHeight, kWidth});
    h5w::numbers(f, "mask_sample", sample);
    std::vector<std::string> mask_names;
    for (std::size_t i = 0; i < masks; ++i) {
      mask_names.push_back(std::format("layer{}", i % 3));
    }
    h5w::texts(f, "mask_names", mask_names);
    // attributes of the file and of datasets
    h5w::attr_text(f, "exporter", "GeoLabeller 2.1");
    h5w::attr(f, "height", static_cast<std::int64_t>(kHeight));
    h5w::attr(f, "width", static_cast<std::int64_t>(kWidth));
    h5w::attr(f, "pixel_size", 0.25);
    h5w::attr_numbers(f, "bands", std::vector<std::int32_t>{3, 2, 1});
    h5w::attr_texts(f, "tags", {"first", "second \u00fc"});
    h5w::attr(f, "gr\u00f6\u00dfe", 1.5F);
    h5w::attr_empty_float(f, "nothing");
    const auto on = [&](const char* name, const std::function<void(hid_t)>& add) {
      const mic::h5::Dataset opened(H5Dopen2(f, name, H5P_DEFAULT));
      add(opened.get());
    };
    on("images", [](hid_t d) {
      h5w::attr_text(d, "units", "DN");
      h5w::attr_numbers(d, "scale", std::vector<double>{1.0, 0.5});
    });
    on("labels", [](hid_t d) { h5w::attr_text(d, "note", "indexes classes"); });
    on("object_ids", [](hid_t d) { h5w::attr_text(d, "source", "tracker"); });
    on("mask_pixels", [](hid_t d) { h5w::attr_text(d, "meaning", "nodata"); });
  }

  // ---- references and a link that leads nowhere ----
  {
    const std::size_t n = 30;
    Snippets s;
    columns(s, n, rng);
    s.images = pixels(n, 3, "uint8", rng);
    const fs::path path = out / "u8_refs.h5";
    write_snippets(path, s);
    expected.valid["u8_refs.h5"] = describe(s);
    const h5w::File file = h5w::reopen(to_utf8(path));
    const hid_t f = file.get();
    h5w::references(f, "row_refs", "/images", n);
    h5w::references(f, "other_refs", "/labels", 4);
    std::vector<std::int16_t> plain(n);
    std::iota(plain.begin(), plain.end(), std::int16_t{0});
    h5w::numbers(f, "plain", plain);
    h5w::soft_link(f, "dangling", "/not/there");
    h5w::soft_link(f, "alias", "/plain");
    h5w::attr_reference(f, f, "first_image", "/images");
    h5w::attr_text(f, "kept", "yes");
    const mic::h5::Dataset opened(H5Dopen2(f, "plain", H5P_DEFAULT));
    h5w::attr_reference(opened.get(), f, "points_at", "/labels");
    h5w::attr_text(opened.get(), "unit", "counts");
  }
}

// ---- valid files mic optimize-h5 must refuse -------------------------------------------
void make_optimize_refused(const fs::path& out, Random& rng, Expected& expected) {
  const std::size_t n = 24;
  const auto base = [&](const std::string& name, const std::string& error,
                        const std::function<void(hid_t)>& extra) {
    Snippets s;
    columns(s, n, rng);
    s.images = pixels(n, 3, "uint8", rng);
    const fs::path path = out / name;
    write_snippets(path, s);
    const h5w::File file = h5w::reopen(to_utf8(path));
    extra(file.get());
    if (!error.empty()) {
      expected.refused[name] = error;
    }
  };
  const std::vector<std::uint8_t> five_layers(5 * kHeight * kWidth, 0);
  const std::vector<std::int64_t> five_rows = {0, 1, 2, 3, 4};

  // refused only with --drop-removed, so not listed
  base("opt_all_removed.h5", "",
       [](hid_t f) { h5w::bools(f, "removed", std::vector<std::uint8_t>(24, 1)); });
  base("opt_masks_no_sample.h5", "the mask table is incomplete",
       [&](hid_t f) { h5w::bools(f, "mask_pixels", five_layers, {5, kHeight, kWidth}); });
  base("opt_masks_no_pixels.h5", "the mask table is incomplete", [&](hid_t f) {
    h5w::numbers(f, "mask_sample", five_rows);
    h5w::texts(f, "mask_names", std::vector<std::string>(5, "a"));
  });
  base("opt_masks_length.h5", "'mask_sample' must hold one image row number per mask",
       [&](hid_t f) {
         h5w::bools(f, "mask_pixels", five_layers, {5, kHeight, kWidth});
         h5w::numbers(f, "mask_sample", std::vector<std::int64_t>{0, 1, 2, 3});
       });
  base("opt_masks_rank.h5", "'mask_pixels' must hold one (height, width) layer", [&](hid_t f) {
    h5w::bools(f, "mask_pixels", five_layers, {5, kHeight * kWidth});
    h5w::numbers(f, "mask_sample", five_rows);
  });
  base("opt_masks_names.h5", "'mask_names' must hold one name per mask", [&](hid_t f) {
    h5w::bools(f, "mask_pixels", five_layers, {5, kHeight, kWidth});
    h5w::numbers(f, "mask_sample", five_rows);
    h5w::texts(f, "mask_names", std::vector<std::string>(3, "a"));
  });
  base("opt_masks_group.h5", "'mask_pixels' is part of the mask table and must be a dataset",
       [&](hid_t f) {
         h5w::group(f, "mask_pixels");
         h5w::numbers(f, "mask_sample", five_rows);
       });
}

}  // namespace

std::string write_dataset_fixtures(const fs::path& out, std::uint64_t seed) {
  Expected expected;
  Random rng(seed);
  make_valid(out, rng, expected);
  make_invalid(out, rng, expected);
  // Later additions draw from generators of their own, so the files above
  // stay what they were when more are added.
  Random more(seed + 10);
  make_more_valid(out, more, expected);
  Random refused(seed + 11);
  make_optimize_refused(out, refused, expected);
  write_json(out / "expected.json", Json{{"valid", expected.valid},
                                         {"invalid", expected.invalid},
                                         {"optimize", {{"refused", expected.refused}}}});
  return std::format("{} valid and {} invalid dataset files, {} for optimize-h5 to refuse",
                     expected.valid.size(), expected.invalid.size(), expected.refused.size());
}

}  // namespace mic::kit
