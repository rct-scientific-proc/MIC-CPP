#include "kit/model_data.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>

namespace mic::kit {

namespace {

// A value in [0, 1] as an element of `dtype`: integers rounded to the
// nearest level (ties to even), floats as they are.
void append_unit(std::vector<std::uint8_t>& bytes, const std::string& dtype, double value) {
  const auto put = [&](const auto& element) {
    const auto* const at = reinterpret_cast<const std::uint8_t*>(&element);
    bytes.insert(bytes.end(), at, at + sizeof element);
  };
  if (dtype == "uint8") {
    bytes.push_back(static_cast<std::uint8_t>(std::nearbyint(value * 255.0)));
  } else if (dtype == "uint16") {
    put(static_cast<std::uint16_t>(std::nearbyint(value * 65535.0)));
  } else if (dtype == "float16") {
    put(to_half(static_cast<float>(value)));
  } else if (dtype == "float32") {
    put(static_cast<float>(value));
  } else {
    throw std::runtime_error("no learnable images of type " + dtype);
  }
}

// Patterns of `cells` x `cells` random levels per channel, each cell blown
// up to a block of ceil(height / cells) x ceil(width / cells) pixels and the
// whole cut to height x width.
std::vector<std::vector<double>> block_patterns(std::size_t count, std::size_t cells,
                                                hsize_t height, hsize_t width,
                                                hsize_t channels, Random& rng) {
  const hsize_t block_h = (height + cells - 1) / cells;
  const hsize_t block_w = (width + cells - 1) / cells;
  std::vector<std::vector<double>> patterns(count);
  for (auto& pattern : patterns) {
    std::vector<double> coarse(cells * cells * channels);
    for (double& level : coarse) {
      level = rng.uniform();
    }
    pattern.resize(height * width * channels);
    for (hsize_t y = 0; y < height; ++y) {
      for (hsize_t x = 0; x < width; ++x) {
        for (hsize_t c = 0; c < channels; ++c) {
          pattern[(y * width + x) * channels + c] =
              coarse[((y / block_h) * cells + x / block_w) * channels + c];
        }
      }
    }
  }
  return patterns;
}

// 0.5 + (pattern - 0.5) * strength, plus noise, clipped to [0, 1].
void append_image(Images& images, const std::vector<double>& pattern, double strength,
                  double noise, Random& rng) {
  for (const double level : pattern) {
    const double value = 0.5 + (level - 0.5) * strength + rng.normal(0.0, noise);
    append_unit(images.bytes, images.dtype, std::clamp(value, 0.0, 1.0));
  }
}

}  // namespace

Snippets learnable_snippets(const LearnableSpec& spec, Random& rng) {
  const std::size_t classes = spec.classes.size();
  const std::size_t hn = classes - 1;
  const std::size_t n = spec.rows[0] + spec.rows[1] + spec.rows[2];
  Snippets s;
  s.classes = spec.classes;
  s.split.reserve(n);
  for (std::uint8_t value = 0; value < 3; ++value) {
    s.split.insert(s.split.end(), spec.rows[value], value);
  }
  rng.shuffle(s.split);
  s.labels.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    s.labels[i] = static_cast<std::uint16_t>(rng.chance(0.35) ? hn : rng.below(hn));
  }
  for (std::size_t c = 0; c < classes; ++c) {
    s.labels[c] = static_cast<std::uint16_t>(c);
  }
  for (std::uint8_t value = 0; value < 3; ++value) {  // every class in every split
    std::size_t next = 0;
    for (std::size_t i = 0; i < n && next < classes; ++i) {
      if (s.split[i] == value) {
        s.labels[i] = static_cast<std::uint16_t>(next++);
      }
    }
  }
  s.gt.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    s.gt[i] = s.labels[i] != hn ? 1 : 0;
  }

  const auto patterns = block_patterns(hn, 5, spec.height, spec.width, spec.channels, rng);
  s.images = Images{spec.dtype, false, {n, spec.height, spec.width, spec.channels}, {}};
  for (std::size_t i = 0; i < n; ++i) {
    const bool negative = s.labels[i] == hn;
    const double strength = negative ? rng.uniform(0.0, 0.45) : rng.uniform(0.35, 1.0);
    const std::size_t which = negative ? rng.below(hn) : s.labels[i];
    append_image(s.images, patterns[which], strength, 0.18, rng);
  }

  if (spec.rated) {
    std::vector<std::uint8_t> confidence(n);
    for (std::size_t i = 0; i < n; ++i) {
      confidence[i] = s.gt[i] != 0 ? static_cast<std::uint8_t>(rng.below(6)) : 0;
    }
    s.confidence = confidence;
  }
  if (spec.curated) {
    std::vector<std::uint8_t> removed(n);
    for (std::size_t i = 0; i < n; ++i) {
      removed[i] = i >= 3 * classes && rng.chance(0.08) ? 1 : 0;
    }
    s.removed = removed;
  }
  return s;
}

std::string write_train_fixtures(const fs::path& out, std::uint64_t seed) {
  Random rng(seed);
  const std::vector<std::string> classes = {"kite", "loop", "mast", "hard_negative"};
  const std::size_t hn = classes.size() - 1;
  const hsize_t side = 32;
  const std::size_t planted = 12;
  // (genuine per class, hard negatives) for train, validate, test
  const std::array<std::pair<std::size_t, std::size_t>, 3> sizes = {
      {{50, 600}, {30, 150}, {20, 90}}};

  struct Row {
    std::uint16_t label;
    std::uint8_t split;
    double strength;
    std::size_t which;
    bool planted;
  };
  std::vector<Row> rows;
  for (std::uint8_t value = 0; value < 3; ++value) {
    const auto [per_class, negatives] = sizes[value];
    for (std::size_t c = 0; c < hn; ++c) {
      for (std::size_t k = 0; k < per_class; ++k) {
        rows.push_back({static_cast<std::uint16_t>(c), value, rng.uniform(0.6, 1.0), c, false});
      }
    }
    const std::size_t look_alikes = value == 0 ? planted : 0;
    for (std::size_t k = 0; k < negatives; ++k) {
      const bool alike = k < look_alikes;
      rows.push_back({static_cast<std::uint16_t>(hn), value,
                      alike ? rng.uniform(0.6, 1.0) : rng.uniform(0.0, 0.2), rng.below(hn),
                      alike});
    }
  }
  rng.shuffle(rows);

  const auto patterns = block_patterns(hn, 4, side, side, 3, rng);
  Snippets s;
  s.classes = classes;
  s.images = Images{"uint8", false, {rows.size(), side, side, 3}, {}};
  std::vector<std::size_t> planted_rows;
  std::size_t train_genuine = 0;
  std::size_t train_negatives = 0;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const Row& row = rows[i];
    s.labels.push_back(row.label);
    s.gt.push_back(row.label != hn ? 1 : 0);
    s.split.push_back(row.split);
    append_image(s.images, patterns[row.which], row.strength, 0.12, rng);
    if (row.planted) {
      planted_rows.push_back(i);
    }
    if (row.split == 0) {
      ++(row.label != hn ? train_genuine : train_negatives);
    }
  }
  write_snippets(out / "train_mined.h5", s);
  write_json(out / "train_cases.json",
             Json{{"mined",
                   {{"file", "train_mined.h5"},
                    {"classes", classes},
                    {"train_genuine", train_genuine},
                    {"train_hard_negatives", train_negatives},
                    {"planted_rows", planted_rows}}}});
  return std::format("train_mined.h5 ({} rows, {} planted look-alikes)", rows.size(),
                     planted_rows.size());
}

}  // namespace mic::kit
