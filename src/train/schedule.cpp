#include "train/schedule.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <format>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string_view>

namespace mic::train {

double scheduled_lr(const LrSchedule& s, int epoch) {
  const int warmup = std::max(0, s.warmup_epochs);
  if (epoch < warmup) {
    return s.lr * (epoch + 1) / (warmup + 1);
  }
  if (!s.cosine) {
    return s.lr;
  }
  const int span = std::max(1, s.epochs - warmup);  // epochs the cosine covers
  const int t = std::min(epoch - warmup, span - 1);
  return s.lr_min +
         0.5 * (s.lr - s.lr_min) * (1.0 + std::cos(std::numbers::pi * t / std::max(span - 1, 1)));
}

std::pair<std::int64_t, std::int64_t> parse_input_size(const std::string& spec,
                                                      std::int64_t stored_height,
                                                      std::int64_t stored_width) {
  std::string text;
  for (const char c : spec) {
    if (!std::isspace(static_cast<unsigned char>(c))) {
      text += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
  }
  std::int64_t height = 224;
  std::int64_t width = 224;
  if (text == "native") {
    height = stored_height;
    width = stored_width;
  } else if (!text.empty()) {
    const auto number = [&spec](std::string_view part) {
      std::int64_t value = 0;
      const auto [end, error] = std::from_chars(part.data(), part.data() + part.size(), value);
      if (part.empty() || error != std::errc() || end != part.data() + part.size()) {
        throw std::invalid_argument(std::format(
            "--input-size must be a whole number, HxW, or 'native'; got '{}'", spec));
      }
      return value;
    };
    const std::size_t cross = text.find('x');
    if (cross == std::string::npos) {
      height = width = number(text);
    } else {
      height = number(std::string_view(text).substr(0, cross));
      width = number(std::string_view(text).substr(cross + 1));
    }
  }
  if (std::min(height, width) < 32) {
    throw std::invalid_argument(std::format(
        "--input-size {}: the network would get {}x{}, and a ResNet needs at least 32 pixels a "
        "side (it halves its input five times)",
        spec.empty() ? "224" : spec, height, width));
  }
  return {height, width};
}

std::vector<double> effective_number_alphas(std::span<const std::int32_t> labels,
                                            std::int32_t hard_negative, double beta) {
  const auto classes = static_cast<std::size_t>(hard_negative) + 1;
  std::vector<std::int64_t> counts(classes, 0);
  for (const std::int32_t label : labels) {
    if (label >= 0 && static_cast<std::size_t>(label) < classes) {
      ++counts[static_cast<std::size_t>(label)];
    }
  }
  std::vector<double> alphas(classes, 1.0);
  double sum = 0.0;
  int present = 0;
  for (std::size_t c = 0; c + 1 < classes; ++c) {
    if (counts[c] > 0) {
      alphas[c] = beta > 0.0
                      ? (1.0 - beta) / (1.0 - std::pow(beta, static_cast<double>(counts[c])))
                      : 1.0;
      sum += alphas[c];
      ++present;
    }
  }
  const double mean = present > 0 ? sum / present : 1.0;
  for (std::size_t c = 0; c + 1 < classes; ++c) {
    if (counts[c] > 0) {
      alphas[c] /= mean;
    }
  }
  return alphas;
}

std::map<std::int32_t, double> parse_class_alphas(const std::vector<std::string>& entries,
                                                  const std::vector<std::string>& classes) {
  std::map<std::int32_t, double> alphas;
  for (const std::string& entry : entries) {
    // The class name may itself hold '=': the value is what follows the last.
    const std::size_t equals = entry.rfind('=');
    if (equals == std::string::npos || equals == 0 || equals + 1 == entry.size()) {
      throw std::invalid_argument(
          std::format("--class-alpha expects NAME=VALUE, got '{}'", entry));
    }
    const std::string name = entry.substr(0, equals);
    const std::string value_text = entry.substr(equals + 1);
    const auto found = std::find(classes.begin(), classes.end(), name);
    if (found == classes.end()) {
      std::string known;
      for (const std::string& c : classes) {
        known += (known.empty() ? "" : ", ") + c;
      }
      throw std::invalid_argument(
          std::format("--class-alpha: unknown class '{}' (classes: {})", name, known));
    }
    if (found + 1 == classes.end()) {
      throw std::invalid_argument("--class-alpha cannot set hard_negative; use --hn-alpha");
    }
    char* end = nullptr;
    const double value = std::strtod(value_text.c_str(), &end);
    if (end != value_text.c_str() + value_text.size() || !std::isfinite(value) || value < 0.0) {
      throw std::invalid_argument(std::format(
          "--class-alpha {}: the weight must be a number that is not negative", entry));
    }
    alphas[static_cast<std::int32_t>(found - classes.begin())] = value;
  }
  return alphas;
}

SelectionKey selection_key(bool target_met, double specificity, double recall) {
  const double lowest = -std::numeric_limits<double>::infinity();
  // To nine decimals: a mean of the classes' recalls can differ in its last
  // bit between two epochs that got the same samples right, and that is not
  // one epoch being better than the other.
  const auto settled = [lowest](double value) {
    return std::isnan(value) ? lowest : std::round(value * 1e9) / 1e9;
  };
  return {target_met ? 1.0 : 0.0, target_met ? settled(specificity) : lowest, settled(recall)};
}

engine::Augmentations parse_augmentations(const std::vector<std::string>& entries) {
  // The catalogue of train.py that this trainer leaves out: everything that
  // alters pixel values, and the policies built from them.
  static constexpr std::array<std::string_view, 14> python_only{
      "grayscale", "colorjitter",  "gaussianblur", "perspective", "invert",
      "posterize", "solarize",     "sharpness",    "autocontrast", "equalize",
      "erasing",   "autoaugment",  "randaugment",  "trivialaugment"};
  const auto trimmed = [](std::string_view text) {
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) {
      text.remove_prefix(1);
    }
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
      text.remove_suffix(1);
    }
    return std::string(text);
  };

  engine::Augmentations out;
  std::vector<std::string> seen;
  for (const std::string& entry : entries) {
    const std::size_t colon = entry.find(':');
    const std::string name = trimmed(std::string_view(entry).substr(0, colon));
    double* probability = nullptr;
    double fallback = 0.5;
    if (name == "hflip") {
      probability = &out.hflip;
    } else if (name == "vflip") {
      probability = &out.vflip;
    } else if (name == "rot90") {
      probability = &out.rot90;
      fallback = 0.75;  // the four orientations equally often
    } else if (name == "rotation") {
      probability = &out.rotation;
    } else if (std::find(python_only.begin(), python_only.end(), name) != python_only.end()) {
      throw std::invalid_argument(std::format(
          "--augment: '{}' is an augmentation of train.py that mic train does not have; it has "
          "hflip, vflip, rot90 and rotation",
          name));
    } else {
      throw std::invalid_argument(std::format(
          "--augment: unknown augmentation '{}'; choose from hflip, vflip, rot90, rotation",
          name));
    }
    if (std::find(seen.begin(), seen.end(), name) != seen.end()) {
      throw std::invalid_argument(std::format("--augment: '{}' is given twice", name));
    }
    seen.push_back(name);
    *probability = fallback;

    std::string_view rest =
        colon == std::string::npos ? std::string_view() : std::string_view(entry).substr(colon + 1);
    while (!rest.empty()) {
      const std::size_t comma = rest.find(',');
      const std::string_view pair = rest.substr(0, comma);
      rest = comma == std::string_view::npos ? std::string_view() : rest.substr(comma + 1);
      const std::size_t equals = pair.find('=');
      if (equals == std::string_view::npos) {
        throw std::invalid_argument(std::format(
            "--augment '{}': expected KEY=VALUE, got '{}'", entry, trimmed(pair)));
      }
      const std::string key = trimmed(pair.substr(0, equals));
      const std::string text = trimmed(pair.substr(equals + 1));
      char* end = nullptr;
      const double value = std::strtod(text.c_str(), &end);
      if (text.empty() || end != text.c_str() + text.size() || !std::isfinite(value)) {
        throw std::invalid_argument(
            std::format("--augment '{}': '{}' is not a number", entry, text));
      }
      if (key == "p") {
        if (value < 0.0 || value > 1.0) {
          throw std::invalid_argument(
              std::format("--augment '{}': p must be in [0, 1]", entry));
        }
        *probability = value;
      } else if (key == "degrees" && name == "rotation") {
        if (value < 0.0 || value > 180.0) {
          throw std::invalid_argument(
              std::format("--augment '{}': degrees must be in [0, 180]", entry));
        }
        out.degrees = value;
      } else {
        throw std::invalid_argument(std::format(
            "--augment '{}': '{}' takes {}, not '{}'", entry, name,
            name == "rotation" ? "p and degrees" : "p", key));
      }
    }
  }
  return out;
}

}  // namespace mic::train
