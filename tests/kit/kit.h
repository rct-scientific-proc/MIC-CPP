// What the tests are made from. Every file a test reads is written here, by
// the program mic_make_fixtures, and what the test must find in it is worked
// out here as well - in plain code that shares nothing with the code under
// test: loops where mic uses a library, a brute-force search where mic sorts.
// (The trained networks of the model cases are inputs, made by `mic train`
// itself; see model_cases.h.)
#pragma once

#include "util/rng.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mic::kit {

using Json = nlohmann::json;
namespace fs = std::filesystem;

// Random numbers for test data: the same on every platform.
class Random {
 public:
  explicit Random(std::uint64_t seed) : rng_(seed) {}

  std::uint64_t below(std::uint64_t n) { return rng_.below(n); }
  // A whole number in [low, high).
  int integer(int low, int high) {
    return low + static_cast<int>(rng_.below(static_cast<std::uint64_t>(high - low)));
  }
  double uniform() { return rng_.uniform(); }
  double uniform(double low, double high) { return low + (high - low) * rng_.uniform(); }
  bool chance(double p) { return rng_.uniform() < p; }
  // Standard normal, by Box and Muller.
  double normal() {
    const double radius = std::sqrt(-2.0 * std::log(rng_.uniform()));
    return radius * std::cos(2.0 * std::numbers::pi * rng_.uniform());
  }
  double normal(double mean, double sigma) { return mean + sigma * normal(); }
  template <class T>
  void shuffle(std::vector<T>& values) { rng_.shuffle(values); }

 private:
  util::Rng rng_;
};

// ---- paths and small files ------------------------------------------------------
std::string to_utf8(const fs::path& path);
fs::path from_utf8(std::string_view text);
void write_text(const fs::path& path, std::string_view text);
void write_bytes(const fs::path& path, const std::vector<std::uint8_t>& bytes);
std::vector<std::uint8_t> read_bytes(const fs::path& path);
void write_json(const fs::path& path, const Json& value, int indent = 2);

// ---- half-precision floats --------------------------------------------------------
// The 16 bits of the half nearest to a float (ties to even), and back.
std::uint16_t to_half(float value);
float from_half(std::uint16_t bits);

// ---- the groups of fixtures ---------------------------------------------------------
// Each writes its files into `out` and returns one line saying what it wrote.
std::string write_dataset_fixtures(const fs::path& out, std::uint64_t seed);
std::string write_metric_fixtures(const fs::path& out, std::uint64_t seed);
std::string write_detect_fixtures(const fs::path& out, std::uint64_t seed);
std::string write_image_fixtures(const fs::path& out, std::uint64_t seed);
std::string write_preprocess_fixtures(const fs::path& out, std::uint64_t seed);
std::string write_cascade_fixtures(const fs::path& out, std::uint64_t seed);

}  // namespace mic::kit
