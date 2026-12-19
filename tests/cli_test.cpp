// The mic command line, end to end. mic::app::run_cli() is all of the
// executable but main()'s few lines, so these tests call it in-process and
// read what it printed and wrote. What it must print and write is worked out
// by the kit (tests/kit), which mic_make_fixtures wrote the directory with.
//
//   mic_cli_test fixtures DIR   `mic validate` and `mic readbench` over the
//                               dataset files of tests/kit/datasets.cpp: the
//                               rows, classes, split counts, image format and
//                               checksums the kit worked out
//                               (expected.json), through direct reads and
//                               through HDF5; every invalid file refused with
//                               its expected message.
//   mic_cli_test evaluate DIR   `mic ckptinfo` and `mic evaluate` over the
//                               model cases of tests/kit/model_cases.cpp:
//                               each checkpoint passes its self-test, and
//                               evaluate gives the self-test rows the
//                               probabilities of the kit's plain-loop
//                               network - which holds the whole path from the
//                               file to the softmax. predictions.h5 holds the
//                               test rows that are not removed; its decisions,
//                               and the confusion matrix, recalls,
//                               specificity, ROC areas, calibration and
//                               recall by confidence of metrics.json,
//                               confusion.csv and the report, are what
//                               tests/kit/oracle_metrics.h works out from the
//                               probabilities in it. With CUDA the cases run
//                               there too, in full and in mixed precision:
//                               the probabilities within looser bounds,
//                               everything worked out from them as exactly.
//                               Then the options and the refusals.
//   mic_cli_test infer DIR      `mic infer` over the scenes the kit tiled from
//                               the test snippets of a model case, with
//                               their ground truth: the window grid,
//                               decisions, detections, ground-truth scores
//                               and analytics are what
//                               tests/kit/oracle_detect.h works out from the
//                               window probabilities mic wrote; a window
//                               lying exactly on a snippet is given the
//                               probabilities `mic evaluate` gives its row
//                               (and the kit's network a self-test row), and
//                               for the tiny network's case a few windows
//                               straddling snippets are given the kit
//                               network's. Cases whose snippets no scene file
//                               holds (float pixels, four bands) run over a
//                               TIFF mosaic of their snippets instead. Then
//                               --grayscale, the options and the refusals.
//
// mic's outputs go to DIR/evaluate_out and DIR/infer_out.
#include "cli_support.h"

#include "apps/mic/cli.h"
#include "h5/h5.h"
#include "kit/net_file.h"
#include "kit/oracle_detect.h"
#include "kit/oracle_image.h"
#include "kit/oracle_metrics.h"
#include "util/path.h"

#include <nlohmann/json.hpp>
#include <tiffio.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <regex>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace metric_oracle = mic::kit::oracle;
namespace detect_oracle = mic::kit::oracle_detect;
using Json = nlohmann::json;
using mic::util::to_utf8;
using namespace mic::test;  // NOLINT: the helpers of cli_support.h

// The lines of a file that hold something.
std::vector<std::string> read_lines(const fs::path& path) {
  std::vector<std::string> lines;
  for (std::string& line : split_lines(read_text(path))) {
    if (!trimmed(line).empty()) {
      lines.push_back(std::move(line));
    }
  }
  return lines;
}

// True when `pattern` matches at the start of `text`; groups in `match`.
bool match_start(const std::string& text, const std::regex& pattern, std::smatch& match) {
  return std::regex_search(text, match, pattern, std::regex_constants::match_continuous);
}

// ---- numbers in a line -----------------------------------------------------------

bool digit(char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; }

// Part of a word or of a dotted number: a number does not start or end against one.
bool wordish(char c) {
  const auto u = static_cast<unsigned char>(c);
  return std::isalnum(u) != 0 || u == '_' || u == '.' || u >= 0x80;
}

// Where the number starting at `i` ends, or `i` when none starts there. A
// number is -?digits(.digits)?, standing free of letters, digits and dots.
std::size_t number_end(std::string_view text, std::size_t i) {
  if (i > 0 && wordish(text[i - 1])) {
    return i;
  }
  std::size_t first = i;
  if (text[first] == '-') {
    ++first;
  }
  std::size_t whole = first;
  while (whole < text.size() && digit(text[whole])) {
    ++whole;
  }
  if (whole == first) {
    return i;
  }
  const auto free_at = [&](std::size_t end) { return end == text.size() || !wordish(text[end]); };
  if (whole + 1 < text.size() && text[whole] == '.' && digit(text[whole + 1])) {
    std::size_t fraction = whole + 1;
    while (fraction < text.size() && digit(text[fraction])) {
      ++fraction;
    }
    if (free_at(fraction)) {
      return fraction;
    }
  }
  return free_at(whole) ? whole : i;
}

// A line with its numbers lifted out: '#' where each stood, and the numbers.
struct Lifted {
  std::string shape;
  std::vector<std::string> numbers;
};

Lifted lift_numbers(std::string_view line) {
  Lifted out;
  std::size_t i = 0;
  while (i < line.size()) {
    const std::size_t end = number_end(line, i);
    if (end > i) {
      out.numbers.emplace_back(line.substr(i, end - i));
      out.shape += '#';
      i = end;
    } else {
      out.shape += line[i];
      ++i;
    }
  }
  return out;
}

// ---- mic validate / mic readbench over the dataset files ------------------------

const std::array<std::string, 3> kSplits = {"train", "validate", "test"};

// The numbers in `mic validate` output.
Json parse_validate(const std::string& text) {
  static const std::regex rows(R"(rows: (\d+))");
  static const std::regex classes(R"(classes: (\d+) \()");
  static const std::regex counts(
      R"((train|validate|test): (\d+) genuine, (\d+) hard negatives(?: \((\d+) removed\))?)");
  static const std::regex confidence(
      R"(confidence: (\d+) rated genuine chips \(.*\), (\d+) unrated)");
  static const std::regex images(R"(images: (\d+)x(\d+), (\d+)-channel (\w+) ->)");
  static const std::regex storage(R"(storage: (.*))");
  static const std::regex checksum(R"(checksum: (0x[0-9a-f]+))");

  Json found = {{"counts", Json::object()}, {"confidence", nullptr}, {"warning", false}};
  std::smatch m;
  for (const std::string& raw : split_lines(text)) {
    if (raw.starts_with("WARNING:")) {
      found["warning"] = true;
    }
    const std::string line = trimmed(raw);
    if (match_start(line, rows, m)) {
      found["rows"] = std::stoll(m[1]);
    }
    if (match_start(line, classes, m)) {
      found["classes"] = std::stoll(m[1]);
    }
    if (match_start(line, counts, m)) {
      found["counts"][m[1].str()] = {std::stoll(m[2]), std::stoll(m[3]),
                                     m[4].matched ? std::stoll(m[4]) : 0LL};
    }
    if (match_start(line, confidence, m)) {
      found["confidence"] = {std::stoll(m[1]), std::stoll(m[2])};
    }
    if (match_start(line, images, m)) {
      found["height"] = std::stoll(m[1]);
      found["width"] = std::stoll(m[2]);
      found["channels"] = std::stoll(m[3]);
      found["dtype"] = m[4].str();
    }
    if (match_start(line, storage, m)) {
      found["direct"] = contains(m[1].str(), "read straight from the file");
    }
    if (match_start(line, checksum, m)) {
      found["checksum"] = m[1].str();
    }
  }
  return found;
}

void check_valid(const fs::path& path, const Json& expected) {
  const std::string name = to_utf8(path.filename());
  const std::string file = to_utf8(path);

  for (const bool hdf5 : {false, true}) {
    const std::string label = name + " validate" + (hdf5 ? " --hdf5" : "");
    std::vector<std::string> arguments = {"validate", file, "--checksum"};
    if (hdf5) {
      arguments.emplace_back("--hdf5");
    }
    const Run done = run_mic(arguments);
    const std::vector<std::string> lines = split_lines(done.out);
    if (done.code != 0 || lines.empty() || lines.back() != "valid") {
      fail(std::format("{}: exit {}: {}", label, done.code,
                       trimmed(done.err).empty() ? trimmed(done.out) : trimmed(done.err)));
      continue;
    }
    const Json found = parse_validate(done.out);
    std::vector<std::string> keys = {"rows",   "classes",    "height",   "width",  "channels",
                                     "dtype",  "counts",     "confidence", "checksum", "warning"};
    if (!hdf5) {
      keys.emplace_back("direct");
    } else if (found.value("direct", false)) {
      fail(label + ": --hdf5 still read directly");
    }
    for (const std::string& key : keys) {
      const Json got = found.contains(key) ? found[key] : Json();
      if (got != expected.at(key)) {
        fail(std::format("{}: {} is {}, expected {}", label, key, got.dump(),
                         expected.at(key).dump()));
      }
    }
  }

  static const std::regex epoch(R"(epoch \d+: .* checksum (0x[0-9a-f]+))");
  const std::vector<std::vector<std::string>> variants = {
      {"--threads", "3", "--batch", "7"},
      {"--threads", "2", "--batch", "16", "--order", "sequential", "--hdf5"},
      {"--threads", "0", "--batch", "5"},
      {"--threads", "4", "--batch", "64", "--prefetch", "1"},
  };
  for (const std::string& split : kSplits) {
    const Json& want = expected.at("split_checksums").at(split);
    for (const std::vector<std::string>& flags : variants) {
      const std::string label =
          std::format("{} readbench {} {}", name, split, join(flags, " "));
      const Run done = run_mic(with(
          {"readbench", file, "--split", split, "--epochs", "2", "--checksum"}, flags));
      if (done.code != 0) {
        fail(std::format("{}: exit {}: {}", label, done.code, trimmed(done.err)));
        continue;
      }
      std::vector<std::string> sums;
      std::smatch m;
      for (const std::string& line : split_lines(done.out)) {
        if (match_start(line, epoch, m)) {
          sums.push_back(m[1].str());
        }
      }
      if (want.is_null()) {
        if (!sums.empty() || !contains(done.out, "nothing to read")) {
          fail(label + ": expected an empty split");
        }
      } else {
        const std::string sum = want.get<std::string>();
        if (sums != std::vector<std::string>{sum, sum}) {
          fail(std::format("{}: checksums [{}], expected {} twice", label, join(sums, ", "),
                           sum));
        }
      }
    }
  }
}

int check_fixtures(const fs::path& fixtures) {
  const Json expected = Json::parse(read_text(fixtures / "expected.json"));
  const Json& valid = expected.at("valid");
  const Json& invalid = expected.at("invalid");
  for (const auto& [name, facts] : valid.items()) {
    check_valid(fixtures / mic::util::to_path(name), facts);
  }
  for (const auto& [name, message] : invalid.items()) {
    const std::string file = to_utf8(fixtures / mic::util::to_path(name));
    expect_refusal(name, run_mic({"validate", file}), message.get<std::string>());
  }

  for (const std::string& problem : problems) {
    std::cout << "FAIL " << problem << '\n';
  }
  const std::size_t total = valid.size() + invalid.size();
  if (!problems.empty()) {
    std::cout << std::format("{} problem(s) across {} files\n", problems.size(), total);
    return 1;
  }
  std::cout << std::format("all {} files behave as expected ({} valid, {} refused)\n", total,
                           valid.size(), invalid.size());
  return 0;
}

// ---- what the fixture files hold, read without mic -------------------------------

// The last part of a path written with either kind of slash.
std::string base_name(std::string_view path) {
  const std::size_t slash = path.find_last_of("/\\");
  return std::string(slash == std::string_view::npos ? path : path.substr(slash + 1));
}

std::vector<std::int64_t> read_h5_integers(const mic::h5::File& file, const std::string& name) {
  return mic::h5::read_integers(mic::h5::open_dataset(file.get(), name));
}

// A float dataset of rank 2: its values and its second dimension.
std::vector<float> read_h5_matrix(const mic::h5::File& file, const std::string& name,
                                  std::size_t* columns) {
  const mic::h5::Dataset dataset = mic::h5::open_dataset(file.get(), name);
  const mic::h5::DatasetInfo info = mic::h5::describe(dataset);
  if (info.shape.size() != 2) {
    throw std::runtime_error(std::format("dataset {} is not a matrix", name));
  }
  std::vector<float> values(static_cast<std::size_t>(info.element_count()));
  mic::h5::read_all(dataset, H5T_NATIVE_FLOAT, values.data());
  *columns = static_cast<std::size_t>(info.shape[1]);
  return values;
}

constexpr std::int64_t kValidateSplit = 1;
constexpr std::int64_t kTestSplit = 2;

// The columns of a dataset file that say what each row is.
struct Columns {
  std::vector<std::int32_t> labels;
  std::vector<std::int64_t> split;
  std::vector<std::int64_t> removed;     // empty when the file has no such column
  std::vector<std::uint8_t> confidence;  // likewise

  // The rows of a split that are not removed, in file order.
  [[nodiscard]] std::vector<std::int64_t> rows_of(std::int64_t wanted) const {
    std::vector<std::int64_t> rows;
    for (std::size_t row = 0; row < split.size(); ++row) {
      if (split[row] == wanted && (removed.empty() || removed[row] == 0)) {
        rows.push_back(static_cast<std::int64_t>(row));
      }
    }
    return rows;
  }
};

Columns read_columns(const fs::path& path) {
  const mic::h5::File file = mic::h5::open_file(to_utf8(path));
  Columns columns;
  for (const std::int64_t label : read_h5_integers(file, "labels")) {
    columns.labels.push_back(static_cast<std::int32_t>(label));
  }
  columns.split = read_h5_integers(file, "split");
  if (mic::h5::link_exists(file.get(), "removed")) {
    columns.removed = read_h5_integers(file, "removed");
  }
  if (mic::h5::link_exists(file.get(), "confidence")) {
    for (const std::int64_t rating : read_h5_integers(file, "confidence")) {
      columns.confidence.push_back(static_cast<std::uint8_t>(rating));
    }
  }
  return columns;
}

// The images of a dataset file, every value as a double.
struct Stack {
  std::size_t height = 0;
  std::size_t width = 0;
  std::size_t channels = 0;
  std::string dtype;
  std::vector<double> values;  // (rows, height, width, channels)
};

Stack read_stack(const fs::path& path) {
  const mic::h5::File file = mic::h5::open_file(to_utf8(path));
  const mic::h5::Dataset images = mic::h5::open_dataset(file.get(), "images");
  const mic::h5::DatasetInfo info = mic::h5::describe(images);
  if (info.shape.size() != 4) {
    throw std::runtime_error(std::format("{}: the images are not (rows, height, width, channels)",
                                         to_utf8(path)));
  }
  Stack stack;
  stack.height = static_cast<std::size_t>(info.shape[1]);
  stack.width = static_cast<std::size_t>(info.shape[2]);
  stack.channels = static_cast<std::size_t>(info.shape[3]);
  stack.dtype = info.dtype;
  stack.values.resize(static_cast<std::size_t>(info.element_count()));
  mic::h5::read_all(images, H5T_NATIVE_DOUBLE, stack.values.data());
  return stack;
}

// What a checkpoint's /meta says about how the network is fed and how its
// outputs are decided, as the kit reads it (kit/net_file.h) - none of mic's
// checkpoint code. src/ckpt/checkpoint.h documents the keys, and the
// defaults of those a file may leave out or hold null for.
struct Meta {
  std::vector<std::string> classes;
  std::string arch;
  std::int64_t epoch = 0;
  std::int64_t input_height = 0;
  std::int64_t input_width = 0;
  bool imagenet_norm = false;
  double threshold = 0.0;
  double min_threshold = 0.0;
  std::string recall_agg = "macro";
  std::vector<double> class_thresholds;  // empty unless the threshold mode is per-class
  std::vector<std::int32_t> fallback_classes;
  bool weighted_validation = false;  // recall weighted by the labeller's confidence
  double weight_min = 0.0;
  std::string weight_curve = "linear";
  Json rescue = Json::array();

  [[nodiscard]] bool per_class() const { return !class_thresholds.empty(); }
  [[nodiscard]] metric_oracle::Thresholds metric_thresholds() const {
    return {threshold, class_thresholds};
  }
  [[nodiscard]] detect_oracle::Thresholds detect_thresholds() const {
    detect_oracle::Thresholds thresholds;
    thresholds.global = threshold;
    thresholds.per_class = class_thresholds;
    return thresholds;
  }
};

Meta meta_of(const Json& json) {
  const auto given = [&](const char* key) -> const Json* {
    const auto found = json.find(key);
    return found != json.end() && !found->is_null() ? &*found : nullptr;
  };
  Meta meta;
  meta.classes = json.at("classes").get<std::vector<std::string>>();
  meta.arch = json.at("arch").get<std::string>();
  meta.threshold = json.at("threshold").get<double>();
  const Json& size = json.at("input_size");
  meta.input_height = size.at(0).get<std::int64_t>();
  meta.input_width = size.at(1).get<std::int64_t>();
  if (const Json* epoch = given("epoch")) {
    meta.epoch = epoch->get<std::int64_t>();
  }
  if (const Json* norm = given("imagenet_norm")) {
    meta.imagenet_norm = norm->get<bool>();
  }
  if (const Json* floor = given("min_threshold")) {
    meta.min_threshold = floor->get<double>();
  }
  if (const Json* agg = given("recall_agg")) {
    meta.recall_agg = agg->get<std::string>();
  }
  const Json* mode = given("threshold_mode");
  if (const Json* per_class = given("class_thresholds");
      per_class != nullptr && mode != nullptr && *mode == "per-class") {
    meta.class_thresholds = per_class->get<std::vector<double>>();
  }
  if (const Json* fallback = given("fallback_classes")) {
    meta.fallback_classes = fallback->get<std::vector<std::int32_t>>();
  }
  if (const Json* weighting = given("confidence_weighting")) {
    meta.weighted_validation = weighting->value("validation", false);
    meta.weight_min = weighting->value("min", 0.0);
    meta.weight_curve = weighting->value("curve", std::string("linear"));
  }
  if (const Json* rescue = given("rescue")) {
    meta.rescue = *rescue;
  }
  return meta;
}

// The probabilities the kit's network gives the self-test rows of a case, by
// dataset row: softmax of its double-precision logits. None for the cases
// whose network takes a resized snippet.
std::map<std::int64_t, std::vector<double>> selftest_of(const Json& model_case) {
  std::map<std::int64_t, std::vector<double>> out;
  const Json& rows = model_case.at("selftest_rows");
  const Json& probs = model_case.at("selftest_probs");
  for (std::size_t k = 0; k < rows.size(); ++k) {
    out[rows[k].get<std::int64_t>()] = probs.at(k).get<std::vector<double>>();
  }
  return out;
}

// ---- comparing with the kit's answers ----------------------------------------------

// How far a fraction mic works out may be from the oracle's: every sum behind
// one is exact in double on both sides, or nearly (counts; weights and
// scores, which are single-precision numbers of a few magnitudes), so only
// the rounding of the last division or two can differ (as in
// tests/metrics_test.cpp). Counts, classes and thresholds must be equal.
constexpr double kFraction = 1e-12;

// How far mic's probabilities may be from the kit network's on the CPU, where
// both see the same float32 input: mic's float32 arithmetic through the
// network moves a probability of these cases by up to about 2e-7 from the
// double-precision one; two runs of mic on the same pixels in other batches
// differ by less (about 1e-7).
constexpr double kFloatTolerance = 2e-6;

// The worse of two differences; a NaN is the worst of all.
double worse(double a, double b) { return a >= b || std::isnan(a) ? a : b; }

// The largest difference between a row of mic's probabilities and another's.
template <class Row>
double largest_gap(std::span<const float> ours, const Row& theirs) {
  if (ours.size() != theirs.size()) {
    return std::numeric_limits<double>::infinity();
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < ours.size(); ++i) {
    worst = worse(worst, std::abs(static_cast<double>(ours[i]) - static_cast<double>(theirs[i])));
  }
  return worst;
}

std::string clipped(const std::string& text) {
  return text.size() > 300 ? text.substr(0, 300) + "..." : text;
}

// Whether a value mic wrote is the expected one: the same arrays, objects,
// texts and whole numbers, other numbers within `tolerance` of the expected,
// and null where NaN is expected.
bool json_near(const Json& got, const Json& want, double tolerance) {
  if (want.is_number_float()) {
    const double expected = want.get<double>();
    if (std::isnan(expected)) {
      return got.is_null();
    }
    return got.is_number() && std::abs(got.get<double>() - expected) <= tolerance;
  }
  if (want.is_number()) {
    return got.is_number_integer() && got.get<std::int64_t>() == want.get<std::int64_t>();
  }
  if (want.is_array() || want.is_object()) {
    if (got.type() != want.type() || got.size() != want.size()) {
      return false;
    }
    for (auto it = want.begin(); it != want.end(); ++it) {
      const Json& other = want.is_array()
                              ? got[static_cast<std::size_t>(std::distance(want.begin(), it))]
                              : (got.contains(it.key()) ? got.at(it.key()) : Json());
      if (!json_near(other, it.value(), tolerance)) {
        return false;
      }
    }
    return true;
  }
  return got == want;
}

// Each member of `want` against the same member of a document mic wrote.
void expect_members(const std::string& label, const Json& document, const Json& want,
                    double tolerance) {
  for (const auto& [key, value] : want.items()) {
    if (!document.contains(key)) {
      fail(std::format("{}: {} is missing", label, key));
    } else if (!json_near(document.at(key), value, tolerance)) {
      fail(std::format("{}: {} is {}, expected {}", label, key, clipped(document.at(key).dump()),
                       clipped(value.dump())));
    }
  }
}

Json optional_number(std::optional<double> value) { return value ? Json(*value) : Json(); }

// A fraction in full, for a line that says what mic must print.
std::string in_full(double value) { return std::format("{:.17f}", value); }

// Text followed by spaces up to `width` characters (UTF-8 code points).
std::string padded(const std::string& text, std::size_t width) {
  std::size_t length = 0;
  for (const char c : text) {
    length += (static_cast<unsigned char>(c) & 0xC0U) != 0x80U ? 1 : 0;
  }
  return length < width ? text + std::string(width - length, ' ') : text;
}

// The lines mic wrote against the lines it must write, whose fractions are
// written in full: the same text around the numbers, the same whole
// numbers, and each fraction mic wrote the full one rounded to the places it
// shows.
void compare_lines(const std::string& label, const std::vector<std::string>& ours,
                   const std::vector<std::string>& expected) {
  if (ours.size() != expected.size()) {
    fail(std::format("{}: {} lines, expected {}:\n    {}\n  expected\n    {}", label, ours.size(),
                     expected.size(), join(ours, "\n    "), join(expected, "\n    ")));
    return;
  }
  for (std::size_t i = 0; i < ours.size(); ++i) {
    const Lifted a = lift_numbers(ours[i]);
    const Lifted b = lift_numbers(expected[i]);
    bool same = a.shape == b.shape;
    for (std::size_t k = 0; same && k < a.numbers.size(); ++k) {
      const std::string& x = a.numbers[k];
      const std::string& y = b.numbers[k];
      if (!contains(y, ".")) {
        same = x == y;
        continue;
      }
      const std::size_t dot = x.find('.');
      const int places = dot == std::string::npos ? 0 : static_cast<int>(x.size() - dot - 1);
      same = std::abs(std::stod(x) - std::stod(y)) <= 0.5 * std::pow(10.0, -places) + kFraction;
    }
    if (!same) {
      fail(std::format("{}: line '{}', expected '{}'", label, ours[i], expected[i]));
    }
  }
}

// ---- mic ckptinfo / mic evaluate over the model cases ---------------------------

// Where a command runs, and how near its probabilities must come to the
// double-precision ones of the kit's network.
struct Variant {
  std::string device;
  bool amp = false;
  double tolerance = 0.0;

  [[nodiscard]] std::string label() const {
    return std::format("on {}{}", device, amp ? " --amp" : "");
  }
  [[nodiscard]] std::string suffix() const { return std::format("{}{}", device, amp ? "_amp" : ""); }
};

std::vector<Variant> variants(bool cuda) {
  std::vector<Variant> out = {{"cpu", false, kFloatTolerance}};
  if (cuda) {
    // cuDNN's TensorFloat-32 moves a probability of these briefly trained
    // networks by up to about 7e-3, and mixed precision by more. Whatever
    // the probabilities, everything worked out from them must still be the
    // oracle's.
    out.push_back({"cuda", false, 3e-2});
    out.push_back({"cuda", true, 5e-2});
  }
  return out;
}

// predictions.h5 as mic evaluate writes it.
struct Predictions {
  std::vector<std::int64_t> rows;
  std::vector<std::int64_t> labels;
  std::vector<std::int64_t> predicted;
  std::vector<float> probs;
  std::vector<std::string> classes;
};

Predictions read_predictions(const fs::path& path) {
  const mic::h5::File file = mic::h5::open_file(to_utf8(path));
  if (mic::h5::read_string_attribute(file.get(), "mic_format") != std::string("predictions")) {
    throw std::runtime_error(std::format("{} is not marked as a predictions file", to_utf8(path)));
  }
  Predictions held;
  held.rows = read_h5_integers(file, "rows");
  held.labels = read_h5_integers(file, "labels");
  held.predicted = read_h5_integers(file, "predicted");
  held.classes = mic::h5::read_strings(mic::h5::open_dataset(file.get(), "classes"));
  std::size_t columns = 0;
  held.probs = read_h5_matrix(file, "probs", &columns);
  if (columns != held.classes.size() || held.probs.size() != held.rows.size() * columns ||
      held.labels.size() != held.rows.size() || held.predicted.size() != held.rows.size()) {
    throw std::runtime_error(std::format("{}: its datasets do not fit together", to_utf8(path)));
  }
  return held;
}

// The lines of a report that do not depend on where its files live.
std::vector<std::string> report_body(const fs::path& path) {
  std::vector<std::string> lines;
  for (std::string& line : read_lines(path)) {
    if (line.starts_with("checkpoint :")) {
      continue;
    }
    if (line.starts_with("dataset    :")) {
      const std::size_t split = line.find("split=");
      line = "dataset    : " + (split == std::string::npos ? std::string() : line.substr(split));
    }
    lines.push_back(std::move(line));
  }
  return lines;
}

struct Confusion {
  std::string header;
  std::vector<std::vector<std::int64_t>> rows;
};

Confusion read_confusion(const fs::path& path) {
  Confusion out;
  const std::vector<std::string> lines = read_lines(path);
  if (lines.empty()) {
    throw std::runtime_error(std::format("{} is empty", to_utf8(path)));
  }
  out.header = lines.front();
  for (std::size_t i = 1; i < lines.size(); ++i) {
    std::vector<std::int64_t> row;
    std::istringstream cells(lines[i]);
    std::string cell;
    while (std::getline(cells, cell, ',')) {
      row.push_back(std::stoll(cell));
    }
    out.rows.push_back(std::move(row));
  }
  return out;
}

// What the metrics oracle makes of one evaluation's probabilities.
struct Figures {
  std::vector<std::int32_t> labels;
  std::vector<std::uint8_t> ratings;  // empty: the dataset has no ratings
  std::vector<std::int32_t> decided;  // the final prediction of every row
  bool weighted = false;              // recall weighted by the ratings
  metric_oracle::Point point;
  std::vector<std::vector<std::int64_t>> confusion;
  std::vector<std::int64_t> class_rows;  // rows of each class
  std::optional<double> auroc;
  metric_oracle::Calibration calibration;
  std::vector<metric_oracle::ConfidenceRow> by_confidence;
};

Figures figures_of(const Meta& meta, const Predictions& held, std::vector<std::int32_t> labels,
                   std::vector<std::uint8_t> ratings) {
  Figures out;
  out.labels = std::move(labels);
  out.ratings = std::move(ratings);
  const std::size_t classes = meta.classes.size();
  const metric_oracle::Probs probs{held.probs, classes};
  const metric_oracle::Thresholds thresholds = meta.metric_thresholds();
  const std::int32_t hn = probs.hard_negative();
  out.decided = metric_oracle::final_prediction(probs, thresholds);
  out.weighted = meta.weighted_validation && !out.ratings.empty();
  std::vector<double> weights;
  if (out.weighted) {
    weights = metric_oracle::confidence_weights(out.ratings, out.labels, hn, meta.weight_min,
                                                meta.weight_curve);
  }
  out.point = metric_oracle::apply(probs, out.labels, thresholds, meta.recall_agg, weights);
  out.confusion = metric_oracle::confusion_matrix(out.labels, out.decided, classes);
  out.class_rows.assign(classes, 0);
  for (const std::int32_t label : out.labels) {
    ++out.class_rows[static_cast<std::size_t>(label)];
  }
  out.auroc = metric_oracle::genuine_auroc(probs, out.labels);
  out.calibration = metric_oracle::calibration(probs, out.labels);
  if (!out.ratings.empty()) {
    out.by_confidence = metric_oracle::recall_by_confidence(out.labels, out.decided, out.ratings, hn);
  }
  return out;
}

bool is_fallback(const Meta& meta, std::int32_t class_index) {
  return meta.per_class() && std::find(meta.fallback_classes.begin(), meta.fallback_classes.end(),
                                       class_index) != meta.fallback_classes.end();
}

// The report `mic evaluate` must write for these figures, after the line
// naming the checkpoint, its fractions in full.
std::vector<std::string> expected_report(const Meta& meta, const Figures& figures,
                                         const std::string& dataset) {
  std::vector<std::string> lines;
  lines.push_back(
      std::format("dataset    : {}  split=test  n={}", dataset, figures.labels.size()));
  if (meta.per_class()) {
    const auto [low, high] =
        std::minmax_element(meta.class_thresholds.begin(), meta.class_thresholds.end());
    lines.push_back(std::format(
        "thresholds : per-class [{} .. {}] (global fallback {}; chosen on validation)",
        in_full(*low), in_full(*high), in_full(meta.threshold)));
  } else {
    lines.push_back(std::format("threshold  : {} (chosen on validation during training)",
                                in_full(meta.threshold)));
  }
  lines.push_back(std::format("min-threshold floor            : {}", in_full(meta.min_threshold)));
  lines.push_back(std::format(
      "{} recall (genuine classes) : {}{}", meta.recall_agg, in_full(figures.point.recall),
      figures.weighted ? std::format("  [confidence-weighted: {}, min {}]", meta.weight_curve,
                                     in_full(meta.weight_min))
                       : ""));
  lines.push_back(
      std::format("HN specificity at threshold    : {}", in_full(figures.point.specificity)));
  lines.push_back(std::format("genuine acceptance rate (TPR)  : {}", in_full(figures.point.tpr)));
  lines.emplace_back("per-class recall / threshold:");
  const metric_oracle::Thresholds thresholds = meta.metric_thresholds();
  for (const metric_oracle::ClassRecall& entry : figures.point.per_class_recall) {
    const auto c = static_cast<std::size_t>(entry.class_index);
    lines.push_back(std::format("  {} {}  thr {}   (n={}){}", padded(meta.classes[c], 20),
                                in_full(entry.recall), in_full(thresholds.of(entry.class_index)),
                                figures.class_rows[c],
                                is_fallback(meta, entry.class_index) ? "  [global fallback]" : ""));
  }
  if (meta.weighted_validation && figures.ratings.empty()) {
    lines.push_back(std::format(
        "note: the checkpoint weighted recall by confidence ({}, min {}) but {} has no "
        "'confidence' column - recall here is unweighted",
        meta.weight_curve, in_full(meta.weight_min), dataset));
  }
  if (!figures.ratings.empty()) {
    lines.emplace_back("recall by confidence rating (genuine chips; 0 = unrated):");
    for (const metric_oracle::ConfidenceRow& row : figures.by_confidence) {
      const std::string weight =
          figures.weighted
              ? std::format("   weight {}", in_full(metric_oracle::confidence_weight(
                                                row.rating, meta.weight_min, meta.weight_curve)))
              : "";
      lines.push_back(std::format("  rating {}: {}/{} = {}{}", row.rating, row.recalled, row.n,
                                  in_full(row.recall), weight));
    }
  }
  if (!meta.rescue.empty()) {
    std::vector<std::string> parts;
    for (const Json& rescue : meta.rescue) {
      parts.push_back(std::format(
          "{} (alpha {}, repeat {})", meta.classes.at(rescue.at("class").get<std::size_t>()),
          in_full(rescue.at("alpha").get<double>()), rescue.at("repeat").get<std::int64_t>()));
    }
    lines.push_back("under rescue at this checkpoint: " + join(parts, "; "));
  }
  if (figures.auroc) {
    lines.push_back(std::format("genuine-vs-HN AUROC            : {}", in_full(*figures.auroc)));
  } else {
    lines.emplace_back(
        "genuine-vs-HN ROC skipped: ROC needs both genuine and hard-negative samples");
  }
  lines.push_back(std::format("ECE (genuineness score, 10 bins) : {}",
                              in_full(figures.calibration.ece)));
  return lines;
}

// Everything `mic evaluate` wrote into out_dir against the kit: predictions.h5
// holds the test rows that are not removed, with the kit network's
// probabilities for the self-test rows; the decisions in it, metrics.json,
// confusion.csv and the report are what the metrics oracle makes of the
// probabilities in it.
void check_outputs(const std::string& label, const fs::path& out_dir, const Json& model_case,
                   const Meta& meta, const Columns& columns, const std::string& dataset,
                   const Variant& variant) {
  for (const char* name : {"report.txt", "confusion.csv", "metrics.json", "predictions.h5"}) {
    if (!fs::is_regular_file(out_dir / name)) {
      fail(std::format("{}: {} was not written", label, name));
      return;
    }
  }
  const Predictions held = read_predictions(out_dir / "predictions.h5");
  const std::vector<std::int64_t> rows = columns.rows_of(kTestSplit);
  if (held.rows != rows) {
    fail(std::format("{}: predictions.h5 holds {} rows, not the {} test rows that are not removed",
                     label, held.rows.size(), rows.size()));
    return;
  }
  std::vector<std::int32_t> labels;
  std::vector<std::uint8_t> ratings;
  for (const std::int64_t row : rows) {
    labels.push_back(columns.labels[static_cast<std::size_t>(row)]);
    if (!columns.confidence.empty()) {
      ratings.push_back(columns.confidence[static_cast<std::size_t>(row)]);
    }
  }
  if (held.classes != meta.classes ||
      !std::equal(held.labels.begin(), held.labels.end(), labels.begin(), labels.end())) {
    fail(label + ": predictions.h5 does not hold the checkpoint's classes and the rows' labels");
    return;
  }

  // The self-test rows: the kit's network in double precision.
  const std::size_t classes = meta.classes.size();
  double worst = 0.0;
  for (const auto& [row, probs] : selftest_of(model_case)) {
    const auto at = std::lower_bound(rows.begin(), rows.end(), row);
    if (at == rows.end() || *at != row) {
      fail(std::format("{}: self-test row {} is not a test row", label, row));
      continue;
    }
    const auto i = static_cast<std::size_t>(at - rows.begin());
    worst = worse(worst, largest_gap(std::span(held.probs).subspan(i * classes, classes), probs));
  }
  if (!(worst <= variant.tolerance)) {
    fail(std::format("{}: the self-test rows' probabilities are up to {:.3g} from the kit "
                     "network's",
                     label, worst));
  }

  const Figures figures = figures_of(meta, held, std::move(labels), std::move(ratings));
  std::size_t differ = 0;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    differ += held.predicted[i] != figures.decided[i] ? 1 : 0;
  }
  if (differ != 0) {
    fail(std::format("{}: predictions.h5 decides {} rows otherwise than the oracle", label,
                     differ));
  }

  const Confusion written = read_confusion(out_dir / "confusion.csv");
  if (written.header != "true\\pred," + join(meta.classes, ",")) {
    fail(std::format("{}: confusion.csv header '{}'", label, written.header));
  }
  if (written.rows != figures.confusion) {
    fail(label + ": confusion.csv is not the oracle's confusion matrix");
  }

  // metrics.json: what is decided and counted exactly, fractions within
  // kFraction.
  const Json metrics = Json::parse(read_text(out_dir / "metrics.json"));
  const metric_oracle::Thresholds thresholds = meta.metric_thresholds();
  const metric_oracle::Probs probs{held.probs, classes};
  Json exact = {
      {"epoch", meta.epoch},
      {"arch", meta.arch},
      {"dataset", dataset},
      {"split", "test"},
      {"n", rows.size()},
      {"classes", meta.classes},
      {"threshold", meta.threshold},
      {"threshold_mode", meta.per_class() ? "per-class" : "global"},
      {"class_thresholds", meta.per_class() ? Json(meta.class_thresholds) : Json()},
      {"min_threshold", meta.min_threshold},
      {"recall_agg", meta.recall_agg},
      {"recall_weighted", figures.weighted},
      {"confusion", figures.confusion},
  };
  if (figures.weighted) {
    exact["confidence_weighting"] = {{"curve", meta.weight_curve}, {"min", meta.weight_min}};
  }
  Json per_class = Json::array();
  for (const metric_oracle::ClassRecall& entry : figures.point.per_class_recall) {
    const auto c = static_cast<std::size_t>(entry.class_index);
    per_class.push_back(
        {{"class", meta.classes[c]},
         {"index", entry.class_index},
         {"n", figures.class_rows[c]},
         {"recall", entry.recall},
         {"threshold", thresholds.of(entry.class_index)},
         {"global_fallback", is_fallback(meta, entry.class_index)},
         {"accepted", figures.point.accepted_counts[c]},
         {"auroc",
          optional_number(metric_oracle::class_auroc(probs, figures.labels, entry.class_index))}});
  }
  const metric_oracle::Calibration& calibration = figures.calibration;
  Json fractions = {
      {"recall", figures.point.recall},
      {"specificity", figures.point.specificity},
      {"tpr", figures.point.tpr},
      {"auroc", optional_number(figures.auroc)},
      {"ece", calibration.ece},
      {"per_class", per_class},
      {"calibration",
       {{"n_bins", 10},
        {"bins", calibration.bins},
        {"mean_pred", calibration.mean_pred},
        {"frac_genuine", calibration.frac_genuine},
        {"counts", calibration.counts}}},
  };
  if (!figures.ratings.empty()) {
    Json by_confidence = Json::array();
    for (const metric_oracle::ConfidenceRow& row : figures.by_confidence) {
      Json entry = {{"rating", row.rating},
                    {"n", row.n},
                    {"recalled", row.recalled},
                    {"recall", row.recall}};
      if (figures.weighted) {
        entry["weight"] =
            metric_oracle::confidence_weight(row.rating, meta.weight_min, meta.weight_curve);
      }
      by_confidence.push_back(std::move(entry));
    }
    fractions["recall_by_confidence"] = std::move(by_confidence);
  }
  const std::string where = label + ": metrics.json";
  expect_members(where, metrics, exact, 0.0);
  expect_members(where, metrics, fractions, kFraction);
  const Json& inference = metrics.at("inference");
  const std::vector<std::pair<const char*, bool>> facts = {
      {"checkpoint", base_name(metrics.at("checkpoint").get<std::string>()) ==
                         base_name(model_case.at("checkpoint").get<std::string>())},
      {"confidence_weighting", metrics.contains("confidence_weighting") == figures.weighted},
      {"recall_by_confidence",
       metrics.contains("recall_by_confidence") == !figures.ratings.empty()},
      {"recall_weighted", figures.weighted == model_case.at("weighted").get<bool>()},
      {"inference", inference.at("device") == variant.device && inference.at("amp") == variant.amp &&
                        inference.at("batch_size") == 48 && inference.at("threads") == 2 &&
                        inference.at("images_per_second").get<double>() > 0.0},
  };
  for (const auto& [name, holds] : facts) {
    if (!holds) {
      fail(std::format("{}: {} is not as expected", where, name));
    }
  }

  // report.txt: the checkpoint it names, then the figures line by line.
  const std::vector<std::string> report = read_lines(out_dir / "report.txt");
  const std::string tail = std::format(" (epoch {}, arch {})", meta.epoch, meta.arch);
  const std::string head = "checkpoint : ";
  if (report.empty() || !report.front().starts_with(head) || !report.front().ends_with(tail) ||
      base_name(report.front().substr(head.size(),
                                      report.front().size() - head.size() - tail.size())) !=
          base_name(model_case.at("checkpoint").get<std::string>())) {
    fail(std::format("{}: report.txt starts '{}'", label,
                     report.empty() ? std::string() : report.front()));
    return;
  }
  compare_lines(label + ": report.txt", std::vector<std::string>(report.begin() + 1, report.end()),
                expected_report(meta, figures, dataset));
}

void check_case(const fs::path& fixtures, const fs::path& out_root, const Json& model_case,
                bool cuda) {
  const std::string name = model_case.at("name").get<std::string>();
  const auto path_of = [&](const char* key) {
    return fixtures / mic::util::to_path(model_case.at(key).get<std::string>());
  };
  const std::string checkpoint = to_utf8(path_of("checkpoint"));
  const std::string run_dir = to_utf8(path_of("run"));
  const std::string dataset = to_utf8(path_of("dataset"));

  const Run described = run_mic({"ckptinfo", checkpoint, "--verify", "--device", "cpu"});
  if (described.code != 0 || !contains(described.out, "passed")) {
    fail(std::format("{}: ckptinfo --verify: exit {}: {}", name, described.code,
                     trimmed(described.err.empty() ? described.out : described.err)));
  }
  const std::string class_line =
      std::format("classes: {} ({} genuine + hard_negative)", model_case.at("classes").size(),
                  model_case.at("classes").size() - 1);
  if (!contains(described.out, class_line)) {
    fail(std::format("{}: ckptinfo does not say '{}'", name, class_line));
  }

  const Meta meta = meta_of(mic::kit::read_net_file(path_of("checkpoint")).meta);
  if (meta.classes != model_case.at("classes").get<std::vector<std::string>>() ||
      meta.arch != model_case.at("arch").get<std::string>() ||
      meta.epoch != model_case.at("epoch").get<std::int64_t>()) {
    fail(name + ": the checkpoint is not the one model_cases.json describes");
  }
  const Columns columns = read_columns(path_of("dataset"));

  for (const Variant& variant : variants(cuda)) {
    const std::string label = name + " " + variant.label();
    const fs::path out_dir = out_root / (name + "_" + variant.suffix());
    // the run directory on the CPU, the file itself on the GPU
    std::vector<std::string> arguments = {
        "evaluate", variant.device == "cpu" ? run_dir : checkpoint, dataset,
        "--device", variant.device, "--batch-size", "48", "--threads", "2",
        "--out-dir", to_utf8(out_dir)};
    if (variant.amp) {
      arguments.emplace_back("--amp");
    }
    const Run done = run_mic(arguments);
    if (done.code != 0) {
      fail(std::format("{}: exit {}: {}", label, done.code, trimmed(done.err)));
      continue;
    }
    if (!contains(done.out, "outputs written to") || !contains(done.out, "images/s")) {
      fail(label + ": the closing lines are missing");
    }
    try {
      check_outputs(label, out_dir, model_case, meta, columns, dataset, variant);
    } catch (const std::exception& error) {
      fail(std::format("{}: {}", label, error.what()));
    }
  }
}

// The options and the refusals run on the colour case with the tiny network:
// they are about the command line, and it is the quickest to run.
constexpr std::string_view kOptionsCase = "rgb8_reduced";

// The model case of that name.
const Json& case_named(const Json& listing, std::string_view name) {
  for (const Json& entry : listing.at("cases")) {
    if (entry.at("name").get<std::string>() == name) {
      return entry;
    }
  }
  throw std::runtime_error(std::format("model_cases.json has no case {}", name));
}

// --split by number and by name, and the default output directory.
void check_options(const fs::path& fixtures, const fs::path& out_root, const Json& model_case) {
  const std::string name = model_case.at("name").get<std::string>();
  const fs::path run_path = fixtures / mic::util::to_path(model_case.at("run").get<std::string>());
  const std::string run_dir = to_utf8(run_path);
  const fs::path dataset_path =
      fixtures / mic::util::to_path(model_case.at("dataset").get<std::string>());
  const std::string dataset = to_utf8(dataset_path);

  const fs::path by_number = out_root / "split_2";
  Run done = run_mic({"evaluate", run_dir, dataset, "--device", "cpu", "--split", "2", "--out-dir",
                  to_utf8(by_number)});
  if (done.code != 0) {
    fail(std::format("--split 2: exit {}: {}", done.code, trimmed(done.err)));
  } else if (report_body(by_number / "report.txt") !=
             report_body(out_root / (name + "_cpu") / "report.txt")) {
    fail("--split 2 and --split test give different reports");
  }

  const fs::path validate_dir = out_root / "validate";
  done = run_mic({"evaluate", run_dir, dataset, "--device", "cpu", "--split", "validate",
              "--threads", "0", "--out-dir", to_utf8(validate_dir)});
  if (done.code != 0 || !contains(done.out, "split=validate")) {
    fail(std::format("--split validate: exit {}: {}", done.code, trimmed(done.err)));
  } else if (Json::parse(read_text(validate_dir / "metrics.json")).at("n") !=
             read_columns(dataset_path).rows_of(kValidateSplit).size()) {
    fail("--split validate: n is not the number of validation rows that are not removed");
  }

  const fs::path default_dir = run_path / "eval_test";
  std::error_code ignored;
  fs::remove_all(default_dir, ignored);
  done = run_mic({"evaluate", run_dir, dataset, "--device", "cpu"});
  if (done.code != 0 || !fs::is_regular_file(default_dir / "report.txt")) {
    fail(std::format("no --out-dir: nothing in {} (exit {}: {})", to_utf8(default_dir),
                     done.code, trimmed(done.err)));
  }
  fs::remove_all(default_dir, ignored);
}

void check_refusals(const fs::path& fixtures, const fs::path& out_root, const Json& listing) {
  const auto path_of = [&](std::string_view model_case, const char* key) {
    return to_utf8(fixtures /
                   mic::util::to_path(case_named(listing, model_case).at(key).get<std::string>()));
  };
  const std::string weights =
      to_utf8(fixtures / mic::util::to_path(listing.at("weights").get<std::string>()));
  const fs::path unconverted_dir =
      fixtures / mic::util::to_path(listing.at("unconverted_run").get<std::string>());
  std::vector<fs::path> entries;
  for (const fs::directory_entry& entry : fs::directory_iterator(unconverted_dir)) {
    entries.push_back(entry.path());
  }
  if (entries.empty()) {
    throw std::runtime_error(std::format("{} is empty", to_utf8(unconverted_dir)));
  }
  std::sort(entries.begin(), entries.end());
  const std::string unconverted = to_utf8(unconverted_dir);
  const std::string pt_file = to_utf8(entries.front());

  const std::string checkpoint = path_of(kOptionsCase, "checkpoint");
  const std::string dataset = path_of(kOptionsCase, "dataset");
  struct Refusal {
    std::string label;
    std::string message;
    std::vector<std::string> arguments;
  };
  const std::vector<Refusal> refusals = {
      {"a dataset with other classes", "class list mismatch",
       {"evaluate", checkpoint, path_of("gray16_per_class", "dataset")}},
      {"a dataset with another band count", "4-channel images",
       {"evaluate", checkpoint, path_of("bands4_f16_weighted", "dataset")}},
      {"a weights file", "weights file", {"evaluate", weights, dataset}},
      {"a run that was never converted", "pt_to_mic.py checkpoint",
       {"evaluate", unconverted, dataset}},
      {"a PyTorch checkpoint", "pt_to_mic.py checkpoint", {"evaluate", pt_file, dataset}},
      {"a dataset in place of the checkpoint", "not a mic checkpoint",
       {"evaluate", dataset, dataset}},
      {"a split with no rows", "no rows in its test split",
       {"evaluate", checkpoint, to_utf8(fixtures / "u8_no_test_split.h5")}},
      {"ckptinfo of a dataset", "not a mic checkpoint", {"ckptinfo", dataset}},
  };
  for (const Refusal& refusal : refusals) {
    std::vector<std::string> arguments = refusal.arguments;
    if (arguments.front() == "evaluate") {
      arguments = with(std::move(arguments),
                       {"--device", "cpu", "--out-dir", to_utf8(out_root / "refused")});
    }
    expect_refusal(refusal.label, run_mic(arguments), refusal.message);
  }

  const Run described = run_mic({"ckptinfo", weights, "--verify", "--device", "cpu"});
  if (described.code != 0 || !contains(described.out, "passed") ||
      !described.out.starts_with("weights: ")) {
    fail(std::format("ckptinfo of the weights file: exit {}: {}", described.code,
                     trimmed(described.err.empty() ? described.out : described.err)));
  }

  // A state dict as torch.save writes it (here LibTorch's, without
  // BatchNorm's step counters, as torchvision's own files are) is described
  // as the weights it holds, and checked against the network it is for.
  const std::string state_dict = to_utf8(fixtures / "random_resnet18.pth");
  const Run torch_file = run_mic({"ckptinfo", state_dict});
  if (torch_file.code != 0 ||
      !torch_file.out.starts_with("weights: " + state_dict + " (a PyTorch state dict)\n") ||
      !contains(torch_file.out, "  network: resnet18, 11.69 M parameters in 122 tensors\n") ||
      !contains(torch_file.out, "  outputs: 1000 ") ||
      !contains(torch_file.out, "  fit: every tensor of resnet18 is in the file in its shape, "
                                "and nothing else is\n")) {
    fail(std::format("ckptinfo of a PyTorch state dict: exit {}: {}", torch_file.code,
                     trimmed(torch_file.err.empty() ? torch_file.out : torch_file.err)));
  }
  expect_refusal("ckptinfo --verify of a PyTorch state dict",
                 run_mic({"ckptinfo", state_dict, "--verify"}), "no self-test");
  expect_refusal("ckptinfo of a PyTorch file that fits no network",
                 run_mic({"ckptinfo", to_utf8(fixtures / "torch_nested_p2.pth")}),
                 "the weights do not fit the network");
  expect_refusal("ckptinfo of a PyTorch file of the old kind",
                 run_mic({"ckptinfo", to_utf8(fixtures / "torch_legacy.pth")}),
                 "older than 1.6");
}

// Whether `mic info` reports a usable CUDA device.
bool cuda_available() {
  const Run info = run_mic({"info"});
  if (info.code != 0) {
    throw std::runtime_error(
        std::format("mic info: exit {}: {}", info.code, trimmed(info.err)));
  }
  static const std::regex cuda_line(R"(CUDA\s+available)");
  bool cuda = false;
  std::smatch m;
  for (const std::string& line : split_lines(info.out)) {
    cuda = cuda || match_start(line, cuda_line, m);
  }
  return cuda;
}

int check_evaluate(const fs::path& fixtures) {
  const Json listing = Json::parse(read_text(fixtures / "model_cases.json"));
  const Json& cases = listing.at("cases");
  const fs::path out_root = fixtures / "evaluate_out";
  std::error_code ignored;
  fs::remove_all(out_root, ignored);
  const bool cuda = cuda_available();

  for (const Json& model_case : cases) {
    try {
      check_case(fixtures, out_root, model_case, cuda);
    } catch (const std::exception& error) {
      fail(std::format("{}: {}", model_case.at("name").get<std::string>(), error.what()));
    }
  }
  check_options(fixtures, out_root, case_named(listing, kOptionsCase));
  check_refusals(fixtures, out_root, listing);

  for (const std::string& problem : problems) {
    std::cout << "FAIL " << problem << '\n';
  }
  if (!problems.empty()) {
    std::cout << std::format("{} problem(s) across {} model cases\n", problems.size(),
                             cases.size());
    return 1;
  }
  std::cout << std::format("mic evaluate agrees with the kit on all {} model cases ({})\n",
                           cases.size(), cuda ? "CPU and CUDA" : "CPU only");
  return 0;
}

// ---- mic infer over scenes --------------------------------------------------------

// One line of a CSV file as its fields; a quoted field may hold commas and
// doubled quotes.
std::vector<std::string> csv_fields(std::string_view line) {
  std::vector<std::string> fields(1);
  bool quoted = false;
  for (std::size_t i = 0; i < line.size(); ++i) {
    const char c = line[i];
    if (quoted) {
      if (c == '"' && i + 1 < line.size() && line[i + 1] == '"') {
        fields.back() += '"';
        ++i;
      } else if (c == '"') {
        quoted = false;
      } else {
        fields.back() += c;
      }
    } else if (c == '"') {
      quoted = true;
    } else if (c == ',') {
      fields.emplace_back();
    } else {
      fields.back() += c;
    }
  }
  return fields;
}

using Table = std::vector<std::vector<std::string>>;

// The rows of a CSV file under its header, which must be `header`.
Table read_csv(const fs::path& path, std::string_view header) {
  const std::vector<std::string> lines = read_lines(path);
  if (lines.empty() || lines.front() != header) {
    throw std::runtime_error(std::format("{}: the header is not '{}'", to_utf8(path), header));
  }
  const std::size_t columns = csv_fields(header).size();
  Table rows;
  for (std::size_t i = 1; i < lines.size(); ++i) {
    rows.push_back(csv_fields(lines[i]));
    if (rows.back().size() != columns) {
      throw std::runtime_error(
          std::format("{}: line {} has {} fields", to_utf8(path), i + 1, rows.back().size()));
    }
  }
  return rows;
}

constexpr std::string_view kDetectionHeader = "image,x,y,w,h,class,score";
constexpr std::string_view kPointHeader =
    "image,label_id,class,x,y,hit,best_score,known_class";

// windows.h5 as mic infer writes it.
struct Windows {
  std::vector<std::string> images;
  std::vector<std::string> classes;
  std::vector<std::int64_t> image_width;
  std::vector<std::int64_t> image_height;
  std::vector<std::int64_t> first;
  std::vector<std::int64_t> count;
  std::vector<std::int64_t> has_ground_truth;
  std::vector<std::int64_t> window_width;
  std::vector<std::int64_t> window_height;
  std::vector<std::int64_t> x;
  std::vector<std::int64_t> y;
  std::vector<std::int64_t> predicted;
  std::vector<std::int64_t> accepted;
  std::vector<float> probs;
};

Windows read_windows(const fs::path& path) {
  const mic::h5::File file = mic::h5::open_file(to_utf8(path));
  Windows windows;
  if (mic::h5::read_string_attribute(file.get(), "mic_format") != std::string("windows")) {
    throw std::runtime_error(std::format("{} is not marked as a windows file", to_utf8(path)));
  }
  windows.images = mic::h5::read_strings(mic::h5::open_dataset(file.get(), "images"));
  windows.classes = mic::h5::read_strings(mic::h5::open_dataset(file.get(), "classes"));
  windows.image_width = read_h5_integers(file, "image_width");
  windows.image_height = read_h5_integers(file, "image_height");
  windows.first = read_h5_integers(file, "first_window");
  windows.count = read_h5_integers(file, "window_count");
  windows.has_ground_truth = read_h5_integers(file, "has_ground_truth");
  windows.window_width = read_h5_integers(file, "window_width");
  windows.window_height = read_h5_integers(file, "window_height");
  windows.x = read_h5_integers(file, "x");
  windows.y = read_h5_integers(file, "y");
  windows.predicted = read_h5_integers(file, "predicted");
  windows.accepted = read_h5_integers(file, "accepted");
  std::size_t columns = 0;
  windows.probs = read_h5_matrix(file, "probs", &columns);
  const std::size_t images = windows.images.size();
  if (columns != windows.classes.size() || windows.probs.size() != windows.x.size() * columns ||
      windows.y.size() != windows.x.size() || windows.predicted.size() != windows.x.size() ||
      windows.accepted.size() != windows.x.size() || windows.first.size() != images ||
      windows.count.size() != images || windows.has_ground_truth.size() != images ||
      windows.image_width.size() != images || windows.image_height.size() != images) {
    throw std::runtime_error(std::format("{}: its datasets do not fit together", to_utf8(path)));
  }
  return windows;
}

// The files of one `mic infer` run against each other: what summary.json
// says must be what the CSV files and windows.h5 hold.
void check_infer_outputs(const std::string& label, const fs::path& out_dir,
                         const std::string& device, bool amp, bool with_gt,
                         std::string_view windows_mode) {
  for (const char* name : {"summary.json", "detections.csv"}) {
    if (!fs::is_regular_file(out_dir / name)) {
      fail(std::format("{}: {} was not written", label, name));
      return;
    }
  }
  const Json summary = Json::parse(read_text(out_dir / "summary.json"));
  const Table detections = read_csv(out_dir / "detections.csv", kDetectionHeader);
  const Json& images = summary.at("images");
  const Json& totals = summary.at("totals");
  const auto classes = summary.at("classes").get<std::vector<std::string>>();

  long long windows = 0;
  long long found = 0;
  long long flagged = 0;
  long long matched = 0;
  long long gt_windows = 0;
  std::vector<long long> fp_counts;
  std::map<std::string, long long> rows_of;
  for (const std::vector<std::string>& row : detections) {
    ++rows_of[row[0]];
    if (std::find(classes.begin(), classes.end() - 1, row[5]) == classes.end() - 1) {
      fail(std::format("{}: a detection of '{}', which is not a genuine class", label, row[5]));
    }
  }
  for (const Json& image : images) {
    const auto path = image.at("path").get<std::string>();
    windows += image.at("windows").get<long long>();
    found += image.at("detections").get<long long>();
    flagged += image.at("flagged").get<bool>() ? 1 : 0;
    if (image.at("detections").get<long long>() != rows_of[path]) {
      fail(std::format("{}: {} has {} rows in detections.csv, summary.json says {}", label,
                       base_name(path), rows_of[path], image.at("detections").get<long long>()));
    }
    if (!image.at("gt").is_null()) {
      ++matched;
      gt_windows += image.at("windows").get<long long>();
      fp_counts.push_back(image.at("gt").at("fp_windows").get<long long>());
    }
  }
  const Json& inference = summary.at("inference");
  const Json& ground_truth = summary.at("ground_truth");
  std::vector<std::pair<const char*, bool>> facts = {
      {"totals",
       totals.at("images") == images.size() && totals.at("windows") == windows &&
           totals.at("detections") == found && totals.at("flagged_images") == flagged &&
           found == static_cast<long long>(detections.size())},
      {"inference", inference.at("device") == device && inference.at("amp") == amp &&
                        (windows == 0 || inference.at("windows_per_second").get<double>() > 0.0)},
      {"threshold_mode", summary.at("threshold_mode") ==
                             (summary.at("class_thresholds").is_null() ? "global" : "per-class")},
      {"ground_truth", ground_truth.is_null() != with_gt},
      {"gt_results.csv", fs::is_regular_file(out_dir / "gt_results.csv") == with_gt},
  };
  if (with_gt && !ground_truth.is_null()) {
    facts.emplace_back("matched_images", ground_truth.at("matched_images") == matched);
    if (ground_truth.contains("fp_counts")) {
      const std::size_t side = classes.size();
      bool square = true;
      for (const Json& confusion : ground_truth.at("confusions")) {
        square = square && confusion.at("matrix").size() == side;
        for (const Json& row : confusion.at("matrix")) {
          square = square && row.size() == side;
        }
      }
      facts.emplace_back("fp_counts",
                         ground_truth.at("fp_counts").get<std::vector<long long>>() == fp_counts);
      facts.emplace_back("windows", ground_truth.at("windows") == gt_windows);
      facts.emplace_back("per_class", ground_truth.at("per_class").size() == side - 1);
      facts.emplace_back("confusions", square && !ground_truth.at("confusions").empty() &&
                                           ground_truth.at("confusion_rows").size() == side &&
                                           ground_truth.at("confusion_cols").size() == side);
    } else {
      facts.emplace_back("analytics", gt_windows == 0);
    }
  }
  for (const auto& [name, holds] : facts) {
    if (!holds) {
      fail(std::format("{}: summary.json: {} is not as expected", label, name));
    }
  }

  // windows.h5: the images whose windows were asked for, and no others.
  long long kept = 0;
  for (const Json& image : images) {
    kept += windows_mode == "all" || (windows_mode == "gt" && !image.at("gt").is_null()) ? 1 : 0;
  }
  const fs::path windows_file = out_dir / "windows.h5";
  if (fs::is_regular_file(windows_file) != (kept != 0)) {
    fail(std::format("{}: windows.h5 {} with --windows {} and {} such image(s)", label,
                     kept != 0 ? "is missing" : "was written", windows_mode, kept));
    return;
  }
  if (kept == 0) {
    return;
  }
  const Windows held = read_windows(windows_file);
  if (static_cast<long long>(held.images.size()) != kept || held.classes != classes) {
    fail(std::format("{}: windows.h5 holds {} images, expected {}", label, held.images.size(),
                     kept));
    return;
  }
  const std::size_t width = classes.size();
  std::int64_t next = 0;
  for (std::size_t i = 0; i < held.images.size(); ++i) {
    const Json* entry = nullptr;
    for (const Json& image : images) {
      if (image.at("path") == held.images[i]) {
        entry = &image;
      }
    }
    if (entry == nullptr || held.first[i] != next ||
        held.count[i] != entry->at("windows").get<std::int64_t>() ||
        (held.has_ground_truth[i] != 0) != !entry->at("gt").is_null() ||
        held.image_width[i] != entry->at("width").get<std::int64_t>() ||
        held.image_height[i] != entry->at("height").get<std::int64_t>() ||
        held.window_width[i] != entry->at("window_width").get<std::int64_t>() ||
        held.window_height[i] != entry->at("window_height").get<std::int64_t>()) {
      fail(std::format("{}: windows.h5: image {} does not fit summary.json", label, i));
      return;
    }
    next += held.count[i];
    long long accepted = 0;
    for (std::int64_t w = held.first[i]; w < next; ++w) {
      const auto at = static_cast<std::size_t>(w);
      accepted += held.accepted[at];
      double sum = 0.0;
      for (std::size_t c = 0; c < width; ++c) {
        sum += static_cast<double>(held.probs[at * width + c]);
      }
      if (std::abs(sum - 1.0) > 1e-4 || held.predicted[at] < 0 ||
          held.predicted[at] >= static_cast<std::int64_t>(width) - 1 ||
          held.x[at] + held.window_width[i] > entry->at("width").get<std::int64_t>() ||
          held.y[at] + held.window_height[i] > entry->at("height").get<std::int64_t>()) {
        fail(std::format("{}: windows.h5: window {} of image {} is not a window", label,
                         w - held.first[i], i));
        return;
      }
    }
    if (accepted != entry->at("detections").get<long long>()) {
      fail(std::format("{}: windows.h5 accepts {} windows of image {}, summary.json has {} "
                       "detections",
                       label, accepted, i, entry->at("detections").get<long long>()));
    }
  }
  if (next != static_cast<std::int64_t>(held.x.size())) {
    fail(label + ": windows.h5 holds windows of no image");
  }
}

// ---- mic infer against the kit --------------------------------------------------------

// One image of a windows.h5, with the oracle's grid and detections for it.
struct Decided {
  std::string path;
  std::int64_t width = 0;
  std::int64_t height = 0;
  detect_oracle::Windows grid;
  std::span<const float> probs;  // one row per window, into the Windows read
  std::vector<detect_oracle::Found> found;
};

// Every image of windows.h5 against the detection oracle: its windows must
// be the oracle's grid for the window size and strides of summary.json; the
// class each is predicted as and whether it is accepted, the oracle's for
// the probabilities mic wrote; and the image's rows of detections.csv, the
// oracle's detections. `held` must outlive what is returned.
std::vector<Decided> check_decisions(const std::string& label, const fs::path& out_dir,
                                     const Meta& meta, const Windows& held) {
  const Json summary = Json::parse(read_text(out_dir / "summary.json"));
  const auto window_width = summary.at("window").at("width").get<std::int64_t>();
  const auto window_height = summary.at("window").at("height").get<std::int64_t>();
  const auto stride_x = summary.at("stride").at("x").get<std::int64_t>();
  const auto stride_y = summary.at("stride").at("y").get<std::int64_t>();
  const Table detections = read_csv(out_dir / "detections.csv", kDetectionHeader);
  const std::size_t classes = meta.classes.size();
  const detect_oracle::Thresholds thresholds = meta.detect_thresholds();
  if (held.classes != meta.classes) {
    fail(label + ": windows.h5 does not hold the checkpoint's classes");
    return {};
  }

  std::vector<Decided> decided;
  for (std::size_t i = 0; i < held.images.size(); ++i) {
    Decided image;
    image.path = held.images[i];
    image.width = held.image_width[i];
    image.height = held.image_height[i];
    image.grid = detect_oracle::windows_of(image.width, image.height, window_width,
                                           window_height, stride_x, stride_y);
    const std::string where = std::format("{}: {}", label, base_name(image.path));
    const auto first = static_cast<std::size_t>(held.first[i]);
    const auto count = static_cast<std::size_t>(held.count[i]);
    bool same = count == image.grid.count() && held.window_width[i] == image.grid.width &&
                held.window_height[i] == image.grid.height;
    for (std::size_t w = 0; same && w < count; ++w) {
      same = held.x[first + w] == image.grid.x(w) && held.y[first + w] == image.grid.y(w);
    }
    if (!same) {
      fail(std::format("{}: {} windows of {}x{} are not the oracle's {} of {}x{}", where, count,
                       held.window_width[i], held.window_height[i], image.grid.count(),
                       image.grid.width, image.grid.height));
      continue;
    }
    image.probs = std::span<const float>(held.probs).subspan(first * classes, count * classes);
    std::size_t differ = 0;
    for (std::size_t w = 0; w < count; ++w) {
      const std::span<const float> row = image.probs.subspan(w * classes, classes);
      differ += held.predicted[first + w] != detect_oracle::predicted_class(row) ||
                        (held.accepted[first + w] != 0) != detect_oracle::accepted(row, thresholds)
                    ? 1
                    : 0;
    }
    if (differ != 0) {
      fail(std::format("{}: windows.h5 predicts or accepts {} windows otherwise than the oracle",
                       where, differ));
    }
    image.found = detect_oracle::detections(image.grid, image.probs, classes, thresholds);
    Table expected;
    for (const detect_oracle::Found& f : image.found) {
      expected.push_back({image.path, std::to_string(f.x), std::to_string(f.y),
                          std::to_string(f.w), std::to_string(f.h),
                          meta.classes[static_cast<std::size_t>(f.class_index)],
                          std::format("{:.6f}", f.score)});
    }
    Table written;
    for (const std::vector<std::string>& row : detections) {
      if (row[0] == image.path) {
        written.push_back(row);
      }
    }
    if (written != expected) {
      fail(std::format("{}: detections.csv holds {} rows, not the oracle's {} detections", where,
                       written.size(), expected.size()));
    }
    decided.push_back(std::move(image));
  }
  return decided;
}

// A label's id as mic writes it: a text as it is, anything else as JSON.
std::string id_text(const Json& id) {
  return id.is_null() ? std::string() : id.is_string() ? id.get<std::string>() : id.dump();
}

// A run with --gt and every window kept, against the detection oracle: each
// image's entry in the ground-truth file, its points scored against the
// oracle's detections (gt_results.csv and the image in summary.json), the
// analytics over every window of the images that have ground truth
// (summary.json), and what mic printed of it all.
void check_ground_truth(const std::string& label, const fs::path& out_dir, const std::string& printed,
                        const Meta& meta, const std::vector<Decided>& decided,
                        const std::string& gt_path) {
  const Json document = Json::parse(read_text(mic::util::to_path(gt_path)));
  const Json summary = Json::parse(read_text(out_dir / "summary.json"));
  const Json& images = summary.at("images");
  if (images.size() != decided.size()) {
    fail(std::format("{}: windows.h5 holds {} of the {} images", label, decided.size(),
                     images.size()));
    return;
  }
  const auto window_width = summary.at("window").at("width").get<std::int64_t>();
  const auto window_height = summary.at("window").at("height").get<std::int64_t>();
  const bool native = window_width == meta.input_width && window_height == meta.input_height;
  // what mic must print, fractions in full
  std::vector<std::string> lines = {
      std::format("model input {}x{}; windows {}x{}{}", meta.input_height, meta.input_width,
                  window_width, window_height,
                  native ? " fed natively (no resize)" : " resized to it")};

  std::vector<std::optional<detect_oracle::PointScore>> scores(decided.size());
  Table points;
  std::size_t matched = 0;
  std::size_t windows = 0;
  std::size_t found = 0;
  std::size_t flagged = 0;
  for (std::size_t i = 0; i < decided.size(); ++i) {
    const Decided& image = decided[i];
    const std::string name = base_name(image.path);
    if (const Json* entry = detect_oracle::ground_truth_entry(document, name)) {
      scores[i] = detect_oracle::score_points(*entry, image.width, image.height, image.found,
                                              meta.classes);
      ++matched;
    }
    const std::optional<detect_oracle::PointScore>& gt = scores[i];
    const bool flag = !image.found.empty() || (gt && gt->hit < gt->scored);
    windows += image.grid.count();
    found += image.found.size();
    flagged += flag ? 1 : 0;
    const Json want = {
        {"path", image.path},
        {"width", image.width},
        {"height", image.height},
        {"window_width", image.grid.width},
        {"window_height", image.grid.height},
        {"windows", image.grid.count()},
        {"detections", image.found.size()},
        {"flagged", flag},
        {"gt", gt ? Json{{"scored", gt->scored},
                         {"hit", gt->hit},
                         {"fp_windows", gt->fp_windows},
                         {"unknown_classes", gt->unknown_classes}}
                  : Json()},
    };
    if (!json_near(images[i], want, 0.0)) {
      fail(std::format("{}: summary.json has {} for {}, expected {}", label,
                       clipped(images[i].dump()), name, clipped(want.dump())));
    }
    std::string gt_text;
    if (gt) {
      gt_text = std::format(", gt {}/{} hit, {} FP windows", gt->hit, gt->scored, gt->fp_windows);
      if (!gt->unknown_classes.empty()) {
        gt_text += " (unknown classes: " + join(gt->unknown_classes, ", ") + ")";
      }
      for (const detect_oracle::Point& point : gt->points) {
        points.push_back({image.path, id_text(point.id), point.class_name,
                          std::format("{:.1f}", point.x), std::format("{:.1f}", point.y),
                          point.hit ? "1" : "0",
                          point.score ? std::format("{:.6f}", *point.score) : std::string(),
                          point.known ? "1" : "0"});
      }
    }
    lines.push_back(std::format("{}: {} windows, {} detections{}{}", name, image.grid.count(),
                                image.found.size(), gt_text, flag ? "  <- flagged" : ""));
  }
  const Table written = read_csv(out_dir / "gt_results.csv", kPointHeader);
  if (written != points) {
    std::size_t i = 0;
    while (i < written.size() && i < points.size() && written[i] == points[i]) {
      ++i;
    }
    fail(std::format("{}: gt_results.csv row {} is '{}', expected '{}'", label, i + 1,
                     i < written.size() ? join(written[i], ",") : "(none)",
                     i < points.size() ? join(points[i], ",") : "(none)"));
  }
  lines.push_back(std::format("ground truth: {}/{} input images matched in {}", matched,
                              decided.size(), gt_path));

  // The analytics over every window of the images with ground truth.
  std::vector<detect_oracle::Labelled> labelled;
  for (std::size_t i = 0; i < decided.size(); ++i) {
    if (scores[i]) {
      labelled.push_back({&decided[i].grid, decided[i].probs, &*scores[i]});
    }
  }
  const std::optional<detect_oracle::Analytics> analytics =
      detect_oracle::analytics(labelled, meta.classes, meta.detect_thresholds());
  const Json& ground_truth = summary.at("ground_truth");
  Json want = {{"file", gt_path}, {"matched_images", matched}};
  if (analytics) {
    std::vector<std::string> rows(meta.classes.begin(), meta.classes.end() - 1);
    std::vector<std::string> columns = rows;
    rows.emplace_back("background");
    columns.push_back(meta.classes.back());
    Json spec = Json::array();
    for (const detect_oracle::SpecAtRecall& row : analytics->spec_at_recall) {
      spec.push_back({{"target", row.target},
                      {"threshold", row.threshold},
                      {"recall", row.recall},
                      {"specificity", row.specificity}});
    }
    Json per_class = Json::array();
    for (const detect_oracle::ClassSummary& entry : analytics->per_class) {
      per_class.push_back({{"class", entry.name},
                           {"points", entry.points},
                           {"hit", entry.hit},
                           {"classified", entry.classified},
                           {"confused", entry.confused},
                           {"rejected", entry.rejected},
                           {"auc", optional_number(entry.auc)}});
    }
    Json confusions = Json::array();
    for (const detect_oracle::Confusion& confusion : analytics->confusions) {
      confusions.push_back({{"label", confusion.label}, {"matrix", confusion.matrix}});
    }
    want.update({{"windows", analytics->windows},
                 {"windows_on_a_point", analytics->on_point},
                 {"fp_counts", analytics->fp_counts},
                 {"fp_mean", analytics->fp_mean},
                 {"fp_std", analytics->fp_std},
                 {"spec_at_recall", spec},
                 {"per_class", per_class},
                 {"confusion_rows", rows},
                 {"confusion_cols", columns},
                 {"confusions", confusions}});

    const std::vector<std::int64_t>& counts = analytics->fp_counts;
    std::string detail;
    if (counts.size() > 20) {
      const auto nonzero = std::count_if(counts.begin(), counts.end(),
                                         [](std::int64_t count) { return count != 0; });
      detail = std::format("{} of {} images with FPs, max {}", nonzero, counts.size(),
                           *std::max_element(counts.begin(), counts.end()));
    } else {
      std::vector<std::string> parts;
      for (const std::int64_t count : counts) {
        parts.push_back(std::to_string(count));
      }
      detail = "counts: [" + join(parts, ", ") + "]";
    }
    lines.push_back(std::format("false positives per image: mean {}, std {} ({})",
                                in_full(analytics->fp_mean), in_full(analytics->fp_std), detail));
    for (const detect_oracle::SpecAtRecall& row : analytics->spec_at_recall) {
      lines.push_back(std::format("  specificity at {}% recall: {} (threshold {})",
                                  std::lround(row.target * 100.0), in_full(row.specificity),
                                  in_full(row.threshold)));
    }
  }
  if (!json_near(ground_truth, want, kFraction)) {
    fail(std::format("{}: summary.json's ground_truth is {}, expected {}", label,
                     clipped(ground_truth.dump()), clipped(want.dump())));
  }

  // What was printed: the lines before the blank one, and the totals after it.
  const std::vector<std::string> all = split_lines(printed);
  const auto blank = std::find_if(all.begin(), all.end(),
                                  [](const std::string& line) { return trimmed(line).empty(); });
  std::vector<std::string> ours(all.begin(), blank);
  if (blank != all.end() && blank + 1 != all.end()) {
    ours.push_back(*(blank + 1));
  }
  lines.push_back(std::format("{} images, {} windows, {} detections, {} images flagged",
                              decided.size(), windows, found, flagged));
  compare_lines(label + ": what was printed", ours, lines);
}

// The probabilities `mic evaluate` gives each test row of a case on one
// device: what a window lying exactly on a snippet must be given.
struct RowProbabilities {
  std::map<std::int64_t, std::size_t> at;  // dataset row -> its row of probs
  std::vector<float> probs;
  std::size_t classes = 0;

  [[nodiscard]] std::optional<std::span<const float>> of(std::int64_t row) const {
    const auto found = at.find(row);
    if (found == at.end()) {
      return std::nullopt;
    }
    return std::span<const float>(probs).subspan(found->second * classes, classes);
  }
};

RowProbabilities evaluate_rows(const std::string& checkpoint, const std::string& dataset,
                               const fs::path& out_dir, const Variant& variant) {
  std::vector<std::string> arguments = {"evaluate", checkpoint,      dataset,  "--device",
                                        variant.device, "--out-dir", to_utf8(out_dir)};
  if (variant.amp) {
    arguments.emplace_back("--amp");
  }
  const Run done = run_mic(arguments);
  if (done.code != 0) {
    throw std::runtime_error(
        std::format("mic evaluate {}: exit {}: {}", variant.label(), done.code, trimmed(done.err)));
  }
  const Predictions held = read_predictions(out_dir / "predictions.h5");
  RowProbabilities out;
  out.probs = held.probs;
  out.classes = held.classes.size();
  for (std::size_t i = 0; i < held.rows.size(); ++i) {
    out.at[held.rows[i]] = i;
  }
  return out;
}

// A window whose probabilities must be given ones; the largest difference
// over a set of them.
struct Agreement {
  std::size_t windows = 0;
  double worst = 0.0;

  void add(double gap) {
    ++windows;
    worst = worse(worst, gap);
  }
  void judge(const std::string& label, std::string_view what, double tolerance) const {
    if (!(worst <= tolerance)) {
      fail(std::format("{}: {} window(s) are up to {:.3g} from {}", label, windows, worst, what));
    }
  }
};

// The window of an image at (left, top), if the grid has one there.
std::optional<std::size_t> window_at(const detect_oracle::Windows& grid, std::int64_t left,
                                     std::int64_t top) {
  for (std::size_t w = 0; w < grid.count(); ++w) {
    if (grid.x(w) == left && grid.y(w) == top) {
      return w;
    }
  }
  return std::nullopt;
}

// A scene as the kit tiled it (kit/model_cases.cpp): black, with each
// snippet the fixture lists at its place - the pixels of the lossless file.
mic::kit::Picture tiled_scene(const Stack& stack, const Json& tile) {
  mic::kit::Picture scene(tile.at("height").get<std::size_t>(), tile.at("width").get<std::size_t>(),
                          stack.channels, stack.dtype);
  const std::size_t snippet = stack.height * stack.width * stack.channels;
  for (const Json& placed : tile.at("snippets")) {
    const auto row = placed.at("row").get<std::size_t>();
    const auto left = placed.at("left").get<std::size_t>();
    const auto top = placed.at("top").get<std::size_t>();
    for (std::size_t y = 0; y < stack.height; ++y) {
      for (std::size_t x = 0; x < stack.width; ++x) {
        for (std::size_t c = 0; c < stack.channels; ++c) {
          scene.at((top + y) * scene.width + left + x, c) =
              stack.values[row * snippet + (y * stack.width + x) * stack.channels + c];
        }
      }
    }
  }
  return scene;
}

// One window of a scene as a network of three input channels takes it
// unresized (engine/preprocess.h): (3, height, width) values, integers over
// their type's largest value, one band repeated to three, ImageNet's mean
// and deviation taken off when the checkpoint asks, each rounded to float32.
void append_window_input(const mic::kit::Picture& scene, std::int64_t left, std::int64_t top,
                         std::int64_t width, std::int64_t height, bool imagenet_norm,
                         std::vector<double>& out) {
  constexpr std::array<double, 3> kMean = {0.485, 0.456, 0.406};
  constexpr std::array<double, 3> kDeviation = {0.229, 0.224, 0.225};
  const double scale = scene.dtype == "uint8" ? 255.0 : scene.dtype == "uint16" ? 65535.0 : 1.0;
  for (std::size_t c = 0; c < 3; ++c) {
    for (std::int64_t y = top; y < top + height; ++y) {
      for (std::int64_t x = left; x < left + width; ++x) {
        const std::size_t pixel = static_cast<std::size_t>(y) * scene.width + static_cast<std::size_t>(x);
        double value = scene.at(pixel, scene.channels == 1 ? 0 : c) / scale;
        if (imagenet_norm) {
          value = (value - kMean[c]) / kDeviation[c];
        }
        out.push_back(static_cast<double>(static_cast<float>(value)));
      }
    }
  }
}

// Softmax of each row of (N, K) logits, in double precision.
std::vector<double> softmax_rows(const mic::kit::Tensor& logits) {
  const auto outputs = static_cast<std::size_t>(logits.shape[1]);
  std::vector<double> probs(logits.values.size());
  for (std::size_t first = 0; first < logits.values.size(); first += outputs) {
    double top = logits.values[first];
    for (std::size_t k = 1; k < outputs; ++k) {
      top = std::max(top, logits.values[first + k]);
    }
    double sum = 0.0;
    for (std::size_t k = 0; k < outputs; ++k) {
      probs[first + k] = std::exp(logits.values[first + k] - top);
      sum += probs[first + k];
    }
    for (std::size_t k = 0; k < outputs; ++k) {
      probs[first + k] /= sum;
    }
  }
  return probs;
}

// The windows of a case's scenes against what they hold. A window lying
// exactly on a snippet holds that dataset row's pixels, so mic must give it
// the probabilities `mic evaluate` gives the row, and those of the kit's
// network for a self-test row. Where the network is small and takes the
// window unresized, some windows that straddle snippets and the black margin
// go through the kit's network as well: the first one of each scene that
// straddles two snippets, and the last one, over the margin.
void check_scene_windows(const std::string& label, const std::vector<Decided>& decided,
                         const Json& model_case, const Meta& meta,
                         const mic::kit::NetFile& net, const Stack& stack,
                         const RowProbabilities& reference, double tolerance) {
  const Json& tiles = model_case.at("infer").at("tiles");
  if (tiles.size() != decided.size()) {
    fail(std::format("{}: {} scenes, the fixture lists {}", label, decided.size(), tiles.size()));
    return;
  }
  const std::size_t classes = meta.classes.size();
  const std::map<std::int64_t, std::vector<double>> selftest = selftest_of(model_case);
  const bool unresized = meta.input_height == static_cast<std::int64_t>(stack.height) &&
                         meta.input_width == static_cast<std::int64_t>(stack.width);
  const bool through_kit = unresized && meta.arch == "tiny";
  Agreement from_evaluate;
  Agreement from_kit;
  for (std::size_t i = 0; i < tiles.size(); ++i) {
    const Json& tile = tiles[i];
    const Decided& image = decided[i];
    if (base_name(image.path) != tile.at("file").get<std::string>() ||
        image.width != tile.at("width").get<std::int64_t>() ||
        image.height != tile.at("height").get<std::int64_t>()) {
      fail(std::format("{}: {} is not the fixture's {}", label, base_name(image.path),
                       tile.at("file").get<std::string>()));
      continue;
    }
    std::set<std::size_t> on_snippets;
    for (const Json& placed : tile.at("snippets")) {
      const auto row = placed.at("row").get<std::int64_t>();
      const std::optional<std::size_t> w =
          window_at(image.grid, placed.at("left").get<std::int64_t>(),
                    placed.at("top").get<std::int64_t>());
      const std::optional<std::span<const float>> theirs = reference.of(row);
      if (!w || !theirs) {
        fail(std::format("{}: {}: no window lies on row {}, or it is no test row", label,
                         base_name(image.path), row));
        continue;
      }
      on_snippets.insert(*w);
      const std::span<const float> ours = image.probs.subspan(*w * classes, classes);
      from_evaluate.add(largest_gap(ours, *theirs));
      if (const auto kit_row = selftest.find(row); kit_row != selftest.end()) {
        from_kit.add(largest_gap(ours, kit_row->second));
      }
    }
    if (!through_kit) {
      continue;
    }
    std::vector<std::size_t> straddling;
    for (std::size_t w = 0; w < image.grid.count() && straddling.empty(); ++w) {
      if (!on_snippets.contains(w)) {
        straddling.push_back(w);
      }
    }
    if (!on_snippets.contains(image.grid.count() - 1)) {
      straddling.push_back(image.grid.count() - 1);
    }
    const mic::kit::Picture scene =
        mic::kit::for_three_channel_model(tiled_scene(stack, tile), false);
    mic::kit::Tensor input{{static_cast<std::int64_t>(straddling.size()), 3, image.grid.height,
                            image.grid.width},
                           {},
                           false};
    for (const std::size_t w : straddling) {
      append_window_input(scene, image.grid.x(w), image.grid.y(w), image.grid.width,
                          image.grid.height, meta.imagenet_norm, input.values);
    }
    const std::vector<double> probs = softmax_rows(mic::kit::forward(net, input));
    for (std::size_t k = 0; k < straddling.size(); ++k) {
      from_kit.add(largest_gap(image.probs.subspan(straddling[k] * classes, classes),
                               std::span<const double>(probs).subspan(k * classes, classes)));
    }
  }
  from_evaluate.judge(label, "the probabilities mic evaluate gives their rows", tolerance);
  from_kit.judge(label, "the kit network's probabilities", tolerance);
  if (!selftest.empty() && from_kit.windows == 0) {
    fail(label + ": no window was held against the kit's network");
  }
}

TIFF* open_tiff_for_writing(const fs::path& path) {
#ifdef _WIN32
  return TIFFOpenW(path.c_str(), "w");
#else
  return TIFFOpen(path.c_str(), "w");
#endif
}

struct TiffCloser {
  void operator()(TIFF* tiff) const noexcept { TIFFClose(tiff); }
};

// A (height, width, channels) array as an uncompressed TIFF; `floats` says
// whether the values are IEEE floats or unsigned integers.
void write_scene_tiff(const fs::path& path, const std::vector<std::byte>& pixels,
                      std::uint32_t width, std::uint32_t height, std::uint16_t channels,
                      std::size_t value_bytes, bool floats) {
  TIFF* opened = open_tiff_for_writing(path);
  if (opened == nullptr) {
    throw std::runtime_error(std::format("cannot create {}", to_utf8(path)));
  }
  const std::unique_ptr<TIFF, TiffCloser> owner(opened);
  TIFF* tiff = owner.get();
  TIFFSetField(tiff, TIFFTAG_IMAGEWIDTH, width);
  TIFFSetField(tiff, TIFFTAG_IMAGELENGTH, height);
  TIFFSetField(tiff, TIFFTAG_BITSPERSAMPLE, static_cast<int>(value_bytes * 8));
  TIFFSetField(tiff, TIFFTAG_SAMPLESPERPIXEL, static_cast<int>(channels));
  TIFFSetField(tiff, TIFFTAG_SAMPLEFORMAT,
               static_cast<int>(floats ? SAMPLEFORMAT_IEEEFP : SAMPLEFORMAT_UINT));
  TIFFSetField(tiff, TIFFTAG_PHOTOMETRIC,
               static_cast<int>(channels == 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK));
  TIFFSetField(tiff, TIFFTAG_PLANARCONFIG, static_cast<int>(PLANARCONFIG_CONTIG));
  TIFFSetField(tiff, TIFFTAG_COMPRESSION, static_cast<int>(COMPRESSION_NONE));
  TIFFSetField(tiff, TIFFTAG_ROWSPERSTRIP, std::uint32_t{16});
  std::vector<std::uint16_t> extra(
      static_cast<std::size_t>(std::max(0, static_cast<int>(channels) - (channels == 3 ? 3 : 1))),
      static_cast<std::uint16_t>(EXTRASAMPLE_UNSPECIFIED));
  if (!extra.empty()) {
    TIFFSetField(tiff, TIFFTAG_EXTRASAMPLES, static_cast<int>(extra.size()), extra.data());
  }
  const std::size_t row_bytes = static_cast<std::size_t>(width) * channels * value_bytes;
  std::vector<std::byte> row(row_bytes);
  for (std::uint32_t y = 0; y < height; ++y) {
    std::copy_n(pixels.begin() + static_cast<std::ptrdiff_t>(y * row_bytes), row_bytes,
                row.begin());
    if (TIFFWriteScanline(tiff, row.data(), y, 0) != 1) {
      throw std::runtime_error(std::format("cannot write {}", to_utf8(path)));
    }
  }
}

// The class probabilities of every window of the one image of a windows.h5.
std::vector<float> window_probabilities(const fs::path& out_dir) {
  const Windows windows = read_windows(out_dir / "windows.h5");
  if (windows.images.size() != 1) {
    throw std::runtime_error(
        std::format("{}: {} images, expected one", to_utf8(out_dir), windows.images.size()));
  }
  return windows.probs;
}

// --grayscale on a colour scene is the scene's luma fed as one band: the same
// windows as a grey file holding the luma the kit works out
// (kit/oracle_image.h), and other windows than the colours give. `scene`
// holds the pixels of the file `scene_file`; `options` say the windows.
void check_grayscale(const fs::path& out_root, const std::string& checkpoint,
                     const std::string& scene_file, const mic::kit::Picture& scene,
                     const std::vector<std::string>& options) {
  const std::string label = "infer --grayscale of " + base_name(scene_file);
  const mic::kit::Picture grey = mic::kit::for_three_channel_model(scene, true);
  std::vector<std::byte> bytes(grey.values.size());
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<std::byte>(static_cast<std::uint8_t>(grey.values[i]));
  }
  const fs::path grey_scene = out_root / "luma.tif";
  write_scene_tiff(grey_scene, bytes, static_cast<std::uint32_t>(grey.width),
                   static_cast<std::uint32_t>(grey.height), 1, 1, false);
  const auto probabilities = [&](std::vector<std::string> inputs, const char* dir) {
    const fs::path out_dir = out_root / dir;
    std::vector<std::string> arguments = {"infer", checkpoint};
    arguments.insert(arguments.end(), inputs.begin(), inputs.end());
    const Run done = run_mic(with(with(std::move(arguments), options),
                                  {"--windows", "all", "--out-dir", to_utf8(out_dir)}));
    if (done.code != 0) {
      throw std::runtime_error(
          std::format("{} ({}): exit {}: {}", label, dir, done.code, trimmed(done.err)));
    }
    return window_probabilities(out_dir);
  };
  const std::vector<float> colour = probabilities({scene_file}, "colour");
  const std::vector<float> from_grey = probabilities({to_utf8(grey_scene)}, "luma");
  const std::vector<float> grayscale = probabilities({scene_file, "--grayscale"}, "grayscale");
  const double worst = largest_gap(std::span<const float>(grayscale), from_grey);
  const double moved = largest_gap(std::span<const float>(grayscale), colour);
  if (!(worst <= 1e-6)) {
    fail(std::format("{}: {} away from the grey file", label, worst));
  }
  if (!(moved > 1e-4)) {
    fail(label + ": it changed nothing");
  }
  if (!Json::parse(read_text(out_root / "grayscale" / "summary.json")).at("grayscale").get<bool>()) {
    fail(label + ": summary.json does not record --grayscale");
  }
}
// One model case over the scenes tiled from its test snippets, with their
// ground truth.
void check_scenes(const fs::path& fixtures, const fs::path& out_root, const Json& model_case,
                  const Meta& meta, const mic::kit::NetFile& net, const Variant& variant,
                  const RowProbabilities& reference) {
  const std::string name = model_case.at("name").get<std::string>();
  const Json& spec = model_case.at("infer");
  const auto path_of = [&](const Json& from, const char* key) {
    return fixtures / mic::util::to_path(from.at(key).get<std::string>());
  };
  const std::string checkpoint = to_utf8(path_of(model_case, "checkpoint"));
  const std::string run_dir = to_utf8(path_of(model_case, "run"));
  const std::string scenes = to_utf8(path_of(spec, "scenes"));
  const std::string gt = to_utf8(path_of(spec, "gt"));
  const auto window = spec.at("window").get<std::vector<long long>>();
  const auto stride = spec.at("stride").get<std::vector<long long>>();
  const std::vector<std::string> window_options = {
      "--window-width", std::to_string(window[0]), "--window-height", std::to_string(window[1]),
      "--stride-x",     std::to_string(stride[0]), "--stride-y",      std::to_string(stride[1])};

  const std::string label = std::format("infer {} {}", name, variant.label());
  const fs::path out_dir = out_root / std::format("{}_{}", name, variant.suffix());
  // the run directory on the CPU, the file itself on the GPU; mixed
  // precision is the default there and is left to be so
  std::vector<std::string> arguments =
      with({"infer", variant.device == "cpu" ? run_dir : checkpoint, scenes}, window_options);
  arguments = with(std::move(arguments), {"--gt", gt, "--windows", "all", "--device",
                                          variant.device, "--batch-size", "32", "--out-dir",
                                          to_utf8(out_dir)});
  if (!variant.amp) {
    arguments.emplace_back("--no-amp");
  }
  const Run done = run_mic(arguments);
  if (done.code != 0) {
    fail(std::format("{}: exit {}: {}", label, done.code, trimmed(done.err)));
    return;
  }
  if (!contains(done.out, "outputs written to") || !contains(done.out, "windows/s") ||
      contains(done.out, "mixed precision") != variant.amp) {
    fail(label + ": the closing lines are not as expected");
  }
  check_infer_outputs(label, out_dir, variant.device, variant.amp, true, "all");
  const Windows held = read_windows(out_dir / "windows.h5");
  const std::vector<Decided> decided = check_decisions(label, out_dir, meta, held);
  if (decided.size() != spec.at("files").size()) {
    fail(std::format("{}: {} scenes decided, the fixture has {}", label, decided.size(),
                     spec.at("files").size()));
    return;
  }
  check_ground_truth(label, out_dir, done.out, meta, decided, gt);
  const Stack stack = read_stack(path_of(model_case, "dataset"));
  check_scene_windows(label, decided, model_case, meta, net, stack, reference, variant.tolerance);
}

// ---- mic infer over a mosaic of snippets --------------------------------------------------

// Snippets of a dataset file laid side by side, six to a line.
struct Mosaic {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint16_t channels = 0;
  std::size_t value_bytes = 0;  // 1 (uint8), 2 (uint16) or 4 (float32)
  bool floats = false;
  std::int64_t tile_width = 0;
  std::int64_t tile_height = 0;
  std::vector<std::byte> pixels;
};

constexpr std::size_t kMosaicColumns = 6;

Mosaic tile_snippets(const fs::path& dataset_file, const std::vector<std::int64_t>& rows) {
  const mic::h5::File file = mic::h5::open_file(to_utf8(dataset_file));
  const mic::h5::Dataset images = mic::h5::open_dataset(file.get(), "images");
  const mic::h5::DatasetInfo info = mic::h5::describe(images);
  if (info.shape.size() != 4 || rows.empty() || rows.size() % kMosaicColumns != 0) {
    throw std::runtime_error("the mosaic needs whole lines of snippets");
  }
  Mosaic mosaic;
  const auto tile_height = static_cast<std::size_t>(info.shape[1]);
  const auto tile_width = static_cast<std::size_t>(info.shape[2]);
  const auto channels = static_cast<std::size_t>(info.shape[3]);
  // float16 goes out as float32: the same values, and what a TIFF can hold
  mosaic.floats = info.dtype == "float16" || info.dtype == "float32";
  mosaic.value_bytes = mosaic.floats ? 4 : (info.dtype == "uint16" ? 2 : 1);
  const hid_t memory_type = mosaic.floats ? H5T_NATIVE_FLOAT
                                          : (info.dtype == "uint16" ? H5T_NATIVE_UINT16
                                                                    : H5T_NATIVE_UINT8);
  const std::size_t lines = rows.size() / kMosaicColumns;
  const std::size_t pixel = channels * mosaic.value_bytes;
  mosaic.tile_width = static_cast<std::int64_t>(tile_width);
  mosaic.tile_height = static_cast<std::int64_t>(tile_height);
  mosaic.width = static_cast<std::uint32_t>(kMosaicColumns * tile_width);
  mosaic.height = static_cast<std::uint32_t>(lines * tile_height);
  mosaic.channels = static_cast<std::uint16_t>(channels);
  mosaic.pixels.resize(static_cast<std::size_t>(mosaic.width) * mosaic.height * pixel);
  std::vector<std::byte> snippet(tile_height * tile_width * pixel);
  for (std::size_t i = 0; i < rows.size(); ++i) {
    mic::h5::read_rows(images, static_cast<hsize_t>(rows[i]), 1, memory_type, snippet.data());
    const std::size_t top = (i / kMosaicColumns) * tile_height;
    const std::size_t left = (i % kMosaicColumns) * tile_width;
    for (std::size_t y = 0; y < tile_height; ++y) {
      std::copy_n(snippet.begin() + static_cast<std::ptrdiff_t>(y * tile_width * pixel),
                  tile_width * pixel,
                  mosaic.pixels.begin() +
                      static_cast<std::ptrdiff_t>(((top + y) * mosaic.width + left) * pixel));
    }
  }
  return mosaic;
}

// For the cases whose snippets no scene file of the fixtures holds - float
// pixels, four bands: a TIFF tiled here from the first 24 test rows, with the
// windows laid exactly on the tiles. The windows are the oracle's grid and
// decisions, and each must be given the probabilities `mic evaluate` gives
// its row, and those of the kit's network for a self-test row.
void check_mosaic(const fs::path& fixtures, const fs::path& out_root, const Json& model_case,
                  const Meta& meta, const Variant& variant, const RowProbabilities& reference) {
  const std::string name = model_case.at("name").get<std::string>();
  const std::string label = std::format("infer {} mosaic {}", name, variant.label());
  const std::string checkpoint =
      to_utf8(fixtures / mic::util::to_path(model_case.at("checkpoint").get<std::string>()));
  const fs::path dataset =
      fixtures / mic::util::to_path(model_case.at("dataset").get<std::string>());
  constexpr std::size_t count = 4 * kMosaicColumns;
  std::vector<std::int64_t> rows;
  for (const auto& [row, at] : reference.at) {
    if (rows.size() < count) {
      rows.push_back(row);
    }
  }
  if (rows.size() < count) {
    fail(std::format("{}: only {} test rows", label, rows.size()));
    return;
  }

  const Mosaic mosaic = tile_snippets(dataset, rows);
  const fs::path scene = out_root / (name + "_mosaic.tif");
  write_scene_tiff(scene, mosaic.pixels, mosaic.width, mosaic.height, mosaic.channels,
                   mosaic.value_bytes, mosaic.floats);
  const fs::path out_dir = out_root / std::format("{}_mosaic_{}", name, variant.suffix());
  const Run done = run_mic({"infer", checkpoint, to_utf8(scene),
                            "--window-width", std::to_string(mosaic.tile_width),
                            "--window-height", std::to_string(mosaic.tile_height),
                            "--stride-x", std::to_string(mosaic.tile_width),
                            "--stride-y", std::to_string(mosaic.tile_height),
                            "--windows", "all", "--batch-size", "7",
                            "--device", variant.device, variant.amp ? "--amp" : "--no-amp",
                            "--out-dir", to_utf8(out_dir)});
  if (done.code != 0) {
    fail(std::format("{}: exit {}: {}", label, done.code, trimmed(done.err)));
    return;
  }
  check_infer_outputs(label, out_dir, variant.device, variant.amp, false, "all");
  const Windows held = read_windows(out_dir / "windows.h5");
  const std::vector<Decided> decided = check_decisions(label, out_dir, meta, held);
  if (decided.size() != 1 || decided.front().grid.count() != count) {
    fail(label + ": not one window per tile");
    return;
  }
  // Window i lies on tile i.
  const std::map<std::int64_t, std::vector<double>> selftest = selftest_of(model_case);
  const std::size_t classes = meta.classes.size();
  Agreement from_evaluate;
  Agreement from_kit;
  for (std::size_t i = 0; i < count; ++i) {
    const std::span<const float> ours = decided.front().probs.subspan(i * classes, classes);
    from_evaluate.add(largest_gap(ours, *reference.of(rows[i])));
    if (const auto kit_row = selftest.find(rows[i]); kit_row != selftest.end()) {
      from_kit.add(largest_gap(ours, kit_row->second));
    }
  }
  from_evaluate.judge(label, "the probabilities mic evaluate gives their rows", variant.tolerance);
  from_kit.judge(label, "the kit network's probabilities", variant.tolerance);
}

// ---- mic infer: its options and what it refuses ----------------------------------------

void check_infer_options(const fs::path& fixtures, const fs::path& out_root,
                         const Json& listing, const Meta& meta) {

  const auto path_of = [&](const Json& from, const char* key) {
    return fixtures / mic::util::to_path(from.at(key).get<std::string>());
  };
  const Json& colour = case_named(listing, kOptionsCase);
  const Json& spec = colour.at("infer");
  const std::string checkpoint = to_utf8(path_of(colour, "checkpoint"));
  const fs::path scenes = path_of(spec, "scenes");
  const std::string gt = to_utf8(path_of(spec, "gt"));
  const auto window = spec.at("window").get<std::vector<long long>>();
  const std::vector<std::string> size = {
      "--window-width", std::to_string(window[0]), "--window-height",
      std::to_string(window[1]), "--stride-x", std::to_string(window[0]), "--device", "cpu"};
  const auto infer = [&](std::vector<std::string> inputs, const std::vector<std::string>& more) {
    std::vector<std::string> arguments = {"infer", checkpoint};
    arguments.insert(arguments.end(), inputs.begin(), inputs.end());
    return run_mic(with(with(std::move(arguments), size), more));
  };
  const auto totals = [&](const fs::path& out_dir) {
    return Json::parse(read_text(out_dir / "summary.json")).at("totals");
  };

  const Json& first_scene = spec.at("tiles").at(0);
  check_grayscale(out_root, checkpoint,
                  to_utf8(scenes / mic::util::to_path(first_scene.at("file").get<std::string>())),
                  tiled_scene(read_stack(path_of(colour, "dataset")), first_scene), size);

  // A tree: one image at the top, two below it (one sharing the top one's
  // name), and files that are not images.
  const fs::path tree = out_root / "tree";
  fs::create_directories(tree / "below" / "deeper");
  fs::copy_file(scenes / "scene_1.tif", tree / "a.tif");
  fs::copy_file(scenes / "scene_1.tif", tree / "below" / "A.TIF");
  fs::copy_file(scenes / "scene_0.png", tree / "below" / "deeper" / "b.PNG");
  fs::copy_file(scenes / "gt.json", tree / "below" / "notes.json");
  std::ofstream(tree / "readme.txt") << "not an image\n";

  // the top level only, no ground truth
  fs::path out_dir = out_root / "top_level";
  Run done = infer({to_utf8(tree)}, {"--out-dir", to_utf8(out_dir)});
  if (done.code != 0) {
    fail(std::format("infer of a directory: exit {}: {}", done.code, trimmed(done.err)));
  } else {
    check_infer_outputs("infer of a directory", out_dir, "cpu", false, false, "gt");
    const Json summary = Json::parse(read_text(out_dir / "summary.json"));
    if (summary.at("totals").at("images") != 1 || contains(done.out, "WARNING") ||
        contains(done.out, "ground truth:") ||
        summary.at("stride").at("y") != summary.at("stride").at("x")) {
      fail("infer of a directory: one image, no warning, --stride-y as --stride-x expected");
    }
  }

  // all the way down: three images, and a warning about the shared name
  out_dir = out_root / "recursive";
  done = infer({to_utf8(tree)}, {"-r", "--windows", "all", "--out-dir", to_utf8(out_dir)});
  if (done.code != 0) {
    fail(std::format("infer -r: exit {}: {}", done.code, trimmed(done.err)));
  } else {
    check_infer_outputs("infer -r", out_dir, "cpu", false, false, "all");
    const Windows held = read_windows(out_dir / "windows.h5");
    check_decisions("infer -r", out_dir, meta, held);
    if (totals(out_dir).at("images") != 3 ||
        !contains(done.out, "WARNING: 1 filename(s) appear in more than one place")) {
      fail(std::format("infer -r: three images and a warning expected: {}", trimmed(done.out)));
    }
  }
  // The order of a tree is the same on every system. A folder "b" and a file
  // "b0.png" beside it: the folder's files come first, whether the system
  // parts a path with a slash (before the digits) or a backslash (after).
  {
    const fs::path ordered = out_root / "ordered";
    fs::create_directories(ordered / "b");
    fs::copy_file(scenes / "scene_0.png", ordered / "b" / "z.png");
    fs::copy_file(scenes / "scene_0.png", ordered / "b0.png");
    fs::copy_file(scenes / "scene_0.png", ordered / "a.png");
    out_dir = out_root / "ordered_out";
    done = infer({to_utf8(ordered)}, {"-r", "--out-dir", to_utf8(out_dir)});
    if (done.code != 0) {
      fail(std::format("infer -r, order: exit {}: {}", done.code, trimmed(done.err)));
    } else {
      const Json summary = Json::parse(read_text(out_dir / "summary.json"));
      std::vector<std::string> names;
      for (const Json& image : summary.at("images")) {
        names.push_back(base_name(image.at("path").get<std::string>()));
      }
      if (names != std::vector<std::string>{"a.png", "z.png", "b0.png"}) {
        fail(std::format("infer -r, order: {} (expected a.png, z.png, b0.png)",
                         join(names, ", ")));
      }
    }
  }

  // files and a directory together, in the order given; ground truth, but
  // no windows.h5
  out_dir = out_root / "mixed";
  done = infer({to_utf8(scenes / "scene_2.bmp"), to_utf8(tree / "below"),
                to_utf8(scenes / "scene_0.png")},
               {"--gt", gt, "--windows", "none", "--out-dir", to_utf8(out_dir)});
  if (done.code != 0) {
    fail(std::format("infer of files and a directory: exit {}: {}", done.code,
                     trimmed(done.err)));
  } else {
    check_infer_outputs("infer of files and a directory", out_dir, "cpu", false, true, "none");
    const Json summary = Json::parse(read_text(out_dir / "summary.json"));
    std::vector<std::string> names;
    for (const Json& image : summary.at("images")) {
      names.push_back(base_name(image.at("path").get<std::string>()));
    }
    if (names != std::vector<std::string>{"scene_2.bmp", "A.TIF", "scene_0.png"} ||
        summary.at("ground_truth").at("matched_images") != 1 ||
        !contains(done.out, "ground truth: 1/3 input images matched")) {
      fail(std::format("infer of files and a directory: images {}", join(names, ", ")));
    }
  }

  // an image smaller than the window: one window, the image's size
  {
    const std::vector<std::byte> pixels(static_cast<std::size_t>(20 * 15 * 3), std::byte{90});
    write_scene_tiff(out_root / "small.tif", pixels, 20, 15, 3, 1, false);
    out_dir = out_root / "small";
    done = infer({to_utf8(out_root / "small.tif")},
                 {"--windows", "all", "--out-dir", to_utf8(out_dir)});
    if (done.code != 0) {
      fail(std::format("infer of a small image: exit {}: {}", done.code, trimmed(done.err)));
    } else {
      check_infer_outputs("infer of a small image", out_dir, "cpu", false, false, "all");
      const Windows held = read_windows(out_dir / "windows.h5");
      check_decisions("infer of a small image", out_dir, meta, held);
      const Json image = Json::parse(read_text(out_dir / "summary.json")).at("images").at(0);
      if (image.at("windows") != 1 || image.at("window_width") != 20 ||
          image.at("window_height") != 15) {
        fail("infer of a small image: one 20x15 window expected");
      }
    }
  }

  // no --out-dir: inference_<UTC time> under the working directory
  {
    const fs::path here = out_root / "working_directory";
    fs::create_directories(here);
    const fs::path before = fs::current_path();
    fs::current_path(here);
    done = infer({to_utf8(scenes / "scene_2.bmp")}, {});
    fs::current_path(before);
    std::vector<fs::path> made;
    for (const fs::directory_entry& entry : fs::directory_iterator(here)) {
      made.push_back(entry.path());
    }
    static const std::regex stamped(R"(inference_\d{8}T\d{6}Z)");
    if (done.code != 0 || made.size() != 1 ||
        !std::regex_match(to_utf8(made.front().filename()), stamped) ||
        !fs::is_regular_file(made.front() / "summary.json")) {
      fail(std::format("infer without --out-dir: exit {}, {} directories made: {}", done.code,
                       made.size(), trimmed(done.err)));
    }
  }

  // refusals
  const Json& bands4 = case_named(listing, "bands4_f16_weighted");
  const std::string checkpoint4 = to_utf8(path_of(bands4, "checkpoint"));
  const std::string scene = to_utf8(scenes / "scene_0.png");
  const std::string weights =
      to_utf8(fixtures / mic::util::to_path(listing.at("weights").get<std::string>()));
  const std::vector<std::byte> five(static_cast<std::size_t>(40 * 40 * 5), std::byte{7});
  write_scene_tiff(out_root / "five_bands.tif", five, 40, 40, 5, 1, false);
  fs::create_directories(out_root / "no_images");
  const std::vector<std::string> common = {"--window-width", "32",       "--window-height", "32",
                                           "--stride-x",     "32",       "--device",        "cpu",
                                           "--out-dir",      to_utf8(out_root / "refused")};
  struct Refusal {
    std::string label;
    std::string message;
    std::vector<std::string> arguments;
  };
  const std::vector<Refusal> refusals = {
      {"a colour scene for a four-band model",
       "3 band(s), but the checkpoint was trained on 4-channel snippets",
       {"infer", checkpoint4, scene}},
      {"five bands for a three-channel model",
       "5 bands, but the checkpoint takes one-band or three-band images",
       {"infer", checkpoint, to_utf8(out_root / "five_bands.tif")}},
      {"--grayscale for a four-band model", "--grayscale applies to 3-channel models",
       {"infer", checkpoint4, scene, "--grayscale"}},
      {"text named .png", "not an image this program reads",
       {"infer", checkpoint, to_utf8(fixtures / "scenes" / "text.png")}},
      {"a cut-off PNG", "cut_short.png",
       {"infer", checkpoint, to_utf8(fixtures / "scenes" / "cut_short.png")}},
      {"an input that is not there", "input not found",
       {"infer", checkpoint, to_utf8(out_root / "nothing.png")}},
      {"a directory with no images", "no image files found",
       {"infer", checkpoint, to_utf8(out_root / "no_images")}},
      {"a weights file", "weights file", {"infer", weights, scene}},
      {"a dataset in place of the checkpoint", "not a mic checkpoint",
       {"infer", to_utf8(path_of(colour, "dataset")), scene}},
      {"ground truth that is not JSON", "is not a ground-truth JSON file",
       {"infer", checkpoint, scene, "--gt", to_utf8(fixtures / "scenes" / "text.png")}},
  };
  for (const Refusal& refusal : refusals) {
    expect_refusal("infer: " + refusal.label, run_mic(with(refusal.arguments, common)),
                   refusal.message);
  }

  // An output folder that cannot be made - here one under a file - is refused
  // before the images are scored, not after.
  expect_refusal("infer: an output folder that cannot be made",
                 run_mic({"infer", checkpoint, scene, "--window-width", "32", "--window-height",
                          "32", "--stride-x", "32", "--device", "cpu", "--out-dir",
                          to_utf8(out_root / "five_bands.tif" / "out")}),
                 "cannot make the folder");

  // what the command line itself turns away, before anything is loaded
  const std::vector<std::pair<std::string, std::vector<std::string>>> misuses = {
      {"no --stride-x",
       {"infer", checkpoint, scene, "--window-width", "32", "--window-height", "32"}},
      {"--stride-x 0", with({"infer", checkpoint, scene, "--stride-x", "0"},
                            {"--window-width", "32", "--window-height", "32"})},
      {"--windows some", with({"infer", checkpoint, scene, "--windows", "some"}, common)},
      {"--device gpu", with({"infer", checkpoint, scene, "--device", "gpu"},
                            {"--window-width", "32", "--window-height", "32", "--stride-x",
                             "32"})},
      {"no images", with({"infer", checkpoint}, common)},
  };
  for (const auto& [what, arguments] : misuses) {
    const Run refused = run_mic(arguments);
    if (refused.code == 0 || refused.code == 1 || trimmed(refused.err).empty()) {
      fail(std::format("infer with {}: exit {}, a usage error expected: {}", what, refused.code,
                       trimmed(refused.err)));
    }
  }
  if (fs::exists(out_root / "refused")) {
    fail("a refused infer left an output directory behind");
  }
}

int check_infer(const fs::path& fixtures) {
  const Json listing = Json::parse(read_text(fixtures / "model_cases.json"));
  const Json& cases = listing.at("cases");
  const fs::path out_root = fixtures / "infer_out";
  std::error_code ignored;
  fs::remove_all(out_root, ignored);
  fs::create_directories(out_root);
  const bool cuda = cuda_available();

  std::map<std::string, Meta> metas;
  std::size_t with_scenes = 0;
  for (const Json& model_case : cases) {
    const std::string name = model_case.at("name").get<std::string>();
    try {
      const auto path_of = [&](const char* key) {
        return fixtures / mic::util::to_path(model_case.at(key).get<std::string>());
      };
      const mic::kit::NetFile net = mic::kit::read_net_file(path_of("checkpoint"));
      const Meta& meta = metas.emplace(name, meta_of(net.meta)).first->second;
      const bool scenes = !model_case.at("infer").is_null();
      with_scenes += scenes ? 1 : 0;
      for (const Variant& variant : variants(cuda)) {
        const RowProbabilities reference =
            evaluate_rows(to_utf8(path_of("checkpoint")), to_utf8(path_of("dataset")),
                          out_root / std::format("{}_evaluate_{}", name, variant.suffix()), variant);
        if (scenes) {
          check_scenes(fixtures, out_root, model_case, meta, net, variant, reference);
        } else {
          check_mosaic(fixtures, out_root, model_case, meta, variant, reference);
        }
      }
    } catch (const std::exception& error) {
      fail(std::format("infer {}: {}", name, error.what()));
    }
  }
  try {
    check_infer_options(fixtures, out_root, listing, metas.at(std::string(kOptionsCase)));
  } catch (const std::exception& error) {
    fail(std::format("infer options: {}", error.what()));
  }

  for (const std::string& problem : problems) {
    std::cout << "FAIL " << problem << '\n';
  }
  if (!problems.empty()) {
    std::cout << std::format("{} problem(s) across {} model cases\n", problems.size(),
                             cases.size());
    return 1;
  }
  std::cout << std::format(
      "mic infer agrees with the kit on the scenes of {} model cases and on mosaics of the "
      "other {} ({})\n",
      with_scenes, cases.size() - with_scenes, cuda ? "CPU and CUDA" : "CPU only");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  if (argc != 3 || (mode != "fixtures" && mode != "evaluate" && mode != "infer")) {
    std::cerr << "usage: mic_cli_test fixtures|evaluate|infer <fixture directory>\n";
    return 2;
  }
  try {
    const fs::path fixtures = fs::absolute(fs::path(argv[2]));
    if (mode == "infer") {
      return check_infer(fixtures);
    }
    return mode == "fixtures" ? check_fixtures(fixtures) : check_evaluate(fixtures);
  } catch (const std::exception& error) {
    std::cout << "FAIL " << error.what() << '\n';
    return 1;
  }
}
