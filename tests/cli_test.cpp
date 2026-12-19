// The mic command line, end to end. mic::app::run_cli() is all of the
// executable but main()'s few lines, so these tests call it in-process and
// read what it printed and wrote.
//
//   mic_cli_test fixtures DIR   `mic validate` and `mic readbench` over the
//                               dataset files of tests/make_fixtures.py: the
//                               rows, classes, split counts, image format and
//                               checksums numpy computed, through direct reads
//                               and through HDF5; every invalid file refused
//                               with its expected message.
//   mic_cli_test evaluate DIR   `mic ckptinfo` and `mic evaluate` over the
//                               model cases of tests/make_model_fixtures.py:
//                               each converted checkpoint passes its
//                               self-test, and evaluate writes the report
//                               evaluate.py wrote - the same lines, the same
//                               counts, fractions equal to the four decimals
//                               printed - and the same confusion matrix. Cases
//                               whose uint8 images are resized are compared
//                               loosely (Python rounds those to whole grey
//                               levels, mic does not: engine/preprocess.h).
//                               With CUDA the cases run there too, in full and
//                               in mixed precision, within looser bounds. Then
//                               the refusals.
//   mic_cli_test infer DIR      `mic infer` over the same model cases. Where
//                               inference.py could be run (scenes Pillow can
//                               write), mic prints the lines it printed and
//                               writes the detections and ground-truth
//                               results it wrote. For every case, a scene
//                               tiled here from the dataset's test snippets,
//                               with the windows laid on the tiles, must give
//                               each window the probabilities `mic evaluate`
//                               gives that row - which covers float scenes
//                               and scenes of more than three bands. Then the
//                               options and the refusals.
//
// mic's outputs go to DIR/evaluate_out and DIR/infer_out.
#include "cli_support.h"

#include "apps/mic/cli.h"
#include "h5/h5.h"
#include "util/path.h"

#include <nlohmann/json.hpp>
#include <tiffio.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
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

// ---- mic ckptinfo / mic evaluate over the model cases ---------------------------

// The lines of a report that do not depend on where its files live. evaluate.py
// adds lines about its figures; mic draws none.
std::vector<std::string> report_body(const fs::path& path) {
  std::vector<std::string> lines;
  for (std::string& line : read_lines(path)) {
    if (line.starts_with("checkpoint :") || line.starts_with("history plot skipped") ||
        line.starts_with("roc_per_class.png shows")) {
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

// Line by line: the same text around the numbers, whole numbers within
// count_slack of each other, fractions within tolerance.
void compare_reports(const std::string& label, const std::vector<std::string>& ours,
                     const std::vector<std::string>& theirs, double tolerance,
                     double count_slack, std::string_view reference = "evaluate.py") {
  if (ours.size() != theirs.size()) {
    fail(std::format("{}: report has {} lines, {}'s has {}", label, ours.size(), reference,
                     theirs.size()));
    return;
  }
  for (std::size_t i = 0; i < ours.size(); ++i) {
    const Lifted a = lift_numbers(ours[i]);
    const Lifted b = lift_numbers(theirs[i]);
    if (a.shape != b.shape) {
      fail(std::format("{}: line '{}', {} wrote '{}'", label, ours[i], reference, theirs[i]));
      continue;
    }
    for (std::size_t k = 0; k < a.numbers.size(); ++k) {
      const std::string& x = a.numbers[k];
      const std::string& y = b.numbers[k];
      const bool whole = !contains(x, ".") && !contains(y, ".");
      if (std::abs(std::stod(x) - std::stod(y)) > (whole ? count_slack : tolerance)) {
        fail(std::format("{}: {} against {}'s {} in line '{}'", label, x, reference, y,
                         ours[i]));
      }
    }
  }
}

struct Confusion {
  std::string header;
  std::vector<std::vector<long long>> rows;
};

Confusion read_confusion(const fs::path& path) {
  Confusion out;
  const std::vector<std::string> lines = read_lines(path);
  if (lines.empty()) {
    throw std::runtime_error(std::format("{} is empty", to_utf8(path)));
  }
  out.header = lines.front();
  for (std::size_t i = 1; i < lines.size(); ++i) {
    std::vector<long long> row;
    std::istringstream cells(lines[i]);
    std::string cell;
    while (std::getline(cells, cell, ',')) {
      row.push_back(std::stoll(cell));
    }
    out.rows.push_back(std::move(row));
  }
  return out;
}

long long total(const std::vector<std::vector<long long>>& matrix) {
  long long sum = 0;
  for (const auto& row : matrix) {
    for (const long long cell : row) {
      sum += cell;
    }
  }
  return sum;
}

void check_outputs(const std::string& label, const fs::path& out_dir, const Json& model_case,
                   const fs::path& python_dir, double tolerance, long long count_slack,
                   const std::string& device, bool amp) {
  for (const char* name : {"report.txt", "confusion.csv", "metrics.json", "predictions.h5"}) {
    if (!fs::is_regular_file(out_dir / name)) {
      fail(std::format("{}: {} was not written", label, name));
      return;
    }
  }
  compare_reports(label, report_body(out_dir / "report.txt"),
                  report_body(python_dir / "report.txt"), tolerance,
                  static_cast<double>(count_slack));

  const Json metrics = Json::parse(read_text(out_dir / "metrics.json"));
  const Confusion ours = read_confusion(out_dir / "confusion.csv");
  // Only the counts of evaluate.py's file: numpy writes its header in Latin-1.
  const Confusion reference = read_confusion(python_dir / "confusion.csv");
  const auto classes = metrics.at("classes").get<std::vector<std::string>>();
  if (ours.header != "true\\pred," + join(classes, ",")) {
    fail(std::format("{}: confusion.csv header '{}'", label, ours.header));
  }
  long long distance = 0;
  for (std::size_t r = 0; r < std::min(ours.rows.size(), reference.rows.size()); ++r) {
    for (std::size_t c = 0; c < std::min(ours.rows[r].size(), reference.rows[r].size()); ++c) {
      distance += std::llabs(ours.rows[r][c] - reference.rows[r][c]);
    }
  }
  if (ours.rows.size() != reference.rows.size() || distance > 2 * count_slack) {
    fail(std::format("{}: confusion matrix is {} decisions away from evaluate.py's", label,
                     distance));
  }

  const long long rows = model_case.at("rows").get<long long>();
  const bool per_class = model_case.at("per_class").get<bool>();
  const Json& inference = metrics.at("inference");
  const Json& auroc = metrics.at("auroc");
  long long binned = 0;
  for (const Json& count : metrics.at("calibration").at("counts")) {
    binned += count.get<long long>();
  }
  const std::vector<std::pair<const char*, bool>> facts = {
      {"n", metrics.at("n") == rows},
      {"split", metrics.at("split") == model_case.at("split")},
      {"confusion",
       metrics.at("confusion").get<std::vector<std::vector<long long>>>() == ours.rows &&
           total(ours.rows) == rows},
      {"threshold_mode", metrics.at("threshold_mode") == (per_class ? "per-class" : "global")},
      {"class_thresholds", !metrics.at("class_thresholds").is_null() == per_class},
      {"recall_weighted", metrics.at("recall_weighted") == model_case.at("weighted")},
      {"recall_by_confidence",
       metrics.contains("recall_by_confidence") == model_case.at("rated").get<bool>()},
      {"per_class",
       !metrics.at("per_class").empty() && metrics.at("per_class").size() < classes.size()},
      {"calibration", binned == rows},
      {"inference", inference.at("device") == device && inference.at("amp") == amp &&
                        inference.at("images_per_second").get<double>() > 0.0},
      {"auroc", auroc.is_number() && auroc.get<double>() > 0.5 && auroc.get<double>() <= 1.0},
  };
  for (const auto& [name, holds] : facts) {
    if (!holds) {
      fail(std::format("{}: metrics.json: {} is not as expected", label, name));
    }
  }

  const std::string head = read_text(out_dir / "predictions.h5").substr(0, 8);
  if (head != std::string("\x89HDF\r\n\x1a\n", 8)) {
    fail(label + ": predictions.h5 is not an HDF5 file");
  }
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
  const fs::path python_dir = path_of("python");
  const bool loose = model_case.at("rounded_resize").get<bool>();
  const long long rows = model_case.at("rows").get<long long>();

  const Run described = run_mic({"ckptinfo", checkpoint, "--verify", "--device", "cpu"});
  if (described.code != 0 || !contains(described.out, "passed")) {
    fail(std::format("{}: ckptinfo --verify: exit {}: {}", name, described.code,
                     trimmed(described.err.empty() ? described.out : described.err)));
  }
  static const std::regex class_line(R"(classes: \d+ \(\d+ genuine \+ hard_negative\))");
  if (!std::regex_search(described.out, class_line)) {
    fail(name + ": ckptinfo does not describe the classes");
  }

  struct Variant {
    std::string device;
    bool amp;
    double tolerance;
    long long count_slack;
  };
  // Loose bounds are for decisions that may fall the other way: a tenth of
  // the split, and fractions that move with them.
  std::vector<Variant> variants = {{"cpu", false, loose ? 0.1 : 1.01e-4, loose ? rows / 10 : 0}};
  if (cuda) {
    // cuDNN's TensorFloat-32 moves a score by about 1e-3 and mixed precision
    // by about 1e-2: a few samples at the threshold may fall the other way,
    // and one of them is 0.04 of a class of 27.
    for (const auto& [amp, slack] : {std::pair{false, 2LL}, std::pair{true, 3LL}}) {
      const long long allowed = loose ? rows / 10 : slack;
      variants.push_back({"cuda", amp, 0.04 * static_cast<double>(allowed), allowed});
    }
  }
  for (const Variant& variant : variants) {
    const std::string label =
        std::format("{} on {}{}", name, variant.device, variant.amp ? " --amp" : "");
    const fs::path out_dir = out_root / std::format("{}_{}{}", name, variant.device,
                                                    variant.amp ? "_amp" : "");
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
      check_outputs(label, out_dir, model_case, python_dir, variant.tolerance,
                    variant.count_slack, variant.device, variant.amp);
    } catch (const std::exception& error) {
      fail(std::format("{}: {}", label, error.what()));
    }
  }
}

// --split by number and by name, and the default output directory.
void check_options(const fs::path& fixtures, const fs::path& out_root, const Json& model_case) {
  const std::string name = model_case.at("name").get<std::string>();
  const fs::path run_path = fixtures / mic::util::to_path(model_case.at("run").get<std::string>());
  const std::string run_dir = to_utf8(run_path);
  const std::string dataset =
      to_utf8(fixtures / mic::util::to_path(model_case.at("dataset").get<std::string>()));

  const fs::path by_number = out_root / "split_2";
  Run done = run_mic({"evaluate", run_dir, dataset, "--device", "cpu", "--split", "2", "--out-dir",
                  to_utf8(by_number)});
  if (done.code != 0) {
    fail(std::format("--split 2: exit {}: {}", done.code, trimmed(done.err)));
  } else if (report_body(by_number / "report.txt") !=
             report_body(out_root / (name + "_cpu") / "report.txt")) {
    fail("--split 2 and --split test give different reports");
  }

  done = run_mic({"evaluate", run_dir, dataset, "--device", "cpu", "--split", "validate",
              "--threads", "0", "--out-dir", to_utf8(out_root / "validate")});
  if (done.code != 0 || !contains(done.out, "split=validate")) {
    fail(std::format("--split validate: exit {}: {}", done.code, trimmed(done.err)));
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
    for (const Json& entry : listing.at("cases")) {
      if (entry.at("name").get<std::string>() == model_case) {
        return to_utf8(fixtures / mic::util::to_path(entry.at(key).get<std::string>()));
      }
    }
    throw std::runtime_error(std::format("model_cases.json has no case {}", model_case));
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

  const std::string checkpoint = path_of("rgb8_native", "checkpoint");
  const std::string dataset = path_of("rgb8_native", "dataset");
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

  // A state dict as PyTorch saved it is described as the weights it holds,
  // and checked against the network it is for.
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
    check_case(fixtures, out_root, model_case, cuda);
  }
  check_options(fixtures, out_root, cases.at(0));
  check_refusals(fixtures, out_root, listing);

  for (const std::string& problem : problems) {
    std::cout << "FAIL " << problem << '\n';
  }
  if (!problems.empty()) {
    std::cout << std::format("{} problem(s) across {} model cases\n", problems.size(),
                             cases.size());
    return 1;
  }
  std::cout << std::format("mic evaluate agrees with evaluate.py on all {} model cases ({})\n",
                           cases.size(), cuda ? "CPU and CUDA" : "CPU only");
  return 0;
}

// ---- mic infer over scenes --------------------------------------------------------

// The last part of a path written with either kind of slash.
std::string base_name(std::string_view path) {
  const std::size_t slash = path.find_last_of("/\\");
  return std::string(slash == std::string_view::npos ? path : path.substr(slash + 1));
}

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

// How far two runs of the same windows may be apart: scores within
// `tolerance`, and up to `slack` decisions falling the other way.
struct Bounds {
  double tolerance = 0.0;
  long long slack = 0;
};

// detections.csv against another: the same windows accepted as the same
// classes, in the same order when no decision may differ.
void compare_detections(const std::string& label, const Table& ours, const Table& theirs,
                        const Bounds& bounds, std::string_view reference) {
  const auto keyed = [](const Table& rows) {
    std::vector<std::pair<std::string, double>> out;
    for (const std::vector<std::string>& row : rows) {
      out.emplace_back(std::format("{} at {},{} {}x{} as {}", base_name(row[0]), row[1], row[2],
                                   row[3], row[4], row[5]),
                       std::stod(row[6]));
    }
    return out;
  };
  const std::vector<std::pair<std::string, double>> a = keyed(ours);
  const std::vector<std::pair<std::string, double>> b = keyed(theirs);
  std::map<std::string, double> theirs_by_window(b.begin(), b.end());
  std::map<std::string, double> ours_by_window(a.begin(), a.end());
  long long apart = 0;
  for (const auto& [window, score] : a) {
    const auto found = theirs_by_window.find(window);
    if (found == theirs_by_window.end()) {
      ++apart;
    } else if (std::abs(found->second - score) > bounds.tolerance) {
      fail(std::format("{}: {} scores {}, {} has {}", label, window, score, reference,
                       found->second));
    }
  }
  for (const std::pair<std::string, double>& theirs_entry : b) {
    apart += ours_by_window.contains(theirs_entry.first) ? 0 : 1;
  }
  if (apart > bounds.slack) {
    fail(std::format("{}: {} detections are not {}'s ({} here, {} there)", label, apart,
                     reference, ours.size(), theirs.size()));
  }
  if (bounds.slack == 0 && apart == 0) {
    for (std::size_t i = 0; i < a.size(); ++i) {
      if (a[i].first != b[i].first) {
        fail(std::format("{}: detections are not in {}'s order at row {}", label, reference,
                         i + 1));
        break;
      }
    }
  }
}

// gt_results.csv against another: the points are the same whatever the
// network says; whether they are hit, and how well, is the network's.
void compare_points(const std::string& label, const Table& ours, const Table& theirs,
                    const Bounds& bounds, std::string_view reference) {
  if (ours.size() != theirs.size()) {
    fail(std::format("{}: {} ground-truth points, {} has {}", label, ours.size(), reference,
                     theirs.size()));
    return;
  }
  long long apart = 0;
  for (std::size_t i = 0; i < ours.size(); ++i) {
    const std::vector<std::string>& a = ours[i];
    const std::vector<std::string>& b = theirs[i];
    if (base_name(a[0]) != base_name(b[0]) || a[1] != b[1] || a[2] != b[2] || a[3] != b[3] ||
        a[4] != b[4] || a[7] != b[7]) {
      fail(std::format("{}: point {} is '{}', {} has '{}'", label, i + 1, join(a, ","),
                       reference, join(b, ",")));
      continue;
    }
    if (a[5] != b[5] || a[6].empty() != b[6].empty()) {
      ++apart;
    } else if (!a[6].empty() && std::abs(std::stod(a[6]) - std::stod(b[6])) > bounds.tolerance) {
      fail(std::format("{}: point {} is hit with score {}, {} has {}", label, i + 1, a[6],
                       reference, b[6]));
    }
  }
  if (apart > bounds.slack) {
    fail(std::format("{}: {} points are hit here and missed in {}, or the reverse", label,
                     apart, reference));
  }
}

// What mic printed up to the blank line before its totals, and what
// inference.py printed up to its last line: the same lines, but for the path
// of the ground-truth file.
std::vector<std::string> infer_lines(const std::string& text, bool mic) {
  std::vector<std::string> lines;
  for (const std::string& line : split_lines(text)) {
    if (mic && trimmed(line).empty()) {
      break;
    }
    if (line.starts_with("outputs written to") || line.starts_with("report:")) {
      continue;
    }
    const std::size_t matched = line.find(" matched in ");
    lines.push_back(line.starts_with("ground truth:") && matched != std::string::npos
                        ? line.substr(0, matched)
                        : line);
  }
  return lines;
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

// windows.h5 as mic infer writes it.
struct Windows {
  std::vector<std::string> images;
  std::vector<std::string> classes;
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
  if (columns != windows.classes.size() || windows.probs.size() != windows.x.size() * columns ||
      windows.y.size() != windows.x.size() || windows.predicted.size() != windows.x.size() ||
      windows.accepted.size() != windows.x.size() ||
      windows.first.size() != windows.images.size() ||
      windows.count.size() != windows.images.size() ||
      windows.has_ground_truth.size() != windows.images.size()) {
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

// One model case over the scenes inference.py was run on.
void check_infer_case(const fs::path& fixtures, const fs::path& out_root, const Json& model_case,
                      bool cuda) {
  const std::string name = model_case.at("name").get<std::string>();
  const Json& spec = model_case.at("infer");
  const auto path_of = [&](const Json& from, const char* key) {
    return fixtures / mic::util::to_path(from.at(key).get<std::string>());
  };
  const std::string checkpoint = to_utf8(path_of(model_case, "checkpoint"));
  const std::string run_dir = to_utf8(path_of(model_case, "run"));
  const std::string scenes = to_utf8(path_of(spec, "scenes"));
  const std::string gt = to_utf8(path_of(spec, "gt"));
  const fs::path python_dir = path_of(spec, "python");
  const auto window = spec.at("window").get<std::vector<long long>>();
  const auto stride = spec.at("stride").get<std::vector<long long>>();
  const bool loose = model_case.at("rounded_resize").get<bool>();

  const Table python_found = read_csv(python_dir / "detections.csv", kDetectionHeader);
  const Table python_points = read_csv(python_dir / "gt_results.csv", kPointHeader);
  const std::vector<std::string> python_lines =
      infer_lines(read_text(python_dir / "stdout.txt"), false);

  struct Variant {
    std::string device;
    bool amp;
    Bounds bounds;
  };
  // On the CPU in full precision the two programs run the same arithmetic.
  // Where Python rounds resized uint8 windows to whole grey levels and mic
  // does not, a tenth of the windows may be decided the other way.
  const long long total_windows = 180;
  std::vector<Variant> variants = {
      {"cpu", false, loose ? Bounds{0.1, total_windows / 10} : Bounds{1.01e-4, 0}}};
  if (cuda) {
    // TensorFloat-32 and mixed precision move a score by up to about 1e-2:
    // a few windows at a threshold may fall the other way.
    variants.push_back({"cuda", false, loose ? Bounds{0.1, total_windows / 10} : Bounds{3e-2, 3}});
    variants.push_back({"cuda", true, loose ? Bounds{0.1, total_windows / 10} : Bounds{5e-2, 4}});
  }
  for (const Variant& variant : variants) {
    const std::string label =
        std::format("infer {} on {}{}", name, variant.device, variant.amp ? " --amp" : "");
    const fs::path out_dir = out_root / std::format("{}_{}{}", name, variant.device,
                                                    variant.amp ? "_amp" : "");
    // the run directory on the CPU, the file itself on the GPU; mixed
    // precision is the default there and is left to be so
    std::vector<std::string> arguments = {
        "infer", variant.device == "cpu" ? run_dir : checkpoint, scenes,
        "--window-width", std::to_string(window[0]), "--window-height",
        std::to_string(window[1]), "--stride-x", std::to_string(stride[0]),
        "--stride-y", std::to_string(stride[1]), "--gt", gt,
        "--device", variant.device, "--batch-size", "32",
        "--out-dir", to_utf8(out_dir)};
    if (!variant.amp) {
      arguments.emplace_back("--no-amp");
    }
    const Run done = run_mic(arguments);
    if (done.code != 0) {
      fail(std::format("{}: exit {}: {}", label, done.code, trimmed(done.err)));
      continue;
    }
    if (!contains(done.out, "outputs written to") || !contains(done.out, "windows/s") ||
        contains(done.out, "mixed precision") != variant.amp) {
      fail(label + ": the closing lines are not as expected");
    }
    try {
      check_infer_outputs(label, out_dir, variant.device, variant.amp, true, "gt");
      const Bounds& bounds = variant.bounds;
      // What is printed: the same lines. Where decisions may differ, every
      // number in them may move by as many - the files below are the closer
      // check there.
      const bool exact = bounds.slack == 0;
      const auto slack = static_cast<double>(bounds.slack);
      compare_reports(label, infer_lines(done.out, true), python_lines,
                      exact ? bounds.tolerance : slack, slack, "inference.py");
      compare_detections(label, read_csv(out_dir / "detections.csv", kDetectionHeader),
                         python_found, bounds, "inference.py");
      compare_points(label, read_csv(out_dir / "gt_results.csv", kPointHeader), python_points,
                     bounds, "inference.py");
    } catch (const std::exception& error) {
      fail(std::format("{}: {}", label, error.what()));
    }
  }
}

// ---- mic infer against mic evaluate ---------------------------------------------------

struct TiffCloser {
  void operator()(TIFF* tiff) const noexcept { TIFFClose(tiff); }
};

// A (height, width, channels) array as an uncompressed TIFF; `floats` says
// whether the values are IEEE floats or unsigned integers.
void write_scene_tiff(const fs::path& path, const std::vector<std::byte>& pixels,
                      std::uint32_t width, std::uint32_t height, std::uint16_t channels,
                      std::size_t value_bytes, bool floats) {
#ifdef _WIN32
  TIFF* opened = TIFFOpenW(path.c_str(), "w");
#else
  TIFF* opened = TIFFOpen(path.c_str(), "w");
#endif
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

Mosaic tile_snippets(const fs::path& dataset_file, const std::vector<std::int64_t>& rows) {
  constexpr std::size_t columns = 6;
  const mic::h5::File file = mic::h5::open_file(to_utf8(dataset_file));
  const mic::h5::Dataset images = mic::h5::open_dataset(file.get(), "images");
  const mic::h5::DatasetInfo info = mic::h5::describe(images);
  if (info.shape.size() != 4 || rows.empty() || rows.size() % columns != 0) {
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
  const std::size_t lines = rows.size() / columns;
  const std::size_t pixel = channels * mosaic.value_bytes;
  mosaic.tile_width = static_cast<std::int64_t>(tile_width);
  mosaic.tile_height = static_cast<std::int64_t>(tile_height);
  mosaic.width = static_cast<std::uint32_t>(columns * tile_width);
  mosaic.height = static_cast<std::uint32_t>(lines * tile_height);
  mosaic.channels = static_cast<std::uint16_t>(channels);
  mosaic.pixels.resize(static_cast<std::size_t>(mosaic.width) * mosaic.height * pixel);
  std::vector<std::byte> snippet(tile_height * tile_width * pixel);
  for (std::size_t i = 0; i < rows.size(); ++i) {
    mic::h5::read_rows(images, static_cast<hsize_t>(rows[i]), 1, memory_type, snippet.data());
    const std::size_t top = (i / columns) * tile_height;
    const std::size_t left = (i % columns) * tile_width;
    for (std::size_t y = 0; y < tile_height; ++y) {
      std::copy_n(snippet.begin() + static_cast<std::ptrdiff_t>(y * tile_width * pixel),
                  tile_width * pixel,
                  mosaic.pixels.begin() +
                      static_cast<std::ptrdiff_t>(((top + y) * mosaic.width + left) * pixel));
    }
  }
  return mosaic;
}

// The class probabilities of every window of the one image in a windows.h5.
std::vector<float> window_probabilities(const fs::path& out_dir, std::size_t expected,
                                        Windows* held = nullptr) {
  Windows windows = read_windows(out_dir / "windows.h5");
  if (windows.images.size() != 1 || windows.x.size() != expected) {
    throw std::runtime_error(std::format("{}: {} windows of {} images, expected {} of one",
                                         to_utf8(out_dir), windows.x.size(),
                                         windows.images.size(), expected));
  }
  std::vector<float> probs = windows.probs;
  if (held != nullptr) {
    *held = std::move(windows);
  }
  return probs;
}

double largest_difference(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return std::numeric_limits<double>::infinity();
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    worst = std::max(worst, static_cast<double>(std::abs(a[i] - b[i])));
  }
  return worst;
}

// Needs no Python: a scene tiled from a dataset's test snippets, with the
// windows laid exactly on the tiles, must give each window the probabilities
// `mic evaluate` gives that row of the dataset. Covers what inference.py has
// no reference for - float scenes and scenes of more than three bands.
void check_infer_against_evaluate(const fs::path& fixtures, const fs::path& out_root,
                                  const Json& model_case, bool cuda) {
  const std::string name = model_case.at("name").get<std::string>();
  const std::string label = std::format("infer {} against evaluate", name);
  const std::string checkpoint =
      to_utf8(fixtures / mic::util::to_path(model_case.at("checkpoint").get<std::string>()));
  const fs::path dataset =
      fixtures / mic::util::to_path(model_case.at("dataset").get<std::string>());

  const fs::path evaluated = out_root / (name + "_evaluate");
  Run done = run_mic({"evaluate", checkpoint, to_utf8(dataset), "--device", "cpu", "--out-dir",
                      to_utf8(evaluated)});
  if (done.code != 0) {
    fail(std::format("{}: evaluate: exit {}: {}", label, done.code, trimmed(done.err)));
    return;
  }
  constexpr std::size_t count = 24;
  std::vector<std::int64_t> rows;
  std::vector<std::int64_t> decided;
  std::vector<float> reference;
  std::size_t classes = 0;
  {
    const mic::h5::File file = mic::h5::open_file(to_utf8(evaluated / "predictions.h5"));
    rows = read_h5_integers(file, "rows");
    decided = read_h5_integers(file, "predicted");
    reference = read_h5_matrix(file, "probs", &classes);
  }
  if (rows.size() < count) {
    fail(std::format("{}: only {} test rows", label, rows.size()));
    return;
  }
  rows.resize(count);
  decided.resize(count);
  reference.resize(count * classes);

  const Mosaic mosaic = tile_snippets(dataset, rows);
  const fs::path scene = out_root / (name + "_mosaic.tif");
  write_scene_tiff(scene, mosaic.pixels, mosaic.width, mosaic.height, mosaic.channels,
                   mosaic.value_bytes, mosaic.floats);
  const std::vector<std::string> arguments = {
      "infer", checkpoint, to_utf8(scene),
      "--window-width", std::to_string(mosaic.tile_width),
      "--window-height", std::to_string(mosaic.tile_height),
      "--stride-x", std::to_string(mosaic.tile_width),
      "--stride-y", std::to_string(mosaic.tile_height),
      "--windows", "all", "--batch-size", "7"};

  struct Variant {
    std::string device;
    bool amp;
    double tolerance;
  };
  // The CPU is the check: the same arithmetic over the same pixels. On the
  // GPU cuDNN's TensorFloat-32 alone moves a probability of these briefly
  // trained networks by up to 7e-3 (as it does for mic evaluate), and mixed
  // precision by more.
  std::vector<Variant> variants = {{"cpu", false, 2e-5}};
  if (cuda) {
    variants.push_back({"cuda", false, 3e-2});
    variants.push_back({"cuda", true, 5e-2});
  }
  for (const Variant& variant : variants) {
    const std::string where =
        std::format("{} on {}{}", label, variant.device, variant.amp ? " --amp" : "");
    const fs::path out_dir = out_root / std::format("{}_mosaic_{}{}", name, variant.device,
                                                    variant.amp ? "_amp" : "");
    done = run_mic(with(arguments, {"--device", variant.device,
                                    variant.amp ? "--amp" : "--no-amp", "--out-dir",
                                    to_utf8(out_dir)}));
    if (done.code != 0) {
      fail(std::format("{}: exit {}: {}", where, done.code, trimmed(done.err)));
      continue;
    }
    check_infer_outputs(where, out_dir, variant.device, variant.amp, false, "all");
    Windows held;
    const std::vector<float> probs = window_probabilities(out_dir, count, &held);
    const double worst = largest_difference(probs, reference);
    if (!(worst <= variant.tolerance)) {
      fail(std::format("{}: probabilities up to {} away from mic evaluate's", where, worst));
    }
    if (variant.device != "cpu") {
      continue;
    }
    // Window i lies on tile i, and is called what evaluate called that row.
    const auto hard_negative = static_cast<std::int64_t>(classes) - 1;
    for (std::size_t i = 0; i < count; ++i) {
      const auto column = static_cast<std::int64_t>(i % 6);
      const auto line = static_cast<std::int64_t>(i / 6);
      const std::int64_t call = held.accepted[i] != 0 ? held.predicted[i] : hard_negative;
      if (held.x[i] != column * mosaic.tile_width || held.y[i] != line * mosaic.tile_height ||
          call != decided[i]) {
        fail(std::format("{}: window {} at {},{} is called {}, evaluate calls row {} {}", where,
                         i, held.x[i], held.y[i], call, rows[i], decided[i]));
        break;
      }
    }
  }

  // --grayscale on a colour scene is the scene's luma fed as one band: the
  // same windows as a grey file holding that luma.
  if (mosaic.channels == 3 && mosaic.value_bytes == 1) {
    std::vector<std::byte> grey(mosaic.pixels.size() / 3);
    for (std::size_t i = 0; i < grey.size(); ++i) {
      const auto r = static_cast<std::uint32_t>(mosaic.pixels[i * 3]);
      const auto g = static_cast<std::uint32_t>(mosaic.pixels[i * 3 + 1]);
      const auto b = static_cast<std::uint32_t>(mosaic.pixels[i * 3 + 2]);
      grey[i] = static_cast<std::byte>((r * 19595U + g * 38470U + b * 7471U + 0x8000U) >> 16U);
    }
    const fs::path grey_scene = out_root / (name + "_mosaic_grey.tif");
    write_scene_tiff(grey_scene, grey, mosaic.width, mosaic.height, 1, 1, false);
    std::vector<std::string> grey_arguments = arguments;
    grey_arguments[2] = to_utf8(grey_scene);
    const fs::path from_grey = out_root / (name + "_mosaic_grey");
    const fs::path from_colour = out_root / (name + "_mosaic_grayscale");
    const Run a = run_mic(with(grey_arguments, {"--device", "cpu", "--out-dir",
                                                to_utf8(from_grey)}));
    const Run b = run_mic(with(arguments, {"--device", "cpu", "--grayscale", "--out-dir",
                                           to_utf8(from_colour)}));
    if (a.code != 0 || b.code != 0) {
      fail(std::format("{}: --grayscale: exit {} and {}: {}{}", label, a.code, b.code,
                       trimmed(a.err), trimmed(b.err)));
    } else {
      const double worst = largest_difference(window_probabilities(from_grey, count),
                                              window_probabilities(from_colour, count));
      const double moved = largest_difference(window_probabilities(from_colour, count),
                                              reference);
      if (!(worst <= 1e-6)) {
        fail(std::format("{}: --grayscale is {} away from the grey file", label, worst));
      }
      if (!(moved > 1e-4)) {
        fail(label + ": --grayscale changed nothing");
      }
      if (!Json::parse(read_text(from_colour / "summary.json")).at("grayscale").get<bool>()) {
        fail(label + ": summary.json does not record --grayscale");
      }
    }
  }
}

// ---- mic infer: its options and what it refuses ----------------------------------------

void check_infer_options(const fs::path& fixtures, const fs::path& out_root,
                         const Json& listing) {
  const auto find_case = [&](std::string_view wanted) -> const Json& {
    for (const Json& entry : listing.at("cases")) {
      if (entry.at("name").get<std::string>() == wanted) {
        return entry;
      }
    }
    throw std::runtime_error(std::format("model_cases.json has no case {}", wanted));
  };
  const auto path_of = [&](const Json& from, const char* key) {
    return fixtures / mic::util::to_path(from.at(key).get<std::string>());
  };
  const Json& colour = find_case("rgb8_native");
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
    if (totals(out_dir).at("images") != 3 ||
        !contains(done.out, "WARNING: 1 filename(s) appear in more than one place")) {
      fail(std::format("infer -r: three images and a warning expected: {}", trimmed(done.out)));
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
  const Json& bands4 = find_case("bands4_f16_weighted");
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

  std::size_t against_python = 0;
  for (const Json& model_case : cases) {
    const std::string name = model_case.at("name").get<std::string>();
    if (!model_case.at("infer").is_null()) {
      try {
        check_infer_case(fixtures, out_root, model_case, cuda);
      } catch (const std::exception& error) {
        fail(std::format("infer {}: {}", name, error.what()));
      }
      ++against_python;
    }
    try {
      check_infer_against_evaluate(fixtures, out_root, model_case, cuda);
    } catch (const std::exception& error) {
      fail(std::format("infer {} against evaluate: {}", name, error.what()));
    }
  }
  try {
    check_infer_options(fixtures, out_root, listing);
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
      "mic infer agrees with inference.py on {} model cases and with mic evaluate on all {} "
      "({})\n",
      against_python, cases.size(), cuda ? "CPU and CUDA" : "CPU only");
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
