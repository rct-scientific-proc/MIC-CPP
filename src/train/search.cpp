#include "train/search.h"

#include "train/run.h"
#include "util/path.h"
#include "util/rng.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string_view>
#include <utility>
#include <variant>

namespace mic::train {

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;

constexpr std::string_view kStudyFile = "study.json";
constexpr std::string_view kTrialsFile = "trials.csv";
constexpr std::string_view kBestFile = "best_trial.json";
constexpr int kStudyVersion = 1;
// Trial after trial failing means the options are wrong, not the draw.
constexpr int kMostFailuresInARow = 5;
// What a study never sets from its space: where a run reads and writes.
constexpr std::array<std::string_view, 5> kNotSearched{"h5", "config", "out_dir", "resume",
                                                        "dry_run"};

constexpr const char* kDefaultSpace = R"({
  "lr": {"type": "float", "low": 1e-5, "high": 1e-2, "log": true},
  "weight_decay": {"type": "float", "low": 1e-6, "high": 1e-2, "log": true},
  "optimizer": {"type": "categorical", "choices": ["adamw", "sgd"]},
  "focal_gamma": {"type": "float", "low": 0.5, "high": 4.0},
  "hn_alpha_end": {"type": "float", "low": 0.1, "high": 1.0},
  "recall_first": {"type": "categorical", "choices": [null, 1, 2, 3, 4, 5]}
})";

// ---- the space file ---------------------------------------------------------------

[[noreturn]] void bad_space(const std::string& key, const std::string& what) {
  throw std::invalid_argument(key.empty() ? std::format("--space: {}", what)
                                          : std::format("--space: '{}' {}", key, what));
}

// A key as the option table has it; empty for a comment. The rule of the
// config file.
std::string canonical_key(const std::string& raw) {
  if (raw.starts_with('_')) {
    return {};
  }
  std::string key = raw.substr(std::min(raw.find_first_not_of('-'), raw.size()));
  std::replace(key.begin(), key.end(), '-', '_');
  return key;
}

double number_field(const std::string& key, const Json& spec, const char* field) {
  const auto found = spec.find(field);
  if (found == spec.end() || !found->is_number()) {
    bad_space(key, std::format("needs a number for \"{}\"", field));
  }
  const double value = found->get<double>();
  if (!std::isfinite(value)) {
    bad_space(key, std::format("needs a finite number for \"{}\"", field));
  }
  return value;
}

bool flag_field(const std::string& key, const Json& spec, const char* field) {
  const auto found = spec.find(field);
  if (found == spec.end() || found->is_null()) {
    return false;
  }
  if (!found->is_boolean()) {
    bad_space(key, std::format("needs true or false for \"{}\"", field));
  }
  return found->get<bool>();
}

bool whole(double value) { return value == std::floor(value); }

// The step a dimension's values keep to; 0 for any value.
double step_of(const Dimension& d) {
  return d.kind == Dimension::Kind::integer ? std::max(d.step, 1.0) : d.step;
}

// The highest value on the dimension's steps.
double top_of(const Dimension& d) {
  const double step = step_of(d);
  return step > 0.0 ? d.low + std::floor((d.high - d.low) / step + 1e-9) * step : d.high;
}

std::size_t choice_index(const Dimension& d, double coordinate) {
  const auto last = static_cast<double>(d.choices.size() - 1);
  return static_cast<std::size_t>(std::clamp(std::round(coordinate), 0.0, last));
}

Json space_json(const Space& space) {
  Json root = Json::object();
  for (const Dimension& d : space) {
    Json spec = Json::object();
    if (d.kind == Dimension::Kind::categorical) {
      spec["type"] = "categorical";
      spec["choices"] = Json::array();
      for (const std::string& choice : d.choices) {
        spec["choices"].push_back(Json::parse(choice));
      }
    } else if (d.kind == Dimension::Kind::integer) {
      spec["type"] = "int";
      spec["low"] = static_cast<std::int64_t>(d.low);
      spec["high"] = static_cast<std::int64_t>(d.high);
      if (d.step > 1.0) {
        spec["step"] = static_cast<std::int64_t>(d.step);
      }
    } else {
      spec["type"] = "float";
      spec["low"] = d.low;
      spec["high"] = d.high;
      if (d.step > 0.0) {
        spec["step"] = d.step;
      }
    }
    if (d.log) {
      spec["log"] = true;
    }
    root[d.key] = std::move(spec);
  }
  return root;
}

// ---- the sampler --------------------------------------------------------------------

struct Bounds {
  double low = 0.0;
  double high = 0.0;
};

// The interval a number is drawn in: its logarithm for a log dimension, and
// half a step more at each end for one that keeps to steps, so that the end
// values are drawn as often as the others.
Bounds working_bounds(const Dimension& d) {
  const double step = step_of(d);
  double low = d.low;
  double high = top_of(d);
  if (step > 0.0) {
    low -= step / 2.0;
    high += step / 2.0;
  }
  return d.log ? Bounds{std::log(low), std::log(high)} : Bounds{low, high};
}

// From the interval back to a value: on its step and within its ends.
double to_value(const Dimension& d, double working) {
  double value = d.log ? std::exp(working) : working;
  const double step = step_of(d);
  if (step > 0.0) {
    value = d.low + std::round((value - d.low) / step) * step;
  }
  return std::clamp(value, d.low, top_of(d));
}

double to_working(const Dimension& d, double value) {
  const Bounds bounds = working_bounds(d);
  return std::clamp(d.log ? std::log(value) : value, bounds.low, bounds.high);
}

double standard_normal(util::Rng& rng) {
  return std::sqrt(-2.0 * std::log(rng.uniform())) *
         std::cos(2.0 * std::numbers::pi * rng.uniform());
}

double normal_cdf(double x) { return 0.5 * std::erfc(-x / std::numbers::sqrt2); }

// A density over an interval: one bell on every observed value and one wide
// bell over the middle, each cut off at the ends and counted the same.
struct Mixture {
  Bounds bounds;
  std::vector<double> mean;
  std::vector<double> sigma;
  std::vector<double> log_mass;  // the logarithm of each bell's share inside the ends
};

Mixture parzen(const std::vector<double>& points, const Bounds& bounds) {
  const double width = bounds.high - bounds.low;
  struct Centre {
    double at;
    bool prior;
  };
  std::vector<Centre> centres;
  centres.reserve(points.size() + 1);
  for (const double point : points) {
    centres.push_back({point, false});
  }
  centres.push_back({(bounds.low + bounds.high) / 2.0, true});
  std::stable_sort(centres.begin(), centres.end(),
                   [](const Centre& a, const Centre& b) { return a.at < b.at; });

  // A bell is as wide as the larger gap to its neighbours: narrow where the
  // values crowd, wide where they are sparse - but never so narrow that a
  // handful of values pins the search to them.
  const double narrowest = width / std::min(100.0, 1.0 + static_cast<double>(centres.size()));
  Mixture mixture;
  mixture.bounds = bounds;
  for (std::size_t i = 0; i < centres.size(); ++i) {
    const double left = centres[i].at - (i == 0 ? bounds.low : centres[i - 1].at);
    const double right = (i + 1 == centres.size() ? bounds.high : centres[i + 1].at) - centres[i].at;
    const double sigma =
        std::clamp(centres[i].prior ? width : std::max(left, right), narrowest, width);
    mixture.mean.push_back(centres[i].at);
    mixture.sigma.push_back(sigma);
    const double mass = normal_cdf((bounds.high - centres[i].at) / sigma) -
                        normal_cdf((bounds.low - centres[i].at) / sigma);
    mixture.log_mass.push_back(std::log(std::max(mass, 1e-300)));
  }
  return mixture;
}

double draw(const Mixture& mixture, util::Rng& rng) {
  for (int attempt = 0; attempt < 64; ++attempt) {
    const auto bell = static_cast<std::size_t>(rng.below(mixture.mean.size()));
    const double value = mixture.mean[bell] + mixture.sigma[bell] * standard_normal(rng);
    if (value >= mixture.bounds.low && value <= mixture.bounds.high) {
      return value;
    }
  }
  return mixture.bounds.low + rng.uniform() * (mixture.bounds.high - mixture.bounds.low);
}

double log_density(const Mixture& mixture, double x) {
  static const double kLogRootTwoPi = 0.5 * std::log(2.0 * std::numbers::pi);
  double largest = -std::numeric_limits<double>::infinity();
  std::vector<double> terms(mixture.mean.size());
  for (std::size_t i = 0; i < terms.size(); ++i) {
    const double z = (x - mixture.mean[i]) / mixture.sigma[i];
    terms[i] = -0.5 * z * z - std::log(mixture.sigma[i]) - kLogRootTwoPi - mixture.log_mass[i];
    largest = std::max(largest, terms[i]);
  }
  double sum = 0.0;
  for (const double term : terms) {
    sum += std::exp(term - largest);
  }
  return largest + std::log(sum) - std::log(static_cast<double>(terms.size()));
}

// ---- the study ------------------------------------------------------------------------

struct Trial {
  int number = 0;
  std::string state = "running";  // running | complete | pruned | failed
  Point point;
  std::vector<double> scores;  // one per epoch
  double value = std::numeric_limits<double>::quiet_NaN();
  // Of its best epoch.
  int best_epoch = -1;
  bool target_met = false;
  double recall = 0.0;
  double specificity = 0.0;
  int epochs = 0;
  double seconds = 0.0;
  std::string error;

  [[nodiscard]] bool finished() const { return state == "complete" || state == "pruned"; }
};

Json number_or_null(double value) { return std::isfinite(value) ? Json(value) : Json(nullptr); }

Json params_json(const Space& space, const Point& point) {
  Json params = Json::object();
  for (std::size_t i = 0; i < space.size(); ++i) {
    params[space[i].key] = Json::parse(value_json(space[i], point[i]));
  }
  return params;
}

Json trial_json(const Space& space, const Trial& trial) {
  Json out = Json::object();
  out["number"] = trial.number;
  out["state"] = trial.state;
  out["params"] = params_json(space, trial.point);
  out["scores"] = Json::array();
  for (const double score : trial.scores) {
    out["scores"].push_back(number_or_null(score));
  }
  out["value"] = number_or_null(trial.value);
  out["best_epoch"] = trial.best_epoch >= 0 ? Json(trial.best_epoch) : Json(nullptr);
  out["target_met"] = trial.target_met;
  out["recall"] = number_or_null(trial.recall);
  out["specificity"] = number_or_null(trial.specificity);
  out["epochs"] = trial.epochs;
  out["seconds"] = std::round(trial.seconds * 10.0) / 10.0;
  out["error"] = trial.error.empty() ? Json(nullptr) : Json(trial.error);
  return out;
}

double number_at(const Json& object, const char* key, double fallback) {
  const auto found = object.find(key);
  return found != object.end() && found->is_number() ? found->get<double>() : fallback;
}

Trial trial_from(const std::string& path, const Space& space, const Json& in) {
  const auto broken = [&path](const std::string& what) {
    return std::invalid_argument(std::format("{}: not a study this program wrote ({})", path, what));
  };
  if (!in.is_object() || !in.contains("params") || !in["params"].is_object()) {
    throw broken("a trial without its parameters");
  }
  Trial trial;
  trial.number = static_cast<int>(number_at(in, "number", -1.0));
  trial.state = in.value("state", std::string("failed"));
  const Json& params = in["params"];
  for (const Dimension& d : space) {
    const auto found = params.find(d.key);
    if (found == params.end()) {
      throw broken(std::format("trial {} has no value for {}", trial.number, d.key));
    }
    if (d.kind == Dimension::Kind::categorical) {
      std::optional<std::size_t> index;
      for (std::size_t c = 0; c < d.choices.size() && !index; ++c) {
        if (Json::parse(d.choices[c]) == *found) {
          index = c;
        }
      }
      if (!index) {
        throw broken(std::format("trial {} has a value for {} that is not one of its choices",
                                 trial.number, d.key));
      }
      trial.point.push_back(static_cast<double>(*index));
    } else if (found->is_number()) {
      trial.point.push_back(found->get<double>());
    } else {
      throw broken(std::format("trial {} has no number for {}", trial.number, d.key));
    }
  }
  if (const auto scores = in.find("scores"); scores != in.end() && scores->is_array()) {
    for (const Json& score : *scores) {
      trial.scores.push_back(score.is_number() ? score.get<double>()
                                               : -std::numeric_limits<double>::infinity());
    }
  }
  trial.value = number_at(in, "value", std::numeric_limits<double>::quiet_NaN());
  trial.best_epoch = static_cast<int>(number_at(in, "best_epoch", -1.0));
  trial.target_met = in.value("target_met", false);
  trial.recall = number_at(in, "recall", 0.0);
  trial.specificity = number_at(in, "specificity", 0.0);
  trial.epochs = static_cast<int>(number_at(in, "epochs", 0.0));
  trial.seconds = number_at(in, "seconds", 0.0);
  if (const auto error = in.find("error"); error != in.end() && error->is_string()) {
    trial.error = error->get<std::string>();
  }
  return trial;
}

std::string read_file(const fs::path& path, const char* what) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::invalid_argument(std::format("{}: cannot read {}", what, util::to_utf8(path)));
  }
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

// Through a temporary file and one rename: a study file is never half written.
void write_file(const fs::path& path, const std::string& text) {
  fs::path temporary = path;
  temporary += ".tmp";
  {
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    out << text;
    out.close();
    if (!out) {
      throw std::runtime_error(std::format("cannot write {}", util::to_utf8(temporary)));
    }
  }
  fs::rename(temporary, path);
}

std::string csv_field(const std::string& text) {
  if (text.find_first_of(",\"\n\r") == std::string::npos) {
    return text;
  }
  std::string quoted = "\"";
  for (const char c : text) {
    quoted += c;
    if (c == '"') {
      quoted += '"';
    }
  }
  return quoted + "\"";
}

std::string first_line(const std::string& text) {
  const std::size_t end = text.find_first_of("\r\n");
  return end == std::string::npos ? text : text.substr(0, end);
}

std::string local_stamp() {
  const std::time_t now = std::time(nullptr);
  std::tm parts{};
#ifdef _WIN32
  localtime_s(&parts, &now);
#else
  localtime_r(&now, &parts);
#endif
  char text[32];
  std::strftime(text, sizeof text, "%Y%m%d_%H%M%S", &parts);
  return text;
}

std::string trial_name(int number) { return std::format("trial_{:03d}", number); }

// A path as one word of a command line: in quotes when it holds a blank.
std::string as_word(const std::string& path) {
  return path.find(' ') == std::string::npos ? path : '"' + path + '"';
}

// The command that trains a trial again, into a folder beside it.
std::string repeat_command(const fs::path& dir, int number) {
  return std::format("mic train --config {} --out-dir {}",
                     as_word(util::to_utf8(dir / trial_name(number) / "config.json")),
                     as_word(util::to_utf8(dir / (trial_name(number) + "_again"))));
}

std::string point_text(const Space& space, const Point& point) {
  std::string text;
  for (std::size_t i = 0; i < space.size(); ++i) {
    text += std::format("{}{} {}", i == 0 ? "" : ", ", space[i].key,
                        value_text(space[i], point[i]));
  }
  return text;
}

std::string score_text(const Trial& trial) {
  return trial.target_met
             ? std::format("score {:.4f} (recall {:.4f}, specificity {:.4f})", trial.value,
                           trial.recall, trial.specificity)
             : std::format("score {:.4f} (recall {:.4f}, below the target)", trial.value,
                           trial.recall);
}

// Takes what a run prints: every line goes to the trial's log file, and the
// lines that say how the run is going also to the console, set in.
class TrialLog : public std::streambuf {
 public:
  TrialLog(std::ostream& console, const fs::path& file)
      : console_(console), file_(file, std::ios::binary | std::ios::trunc) {}
  ~TrialLog() override {
    if (!line_.empty()) {
      line_ += '\n';
      finish_line();
    }
  }
  TrialLog(const TrialLog&) = delete;
  TrialLog& operator=(const TrialLog&) = delete;

 protected:
  int_type overflow(int_type ch) override {
    if (!traits_type::eq_int_type(ch, traits_type::eof())) {
      put(traits_type::to_char_type(ch));
    }
    return traits_type::not_eof(ch);
  }
  std::streamsize xsputn(const char* text, std::streamsize count) override {
    for (std::streamsize i = 0; i < count; ++i) {
      put(text[i]);
    }
    return count;
  }

 private:
  void put(char c) {
    line_ += c;
    if (c == '\n') {
      finish_line();
    }
  }
  void finish_line() {
    file_ << line_;
    file_.flush();
    if (shown(line_)) {
      console_ << "  " << line_;
      console_.flush();
    }
    line_.clear();
  }
  // An epoch's line, a controller's decision, and why a run ended early.
  static bool shown(std::string_view line) {
    if (line.starts_with("epoch ")) {
      const std::size_t digit = line.find_first_not_of(' ', 6);
      return digit != std::string_view::npos && line[digit] >= '0' && line[digit] <= '9';
    }
    return line.starts_with("  cycle ") || line.starts_with("early stop") ||
           line.starts_with("classifier re-training");
  }

  std::ostream& console_;
  std::ofstream file_;
  std::string line_;
};

// A trial's options, resolved, and their text for its config.json.
struct Built {
  Options options;
  std::string config_json;
};

Built build_trial(const SearchRequest& request, const Space& space, const Point& point,
                  const std::string& out_dir) {
  Built built;
  built.options = request.base;
  const std::vector<OptionSpec> specs = option_specs(built.options);
  std::vector<bool> given = request.given;
  // What the trial drew goes in beneath the command line - whose options are
  // not in the space - and the config file beneath both.
  Json drawn = Json::object();
  for (std::size_t i = 0; i < space.size(); ++i) {
    drawn[space[i].key] = Json::parse(value_json(space[i], point[i]));
  }
  try {
    (void)apply_config(specs, given, drawn.dump());
  } catch (const std::invalid_argument& error) {
    // The value came from the space file, not from a config file.
    const std::string_view what = error.what();
    constexpr std::string_view prefix = "--config: ";
    throw std::invalid_argument(
        what.starts_with(prefix) ? "--space: " + std::string(what.substr(prefix.size()))
                                 : std::string(what));
  }
  if (!request.config_text.empty()) {
    // The file sets what neither the command line nor the space did: an
    // option the trial drew as unset is closed to it as well.
    std::vector<bool> closed = given;
    for (const Dimension& d : space) {
      for (std::size_t i = 0; i < specs.size(); ++i) {
        if (specs[i].key() == d.key) {
          closed[i] = true;
        }
      }
    }
    const std::vector<bool> before = closed;
    (void)apply_config(specs, closed, request.config_text);
    for (std::size_t i = 0; i < specs.size(); ++i) {
      if (closed[i] && !before[i]) {
        given[i] = true;
      }
    }
  }
  if (built.options.h5.empty()) {
    throw std::invalid_argument(
        "the dataset .h5 file is required: give it on the command line, or as \"h5\" in "
        "--config");
  }
  built.options.out_dir = out_dir;
  built.options.resume.clear();
  built.options.dry_run = false;
  std::vector<std::string> given_keys;
  for (std::size_t i = 0; i < specs.size(); ++i) {
    if (given[i]) {
      given_keys.push_back(specs[i].key());
    }
  }
  const std::vector<std::string> derived = resolve(built.options, given_keys);
  built.config_json = dump_config(specs, derived);
  return built;
}

// Removes a finished trial's weights: every checkpoint, or all but the best
// epoch's. The logs stay.
void drop_weights(const fs::path& trial_dir, bool keep_best) {
  std::error_code error;
  if (!fs::is_directory(trial_dir, error)) {
    return;
  }
  std::vector<fs::path> doomed;
  for (const fs::directory_entry& entry : fs::directory_iterator(trial_dir, error)) {
    const std::string name = util::to_utf8(entry.path().filename());
    if (entry.is_directory(error)) {
      if (name == "snapshots") {
        doomed.push_back(entry.path());
      }
    } else if (name.ends_with(".ckpt.h5") && !(keep_best && name.starts_with("best_"))) {
      doomed.push_back(entry.path());
    }
  }
  for (const fs::path& path : doomed) {
    fs::remove_all(path, error);
  }
  // The run's summary names its best checkpoint: not one that is gone.
  const fs::path summary_path = trial_dir / "result.json";
  if (!keep_best && fs::is_regular_file(summary_path, error)) {
    try {
      auto summary = nlohmann::ordered_json::parse(read_file(summary_path, "the summary"));
      if (summary.is_object() && summary.contains("best_checkpoint")) {
        summary["best_checkpoint"] = nullptr;
        write_file(summary_path, summary.dump(2) + "\n");
      }
    } catch (const std::exception&) {
      // Left as the run wrote it.
    }
  }
}

std::optional<std::string> best_checkpoint_in(const fs::path& trial_dir) {
  std::error_code error;
  std::vector<std::string> names;
  for (const fs::directory_entry& entry : fs::directory_iterator(trial_dir, error)) {
    const std::string name = util::to_utf8(entry.path().filename());
    if (name.starts_with("best_") && name.ends_with(".ckpt.h5")) {
      names.push_back(name);
    }
  }
  if (names.empty()) {
    return std::nullopt;
  }
  std::sort(names.begin(), names.end());
  return names.back();
}

// The options every trial of a study runs with: a trial's config without what
// the space sets and without what says where and on what a run runs.
Json common_options(const std::string& config_json, const Space& space) {
  Json common = Json::parse(config_json);
  for (const Dimension& d : space) {
    common.erase(d.key);
  }
  for (const char* key : {"out_dir", "resume", "no_progress", "threads", "device"}) {
    common.erase(key);
  }
  return common;
}

// The i-th point of the check before a search: the numbers at their low end,
// then at their high end; every choice in turn.
Point corner(const Space& space, std::size_t i) {
  Point point(space.size());
  for (std::size_t d = 0; d < space.size(); ++d) {
    const Dimension& dimension = space[d];
    point[d] = dimension.kind == Dimension::Kind::categorical
                   ? static_cast<double>(std::min(i, dimension.choices.size() - 1))
                   : (i % 2 == 0 ? dimension.low : top_of(dimension));
  }
  return point;
}

// The complete trial with the highest score; the earlier one of two alike.
const Trial* best_of(const std::vector<Trial>& trials) {
  const Trial* best = nullptr;
  for (const Trial& trial : trials) {
    if (trial.state == "complete" && std::isfinite(trial.value) &&
        (best == nullptr || trial.value > best->value)) {
      best = &trial;
    }
  }
  return best;
}

}  // namespace

// ---- the space ------------------------------------------------------------------------

Space default_space() { return parse_space(kDefaultSpace); }

Space parse_space(const std::string& json_text) {
  Json root;
  try {
    root = Json::parse(json_text);
  } catch (const Json::exception& error) {
    throw std::invalid_argument(std::format("--space: not valid JSON ({})", error.what()));
  }
  if (!root.is_object()) {
    bad_space({}, "the top level must be a JSON object, {option: spec}");
  }

  Space space;
  for (const auto& [raw, spec] : root.items()) {
    Dimension d;
    d.key = canonical_key(raw);
    if (d.key.empty()) {
      continue;  // a comment
    }
    if (std::any_of(space.begin(), space.end(),
                    [&d](const Dimension& other) { return other.key == d.key; })) {
      bad_space(raw, "is given twice (dashes and underscores mean the same)");
    }
    const auto type = spec.is_object() ? spec.find("type") : spec.end();
    if (!spec.is_object() || type == spec.end() || !type->is_string()) {
      bad_space(raw, "needs a spec such as {\"type\": \"float\", \"low\": 0.1, \"high\": 1}");
    }
    const std::string kind = type->get<std::string>();
    std::vector<std::string_view> fields;
    if (kind == "float" || kind == "int") {
      fields = {"type", "low", "high", "log", "step"};
      d.kind = kind == "int" ? Dimension::Kind::integer : Dimension::Kind::real;
      d.low = number_field(raw, spec, "low");
      d.high = number_field(raw, spec, "high");
      d.log = flag_field(raw, spec, "log");
      const bool stepped = spec.contains("step") && !spec["step"].is_null();
      d.step = stepped ? number_field(raw, spec, "step") : 0.0;
      if (!(d.low < d.high)) {
        bad_space(raw, std::format("needs \"low\" below \"high\" (they are {:g} and {:g})", d.low,
                                   d.high));
      }
      if (stepped && !(d.step > 0.0 && d.step <= d.high - d.low)) {
        bad_space(raw, "needs a \"step\" above 0 and no larger than the distance from \"low\" "
                       "to \"high\"");
      }
      // A whole number on a log scale still moves in steps of 1, which may be
      // said; a real number on a log scale has no step, 1 included.
      if (d.log && stepped && (d.kind == Dimension::Kind::real || d.step != 1.0)) {
        bad_space(raw, "cannot have both \"log\" and a \"step\"");
      }
      if (d.kind == Dimension::Kind::integer) {
        if (!whole(d.low) || !whole(d.high) || (stepped && !whole(d.step))) {
          bad_space(raw, "is an \"int\": \"low\", \"high\" and \"step\" must be whole numbers");
        }
        d.step = std::max(d.step, 1.0);
        if (d.log && d.low < 1.0) {
          bad_space(raw, "needs \"low\" of at least 1 with \"log\"");
        }
      } else if (d.log && !(d.low > 0.0)) {
        bad_space(raw, "needs \"low\" above 0 with \"log\"");
      }
    } else if (kind == "categorical") {
      fields = {"type", "choices"};
      d.kind = Dimension::Kind::categorical;
      const auto choices = spec.find("choices");
      if (choices == spec.end() || !choices->is_array() || choices->empty()) {
        bad_space(raw, "needs \"choices\": a list with at least one value");
      }
      for (const Json& choice : *choices) {
        if (choice.is_object()) {
          bad_space(raw, "has a choice that is an object; a choice is a value of the option");
        }
        std::string text = choice.dump();
        if (std::find(d.choices.begin(), d.choices.end(), text) != d.choices.end()) {
          bad_space(raw, std::format("lists the choice {} twice", text));
        }
        d.choices.push_back(std::move(text));
      }
    } else {
      bad_space(raw, std::format("has the type \"{}\"; it must be \"float\", \"int\" or "
                                 "\"categorical\"", kind));
    }
    for (const auto& [field, unused] : spec.items()) {
      if (std::find(fields.begin(), fields.end(), field) == fields.end()) {
        bad_space(raw, std::format("has \"{}\", which a {} spec does not take", field, kind));
      }
    }
    space.push_back(std::move(d));
  }
  if (space.empty()) {
    bad_space({}, "names no option to search");
  }
  std::sort(space.begin(), space.end(),
            [](const Dimension& a, const Dimension& b) { return a.key < b.key; });
  return space;
}

std::string dump_space(const Space& space) { return space_json(space).dump(2) + "\n"; }

std::string describe(const Dimension& d) {
  if (d.kind == Dimension::Kind::categorical) {
    std::string text;
    for (std::size_t c = 0; c < d.choices.size(); ++c) {
      text += (c == 0 ? "" : " | ") + value_text(d, static_cast<double>(c));
    }
    return text;
  }
  std::string text = std::format("{:g} .. {:g}", d.low, d.high);
  if (d.kind == Dimension::Kind::integer) {
    text += d.step > 1.0 ? std::format(", whole numbers in steps of {:g}", d.step)
                         : std::string(", whole numbers");
  } else if (d.step > 0.0) {
    text += std::format(", in steps of {:g}", d.step);
  }
  return text + (d.log ? ", evenly in the logarithm" : "");
}

std::string value_json(const Dimension& d, double coordinate) {
  switch (d.kind) {
    case Dimension::Kind::categorical:
      return d.choices[choice_index(d, coordinate)];
    case Dimension::Kind::integer:
      return Json(static_cast<std::int64_t>(std::llround(coordinate))).dump();
    case Dimension::Kind::real:
      break;
  }
  return Json(coordinate).dump();
}

std::string value_text(const Dimension& d, double coordinate) {
  switch (d.kind) {
    case Dimension::Kind::categorical: {
      const Json choice = Json::parse(d.choices[choice_index(d, coordinate)]);
      return choice.is_null() ? "unset" : choice.is_string() ? choice.get<std::string>()
                                                             : choice.dump();
    }
    case Dimension::Kind::integer:
      return std::to_string(std::llround(coordinate));
    case Dimension::Kind::real:
      break;
  }
  return std::format("{:.4g}", coordinate);
}

// ---- the sampler ------------------------------------------------------------------------

Point suggest(const Space& space, const std::vector<Observation>& history, std::uint64_t seed,
              int trial, const SamplerOptions& options) {
  util::Rng rng(seed * 0x9E3779B97F4A7C15ULL +
                0xD1B54A32D192ED03ULL * (static_cast<std::uint64_t>(trial) + 1));
  const bool at_random = static_cast<int>(history.size()) < std::max(options.startup_trials, 1);

  // The trials from the best down; of two alike, the earlier first. The best
  // tenth - at most 25 - are the good ones.
  std::vector<std::size_t> order(history.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::stable_sort(order.begin(), order.end(), [&history](std::size_t a, std::size_t b) {
    return history[a].value > history[b].value;
  });
  const std::size_t good_count = std::clamp<std::size_t>(
      static_cast<std::size_t>(std::ceil(0.1 * static_cast<double>(history.size()))), 1, 25);
  const int candidates = std::max(options.candidates, 1);

  Point point(space.size(), 0.0);
  for (std::size_t d = 0; d < space.size(); ++d) {
    const Dimension& dimension = space[d];
    if (dimension.kind == Dimension::Kind::categorical) {
      const std::size_t count = dimension.choices.size();
      if (at_random) {
        point[d] = static_cast<double>(rng.below(count));
        continue;
      }
      // Each choice is counted once in advance, so that none is ruled out.
      std::vector<double> good(count, 1.0);
      std::vector<double> rest(count, 1.0);
      for (std::size_t rank = 0; rank < order.size(); ++rank) {
        const std::size_t choice = choice_index(dimension, history[order[rank]].point[d]);
        (rank < good_count ? good : rest)[choice] += 1.0;
      }
      const double good_total = std::accumulate(good.begin(), good.end(), 0.0);
      const double rest_total = std::accumulate(rest.begin(), rest.end(), 0.0);
      double best_ratio = -std::numeric_limits<double>::infinity();
      std::size_t best = 0;
      for (int c = 0; c < candidates; ++c) {
        double left = rng.uniform() * good_total;
        std::size_t choice = 0;
        while (choice + 1 < count && left >= good[choice]) {
          left -= good[choice];
          ++choice;
        }
        const double ratio =
            std::log(good[choice] / good_total) - std::log(rest[choice] / rest_total);
        if (ratio > best_ratio) {
          best_ratio = ratio;
          best = choice;
        }
      }
      point[d] = static_cast<double>(best);
      continue;
    }

    const Bounds bounds = working_bounds(dimension);
    if (at_random) {
      point[d] = to_value(dimension, bounds.low + rng.uniform() * (bounds.high - bounds.low));
      continue;
    }
    std::vector<double> good;
    std::vector<double> rest;
    for (std::size_t rank = 0; rank < order.size(); ++rank) {
      (rank < good_count ? good : rest)
          .push_back(to_working(dimension, history[order[rank]].point[d]));
    }
    const Mixture liked = parzen(good, bounds);
    const Mixture other = parzen(rest, bounds);
    double best_ratio = -std::numeric_limits<double>::infinity();
    double best = (bounds.low + bounds.high) / 2.0;
    for (int c = 0; c < candidates; ++c) {
      // The density is read where the value lands once it is on its step.
      const double value = to_value(dimension, draw(liked, rng));
      const double at = to_working(dimension, value);
      const double ratio = log_density(liked, at) - log_density(other, at);
      if (ratio > best_ratio) {
        best_ratio = ratio;
        best = value;
      }
    }
    point[d] = best;
  }
  return point;
}

// ---- stopping a trial -------------------------------------------------------------------

double score_of(bool target_met, double recall, double specificity) {
  // At the target with no hard negative to reject there is no specificity:
  // the trial still ranks above every one below the target.
  if (target_met && std::isnan(specificity)) {
    return 0.0;
  }
  const double score = target_met ? specificity : recall - 1.0;
  return std::isnan(score) ? -std::numeric_limits<double>::infinity() : score;
}

bool falls_behind(const std::vector<std::vector<double>>& earlier,
                  const std::vector<double>& current, int warmup_epochs, int startup_trials) {
  const std::size_t done = current.size();
  if (done == 0 || static_cast<long long>(done) <= warmup_epochs) {
    return false;
  }
  const double mine = *std::max_element(current.begin(), current.end());
  std::vector<double> theirs;
  for (const std::vector<double>& curve : earlier) {
    if (curve.size() >= done) {
      theirs.push_back(
          *std::max_element(curve.begin(), curve.begin() + static_cast<std::ptrdiff_t>(done)));
    }
  }
  if (theirs.empty() || static_cast<long long>(theirs.size()) < startup_trials) {
    return false;
  }
  std::sort(theirs.begin(), theirs.end());
  const std::size_t middle = theirs.size() / 2;
  const double median =
      theirs.size() % 2 == 1 ? theirs[middle] : (theirs[middle - 1] + theirs[middle]) / 2.0;
  return mine < median;
}

// ---- the search ---------------------------------------------------------------------------

void run_search(const SearchRequest& request, std::ostream& log) {
  const SearchOptions& search = request.search;
  const auto require = [](bool condition, const char* message) {
    if (!condition) {
      throw std::invalid_argument(message);
    }
  };
  require(search.trials >= 1, "--trials: a search needs at least one trial");
  require(search.startup_trials >= 1, "--startup-trials: must be at least 1");
  require(search.prune_warmup >= 0, "--prune-warmup: must be 0 or more epochs");
  require(search.prune_startup >= 1, "--prune-startup: must be at least 1");
  require(request.base.resume.empty(),
          "--resume: a search is carried on by giving its --out-dir again, not by resuming a "
          "run");

  // ---- the space, without what the command line pins ------------------------------------
  Options probe = request.base;
  const std::vector<OptionSpec> specs = option_specs(probe);
  if (request.given.size() != specs.size()) {
    throw std::logic_error("run_search needs one flag per option");
  }
  // A config file that cannot be read as one, or no dataset at all: said as
  // it is, before the space is looked at.
  {
    Options settled = request.base;
    const std::vector<OptionSpec> settled_specs = option_specs(settled);
    std::vector<bool> settled_given = request.given;
    if (!request.config_text.empty()) {
      for (const std::string& note :
           apply_config(settled_specs, settled_given, request.config_text)) {
        log << "note: " << note << '\n';
      }
    }
    if (settled.h5.empty()) {
      throw std::invalid_argument(
          "the dataset .h5 file is required: give it on the command line, or as \"h5\" in "
          "--config");
    }
  }
  Space space;
  std::vector<std::string> pinned;
  for (Dimension& d : search.space.empty()
                          ? default_space()
                          : parse_space(read_file(util::to_path(search.space), "--space"))) {
    const auto spec = std::find_if(specs.begin(), specs.end(),
                                   [&d](const OptionSpec& s) { return s.key() == d.key; });
    if (spec == specs.end()) {
      bad_space(d.key, "is not an option of mic train");
    }
    if (std::find(kNotSearched.begin(), kNotSearched.end(), d.key) != kNotSearched.end()) {
      bad_space(d.key, "cannot be searched: it says where a run reads or writes, not how it "
                       "trains");
    }
    const bool counts = std::holds_alternative<int*>(spec->target) ||
                        std::holds_alternative<std::int64_t*>(spec->target) ||
                        std::holds_alternative<std::optional<int>*>(spec->target);
    if (counts && d.kind == Dimension::Kind::real) {
      bad_space(d.key, "is a whole number: give it the type \"int\"");
    }
    if (request.given[static_cast<std::size_t>(spec - specs.begin())]) {
      pinned.push_back(d.key);
    } else {
      space.push_back(std::move(d));
    }
  }
  if (space.empty()) {
    throw std::invalid_argument(
        "nothing to search: every option of the space is given on the command line, which pins "
        "it");
  }

  // ---- the study so far ---------------------------------------------------------------
  const fs::path dir =
      util::to_path(request.base.out_dir.empty() ? "runs/search_" + local_stamp()
                                                 : request.base.out_dir);
  const std::string dir_text = util::to_utf8(dir);
  const fs::path study_path = dir / kStudyFile;
  std::vector<Trial> trials;
  std::optional<Point> interrupted;
  Json stored_common;  // of the study carried on; null for a new one
  std::error_code ignored;
  // Trial folders are emptied before they are used: only ever in a folder
  // that is a study's, or was empty.
  if (fs::exists(dir, ignored) && !fs::is_regular_file(study_path, ignored) &&
      (!fs::is_directory(dir, ignored) || !fs::is_empty(dir, ignored))) {
    throw std::invalid_argument(std::format(
        "--out-dir: {} holds something other than a search: a search starts in a new or an "
        "empty folder",
        dir_text));
  }
  if (fs::is_regular_file(study_path, ignored)) {
    const std::string path_text = util::to_utf8(study_path);
    Json stored;
    try {
      stored = Json::parse(read_file(study_path, "the study"));
    } catch (const Json::exception& error) {
      throw std::invalid_argument(
          std::format("{}: not a study this program wrote ({})", path_text, error.what()));
    }
    if (!stored.is_object() || stored.value("mic_study", 0) != kStudyVersion ||
        !stored.contains("space") || !stored.contains("trials") ||
        !stored["trials"].is_array()) {
      throw std::invalid_argument(
          std::format("{}: not a study this program wrote (version {} expected)", path_text,
                      kStudyVersion));
    }
    if (stored["space"] != space_json(space)) {
      throw std::invalid_argument(std::format(
          "{} holds a study over another search space: carry it on with the --space and the "
          "pinned options it was started with, or give another --out-dir",
          dir_text));
    }
    for (const Json& entry : stored["trials"]) {
      trials.push_back(trial_from(path_text, space, entry));
    }
    if (const auto common = stored.find("options"); common != stored.end()) {
      stored_common = *common;
    }
    // A trial the last search was stopped in is run again from its start.
    if (!trials.empty() && trials.back().state == "running") {
      interrupted = trials.back().point;
      trials.pop_back();
    }
  }
  const std::size_t carried = trials.size();
  if (static_cast<long long>(carried) >= search.trials) {
    interrupted.reset();  // nothing more is run: it stays in the study as it is
  }

  // ---- what is about to happen ----------------------------------------------------------
  std::size_t widest = 0;
  for (const Dimension& d : space) {
    widest = std::max(widest, d.key.size());
  }
  log << std::format("search: {} trials over {} option{}, in {}\n", search.trials, space.size(),
                     space.size() == 1 ? "" : "s", dir_text);
  for (const Dimension& d : space) {
    log << std::format("  {:<{}}  {}\n", d.key, widest, describe(d));
  }
  if (!pinned.empty()) {
    std::string names;
    for (const std::string& key : pinned) {
      names += (names.empty() ? "" : ", ") + key;
    }
    log << std::format("  given on the command line, so not searched: {}\n", names);
  }
  log << std::format(
      "  the first {} trials are drawn at random, the later ones where earlier trials scored "
      "well\n",
      search.startup_trials);
  if (search.no_prune) {
    log << "  no trial is stopped early (--no-prune)\n";
  } else {
    log << std::format(
        "  a trial is stopped when, past its first {} epoch{}, its best score is below the "
        "median of {} or more earlier trials at the same epoch\n",
        search.prune_warmup, search.prune_warmup == 1 ? "" : "s", search.prune_startup);
  }
  if (carried > 0 || interrupted) {
    log << std::format("  carrying on a study of {} trial{}{}\n", carried,
                       carried == 1 ? "" : "s",
                       interrupted ? "; the trial it was stopped in is run again" : "");
  }

  // ---- the corners of the space, before anything is trained -------------------------------
  // A space mic train refuses is found now, not an hour in: the numbers at
  // their low and their high end, and every choice once.
  std::size_t corners = 2;
  for (const Dimension& d : space) {
    corners = std::max(corners, d.choices.size());
  }
  Json common;
  for (std::size_t i = 0; i < corners; ++i) {
    const Point point = corner(space, i);
    try {
      Built built = build_trial(request, space, point, util::to_utf8(dir / trial_name(0)));
      if (i == 0) {
        common = common_options(built.config_json, space);
      }
      built.options.dry_run = true;
      std::ostringstream sink;
      (void)run(built.options, built.config_json, sink);
    } catch (const std::exception& error) {
      throw std::invalid_argument(std::format("the search cannot start: with {}, mic train says: {}",
                                              point_text(space, point),
                                              first_line(error.what())));
    }
  }
  // Trials are compared with each other: say so when the ones to come do not
  // run as the earlier ones did.
  if (stored_common.is_object() && stored_common != common) {
    std::string changed;
    int listed = 0;
    for (const auto& [key, value] : common.items()) {
      const auto was = stored_common.find(key);
      if (was != stored_common.end() && *was == value) {
        continue;
      }
      if (++listed <= 6) {
        changed += std::format("{}{} (was {}, now {})", changed.empty() ? "" : ", ", key,
                               was != stored_common.end() ? was->dump() : "unknown",
                               value.dump());
      }
    }
    if (listed > 6) {
      changed += std::format(" and {} more", listed - 6);
    }
    if (listed > 0) {
      log << std::format("  note: the earlier trials ran with other options, so the new trials "
                         "are not measured as they were - {}\n",
                         changed);
    }
  }
  if (request.base.dry_run) {
    log << "dry run: the options and the corners of the search space are in order; nothing was "
           "trained and nothing written\n";
    return;
  }

  fs::create_directories(dir);
  const auto write_study = [&] {
    Json root = Json::object();
    root["mic_study"] = kStudyVersion;
    root["space"] = space_json(space);
    // What the trials have in common, as the first of them ran.
    root["options"] = stored_common.is_object() ? stored_common : common;
    root["trials"] = Json::array();
    for (const Trial& trial : trials) {
      root["trials"].push_back(trial_json(space, trial));
    }
    write_file(study_path, root.dump(2) + "\n");
  };
  const auto write_tables = [&] {
    std::string csv = "number,state,value,target_met,recall,specificity,best_epoch,epochs,seconds";
    for (const Dimension& d : space) {
      csv += "," + csv_field(d.key);
    }
    csv += ",error\n";
    for (const Trial& trial : trials) {
      csv += std::format("{},{},{},{},{:.6f},{:.6f},{},{},{:.1f}", trial.number, trial.state,
                         std::isfinite(trial.value) ? std::format("{:.6f}", trial.value) : "",
                         trial.target_met ? 1 : 0, trial.recall, trial.specificity,
                         trial.best_epoch >= 0 ? std::to_string(trial.best_epoch) : "",
                         trial.epochs, trial.seconds);
      for (std::size_t i = 0; i < space.size(); ++i) {
        csv += "," + csv_field(value_text(space[i], trial.point[i]));
      }
      csv += "," + csv_field(trial.error) + "\n";
    }
    write_file(dir / kTrialsFile, csv);

    const fs::path best_path = dir / kBestFile;
    const Trial* const best = best_of(trials);
    if (best == nullptr) {
      fs::remove(best_path, ignored);
      return;
    }
    const std::string run_dir = trial_name(best->number);
    Json root = Json::object();
    root["number"] = best->number;
    root["value"] = best->value;
    root["target_met"] = best->target_met;
    root["recall"] = best->recall;
    root["specificity"] = best->specificity;
    root["best_epoch"] = best->best_epoch;
    root["params"] = params_json(space, best->point);
    root["run_dir"] = run_dir;
    const std::optional<std::string> checkpoint = best_checkpoint_in(dir / run_dir);
    root["checkpoint"] = checkpoint ? Json(run_dir + "/" + *checkpoint) : Json(nullptr);
    root["repeat"] = repeat_command(dir, best->number);
    write_file(best_path, root.dump(2) + "\n");
  };

  // ---- the trials ----------------------------------------------------------------------
  std::vector<std::vector<double>> curves;
  for (const Trial& trial : trials) {
    if (trial.finished()) {
      curves.push_back(trial.scores);
    }
  }
  int failures_in_a_row = 0;
  for (int number = static_cast<int>(trials.size()); number < search.trials; ++number) {
    std::vector<Observation> history;
    for (const Trial& trial : trials) {
      if (trial.finished() && std::isfinite(trial.value)) {
        history.push_back({trial.point, trial.value});
      }
    }
    const int previous_best = best_of(trials) != nullptr ? best_of(trials)->number : -1;

    trials.emplace_back();
    Trial& trial = trials.back();
    trial.number = number;
    if (interrupted) {
      trial.point = *interrupted;
      interrupted.reset();
    } else {
      trial.point = suggest(space, history, static_cast<std::uint64_t>(search.search_seed),
                            number, SamplerOptions{search.startup_trials, 24});
    }
    write_study();

    const fs::path trial_dir = dir / trial_name(number);
    fs::remove_all(trial_dir, ignored);  // what a trial stopped part-way left
    log << std::format("trial {:03d}: {}\n", number, point_text(space, trial.point));
    log.flush();

    const auto started = std::chrono::steady_clock::now();
    try {
      const Built built = build_trial(request, space, trial.point, util::to_utf8(trial_dir));
      RunControl control;
      control.resumable = false;
      control.after_epoch = [&](const EpochReport& report) {
        trial.scores.push_back(score_of(report.target_met, report.recall, report.specificity));
        return search.no_prune ||
               !falls_behind(curves, trial.scores, search.prune_warmup, search.prune_startup);
      };
      TrialLog buffer(log, dir / (trial_name(number) + ".log"));
      std::ostream run_log(&buffer);
      const RunResult result = run(built.options, built.config_json, run_log, control);
      trial.state = result.stopped_by_hook ? "pruned" : "complete";
      trial.epochs = result.epochs_run;
      trial.best_epoch = result.best_epoch.value_or(-1);
      trial.target_met = result.target_met;
      trial.recall = result.recall;
      trial.specificity = result.specificity;
      trial.value = result.best_epoch
                        ? score_of(result.target_met, result.recall, result.specificity)
                        : std::numeric_limits<double>::quiet_NaN();
    } catch (const std::exception& error) {
      trial.state = "failed";
      trial.error = first_line(error.what());
      trial.epochs = static_cast<int>(trial.scores.size());
    }
    trial.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

    // The weights are kept for the best trial alone.
    const Trial* const best = best_of(trials);
    const bool is_best = best != nullptr && best->number == number;
    if (!search.keep_checkpoints) {
      drop_weights(trial_dir, is_best);
      if (is_best && previous_best >= 0) {
        drop_weights(dir / trial_name(previous_best), false);
      }
    }
    if (trial.finished()) {
      curves.push_back(trial.scores);
    }
    write_study();
    write_tables();

    const std::string took = trial.seconds >= 90.0 ? std::format("{:.1f} min", trial.seconds / 60.0)
                                                   : std::format("{:.0f} s", trial.seconds);
    if (trial.state == "failed") {
      log << std::format("trial {:03d}: failed - {}\n", number, trial.error);
    } else if (trial.state == "pruned") {
      log << std::format("trial {:03d}: stopped after epoch {}, behind the earlier trials - {}, "
                         "{}\n",
                         number, trial.epochs - 1, score_text(trial), took);
    } else {
      log << std::format("trial {:03d}: {}, best epoch {} of {}, {}{}\n", number,
                         score_text(trial), trial.best_epoch, trial.epochs, took,
                         is_best ? " - the best so far" : "");
    }
    log.flush();

    failures_in_a_row = trial.state == "failed" ? failures_in_a_row + 1 : 0;
    if (failures_in_a_row >= kMostFailuresInARow) {
      throw std::runtime_error(std::format(
          "{} trials in a row failed, the last with: {} (the study so far is in {})",
          kMostFailuresInARow, trial.error, dir_text));
    }
  }

  // ---- what came of it ---------------------------------------------------------------------
  if (trials.size() == carried && !trials.empty()) {
    write_tables();
  }
  const auto count = [&trials](std::string_view state) {
    return std::count_if(trials.begin(), trials.end(),
                         [state](const Trial& t) { return t.state == state; });
  };
  log << std::format("search done: {} trials - {} ran to their end, {} stopped early, {} "
                     "failed\n",
                     trials.size(), count("complete"), count("pruned"), count("failed"));
  const Trial* const best = best_of(trials);
  if (best == nullptr) {
    log << "  no trial ran to its end, so there is no best one\n";
    return;
  }
  const fs::path best_dir = dir / trial_name(best->number);
  log << std::format("best: trial {:03d}, {}, at its epoch {}\n", best->number, score_text(*best),
                     best->best_epoch);
  log << std::format("  {}\n", point_text(space, best->point));
  if (const std::optional<std::string> checkpoint = best_checkpoint_in(best_dir)) {
    log << std::format("  its checkpoint: {}\n",
                       util::to_utf8(best_dir / util::to_path(*checkpoint)));
  }
  log << std::format("  to train it again: {}\n", repeat_command(dir, best->number));
}

}  // namespace mic::train
