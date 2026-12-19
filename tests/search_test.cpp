// `mic search`, from the sampler to whole studies.
//
//   mic_search_test DIR [SECTION]
//
// DIR holds what mic_make_fixtures writes. With SECTION, only the sections
// whose name contains it are run ("parts", "hook", "study", ...).
//
//   parts     the space file: what it may say, how it reads back, and every
//             refusal. Draws before any trial has scored: inside the range,
//             on the steps, whole where they must be, the end values as often
//             as the others, evenly in the logarithm where asked - and the
//             same for the same seed, trial and record. Draws once trials
//             have scored: on functions with a known best point they gather
//             round it, for a number, a number on a logarithmic scale and a
//             choice, and find better points than random draws do; they
//             follow the best tenth of the trials, and never more than 25.
//             The rule that stops a trial, case by case.
//   hook      what a run offers a search: it is told every epoch's result as
//             metrics.csv has it, stops where it is told to with its files
//             complete, runs the epochs before exactly as a run left alone,
//             leaves out classifier re-training, and writes no checkpoint to
//             resume from when none is wanted.
//   study     a study with the options a model case of the fixtures was
//             trained with, over two learning rates: the case's own, which
//             learned its dataset, and one too small to learn anything - in an
//             order that makes the rule stop a trial whichever way the two
//             differ.
//             Every draw is the sampler's for the study's own record, every
//             stop the rule's for its own scores; a trial at the case's rate
//             is the case's run, epoch by epoch; the trial folders, logs,
//             tables and the best trial are the ones the record names; only
//             the best trial keeps its weights.
//   stops     a study over two settings that score apart from the first
//             epoch on whatever the weights do, so that every stop is known
//             beforehand: which trials are stopped and after which epoch,
//             that a stopped trial's scores count for the trials after it,
//             that it counts when later points are drawn, and that
//             --no-prune stops none.
//   carried   a study over numbers, steps, choices and an option left unset,
//             run in two goes: the first go's trials are untouched, the later
//             ones are drawn from them. The command it names trains the best
//             trial again to the very numbers. A trial the search was stopped
//             in is run again at the point it had. A study file that was not
//             written by this program, or over another space, is refused and
//             left alone.
//   options   what wins: the command line over the space, the space over the
//             config file - an option drawn as unset included - and the
//             config file over the defaults.
//   failures  a trial mic train refuses is recorded and the search goes on;
//             five in a row end it.
//   refusals  every way a search is refused before a trial runs, a corner of
//             the space mic train would refuse among them; none leaves a
//             folder. --dry-run checks the same and writes nothing.
//
// Everything trains the smallest network (--arch tiny, about 0.1 M
// parameters) on the CPU, where a run repeats exactly, for a few epochs of a
// small dataset. The studies go to DIR/search_out, a folder per section,
// which a section that found nothing wrong removes again.
#include "cli_support.h"

#include "train/options.h"
#include "train/run.h"
#include "train/search.h"
#include "util/path.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace train = mic::train;
using Json = nlohmann::json;
using mic::util::to_utf8;
using namespace mic::test;

int checks = 0;
int searches_run = 0;      // `mic search` that ran
int searches_refused = 0;  // `mic search` that refused to

// The command line, in this process. Counts what became of `mic search`.
Run run_cli(const std::vector<std::string>& arguments) {
  Run done = run_mic(arguments);
  const bool help = std::find(arguments.begin(), arguments.end(), "--help") != arguments.end();
  if (!arguments.empty() && arguments.front() == "search" && !help) {
    ++(done.code == 0 ? searches_run : searches_refused);
  }
  return done;
}

void check(bool condition, const std::string& what) {
  ++checks;
  if (!condition) {
    fail(what);
  }
}

// function() must throw std::invalid_argument with `part` in its message.
template <class Function>
void expect_invalid(const std::string& what, Function&& function, std::string_view part = {}) {
  ++checks;
  try {
    function();
    fail(what + ": nothing was thrown");
  } catch (const std::invalid_argument& error) {
    if (!contains(error.what(), part)) {
      fail(std::format("{}: the message '{}' does not contain '{}'", what, error.what(), part));
    }
  } catch (const std::exception& error) {
    fail(std::format("{}: something else was thrown: {}", what, error.what()));
  }
}

bool about(double a, double b, double tolerance) { return std::abs(a - b) <= tolerance; }

const double kInfinity = std::numeric_limits<double>::infinity();

// ======================================================================================
// parts
// ======================================================================================

void check_space() {
  // ---- the space searched when no file is given
  const train::Space standard = train::default_space();
  std::vector<std::string> keys;
  for (const train::Dimension& d : standard) {
    keys.push_back(d.key);
  }
  check(join(keys, " ") == "focal_gamma hn_alpha_end lr optimizer recall_first weight_decay",
        "default space: its options, by name: " + join(keys, " "));
  if (standard.size() == 6) {
    const train::Dimension& lr = standard[2];
    check(lr.kind == train::Dimension::Kind::real && lr.low == 1e-5 && lr.high == 1e-2 && lr.log &&
              lr.step == 0.0,
          "default space: lr is 1e-5 to 1e-2 on a logarithmic scale");
    const train::Dimension& gamma = standard[0];
    check(gamma.kind == train::Dimension::Kind::real && gamma.low == 0.5 && gamma.high == 4.0 &&
              !gamma.log,
          "default space: focal_gamma is 0.5 to 4");
    check(standard[3].kind == train::Dimension::Kind::categorical &&
              standard[3].choices == std::vector<std::string>{"\"adamw\"", "\"sgd\""},
          "default space: optimizer is adamw or sgd");
    check(standard[4].choices == std::vector<std::string>{"null", "1", "2", "3", "4", "5"},
          "default space: recall_first is unset or a level");
    check(train::describe(standard[4]) == "unset | 1 | 2 | 3 | 4 | 5",
          "default space: recall_first described: " + train::describe(standard[4]));
  }

  // ---- a file with everything a file may say
  const std::string text = R"({
    "_comment": "a key that starts with an underscore says nothing",
    "--weight-decay": {"type": "float", "low": 1e-6, "high": 1e-2, "log": true},
    "batch-size": {"type": "int", "low": 16, "high": 64, "step": 16},
    "epochs": {"type": "int", "low": 2, "high": 9},
    "focal_gamma": {"type": "float", "low": 0.5, "high": 3.0, "step": 0.5, "log": false},
    "freeze-epochs": {"type": "int", "low": 1, "high": 64, "log": true},
    "augment": {"type": "categorical", "choices": [[], ["hflip"], ["hflip", "vflip"]]},
    "recall_first": {"type": "categorical", "choices": [null, 2, "x"]}
  })";
  const train::Space space = train::parse_space(text);
  keys.clear();
  for (const train::Dimension& d : space) {
    keys.push_back(d.key);
  }
  check(join(keys, " ") ==
            "augment batch_size epochs focal_gamma freeze_epochs recall_first weight_decay",
        "space file: the keys as options have them, in order, the comment left out: " +
            join(keys, " "));
  if (space.size() == 7) {
    using Kind = train::Dimension::Kind;
    check(space[0].kind == Kind::categorical &&
              space[0].choices ==
                  std::vector<std::string>{"[]", "[\"hflip\"]", "[\"hflip\",\"vflip\"]"},
          "space file: a choice may be a list");
    check(space[1].kind == Kind::integer && space[1].low == 16 && space[1].high == 64 &&
              space[1].step == 16,
          "space file: a whole number in steps");
    check(space[2].kind == Kind::integer && space[2].step == 1, "space file: a whole number");
    check(space[3].kind == Kind::real && space[3].step == 0.5 && !space[3].log,
          "space file: a number in steps");
    check(space[4].kind == Kind::integer && space[4].log, "space file: a whole number, log");
    check(space[5].choices == std::vector<std::string>{"null", "2", "\"x\""},
          "space file: a choice may be null, a number or text");
    check(space[6].kind == Kind::real && space[6].log && space[6].low == 1e-6,
          "space file: a number on a logarithmic scale");

    const std::vector<std::string> described{
        "[] | [\"hflip\"] | [\"hflip\",\"vflip\"]",
        "16 .. 64, whole numbers in steps of 16",
        "2 .. 9, whole numbers",
        "0.5 .. 3, in steps of 0.5",
        "1 .. 64, whole numbers, evenly in the logarithm",
        "unset | 2 | x",
        "1e-06 .. 0.01, evenly in the logarithm",
    };
    for (std::size_t i = 0; i < space.size(); ++i) {
      check(train::describe(space[i]) == described[i],
            std::format("space file: {} described as '{}', expected '{}'", space[i].key,
                        train::describe(space[i]), described[i]));
    }
  }

  // ---- written out and read back
  const std::string dumped = train::dump_space(space);
  const train::Space again = train::parse_space(dumped);
  check(train::dump_space(again) == dumped, "space file: written, read and written again alike");
  check(again.size() == space.size(), "space file: read back with every option");
  for (std::size_t i = 0; i < std::min(again.size(), space.size()); ++i) {
    const train::Dimension& a = space[i];
    const train::Dimension& b = again[i];
    check(a.key == b.key && a.kind == b.kind && a.low == b.low && a.high == b.high &&
              a.log == b.log && a.step == b.step && a.choices == b.choices,
          "space file: " + a.key + " read back as it was");
  }

  // ---- what a file may not say
  struct Refusal {
    const char* text;
    const char* part;
  };
  const std::vector<Refusal> refusals{
      {R"({"lr": )", "not valid JSON"},
      {R"([1, 2])", "the top level must be a JSON object"},
      {R"({})", "names no option to search"},
      {R"({"_note": {"type": "float", "low": 1, "high": 2}})", "names no option to search"},
      {R"({"batch_size": {"type": "int", "low": 1, "high": 2},
           "batch-size": {"type": "int", "low": 1, "high": 2}})",
       "is given twice"},
      {R"({"lr": 3})", "'lr' needs a spec such as"},
      {R"({"lr": {"low": 1, "high": 2}})", "'lr' needs a spec such as"},
      {R"({"lr": {"type": 1, "low": 1, "high": 2}})", "'lr' needs a spec such as"},
      {R"({"lr": {"type": "uniform", "low": 1, "high": 2}})", "'lr' has the type \"uniform\""},
      {R"({"lr": {"type": "float", "low": 2, "high": 1}})", "'lr' needs \"low\" below \"high\""},
      {R"({"lr": {"type": "float", "low": 1, "high": 1}})", "'lr' needs \"low\" below \"high\""},
      {R"({"lr": {"type": "float", "low": "a", "high": 1}})", "needs a number for \"low\""},
      {R"({"lr": {"type": "float", "high": 1}})", "needs a number for \"low\""},
      {R"({"lr": {"type": "float", "low": 0}})", "needs a number for \"high\""},
      {R"({"lr": {"type": "float", "low": 0, "high": 1, "log": true}})",
       "needs \"low\" above 0 with \"log\""},
      {R"({"lr": {"type": "float", "low": 0.1, "high": 1, "log": "yes"}})",
       "needs true or false for \"log\""},
      {R"({"lr": {"type": "float", "low": 0.1, "high": 1, "step": 0}})",
       "needs a \"step\" above 0"},
      {R"({"lr": {"type": "float", "low": 0.1, "high": 1, "step": 2}})",
       "no larger than the distance"},
      {R"({"lr": {"type": "float", "low": 0.1, "high": 1, "step": "a"}})",
       "needs a number for \"step\""},
      {R"({"lr": {"type": "float", "low": 0.1, "high": 1, "log": true, "step": 0.1}})",
       "cannot have both \"log\" and a \"step\""},
      {R"({"lr": {"type": "float", "low": 1, "high": 100, "log": true, "step": 1}})",
       "cannot have both \"log\" and a \"step\""},
      {R"({"epochs": {"type": "int", "low": 1, "high": 64, "log": true, "step": 2}})",
       "cannot have both \"log\" and a \"step\""},
      {R"({"epochs": {"type": "int", "low": 1.5, "high": 4}})", "must be whole numbers"},
      {R"({"epochs": {"type": "int", "low": 1, "high": 4.5}})", "must be whole numbers"},
      {R"({"epochs": {"type": "int", "low": 1, "high": 4, "step": 1.5}})",
       "must be whole numbers"},
      {R"({"epochs": {"type": "int", "low": 0, "high": 4, "log": true}})",
       "needs \"low\" of at least 1 with \"log\""},
      {R"({"optimizer": {"type": "categorical"}})", "needs \"choices\""},
      {R"({"optimizer": {"type": "categorical", "choices": []}})", "needs \"choices\""},
      {R"({"optimizer": {"type": "categorical", "choices": "sgd"}})", "needs \"choices\""},
      {R"({"optimizer": {"type": "categorical", "choices": [{"a": 1}]}})",
       "a choice that is an object"},
      {R"({"optimizer": {"type": "categorical", "choices": ["sgd", "adamw", "sgd"]}})",
       "lists the choice \"sgd\" twice"},
      {R"({"optimizer": {"type": "categorical", "choices": ["sgd"], "low": 1}})",
       "has \"low\", which a categorical spec does not take"},
      {R"({"lr": {"type": "float", "low": 0.1, "high": 1, "choices": [1]}})",
       "has \"choices\", which a float spec does not take"},
      {R"({"lr": {"type": "float", "low": 0.1, "high": 1, "default": 0.5}})",
       "has \"default\", which a float spec does not take"},
  };
  for (const Refusal& refusal : refusals) {
    const std::string label = std::format("space file {}", refusal.text);
    expect_invalid(label, [&] { (void)train::parse_space(refusal.text); }, refusal.part);
    expect_invalid(label + " (who says so)", [&] { (void)train::parse_space(refusal.text); },
                   "--space: ");
  }
  // A step of 1 is no step: it goes with a logarithmic scale.
  check(train::parse_space(R"({"epochs": {"type": "int", "low": 1, "high": 9, "log": true,
                                          "step": 1}})")
                .size() == 1,
        "space file: a whole number on a logarithmic scale may say step 1");
}

void check_values() {
  const train::Space space = train::parse_space(R"({
    "a": {"type": "float", "low": 0, "high": 1},
    "b": {"type": "int", "low": 0, "high": 9},
    "c": {"type": "categorical", "choices": ["sgd", null, 3, ["hflip"], true, 0.5]}
  })");
  check(train::value_json(space[0], 0.00031) == "0.00031", "value: a number as JSON");
  check(train::value_text(space[0], 0.00031) == "0.00031", "value: a number as text");
  check(train::value_text(space[0], 0.000123456) == "0.0001235", "value: four digits as text");
  check(Json::parse(train::value_json(space[0], 0.1 + 0.2)).get<double>() == 0.1 + 0.2,
        "value: a number's JSON reads back to the very number");
  check(train::value_json(space[1], 3.0) == "3" && train::value_text(space[1], 3.0) == "3",
        "value: a whole number has no fraction");
  const std::vector<std::pair<std::string, std::string>> choices{
      {"\"sgd\"", "sgd"}, {"null", "unset"}, {"3", "3"},
      {"[\"hflip\"]", "[\"hflip\"]"}, {"true", "true"}, {"0.5", "0.5"}};
  for (std::size_t i = 0; i < choices.size(); ++i) {
    const auto at = static_cast<double>(i);
    check(train::value_json(space[2], at) == choices[i].first,
          std::format("value: choice {} as JSON: {}", i, train::value_json(space[2], at)));
    check(train::value_text(space[2], at) == choices[i].second,
          std::format("value: choice {} as text: {}", i, train::value_text(space[2], at)));
  }
}

// The share of the values that are `value`, to within 1e-9.
double share_of(const std::vector<double>& values, double value) {
  const auto count = std::count_if(values.begin(), values.end(),
                                   [value](double v) { return std::abs(v - value) < 1e-9; });
  return static_cast<double>(count) / static_cast<double>(values.size());
}

double share_below(const std::vector<double>& values, double limit) {
  const auto count =
      std::count_if(values.begin(), values.end(), [limit](double v) { return v < limit; });
  return static_cast<double>(count) / static_cast<double>(values.size());
}

void check_random_draws() {
  const train::Space space = train::parse_space(R"({
    "a_real": {"type": "float", "low": -2, "high": 3},
    "b_log": {"type": "float", "low": 1e-5, "high": 1e-1, "log": true},
    "c_steps": {"type": "float", "low": 0.5, "high": 3.0, "step": 0.5},
    "d_short": {"type": "float", "low": 0, "high": 1, "step": 0.3},
    "e_int": {"type": "int", "low": 2, "high": 9},
    "f_int_steps": {"type": "int", "low": 16, "high": 64, "step": 16},
    "g_int_log": {"type": "int", "low": 1, "high": 64, "log": true},
    "h_choice": {"type": "categorical", "choices": ["a", "b", "c", "d"]}
  })");
  check(space.size() == 8, "draws: the space of the test");
  if (space.size() != 8) {
    return;
  }

  // Trial after trial with nothing scored yet: every draw is at random.
  constexpr int kDraws = 4000;
  constexpr std::uint64_t kSeed = 11;
  std::vector<std::vector<double>> column(space.size());
  for (int trial = 0; trial < kDraws; ++trial) {
    const train::Point point = train::suggest(space, {}, kSeed, trial);
    for (std::size_t d = 0; d < space.size(); ++d) {
      column[d].push_back(point[d]);
    }
  }
  const auto lowest = [&](std::size_t d) {
    return *std::min_element(column[d].begin(), column[d].end());
  };
  const auto highest = [&](std::size_t d) {
    return *std::max_element(column[d].begin(), column[d].end());
  };
  // Each of n values alike, to five deviations of 4000 draws.
  constexpr double kSlack = 0.035;
  const auto expect_even = [&](std::size_t d, const std::vector<double>& values) {
    double total = 0.0;
    for (const double value : values) {
      const double share = share_of(column[d], value);
      total += share;
      check(about(share, 1.0 / static_cast<double>(values.size()), kSlack),
            std::format("draws: {} takes {} in {:.3f} of the draws, expected {:.3f}", space[d].key,
                        value, share, 1.0 / static_cast<double>(values.size())));
    }
    check(about(total, 1.0, 1e-12),
          std::format("draws: {} takes only its own values ({:.4f} of the draws do)", space[d].key,
                      total));
  };

  // A number: anywhere in its range, evenly.
  check(lowest(0) >= -2.0 && highest(0) <= 3.0, "draws: a number stays in its range");
  check(lowest(0) < -1.95 && highest(0) > 2.95, "draws: a number reaches both ends of its range");
  check(about(share_below(column[0], 0.5), 0.5, kSlack) &&
            about(share_below(column[0], -0.75), 0.25, kSlack),
        std::format("draws: a number is drawn evenly ({:.3f} below the middle, {:.3f} in the "
                    "first quarter)",
                    share_below(column[0], 0.5), share_below(column[0], -0.75)));
  // On a logarithmic scale: as many draws per decade.
  check(lowest(1) >= 1e-5 && highest(1) <= 1e-1, "draws: a log number stays in its range");
  for (const double limit : {1e-4, 1e-3, 1e-2}) {
    const double expected = (std::log10(limit) + 5.0) / 4.0;
    check(about(share_below(column[1], limit), expected, kSlack),
          std::format("draws: a log number is below {} in {:.3f} of the draws, expected {:.2f}",
                      limit, share_below(column[1], limit), expected));
  }
  // In steps: the values on the steps and no other, the two ends as often as
  // the ones between.
  expect_even(2, {0.5, 1.0, 1.5, 2.0, 2.5, 3.0});
  // The last step is the highest value that is still in the range.
  expect_even(3, {0.0, 0.3, 0.6, 0.9});
  expect_even(4, {2, 3, 4, 5, 6, 7, 8, 9});
  expect_even(5, {16, 32, 48, 64});
  // A whole number on a logarithmic scale: whole, both ends drawn, and the
  // low values as often as the scale says (each value stands for the stretch
  // half a step to either side of it).
  check(std::all_of(column[6].begin(), column[6].end(),
                    [](double v) { return v == std::floor(v) && v >= 1.0 && v <= 64.0; }),
        "draws: a whole log number is whole and in its range");
  check(lowest(6) == 1.0 && highest(6) == 64.0, "draws: a whole log number reaches both ends");
  const double low_share = std::log(8.5 / 0.5) / std::log(64.5 / 0.5);
  check(about(share_below(column[6], 8.5), low_share, kSlack),
        std::format("draws: a whole log number is at most 8 in {:.3f} of the draws, expected "
                    "{:.3f}",
                    share_below(column[6], 8.5), low_share));
  expect_even(7, {0, 1, 2, 3});

  // ---- the same draw for the same seed, trial and record
  const train::Point once = train::suggest(space, {}, kSeed, 5);
  check(once == train::suggest(space, {}, kSeed, 5), "draws: the same seed and trial draw alike");
  check(once != train::suggest(space, {}, kSeed + 1, 5), "draws: another seed draws otherwise");
  check(once != train::suggest(space, {}, kSeed, 6), "draws: another trial draws otherwise");
  // Until enough trials have scored, what they scored changes nothing.
  std::vector<train::Observation> scored;
  for (int trial = 0; trial < 3; ++trial) {
    scored.push_back({train::suggest(space, {}, kSeed, trial), 0.1 * trial});
  }
  check(once == train::suggest(space, scored, kSeed, 5, {10, 24}),
        "draws: three scored trials of ten change nothing");
  const train::Point led = train::suggest(space, scored, kSeed, 5, {3, 24});
  check(once != led, "draws: with three scored trials of three, the draw follows them");
  check(led == train::suggest(space, scored, kSeed, 5, {3, 24}),
        "draws: the same record draws alike");
  std::vector<train::Observation> other = scored;
  other[0].value = 9.0;
  check(led != train::suggest(space, other, kSeed, 5, {3, 24}),
        "draws: another record draws otherwise");
}

// A study on a function: the sampler picks each point, the function scores it.
template <class Objective>
std::vector<train::Observation> optimise(const train::Space& space, Objective&& objective,
                                         std::uint64_t seed, int trials, int startup) {
  std::vector<train::Observation> history;
  for (int trial = 0; trial < trials; ++trial) {
    train::Point point = train::suggest(space, history, seed, trial, {startup, 24});
    const double value = objective(point);
    history.push_back({std::move(point), value});
  }
  return history;
}

template <class Measure>
double mean_over(const std::vector<train::Observation>& history, std::size_t from, std::size_t to,
                 Measure&& measure) {
  double total = 0.0;
  for (std::size_t i = from; i < to; ++i) {
    total += measure(history[i]);
  }
  return total / static_cast<double>(to - from);
}

void check_model_draws() {
  constexpr int kTrials = 60;
  constexpr int kStartup = 10;
  const auto best_of = [](const std::vector<train::Observation>& history) {
    return std::max_element(history.begin(), history.end(),
                            [](const train::Observation& a, const train::Observation& b) {
                              return a.value < b.value;
                            })
        ->value;
  };

  // ---- a number: the best point is 0.7
  const train::Space number =
      train::parse_space(R"({"x": {"type": "float", "low": 0, "high": 1}})");
  // ---- on a logarithmic scale: the best point is 1e-3, the middle of the scale
  //      being 1e-2
  const train::Space log_number =
      train::parse_space(R"({"x": {"type": "float", "low": 1e-5, "high": 10, "log": true}})");
  // ---- a choice: the fourth of five is the good one
  const train::Space choice = train::parse_space(
      R"({"x": {"type": "categorical", "choices": ["a", "b", "c", "d", "e"]}})");
  // ---- whole numbers in steps: 40 of 8, 16 .. 96
  const train::Space stepped =
      train::parse_space(R"({"x": {"type": "int", "low": 8, "high": 96, "step": 8}})");
  // ---- all of them at once
  const train::Space joint = train::parse_space(R"({
    "a": {"type": "float", "low": 0, "high": 1},
    "b": {"type": "float", "low": 1e-5, "high": 10, "log": true},
    "c": {"type": "categorical", "choices": ["a", "b", "c", "d", "e"]},
    "d": {"type": "int", "low": 8, "high": 96, "step": 8}
  })");
  const auto joint_value = [](const train::Point& p) {
    return -(p[0] - 0.7) * (p[0] - 0.7) - 0.02 * (std::log10(p[1]) + 3.0) * (std::log10(p[1]) + 3.0) +
           (p[2] == 3.0 ? 0.2 : 0.0) - 0.0001 * (p[3] - 40.0) * (p[3] - 40.0);
  };

  double led_total = 0.0;
  double random_total = 0.0;
  for (const std::uint64_t seed : {1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 6ULL}) {
    const auto late = [&](const std::vector<train::Observation>& history, auto&& measure) {
      return mean_over(history, 30, history.size(), measure);
    };
    {
      const auto history = optimise(
          number, [](const train::Point& p) { return -(p[0] - 0.7) * (p[0] - 0.7); }, seed,
          kTrials, kStartup);
      const double off =
          late(history, [](const train::Observation& o) { return std::abs(o.point[0] - 0.7); });
      // Draws at random are 0.29 off on average.
      check(off < 0.15, std::format("model draws, seed {}: a number's later trials are {:.3f} "
                                    "off the best point on average, expected under 0.15",
                                    seed, off));
      check(best_of(history) > -0.03 * 0.03,
            std::format("model draws, seed {}: the best trial is {:.4f} off the best point", seed,
                        std::sqrt(-best_of(history))));
    }
    {
      const auto history = optimise(
          log_number,
          [](const train::Point& p) {
            return -(std::log10(p[0]) + 3.0) * (std::log10(p[0]) + 3.0);
          },
          seed, kTrials, kStartup);
      const double off = late(history, [](const train::Observation& o) {
        return std::abs(std::log10(o.point[0]) + 3.0);
      });
      // Draws at random over the six decades are 1.67 decades off on average.
      check(off < 0.9, std::format("model draws, seed {}: a log number's later trials are {:.3f} "
                                   "decades off the best point on average, expected under 0.9",
                                   seed, off));
    }
    {
      const auto history = optimise(
          choice, [](const train::Point& p) { return p[0] == 3.0 ? 1.0 : 0.0; }, seed, kTrials,
          kStartup);
      const double good =
          late(history, [](const train::Observation& o) { return o.point[0] == 3.0 ? 1.0 : 0.0; });
      // Draws at random take it one time in five.
      check(good > 0.4, std::format("model draws, seed {}: the good choice is taken in {:.2f} of "
                                    "the later trials, expected over 0.4",
                                    seed, good));
    }
    {
      const auto history = optimise(
          stepped, [](const train::Point& p) { return -std::abs(p[0] - 40.0); }, seed, kTrials,
          kStartup);
      check(std::all_of(history.begin(), history.end(),
                        [](const train::Observation& o) {
                          return o.point[0] >= 8.0 && o.point[0] <= 96.0 &&
                                 std::fmod(o.point[0], 8.0) == 0.0;
                        }),
            std::format("model draws, seed {}: stepped whole numbers stay on their steps", seed));
      const double off =
          late(history, [](const train::Observation& o) { return std::abs(o.point[0] - 40.0); });
      // Draws at random are 25 off on average.
      check(off < 15.0, std::format("model draws, seed {}: stepped numbers' later trials are "
                                    "{:.1f} off the best point on average, expected under 15",
                                    seed, off));
      check(best_of(history) == 0.0,
            std::format("model draws, seed {}: the best step is found", seed));
    }
    {
      const auto led = optimise(joint, joint_value, seed, kTrials, kStartup);
      const auto at_random = optimise(joint, joint_value, seed, kTrials, 1000);
      for (const train::Observation& o : led) {
        check(o.point[0] >= 0.0 && o.point[0] <= 1.0 && o.point[1] >= 1e-5 && o.point[1] <= 10.0 &&
                  o.point[2] >= 0.0 && o.point[2] <= 4.0 && o.point[2] == std::floor(o.point[2]) &&
                  std::fmod(o.point[3], 8.0) == 0.0 && o.point[3] >= 8.0 && o.point[3] <= 96.0,
              std::format("model draws, seed {}: every draw is a point of the space", seed));
      }
      // The first trials of both are the same draws.
      check(std::equal(led.begin(), led.begin() + kStartup, at_random.begin(),
                       [](const train::Observation& a, const train::Observation& b) {
                         return a.point == b.point;
                       }),
            std::format("model draws, seed {}: the startup trials are the random draws", seed));
      const auto value = [](const train::Observation& o) { return o.value; };
      const double later = mean_over(led, 30, led.size(), value);
      const double later_random = mean_over(at_random, 30, at_random.size(), value);
      check(later > later_random + 0.05,
            std::format("model draws, seed {}: the later trials score {:.3f} on average, random "
                        "draws {:.3f}",
                        seed, later, later_random));
      led_total += best_of(led);
      random_total += best_of(at_random);
    }
  }
  check(led_total > random_total,
        std::format("model draws: over the seeds the best trials sum to {:.4f}, those of random "
                    "draws to {:.4f}",
                    led_total, random_total));
}

// Which trials the draws follow: the best tenth of them, and at most 25.
void check_good_share() {
  const train::Space number =
      train::parse_space(R"({"x": {"type": "float", "low": 0, "high": 1}})");
  const auto share_low = [&](const std::vector<train::Observation>& history) {
    int low = 0;
    constexpr int kDraws = 40;
    for (int i = 0; i < kDraws; ++i) {
      const int trial = static_cast<int>(history.size()) + i;
      low += train::suggest(number, history, 3, trial, {10, 24})[0] < 0.5 ? 1 : 0;
    }
    return static_cast<double>(low) / kDraws;
  };

  // Twenty trials: the best two near 0.2, the eight after them near 0.8, the
  // other ten spread over the range. A tenth of twenty is two.
  std::vector<train::Observation> twenty;
  for (int i = 0; i < 2; ++i) {
    twenty.push_back({{0.19 + 0.02 * i}, 10.0 - i});
  }
  for (int i = 0; i < 8; ++i) {
    twenty.push_back({{0.78 + 0.005 * i}, 5.0 - 0.1 * i});
  }
  for (int i = 0; i < 10; ++i) {
    twenty.push_back({{0.05 + 0.1 * i}, 1.0 - 0.01 * i});
  }
  const double tenth = share_low(twenty);
  check(tenth >= 0.9, std::format("good share: with the best two of twenty trials near 0.2 and "
                                  "the next eight near 0.8, {:.2f} of the draws are in the lower "
                                  "half, expected at least 0.9",
                                  tenth));
  // The order the trials came in does not matter, only their scores.
  std::vector<train::Observation> turned(twenty.rbegin(), twenty.rend());
  check(share_low(turned) >= 0.9, "good share: the best trials lead wherever they are in the "
                                  "record");
  // Scored the other way round, the draws go to the other end.
  std::vector<train::Observation> swapped = twenty;
  for (std::size_t i = 0; i < 2; ++i) {
    swapped[i].value = 4.0 - 0.1 * static_cast<double>(i);
  }
  for (std::size_t i = 2; i < 4; ++i) {
    swapped[i].value = 10.0 - static_cast<double>(i);
  }
  const double other_end = share_low(swapped);
  check(other_end <= 0.1, std::format("good share: with the best two near 0.8, {:.2f} of the "
                                      "draws are in the lower half, expected at most 0.1",
                                      other_end));

  // Four hundred trials: the best 25 spread over the lower half, the next
  // fifteen close together at 0.8, the others spread over the range. A tenth
  // would be forty, and with forty leading, the crowd at 0.8 - four times as
  // dense as the lower half - would draw the points to it. 25 is the most
  // that lead.
  std::vector<train::Observation> many;
  for (int i = 0; i < 25; ++i) {
    many.push_back({{0.02 + 0.0184 * i}, 100.0 - i});
  }
  for (int i = 0; i < 15; ++i) {
    many.push_back({{0.8 + 0.0005 * i}, 50.0 - i});
  }
  for (int i = 0; i < 360; ++i) {
    many.push_back({{(i + 0.5) / 360.0}, 1.0 - 0.001 * i});
  }
  const double capped = share_low(many);
  check(capped >= 0.9, std::format("good share: with the best 25 of 400 trials in the lower "
                                   "half and the next fifteen at 0.8, {:.2f} of the draws are in "
                                   "the lower half, expected at least 0.9",
                                   capped));
}

void check_stopping() {
  // ---- a trial's score
  check(train::score_of(true, 0.9, 0.7) == 0.7, "score: specificity when the target is met");
  check(about(train::score_of(false, 0.9, 0.7), -0.1, 1e-12),
        "score: recall - 1 when it is not");
  check(train::score_of(true, 0.8, 0.0) > train::score_of(false, 0.999, 1.0),
        "score: a trial at the target ranks above any trial below it");
  check(train::score_of(false, 0.5, 0.0) > train::score_of(false, 0.4, 0.9),
        "score: below the target, the higher recall ranks first");
  check(train::score_of(false, std::nan(""), 0.0) == -kInfinity,
        "score: a recall that is no number ranks last");
  check(train::score_of(true, 0.9, std::nan("")) == 0.0 &&
            train::score_of(true, 0.9, std::nan("")) > train::score_of(false, 0.999, 1.0),
        "score: at the target with no hard negatives to reject, a trial still ranks above "
        "every trial below the target");

  // ---- behind the others
  using Curves = std::vector<std::vector<double>>;
  const Curves three{{0.1, 0.2, 0.3}, {0.3, 0.2, 0.5}, {0.2, 0.4, 0.4}};
  // Their best scores by the first, second and third epoch: 0.1 0.3 0.2,
  // 0.2 0.3 0.4, 0.3 0.5 0.4 - with the medians 0.2, 0.3 and 0.4.
  check(train::falls_behind(three, {0.15}, 0, 1), "stopping: below the median of the others");
  check(!train::falls_behind(three, {0.2}, 0, 1), "stopping: at the median is not behind");
  check(!train::falls_behind(three, {0.25}, 0, 1), "stopping: above the median");
  check(!train::falls_behind(three, {0.15}, 1, 1), "stopping: never within the warm-up epochs");
  check(train::falls_behind(three, {0.15, 0.15}, 1, 1), "stopping: once the warm-up is over");
  check(!train::falls_behind(three, {0.15, 0.15}, 2, 1),
        "stopping: the warm-up counts epochs run");
  check(train::falls_behind(three, {0.15}, 0, 3), "stopping: with as many earlier trials as asked");
  check(!train::falls_behind(three, {0.15}, 0, 4), "stopping: not with fewer earlier trials");
  // Its best score counts, not its latest.
  check(!train::falls_behind(three, {0.35, 0.1}, 0, 1), "stopping: a trial's best score counts");
  check(train::falls_behind(three, {0.25, 0.1}, 0, 1),
        "stopping: the others' best by the same epoch counts");
  check(train::falls_behind(three, {0.25, 0.1, 0.39}, 0, 1) &&
            !train::falls_behind(three, {0.25, 0.1, 0.4}, 0, 1),
        "stopping: at the third epoch against the third median");
  // What the others reached later says nothing about now.
  const Curves late{{0.0, 0.0, 0.9}, {0.0, 0.0, 0.9}, {0.0, 0.0, 0.9}};
  check(!train::falls_behind(late, {0.1, 0.1}, 0, 1),
        "stopping: the others' later epochs are not held against a trial");
  check(train::falls_behind(late, {0.1, 0.1, 0.1}, 0, 1), "stopping: until it gets there");
  // A trial that ended earlier is no measure for epochs it never ran.
  const Curves uneven{{0.9}, {0.9}, {0.0, 0.0}};
  check(train::falls_behind(uneven, {0.5}, 0, 1), "stopping: against all three at the first epoch");
  check(!train::falls_behind(uneven, {0.5, 0.5}, 0, 1),
        "stopping: against the one that got as far at the second");
  check(!train::falls_behind(uneven, {-0.5, -0.5}, 0, 2),
        "stopping: one that got as far is not two");
  // Of an even number, the middle of the middle two.
  const Curves two{{0.2}, {0.4}};
  check(train::falls_behind(two, {0.29}, 0, 1) && !train::falls_behind(two, {0.31}, 0, 1),
        "stopping: the median of two is their middle");
  check(!train::falls_behind(three, {}, 0, 1), "stopping: a trial with no epoch is not behind");
  check(!train::falls_behind({}, {0.0}, 0, 1) && !train::falls_behind({}, {0.0}, 0, 0),
        "stopping: the first trial is not behind");
  check(train::falls_behind({{-1.0}, {-1.0}}, {-kInfinity}, 0, 1),
        "stopping: a score that is no number is behind any that is one");
}

// ======================================================================================
// whole runs and studies
// ======================================================================================

struct Paths {
  fs::path fixtures;
  fs::path out;

  [[nodiscard]] std::string file(const std::string& name) const {
    return to_utf8(fixtures / mic::util::to_path(name));
  }
  [[nodiscard]] fs::path dir(const std::string& name) const {
    return out / mic::util::to_path(name);
  }
};

// What every run in this file is given: the CPU, two reader threads, no
// progress line.
const std::vector<std::string> kCpu{"--no-progress", "--threads", "2", "--device", "cpu"};
// The dataset of random pixels (u8_no_test_split.h5), on the smallest network
// at the smallest input a network takes: an epoch in a fraction of a second,
// nothing to learn.
const std::vector<std::string> kTiny =
    with({"--arch", "tiny", "--no-pretrained", "--input-size", "32", "--target-recall", "0.8",
          "--recall-agg", "macro"},
         kCpu);

std::string tail(const std::string& text, std::size_t length = 400) {
  const std::string trim = trimmed(text);
  return trim.substr(trim.size() > length ? trim.size() - length : 0);
}

void write_text(const fs::path& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << text;
  if (!out) {
    throw std::runtime_error("cannot write " + to_utf8(path));
  }
}

Json read_json(const fs::path& path) { return Json::parse(read_text(path)); }

// The rows of a CSV file, the header first. A field may be quoted.
std::vector<std::vector<std::string>> read_csv(const fs::path& path) {
  std::vector<std::vector<std::string>> rows;
  for (const std::string& line : split_lines(read_text(path))) {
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
    rows.push_back(std::move(fields));
  }
  return rows;
}

std::size_t column_of(const std::vector<std::string>& header, std::string_view name) {
  const auto found = std::find(header.begin(), header.end(), name);
  if (found == header.end()) {
    throw std::runtime_error(std::format("no column '{}'", name));
  }
  return static_cast<std::size_t>(found - header.begin());
}

// The names in a folder, sorted; empty for one that is not there.
std::vector<std::string> names_in(const fs::path& dir) {
  std::vector<std::string> names;
  std::error_code error;
  for (const fs::directory_entry& entry : fs::directory_iterator(dir, error)) {
    names.push_back(to_utf8(entry.path().filename()));
  }
  std::sort(names.begin(), names.end());
  return names;
}

std::vector<std::string> checkpoints_in(const fs::path& dir, std::string_view role = {}) {
  std::vector<std::string> names;
  for (const std::string& name : names_in(dir)) {
    if (name.ends_with(".ckpt.h5") && name.starts_with(role)) {
      names.push_back(name);
    }
  }
  return names;
}

std::size_t lines_starting(const std::string& text, std::string_view start) {
  const std::vector<std::string> lines = split_lines(text);
  return static_cast<std::size_t>(std::count_if(
      lines.begin(), lines.end(), [start](const std::string& l) { return l.starts_with(start); }));
}

std::string trial_name(int number) { return std::format("trial_{:03d}", number); }

// A path as one word of a command line: in quotes when it holds a blank.
std::string as_word(const std::string& path) {
  return path.find(' ') == std::string::npos ? path : '"' + path + '"';
}

// The command a study names for training a trial again.
std::string repeat_command(const fs::path& dir, int number) {
  const std::string name = trial_name(number);
  return std::format("mic train --config {} --out-dir {}",
                     as_word(to_utf8(dir / name / "config.json")),
                     as_word(to_utf8(dir / (name + "_again"))));
}

// The lines of a run's output that report an epoch, each after `indent`.
std::size_t epoch_lines(const std::string& text, std::string_view indent = {}) {
  std::size_t count = 0;
  for (const std::string& line : split_lines(text)) {
    std::string_view rest = line;
    if (!rest.starts_with(indent) || !rest.substr(indent.size()).starts_with("epoch ")) {
      continue;
    }
    rest.remove_prefix(indent.size() + 6);
    const std::size_t digit = rest.find_first_not_of(' ');
    count += digit != std::string_view::npos && rest[digit] >= '0' && rest[digit] <= '9' ? 1 : 0;
  }
  return count;
}

// The arguments with one option's value replaced.
std::vector<std::string> with_option(std::vector<std::string> arguments,
                                     const std::string& option, const std::string& value) {
  for (std::size_t i = 0; i + 1 < arguments.size(); ++i) {
    if (arguments[i] == option) {
      arguments[i + 1] = value;
      return arguments;
    }
  }
  throw std::runtime_error("the arguments have no " + option);
}

// The rows of a run's metrics.csv without the column that holds a duration.
std::vector<std::string> metrics_without_time(const fs::path& run_dir) {
  const auto rows = read_csv(run_dir / "metrics.csv");
  const std::size_t time = column_of(rows.at(0), "epoch_time_s");
  std::vector<std::string> out;
  for (auto row : rows) {
    row.erase(row.begin() + static_cast<std::ptrdiff_t>(time));
    out.push_back(join(row, ","));
  }
  return out;
}

// Each epoch's score, from a run's metrics.csv.
std::vector<double> scores_in(const fs::path& run_dir) {
  const auto rows = read_csv(run_dir / "metrics.csv");
  const std::size_t met = column_of(rows.at(0), "target_met");
  const std::size_t recall = column_of(rows.at(0), "recall");
  const std::size_t specificity = column_of(rows.at(0), "specificity");
  std::vector<double> scores;
  for (std::size_t i = 1; i < rows.size(); ++i) {
    scores.push_back(train::score_of(rows[i].at(met) == "1", std::stod(rows[i].at(recall)),
                                     std::stod(rows[i].at(specificity))));
  }
  return scores;
}

// Each epoch's operating point, from a run's metrics.csv: whether the target
// was met, the recall and the specificity, as the file has them. Shares of
// samples, they do not hang on the order a sum was taken in - unlike the loss
// or the threshold, which do in their last digit when torch runs on another
// number of threads.
std::vector<std::string> operating_points(const fs::path& run_dir) {
  const auto rows = read_csv(run_dir / "metrics.csv");
  const std::size_t met = column_of(rows.at(0), "target_met");
  const std::size_t recall = column_of(rows.at(0), "recall");
  const std::size_t specificity = column_of(rows.at(0), "specificity");
  std::vector<std::string> points;
  for (std::size_t i = 1; i < rows.size(); ++i) {
    points.push_back(std::format("target met {}, recall {}, specificity {}", rows[i].at(met),
                                 rows[i].at(recall), rows[i].at(specificity)));
  }
  return points;
}

// ---- a study's record -------------------------------------------------------------

bool finished(const Json& trial) {
  const std::string state = trial.at("state").get<std::string>();
  return state == "complete" || state == "pruned";
}

// A trial's point, from the values the record holds.
train::Point point_of(const train::Space& space, const Json& params) {
  train::Point point;
  for (const train::Dimension& d : space) {
    const Json& value = params.at(d.key);
    if (d.kind != train::Dimension::Kind::categorical) {
      point.push_back(value.get<double>());
      continue;
    }
    std::size_t index = d.choices.size();
    for (std::size_t c = 0; c < d.choices.size(); ++c) {
      if (Json::parse(d.choices[c]) == value) {
        index = c;
      }
    }
    if (index == d.choices.size()) {
      throw std::runtime_error("a value of " + d.key + " that is not one of its choices");
    }
    point.push_back(static_cast<double>(index));
  }
  return point;
}

Json params_of(const train::Space& space, const train::Point& point) {
  Json params = Json::object();
  for (std::size_t i = 0; i < space.size(); ++i) {
    params[space[i].key] = Json::parse(train::value_json(space[i], point[i]));
  }
  return params;
}

// Every trial's point, from trial `first` on, is what the sampler draws from
// the finished trials before it.
void expect_drawn(const std::string& label, const train::Space& space, const Json& trials,
                  std::uint64_t seed, int startup, int first = 0) {
  std::vector<train::Observation> history;
  for (const Json& trial : trials) {
    const int number = trial.at("number").get<int>();
    if (number >= first) {
      const train::Point drawn = train::suggest(space, history, seed, number, {startup, 24});
      check(params_of(space, drawn) == trial.at("params"),
            std::format("{}: trial {} holds {}, the sampler draws {} from the trials before it",
                        label, number, trial.at("params").dump(),
                        params_of(space, drawn).dump()));
    }
    if (finished(trial) && trial.at("value").is_number()) {
      history.push_back({point_of(space, trial.at("params")), trial.at("value").get<double>()});
    }
  }
}

// Every trial ran exactly as long as the rule lets it, given the scores the
// record holds for it and for the trials before it. Returns how many were
// stopped.
int expect_stops(const std::string& label, const Json& trials, int epochs, int warmup,
                 int startup) {
  std::vector<std::vector<double>> earlier;
  int stopped = 0;
  for (const Json& trial : trials) {
    if (!finished(trial)) {
      continue;
    }
    const int number = trial.at("number").get<int>();
    const auto scores = trial.at("scores").get<std::vector<double>>();
    std::optional<std::size_t> stop;  // epochs run when the rule says stop
    for (std::size_t run = 1; run <= scores.size() && !stop; ++run) {
      const std::vector<double> so_far(scores.begin(),
                                       scores.begin() + static_cast<std::ptrdiff_t>(run));
      if (train::falls_behind(earlier, so_far, warmup, startup)) {
        stop = run;
      }
    }
    const std::string state = trial.at("state").get<std::string>();
    const int ran = trial.at("epochs").get<int>();
    check(static_cast<int>(scores.size()) == ran,
          std::format("{}: trial {} holds {} scores for its {} epochs", label, number,
                      scores.size(), ran));
    if (stop && static_cast<int>(*stop) < epochs) {
      ++stopped;
      check(state == "pruned" && ran == static_cast<int>(*stop),
            std::format("{}: trial {} is behind after {} epochs by its own scores, and is {} "
                        "after {}",
                        label, number, *stop, state, ran));
    } else {
      check(state == "complete" && ran == epochs,
            std::format("{}: trial {} is never behind before its last epoch by its own scores, "
                        "and is {} after {} of {}",
                        label, number, state, ran, epochs));
    }
    earlier.push_back(scores);
  }
  return stopped;
}

// The complete trial with the highest score; the earlier one of two alike.
std::optional<int> best_trial_of(const Json& trials) {
  std::optional<int> best;
  double value = 0.0;
  for (const Json& trial : trials) {
    if (trial.at("state") == "complete" && trial.at("value").is_number() &&
        (!best || trial.at("value").get<double>() > value)) {
      best = trial.at("number").get<int>();
      value = trial.at("value").get<double>();
    }
  }
  return best;
}

struct StudyRules {
  bool keep_checkpoints = false;
  std::string h5;  // every trial's dataset
};

// What a study leaves, against its own record: the trial folders and logs,
// the weights, the table and the best trial. Returns the record.
Json expect_study(const std::string& label, const fs::path& dir, const train::Space& space,
                  std::size_t trial_count, const StudyRules& rules) {
  const Json study = read_json(dir / "study.json");
  check(study.at("mic_study") == 1, label + ": the study file's version");
  check(study.at("space") == Json::parse(train::dump_space(space)),
        label + ": the study file holds the space searched");
  const Json& trials = study.at("trials");
  check(trials.size() == trial_count,
        std::format("{}: {} trials in the study, expected {}", label, trials.size(), trial_count));

  // What the trials share: every option the space does not set.
  const Json& shared = study.at("options");
  check(shared.is_object() && shared.value("h5", "") == rules.h5,
        label + ": the study file holds the options the trials share");
  for (const train::Dimension& d : space) {
    check(!shared.contains(d.key), label + ": " + d.key + " is not among the shared options");
  }
  check(!shared.contains("out_dir"), label + ": the run folder is not among the shared options");

  const std::optional<int> best = best_trial_of(trials);
  int number = 0;
  for (const Json& trial : trials) {
    const std::string name = trial_name(number);
    const std::string who = std::format("{}: trial {}", label, number);
    check(trial.at("number") == number, who + " is numbered in order");
    const fs::path trial_dir = dir / name;
    const std::string state = trial.at("state").get<std::string>();
    if (state == "failed") {
      check(trial.at("error").is_string() && !trial.at("error").get<std::string>().empty(),
            who + " failed, and says why");
      check(trial.at("value").is_null() && trial.at("epochs") == 0,
            who + " failed before an epoch, so has no score");
      check(checkpoints_in(trial_dir).empty(), who + " failed and left no weights");
      ++number;
      continue;
    }
    check(state == "complete" || state == "pruned", who + " is complete or stopped: " + state);
    check(trial.at("error").is_null(), who + " holds no error");

    // The options it ran with: the drawn values, in its own folder.
    const Json config = read_json(trial_dir / "config.json");
    for (const train::Dimension& d : space) {
      check(config.at(d.key) == trial.at("params").at(d.key),
            std::format("{}: ran with {} = {}, drew {}", who, d.key, config.at(d.key).dump(),
                        trial.at("params").at(d.key).dump()));
    }
    check(config.at("out_dir") == to_utf8(trial_dir), who + " ran in its own folder");
    check(config.at("h5") == rules.h5, who + " ran on the dataset");

    // Its scores are its epochs', its value its best epoch's.
    const int epochs = trial.at("epochs").get<int>();
    const std::vector<double> scores = scores_in(trial_dir);
    const auto held = trial.at("scores").get<std::vector<double>>();
    check(static_cast<int>(scores.size()) == epochs && held.size() == scores.size(),
          std::format("{}: {} epochs, {} lines in metrics.csv, {} scores", who, epochs,
                      scores.size(), held.size()));
    for (std::size_t e = 0; e < std::min(scores.size(), held.size()); ++e) {
      check(about(scores[e], held[e], 1e-6),
            std::format("{}: epoch {} scored {}, metrics.csv gives {}", who, e, held[e],
                        scores[e]));
    }
    const Json result = read_json(trial_dir / "result.json");
    check(result.at("epochs_run") == epochs, who + ": the run's summary counts the same epochs");
    check(result.at("stopped_early") == (state == "pruned"),
          who + ": the run's summary says whether it was stopped");
    check(trial.at("best_epoch") == result.at("best_epoch") &&
              trial.at("recall") == result.at("recall") &&
              trial.at("specificity") == result.at("specificity") &&
              trial.at("target_met") == result.at("target_met"),
          who + " holds its best epoch as the run's summary has it");
    check(trial.at("value").get<double>() ==
              train::score_of(result.at("target_met").get<bool>(),
                              result.at("recall").get<double>(),
                              result.at("specificity").get<double>()),
          who + " is valued at its best epoch's score");
    check(!held.empty() &&
              about(trial.at("value").get<double>(), *std::max_element(held.begin(), held.end()),
                    1e-12),
          who + ": its best epoch is the one that scored highest");

    // Its log: the whole run's output.
    const std::string log = read_text(dir / (name + ".log"));
    check(log.starts_with("dataset: ") && contains(log, "\ndone. "),
          who + ": its log holds the run from its first line to its last");
    check(epoch_lines(log) == static_cast<std::size_t>(epochs),
          who + ": its log holds a line per epoch");
    check(contains(log, "given up by the search") == (state == "pruned"),
          who + ": its log says so when the search stopped it");
    if (state == "pruned") {
      check(contains(log, std::format("stopped after epoch {}: given up by the search", epochs - 1)),
            who + ": its log names the epoch it was stopped after");
    }

    // Its weights: none to resume from; the best epoch's for the best trial,
    // or for every trial when asked.
    check(checkpoints_in(trial_dir, "last_").empty(), who + " left no checkpoint to resume from");
    const std::vector<std::string> weights = checkpoints_in(trial_dir);
    if (rules.keep_checkpoints || best == number) {
      check(weights.size() == 1 && weights[0].starts_with("best_"),
            std::format("{} keeps its best epoch's weights and nothing else: {}", who,
                        join(weights, " ")));
      check(weights.size() == 1 && result.at("best_checkpoint") == weights[0],
            who + ": the run's summary names them");
    } else {
      check(weights.empty(), std::format("{} is not the best and keeps no weights: {}", who,
                                         join(weights, " ")));
      check(result.at("best_checkpoint").is_null(),
            who + ": the run's summary names no weights that are gone");
    }
    check(!fs::exists(trial_dir / "snapshots"), who + " left no snapshots");
    ++number;
  }

  // ---- the table
  const auto table = read_csv(dir / "trials.csv");
  std::string header = "number,state,value,target_met,recall,specificity,best_epoch,epochs,seconds";
  for (const train::Dimension& d : space) {
    header += "," + d.key;
  }
  header += ",error";
  check(!table.empty() && join(table[0], ",") == header,
        label + ": the header of trials.csv: " + (table.empty() ? "" : join(table[0], ",")));
  check(table.size() == trials.size() + 1, label + ": a line per trial in trials.csv");
  for (std::size_t i = 1; i < std::min(table.size(), trials.size() + 1); ++i) {
    const std::vector<std::string>& row = table[i];
    const Json& trial = trials[i - 1];
    const std::string who = std::format("{}: trials.csv line {}", label, i);
    check(row.size() == 10 + space.size(), who + " has every field");
    if (row.size() != 10 + space.size()) {
      continue;
    }
    check(row[0] == std::to_string(i - 1) && row[1] == trial.at("state").get<std::string>(),
          who + ": the trial and its state");
    if (trial.at("value").is_number()) {
      check(about(std::stod(row[2]), trial.at("value").get<double>(), 1e-6) &&
                about(std::stod(row[4]), trial.at("recall").get<double>(), 1e-6) &&
                about(std::stod(row[5]), trial.at("specificity").get<double>(), 1e-6) &&
                row[3] == (trial.at("target_met").get<bool>() ? "1" : "0") &&
                row[6] == std::to_string(trial.at("best_epoch").get<int>()),
            who + ": the value, the recall, the specificity and the best epoch");
    } else {
      check(row[2].empty() && row[6].empty(), who + ": no value and no best epoch");
    }
    check(row[7] == std::to_string(trial.at("epochs").get<int>()), who + ": the epochs");
    const train::Point point = point_of(space, trial.at("params"));
    for (std::size_t d = 0; d < space.size(); ++d) {
      check(row[9 + d] == train::value_text(space[d], point[d]),
            std::format("{}: {} is {}, expected {}", who, space[d].key, row[9 + d],
                        train::value_text(space[d], point[d])));
    }
    check(row.back() == (trial.at("error").is_null() ? std::string()
                                                     : trial.at("error").get<std::string>()),
          who + ": the error");
  }

  // ---- the best trial
  const fs::path best_path = dir / "best_trial.json";
  if (!best) {
    check(!fs::exists(best_path), label + ": no best trial, so no best_trial.json");
    return study;
  }
  const Json& winner = trials[static_cast<std::size_t>(*best)];
  const Json named = read_json(best_path);
  const std::string name = trial_name(*best);
  check(named.at("number") == *best,
        std::format("{}: best_trial.json names trial {}, the highest complete one is {}", label,
                    named.at("number").dump(), *best));
  check(named.at("value") == winner.at("value") && named.at("recall") == winner.at("recall") &&
            named.at("specificity") == winner.at("specificity") &&
            named.at("target_met") == winner.at("target_met") &&
            named.at("best_epoch") == winner.at("best_epoch") &&
            named.at("params") == winner.at("params"),
        label + ": best_trial.json holds the trial as the study does");
  check(named.at("run_dir") == name, label + ": best_trial.json names the trial's folder");
  const std::vector<std::string> weights = checkpoints_in(dir / name, "best_");
  check(weights.size() == 1 && named.at("checkpoint") == name + "/" + weights[0],
        label + ": best_trial.json names the trial's weights: " + named.at("checkpoint").dump());
  check(named.at("repeat") == repeat_command(dir, *best),
        label + ": best_trial.json gives the command that trains it again: " +
            named.at("repeat").dump());
  return study;
}

// With more startup trials than trials, every draw is at random and depends
// on the seed and the trial's number alone. The first seed whose trials
// 0, 1, ... draw points that `fits` accepts.
template <class Fits>
std::uint64_t seed_where(const train::Space& space, std::size_t trials, Fits&& fits,
                         std::uint64_t from = 0) {
  for (std::uint64_t seed = from; seed < from + 4'000'000; ++seed) {
    bool all = true;
    for (std::size_t trial = 0; trial < trials && all; ++trial) {
      all = fits(trial, train::suggest(space, {}, seed, static_cast<int>(trial), {1000, 24}));
    }
    if (all) {
      return seed;
    }
  }
  throw std::runtime_error("no seed draws the points the test needs");
}

// The first seed whose trials draw these points.
std::uint64_t seed_drawing(const train::Space& space, const std::vector<train::Point>& wanted) {
  return seed_where(space, wanted.size(), [&wanted](std::size_t trial, const train::Point& point) {
    return point == wanted[trial];
  });
}

// Runs `mic search` and expects it to succeed.
Run search_run(const std::string& label, const std::vector<std::string>& arguments) {
  Run done = run_cli(with({"search"}, arguments));
  ++checks;
  if (done.code != 0) {
    fail(std::format("{}: mic search exited {} ({})", label, done.code,
                     tail(done.err.empty() ? done.out : done.err)));
  }
  return done;
}

void remove_if_clean(const fs::path& dir, std::size_t problems_before) {
  if (problems.size() == problems_before) {
    std::error_code error;
    fs::remove_all(dir, error);
  }
}

// ======================================================================================
// hook
// ======================================================================================

struct Followed {
  train::RunResult result;
  std::vector<train::EpochReport> reports;
  std::string log;
};

// A run of train::run that is told to stop when its `stop_at`-th report
// (from 0) comes in; never for -1.
Followed follow(const Paths& paths, const fs::path& dir, int epochs, int crt_epochs, int stop_at,
                bool resumable) {
  train::Options options;
  options.h5 = paths.file("u8_no_test_split.h5");
  options.out_dir = to_utf8(dir);
  options.arch = "tiny";
  options.no_pretrained = true;
  options.input_size = "32";
  options.epochs = epochs;
  options.batch_size = 32;
  options.device = "cpu";
  options.threads = 2;
  options.no_progress = true;
  options.target_recall = 0.8;
  options.recall_agg = "macro";
  options.crt_epochs = crt_epochs;
  train::resolve(options, {"arch", "epochs", "batch_size", "input_size", "target_recall",
                           "recall_agg", "crt_epochs"});
  const std::string config = train::dump_config(train::option_specs(options));

  Followed followed;
  train::RunControl control;
  control.resumable = resumable;
  control.after_epoch = [&followed, stop_at](const train::EpochReport& report) {
    followed.reports.push_back(report);
    return static_cast<int>(followed.reports.size()) - 1 != stop_at;
  };
  std::ostringstream log;
  followed.result = train::run(options, config, log, control);
  followed.log = log.str();
  return followed;
}

void check_hook(const Paths& paths) {
  const std::size_t before = problems.size();
  const fs::path out = paths.dir("hook");
  fs::create_directories(out);

  // ---- a run that is followed and never stopped
  const fs::path whole_dir = out / "whole";
  const Followed whole = follow(paths, whole_dir, 4, 0, -1, false);
  check(whole.reports.size() == 4, "hook: a report per epoch");
  const auto rows = read_csv(whole_dir / "metrics.csv");
  check(rows.size() == 5, "hook: four epochs in metrics.csv");
  if (whole.reports.size() == 4 && rows.size() == 5) {
    const std::size_t met = column_of(rows[0], "target_met");
    const std::size_t recall = column_of(rows[0], "recall");
    const std::size_t specificity = column_of(rows[0], "specificity");
    for (std::size_t e = 0; e < 4; ++e) {
      const train::EpochReport& report = whole.reports[e];
      check(report.epoch == static_cast<int>(e) &&
                report.target_met == (rows[e + 1][met] == "1") &&
                about(report.recall, std::stod(rows[e + 1][recall]), 1e-6) &&
                about(report.specificity, std::stod(rows[e + 1][specificity]), 1e-6),
            std::format("hook: epoch {} is reported as metrics.csv has it", e));
    }
  }
  check(!whole.result.stopped_by_hook && !whole.result.stopped_early &&
            whole.result.epochs_run == 4,
        "hook: a run that is let run runs to its end");
  check(!contains(whole.log, "given up"), "hook: and says nothing of being given up");
  check(checkpoints_in(whole_dir, "last_").empty() && checkpoints_in(whole_dir, "best_").size() == 1,
        "hook: without a checkpoint to resume from when none is wanted: " +
            join(checkpoints_in(whole_dir), " "));
  const Json whole_summary = read_json(whole_dir / "result.json");
  check(whole_summary.at("stopped_early") == false && whole_summary.at("epochs_run") == 4,
        "hook: the summary of a run let run");

  // ---- stopped after its second epoch
  const fs::path cut_dir = out / "cut";
  const Followed cut = follow(paths, cut_dir, 4, 0, 1, false);
  check(cut.reports.size() == 2, "hook: no report after the one that stopped the run");
  check(cut.result.stopped_by_hook && cut.result.stopped_early && cut.result.epochs_run == 2,
        "hook: the run says it was stopped, and after how many epochs");
  check(contains(cut.log, "stopped after epoch 1: given up by the search") &&
            contains(cut.log, "\ndone. "),
        "hook: its log names the epoch and still ends as a run's does");
  const Json cut_summary = read_json(cut_dir / "result.json");
  check(cut_summary.at("stopped_early") == true && cut_summary.at("epochs_run") == 2 &&
            cut_summary.at("last_epoch") == 1,
        "hook: the summary of a run that was stopped");
  check(fs::exists(cut_dir / "mined_hard_negatives.csv") &&
            fs::exists(cut_dir / "class_thresholds.csv") && fs::exists(cut_dir / "config.json"),
        "hook: a run that was stopped leaves every file a run leaves");
  check(checkpoints_in(cut_dir, "last_").empty() && checkpoints_in(cut_dir, "best_").size() == 1,
        "hook: and its best checkpoint, and none to resume from");
  // The epochs it ran are the epochs of the run that was let run.
  const std::vector<std::string> whole_rows = metrics_without_time(whole_dir);
  const std::vector<std::string> cut_rows = metrics_without_time(cut_dir);
  check(cut_rows.size() == 3 && whole_rows.size() == 5 &&
            std::equal(cut_rows.begin(), cut_rows.end(), whole_rows.begin()),
        "hook: following a run changes nothing about the epochs it runs");

  // ---- told to stop at its last epoch: there is nothing left to give up
  const Followed last = follow(paths, out / "last", 2, 0, 1, false);
  check(last.reports.size() == 2 && !last.result.stopped_by_hook && !last.result.stopped_early &&
            last.result.epochs_run == 2 && !contains(last.log, "given up"),
        "hook: a run told to stop after its last epoch ran to its end");

  // ---- stopped, and resumable
  const fs::path kept_dir = out / "kept";
  const Followed kept = follow(paths, kept_dir, 3, 0, 0, true);
  check(kept.result.stopped_by_hook && kept.result.epochs_run == 1 &&
            checkpoints_in(kept_dir, "last_").size() == 1,
        "hook: a run that may be resumed leaves the checkpoint for it when it is stopped");

  // ---- with classifier re-training to come
  const Followed retrained = follow(paths, out / "crt_whole", 2, 2, -1, false);
  check(retrained.reports.size() == 4 && retrained.reports.back().epoch == 3 &&
            !retrained.result.stopped_by_hook && retrained.result.epochs_run == 4,
        "hook: the epochs of classifier re-training are reported like the others");
  check(contains(retrained.log, "classifier re-training done"),
        "hook: a run that is let run re-trains its classifier");
  const Followed no_crt = follow(paths, out / "crt_cut_main", 2, 2, 1, false);
  check(no_crt.reports.size() == 2 && no_crt.result.stopped_by_hook &&
            no_crt.result.epochs_run == 2 && !contains(no_crt.log, "classifier re-training"),
        "hook: a run stopped at its last main epoch leaves out the re-training");
  const Followed in_crt = follow(paths, out / "crt_cut", 2, 2, 2, false);
  check(in_crt.reports.size() == 3 && in_crt.result.stopped_by_hook &&
            in_crt.result.epochs_run == 3 &&
            contains(in_crt.log, "stopped after epoch 2: given up by the search"),
        "hook: a run can be stopped within the re-training");

  remove_if_clean(out, before);
}

// ======================================================================================
// study
// ======================================================================================

void check_study(const Paths& paths) {
  const std::size_t before = problems.size();
  const std::string label = "study";
  const fs::path out = paths.dir("study");
  fs::create_directories(out);
  const fs::path dir = out / "two rates";  // a blank in the path

  // The run that learns: the first model case of the fixtures trained by the
  // smallest network at its dataset's own size. Every trial is given the
  // options it was trained with (its config.json, beneath the command line),
  // so a trial at its rate is that run again - which met its recall target,
  // as its result.json says - and its epochs are the run's.
  const Json cases = read_json(paths.fixtures / "model_cases.json").at("cases");
  const auto learner = std::find_if(cases.begin(), cases.end(), [](const Json& c) {
    return c.at("arch") == "tiny" &&
           c.at("input_size") == Json::array({c.at("height"), c.at("width")});
  });
  check(learner != cases.end(), label + ": model_cases.json has a case of --arch tiny trained at "
                                        "its stored size");
  if (learner == cases.end()) {
    return;
  }
  const std::string h5 = paths.file(learner->at("dataset").get<std::string>());
  const fs::path case_run =
      paths.fixtures / mic::util::to_path(learner->at("run").get<std::string>());
  const fs::path case_config = case_run / "config.json";
  const Json trained = read_json(case_config);
  const Json case_result = read_json(case_run / "result.json");
  const std::string about_case = std::format("the model case {}", learner->at("name").dump());
  // A trial can be stopped past its warm-up epoch and before its last.
  const int epochs_each = trained.at("epochs").get<int>();
  check(epochs_each >= 3, std::format("{}: {} ran {} epochs; a stop needs three", label,
                                      about_case, epochs_each));
  check(case_result.at("target_met") == true,
        std::format("{}: {} met its recall target", label, about_case));

  // Its rate, and one too small to learn anything in a few epochs.
  const Json learns = trained.at("lr");
  const Json still = 1e-7;
  const fs::path space_file = out / "space.json";
  write_text(space_file,
             Json{{"lr", {{"type", "categorical"}, {"choices", {learns, still}}}}}.dump());
  const train::Space space = train::parse_space(read_text(space_file));
  // The order slow, fast, fast, slow, slow, fast. Two trials are needed
  // before one is stopped. If the fast rate is ahead at any epoch past the
  // first, the fourth trial - slow, after one slow and two fast - is below
  // their median and is stopped; if the slow rate is, the third is.
  const std::vector<train::Point> order{{1.0}, {0.0}, {0.0}, {1.0}, {1.0}, {0.0}};
  const std::uint64_t seed = seed_drawing(space, order);

  const std::vector<std::string> arguments =
      with({h5, "--config", to_utf8(case_config), "--out-dir", to_utf8(dir), "--space",
            to_utf8(space_file), "--trials", "6", "--search-seed", std::to_string(seed),
            "--startup-trials", "100", "--prune-warmup", "1", "--prune-startup", "2"},
           kCpu);
  const Run done = search_run(label, arguments);
  if (done.code != 0) {
    return;
  }
  const Json study = expect_study(label, dir, space, 6, {false, h5});
  const Json& trials = study.at("trials");
  if (trials.size() != 6) {
    return;
  }

  // ---- the draws and the stops, from the study's own record
  expect_drawn(label, space, trials, seed, 100);
  for (std::size_t i = 0; i < order.size(); ++i) {
    check(trials[i].at("params").at("lr") == (order[i][0] == 0.0 ? learns : still),
          std::format("{}: trial {} has the rate the test planned", label, i));
  }
  const auto best_by = [](const Json& trial, std::size_t epochs) {
    const auto scores = trial.at("scores").get<std::vector<double>>();
    return *std::max_element(
        scores.begin(), scores.begin() + static_cast<std::ptrdiff_t>(std::min(epochs, scores.size())));
  };
  // The first two trials are never stopped: they show both rates in full.
  bool differ = false;
  for (std::size_t upto = 2; upto < static_cast<std::size_t>(epochs_each); ++upto) {
    differ = differ || best_by(trials[0], upto) != best_by(trials[1], upto);
  }
  check(differ, label + ": the two rates score differently at some epoch past the first and "
                        "before the last, so the rule has a trial to stop");
  const int stopped = expect_stops(label, trials, epochs_each, 1, 2);
  check(stopped >= 1, label + ": at least one trial was stopped");
  check(trials[0].at("state") == "complete" && trials[1].at("state") == "complete",
        label + ": the first two trials run to their end, whatever they score");
  for (const Json& trial : trials) {
    check(trial.at("epochs").get<int>() >= 2,
          std::format("{}: trial {} was given its warm-up epoch and one more", label,
                      trial.at("number").dump()));
  }
  check(study.at("options").at("epochs") == trained.at("epochs") &&
            study.at("options").at("target_recall") == trained.at("target_recall") &&
            study.at("options").at("seed") == trained.at("seed") &&
            study.at("options").at("arch") == "tiny",
        label + ": the shared options are the config file's");

  // ---- a trial at the case's rate is the case's run again
  const std::vector<std::string> case_points = operating_points(case_run);
  for (const Json& trial : trials) {
    if (trial.at("params").at("lr") != learns) {
      continue;
    }
    const int number = trial.at("number").get<int>();
    const std::string who = std::format("{}: trial {}", label, number);
    const std::vector<std::string> points = operating_points(dir / trial_name(number));
    for (std::size_t e = 0; e < points.size(); ++e) {
      const std::string was = e < case_points.size() ? case_points[e] : "no such epoch";
      check(points[e] == was, std::format("{}: epoch {} has {}; in {} it had {}", who, e,
                                          points[e], about_case, was));
    }
    if (trial.at("state") == "complete") {
      check(trial.at("best_epoch") == case_result.at("best_epoch") &&
                trial.at("target_met") == case_result.at("target_met") &&
                about(trial.at("recall").get<double>(), case_result.at("recall").get<double>(),
                      1e-9) &&
                about(trial.at("specificity").get<double>(),
                      case_result.at("specificity").get<double>(), 1e-9),
            std::format("{} ends as {} did: best epoch {}, recall {}, specificity {}", who,
                        about_case, case_result.at("best_epoch").dump(),
                        case_result.at("recall").dump(), case_result.at("specificity").dump()));
    }
  }

  // ---- the search finds the rate that learns
  const std::optional<int> best = best_trial_of(trials);
  check(best && trials[static_cast<std::size_t>(*best)].at("params").at("lr") == learns &&
            trials[static_cast<std::size_t>(*best)].at("target_met") == true,
        label + ": the best trial has the rate that learns, and met the recall target");
  // It was not the first trial, so an earlier best gave up its weights.
  check(best && *best > 0, label + ": the best trial came after another had been the best");

  // ---- what the person is told
  const std::vector<std::string> lines = split_lines(done.out);
  check(!lines.empty() &&
            lines[0] == std::format("search: 6 trials over 1 option, in {}", to_utf8(dir)),
        label + ": the first line: " + (lines.empty() ? "" : lines[0]));
  check(contains(done.out, std::format("\n  lr  {} | {}\n", learns.dump(), still.dump())),
        label + ": the space is listed");
  check(contains(done.out, "the first 100 trials are drawn at random") &&
            contains(done.out, "a trial is stopped when, past its first 1 epoch, its best score is "
                               "below the median of 2 or more earlier trials at the same epoch"),
        label + ": how the trials are drawn and stopped is said");
  int epochs_total = 0;
  int complete = 0;
  for (const Json& trial : trials) {
    const int number = trial.at("number").get<int>();
    const int epochs = trial.at("epochs").get<int>();
    epochs_total += epochs;
    check(contains(done.out, std::format("\ntrial {:03d}: lr {}\n", number,
                                         order[static_cast<std::size_t>(number)][0] == 0.0
                                             ? learns.dump()
                                             : still.dump())),
          std::format("{}: trial {} is announced with its point", label, number));
    if (trial.at("state") == "pruned") {
      check(contains(done.out,
                     std::format("\ntrial {:03d}: stopped after epoch {}, behind the earlier "
                                 "trials - score ",
                                 number, epochs - 1)),
            std::format("{}: trial {} is said to have been stopped", label, number));
    } else {
      ++complete;
      check(contains(done.out, std::format("\ntrial {:03d}: score ", number)) &&
                contains(done.out, std::format("best epoch {} of {}, ",
                                               trial.at("best_epoch").get<int>(), epochs)),
            std::format("{}: trial {} is summed up", label, number));
    }
  }
  check(epoch_lines(done.out, "  ") == static_cast<std::size_t>(epochs_total),
        label + ": every epoch of every trial is shown, set in");
  check(contains(done.out, std::format("\nsearch done: 6 trials - {} ran to their end, {} stopped "
                                       "early, 0 failed\n",
                                       complete, 6 - complete)),
        label + ": the count at the end");
  if (best) {
    const std::string name = trial_name(*best);
    check(contains(done.out, std::format("\nbest: trial {:03d}, score ", *best)) &&
              contains(done.out, "\n  lr " + learns.dump() + "\n") &&
              contains(done.out, "\n  its checkpoint: " + to_utf8(dir / name / "best_e")) &&
              contains(repeat_command(dir, *best), "\"") &&
              contains(done.out, "\n  to train it again: " + repeat_command(dir, *best) + "\n"),
          label + ": the best trial, its weights and the command that trains it again: " +
              tail(done.out, 500));
  }
  check(names_in(dir) ==
            std::vector<std::string>{"best_trial.json", "study.json", "trial_000", "trial_000.log",
                                     "trial_001", "trial_001.log", "trial_002", "trial_002.log",
                                     "trial_003", "trial_003.log", "trial_004", "trial_004.log",
                                     "trial_005", "trial_005.log", "trials.csv"},
        label + ": the study folder holds " + join(names_in(dir), " "));

  remove_if_clean(out, before);
}

// ======================================================================================
// stops
// ======================================================================================

void check_stops(const Paths& paths) {
  const std::size_t before = problems.size();
  const std::string label = "stops";
  const fs::path out = paths.dir("stops");
  fs::create_directories(out);
  const std::string h5 = paths.file("u8_no_test_split.h5");

  // With a threshold floor of 0.99 an untrained network accepts nothing: its
  // recall is 0 and it scores -1. Without the floor it accepts everything,
  // and its recall is the share of each class it happens to call by its name
  // - above 0, as it calls every sample some class. A learning rate too small
  // to move a weight keeps both there, so "low" is ahead of "high" at every
  // epoch; and as every trial starts from the same weights and sees the data
  // in the same order, the trials of a floor score alike, epoch by epoch. The
  // weight decay changes nothing; it is there for the sampler to draw.
  const fs::path space_file = out / "space.json";
  write_text(space_file, R"({
    "min_threshold": {"type": "categorical", "choices": [0, 0.99]},
    "weight_decay": {"type": "float", "low": 1e-6, "high": 1e-2, "log": true}
  })");
  const train::Space space = train::parse_space(read_text(space_file));
  const auto seed_for = [&space](const std::vector<double>& floors) {
    return seed_where(space, floors.size(), [&floors](std::size_t trial, const train::Point& p) {
      return p[0] == floors[trial];
    });
  };
  constexpr double kLow = 0.0;   // the choice 0
  constexpr double kHigh = 1.0;  // the choice 0.99
  const std::vector<std::string> shared = with({"--lr", "1e-30", "--batch-size", "32"}, kTiny);

  // ---- six trials: high, low, low, high, high, high
  {
    const fs::path dir = out / "six";
    // The fourth and the fifth will be stopped. What the study then holds is
    // known beforehand - the points are the draws at random, the order of
    // the scores follows from the floors - and so is the seventh trial's
    // point, drawn from all six or from the four that ran to their end. The
    // seed is one for which the two differ, so that the study shows which it
    // was. The sampler goes by which trials score best, not by how much, so
    // 0 stands in for the low floor's score here: like it, above -1.
    const std::vector<double> floors{kHigh, kLow, kLow, kHigh, kHigh, kHigh};
    const auto foreseen = [&](std::uint64_t seed, bool ended_only) {
      std::vector<train::Observation> history;
      for (std::size_t i = 0; i < floors.size(); ++i) {
        if (!ended_only || (i != 3 && i != 4)) {
          history.push_back({train::suggest(space, {}, seed, static_cast<int>(i), {1000, 24}),
                             floors[i] == kLow ? 0.0 : -1.0});
        }
      }
      return history;
    };
    std::uint64_t seed = seed_for(floors);
    while (train::suggest(space, foreseen(seed, false), seed, 6, {2, 24}) ==
           train::suggest(space, foreseen(seed, true), seed, 6, {2, 24})) {
      const std::uint64_t after = seed + 1;
      seed = seed_where(
          space, floors.size(),
          [&floors](std::size_t trial, const train::Point& p) { return p[0] == floors[trial]; },
          after);
    }
    const auto arguments = [&](int trials, int startup) {
      return with({h5, "--out-dir", to_utf8(dir), "--space", to_utf8(space_file), "--trials",
                   std::to_string(trials), "--search-seed", std::to_string(seed),
                   "--startup-trials", std::to_string(startup), "--prune-warmup", "1",
                   "--prune-startup", "2", "--epochs", "3"},
                  shared);
    };
    const Run done = search_run(label, arguments(6, 100));
    if (done.code != 0) {
      return;
    }
    const Json study = expect_study(label, dir, space, 6, {false, h5});
    const Json& trials = study.at("trials");
    if (trials.size() != 6) {
      return;
    }
    expect_drawn(label, space, trials, seed, 100);
    // What each trial must have come to. The first three run to their end:
    // too few before them, or not behind. The fourth and fifth are behind the
    // median of the ones before as soon as the warm-up epoch is over. The
    // sixth is not: with the two stopped trials counted, the median at its
    // second epoch is the score it has - and at its third, which only the
    // first three reached, there is nothing left to give up.
    struct Outcome {
      const char* state;
      int epochs;
    };
    const std::vector<Outcome> outcomes{{"complete", 3}, {"complete", 3}, {"complete", 3},
                                        {"pruned", 2},   {"pruned", 2},   {"complete", 3}};
    // The low floor's score: that of its first trial, which the others match.
    const Json low = trials[1].at("value");
    check(low.is_number() && low.get<double>() > -1.0,
          std::format("{}: without the floor the network recalls something: {}", label,
                      low.dump()));
    for (std::size_t i = 0; i < outcomes.size(); ++i) {
      const Json value = floors[i] == kLow ? low : Json(-1.0);
      check(trials[i].at("state") == outcomes[i].state &&
                trials[i].at("epochs") == outcomes[i].epochs && trials[i].at("value") == value,
            std::format("{}: trial {} is {} after {} epochs with {}, expected {} after {} with {}",
                        label, i, trials[i].at("state").dump(), trials[i].at("epochs").dump(),
                        trials[i].at("value").dump(), outcomes[i].state, outcomes[i].epochs,
                        value.dump()));
    }
    check(expect_stops(label, trials, 3, 1, 2) == 2, label + ": two trials were stopped");
    check(best_trial_of(trials) == 1, label + ": the best trial is the first of the low floor");
    check(contains(done.out, "\ntrial 003: stopped after epoch 1, behind the earlier trials - "
                             "score -1.0000 (recall 0.0000, below the target), "),
          label + ": a stopped trial is summed up: " + tail(done.out));

    // ---- two more, drawn from all six - the stopped ones too
    const Run more = search_run(label + " (two more)", arguments(8, 2));
    if (more.code != 0) {
      return;
    }
    const Json longer = expect_study(label + " (two more)", dir, space, 8, {false, h5});
    if (longer.at("trials").size() != 8) {
      return;
    }
    for (std::size_t i = 0; i < 6; ++i) {
      check(longer.at("trials")[i] == trials[i],
            std::format("{}: trial {} is untouched by the two after it", label, i));
    }
    expect_drawn(label + " (two more)", space, longer.at("trials"), seed, 2, 6);
    // The same draws from the trials that ran to their end alone would be
    // others: the stopped trials are part of what the sampler sees.
    std::vector<train::Observation> ended;
    for (std::size_t i = 0; i < 6; ++i) {
      if (trials[i].at("state") == "complete") {
        ended.push_back({point_of(space, trials[i].at("params")),
                         trials[i].at("value").get<double>()});
      }
    }
    check(params_of(space, train::suggest(space, ended, seed, 6, {2, 24})) !=
              longer.at("trials")[6].at("params"),
          label + ": the seventh trial is not what the complete trials alone would give");
    check(ended.size() == 4, label + ": four of the six ran to their end");
    expect_stops(label + " (two more)", longer.at("trials"), 3, 1, 2);
  }

  // ---- two trials, low then high: the second is stopped after its first
  //      epoch, and with --no-prune it is not
  {
    const std::uint64_t seed = seed_for({kLow, kHigh});
    const auto arguments = [&](const fs::path& dir, int trials = 2) {
      return with({h5, "--out-dir", to_utf8(dir), "--space", to_utf8(space_file), "--trials",
                   std::to_string(trials), "--search-seed", std::to_string(seed),
                   "--startup-trials", "100", "--prune-warmup", "0", "--prune-startup", "1",
                   "--epochs", "2"},
                  shared);
    };
    const fs::path stopped_dir = out / "pair";
    const Run stopped = search_run(label + " (a pair)", arguments(stopped_dir));
    if (stopped.code == 0) {
      const Json study = expect_study(label + " (a pair)", stopped_dir, space, 2, {false, h5});
      check(study.at("trials")[1].at("state") == "pruned" &&
                study.at("trials")[1].at("epochs") == 1 &&
                study.at("trials")[0].at("state") == "complete",
            label + ": with no warm-up and one trial before it, the second trial is stopped "
                    "after one epoch");
      check(expect_stops(label + " (a pair)", study.at("trials"), 2, 0, 1) == 1,
            label + ": the pair's stop is the rule's");
      check(contains(stopped.out, "past its first 0 epochs, its best score is below the median "
                                  "of 1 or more earlier trials"),
            label + ": the rule is said with its two numbers");
    }
    const fs::path free_dir = out / "pair_no_prune";
    const Run free = search_run(label + " (a pair, --no-prune)",
                                with(arguments(free_dir), {"--no-prune"}));
    if (free.code == 0) {
      const Json study =
          expect_study(label + " (a pair, --no-prune)", free_dir, space, 2, {false, h5});
      for (const Json& trial : study.at("trials")) {
        check(trial.at("state") == "complete" && trial.at("epochs") == 2,
              label + ": with --no-prune both trials run to their end");
      }
      check(contains(free.out, "\n  no trial is stopped early (--no-prune)\n") &&
                !contains(free.out, "behind the earlier trials"),
            label + ": --no-prune is said, and no trial is said to be behind");
    }
    // The pair in two goes: the second trial is set against the first one's
    // scores as the study file holds them.
    const fs::path goes_dir = out / "pair_in_two_goes";
    const Run first_go = search_run(label + " (a pair, the first go)", arguments(goes_dir, 1));
    const Run second_go = search_run(label + " (a pair, the second go)", arguments(goes_dir, 2));
    if (first_go.code == 0 && second_go.code == 0) {
      const Json study =
          expect_study(label + " (a pair in two goes)", goes_dir, space, 2, {false, h5});
      const Json& trials = study.at("trials");
      check(trials.size() == 2 && trials[0].at("state") == "complete" &&
                trials[0].at("epochs") == 2 && trials[1].at("state") == "pruned" &&
                trials[1].at("epochs") == 1,
            label + ": a trial of a study carried on is set against the trials before it: the "
                    "second of the pair is stopped after one epoch");
      check(trials.size() == 2 &&
                expect_stops(label + " (a pair in two goes)", trials, 2, 0, 1) == 1,
            label + ": the stop in the second go is the rule's");
    }
  }

  remove_if_clean(out, before);
}

// ======================================================================================
// carried
// ======================================================================================

void check_carried(const Paths& paths) {
  const std::size_t before = problems.size();
  const std::string label = "carried";
  const fs::path out = paths.dir("carried");
  fs::create_directories(out);
  const fs::path dir = out / "study";
  const std::string h5 = paths.file("u8_no_test_split.h5");

  const fs::path space_file = out / "space.json";
  write_text(space_file, R"({
    "lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": true},
    "batch-size": {"type": "int", "low": 16, "high": 48, "step": 16},
    "optimizer": {"type": "categorical", "choices": ["adamw", "sgd"]},
    "recall_first": {"type": "categorical", "choices": [null, 1, 2]},
    "focal_gamma": {"type": "float", "low": 0.5, "high": 3.0, "step": 0.5}
  })");
  const train::Space space = train::parse_space(read_text(space_file));
  constexpr std::uint64_t kSeed = 7;
  const auto arguments = [&](int trials) {
    return with({h5, "--out-dir", to_utf8(dir), "--space", to_utf8(space_file), "--trials",
                 std::to_string(trials), "--search-seed", std::to_string(kSeed),
                 "--startup-trials", "2", "--no-prune", "--keep-checkpoints", "--epochs", "1"},
                kTiny);
  };

  // ---- four trials
  const Run first_run = search_run(label + " (first go)", arguments(4));
  if (first_run.code != 0) {
    return;
  }
  check(contains(first_run.out, "\n  no trial is stopped early (--no-prune)\n") &&
            !contains(first_run.out, "carrying on"),
        label + ": a new study says how it runs");
  check(contains(first_run.out, "\n  batch_size    16 .. 48, whole numbers in steps of 16\n") &&
            contains(first_run.out, "\n  recall_first  unset | 1 | 2\n"),
        label + ": the space is listed in columns");
  const Json first = expect_study(label + " (first go)", dir, space, 4, {true, h5});

  // ---- carried on to seven
  const Run second_run = search_run(label + " (second go)", arguments(7));
  if (second_run.code != 0) {
    return;
  }
  check(contains(second_run.out, "\n  carrying on a study of 4 trials\n"),
        label + ": a study carried on says so");
  check(!contains(second_run.out, "\ntrial 003:") && contains(second_run.out, "\ntrial 004:") &&
            contains(second_run.out, "\ntrial 006:"),
        label + ": only the new trials run");
  const Json second = expect_study(label + " (second go)", dir, space, 7, {true, h5});
  const Json& trials = second.at("trials");
  if (trials.size() != 7 || first.at("trials").size() != 4) {
    return;
  }
  for (std::size_t i = 0; i < 4; ++i) {
    check(trials[i] == first.at("trials")[i],
          std::format("{}: trial {} of the first go is untouched by the second", label, i));
  }
  // In one go or in two, the draws are the sampler's for the trials before.
  expect_drawn(label, space, trials, kSeed, 2);
  // And from the third trial on they follow the scores: they are not the
  // draws at random.
  bool led = false;
  for (std::size_t i = 2; i < trials.size(); ++i) {
    led = led || params_of(space, train::suggest(space, {}, kSeed, static_cast<int>(i), {1000, 24})) !=
                     trials[i].at("params");
  }
  check(led, label + ": after --startup-trials the draws follow the earlier trials");
  for (const Json& trial : trials) {
    const Json& params = trial.at("params");
    const double batch = params.at("batch_size").get<double>();
    const double gamma = params.at("focal_gamma").get<double>();
    const double lr = params.at("lr").get<double>();
    check((batch == 16 || batch == 32 || batch == 48) && params.at("batch_size").is_number_integer(),
          label + ": the batch size is on its steps, and a whole number: " +
              params.at("batch_size").dump());
    check(gamma >= 0.5 && gamma <= 3.0 && std::fmod(gamma, 0.5) == 0.0,
          label + ": focal_gamma is on its steps: " + params.at("focal_gamma").dump());
    check(lr >= 1e-4 && lr <= 1e-2, label + ": lr is in its range");
    check(trial.at("state") == "complete" && trial.at("epochs") == 1,
          label + ": with --no-prune every trial runs to its end");
  }

  // ---- the command it names trains the best trial again
  const Json named = read_json(dir / "best_trial.json");
  const std::string best_name = named.at("run_dir").get<std::string>();
  const fs::path again_dir = dir / (best_name + "_again");
  const Run again = run_cli({"train", "--config", to_utf8(dir / best_name / "config.json"),
                             "--out-dir", to_utf8(again_dir)});
  check(again.code == 0, label + ": the command that trains the best trial again runs: " +
                             tail(again.err));
  if (again.code == 0) {
    check(metrics_without_time(again_dir) == metrics_without_time(dir / best_name),
          label + ": trained again, the best trial gives the numbers it gave");
    const Json config = read_json(again_dir / "config.json");
    check(config.at("out_dir") == to_utf8(again_dir) &&
              config.at("lr") == named.at("params").at("lr"),
          label + ": trained again in the folder named, with the trial's options");
  }

  // ---- nothing to run: the study is left as it is
  const std::string settled = read_text(dir / "study.json");
  const Run fewer = search_run(label + " (fewer trials than it holds)", arguments(5));
  check(read_text(dir / "study.json") == settled && !contains(fewer.out, "\ntrial 0") &&
            contains(fewer.out, "\nsearch done: 7 trials - 7 ran to their end, 0 stopped early, 0 "
                                "failed\n") &&
            contains(fewer.out, "\n  carrying on a study of 7 trials\n"),
        label + ": asked for fewer trials than the study holds, nothing runs");
  check(!contains(fewer.out, "note: "), label + ": the same options draw no note");
  // Other options than the earlier trials ran with are pointed out.
  const Run noted =
      search_run(label + " (other options)", with_option(arguments(7), "--epochs", "2"));
  check(contains(noted.out, "\n  note: the earlier trials ran with other options, so the new "
                            "trials are not measured as they were - epochs (was 1, now 2)\n"),
        label + ": other options than the earlier trials' are pointed out: " + tail(noted.out));
  check(read_text(dir / "study.json") == settled, label + ": and the study is left as it is");

  // ---- a trial the search was stopped in is run again, at its point
  // It is given a point the sampler would not draw for it, to show that the
  // point in the file is the one run.
  Json interrupted = Json::parse(settled);
  Json& running = interrupted.at("trials")[6];
  running["state"] = "running";
  running["scores"] = Json::array();
  running["value"] = nullptr;
  running["epochs"] = 0;
  running["params"]["lr"] = 0.00123;
  running["params"]["batch_size"] = running["params"]["batch_size"] == 48 ? 16 : 48;
  running["params"]["optimizer"] = running["params"]["optimizer"] == "sgd" ? "adamw" : "sgd";
  const Json given = running["params"];
  check(given != Json::parse(settled).at("trials")[6].at("params"),
        label + ": the point given to the stopped trial is not the one it drew");
  write_text(dir / "study.json", interrupted.dump(2) + "\n");
  write_text(dir / "trial_006" / "left_behind.txt", "what a run that was stopped left");
  const Run resumed = search_run(label + " (stopped in a trial)", arguments(7));
  check(contains(resumed.out, "\n  carrying on a study of 6 trials; the trial it was stopped in "
                              "is run again\n") &&
            contains(resumed.out, "\ntrial 006:") && !contains(resumed.out, "\ntrial 005:"),
        label + ": the trial the search was stopped in is run again, and no other");
  const Json third = expect_study(label + " (stopped in a trial)", dir, space, 7, {true, h5});
  if (third.at("trials").size() == 7) {
    const Json& rerun = third.at("trials")[6];
    check(rerun.at("params") == given && rerun.at("state") == "complete" &&
              rerun.at("epochs") == 1,
          label + ": run again, the trial has the point the study file held for it: " +
              rerun.at("params").dump() + " / " + given.dump());
    for (std::size_t i = 0; i < 6; ++i) {
      check(third.at("trials")[i] == trials[i],
            std::format("{}: trial {} is untouched by the trial run again", label, i));
    }
  }
  check(!fs::exists(dir / "trial_006" / "left_behind.txt"),
        label + ": what the stopped trial left is cleared away");
  // A study stopped in a trial it is not asked to finish keeps it for later.
  write_text(dir / "study.json", interrupted.dump(2) + "\n");
  const Run later = search_run(label + " (stopped in a trial, fewer asked)", arguments(6));
  check(read_text(dir / "study.json") == interrupted.dump(2) + "\n" &&
            contains(later.out, "\n  carrying on a study of 6 trials\n") &&
            contains(later.out, "\nsearch done: 6 trials - "),
        label + ": a trial it was stopped in stays in the study when it is not asked for");
  write_text(dir / "study.json", third.dump(2) + "\n");

  // ---- a study over another space is refused, and left alone
  const std::string kept = read_text(dir / "study.json");
  const auto refused = [&](const std::string& what, const std::vector<std::string>& more,
                           const std::string& message) {
    const Run run = run_cli(with({"search"}, with(arguments(8), more)));
    expect_refusal(label + ": " + what, run, message);
    ++checks;
    check(read_text(dir / "study.json") == kept, label + ": " + what + " leaves the study alone");
  };
  refused("an option of the space pinned", {"--lr", "0.001"},
          "holds a study over another search space: carry it on with the --space and the pinned "
          "options it was started with, or give another --out-dir");
  const fs::path other_space = out / "other_space.json";
  write_text(other_space, R"({"lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": true}})");
  {
    const Run run = run_cli(
        with({"search"}, with_option(arguments(8), "--space", to_utf8(other_space))));
    expect_refusal(label + ": another space file", run, "holds a study over another search space");
    ++checks;
    check(read_text(dir / "study.json") == kept, label + ": another space leaves the study alone");
  }

  // ---- a study file this program did not write
  const auto tampered = [&](const std::string& what, const std::string& text,
                            const std::string& message) {
    const fs::path copy = out / "tampered";
    std::error_code error;
    fs::remove_all(copy, error);
    fs::create_directories(copy);
    write_text(copy / "study.json", text);
    const Run run =
        run_cli(with({"search"}, with_option(arguments(8), "--out-dir", to_utf8(copy))));
    expect_refusal(label + ": " + what, run, message);
    ++checks;
    check(contains(run.err, to_utf8(copy / "study.json")), label + ": " + what + " names the file");
    check(read_text(copy / "study.json") == text && names_in(copy).size() == 1,
          label + ": " + what + " leaves the folder as it was");
  };
  const Json good = Json::parse(kept);
  tampered("a study file that is no JSON", "{\"mic_study\": 1,", "not a study this program wrote");
  {
    Json changed = good;
    changed["mic_study"] = 2;
    tampered("a study file of another version", changed.dump(), "(version 1 expected)");
    changed = good;
    changed.erase("trials");
    tampered("a study file without trials", changed.dump(), "(version 1 expected)");
    changed = good;
    changed["trials"][0].erase("params");
    tampered("a trial without parameters", changed.dump(), "a trial without its parameters");
    changed = good;
    changed["trials"][1]["params"]["optimizer"] = "adam";
    tampered("a trial with a choice the space has not", changed.dump(),
             "trial 1 has a value for optimizer that is not one of its choices");
    changed = good;
    changed["trials"][2]["params"].erase("lr");
    tampered("a trial without one of the options", changed.dump(), "trial 2 has no value for lr");
    changed = good;
    changed["trials"][2]["params"]["lr"] = "fast";
    tampered("a trial with text for a number", changed.dump(), "trial 2 has no number for lr");
  }

  remove_if_clean(out, before);
}

// ======================================================================================
// options
// ======================================================================================

void check_options(const Paths& paths) {
  const std::size_t before = problems.size();
  const std::string label = "options";
  const fs::path out = paths.dir("options");
  fs::create_directories(out);
  const fs::path dir = out / "study";
  const std::string h5 = paths.file("u8_no_test_split.h5");

  const fs::path space_file = out / "space.json";
  write_text(space_file, R"({
    "lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": true},
    "focal_gamma": {"type": "float", "low": 1.0, "high": 3.0},
    "recall_first": {"type": "categorical", "choices": [null]},
    "--weight-decay": {"type": "float", "low": 0.001, "high": 0.01}
  })");
  // The dataset comes from the config file, as do options the space also
  // sets and one nothing else sets.
  Json config = {{"h5", h5},           {"epochs", 1},          {"focal_gamma", 9.0},
                 {"recall_first", 2},  {"momentum", 0.5},      {"lr", 0.5},
                 {"arch", "tiny"},     {"input_size", 32},     {"no_pretrained", true},
                 {"target_recall", 0.8}, {"recall_agg", "macro"}, {"device", "cpu"},
                 {"threads", 2},       {"no_progress", true}};
  const fs::path config_file = out / "config.json";
  write_text(config_file, config.dump(2));

  const Run done =
      search_run(label, {"--config", to_utf8(config_file), "--space", to_utf8(space_file), "--lr",
                         "0.002", "--trials", "2", "--no-prune", "--out-dir", to_utf8(dir)});
  if (done.code != 0) {
    return;
  }
  check(contains(done.out, "search: 2 trials over 3 options, in ") &&
            contains(done.out, "\n  given on the command line, so not searched: lr\n"),
        label + ": an option of the space given on the command line leaves it: " + tail(done.out));
  // The space as searched: without the pinned option.
  train::Space searched = train::parse_space(read_text(space_file));
  searched.erase(std::remove_if(searched.begin(), searched.end(),
                                [](const train::Dimension& d) { return d.key == "lr"; }),
                 searched.end());
  const Json study = expect_study(label, dir, searched, 2, {false, h5});
  expect_drawn(label, searched, study.at("trials"), 0, 10);
  for (std::size_t i = 0; i < study.at("trials").size(); ++i) {
    const Json& params = study.at("trials")[i].at("params");
    const Json ran = read_json(dir / trial_name(static_cast<int>(i)) / "config.json");
    const std::string who = std::format("{}: trial {}", label, i);
    check(!params.contains("lr") && ran.at("lr") == 0.002,
          who + ": the command line's rate beats the space's and the config file's");
    check(ran.at("focal_gamma") == params.at("focal_gamma") &&
              ran.at("focal_gamma").get<double>() >= 1.0 &&
              ran.at("focal_gamma").get<double>() <= 3.0,
          who + ": the space's focal_gamma beats the config file's");
    check(params.at("recall_first").is_null() && ran.at("recall_first").is_null() &&
              ran.at("ramp_epochs") == 0,
          who + ": an option drawn as unset stays unset, whatever the config file says: " +
              ran.at("recall_first").dump());
    check(ran.at("momentum") == 0.5 && ran.at("epochs") == 1 && ran.at("h5") == h5,
          who + ": what only the config file sets is taken from it");
    check(ran.at("weight_decay") == params.at("weight_decay"), who + ": the drawn weight decay");
  }
  check(study.at("options").at("lr") == 0.002 && study.at("options").at("momentum") == 0.5,
        label + ": the pinned option is one of the options the trials share");
  const auto table = read_csv(dir / "trials.csv");
  check(table.size() == 3 && table[1].at(column_of(table[0], "recall_first")) == "unset",
        label + ": an option left unset reads 'unset' in trials.csv");

  remove_if_clean(out, before);
}

// ======================================================================================
// failures
// ======================================================================================

void check_failures(const Paths& paths) {
  const std::size_t before = problems.size();
  const std::string label = "failures";
  const fs::path out = paths.dir("failures");
  fs::create_directories(out);
  const std::string h5 = paths.file("u8_no_test_split.h5");

  // --rescue needs --smart: of the four points of this space one is refused,
  // and it is not one of the corners tried before the search.
  const fs::path space_file = out / "space.json";
  write_text(space_file, R"({
    "rescue": {"type": "categorical", "choices": [false, true]},
    "smart": {"type": "categorical", "choices": [null, 1]}
  })");
  const train::Space space = train::parse_space(read_text(space_file));
  const train::Point refused{1.0, 0.0};  // rescue without smart
  const train::Point plain{0.0, 0.0};
  const std::string why = "--rescue needs --smart: classes are rescued at the low points of its "
                          "cycles";
  const auto arguments = [&](const fs::path& dir, std::uint64_t seed, int trials) {
    return with({h5, "--out-dir", to_utf8(dir), "--space", to_utf8(space_file), "--trials",
                 std::to_string(trials), "--search-seed", std::to_string(seed),
                 "--startup-trials", "100", "--epochs", "1"},
                kTiny);
  };

  // ---- a search goes on past trials that fail
  {
    const fs::path dir = out / "some";
    const std::uint64_t seed =
        seed_drawing(space, {refused, refused, refused, plain, refused, refused});
    const Run done = search_run(label + " (some)", arguments(dir, seed, 6));
    if (done.code == 0) {
      const Json study = expect_study(label + " (some)", dir, space, 6, {false, h5});
      expect_drawn(label + " (some)", space, study.at("trials"), seed, 100);
      std::string states;
      for (const Json& trial : study.at("trials")) {
        states += trial.at("state").get<std::string>() + " ";
        if (trial.at("state") == "failed") {
          check(trial.at("error") == why,
                label + ": a failed trial holds mic train's words: " + trial.at("error").dump());
        }
      }
      check(states == "failed failed failed complete failed failed ",
            label + ": five trials fail, not in a row, and the search ends as asked: " + states);
      check(contains(done.out, "\ntrial 000: failed - " + why + "\n") &&
                contains(done.out, "\nsearch done: 6 trials - 1 ran to their end, 0 stopped "
                                   "early, 5 failed\n") &&
                contains(done.out, "\nbest: trial 003, "),
            label + ": the failures are said and counted: " + tail(done.out));
      check(!fs::exists(dir / "trial_000") && !fs::exists(dir / "trial_000.log"),
            label + ": a trial refused before it starts leaves no folder and no log");
    }
  }

  // ---- five in a row end it
  {
    const fs::path dir = out / "row";
    const std::uint64_t seed = seed_drawing(space, {refused, refused, refused, refused, refused});
    const Run done = run_cli(with({"search"}, arguments(dir, seed, 9)));
    expect_refusal(label + " (five in a row)", done,
                   "5 trials in a row failed, the last with: " + why + " (the study so far is in " +
                       to_utf8(dir) + ")");
    ++checks;
    const Json study = expect_study(label + " (five in a row)", dir, space, 5, {false, h5});
    for (const Json& trial : study.at("trials")) {
      check(trial.at("state") == "failed", label + ": each of the five is recorded as failed");
    }
    check(names_in(dir) == std::vector<std::string>{"study.json", "trials.csv"},
          label + ": a study without a trial that ran holds its record and nothing else: " +
              join(names_in(dir), " "));
    check(lines_starting(done.out, "trial 00") == 10 && !contains(done.out, "search done"),
          label + ": five trials are announced and five reported, then the search ends");
  }

  remove_if_clean(out, before);
}

// ======================================================================================
// refusals
// ======================================================================================

void check_refusals(const Paths& paths) {
  const std::size_t before = problems.size();
  const std::string label = "refusals";
  const fs::path out = paths.dir("refusals");
  fs::create_directories(out);
  const fs::path dir = out / "never";
  const std::string h5 = paths.file("u8_no_test_split.h5");
  const std::vector<std::string> base =
      with({h5, "--out-dir", to_utf8(dir), "--epochs", "1"}, kTiny);
  int spaces = 0;
  const auto space_with = [&](const std::string& text) {
    const fs::path file = out / std::format("space_{}.json", spaces++);
    write_text(file, text);
    return to_utf8(file);
  };
  // Refused with the message, and without a folder.
  const auto refused = [&](const std::string& what, const std::vector<std::string>& arguments,
                           const std::string& message) {
    const Run done = run_cli(with({"search"}, arguments));
    expect_refusal(label + ": " + what, done, message);
    ++checks;
    check(!fs::exists(dir), label + ": " + what + " leaves no folder");
    std::error_code error;
    fs::remove_all(dir, error);
  };
  const auto with_space = [&](const std::string& text) {
    return with(base, {"--trials", "3", "--space", space_with(text)});
  };

  // ---- the search's own options
  refused("--trials 0", with(base, {"--trials", "0"}), "--trials: a search needs at least one "
                                                        "trial");
  refused("--startup-trials 0", with(base, {"--trials", "3", "--startup-trials", "0"}),
          "--startup-trials: must be at least 1");
  refused("--prune-warmup -1", with(base, {"--trials", "3", "--prune-warmup", "-1"}),
          "--prune-warmup: must be 0 or more epochs");
  refused("--prune-startup 0", with(base, {"--trials", "3", "--prune-startup", "0"}),
          "--prune-startup: must be at least 1");
  refused("--resume", with(base, {"--trials", "3", "--resume", to_utf8(out / "x.ckpt.h5")}),
          "--resume: a search is carried on by giving its --out-dir again, not by resuming a run");
  {
    const Run done = run_cli(with({"search"}, base));
    check(done.code != 0 && contains(done.err + done.out, "--trials is required") &&
              !fs::exists(dir),
          label + ": --trials must be given");
  }

  // ---- the dataset and the config file
  refused("no dataset", {"--trials", "3", "--out-dir", to_utf8(dir)},
          "the dataset .h5 file is required: give it on the command line, or as \"h5\" in "
          "--config");
  {
    std::vector<std::string> missing = with(base, {"--trials", "3"});
    missing[0] = paths.file("no_such_file.h5");
    refused("a dataset that is not there", missing, "no_such_file.h5");
    const fs::path config = out / "bad_config.json";
    write_text(config, R"({"learning_rate": 0.1})");
    refused("a config file with an unknown option",
            with(base, {"--trials", "3", "--config", to_utf8(config)}),
            "--config: unknown option 'learning_rate'");
  }

  // ---- the space
  refused("a space file that is not there",
          with(base, {"--trials", "3", "--space", to_utf8(out / "no_space.json")}),
          "--space: cannot read ");
  refused("a space file that is no JSON", with_space("{"), "--space: not valid JSON");
  refused("an option mic train has not",
          with_space(R"({"learning_rate": {"type": "float", "low": 0.1, "high": 1}})"),
          "--space: 'learning_rate' is not an option of mic train");
  for (const char* key : {"h5", "out_dir", "out-dir", "resume", "config", "dry_run"}) {
    refused(std::string("the option ") + key + " in the space",
            with_space(std::format(R"({{"{}": {{"type": "categorical", "choices": ["a", "b"]}}}})",
                                   key)),
            "cannot be searched: it says where a run reads or writes, not how it trains");
  }
  refused("a number with a fraction for an option that counts",
          with_space(R"({"epochs": {"type": "float", "low": 1, "high": 3}})"),
          "--space: 'epochs' is a whole number: give it the type \"int\"");
  refused("the same for an option that may be unset",
          with_space(R"({"recall_first": {"type": "float", "low": 1, "high": 3}})"),
          "--space: 'recall_first' is a whole number: give it the type \"int\"");
  refused("every option of the space given on the command line",
          with(base, {"--trials", "3", "--lr", "0.001", "--weight-decay", "0.01", "--optimizer",
                      "sgd", "--focal-gamma", "2", "--hn-alpha-end", "0.5", "--recall-first",
                      "2"}),
          "nothing to search: every option of the space is given on the command line");

  // ---- a corner of the space mic train refuses: found before any trial
  refused("the high end of a number refused",
          with_space(R"({"momentum": {"type": "float", "low": 0.5, "high": 1.5}})"),
          "the search cannot start: with momentum 1.5, mic train says: --momentum must be in "
          "[0, 1)");
  refused("the low end of a number refused",
          with_space(R"({"focal_gamma": {"type": "float", "low": -1, "high": 2},
                         "lr": {"type": "float", "low": 0.001, "high": 0.01}})"),
          "the search cannot start: with focal_gamma -1, lr 0.001, mic train says: ");
  refused("a choice that is none of the option's - the third of three",
          with_space(R"({"optimizer": {"type": "categorical",
                                       "choices": ["adamw", "sgd", "adam"]}})"),
          "the search cannot start: with optimizer adam, mic train says: --space: 'optimizer' "
          "must be one of adamw, sgd; got 'adam'");
  refused("a value of the wrong kind",
          with_space(R"({"amp": {"type": "categorical", "choices": [false, "yes"]}})"),
          "the search cannot start: with amp yes, mic train says: --space: 'amp' must be true or "
          "false");
  refused("a corner the options refuse together",
          with_space(R"({"rescue": {"type": "categorical", "choices": [true, false]},
                         "smart": {"type": "categorical", "choices": [null, 1]}})"),
          "the search cannot start: with rescue true, smart unset, mic train says: --rescue needs "
          "--smart");

  // ---- a folder that is not a search's
  {
    const fs::path taken = out / "taken";
    fs::create_directories(taken);
    write_text(taken / "notes.txt", "something of the person's");
    const std::vector<std::string> arguments = with(base, {"--trials", "3"});
    Run done = run_cli(with({"search"}, with_option(arguments, "--out-dir", to_utf8(taken))));
    expect_refusal(label + ": a folder that holds something else", done,
                   "--out-dir: " + to_utf8(taken) + " holds something other than a search: a "
                   "search starts in a new or an empty folder");
    ++checks;
    check(names_in(taken) == std::vector<std::string>{"notes.txt"},
          label + ": a folder that holds something else is left as it was");
    done = run_cli(with(
        {"search"}, with_option(arguments, "--out-dir", to_utf8(taken / "notes.txt"))));
    expect_refusal(label + ": a file for a folder", done, "holds something other than a search");
    ++checks;
  }

  // ---- --dry-run: the same checks, and nothing written
  {
    const Run done = search_run(label + " (--dry-run)", with(base, {"--trials", "3", "--dry-run"}));
    check(contains(done.out, "search: 3 trials over 6 options, in " + to_utf8(dir) + "\n") &&
              trimmed(done.out).ends_with("dry run: the options and the corners of the search "
                                          "space are in order; nothing was trained and nothing "
                                          "written") &&
              !contains(done.out, "trial 000"),
          label + ": --dry-run says what it checked: " + tail(done.out));
    check(!fs::exists(dir), label + ": --dry-run leaves no folder");
    // An empty folder is as good as a new one, and stays empty.
    fs::create_directories(dir);
    const Run empty = search_run(label + " (--dry-run, an empty folder)",
                                 with(base, {"--trials", "3", "--dry-run"}));
    check(empty.code == 0 && names_in(dir).empty(), label + ": --dry-run writes nothing");
    std::error_code error;
    fs::remove_all(dir, error);
    refused("--dry-run with a corner that is refused",
            with(with_space(R"({"momentum": {"type": "float", "low": 0.5, "high": 1.5}})"),
                 {"--dry-run"}),
            "the search cannot start: with momentum 1.5");
    // Without --out-dir the study would go to a folder named by the time.
    std::vector<std::string> unnamed = with({h5, "--epochs", "1"}, kTiny);
    const Run stamped =
        search_run(label + " (--dry-run, no --out-dir)", with(unnamed, {"--trials", "3", "--dry-run"}));
    check(std::regex_search(stamped.out, std::regex(R"(in runs/search_\d{8}_\d{6}\n)")),
          label + ": without --out-dir the study is named by the time: " +
              stamped.out.substr(0, 80));
  }

  // ---- help
  {
    const Run help = run_cli({"search", "--help"});
    check(help.code == 0, label + ": mic search --help exits 0");
    for (const char* option : {"--trials", "--space", "--search-seed", "--startup-trials",
                               "--no-prune", "--prune-warmup", "--prune-startup",
                               "--keep-checkpoints", "--lr", "--target-recall", "--config"}) {
      check(contains(help.out, option), label + ": --help lists " + option);
    }
    const Run top = run_cli({"--help"});
    check(contains(top.out, "search"), label + ": mic --help lists the search command");
  }

  remove_if_clean(out, before);
}

// ======================================================================================

int run(const fs::path& fixtures, const std::string& only) {
  Paths paths;
  paths.fixtures = fs::absolute(fixtures);
  paths.out = paths.fixtures / "search_out";
  std::error_code error;
  fs::remove_all(paths.out, error);
  fs::create_directories(paths.out);

  std::vector<std::string> ran;
  const auto wanted = [&](const std::string& name) {
    if (!only.empty() && !contains(name, only)) {
      return false;
    }
    ran.push_back(name);
    return true;
  };
  const auto guarded = [](const std::string& name, const std::function<void()>& body) {
    try {
      body();
    } catch (const std::exception& problem) {
      fail(std::format("{}: stopped by: {}", name, problem.what()));
    }
  };

  if (wanted("parts")) {
    guarded("space", check_space);
    guarded("values", check_values);
    guarded("random draws", check_random_draws);
    guarded("model draws", check_model_draws);
    guarded("good share", check_good_share);
    guarded("stopping", check_stopping);
  }
  const int part_checks = checks;
  if (wanted("hook")) {
    guarded("hook", [&] { check_hook(paths); });
  }
  if (wanted("study")) {
    guarded("study", [&] { check_study(paths); });
  }
  if (wanted("stops")) {
    guarded("stops", [&] { check_stops(paths); });
  }
  if (wanted("carried")) {
    guarded("carried", [&] { check_carried(paths); });
  }
  if (wanted("options")) {
    guarded("options", [&] { check_options(paths); });
  }
  if (wanted("failures")) {
    guarded("failures", [&] { check_failures(paths); });
  }
  if (wanted("refusals")) {
    guarded("refusals", [&] { check_refusals(paths); });
  }
  if (problems.empty()) {
    fs::remove_all(paths.out, error);
  }

  for (const std::string& problem : problems) {
    std::cout << "FAIL " << problem << '\n';
  }
  if (ran.empty()) {
    std::cout << std::format("FAIL no section is named like '{}'\n", only);
    return 1;
  }
  std::cout << std::format(
      "{} checks of the parts and {} of runs and studies - mic search ran {} times and refused "
      "{}{}, {} failed\n",
      part_checks, checks - part_checks, searches_run, searches_refused,
      only.empty() ? std::string() : " - sections: " + join(ran, ", "), problems.size());
  return problems.empty() ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) {
    std::cerr << "usage: mic_search_test FIXTURE_DIR [SECTION]\n";
    return 2;
  }
  try {
    return run(mic::util::to_path(argv[1]), argc == 3 ? argv[2] : "");
  } catch (const std::exception& error) {
    std::cout << "FAIL stopped by: " << error.what() << '\n';
    return 1;
  }
}
