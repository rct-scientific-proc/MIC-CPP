// `mic train`, from its parts to whole runs.
//
//   mic_train_test DIR [SECTION...]
//
// DIR holds the files mic_make_fixtures writes (tests/kit): the datasets a
// network can learn, with what model_cases.json and train_cases.json say of
// them, and the weights files. With SECTIONs, only the sections whose name
// contains one of them are run ("parts", "base run", "sgd", ...).
//
//   parts   the random numbers, against values worked out from the published
//           definitions of xoshiro256** and splitmix64 (so Windows and Linux
//           draw alike); the miner's record; the epoch draw under an
//           imbalance cap, with and without the miner; the class-balanced
//           draw; the learning-rate schedule, input sizes, class weights and
//           the ranking of epochs; the option table, the config file and the
//           checks on every option.
//   runs    on the CPU, where a run repeats exactly, and of the tiny network
//           (--arch tiny: ResNet-18's shape, an eighth as wide), which learns
//           the small datasets in a few epochs of a fraction of a second; one
//           short run of a ResNet-18 checks what belongs to that network. A
//           run from random weights learns a small dataset - its validation
//           scores rise well above chance - and leaves the files it should. A
//           run cut in two and resumed gives the very numbers, mined list and
//           weights of the run that was not cut - with AdamW, with SGD, with
//           the miner choosing the draw. Planted look-alikes head the list of
//           mined hard negatives. Pretrained weights arrive in the network
//           (also across a band count), are found through MIC_WEIGHTS_DIR and
//           ./weights, and are asked for when missing. Every option of the
//           loss and of the optimizer changes the training loss, in the
//           direction it should. Per-class thresholds, the config file, early
//           stopping, the progress line, and every refusal - none of which
//           leaves a directory. The pressure ramp walks its steps as the
//           log says the target was met. A smart run's log is the log of a
//           controller fed that run's own scores - rates, pressures, events,
//           boosts - and its files are the ones that controller names; a
//           cycle that fails goes back to the milestone's weights with a
//           fresh optimizer, then to the ceiling. Averaged weights, a frozen
//           backbone, classifier re-training, confidence weights and the
//           augmentations each leave what they should, and each survives a
//           run cut in two. With CUDA: mixed precision, its gradient scaler
//           through a resume, the mined list again, and the controller with
//           averaging, augmentations and re-training together.
//
// The runs' outputs go to DIR/train_out, a folder per section, which a
// section that found nothing wrong removes again (a run of the tiny network
// leaves about a megabyte, the ResNet-18 run 180 MB).
#include "cli_support.h"

#include "ckpt/checkpoint.h"
#include "data/snippet_file.h"
#include "kit/kit.h"
#include "kit/net_file.h"
#include "train/controller.h"
#include "train/options.h"
#include "train/run.h"
#include "train/sampler.h"
#include "train/schedule.h"
#include "util/path.h"
#include "util/rng.h"

#include <ATen/Parallel.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <optional>
#include <regex>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace ckpt = mic::ckpt;
namespace data = mic::data;
namespace train = mic::train;
using Json = nlohmann::json;
using mic::util::to_utf8;
using namespace mic::test;

int checks = 0;
int train_runs = 0;      // `mic train` that ran
int train_refusals = 0;  // `mic train` that refused to

// The command line, in this process. Counts what became of `mic train`.
Run run_cli(const std::vector<std::string>& arguments) {
  Run done = run_mic(arguments);
  const bool help = std::find(arguments.begin(), arguments.end(), "--help") != arguments.end();
  if (!arguments.empty() && arguments.front() == "train" && !help) {
    ++(done.code == 0 ? train_runs : train_refusals);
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

// ======================================================================================
// parts
// ======================================================================================

void check_rng() {
  // The first outputs for three seeds, from a transcription of the published
  // algorithms that reproduces their published test vectors.
  struct Vector {
    std::uint64_t seed;
    std::array<std::uint64_t, 4> values;
  };
  const std::array<Vector, 3> vectors{{
      {0ULL,
       {11091344671253066420ULL, 13793997310169335082ULL, 1900383378846508768ULL,
        7684712102626143532ULL}},
      {42ULL,
       {1546998764402558742ULL, 6990951692964543102ULL, 12544586762248559009ULL,
        17057574109182124193ULL}},
      {std::numeric_limits<std::uint64_t>::max(),
       {10328197420357168392ULL, 14156678507024973869ULL, 9357971779955476126ULL,
        13791585006304312367ULL}},
  }};
  for (const Vector& vector : vectors) {
    mic::util::Rng rng(vector.seed);
    for (std::size_t i = 0; i < vector.values.size(); ++i) {
      const std::uint64_t got = rng.next();
      check(got == vector.values[i],
            std::format("rng: seed {} output {} is {}, expected {}", vector.seed, i, got,
                        vector.values[i]));
    }
  }

  mic::util::Rng rng(7);
  std::array<int, 7> buckets{};
  for (int i = 0; i < 70000; ++i) {
    const std::uint64_t value = rng.below(7);
    if (value >= 7) {
      fail("rng: below(7) gave a value outside 0..6");
      return;
    }
    ++buckets[static_cast<std::size_t>(value)];
  }
  for (const int count : buckets) {
    check(std::abs(count - 10000) < 400,
          std::format("rng: below(7) put {} of 70000 draws in one bucket", count));
  }
  bool always_zero = true;
  for (int i = 0; i < 100; ++i) {
    always_zero = always_zero && rng.below(1) == 0;
  }
  check(always_zero, "rng: below(1) is always 0");

  double sum = 0.0;
  bool inside = true;
  for (int i = 0; i < 100000; ++i) {
    const double u = rng.uniform();
    inside = inside && u > 0.0 && u < 1.0;
    sum += u;
  }
  check(inside, "rng: uniform() stays strictly between 0 and 1");
  check(about(sum / 100000.0, 0.5, 0.005),
        std::format("rng: uniform() averages {:.4f}", sum / 100000.0));

  // Every order of three things comes up about as often as the others.
  std::map<std::vector<int>, int> orders;
  for (int i = 0; i < 6000; ++i) {
    std::vector<int> values{0, 1, 2};
    rng.shuffle(values);
    ++orders[values];
  }
  check(orders.size() == 6, "rng: shuffle reaches all six orders of three values");
  for (const auto& [order, count] : orders) {
    check(std::abs(count - 1000) < 150,
          std::format("rng: shuffle gave one order {} times in 6000", count));
  }
  std::vector<int> many(500);
  std::iota(many.begin(), many.end(), 0);
  std::vector<int> shuffled = many;
  rng.shuffle(shuffled);
  check(shuffled != many, "rng: shuffle moves things");
  std::sort(shuffled.begin(), shuffled.end());
  check(shuffled == many, "rng: shuffle keeps every value once");
}

void check_miner() {
  const std::vector<std::int32_t> labels{0, 3, 3, 1, 3};
  train::HardNegativeMiner miner(labels, 3);
  check(miner.scores().size() == 5 && miner.ema_decay() == 0.7, "miner: one score per sample");
  check(std::all_of(miner.scores().begin(), miner.scores().end(),
                    [](double s) { return s == train::HardNegativeMiner::kInitialScore; }) &&
            std::all_of(miner.seen().begin(), miner.seen().end(),
                        [](std::uint8_t s) { return s == 0; }),
        "miner: starts with every sample unseen at the initial score");
  check(train::hardest(miner, 10).empty(), "miner: nothing is hardest before anything is seen");

  const float nan = std::numeric_limits<float>::quiet_NaN();
  {
    const std::vector<std::int64_t> positions{1, 0, 2};
    const std::vector<float> difficulty{0.8F, 0.9F, nan};
    miner.update(positions, difficulty);
  }
  check(miner.scores()[1] == static_cast<double>(0.8F) && miner.seen()[1] == 1,
        "miner: the first difficulty replaces the initial score");
  check(miner.scores()[0] == 2.0 && miner.seen()[0] == 0,
        "miner: a genuine sample is passed over");
  check(miner.scores()[2] == 2.0 && miner.seen()[2] == 0,
        "miner: a sample that was drawn but not trained on is passed over");
  {
    const std::vector<std::int64_t> positions{1, 4};
    const std::vector<float> difficulty{0.2F, 0.9F};
    miner.update(positions, difficulty);
  }
  const double averaged = 0.7 * static_cast<double>(0.8F) + 0.3 * static_cast<double>(0.2F);
  check(about(miner.scores()[1], averaged, 1e-7),
        std::format("miner: a later difficulty is averaged in ({} against {})",
                    miner.scores()[1], averaged));
  check(std::all_of(miner.scores().begin(), miner.scores().end(),
                    [](double s) { return s == static_cast<double>(static_cast<float>(s)); }),
        "miner: every score is exactly a float32, as a checkpoint stores it");

  std::vector<train::MinedSample> found = train::hardest(miner, 10);
  check(found.size() == 2 && found[0].position == 4 && found[1].position == 1 &&
            found[0].difficulty == static_cast<double>(0.9F),
        "miner: the hardest are the seen hard negatives, most difficult first");
  found = train::hardest(miner, 1);
  check(found.size() == 1 && found[0].position == 4, "miner: the list stops at the count asked");

  // A saved record goes back in; one for another split does not.
  train::HardNegativeMiner other(labels, 3);
  other.restore(miner.scores(), miner.seen(), 0.5);
  check(std::equal(other.scores().begin(), other.scores().end(), miner.scores().begin()) &&
            std::equal(other.seen().begin(), other.seen().end(), miner.seen().begin()) &&
            other.ema_decay() == 0.5,
        "miner: a restored record is the saved one");
  const std::vector<double> short_scores(4, 0.0);
  const std::vector<std::uint8_t> short_seen(4, 0);
  expect_invalid("miner: a record for another split",
                 [&] { other.restore(short_scores, short_seen, 0.7); }, "4 samples");
  expect_invalid("miner: a record with a decay of 1",
                 [&] { other.restore(miner.scores(), miner.seen(), 1.0); });
  expect_invalid("miner: a position outside the split", [&] {
    const std::vector<std::int64_t> positions{5};
    const std::vector<float> difficulty{0.5F};
    miner.update(positions, difficulty);
  });
  expect_invalid("miner: positions and difficulties of different lengths", [&] {
    const std::vector<std::int64_t> positions{1, 2};
    const std::vector<float> difficulty{0.5F};
    miner.update(positions, difficulty);
  });
  expect_invalid("miner: a decay of 1", [&] { const train::HardNegativeMiner bad(labels, 3, 1.0); });
}

std::uint64_t fingerprint(const std::vector<std::int64_t>& values) {
  std::uint64_t hash = 0xCBF29CE484222325ULL;
  for (const std::int64_t value : values) {
    for (int byte = 0; byte < 8; ++byte) {
      hash ^= (static_cast<std::uint64_t>(value) >> (8 * byte)) & 0xFFU;
      hash *= 0x100000001B3ULL;
    }
  }
  return hash;
}

void check_cap_sampler() {
  // 440 samples: every eleventh is genuine (10 each of classes 0 to 3), the
  // other 400 are hard negatives (class 4).
  const std::int32_t hn = 4;
  std::vector<std::int32_t> labels(440, hn);
  std::vector<std::int64_t> genuine;
  std::vector<std::int64_t> negatives;
  for (std::size_t i = 0; i < labels.size(); ++i) {
    if (i % 11 == 0) {
      labels[i] = static_cast<std::int32_t>((i / 11) % 4);
      genuine.push_back(static_cast<std::int64_t>(i));
    } else {
      negatives.push_back(static_cast<std::int64_t>(i));
    }
  }
  const auto is_genuine = [&](std::int64_t p) { return labels[static_cast<std::size_t>(p)] != hn; };
  const auto count_of = [](const std::vector<std::int64_t>& draw) {
    std::map<std::int64_t, int> counts;
    for (const std::int64_t p : draw) {
      ++counts[p];
    }
    return counts;
  };
  const double inf = std::numeric_limits<double>::infinity();

  {  // No cap: every sample once.
    const train::ImbalanceCapSampler sampler(labels, hn, inf, nullptr, 0.2, 0);
    std::vector<std::int64_t> draw = sampler.draw(0);
    std::vector<std::int64_t> all(labels.size());
    std::iota(all.begin(), all.end(), std::int64_t{0});
    check(draw != all, "cap sampler: the draw is shuffled");
    std::sort(draw.begin(), draw.end());
    check(draw == all, "cap sampler: without a cap every sample is drawn once");
    check(sampler.genuine_count() == 40 && sampler.hard_negative_count() == 400 &&
              sampler.hard_negative_budget() == 400 && sampler.epoch_size() == 440,
          "cap sampler: counts without a cap");
  }

  {  // A cap and no miner: all the genuine, a uniform pick of the others.
    train::ImbalanceCapSampler sampler(labels, hn, 2.0, nullptr, 0.2, 3);
    check(sampler.hard_negative_budget() == 80 && sampler.epoch_size() == 120,
          "cap sampler: ratio 2 allows two hard negatives per genuine sample");
    std::map<std::int64_t, int> drawn;
    bool well_formed = true;
    for (int epoch = 0; epoch < 200; ++epoch) {
      const std::vector<std::int64_t> draw = sampler.draw(epoch);
      const std::map<std::int64_t, int> counts = count_of(draw);
      well_formed = well_formed && draw.size() == 120 && counts.size() == 120;
      for (const std::int64_t p : genuine) {
        well_formed = well_formed && counts.contains(p);
      }
      for (const auto& entry : counts) {
        if (!is_genuine(entry.first)) {
          ++drawn[entry.first];
        }
      }
    }
    check(well_formed, "cap sampler: every draw holds all the genuine and 80 distinct others");
    int least = 200;
    int most = 0;
    for (const std::int64_t p : negatives) {
      const int count = drawn.contains(p) ? drawn[p] : 0;
      least = std::min(least, count);
      most = std::max(most, count);
    }
    check(least >= 15 && most <= 65,
          std::format("cap sampler: without a miner the pick is uniform (a hard negative was "
                      "drawn {} to {} times in 200 epochs, 40 expected)", least, most));

    check(sampler.draw(3) == sampler.draw(3), "cap sampler: an epoch's draw repeats");
    check(sampler.draw(3) != sampler.draw(4), "cap sampler: epochs draw differently");
    const train::ImbalanceCapSampler reseeded(labels, hn, 2.0, nullptr, 0.2, 4);
    check(sampler.draw(3) != reseeded.draw(3), "cap sampler: seeds draw differently");

    // The same on every platform.
    const std::uint64_t pinned = 402915005012464485ULL;
    const std::uint64_t got = fingerprint(sampler.draw(3));
    check(got == pinned, std::format("cap sampler: the draw of seed 3, epoch 3 has fingerprint "
                                     "{}, expected {}", got, pinned));

    sampler.set_ratio(1.24);
    check(sampler.hard_negative_budget() == 50,
          "cap sampler: the budget is rounded to the nearest (1.24 x 40 = 49.6)");
    sampler.set_ratio(1.26);
    check(sampler.hard_negative_budget() == 50,
          "cap sampler: the budget is rounded to the nearest (1.26 x 40 = 50.4)");
    sampler.set_ratio(10.0);
    check(sampler.hard_negative_budget() == 400, "cap sampler: ratio 10 reaches every one");
    sampler.set_ratio(25.0);
    check(sampler.hard_negative_budget() == 400 && sampler.epoch_size() == 440,
          "cap sampler: the budget stops at what there is");
    sampler.set_ratio(1.0);
    check(sampler.hard_negative_budget() == 40 && sampler.ratio() == 1.0,
          "cap sampler: ratio 1 is one for one");
    expect_invalid("cap sampler: a ratio below 1", [&] { sampler.set_ratio(0.99); }, "at least 1");

    // Repeats multiply a class's samples and leave the budget alone.
    sampler.set_ratio(2.0);
    sampler.set_genuine_repeats({{1, 3}, {hn, 5}, {2, 1}});
    check(sampler.hard_negative_budget() == 80 && sampler.epoch_size() == 140,
          "cap sampler: repeating a class adds its samples, not hard negatives");
    const std::vector<std::int64_t> draw = sampler.draw(0);
    std::vector<double> histogram(5, 0.0);
    bool repeated = draw.size() == 140;
    for (const auto& [p, count] : count_of(draw)) {
      const std::int32_t label = labels[static_cast<std::size_t>(p)];
      histogram[static_cast<std::size_t>(label)] += count;
      repeated = repeated && count == (label == 1 ? 3 : 1);
    }
    check(repeated, "cap sampler: a class repeated three times has each sample three times");
    check(histogram == std::vector<double>{10, 30, 10, 10, 80} &&
              sampler.epoch_class_counts(5) == histogram,
          "cap sampler: the class mix it reports is the mix it draws");
    expect_invalid("cap sampler: a repeat of 0", [&] { sampler.set_genuine_repeats({{1, 0}}); });
    sampler.set_genuine_repeats({});
    check(sampler.epoch_size() == 120, "cap sampler: repeats can be taken away again");
  }

  {  // With a miner: the difficult ones first.
    train::HardNegativeMiner miner(labels, hn);
    std::vector<float> difficulty;
    std::set<std::int64_t> hard;
    for (std::size_t i = 0; i < negatives.size(); ++i) {
      const bool is_hard = i % 20 == 7;  // 20 of the 400
      difficulty.push_back(is_hard ? 0.9F : 0.001F);
      if (is_hard) {
        hard.insert(negatives[i]);
      }
    }
    miner.update(negatives, difficulty);
    const auto hard_in = [&](const std::vector<std::int64_t>& draw) {
      return static_cast<int>(std::count_if(draw.begin(), draw.end(),
                                            [&](std::int64_t p) { return hard.contains(p); }));
    };

    const train::ImbalanceCapSampler mined(labels, hn, 1.0, &miner, 0.25, 9);
    const train::ImbalanceCapSampler all_mined(labels, hn, 1.0, &miner, 0.0, 9);
    const train::ImbalanceCapSampler all_random(labels, hn, 1.0, &miner, 1.0, 9);
    int fewest = 20;
    int fewest_all = 20;
    int random_total = 0;
    bool well_formed = true;
    std::set<std::int64_t> easy_seen;
    for (int epoch = 0; epoch < 100; ++epoch) {
      const std::vector<std::int64_t> draw = mined.draw(epoch);
      well_formed = well_formed && draw.size() == 80 && count_of(draw).size() == 80;
      fewest = std::min(fewest, hard_in(draw));
      for (const std::int64_t p : draw) {
        if (!is_genuine(p) && !hard.contains(p)) {
          easy_seen.insert(p);
        }
      }
      fewest_all = std::min(fewest_all, hard_in(all_mined.draw(epoch)));
      random_total += hard_in(all_random.draw(epoch));
    }
    check(well_formed, "cap sampler: a mined draw holds 80 distinct samples");
    check(fewest >= 19, std::format("cap sampler: the 20 difficult hard negatives are drawn "
                                    "nearly every epoch (at least {} of them)", fewest));
    check(fewest_all >= 19, std::format("cap sampler: likewise with no random share ({})",
                                        fewest_all));
    check(easy_seen.size() >= 370,
          std::format("cap sampler: the random share keeps visiting the easy ones ({} of 380 "
                      "in 100 epochs)", easy_seen.size()));
    check(random_total > 130 && random_total < 270,
          std::format("cap sampler: an all-random share ignores the miner ({} difficult ones "
                      "drawn in 100 epochs, 200 expected)", random_total));
    check(mined.draw(5) == mined.draw(5), "cap sampler: a mined draw repeats");

    const std::uint64_t pinned = 14666405065271936490ULL;
    const std::uint64_t got = fingerprint(mined.draw(5));
    check(got == pinned, std::format("cap sampler: the mined draw of seed 9, epoch 5 has "
                                     "fingerprint {}, expected {}", got, pinned));

    // The record changes the draw.
    train::HardNegativeMiner blank(labels, hn);
    const train::ImbalanceCapSampler unmined(labels, hn, 1.0, &blank, 0.25, 9);
    check(unmined.draw(5) != mined.draw(5), "cap sampler: the miner's record changes the draw");
  }

  {  // Unseen hard negatives come before those known to be easy.
    train::HardNegativeMiner miner(labels, hn);
    const std::vector<std::int64_t> seen(negatives.begin(), negatives.begin() + 300);
    miner.update(seen, std::vector<float>(300, 0.001F));
    const std::set<std::int64_t> known(seen.begin(), seen.end());
    const train::ImbalanceCapSampler sampler(labels, hn, 1.0, &miner, 0.0, 2);
    int fewest = 40;
    for (int epoch = 0; epoch < 50; ++epoch) {
      const std::vector<std::int64_t> draw = sampler.draw(epoch);
      fewest = std::min(fewest, static_cast<int>(std::count_if(
                                    draw.begin(), draw.end(), [&](std::int64_t p) {
                                      return !is_genuine(p) && !known.contains(p);
                                    })));
    }
    check(fewest >= 38, std::format("cap sampler: unseen hard negatives are drawn first (at "
                                    "least {} of 40)", fewest));
  }

  expect_invalid("cap sampler: a ratio below 1",
                 [&] { const train::ImbalanceCapSampler bad(labels, hn, 0.5, nullptr, 0.2, 0); },
                 "at least 1");
  expect_invalid("cap sampler: a random share above 1",
                 [&] { const train::ImbalanceCapSampler bad(labels, hn, 2.0, nullptr, 1.5, 0); },
                 "[0, 1]");
  expect_invalid("cap sampler: no genuine sample", [&] {
    const std::vector<std::int32_t> only(10, hn);
    const train::ImbalanceCapSampler bad(only, hn, 2.0, nullptr, 0.2, 0);
  }, "no genuine sample");
  expect_invalid("cap sampler: a miner for another split", [&] {
    const std::vector<std::int32_t> few{0, hn, hn};
    const train::HardNegativeMiner miner(few, hn);
    const train::ImbalanceCapSampler bad(labels, hn, 2.0, &miner, 0.2, 0);
  }, "another size");
}

void check_balanced_sampler() {
  // Classes 0, 2 and 4 with 100, 5 and 300 samples; 1 and 3 have none.
  std::vector<std::int32_t> labels;
  labels.insert(labels.end(), 100, 0);
  labels.insert(labels.end(), 5, 2);
  labels.insert(labels.end(), 300, 4);
  const train::ClassBalancedSampler sampler(labels, 3000, 1);
  const std::vector<std::int64_t> draw = sampler.draw(0);
  std::map<std::int32_t, int> per_class;
  std::map<std::int64_t, int> per_sample;
  bool inside = draw.size() == 3000 && sampler.epoch_size() == 3000;
  for (const std::int64_t p : draw) {
    inside = inside && p >= 0 && p < static_cast<std::int64_t>(labels.size());
    if (!inside) {
      break;
    }
    ++per_class[labels[static_cast<std::size_t>(p)]];
    ++per_sample[p];
  }
  check(inside, "balanced sampler: 3000 positions inside the split");
  check(per_class.size() == 3, "balanced sampler: only the classes present are drawn");
  for (const auto& [label, count] : per_class) {
    check(std::abs(count - 1000) < 120,
          std::format("balanced sampler: class {} got {} of 3000 draws", label, count));
  }
  for (std::int64_t p = 100; p < 105; ++p) {
    check(std::abs(per_sample[p] - 200) < 70,
          std::format("balanced sampler: a sample of the five-sample class was drawn {} times",
                      per_sample[p]));
  }
  check(sampler.draw(0) == draw && sampler.draw(1) != draw,
        "balanced sampler: an epoch repeats, epochs differ");
  {
    // The same on every platform, like the capped draw.
    const std::uint64_t pinned = 15799997749551445329ULL;
    const std::uint64_t got = fingerprint(draw);
    check(got == pinned, std::format("balanced sampler: the draw of seed 1, epoch 0 has "
                                     "fingerprint {}, expected {}", got, pinned));
  }
  expect_invalid("balanced sampler: an empty split", [] {
    const train::ClassBalancedSampler bad(std::span<const std::int32_t>(), 10, 0);
  });
}

void check_gather() {
  const std::vector<std::int64_t> rows{40, 10, 30, 20};
  const std::vector<std::int32_t> labels{0, 3, 1, 2};
  const std::vector<float> weights{0.25F, 1.0F, 0.5F, 0.75F};
  const std::vector<std::int64_t> positions{2, 0, 3, 3, 1, 0};
  train::EpochSamples out;
  train::gather(positions, rows, labels, weights, out);
  check(out.rows == (std::vector<std::int64_t>{30, 40, 20, 20, 10, 40}) &&
            out.labels == (std::vector<std::int32_t>{1, 0, 2, 2, 3, 0}) &&
            out.weights == (std::vector<float>{0.5F, 0.25F, 0.75F, 0.75F, 1.0F, 0.25F}),
        "gather: each position drawn brings its own row, label and weight, in the draw's order");
  const std::vector<std::int64_t> one{1};
  train::gather(one, rows, labels, {}, out);
  check(out.rows == (std::vector<std::int64_t>{10}) && out.labels == (std::vector<std::int32_t>{3}) &&
            out.weights.empty(),
        "gather: a run that is not weighted gets no weights, and a shorter draw replaces a longer");
  const std::vector<std::int64_t> past{4};
  const std::vector<std::int64_t> negative{-1};
  const std::vector<float> short_weights{1.0F};
  expect_invalid("gather: a position past the split",
                 [&] { train::gather(past, rows, labels, weights, out); },
                 "outside the training split");
  expect_invalid("gather: a negative position",
                 [&] { train::gather(negative, rows, labels, {}, out); },
                 "outside the training split");
  expect_invalid("gather: weights for another split",
                 [&] { train::gather(positions, rows, labels, short_weights, out); },
                 "differ in length");
}

void check_schedule() {
  train::LrSchedule s;
  s.lr = 1e-3;
  s.lr_min = 1e-5;
  s.cosine = true;
  s.warmup_epochs = 2;
  s.epochs = 10;
  check(about(train::scheduled_lr(s, 0), 1e-3 / 3.0, 1e-12) &&
            about(train::scheduled_lr(s, 1), 2e-3 / 3.0, 1e-12),
        "schedule: two warm-up epochs climb by thirds");
  check(about(train::scheduled_lr(s, 2), 1e-3, 1e-12), "schedule: the cosine starts at --lr");
  check(about(train::scheduled_lr(s, 9), 1e-5, 1e-12), "schedule: it ends at --lr-min");
  check(about(train::scheduled_lr(s, 5),
              1e-5 + 0.5 * (1e-3 - 1e-5) * (1.0 + std::cos(std::numbers::pi * 3.0 / 7.0)),
              1e-12),
        "schedule: the cosine between its ends");
  bool falling = true;
  for (int epoch = 3; epoch < 10; ++epoch) {
    falling = falling && train::scheduled_lr(s, epoch) < train::scheduled_lr(s, epoch - 1);
  }
  check(falling, "schedule: the rate falls every epoch after warm-up");
  check(about(train::scheduled_lr(s, 15), 1e-5, 1e-12),
        "schedule: past the last epoch it stays at --lr-min");
  s.cosine = false;
  check(about(train::scheduled_lr(s, 1), 2e-3 / 3.0, 1e-12) &&
            train::scheduled_lr(s, 2) == 1e-3 && train::scheduled_lr(s, 9) == 1e-3,
        "schedule: constant keeps --lr after the warm-up");
  s.warmup_epochs = 0;
  check(train::scheduled_lr(s, 0) == 1e-3, "schedule: no warm-up starts at --lr");
  s.cosine = true;
  s.epochs = 1;
  check(about(train::scheduled_lr(s, 0), 1e-3, 1e-12), "schedule: a single epoch runs at --lr");
  s.warmup_epochs = 1;
  check(about(train::scheduled_lr(s, 0), 5e-4, 1e-12),
        "schedule: a single warm-up epoch runs at half");

  using Size = std::pair<std::int64_t, std::int64_t>;
  check(train::parse_input_size("", 40, 36) == Size{224, 224}, "input size: 224 by default");
  check(train::parse_input_size("96", 40, 36) == Size{96, 96}, "input size: N");
  check(train::parse_input_size("64x48", 40, 36) == Size{64, 48}, "input size: HxW");
  check(train::parse_input_size(" 64 X 48 ", 40, 36) == Size{64, 48},
        "input size: spaces and capitals");
  check(train::parse_input_size("native", 40, 36) == Size{40, 36} &&
            train::parse_input_size("Native", 40, 36) == Size{40, 36},
        "input size: native is the stored size");
  check(train::parse_input_size("32", 40, 36) == Size{32, 32}, "input size: 32 is allowed");
  expect_invalid("input size: 31", [] { (void)train::parse_input_size("31", 40, 36); },
                 "at least 32 pixels");
  expect_invalid("input size: 64x16", [] { (void)train::parse_input_size("64x16", 40, 36); },
                 "at least 32 pixels");
  expect_invalid("input size: native for small snippets",
                 [] { (void)train::parse_input_size("native", 12, 10); }, "12x10");
  for (const std::string bad : {"abc", "64x", "x64", "64x48x3", "6.4", "64 by 48"}) {
    expect_invalid("input size: " + bad, [&] { (void)train::parse_input_size(bad, 40, 36); },
                   "--input-size must be");
  }
  expect_invalid("input size: -64", [] { (void)train::parse_input_size("-64", 40, 36); },
                 "at least 32 pixels");

  // Effective-number weights: 100 and 10 samples, one class absent.
  {
    std::vector<std::int32_t> labels;
    labels.insert(labels.end(), 100, 0);
    labels.insert(labels.end(), 10, 1);
    labels.insert(labels.end(), 50, 3);
    const std::vector<double> alphas = train::effective_number_alphas(labels, 3, 0.99);
    const double raw0 = 0.01 / (1.0 - std::pow(0.99, 100.0));
    const double raw1 = 0.01 / (1.0 - std::pow(0.99, 10.0));
    const double mean = (raw0 + raw1) / 2.0;
    check(alphas.size() == 4 && about(alphas[0], raw0 / mean, 1e-12) &&
              about(alphas[1], raw1 / mean, 1e-12),
          "class weights: (1 - beta) / (1 - beta^n), scaled");
    check(about(alphas[0] + alphas[1], 2.0, 1e-12) && alphas[1] > 6.0 * alphas[0],
          "class weights: the classes present average 1, the rare one weighs more");
    check(alphas[2] == 1.0 && alphas[3] == 1.0,
          "class weights: an absent class and hard_negative get 1");
    const std::vector<double> uniform = train::effective_number_alphas(labels, 3, 0.0);
    check(uniform == std::vector<double>(4, 1.0), "class weights: beta 0 is uniform");
  }

  {
    const std::vector<std::string> classes{"kite", "a=b", "hard_negative"};
    const std::map<std::int32_t, double> parsed =
        train::parse_class_alphas({"kite=2", "a=b=0.5", "kite=3"}, classes);
    check(parsed == (std::map<std::int32_t, double>{{0, 3.0}, {1, 0.5}}),
          "class weights: NAME=VALUE, split at the last '=', the later entry wins");
    check(train::parse_class_alphas({}, classes).empty(), "class weights: none given");
    const auto refused = [&](const std::string& entry, std::string_view part) {
      expect_invalid("class weights: " + entry,
                     [&] { (void)train::parse_class_alphas({entry}, classes); }, part);
    };
    refused("kite", "expects NAME=VALUE");
    refused("=2", "expects NAME=VALUE");
    refused("kite=", "expects NAME=VALUE");
    refused("nope=1", "unknown class 'nope' (classes: kite, a=b, hard_negative)");
    refused("hard_negative=1", "use --hn-alpha");
    refused("kite=abc", "must be a number");
    refused("kite=-1", "must be a number that is not negative");
    refused("kite=inf", "must be a number");
  }

  const auto key = train::selection_key;
  check(key(true, 0.1, 0.8) > key(false, 0.99, 0.99),
        "ranking: an epoch at the recall target beats one below it");
  check(key(true, 0.6, 0.8) > key(true, 0.5, 0.99),
        "ranking: at the target, the higher specificity wins");
  check(key(true, 0.5, 0.85) > key(true, 0.5, 0.8), "ranking: recall breaks a tie");
  check(key(false, 0.1, 0.6) > key(false, 0.9, 0.5),
        "ranking: below the target only recall counts");
  check(!(key(true, 0.5, 0.8) > key(true, 0.5, 0.8)), "ranking: an equal epoch is not better");
  const double nan = std::numeric_limits<double>::quiet_NaN();
  check(key(true, 0.0, 0.8) > key(true, nan, 0.8) && key(false, 0.0, 0.0) > key(false, 0.0, nan),
        "ranking: a value that does not exist ranks last");
  // A mean of three recalls summed in another order.
  const double one_way = (24.0 / 30.0 + 25.0 / 30.0 + 24.0 / 30.0) / 3.0;
  const double another = (25.0 / 30.0 + 23.0 / 30.0 + 25.0 / 30.0) / 3.0;
  check(key(true, 0.5, one_way) == key(true, 0.5, another) &&
            key(true, 0.5 + 1e-12, 0.8) == key(true, 0.5, 0.8) &&
            key(true, 0.5, 0.8 + 1e-8) > key(true, 0.5, 0.8),
        "ranking: a difference in the last bits ranks nothing, one in the eighth decimal does");

  // ---- the augmentations as text
  {
    const auto parse = train::parse_augmentations;
    const mic::engine::Augmentations none = parse({});
    check(!none.any() && none.hflip == 0.0 && none.rot90 == 0.0, "augment: none by default");
    const mic::engine::Augmentations all = parse({"hflip", "vflip", "rot90", "rotation"});
    check(all.hflip == 0.5 && all.vflip == 0.5 && all.rot90 == 0.75 && all.rotation == 0.5 &&
              all.degrees == 15.0 && all.any(),
          "augment: each name alone takes its usual probability");
    const mic::engine::Augmentations set =
        parse({"hflip:p=1", " rotation : degrees = 30 , p = 0.25 ", "rot90:p=0"});
    check(set.hflip == 1.0 && set.vflip == 0.0 && set.rotation == 0.25 && set.degrees == 30.0 &&
              set.rot90 == 0.0,
          "augment: NAME:KEY=VALUE,... sets the probability and the angle, spaces allowed");
    const auto refused = [&](std::vector<std::string> entries, std::string_view part) {
      expect_invalid("augment: " + join(entries, " "), [&] { (void)parse(entries); }, part);
    };
    refused({"blur"}, "--augment: unknown augmentation 'blur'; choose from hflip, vflip, rot90, "
                      "rotation");
    refused({"colorjitter"}, "'colorjitter' is an augmentation of train.py that mic train does "
                             "not have");
    refused({"randaugment:n=2"}, "'randaugment' is an augmentation of train.py");
    refused({"hflip", "vflip", "hflip:p=1"}, "'hflip' is given twice");
    refused({"hflip:p"}, "expected KEY=VALUE, got 'p'");
    refused({"hflip:p=often"}, "'often' is not a number");
    refused({"hflip:p=1.5"}, "p must be in [0, 1]");
    refused({"rotation:degrees=200"}, "degrees must be in [0, 180]");
    refused({"hflip:degrees=10"}, "'hflip' takes p, not 'degrees'");
    refused({"rotation:angle=10"}, "'rotation' takes p and degrees, not 'angle'");
    refused({""}, "unknown augmentation ''");
  }
}

// What the controller decides, cycle by cycle, on rankings made up for it.
void check_controller() {
  using train::CycleEnd;
  using train::CycleEvent;
  using train::SmartController;
  const auto key = train::selection_key;
  const std::map<std::int32_t, double> no_recalls;
  const auto settings = [] {
    train::ControllerOptions o;
    o.lr_max = 1e-3;
    o.lr_min = 1e-5;
    o.cycle_epochs = 2;
    o.pressure_step = 0.5;
    o.max_rewinds = 1;
    o.keep_top_k = 2;
    o.target_recall = 0.9;
    return o;
  };
  // A cycle of two epochs with the rankings given; the run's best so far is
  // kept by the caller, as train::run does.
  struct Feed {
    SmartController& controller;
    std::optional<train::SelectionKey> best = std::nullopt;
    bool have_file = true;

    CycleEnd cycle(const train::SelectionKey& first, const train::SelectionKey& second,
                   const std::map<std::int32_t, double>& recalls = {}) {
      std::optional<CycleEnd> end;
      for (const train::SelectionKey& epoch : {first, second}) {
        const bool improved = !best || epoch > *best;
        if (improved) {
          best = epoch;
        }
        (void)controller.observe(epoch);
        end = controller.finish_epoch(improved, have_file, recalls);
      }
      if (!end) {
        throw std::runtime_error("the cycle did not end after two epochs");
      }
      return *end;
    }
  };
  const train::SelectionKey below = key(false, 0.0, 0.5);
  const train::SelectionKey lower = key(false, 0.0, 0.3);

  // ---- the learning rate within a cycle
  {
    train::ControllerOptions o = settings();
    o.cycle_epochs = 5;
    SmartController c(o);
    std::vector<double> rates;
    for (int epoch = 0; epoch < 6; ++epoch) {
      rates.push_back(c.lr());
      (void)c.observe(below);
      (void)c.finish_epoch(false, true, no_recalls);
    }
    check(about(rates[0], 1e-3, 1e-15) && about(rates[4], 1e-5, 1e-15) &&
              about(rates[2], 1e-5 + 0.5 * (1e-3 - 1e-5), 1e-12) &&
              about(rates[1], 1e-5 + 0.5 * (1e-3 - 1e-5) * (1.0 + std::cos(std::numbers::pi / 4.0)),
                    1e-12) &&
              about(rates[5], 1e-3, 1e-15),
          "controller: the rate falls along half a cosine from lr-max to lr-min, then starts over");
    o.cycle_epochs = 1;
    SmartController single(o);
    check(about(single.lr(), 1e-3, 1e-15), "controller: a cycle of one epoch runs at lr-max");
  }

  // ---- raise, rewind, ceiling, hold
  {
    SmartController c(settings());
    Feed feed{c};
    check(c.pressure() == 0.0 && c.cycle() == 0 && c.epoch_in_cycle() == 0 && !c.has_milestone() &&
              !c.at_ceiling(),
          "controller: starts at no pressure, with nothing to go back to");
    check(c.observe(lower) && !c.finish_epoch(true, true, no_recalls).has_value() &&
              c.epoch_in_cycle() == 1 && c.observe(below) && !c.observe(lower) && !c.observe(below),
          "controller: within a cycle it only notes which epoch ranks first");
    CycleEnd end = *c.finish_epoch(true, true, no_recalls);
    check(end.event == CycleEvent::hold && end.cycle == 0 && !end.new_milestone &&
              !end.reload_milestone() && c.pressure() == 0.0 && c.cycle() == 1 &&
              c.epoch_in_cycle() == 0 && !c.has_milestone() && c.rewinds() == 0,
          "controller: a cycle below the target with no milestone yet is held - there is nothing "
          "to go back to");
    check(end.snapshot == "cycle000_rec0.5000_specna" && end.dropped_snapshot.empty(),
          "controller: its best epoch is kept as a snapshot, named by cycle and scores");

    feed.best = below;
    end = feed.cycle(below, key(true, 0.6, 0.9));
    check(end.event == CycleEvent::raise && end.cycle == 1 && end.new_milestone &&
              c.has_milestone() && c.pressure() == 0.5 && c.stable_pressure() == 0.0 &&
              c.step() == 0.5 && end.snapshot == "cycle001_rec0.9000_spec0.6000",
          "controller: a cycle that met the target becomes the milestone and the pressure goes "
          "up a step");

    end = feed.cycle(below, lower);
    check(end.event == CycleEvent::rewind && end.reload_milestone() && !end.new_milestone &&
              c.rewinds() == 1 && c.step() == 0.25 && c.pressure() == 0.25 &&
              c.stable_pressure() == 0.0 && !c.at_ceiling(),
          "controller: a cycle that never met the target is taken back - half the step from the "
          "milestone's pressure");
    check(end.snapshot.empty() && end.dropped_snapshot.empty() &&
              c.snapshots() == (std::vector<std::string>{"cycle000_rec0.5000_specna",
                                                         "cycle001_rec0.9000_spec0.6000"}),
          "controller: a cycle no better than the worst snapshot kept leaves none");

    end = feed.cycle(lower, below);
    check(end.event == CycleEvent::ceiling && end.reload_milestone() && c.at_ceiling() &&
              c.pressure() == 0.0 && c.rewinds() == 2,
          "controller: one failure more than --max-rewinds makes the milestone's pressure the "
          "ceiling");

    end = feed.cycle(below, key(true, 0.7, 0.9));
    check(end.event == CycleEvent::hold && end.new_milestone && c.pressure() == 0.0 &&
              c.rewinds() == 0 && end.snapshot == "cycle004_rec0.9000_spec0.7000" &&
              end.dropped_snapshot == "cycle000_rec0.5000_specna",
          "controller: at the ceiling a better cycle still becomes the milestone, the pressure "
          "stays; the worst snapshot makes room");
    end = feed.cycle(below, lower);
    check(end.event == CycleEvent::hold && !end.reload_milestone() && c.rewinds() == 0,
          "controller: at the ceiling a failed cycle is held, not taken back");
    check(c.cycles_since_best() == 1 && c.cycle() == 6,
          "controller: patience counts the cycles since the run's best epoch");
  }

  // ---- against the milestone; the top of the scale
  {
    SmartController c(settings());
    Feed feed{c};
    (void)feed.cycle(below, key(true, 0.6, 0.9));  // raise to 0.5
    CycleEnd end = feed.cycle(key(true, 0.5, 0.95), below);
    check(end.event == CycleEvent::hold && !end.new_milestone && c.pressure() == 0.5 &&
              c.stable_pressure() == 0.0 && c.rewinds() == 0,
          "controller: a cycle that met the target but ranks below the milestone is held");
    end = feed.cycle(key(true, 0.6, 0.9), below);
    check(end.event == CycleEvent::raise && end.new_milestone && c.pressure() == 1.0 &&
              c.stable_pressure() == 0.5,
          "controller: one that ranks level with the milestone counts as a success");
    end = feed.cycle(key(true, 0.8, 0.9), below);
    check(end.event == CycleEvent::hold && end.new_milestone && c.pressure() == 1.0 &&
              c.stable_pressure() == 1.0,
          "controller: at full pressure there is nothing left to raise");
    check(c.cycles_since_best() == 0, "controller: a cycle with a new best epoch resets patience");
    end = feed.cycle(below, below);
    check(end.event == CycleEvent::rewind && end.reload_milestone() && c.pressure() == 1.0 &&
              c.stable_pressure() == 1.0 && c.step() == 0.25,
          "controller: a failure at full pressure is taken back to full pressure, not past it");
    (void)feed.cycle(below, below);
    check(c.cycles_since_best() == 2 && c.rewinds() == 2 && c.at_ceiling(),
          "controller: two cycles without a new best count two");

    train::ControllerOptions o = settings();
    o.pressure_step = 0.75;
    SmartController big(o);
    Feed big_feed{big};
    (void)big_feed.cycle(below, key(true, 0.6, 0.9));
    (void)big_feed.cycle(below, key(true, 0.6, 0.9));
    check(big.pressure() == 1.0 && big.stable_pressure() == 0.75,
          "controller: the pressure stops at 1");
  }

  // ---- without the cycle's best checkpoint on disk nothing is promoted
  {
    SmartController c(settings());
    Feed feed{c};
    feed.have_file = false;
    const CycleEnd end = feed.cycle(below, key(true, 0.6, 0.9));
    check(end.event == CycleEvent::hold && !end.new_milestone && end.snapshot.empty() &&
              !c.has_milestone() && c.pressure() == 0.0,
          "controller: with no checkpoint of the cycle's best epoch there is no milestone and no "
          "snapshot");
  }

  // ---- snapshots: the top K, none when K is 0
  {
    train::ControllerOptions o = settings();
    o.keep_top_k = 0;
    SmartController c(o);
    Feed feed{c};
    const CycleEnd end = feed.cycle(below, key(true, 0.6, 0.9));
    check(end.snapshot.empty() && c.snapshots().empty() && end.new_milestone,
          "controller: --keep-top-k 0 keeps no snapshot");
  }

  // ---- rescue
  {
    train::ControllerOptions o = settings();
    o.rescue = true;
    o.rescue_alpha_max = 3.0;
    o.rescue_oversample_max = 3;
    o.rescue_ema = 0.5;
    SmartController c(o);
    Feed feed{c};
    CycleEnd end = feed.cycle(below, key(true, 0.6, 0.9), {{0, 0.9}, {1, 0.45}, {2, 0.89}});
    check(end.event == CycleEvent::raise && c.pressure() == 0.5,
          "rescue: the first cycle was trained without a boost, so it may raise");
    check(c.rescue_alphas().size() == 1 && about(c.rescue_alphas().at(1), 2.0, 1e-12) &&
              c.rescue_repeats() == (std::map<std::int32_t, int>{{1, 2}}),
          "rescue: a class at half the target gets half the boost: weight 2 of 3, drawn twice; "
          "one within 2% of the target gets none");
    end = feed.cycle(key(true, 0.7, 0.92), below, {{0, 0.95}, {1, 0.81}, {2, 0.95}});
    check(end.event == CycleEvent::hold && end.new_milestone && c.pressure() == 0.5 &&
              c.stable_pressure() == 0.5,
          "rescue: a cycle trained under a boost becomes the milestone but does not raise");
    // The average of 0.45 and 0.81 is 0.63: three tenths short of the target.
    check(about(c.rescue_alphas().at(1), 1.6, 1e-12) &&
              c.rescue_repeats() == (std::map<std::int32_t, int>{{1, 2}}),
          "rescue: recalls are averaged over the low points, so a class that caught up keeps a "
          "smaller boost for a while");
    end = feed.cycle(key(true, 0.7, 0.92), below, {{0, 0.95}, {1, 1.0}, {2, 0.95}});
    // 0.815: 9.4% short - weight 1.189, and too little for a second draw.
    check(end.event == CycleEvent::hold && c.rescue_alphas().size() == 1 &&
              about(c.rescue_alphas().at(1), 1.0 + 2.0 * (0.9 - 0.815) / 0.9, 1e-12) &&
              c.rescue_repeats().empty(),
          "rescue: a small gap raises the weight alone");
    end = feed.cycle(key(true, 0.7, 0.92), below, {{0, 0.95}, {1, 1.0}, {2, 0.95}});
    check(end.event == CycleEvent::hold && c.rescue_alphas().empty() && c.rescue_repeats().empty(),
          "rescue: a class that has caught up loses its boost, and that cycle still was under one");
    end = feed.cycle(key(true, 0.7, 0.92), below, {{0, 0.95}, {1, 1.0}, {2, 0.95}});
    check(end.event == CycleEvent::raise && c.pressure() == 1.0,
          "rescue: the first cycle without a boost may raise again");
    end = feed.cycle(below, below, {{0, 0.0}, {1, 1.0}, {2, 0.95}});
    check(c.rescue_alphas().contains(0) && c.rescue_alphas().at(0) > 1.0 &&
              c.rescue_alphas().at(0) <= 3.0 && c.rescue_repeats().contains(0) &&
              c.rescue_repeats().at(0) <= 3,
          "rescue: the boosts stay within their limits");

    train::ControllerOptions off = settings();
    SmartController plain(off);
    Feed plain_feed{plain};
    (void)plain_feed.cycle(below, below, {{0, 0.1}, {1, 0.1}});
    check(plain.rescue_alphas().empty() && plain.rescue_repeats().empty(),
          "rescue: nothing is boosted when it is off");
  }

  // ---- the record across a resume
  {
    train::ControllerOptions o = settings();
    o.rescue = true;
    SmartController c(o);
    Feed feed{c};
    (void)feed.cycle(below, key(true, 0.6, 0.9), {{0, 0.5}, {1, 0.9}});
    (void)feed.cycle(below, lower, {{0, 0.6}, {1, 0.9}});
    (void)c.observe(below);
    (void)c.finish_epoch(false, true, no_recalls);  // half-way through a cycle
    const std::string saved = c.state();
    const Json record = Json::parse(saved);
    check(record.at("cycle") == 2 && record.at("epoch_in_cycle") == 1 &&
              record.at("cycle_best_key").size() == 3 && record.at("cycle_best_key")[1].is_null() &&
              record.at("milestone_key")[0] == 1.0 && record.at("snapshots").size() == 2 &&
              record.at("rescue_alphas").contains("0"),
          "controller: the record names the cycle, the rankings (minus infinity as null), the "
          "snapshots and the boosts");
    SmartController restored(o);
    restored.load_state(saved);
    check(restored.state() == saved && restored.pressure() == c.pressure() &&
              restored.snapshots() == c.snapshots() &&
              restored.rescue_alphas() == c.rescue_alphas(),
          "controller: a record read back is the same record");
    const train::SelectionKey best_so_far = key(true, 0.6, 0.9);
    bool alike = true;
    for (const train::SelectionKey& next :
         {key(true, 0.7, 0.9), below, lower, key(true, 0.65, 0.95), below, key(true, 0.9, 0.9)}) {
      (void)c.observe(next);
      (void)restored.observe(next);
      const auto one = c.finish_epoch(next > best_so_far, true, {{0, 0.7}, {1, 0.8}});
      const auto two = restored.finish_epoch(next > best_so_far, true, {{0, 0.7}, {1, 0.8}});
      alike = alike && one.has_value() == two.has_value() &&
              (!one || (one->event == two->event && one->snapshot == two->snapshot &&
                        one->dropped_snapshot == two->dropped_snapshot &&
                        one->new_milestone == two->new_milestone));
    }
    check(alike && restored.state() == c.state(),
          "controller: restored half-way through a cycle it decides as the one that kept going");

    restored.forget_milestone();
    check(!restored.has_milestone() && c.has_milestone(), "controller: a milestone can be forgotten");
    const std::vector<std::string> names = restored.snapshots();
    restored.forget_snapshot(names.front());
    check(restored.snapshots().size() == names.size() - 1 &&
              std::find(restored.snapshots().begin(), restored.snapshots().end(), names.front()) ==
                  restored.snapshots().end(),
          "controller: and a snapshot");
    SmartController mid(o);
    (void)mid.observe(below);
    mid.forget_cycle_best();
    check(mid.observe(lower), "controller: without the cycle's best, the next epoch is its best");

    const auto refused = [&](const std::string& text, std::string_view part) {
      SmartController fresh(o);
      expect_invalid("controller state " + text, [&] { fresh.load_state(text); }, part);
    };
    refused("not json", "controller state: not JSON");
    refused("[1, 2]", "not a JSON object");
    refused(R"({"step": "big"})", "a value is of the wrong kind");
    refused(R"({"milestone_key": [1, 2]})", "'milestone_key' is not a ranking");
    refused(R"({"cycle_best_key": [1, "x", 2]})", "'cycle_best_key' is not a ranking");
    refused(R"({"snapshots": [[null, "a"]]})", "an entry without a ranking");
    refused(R"({"snapshots": [[[1, 2, 3], 4]]})", "an entry that cannot be read");
    refused(R"({"rescue_alphas": [1]})", "'rescue_alphas' is not an object");
    SmartController empty(o);
    empty.load_state("{}");
    check(empty.state() == SmartController(o).state(),
          "controller: a record with nothing in it leaves a controller at its start");
  }

  // ---- the record of a controller at its ceiling, above a pressure it raised
  {
    SmartController c(settings());
    Feed feed{c};
    (void)feed.cycle(below, key(true, 0.6, 0.9));   // raise: trying 0.5 above a stable 0
    (void)feed.cycle(key(true, 0.6, 0.9), below);   // raise: trying 1.0 above a stable 0.5
    (void)feed.cycle(below, lower);                 // rewind: trying 0.75
    const CycleEnd end = feed.cycle(lower, below);  // ceiling: back at 0.5
    check(end.event == CycleEvent::ceiling && c.at_ceiling() && c.stable_pressure() == 0.5 &&
              c.pressure() == 0.5 && c.step() == 0.25 && c.rewinds() == 2 && c.cycle() == 4,
          "controller: two raises and two failures end at a ceiling of 0.5 (the checks of the "
          "record need that)");
    const Json record = Json::parse(c.state());
    check(record.value("p_stable", -1.0) == 0.5 && record.value("p_try", -1.0) == 0.5 &&
              record.value("step", -1.0) == 0.25 && record.value("rewinds", -1) == 2 &&
              record.value("ceiling", false),
          "controller: the record has the stable pressure, the one tried, the step, the rewinds "
          "and the ceiling (" + record.dump() + ")");
    SmartController restored(settings());
    restored.load_state(c.state());
    check(restored.stable_pressure() == 0.5 && restored.pressure() == 0.5 &&
              restored.step() == 0.25 && restored.rewinds() == 2 && restored.at_ceiling() &&
              restored.has_milestone() && restored.cycle() == 4,
          "controller: and each of them is read back");
    Feed restored_feed{restored, feed.best};
    const CycleEnd next = restored_feed.cycle(below, lower);
    check(next.event == CycleEvent::hold && !next.reload_milestone() && restored.pressure() == 0.5,
          "controller: read back at its ceiling, a failed cycle is held, not taken back");
  }

  {
    const auto refused = [&](const std::function<void(train::ControllerOptions&)>& set,
                             std::string_view part) {
      train::ControllerOptions o = settings();
      set(o);
      expect_invalid(std::string("controller: ") + std::string(part),
                     [&] { SmartController bad(o); }, part);
    };
    refused([](train::ControllerOptions& o) { o.cycle_epochs = 0; }, "at least one epoch");
    refused([](train::ControllerOptions& o) { o.pressure_step = 0.0; }, "pressure step");
    refused([](train::ControllerOptions& o) { o.pressure_step = 1.5; }, "pressure step");
    refused([](train::ControllerOptions& o) { o.max_rewinds = -1; }, "cannot be negative");
    refused([](train::ControllerOptions& o) { o.rescue_alpha_max = 0.5; }, "rescue limits");
    refused([](train::ControllerOptions& o) { o.rescue_oversample_max = 0; }, "rescue limits");
    refused([](train::ControllerOptions& o) { o.rescue_ema = 1.0; }, "decay");
  }
  check(train::cycle_event_name(CycleEvent::raise) == "raise" &&
            train::cycle_event_name(CycleEvent::hold) == "hold" &&
            train::cycle_event_name(CycleEvent::rewind) == "rewind" &&
            train::cycle_event_name(CycleEvent::ceiling) == "ceiling",
        "controller: the events' names");

  // ---- what a pressure means for the loss weight and the draw
  {
    const double inf = std::numeric_limits<double>::infinity();
    const auto at = [](double f, double ratio_start, double ratio_end) {
      return train::pressure_values(f, 0.1, 0.5, ratio_start, ratio_end, 100, 400);
    };
    check(at(0.0, 1.0, 3.0).hn_alpha == 0.1 && at(0.0, 1.0, 3.0).ratio == 1.0 &&
              about(at(0.5, 1.0, 3.0).hn_alpha, 0.3, 1e-12) && at(0.5, 1.0, 3.0).ratio == 2.0 &&
              about(at(1.0, 1.0, 3.0).hn_alpha, 0.5, 1e-12) && at(1.0, 1.0, 3.0).ratio == 3.0,
          "pressure: straight lines between the start values and the end values");
    check(at(0.5, 1.0, inf).ratio == 2.5 && at(0.99, 1.0, inf).ratio < 4.0 &&
              std::isinf(at(1.0, 1.0, inf).ratio),
          "pressure: towards no cap the ratio grows to the one that lets every hard negative in, "
          "and is infinite at the end");
    check(at(0.0, inf, inf).ratio == 4.0 && at(0.5, inf, inf).ratio == 4.0 &&
              std::isinf(at(1.0, inf, inf).ratio),
          "pressure: with no cap at either end every hard negative is in throughout");
    check(train::pressure_values(0.5, 0.25, 0.25, 1.0, inf, 400, 100).ratio == 1.0 &&
              train::pressure_values(0.5, 0.25, 0.25, 1.0, inf, 0, 100).ratio >= 1.0,
          "pressure: the ratio is never below 1");
    check(about(train::pressure_values(0.25, 0.4, 0.2, 2.0, 2.0, 10, 10).hn_alpha, 0.35, 1e-12),
          "pressure: the loss weight may also fall");
  }
}

void check_options() {
  {
    train::Options o;
    const std::vector<train::OptionSpec> specs = train::option_specs(o);
    check(specs.size() > 40 && specs[0].name == "h5" && specs[1].name == "config",
          "options: the dataset file and the config file head the table");
    std::set<std::string> names;
    bool tidy = true;
    for (const train::OptionSpec& spec : specs) {
      names.insert(spec.name);
      tidy = tidy && !spec.help.empty() && !spec.group.empty() && !contains(spec.name, "_") &&
             !contains(spec.key(), "-");
    }
    check(names.size() == specs.size() && tidy,
          "options: unique names with dashes, keys with underscores, help for each");
  }

  const auto apply = [](train::Options& o, const std::string& text,
                        const std::vector<std::string>& given_names = {}) {
    const std::vector<train::OptionSpec> specs = train::option_specs(o);
    std::vector<bool> given;
    for (const train::OptionSpec& spec : specs) {
      given.push_back(std::find(given_names.begin(), given_names.end(), spec.name) !=
                      given_names.end());
    }
    return train::apply_config(specs, given, text);
  };

  const std::string file = R"({
    "_comment": "what a hand-written file may hold",
    "h5": "data.h5",
    "epochs": 7,
    "batch-size": 16,
    "lr": "0.001",
    "lr_schedule": "constant",
    "imbalance_ratio": Infinity,
    "class_alpha": ["kite=2", "loop=0.5"],
    "class_alpha_auto": true,
    "amp": true,
    "input_size": 96,
    "hn_gamma": 4,
    "seed": 5,
    "workers": 3,
    "no_report": true,
    "report_thumbs": 12,
    "optuna": null,
    "smart": null,
    "ema": null,
    "crt_epochs": 0,
    "lr_cycle_epochs": 8,
    "weights": null,
    "patience": false,
    "out_dir": "runs/Infinity and NaN",
    "min_threshold": NaN,
    "config": "other.json"
  })";
  {
    train::Options o;
    const std::vector<std::string> notes = apply(o, file);
    check(o.h5 == "data.h5" && o.epochs == 7 && o.batch_size == 16 && o.lr == 0.001 &&
              o.lr_schedule == "constant" && o.amp && o.input_size == "96" && o.hn_gamma == 4.0 &&
              o.seed == 5,
          "config: values arrive, by either spelling of a key, numbers also as text");
    check(std::isinf(o.imbalance_ratio) && o.imbalance_ratio > 0,
          "config: Python's bare Infinity is read");
    check(o.class_alpha == (std::vector<std::string>{"kite=2", "loop=0.5"}),
          "config: a list of strings");
    check(o.class_alpha_auto == 0.999, "config: true for an option that may stand alone");
    check(o.threads == 3, "config: train.py's workers become the reader threads");
    check(o.weights.empty() && !o.patience && o.config.empty() && o.min_threshold == 0.0,
          "config: null, false for an optional number, NaN and the config key change nothing");
    check(o.out_dir == "runs/Infinity and NaN", "config: text is left as it is");
    check(notes.size() == 1 && contains(notes[0], "'no_report'") &&
              contains(notes[0], "passed over"),
          std::format("config: one note, for the train.py option that is set ({} notes)",
                      notes.size()));
  }
  {
    train::Options o;
    o.epochs = 2;
    o.threads = 1;
    (void)apply(o, file, {"epochs", "threads", "lr-schedule"});
    check(o.epochs == 2 && o.threads == 1 && o.lr_schedule == "cosine" && o.batch_size == 16,
          "config: what the command line gave wins over the file");
  }
  {
    train::Options o;
    (void)apply(o, R"({"imbalance_ratio": 3, "lr_min": 0, "class_alpha_auto": 0.9,
                       "display_channel": 2, "imbalance-ratio-start": null})");
    check(o.imbalance_ratio == 3.0 && o.lr_min == 0.0 && o.class_alpha_auto == 0.9 &&
              o.display_channel == 2,
          "config: optional numbers take a value");
    (void)apply(o, R"({"imbalance_ratio": "inf"})");
    check(std::isinf(o.imbalance_ratio), "config: \"inf\" as text");
  }

  const auto refused = [&](const std::string& text, std::string_view part) {
    train::Options o;
    expect_invalid("config " + text, [&] { (void)apply(o, text); }, part);
  };
  refused(R"({"nonsense": 1})", "--config: unknown option 'nonsense'");
  refused(R"({"epochs": "many"})", "'epochs' must be a whole number");
  refused(R"({"epochs": 2.5})", "'epochs' must be a whole number");
  refused(R"({"epochs": 99999999999})", "'epochs' is out of range");
  refused(R"({"epochs": true})", "'epochs' needs a value");
  refused(R"({"amp": 1})", "'amp' must be true or false");
  refused(R"({"arch": "vgg"})",
          "'arch' must be one of resnet18, resnet34, resnet50, tiny; got 'vgg'");
  refused(R"({"class_alpha": "kite=2"})", "'class_alpha' must be a list of strings");
  refused(R"({"class_alpha": [1]})", "'class_alpha' must be a list of strings");
  refused(R"({"lr": [1]})", "'lr' must be a number");
  refused(R"({"lr": "fast"})", "'lr' must be a number");
  refused(R"({"out_dir": true})", "'out_dir' must be a string");
  refused(R"({"batch_size": 8, "batch-size": 16})", "is given twice");
  refused(R"({"epochs": 3,})", "--config: not valid JSON");
  refused(R"([1, 2])", "the top level must be a JSON object");
  refused(R"({"freeze_epochs": true})", "'freeze_epochs' must be a whole number");
  refused(R"({"augment": "hflip"})", "'augment' must be a list of strings");
  refused(R"({"augment": [{"p": 1}]})", "'augment' must be a list of strings");
  refused(R"({"lr_cycle_epochs": true})", "'lr_cycle_epochs' needs a value");
  {
    train::Options o;
    const std::vector<train::OptionSpec> specs = train::option_specs(o);
    std::vector<bool> given(specs.size(), false);
    const auto index_of = [&specs](const std::string& name) {
      return static_cast<std::size_t>(
          std::find_if(specs.begin(), specs.end(),
                       [&](const train::OptionSpec& s) { return s.name == name; }) -
          specs.begin());
    };
    given[index_of("pressure-step")] = true;
    o.pressure_step = 0.4;
    (void)train::apply_config(specs, given, R"({
      "smart": true, "ema": true, "recall-first": true, "freeze_epochs": 2, "rescue": false,
      "pressure_step": 0.1, "keep_top_k": null, "crt_epochs": 3, "crt_lr": 0.001,
      "confidence_weight": 0.3, "confidence_curve": "power:2",
      "augment": ["hflip", {"name": "rotation", "degrees": 30, "p": 0.25}, "rot90:p=1"]})");
    check(o.smart == 3 && o.ema == 0.999 && o.recall_first == 3 && o.freeze_epochs == 2 &&
              !o.rescue && o.crt_epochs == 3 && o.crt_lr == 0.001 && o.confidence_weight == 0.3 &&
              o.confidence_curve == "power:2",
          "config: the options of smart mode, averaging, freezing and re-training arrive; true "
          "stands for a level or a decay left out");
    check(o.pressure_step == 0.4 && !o.keep_top_k, "config: the command line and null as before");
    check(o.augment == (std::vector<std::string>{"hflip", "rotation:degrees=30,p=0.25",
                                                 "rot90:p=1"}),
          "config: an augmentation as train.py's {\"name\": ...} object becomes NAME:KEY=VALUE");
    check(given[index_of("smart")] && given[index_of("rescue")] && given[index_of("augment")] &&
              given[index_of("pressure-step")] && !given[index_of("keep-top-k")] &&
              !given[index_of("epochs")],
          "config: what the file set counts as given - false included, null not");
  }

  {  // What a run writes is a config file that gives the same options back.
    train::Options o;
    (void)apply(o, file);
    train::resolve(o);
    const std::string dumped = train::dump_config(train::option_specs(o));
    const Json json = Json::parse(dumped);
    check(!json.contains("config") && json.at("h5") == "data.h5" && json.at("epochs") == 7 &&
              json.at("patience") == 10 && json.at("imbalance_ratio") == "inf" &&
              json.at("weights").is_null() && !json.contains("resume") &&
              !json.contains("dry_run") && !json.contains("_derived") &&
              json.at("display_channel").is_null() && json.at("class_alpha_auto") == 0.999 &&
              json.at("no_mining") == false && json.at("lr_min") == 0.001 / 25.0,
          "config: the written file has every option, resolved, and null for what is unset");
    train::Options again;
    const std::vector<std::string> notes = apply(again, dumped);
    train::resolve(again);
    check(notes.empty() && train::dump_config(train::option_specs(again)) == dumped,
          "config: reading the written file gives the same options");
  }

  {  // What a run worked out for itself - from its level, or from another
     // option - is said in its file, and worked out again by the run that
     // reads the file: the file with another level gives that level's run.
    const auto keys_of = [](const std::vector<train::OptionSpec>& specs,
                            const std::vector<bool>& given) {
      std::vector<std::string> keys;
      for (std::size_t i = 0; i < specs.size(); ++i) {
        if (given[i]) {
          keys.push_back(specs[i].key());
        }
      }
      return keys;
    };
    // A run as the command line and a file of its own gave it; `set` names
    // what the command line set, after the options were assigned.
    const auto run_of = [&](train::Options& o, const std::string& text,
                            const std::vector<std::string>& set) {
      const std::vector<train::OptionSpec> specs = train::option_specs(o);
      std::vector<bool> given;
      for (const train::OptionSpec& spec : specs) {
        given.push_back(std::find(set.begin(), set.end(), spec.name) != set.end());
      }
      (void)train::apply_config(specs, given, text);
      const std::vector<std::string> derived = train::resolve(o, keys_of(specs, given));
      return train::dump_config(specs, derived);
    };
    train::Options first;
    first.resume = "runs/earlier";
    const std::string written = run_of(
        first, R"({"h5": "data.h5", "smart": 3, "recall_first": 2, "lr": 0.001, "epochs": 7,
                   "hn_alpha": 0.2})",
        {"resume"});
    const Json json = Json::parse(written);
    const Json derived = json.value("_derived", Json::object());
    std::set<std::string> listed;
    for (const auto& [key, value] : derived.items()) {
      listed.insert(key);
    }
    check(listed == (std::set<std::string>{"hn_alpha_end", "imbalance_ratio_start", "rescue",
                                           "patience", "lr_min", "lr_cycle_epochs",
                                           "pressure_step", "max_rewinds", "keep_top_k",
                                           "rescue_ema"}) &&
              derived.at("lr_cycle_epochs") == json.at("lr_cycle_epochs") &&
              json.at("lr_cycle_epochs") == 10 && json.at("patience") == 5 &&
              json.at("epochs") == 7 && json.at("hn_alpha") == 0.2,
          "config: the written file lists what the run worked out, with its values, and not "
          "what it was given (" + derived.dump() + ")");
    check(!json.contains("resume"),
          "config: the checkpoint a run carried on from is not an option of the run");

    train::Options same;
    check(run_of(same, written, {}) == written,
          "config: the file read back as it is gives the same options, worked out the same");

    train::Options higher;
    higher.smart = 5;
    higher.lr = 0.01;
    (void)run_of(higher, written, {"smart", "lr"});
    check(higher.lr_cycle_epochs == 20 && higher.patience == 12 && higher.max_rewinds == 6 &&
              higher.keep_top_k == 8 && about(*higher.pressure_step, 0.10, 1e-12) &&
              about(*higher.lr_min, 0.01 / 100.0, 1e-15) && higher.epochs == 7 &&
              higher.hn_alpha == 0.2 && higher.recall_first == 2,
          "config: with another --smart level and rate, the file's worked-out values give way "
          "to that level's; what the file's run was given stays");

    Json edited = json;
    edited["patience"] = 99;
    train::Options by_hand;
    (void)run_of(by_hand, edited.dump(), {});
    check(by_hand.patience == 99 && by_hand.lr_cycle_epochs == 10,
          "config: a worked-out value changed in the file by hand is the person's, and kept");
  }

  {
    train::Options o;
    o.h5 = "data.h5";
    o.lr = 5e-4;
    train::resolve(o);
    check(o.epochs == 50 && o.patience == 10 && about(*o.lr_min, 2e-5, 1e-15),
          "options: epochs, patience and lr-min get their defaults");
    o.epochs = 3;
    o.patience = 0;
    o.lr_min = 0.0;
    train::resolve(o);
    check(o.epochs == 3 && o.patience == 0 && o.lr_min == 0.0,
          "options: what is set is left alone");
  }
  // ---- what --smart and --recall-first fill in
  {
    train::Options o;
    train::resolve(o);
    check(o.lr_cycle_epochs == 10 && o.pressure_step == 0.25 && o.max_rewinds == 3 &&
              o.keep_top_k == 3 && o.rescue_ema == 0.5 && !o.rescue && o.ramp_epochs == 0 &&
              !o.hn_alpha_end && !o.imbalance_ratio_start && o.hn_alpha == 0.25,
          "options: without --smart the controller's options still have values, and nothing "
          "ramps");
    struct Level {
      int epochs, cycle;
      double divisor, step;
      int rewinds, top_k;
      bool rescue;
      double rescue_ema;
      int patience;
    };
    const std::array<Level, 5> levels{{{30, 3, 10.0, 0.5, 1, 2, false, 0.5, 3},
                                       {50, 6, 20.0, 0.35, 2, 3, false, 0.5, 4},
                                       {80, 10, 25.0, 0.25, 3, 3, true, 0.5, 5},
                                       {150, 15, 50.0, 0.15, 4, 5, true, 0.6, 8},
                                       {300, 20, 100.0, 0.10, 6, 8, true, 0.7, 12}}};
    bool presets = true;
    for (int level = 1; level <= 5; ++level) {
      const Level& want = levels[static_cast<std::size_t>(level - 1)];
      train::Options s;
      s.smart = level;
      s.lr = 1e-3;
      train::resolve(s);
      presets = presets && s.epochs == want.epochs && s.lr_cycle_epochs == want.cycle &&
                about(*s.lr_min, 1e-3 / want.divisor, 1e-15) && s.pressure_step == want.step &&
                s.max_rewinds == want.rewinds && s.keep_top_k == want.top_k &&
                s.rescue == want.rescue && s.rescue_ema == want.rescue_ema &&
                s.patience == want.patience;
      const train::SmartPreset& preset = train::smart_preset(level);
      presets = presets && preset.epochs == want.epochs && preset.patience == want.patience;
    }
    check(presets, "options: --smart 1 to 5 preset the epochs, the cycle, lr-min, the step, the "
                   "rewinds, the snapshots, rescue and patience");

    train::Options own;
    own.smart = 4;
    own.epochs = 12;
    own.patience = 2;
    own.lr_min = 1e-6;
    own.lr_cycle_epochs = 4;
    own.pressure_step = 0.2;
    own.max_rewinds = 0;
    own.keep_top_k = 1;
    own.rescue_ema = 0.1;
    train::resolve(own, {"rescue"});
    check(own.epochs == 12 && own.patience == 2 && own.lr_min == 1e-6 && own.lr_cycle_epochs == 4 &&
              own.pressure_step == 0.2 && own.max_rewinds == 0 && own.keep_top_k == 1 &&
              own.rescue_ema == 0.1 && !own.rescue,
          "options: what the person set stands against the level - rescue switched off too");

    struct Ramp {
      int epochs;
      double alpha;
      std::optional<double> ratio_start;
    };
    const std::array<Ramp, 5> ramps{{{3, 0.15, std::nullopt}, {6, 0.10, 2.0}, {12, 0.05, 1.0},
                                     {20, 0.02, 1.0}, {35, 0.01, 1.0}}};
    bool ramp_presets = true;
    for (int level = 1; level <= 5; ++level) {
      const Ramp& want = ramps[static_cast<std::size_t>(level - 1)];
      train::Options r;
      r.recall_first = level;
      train::resolve(r);
      ramp_presets = ramp_presets && r.ramp_epochs == want.epochs && r.hn_alpha == want.alpha &&
                     r.hn_alpha_end == 0.25 && r.imbalance_ratio_start == want.ratio_start;
    }
    check(ramp_presets, "options: --recall-first 1 to 5 preset the ramp's length, the starting "
                        "loss weight of hard_negative, its end of 0.25 and the starting ratio");
    train::Options mine;
    mine.recall_first = 3;
    mine.hn_alpha = 0.2;
    mine.ramp_epochs = 4;
    mine.hn_alpha_end = 0.6;
    mine.imbalance_ratio_start = 5.0;
    train::resolve(mine, {"hn_alpha", "ramp_epochs", "hn_alpha_end", "imbalance_ratio_start"});
    check(mine.hn_alpha == 0.2 && mine.ramp_epochs == 4 && mine.hn_alpha_end == 0.6 &&
              mine.imbalance_ratio_start == 5.0,
          "options: what the person set stands against --recall-first");
    train::Options both;
    both.smart = 2;
    both.recall_first = 4;
    train::resolve(both);
    check(both.ramp_epochs == 0 && both.hn_alpha == 0.02 && both.hn_alpha_end == 0.25 &&
              both.imbalance_ratio_start == 1.0 && both.epochs == 50,
          "options: with --smart, --recall-first gives the ends of the pressure and no ramp");
  }

  const auto invalid = [](const std::string& part, const std::function<void(train::Options&)>& set) {
    train::Options o;
    set(o);
    expect_invalid("options: " + part, [&] { train::resolve(o); }, part);
  };
  const double inf = std::numeric_limits<double>::infinity();
  invalid("--arch must be one of", [](train::Options& o) { o.arch = "vgg"; });
  invalid("--lr-schedule must be one of", [](train::Options& o) { o.lr_schedule = "step"; });
  invalid("--optimizer must be one of", [](train::Options& o) { o.optimizer = "adam"; });
  invalid("--device must be one of", [](train::Options& o) { o.device = "gpu"; });
  invalid("--recall-agg must be one of", [](train::Options& o) { o.recall_agg = "mean"; });
  invalid("--threshold-mode must be one of", [](train::Options& o) { o.threshold_mode = "x"; });
  invalid("--epochs must be at least 1", [](train::Options& o) { o.epochs = 0; });
  invalid("--batch-size must be 2 to 65536", [](train::Options& o) { o.batch_size = 1; });
  invalid("--lr must be a positive number", [](train::Options& o) { o.lr = 0.0; });
  invalid("--lr must be a positive number", [=](train::Options& o) { o.lr = inf; });
  invalid("--lr-min must not be negative", [](train::Options& o) { o.lr_min = -1e-6; });
  invalid("--warmup-epochs must not be negative", [](train::Options& o) { o.warmup_epochs = -1; });
  invalid("--weight-decay must not be negative", [](train::Options& o) { o.weight_decay = -1.0; });
  invalid("--momentum must be in [0, 1)", [](train::Options& o) { o.momentum = 1.0; });
  invalid("--seed must not be negative", [](train::Options& o) { o.seed = -1; });
  invalid("--threads must be 0 to 256", [](train::Options& o) { o.threads = 257; });
  invalid("--patience must not be negative", [](train::Options& o) { o.patience = -1; });
  invalid("--save-every must be at least 1", [](train::Options& o) { o.save_every = 0; });
  invalid("--target-recall must be in (0, 1]", [](train::Options& o) { o.target_recall = 0.0; });
  invalid("--target-recall must be in (0, 1]", [](train::Options& o) { o.target_recall = 1.01; });
  invalid("--min-threshold must be in [0, 1)", [](train::Options& o) { o.min_threshold = 1.0; });
  invalid("--per-class-min-count must not be negative",
          [](train::Options& o) { o.per_class_min_count = -1; });
  invalid("--class-alpha-auto: BETA must be in [0, 1)",
          [](train::Options& o) { o.class_alpha_auto = 1.0; });
  invalid("--imbalance-ratio must be at least 1",
          [](train::Options& o) { o.imbalance_ratio = 0.5; });
  invalid("--imbalance-ratio must be at least 1",
          [=](train::Options& o) { o.imbalance_ratio = -inf; });
  invalid("--focal-gamma must not be negative", [](train::Options& o) { o.focal_gamma = -0.5; });
  invalid("--hn-alpha must not be negative", [](train::Options& o) { o.hn_alpha = -0.1; });
  invalid("--hn-gamma must not be negative", [](train::Options& o) { o.hn_gamma = -1.0; });
  invalid("--hn-margin must be in [0, 1)", [](train::Options& o) { o.hn_margin = 1.0; });
  invalid("--logit-adjust must not be negative", [](train::Options& o) { o.logit_adjust = -1.0; });
  invalid("--mined-export must not be negative", [](train::Options& o) { o.mined_export = -1; });
  invalid("--mining-random-frac must be in [0, 1]",
          [](train::Options& o) { o.mining_random_frac = 1.5; });
  invalid("--display-channel must not be negative",
          [](train::Options& o) { o.display_channel = -1; });

  invalid("--smart and --ramp-epochs cannot be combined", [](train::Options& o) {
    o.smart = 2;
    o.ramp_epochs = 3;
  });
  invalid("--rescue needs --smart", [](train::Options& o) { o.rescue = true; });
  invalid("--smart: the level must be 1 to 5, got 6", [](train::Options& o) { o.smart = 6; });
  invalid("--smart: the level must be 1 to 5, got 0", [](train::Options& o) { o.smart = 0; });
  invalid("--recall-first: the level must be 1 to 5, got 9",
          [](train::Options& o) { o.recall_first = 9; });
  invalid("--ema: the decay must be in (0, 1)", [](train::Options& o) { o.ema = 1.0; });
  invalid("--ema: the decay must be in (0, 1)", [](train::Options& o) { o.ema = 0.0; });
  invalid("--freeze-epochs must not be negative", [](train::Options& o) { o.freeze_epochs = -1; });
  invalid("--confidence-weight: MIN must be in [0, 1]",
          [](train::Options& o) { o.confidence_weight = 1.5; });
  invalid("--confidence-curve needs --confidence-weight",
          [](train::Options& o) { o.confidence_curve = "power:2"; });
  invalid("--confidence-train-only needs --confidence-weight",
          [](train::Options& o) { o.confidence_train_only = true; });
  invalid("--confidence-curve: ", [](train::Options& o) {
    o.confidence_weight = 0.5;
    o.confidence_curve = "wavy";
  });
  invalid("--ramp-epochs must not be negative", [](train::Options& o) { o.ramp_epochs = -1; });
  invalid("--hn-alpha-end must not be negative", [](train::Options& o) { o.hn_alpha_end = -0.1; });
  invalid("--imbalance-ratio-start must be at least 1",
          [](train::Options& o) { o.imbalance_ratio_start = 0.5; });
  invalid("--lr-cycle-epochs must be at least 1", [](train::Options& o) { o.lr_cycle_epochs = 0; });
  invalid("--pressure-step must be in (0, 1]", [](train::Options& o) { o.pressure_step = 0.0; });
  invalid("--pressure-step must be in (0, 1]", [](train::Options& o) { o.pressure_step = 1.5; });
  invalid("--max-rewinds must not be negative", [](train::Options& o) { o.max_rewinds = -1; });
  invalid("--keep-top-k must not be negative", [](train::Options& o) { o.keep_top_k = -1; });
  invalid("--rescue-alpha-max must be at least 1",
          [](train::Options& o) { o.rescue_alpha_max = 0.5; });
  invalid("--rescue-oversample-max must be 1 to 1000",
          [](train::Options& o) { o.rescue_oversample_max = 0; });
  invalid("--rescue-ema must be in [0, 1)", [](train::Options& o) { o.rescue_ema = 1.0; });
  invalid("--crt-epochs must not be negative", [](train::Options& o) { o.crt_epochs = -1; });
  invalid("--crt-lr must be a positive number", [](train::Options& o) { o.crt_lr = 0.0; });
  invalid("--augment: unknown augmentation 'blur'",
          [](train::Options& o) { o.augment = {"hflip", "blur"}; });
  {
    train::Options o;
    o.confidence_weight = 0.0;
    o.confidence_curve = "step:4";
    o.confidence_train_only = true;
    o.ema = 0.5;
    o.crt_epochs = 2;
    o.crt_lr = 1e-4;
    o.augment = {"hflip", "rotation:degrees=5"};
    train::resolve(o);
    check(o.confidence_weight == 0.0 && o.crt_lr == 1e-4, "options: those values at their edges pass");
  }
}

// ======================================================================================
// runs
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

// What the kit says of a dataset it wrote: model_cases.json's entry for the
// case of that name, train_cases.json's for train_mined.h5.
Json model_case(const Paths& paths, const std::string& name) {
  const Json cases = Json::parse(read_text(paths.fixtures / "model_cases.json"));
  for (const Json& entry : cases.at("cases")) {
    if (entry.at("name") == name) {
      return entry;
    }
  }
  throw std::runtime_error("model_cases.json has no case " + name);
}

Json mined_case(const Paths& paths) {
  return Json::parse(read_text(paths.fixtures / "train_cases.json")).at("mined");
}

// The training split's two sides as the kit counted them (rows not removed).
struct TrainSplit {
  std::int64_t genuine = 0;
  std::int64_t negatives = 0;

  explicit TrainSplit(const Json& facts)
      : genuine(facts.at("train_genuine").get<std::int64_t>()),
        negatives(facts.at("train_hard_negatives").get<std::int64_t>()) {}

  // How a run announces them, and the hard negatives an epoch draws at an
  // imbalance ratio (all of them without a cap).
  [[nodiscard]] std::string line() const {
    return std::format("  train: {} genuine, {} hard negatives\n", genuine, negatives);
  }
  [[nodiscard]] std::int64_t budget(double ratio) const {
    if (std::isinf(ratio)) {
      return negatives;
    }
    return std::min<std::int64_t>(negatives, std::llround(ratio * static_cast<double>(genuine)));
  }
  [[nodiscard]] std::string draw(double ratio) const {
    return std::format("epoch draw: {} genuine + {} of {} hard negatives", genuine, budget(ratio),
                       negatives);
  }
};

// BatchNorm's running mean, variance and step count, which follow the data
// rather than being trained.
bool is_statistic(const std::string& name) {
  return contains(name, "running_") || contains(name, "num_batches_tracked");
}

// A network as the kit describes it (torchvision's names, the kit's own
// list of them): its tensors, how many an optimizer trains, how many
// statistics, and the parameters before the final layer.
struct Layout {
  std::set<std::string> names;
  std::size_t trained = 0;
  std::size_t statistics = 0;
  std::int64_t backbone_parameters = 0;
  std::int64_t parameters = 0;
};

Layout layout_of(const std::string& arch, std::int64_t outputs, std::int64_t in_channels) {
  mic::kit::Random rng(0);
  Layout layout;
  for (const auto& [name, tensor] :
       mic::kit::initial_resnet(arch, outputs, in_channels, /*counters=*/true, rng)) {
    layout.names.insert(name);
    if (is_statistic(name)) {
      ++layout.statistics;
      continue;
    }
    ++layout.trained;
    layout.parameters += tensor.elements();
    layout.backbone_parameters += name.starts_with("fc.") ? 0 : tensor.elements();
  }
  return layout;
}

// The tiny network nearly every run trains, for three-channel images of four
// classes (only the sizes of conv1 and fc change with those).
const Layout& tiny_layout() {
  static const Layout layout = layout_of("tiny", 4, 3);
  return layout;
}

// "0.1 M parameters", as a run counts them.
std::string millions(std::int64_t parameters) {
  return std::format("{:.1f} M parameters", static_cast<double>(parameters) / 1e6);
}

std::set<std::string> names_of(const std::vector<ckpt::Array>& arrays) {
  std::set<std::string> names;
  for (const ckpt::Array& array : arrays) {
    names.insert(array.name);
  }
  return names;
}

// A CSV file whose fields hold no line breaks.
struct Table {
  std::vector<std::string> header;
  std::vector<std::vector<std::string>> rows;

  [[nodiscard]] std::size_t column(const std::string& name) const {
    const auto found = std::find(header.begin(), header.end(), name);
    if (found == header.end()) {
      throw std::runtime_error("no column '" + name + "'");
    }
    return static_cast<std::size_t>(found - header.begin());
  }
  [[nodiscard]] const std::string& cell(std::size_t row, const std::string& name) const {
    return rows.at(row).at(column(name));
  }
  [[nodiscard]] double number(std::size_t row, const std::string& name) const {
    return std::stod(cell(row, name));
  }
};

// One line's fields; a field in double quotes may hold commas, and a quote
// written twice.
std::vector<std::string> split_fields(const std::string& line) {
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

Table read_csv(const fs::path& path) {
  Table table;
  const std::vector<std::string> lines = split_lines(read_text(path));
  if (lines.empty()) {
    throw std::runtime_error(to_utf8(path) + " is empty");
  }
  table.header = split_fields(lines[0]);
  for (std::size_t i = 1; i < lines.size(); ++i) {
    table.rows.push_back(split_fields(lines[i]));
  }
  return table;
}

const std::string kMetricsHeader =
    "epoch,train_loss,threshold,threshold_mode,thr_min,thr_max,target_met,recall,recall_agg,"
    "specificity,max_recall,auroc,hn_alpha,imbalance_ratio,ramp_progress,pressure,cycle,event,"
    "lr,epoch_time_s,recall_weighted";
const std::string kClassHeader =
    "epoch,class,threshold,recall,predicted_n,accepted_n,fallback,alpha,repeat";
const std::string kMinedHeader = "rank,h5_row,train_index,difficulty,seen";

// What every run in this file is given: no progress line, two reader threads;
// on the CPU, the tiny network (one run of a ResNet-18 replaces --arch).
const std::vector<std::string> kQuiet{"--no-progress", "--threads", "2"};
const std::vector<std::string> kCpu{"--no-progress", "--threads", "2", "--device", "cpu",
                                    "--arch",        "tiny"};

// The arguments with one option's value replaced, or the option added.
std::vector<std::string> with_option(std::vector<std::string> arguments,
                                     const std::string& option, const std::string& value) {
  for (std::size_t i = 0; i + 1 < arguments.size(); ++i) {
    if (arguments[i] == option) {
      arguments[i + 1] = value;
      return arguments;
    }
  }
  arguments.push_back(option);
  arguments.push_back(value);
  return arguments;
}

std::string tail(const std::string& text, std::size_t length = 300) {
  const std::string trim = trimmed(text);
  return trim.substr(trim.size() > length ? trim.size() - length : 0);
}

// Runs `mic train` and expects it to succeed.
Run train_run(const std::string& label, const std::vector<std::string>& arguments) {
  Run done = run_cli(with({"train"}, arguments));
  ++checks;
  if (done.code != 0) {
    fail(std::format("{}: mic train exited {} ({})", label, done.code,
                     tail(done.err.empty() ? done.out : done.err)));
  }
  return done;
}

std::vector<std::string> role_files(const fs::path& dir, std::string_view role) {
  std::vector<std::string> names;
  std::error_code error;
  for (const fs::directory_entry& entry : fs::directory_iterator(dir, error)) {
    const std::string name = to_utf8(entry.path().filename());
    if (name.starts_with(std::string(role) + "_") && name.ends_with(".ckpt.h5")) {
      names.push_back(name);
    }
  }
  std::sort(names.begin(), names.end());
  return names;
}

// "best_e0005_rec0.8111_spec1.0000_20261219T010624Z.ckpt.h5" -> 5
int epoch_in(const std::string& name) {
  static const std::regex pattern(R"(_e(\d+)_)");
  std::smatch match;
  return std::regex_search(name, match, pattern) ? std::stoi(match[1].str()) : -1;
}

// The same name without the time it was written at.
std::string without_stamp(const std::string& name) {
  static const std::regex pattern(R"(_\d{8}T\d{6}Z\.ckpt\.h5$)");
  return std::regex_replace(name, pattern, "");
}

std::size_t epoch_lines(const std::string& out) {
  static const std::regex pattern(R"(^epoch +\d+  loss )");
  std::size_t count = 0;
  for (const std::string& line : split_lines(out)) {
    count += std::regex_search(line, pattern) ? 1 : 0;
  }
  return count;
}

const ckpt::Array* array_named(const std::vector<ckpt::Array>& arrays, const std::string& name) {
  const auto found = std::find_if(arrays.begin(), arrays.end(),
                                  [&](const ckpt::Array& a) { return a.name == name; });
  return found == arrays.end() ? nullptr : &*found;
}

std::vector<float> floats_of(const ckpt::Array& array) {
  std::vector<float> values(array.data.size() / sizeof(float));
  std::memcpy(values.data(), array.data.data(), values.size() * sizeof(float));
  return values;
}

// Whether two lists of arrays are the same tensors, bit for bit.
bool same_arrays(const std::vector<ckpt::Array>& a, const std::vector<ckpt::Array>& b,
                 std::string* first_difference = nullptr) {
  if (a.size() != b.size()) {
    if (first_difference != nullptr) {
      *first_difference = std::format("{} arrays against {}", a.size(), b.size());
    }
    return false;
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].name != b[i].name || a[i].shape != b[i].shape || a[i].type != b[i].type ||
        a[i].data != b[i].data) {
      if (first_difference != nullptr) {
        *first_difference = a[i].name;
      }
      return false;
    }
  }
  return true;
}

// What a finished run directory holds, whatever the options were.
struct RunDir {
  fs::path dir;
  std::string best;  // file names
  std::string last;
  Table metrics;
  Table classes;
  Json config;
  bool complete = false;

  [[nodiscard]] std::string best_path() const { return to_utf8(dir / mic::util::to_path(best)); }
  [[nodiscard]] std::string last_path() const { return to_utf8(dir / mic::util::to_path(last)); }
};

RunDir read_run(const std::string& label, const fs::path& dir, std::size_t epochs,
                std::size_t genuine_classes, int first_epoch = 0) {
  RunDir run;
  run.dir = dir;
  const std::vector<std::string> best = role_files(dir, "best");
  const std::vector<std::string> last = role_files(dir, "last");
  check(best.size() == 1 && last.size() == 1,
        std::format("{}: one best and one last checkpoint ({} and {})", label, best.size(),
                    last.size()));
  bool leftovers = false;
  std::error_code error;
  for (const fs::directory_entry& entry : fs::directory_iterator(dir, error)) {
    leftovers = leftovers || contains(to_utf8(entry.path().filename()), ".tmp");
  }
  check(!leftovers, label + ": no temporary file is left");
  if (best.size() != 1 || last.size() != 1) {
    return run;
  }
  run.best = best[0];
  run.last = last[0];
  try {
    run.metrics = read_csv(dir / "metrics.csv");
    run.classes = read_csv(dir / "class_thresholds.csv");
    run.config = Json::parse(read_text(dir / "config.json"));
  } catch (const std::exception& problem) {
    fail(std::format("{}: {}", label, problem.what()));
    return run;
  }
  check(join(run.metrics.header, ",") == kMetricsHeader, label + ": the columns of metrics.csv");
  check(join(run.classes.header, ",") == kClassHeader,
        label + ": the columns of class_thresholds.csv");
  bool shaped = run.metrics.rows.size() == epochs;
  for (std::size_t r = 0; r < run.metrics.rows.size(); ++r) {
    shaped = shaped && run.metrics.rows[r].size() == run.metrics.header.size() &&
             run.metrics.rows[r][0] == std::to_string(first_epoch + static_cast<int>(r));
  }
  check(shaped, std::format("{}: metrics.csv has one full row for each of {} epochs ({} rows)",
                            label, epochs, run.metrics.rows.size()));
  bool class_shaped = run.classes.rows.size() == epochs * genuine_classes;
  for (const std::vector<std::string>& row : run.classes.rows) {
    class_shaped = class_shaped && row.size() == run.classes.header.size();
  }
  check(class_shaped,
        std::format("{}: class_thresholds.csv has a row per genuine class and epoch ({} rows)",
                    label, run.classes.rows.size()));
  check(run.config.is_object() && !run.config.contains("config") &&
            !run.config.contains("dry_run"),
        label + ": config.json is an object of options");
  // The summary must be what the directory's own files say.
  try {
    const Json result = Json::parse(read_text(dir / "result.json"));
    const int best_epoch = epoch_in(run.best);
    bool agrees = result.at("best_checkpoint") == run.best &&
                  result.at("best_epoch") == best_epoch &&
                  result.at("last_epoch") == first_epoch + static_cast<int>(epochs) - 1 &&
                  result.at("epochs_run").is_number_integer() &&
                  result.at("epochs_run").get<int>() >= 0 &&
                  result.at("epochs_run").get<int>() <= static_cast<int>(epochs) &&
                  result.at("stopped_early").is_boolean() &&
                  about(result.at("threshold").get<double>(),
                        ckpt::load(run.best_path(), false).meta.threshold, 1e-12);
    const auto row = static_cast<std::size_t>(std::max(best_epoch - first_epoch, 0));
    if (agrees && shaped && best_epoch >= first_epoch && row < run.metrics.rows.size()) {
      agrees = result.at("target_met") == (run.metrics.cell(row, "target_met") == "1") &&
               about(result.at("recall").get<double>(), run.metrics.number(row, "recall"), 1e-6);
      if (agrees && result.at("specificity").is_number()) {
        agrees = about(result.at("specificity").get<double>(),
                       run.metrics.number(row, "specificity"), 1e-6);
      }
    }
    check(agrees, std::format("{}: result.json names the best checkpoint, its epoch's scores "
                              "and the last epoch ({})", label, result.dump()));
  } catch (const std::exception& problem) {
    fail(std::format("{}: result.json: {}", label, problem.what()));
  }
  run.complete = shaped && class_shaped && run.config.is_object();
  return run;
}

// result.json of a run directory.
Json result_of(const fs::path& dir) {
  try {
    return Json::parse(read_text(dir / "result.json"));
  } catch (const std::exception&) {
    return Json::object();
  }
}

// The epoch the log says is the best: the first with the highest rank.
int best_epoch_by_log(const Table& metrics) {
  int best = -1;
  train::SelectionKey best_key{};
  for (std::size_t r = 0; r < metrics.rows.size(); ++r) {
    const train::SelectionKey key =
        train::selection_key(metrics.cell(r, "target_met") == "1",
                             metrics.number(r, "specificity"), metrics.number(r, "recall"));
    if (best < 0 || key > best_key) {
      best = std::stoi(metrics.cell(r, "epoch"));
      best_key = key;
    }
  }
  return best;
}

// The rows of a table with one column left out.
std::vector<std::string> rows_without(const Table& table, const std::string& column) {
  const std::size_t skip = table.column(column);
  std::vector<std::string> rows;
  for (const std::vector<std::string>& row : table.rows) {
    std::string text;
    for (std::size_t c = 0; c < row.size(); ++c) {
      if (c != skip) {
        text += row[c] + ",";
      }
    }
    rows.push_back(text);
  }
  return rows;
}

double number_after(const std::string& text, const std::string& pattern) {
  const std::regex expression(pattern);
  std::smatch match;
  if (!std::regex_search(text, match, expression)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return std::stod(match[1].str());
}

// What `mic info` says of the machine: whether CUDA is there, and how many
// threads the network's arithmetic runs on.
struct Machine {
  bool cuda = false;
  std::string threads;
};

Machine machine() {
  const Run info = run_cli({"info"});
  static const std::regex cuda_line(R"(CUDA\s+available)");
  static const std::regex threads_line(R"(CPU threads\s+(\d+))");
  Machine found;
  for (const std::string& line : split_lines(info.out)) {
    found.cuda = found.cuda || std::regex_search(line, cuda_line,
                                                 std::regex_constants::match_continuous);
    std::smatch match;
    if (std::regex_search(line, match, threads_line)) {
      found.threads = match[1].str();
    }
  }
  return found;
}

// Sets MIC_WEIGHTS_DIR for this process; an empty path takes it away.
void set_weights_dir(const fs::path& folder) {
#ifdef _WIN32
  _wputenv_s(L"MIC_WEIGHTS_DIR", folder.wstring().c_str());
#else
  if (folder.empty()) {
    unsetenv("MIC_WEIGHTS_DIR");
  } else {
    setenv("MIC_WEIGHTS_DIR", folder.c_str(), 1);
  }
#endif
}

class WorkingDirectory {
 public:
  explicit WorkingDirectory(const fs::path& to) : previous_(fs::current_path()) {
    fs::current_path(to);
  }
  ~WorkingDirectory() {
    std::error_code error;
    fs::current_path(previous_, error);
  }
  WorkingDirectory(const WorkingDirectory&) = delete;
  WorkingDirectory& operator=(const WorkingDirectory&) = delete;

 private:
  fs::path previous_;
};

// ---- a run from random weights, and everything it leaves -------------------------------

void check_base_run(const Paths& paths) {
  const std::string label = "base run";
  const Json facts = model_case(paths, "rgb8_native");
  const std::string h5 = paths.file(facts.at("dataset").get<std::string>());
  const TrainSplit split(facts);
  const Layout& tiny = tiny_layout();
  const fs::path dir = paths.dir("base");
  const Run done = train_run(
      label, with({h5, "--out-dir", to_utf8(dir), "--no-pretrained", "--input-size", "native",
                   "--epochs", "8", "--batch-size", "32", "--target-recall", "0.8",
                   "--recall-agg", "macro", "--seed", "1"},
                  kCpu));
  for (const std::string& part :
       {std::string("dataset: ") + h5, split.line(),
        std::string("  images: 3-channel uint8 -> 3-channel model input\n"),
        std::format("  input size: {}x{} native (no resize)\n", facts.at("height").get<int>(),
                    facts.at("width").get<int>()),
        "model: tiny, " + millions(tiny.parameters) + ", on cpu\n",
        std::string("  random initial weights (--no-pretrained)\n"),
        std::string("classifier bias initialised to the sampling prior: alpha "),
        split.draw(std::numeric_limits<double>::infinity()) + "\n",
        std::string("mined hard negatives: the "),
        std::string("done. checkpoints and metrics.csv in ")}) {
    check(contains(done.out, part), std::format("{}: the output has '{}'", label, trimmed(part)));
  }
  check(epoch_lines(done.out) == 8, label + ": a line for each of 8 epochs");
  check(done.err.empty(), label + ": nothing on stderr with --no-progress");
  check(!contains(done.out, "\r"), label + ": no carriage return in the output");

  const RunDir run = read_run(label, dir, 8, 3);
  if (!run.complete) {
    return;
  }
  const Json& config = run.config;
  check(config.at("h5") == h5 && config.at("epochs") == 8 && config.at("patience") == 10 &&
            config.at("batch_size") == 32 && config.at("imbalance_ratio") == "inf" &&
            config.at("weights").is_null() && config.at("no_pretrained") == true &&
            config.at("out_dir") == to_utf8(dir) && config.at("seed") == 1 &&
            about(config.at("lr_min").get<double>(), 3e-4 / 25.0, 1e-12),
        label + ": config.json holds the options the run used");

  // The log, column by column.
  const Table& metrics = run.metrics;
  train::LrSchedule schedule;
  schedule.epochs = 8;
  bool rates = true;
  bool constants = true;
  bool finite = true;
  for (std::size_t r = 0; r < metrics.rows.size(); ++r) {
    rates = rates && metrics.cell(r, "lr") ==
                         std::format("{:.3e}", train::scheduled_lr(schedule, static_cast<int>(r)));
    constants = constants && metrics.cell(r, "threshold_mode") == "global" &&
                metrics.cell(r, "recall_agg") == "macro" && metrics.cell(r, "hn_alpha") == "0.2500" &&
                metrics.cell(r, "imbalance_ratio") == "inf" &&
                metrics.cell(r, "thr_min") == metrics.cell(r, "threshold") &&
                metrics.cell(r, "thr_max") == metrics.cell(r, "threshold") &&
                metrics.cell(r, "recall_weighted") == "0" &&
                metrics.cell(r, "ramp_progress") == "0" && metrics.cell(r, "event").empty();
    for (const std::string column : {"train_loss", "recall", "specificity", "auroc", "max_recall"}) {
      const double value = metrics.number(r, column);
      finite = finite && std::isfinite(value) && value >= 0.0;
    }
  }
  check(rates, label + ": the lr column is the cosine schedule with one warm-up epoch");
  check(metrics.cell(0, "lr") == "1.500e-04" && metrics.cell(1, "lr") == "3.000e-04" &&
            metrics.cell(7, "lr") == "1.200e-05",
        std::format("{}: the rate warms up at half, starts at --lr and ends at --lr / 25 ({}, {}, {})",
                    label, metrics.cell(0, "lr"), metrics.cell(1, "lr"), metrics.cell(7, "lr")));
  check(constants, label + ": the columns that do not change");
  check(finite, label + ": losses and scores are finite");

  // It learned: the first epoch scores about as chance would (one class
  // found, no hard negative turned away), the best well above it. Over seeds
  // 1 to 8 the loss ended at a fifth to a quarter of where it began, and the
  // best epoch had a specificity of 0.83 to 0.98 at the target and a ROC
  // area of 0.90 to 0.95, up from 0.32 to 0.68 after the first epoch.
  const int best_epoch = best_epoch_by_log(metrics);
  const auto best_row = static_cast<std::size_t>(best_epoch);
  check(metrics.number(7, "train_loss") < 0.5 * metrics.number(0, "train_loss"),
        std::format("{}: the loss falls ({} to {})", label, metrics.cell(0, "train_loss"),
                    metrics.cell(7, "train_loss")));
  check(metrics.cell(best_row, "target_met") == "1" && metrics.number(best_row, "recall") >= 0.8,
        label + ": the best epoch meets the recall target");
  check(metrics.number(best_row, "specificity") >= 0.6 &&
            metrics.number(best_row, "auroc") >= 0.85 &&
            metrics.number(best_row, "auroc") >= metrics.number(0, "auroc") + 0.15,
        std::format("{}: the best epoch rejects hard negatives (specificity {}, AUROC {} against "
                    "{} after the first epoch)", label, metrics.cell(best_row, "specificity"),
                    metrics.cell(best_row, "auroc"), metrics.cell(0, "auroc")));

  // The best checkpoint is the epoch the log ranks first, and its line is
  // the last one marked.
  check(epoch_in(run.best) == best_epoch,
        std::format("{}: the best checkpoint is of epoch {} (the log's best is {})", label,
                    epoch_in(run.best), best_epoch));
  check(epoch_in(run.last) == 7, label + ": the last checkpoint is of the final epoch");
  int last_marked = -1;
  int line_index = 0;
  for (const std::string& line : split_lines(done.out)) {
    if (line.starts_with("epoch ") && contains(line, "  loss ")) {
      if (line.ends_with(" *")) {
        last_marked = line_index;
      }
      ++line_index;
    }
  }
  check(last_marked == best_epoch, label + ": the last line marked * is the best epoch's");

  const ckpt::Checkpoint best = ckpt::load(run.best_path(), true, true);
  const ckpt::Checkpoint last = ckpt::load(run.last_path(), true, true);
  const ckpt::Meta& meta = best.meta;
  check(best.kind == ckpt::Kind::checkpoint && meta.arch == "tiny" &&
            meta.classes == facts.at("classes").get<std::vector<std::string>>() &&
            meta.outputs == 4 && meta.in_channels == 3 &&
            meta.input_height == facts.at("height").get<std::int64_t>() &&
            meta.input_width == facts.at("width").get<std::int64_t>() && !meta.imagenet_norm &&
            meta.epoch == best_epoch && meta.threshold_mode == "global" &&
            meta.recall_agg == "macro",
        label + ": the best checkpoint describes the network and the epoch");
  check(about(meta.threshold, metrics.number(best_row, "threshold"), 1e-6),
        label + ": its threshold is the one the log has for that epoch");
  check(best.training.empty() && !best.has_training && best.selftest.has_value() &&
            names_of(best.model) == tiny.names,
        label + ": the best checkpoint has the weights and a self-test, no training state");
  check(last.has_training && last.meta.epoch == 7 && names_of(last.model) == tiny.names,
        label + ": the last checkpoint has training state");
  {
    std::size_t optimizer_arrays = 0;
    bool all_float = true;
    for (const ckpt::Array& array : last.training) {
      if (array.name.starts_with("optimizer.")) {
        ++optimizer_arrays;
        all_float = all_float && array.type == ckpt::ElementType::float32;
      }
    }
    // Three AdamW tensors for each trained one.
    check(optimizer_arrays == 3 * tiny.trained && all_float,
          std::format("{}: the training state has AdamW's tensors ({} for {} trained ones)", label,
                      optimizer_arrays, tiny.trained));
    const ckpt::Array* const scores = array_named(last.training, "miner.scores");
    const ckpt::Array* const seen = array_named(last.training, "miner.seen");
    const std::vector<std::int64_t> samples{split.genuine + split.negatives};
    check(scores != nullptr && seen != nullptr && scores->shape == samples &&
              seen->shape == samples && seen->type == ckpt::ElementType::int64,
          label + ": and the miner's record, one entry per training sample");
    check(array_named(last.training, "scaler.scale") == nullptr,
          label + ": no gradient scaler on the CPU");
  }
  {
    const Json extra = Json::parse(last.meta.extra);
    check(extra.at("written_by") == "mic train" && extra.at("optimizer") == "adamw" &&
              extra.at("config").at("epochs") == 8 && extra.at("best_key").size() == 3 &&
              extra.at("epochs_since_best") == 7 - best_epoch &&
              extra.at("miner_ema_decay") == 0.7 && extra.at("display_channel").is_null() &&
              about(extra.at("val_metrics").at("recall").get<double>(),
                    metrics.number(7, "recall"), 1e-6),
          label + ": the checkpoint's notes: who wrote it, the config, the scores, the ranking");
  }

  // The per-class log agrees with the summary.
  {
    const Table& classes = run.classes;
    bool agree = true;
    for (std::size_t r = 0; r < classes.rows.size(); ++r) {
      const std::size_t epoch = r / 3;
      agree = agree && classes.cell(r, "epoch") == std::to_string(epoch) &&
              classes.cell(r, "class") == meta.classes[r % 3] &&
              classes.cell(r, "threshold") == metrics.cell(epoch, "threshold") &&
              classes.cell(r, "fallback").empty() && classes.cell(r, "alpha") == "1.000" &&
              classes.cell(r, "repeat") == "1";
    }
    check(agree, label + ": class_thresholds.csv names each class at the epoch's threshold");
    double sum = 0.0;
    for (std::size_t r = 21; r < 24; ++r) {
      sum += classes.number(r, "recall");
    }
    check(about(sum / 3.0, metrics.number(7, "recall"), 2e-6),
          label + ": the macro recall is the mean of the classes' recalls");
  }

  // What the miner found, against the file's own rows.
  {
    const data::SnippetFile file = data::SnippetFile::open(h5);
    const std::vector<std::int64_t> train_rows = file.split_rows(data::Split::train);
    const Table mined = read_csv(dir / "mined_hard_negatives.csv");
    check(join(mined.header, ",") == kMinedHeader, label + ": the columns of the mined list");
    check(!mined.rows.empty() && std::cmp_less_equal(mined.rows.size(), split.negatives),
          std::format("{}: the mined list has at most the {} hard negatives ({})", label,
                      split.negatives, mined.rows.size()));
    bool valid = true;
    double previous = 1.0;
    std::set<std::int64_t> listed;
    for (std::size_t r = 0; r < mined.rows.size(); ++r) {
      const auto row = static_cast<std::int64_t>(mined.number(r, "h5_row"));
      const auto index = static_cast<std::size_t>(mined.number(r, "train_index"));
      const double difficulty = mined.number(r, "difficulty");
      valid = valid && mined.cell(r, "rank") == std::to_string(r + 1) &&
              index < train_rows.size() && train_rows[index] == row &&
              file.labels()[static_cast<std::size_t>(row)] == file.hard_negative_index() &&
              difficulty >= 0.0 && difficulty <= previous && mined.cell(r, "seen") == "1" &&
              listed.insert(row).second;
      previous = difficulty;
    }
    check(valid, label + ": every line is a training hard negative, hardest first, listed once");
  }

  // The checkpoints work in the commands that use them.
  Run info = run_cli({"ckptinfo", to_utf8(dir), "--verify"});
  check(info.code == 0 && contains(info.out, " - passed") &&
            contains(info.out, "training state: none"),
        label + ": ckptinfo --verify passes on the best checkpoint");
  info = run_cli({"ckptinfo", run.last_path(), "--verify"});
  check(info.code == 0 && contains(info.out, " - passed") &&
            contains(info.out, "training state: in the file"),
        label + ": and on the last one, which it says can be resumed");
  const Run scored = run_cli({"evaluate", to_utf8(dir), h5, "--device", "cpu", "--out-dir",
                              to_utf8(paths.dir("base_eval"))});
  // (0.86 to 0.94 over the eight seeds.)
  const double auroc = number_after(scored.out, R"(genuine-vs-HN AUROC\s*:\s*([0-9.]+))");
  check(scored.code == 0 && contains(scored.out, "split=test") && auroc >= 0.8,
        std::format("{}: mic evaluate scores the test split, well above chance (exit {}, AUROC "
                    "{})", label, scored.code, auroc));
}

// ---- mining under a cap; a run cut in two ----------------------------------------------

// How many of the planted look-alikes are among the first `top` of a run's
// mined list.
std::size_t planted_in_top(const fs::path& dir, const std::set<std::int64_t>& planted,
                           std::size_t top) {
  const Table mined = read_csv(dir / "mined_hard_negatives.csv");
  std::size_t found = 0;
  for (std::size_t r = 0; r < std::min(top, mined.rows.size()); ++r) {
    found += planted.contains(static_cast<std::int64_t>(mined.number(r, "h5_row"))) ? 1 : 0;
  }
  return found;
}

void check_mined_and_resumed(const Paths& paths) {
  const std::string label = "mined run";
  const Json facts = mined_case(paths);
  const std::string h5 = paths.file(facts.at("file").get<std::string>());
  const auto planted = facts.at("planted_rows").get<std::set<std::int64_t>>();
  const auto classes = facts.at("classes").get<std::vector<std::string>>();
  const TrainSplit split(facts);

  // A rate the tiny network learns this dataset at in a few epochs.
  const std::vector<std::string> common =
      with({"--no-pretrained", "--input-size", "native", "--batch-size", "32", "--target-recall",
            "0.8", "--recall-agg", "macro", "--imbalance-ratio", "1", "--lr", "3e-3",
            "--lr-schedule", "constant", "--warmup-epochs", "0", "--patience", "0"},
           kCpu);
  const auto arguments = [&](const fs::path& dir, int epochs) {
    return with({h5, "--out-dir", to_utf8(dir), "--epochs", std::to_string(epochs)}, common);
  };

  // One run of six epochs.
  const fs::path straight_dir = paths.dir("mined_straight");
  const Run straight_done = train_run(label, arguments(straight_dir, 6));
  check(contains(straight_done.out, split.draw(1.0) + ": the hardest first, 20% at random\n"),
        label + ": the draw is capped at one hard negative per genuine sample");
  {
    // Every genuine sample of the training split and as many hard negatives.
    const data::SnippetFile file = data::SnippetFile::open(h5);
    std::vector<double> counts(classes.size(), 0.0);
    for (const std::int64_t row : file.split_rows(data::Split::train)) {
      counts[static_cast<std::size_t>(file.labels()[static_cast<std::size_t>(row)])] += 1.0;
    }
    counts.back() = static_cast<double>(split.budget(1.0));
    const double total = std::accumulate(counts.begin(), counts.end(), 0.0);
    std::string mix;
    for (std::size_t c = 0; c < classes.size(); ++c) {
      mix += std::format("{}{} {:.3f}", c == 0 ? "" : ", ", classes[c], counts[c] / total);
    }
    check(contains(straight_done.out, "classifier bias initialised to the sampling prior: " + mix),
          std::format("{}: the classifier starts at the mix of the capped draw ({})", label, mix));
  }
  const RunDir straight = read_run(label, straight_dir, 6, 3);
  if (!straight.complete) {
    return;
  }
  bool columns = true;
  for (std::size_t r = 0; r < 6; ++r) {
    columns = columns && straight.metrics.cell(r, "imbalance_ratio") == "1" &&
              straight.metrics.cell(r, "lr") == "3.000e-03";
  }
  check(columns, label + ": the log has the ratio and the constant rate");
  // The easy hard negatives - faint traces of a pattern - are told apart
  // within an epoch or two: for every seed tried (0 to 11) the target was met
  // from the third epoch on and the ROC area was 1.000 at the last.
  check(straight.metrics.number(5, "auroc") >= 0.95 &&
            straight.metrics.cell(5, "target_met") == "1",
        std::format("{}: the easy hard negatives are told apart (AUROC {})", label,
                    straight.metrics.cell(5, "auroc")));

  // The planted look-alikes - hard negatives drawn exactly as genuine samples
  // are - head the list: by chance a dozen of 600 would put none in the first
  // dozen and one in the first 40. Over seeds 0 to 11, 11 or 12 were in the
  // first 12 and 11 or 12 in the first 40 (at a rate of 1e-3: 9 to 12, 10 to
  // 12).
  {
    const std::size_t top12 = planted_in_top(straight_dir, planted, 12);
    const std::size_t top40 = planted_in_top(straight_dir, planted, 40);
    check(top12 + 3 >= planted.size() && top40 + 2 >= planted.size(),
          std::format("{}: the {} planted look-alikes head the mined list ({} in the first 12, "
                      "{} in the first 40)", label, planted.size(), top12, top40));
    check(read_csv(straight_dir / "mined_hard_negatives.csv").rows.size() == 500,
          label + ": the list stops at --mined-export");
  }

  // The same run in two halves.
  const std::string resumed_label = "resumed run";
  const fs::path halves_dir = paths.dir("mined_halves");
  (void)train_run(resumed_label + ", first half", arguments(halves_dir, 3));
  const RunDir half = read_run(resumed_label + ", first half", halves_dir, 3, 3);
  const Run resumed_done = train_run(
      resumed_label, with(arguments(halves_dir, 6), {"--resume", to_utf8(halves_dir)}));
  check(contains(resumed_done.out, "resumed from ") && contains(resumed_done.out, " at epoch 3\n"),
        resumed_label + ": says where it carries on from");
  check(epoch_lines(resumed_done.out) == 3 &&
            !contains(resumed_done.out, "classifier bias initialised"),
        resumed_label + ": runs the three epochs that were left, on the checkpoint's weights");
  const RunDir halves = read_run(resumed_label, halves_dir, 6, 3);
  if (!halves.complete || !half.complete) {
    return;
  }
  check(rows_without(halves.metrics, "epoch_time_s") ==
            rows_without(straight.metrics, "epoch_time_s"),
        resumed_label + ": metrics.csv is the uncut run's, line for line");
  check(halves.classes.rows == straight.classes.rows,
        resumed_label + ": class_thresholds.csv is the uncut run's");
  check(read_text(halves_dir / "mined_hard_negatives.csv") ==
            read_text(straight_dir / "mined_hard_negatives.csv"),
        resumed_label + ": the mined list is the uncut run's");
  check(without_stamp(halves.best) == without_stamp(straight.best) &&
            without_stamp(halves.last) == without_stamp(straight.last),
        resumed_label + ": the same best and last checkpoints");
  {
    const ckpt::Checkpoint a = ckpt::load(straight.last_path(), true, true);
    const ckpt::Checkpoint b = ckpt::load(halves.last_path(), true, true);
    std::string where;
    check(same_arrays(a.model, b.model, &where),
          resumed_label + ": the final weights are the uncut run's, bit for bit (" + where + ")");
    check(same_arrays(a.training, b.training, &where),
          resumed_label + ": and so is the training state (" + where + ")");
    const ckpt::Checkpoint best_a = ckpt::load(straight.best_path());
    const ckpt::Checkpoint best_b = ckpt::load(halves.best_path());
    check(same_arrays(best_a.model, best_b.model, &where),
          resumed_label + ": and the best checkpoint's weights (" + where + ")");
  }

  check(!halves.config.contains("resume") && halves.config.at("epochs") == 6,
        resumed_label + ": config.json has the run's options, not where it carried on from");

  // A checkpoint older than the logs - the run went on after it was written
  // (--save-every above 1, or it was killed between an epoch's lines and its
  // checkpoint). The epochs after it are run again, and each has one line.
  {
    const std::string behind_label = "resumed behind the logs";
    const fs::path behind_dir = paths.dir("mined_behind");
    const fs::path kept_dir = paths.dir("mined_behind_kept");
    (void)train_run(behind_label + ", first part", arguments(behind_dir, 3));
    const std::vector<std::string> early = role_files(behind_dir, "last");
    if (early.size() != 1) {
      check(false, behind_label + ": the first part leaves one last checkpoint");
    } else {
      fs::create_directories(kept_dir);
      fs::copy_file(behind_dir / mic::util::to_path(early.front()),
                    kept_dir / mic::util::to_path(early.front()));
      (void)train_run(behind_label + ", second part",
                      with(arguments(behind_dir, 6), {"--resume", to_utf8(behind_dir)}));
      const Run again = train_run(
          behind_label,
          with(arguments(behind_dir, 6),
               {"--resume", to_utf8(kept_dir / mic::util::to_path(early.front()))}));
      check(contains(again.out, " at epoch 3\n") && epoch_lines(again.out) == 3 &&
                contains(again.out, "metrics.csv went on past the checkpoint: its 3 line(s) "
                                    "from epoch 3 on are dropped, those epochs are run again\n"),
            behind_label + ": says that the logs' later lines are dropped and the epochs run "
                           "again");
      const RunDir behind = read_run(behind_label, behind_dir, 6, 3);
      if (behind.complete) {
        check(rows_without(behind.metrics, "epoch_time_s") ==
                  rows_without(straight.metrics, "epoch_time_s"),
              behind_label + ": metrics.csv has each epoch once, as the uncut run's");
        check(behind.classes.rows == straight.classes.rows,
              behind_label + ": and so has class_thresholds.csv");
        check(without_stamp(behind.best) == without_stamp(straight.best) &&
                  without_stamp(behind.last) == without_stamp(straight.last),
              behind_label + ": the same best and last checkpoints");
      }
      // With nothing left to run, nothing is dropped.
      const Run nothing = train_run(
          behind_label + ", nothing left",
          with(arguments(behind_dir, 3),
               {"--resume", to_utf8(kept_dir / mic::util::to_path(early.front()))}));
      check(contains(nothing.out, "nothing to do: the checkpoint is at epoch 2 and --epochs is 3") &&
                read_csv(behind_dir / "metrics.csv").rows.size() == 6,
            behind_label + ": a resume with no epoch left to run leaves the logs alone");
    }
  }

  // Nothing left to train.
  {
    const Run again = train_run(resumed_label + ", nothing left",
                                with(arguments(halves_dir, 6), {"--resume", to_utf8(halves_dir)}));
    check(contains(again.out, "nothing to do: the checkpoint is at epoch 5 and --epochs is 6"),
          resumed_label + ": a finished run says there is nothing to do");
    check(read_csv(halves_dir / "metrics.csv").rows.size() == 6 &&
              role_files(halves_dir, "last") == std::vector<std::string>{halves.last},
          resumed_label + ": and adds nothing");
  }

  // Into a fresh directory: that one gets its own best checkpoint.
  {
    const fs::path fresh_dir = paths.dir("mined_fresh");
    const Run fresh_done = train_run(
        resumed_label + ", fresh directory",
        with(arguments(fresh_dir, 7), {"--resume", halves.last_path()}));
    check(contains(fresh_done.out, " at epoch 6\n") && epoch_lines(fresh_done.out) == 1,
          resumed_label + ": a checkpoint file resumes into another directory");
    const RunDir fresh = read_run(resumed_label + ", fresh directory", fresh_dir, 1, 3, 6);
    check(fresh.complete && epoch_in(fresh.best) == 6 && epoch_in(fresh.last) == 6,
          resumed_label + ": which gets a best checkpoint of its own");
  }

  // What a resume refuses, and that it leaves nothing behind.
  const fs::path refused_dir = paths.dir("resume_refused");
  const std::vector<std::string> base =
      with(arguments(refused_dir, 8), {"--resume", to_utf8(halves_dir)});
  struct Refusal {
    std::string name;
    std::vector<std::string> arguments;
    std::string message;
  };
  std::vector<std::string> other_dataset = base;
  other_dataset[0] = paths.file("model_rgb8_native.h5");
  const std::vector<Refusal> refusals{
      {"another network", with_option(base, "--arch", "resnet18"),
       "--resume: the checkpoint is a tiny, this run asks for --arch resnet18"},
      {"another optimizer", with_option(base, "--optimizer", "sgd"),
       "--resume: the checkpoint was trained with 'adamw' but --optimizer sgd was asked for"},
      {"another normalisation", with(base, {"--imagenet-norm"}),
       "--resume: the checkpoint was trained without --imagenet-norm, this run is with it"},
      {"another input size", with_option(base, "--input-size", "64"),
       "--resume: the checkpoint was trained at input size 32x32, this run uses 64x64"},
      {"another dataset's classes", other_dataset,
       "--resume: the checkpoint's classes are not this dataset's classes"},
      {"a best checkpoint", with_option(base, "--resume", halves.best_path()),
       "holds no training state"},
      {"nothing there", with_option(base, "--resume", to_utf8(paths.dir("nowhere"))),
       "--resume: no checkpoint found at"},
      {"a weights file", with_option(base, "--resume", paths.file("random_resnet18.weights.h5")),
       "is a weights file, not a checkpoint of a run"},
  };
  for (const Refusal& refusal : refusals) {
    ++checks;
    expect_refusal("resume refused, " + refusal.name, run_cli(with({"train"}, refusal.arguments)),
                   refusal.message);
    check(!fs::exists(refused_dir),
          std::format("resume refused, {}: no directory is made", refusal.name));
  }
  check(read_csv(halves_dir / "metrics.csv").rows.size() == 6,
        "resume refused: the run that was to be resumed is untouched");
}

// ---- starting weights ------------------------------------------------------------------

// Weights of the tiny network, which has no published ones, as the kit writes
// them: torchvision's initialisation of it (1000 outputs, three bands) in a
// weights file, with a self-test of the kit's own arithmetic - what a file
// converted from PyTorch would be.
void write_tiny_weights(const fs::path& path) {
  mic::kit::Random rng(11);
  const std::vector<std::pair<std::string, mic::kit::Tensor>> model =
      mic::kit::initial_resnet("tiny", 1000, 3, /*counters=*/true, rng);
  mic::kit::NetFile net;
  net.meta = Json{{"arch", "tiny"}, {"outputs", 1000}, {"in_channels", 3}};
  for (const auto& [name, tensor] : model) {
    net.model[name] = tensor;
  }
  mic::kit::Tensor input{{2, 3, 32, 32}, {}, false};
  input.values.resize(static_cast<std::size_t>(input.elements()));
  for (double& value : input.values) {
    value = static_cast<double>(static_cast<float>(rng.normal()));
  }
  mic::kit::Tensor logits = mic::kit::forward(net, input);
  for (double& value : logits.values) {
    value = static_cast<double>(static_cast<float>(value));
  }
  mic::kit::write_weights_file(path, net.meta, model, input, logits);
}

// The best checkpoint of the first model case of a network that takes
// three-band images.
std::string case_checkpoint(const Paths& paths, const std::string& arch) {
  const Json cases = Json::parse(read_text(paths.fixtures / "model_cases.json"));
  for (const Json& entry : cases.at("cases")) {
    if (entry.at("arch") == arch && entry.at("channels") == 3) {
      return paths.file(entry.at("checkpoint").get<std::string>());
    }
  }
  throw std::runtime_error("model_cases.json has no three-band case of " + arch);
}

// Whether every kernel and BatchNorm scale before the final layer, but those
// named in `except`, is the same in two lists of tensors - the arrays a run
// at a rate of 1e-30 cannot move (a bias at zero would move to 1e-30).
bool same_kernels(const ckpt::Checkpoint& a, const ckpt::Checkpoint& b,
                  const std::set<std::string>& except = {}) {
  std::size_t compared = 0;
  for (const ckpt::Array& left : a.model) {
    if (!left.name.ends_with(".weight") || left.name.starts_with("fc.") ||
        except.contains(left.name)) {
      continue;
    }
    const ckpt::Array* const right = array_named(b.model, left.name);
    if (right == nullptr || right->shape != left.shape || right->data != left.data) {
      return false;
    }
    ++compared;
  }
  return compared > 0;
}

void check_weights(const Paths& paths) {
  const std::string small = paths.file("u8_no_test_split.h5");
  // The tiny network's weights as the kit writes them, a tiny checkpoint
  // `mic train` left, and ResNet-18's weights twice: as PyTorch saves a
  // state dict and as a weights file of the same tensors.
  const fs::path tiny_weights_path = paths.dir("tiny.weights.h5");
  write_tiny_weights(tiny_weights_path);
  const std::string tiny_weights_file = to_utf8(tiny_weights_path);
  const ckpt::Checkpoint tiny_weights = ckpt::load(tiny_weights_file);
  const std::string trained_checkpoint = case_checkpoint(paths, "tiny");
  const ckpt::Checkpoint trained = ckpt::load(trained_checkpoint);
  const std::string resnet_pth = paths.file("random_resnet18.pth");
  const std::string resnet_weights_file = paths.file("random_resnet18.weights.h5");
  {
    const Run info = run_cli({"ckptinfo", tiny_weights_file, "--verify"});
    check(info.code == 0 && contains(info.out, " - passed"),
          "the kit's weights of the tiny network: mic's network gives the logits of their "
          "self-test");
  }
  // A learning rate too small to move a float32: what is saved after one
  // epoch is what the run started with.
  const auto frozen = [&](const std::string& h5, const fs::path& dir, const std::string& size) {
    return with({h5, "--out-dir", to_utf8(dir), "--input-size", size, "--epochs", "1",
                 "--batch-size", "32", "--lr", "1e-30", "--weight-decay", "0"},
                kCpu);
  };
  // The checkpoint a run left; its directory is then removed.
  const auto saved = [&](const fs::path& dir) {
    const std::vector<std::string> best = role_files(dir, "best");
    if (best.size() != 1) {
      throw std::runtime_error("no best checkpoint in " + to_utf8(dir));
    }
    ckpt::Checkpoint checkpoint = ckpt::load(to_utf8(dir / mic::util::to_path(best[0])));
    std::error_code error;
    fs::remove_all(dir, error);
    return checkpoint;
  };
  // The final layer's shape for this dataset's four classes.
  const auto final_layer_for = [](const ckpt::Checkpoint& weights) {
    const ckpt::Array* const fc = array_named(weights.model, "fc.weight");
    return std::vector<std::int64_t>{4, fc == nullptr ? 0 : fc->shape.at(1)};
  };

  {  // --weights: the file's tensors, a final layer of this run's own.
    const fs::path dir = paths.dir("weights_given");
    const Run done = train_run("pretrained",
                               with(frozen(small, dir, "32"), {"--weights", tiny_weights_file}));
    check(contains(done.out, "  pretrained weights: " + tiny_weights_file + "\n") &&
              !contains(done.out, "first convolution fitted"),
          "pretrained: the output names the file");
    const ckpt::Checkpoint started = saved(dir);
    check(same_kernels(started, tiny_weights), "pretrained: the file's kernels are in the network");
    const ckpt::Array* const fc = array_named(started.model, "fc.weight");
    check(fc != nullptr && fc->shape == final_layer_for(tiny_weights),
          "pretrained: the final layer is this dataset's, four classes wide");

    // Its bias is the logarithm of the class mix the run trains under.
    const data::SnippetFile file = data::SnippetFile::open(small);
    std::vector<double> counts(4, 0.0);
    for (const std::int64_t row : file.split_rows(data::Split::train)) {
      counts[static_cast<std::size_t>(file.labels()[static_cast<std::size_t>(row)])] += 1.0;
    }
    const double total = counts[0] + counts[1] + counts[2] + counts[3];
    const ckpt::Array* const bias = array_named(started.model, "fc.bias");
    bool prior = bias != nullptr && bias->shape == std::vector<std::int64_t>{4};
    if (prior) {
      const std::vector<float> values = floats_of(*bias);
      for (std::size_t c = 0; c < 4; ++c) {
        prior = prior && about(values[c], std::log(counts[c] / total), 1e-6);
      }
    }
    check(prior && contains(done.out, "classifier bias initialised to the sampling prior: "),
          "pretrained: the classifier's bias starts at the logarithm of the class mix");
  }

  {  // Random weights: set by the seed.
    const auto start_of = [&](const std::string& name, const std::vector<std::string>& more) {
      const fs::path dir = paths.dir(name);
      const Run done = train_run(
          "random weights", with(with(frozen(small, dir, "32"), {"--no-pretrained"}), more));
      check(contains(done.out, "classifier bias initialised") ==
                (std::find(more.begin(), more.end(), "--no-prior-init") == more.end()),
            "random weights: the prior is put in the bias unless --no-prior-init is given");
      return saved(dir);
    };
    const ckpt::Checkpoint a = start_of("seed_3", {"--seed", "3"});
    const ckpt::Checkpoint b = start_of("seed_3_again", {"--seed", "3"});
    const ckpt::Checkpoint c = start_of("seed_4", {"--seed", "4", "--no-prior-init"});
    check(same_kernels(a, b), "random weights: the same seed starts from the same weights");
    check(!same_kernels(a, c), "random weights: another seed starts elsewhere");
    check(!same_kernels(a, tiny_weights), "random weights: --no-pretrained does not load a file");
    const std::vector<float> with_prior = floats_of(*array_named(a.model, "fc.bias"));
    const std::vector<float> without = floats_of(*array_named(c.model, "fc.bias"));
    // Left alone, the bias is within 1 / sqrt(fan in) of zero.
    const auto fan_in = static_cast<double>(array_named(c.model, "fc.weight")->shape.at(1));
    const auto bound = static_cast<float>(1.0 / std::sqrt(fan_in));
    check(std::all_of(without.begin(), without.end(),
                      [&](float v) { return std::abs(v) < bound; }) &&
              std::any_of(with_prior.begin(), with_prior.end(),
                          [](float v) { return std::abs(v) > 0.5F; }),
          "random weights: --no-prior-init leaves the bias as it was drawn");
  }

  {  // Four bands from three: the first kernel tiled and scaled.
    const fs::path dir = paths.dir("weights_bands");
    const Run done = train_run(
        "pretrained, 4 bands",
        with(frozen(paths.file("model_bands4_f16_weighted.h5"), dir, "native"),
             {"--weights", tiny_weights_file}));
    check(contains(done.out, "first convolution fitted from 3 to 4 bands") &&
              contains(done.out, "4-channel model input (first convolution built for this band "
                                 "count)"),
          "pretrained, 4 bands: the output says the first convolution was fitted");
    const ckpt::Checkpoint started = saved(dir);
    const ckpt::Array* const got = array_named(started.model, "conv1.weight");
    const ckpt::Array* const from = array_named(tiny_weights.model, "conv1.weight");
    bool fitted = got != nullptr && from != nullptr && from->shape.size() == 4 &&
                  from->shape[1] == 3 &&
                  got->shape == (std::vector<std::int64_t>{from->shape[0], 4, from->shape[2],
                                                           from->shape[3]});
    if (fitted) {
      const std::vector<float> wide = floats_of(*got);
      const std::vector<float> narrow = floats_of(*from);
      const auto filters = static_cast<std::size_t>(from->shape[0]);
      const auto taps = static_cast<std::size_t>(from->shape[2] * from->shape[3]);
      for (std::size_t filter = 0; filter < filters && fitted; ++filter) {
        for (std::size_t band = 0; band < 4 && fitted; ++band) {
          for (std::size_t k = 0; k < taps; ++k) {
            const float expected = static_cast<float>(
                static_cast<double>(narrow[(filter * 3 + band % 3) * taps + k]) * 0.75);
            fitted = fitted && wide[(filter * 4 + band) * taps + k] == expected;
          }
        }
      }
    }
    check(fitted, "pretrained, 4 bands: band b takes the kernel of band b mod 3, times 3/4");
    check(same_kernels(started, tiny_weights, {"conv1.weight"}),
          "pretrained, 4 bands: the other kernels are the file's");
    check(started.meta.in_channels == 4, "pretrained, 4 bands: the checkpoint says 4 channels");
  }

  {  // A trained checkpoint is a starting point too.
    const fs::path dir = paths.dir("weights_checkpoint");
    const Run done = train_run(
        "from a checkpoint",
        with(frozen(paths.file("model_rgb8_native.h5"), dir, "native"),
             {"--weights", trained_checkpoint}));
    check(contains(done.out, "(a trained checkpoint: all but its final layer)"),
          "from a checkpoint: the output says what was taken");
    check(same_kernels(saved(dir), trained), "from a checkpoint: its kernels are in the network");
  }

  {  // The wrong network, and files that are no weights.
    const fs::path dir = paths.dir("weights_refused");
    ++checks;
    expect_refusal("weights for another network",
                   run_cli(with({"train"}, with(frozen(small, dir, "32"),
                                               {"--weights", resnet_weights_file}))),
                   "the weights are for resnet18; this run trains tiny");
    ++checks;
    expect_refusal("weights that are not there",
                   run_cli(with({"train"}, with(frozen(small, dir, "32"),
                                               {"--weights", paths.file("no_such.weights.h5")}))),
                   "no_such.weights.h5");
    ++checks;
    expect_refusal("a PyTorch file of the old kind",
                   run_cli(with({"train"}, with(frozen(small, dir, "32"),
                                               {"--weights", paths.file("torch_legacy.pth")}))),
                   "saved by a PyTorch older than 1.6");
    ++checks;
    expect_refusal("a PyTorch file without a ResNet in it",
                   run_cli(with({"train"}, with(frozen(small, dir, "32"),
                                               {"--weights", paths.file("torch_not_resnet.pth")}))),
                   "not the state dict of a ResNet");
    ++checks;
    // Its tensors bear ResNet-18's names (the stem is not tiny's 8 wide), so
    // it is refused by a ResNet-18 run for their shapes.
    expect_refusal(
        "a PyTorch file whose tensors have other shapes",
        run_cli(with({"train"},
                     with(with_option(frozen(small, dir, "32"), "--arch", "resnet18"),
                          {"--weights", paths.file("torch_nested_p2.pth")}))),
        "the weights do not fit the network");
    check(!fs::exists(dir), "weights refused: no directory is made");
  }

  // Without --weights: MIC_WEIGHTS_DIR, then ./weights, then a refusal that
  // says how to get some. Looked up from an empty working directory.
  {
    const fs::path cwd = paths.dir("lookup_cwd");
    const fs::path named = paths.dir("lookup_named");
    const fs::path empty = paths.dir("lookup_empty");
    fs::create_directories(cwd);
    fs::create_directories(named);
    fs::create_directories(empty);
    const WorkingDirectory there(cwd);
    const auto lookup = [&](const std::string& name) {
      return frozen(small, paths.dir(name), "32");
    };
    const auto resnet = [&](const std::string& name) {
      return with_option(lookup(name), "--arch", "resnet18");
    };

    // The tiny network has no published weights to look for.
    set_weights_dir({});
    Run done = run_cli(with({"train"}, lookup("lookup_tiny_none")));
    ++checks;
    expect_refusal("no weights for tiny", done, "no pretrained weights exist for tiny");
    check(contains(done.err, "--no-pretrained") && contains(done.err, "--weights") &&
              contains(done.err, "MIC_WEIGHTS_DIR") && contains(done.err, "tiny.weights.h5"),
          "no weights for tiny: the message names --no-pretrained, --weights and "
          "MIC_WEIGHTS_DIR");
    check(!fs::exists(paths.dir("lookup_tiny_none")), "no weights for tiny: no directory is made");

    done = run_cli(with({"train"}, resnet("lookup_none")));
    ++checks;
    expect_refusal("no weights anywhere", done, "no pretrained weights for resnet18");
    check(contains(done.err, "MIC_WEIGHTS_DIR") && contains(done.err, "--no-pretrained") &&
              contains(done.err, "--weights") && contains(done.err, "resnet18-f37072fd.pth") &&
              contains(done.err, "https://download.pytorch.org/models/resnet18-f37072fd.pth"),
          "no weights anywhere: the message names every way out and where the file is");
    check(!fs::exists(paths.dir("lookup_none")), "no weights anywhere: no directory is made");

    // The one run of a ResNet-18: from torchvision's own file name in
    // ./weights, as PyTorch saved it.
    fs::create_directories(cwd / "weights");
    fs::copy_file(mic::util::to_path(resnet_pth), cwd / "weights" / "resnet18-f37072fd.pth");
    done = train_run("torchvision's file in ./weights", resnet("lookup_published"));
    check(contains(done.out, "model: resnet18, 11.2 M parameters, on cpu\n"),
          "ResNet-18: the run names the network and its size");
    check(contains(done.out, "  pretrained weights: weights") &&
              contains(done.out, "resnet18-f37072fd.pth (a PyTorch state dict)\n"),
          "torchvision's file in ./weights: found under the name it is downloaded as");
    {
      const ckpt::Checkpoint started = saved(paths.dir("lookup_published"));
      const ckpt::Checkpoint resnet_weights = ckpt::load(resnet_weights_file);
      check(started.meta.arch == "resnet18" &&
                names_of(started.model) == names_of(resnet_weights.model),
            "ResNet-18: the checkpoint holds the network's every tensor");
      check(same_kernels(started, resnet_weights),
            "ResNet-18: every kernel of the PyTorch file is in the network - those its weights "
            "file holds");
      const ckpt::Array* const fc = array_named(started.model, "fc.weight");
      check(fc != nullptr && fc->shape == final_layer_for(resnet_weights),
            "ResNet-18: the final layer is this dataset's");
    }
    // <arch>.pth comes before torchvision's name; a dry run says which file
    // a run would start from.
    fs::copy_file(mic::util::to_path(case_checkpoint(paths, "resnet18")),
                  cwd / "weights" / "resnet18.pth");
    done = run_cli(with({"train"}, with(resnet("lookup_pth"), {"--dry-run"})));
    check(done.code == 0 && !fs::exists(paths.dir("lookup_pth")) &&
              contains(done.out,
                       "resnet18.pth (a trained checkpoint: all but its final layer)\n"),
          "<arch>.pth in ./weights: taken before torchvision's name, and read by what it holds");
    // Named with --weights, a PyTorch file is read as it is too.
    done = run_cli(
        with({"train"}, with(resnet("weights_torch"), {"--weights", resnet_pth, "--dry-run"})));
    check(done.code == 0 && !fs::exists(paths.dir("weights_torch")) &&
              contains(done.out, "  pretrained weights: " + resnet_pth +
                                     " (a PyTorch state dict)\n"),
          "from a PyTorch file: the output names the file and what it is");
    check(train::published_weights("resnet50") ==
                  (std::vector<std::string>{"resnet50-11ad3fa6.pth", "resnet50-0676ba61.pth"}) &&
              train::published_weights("resnet34") ==
                  (std::vector<std::string>{"resnet34-b627a593.pth"}) &&
              train::published_weights("tiny").empty() && train::published_weights("vgg16").empty(),
          "the file names each network's weights are published under");

    // For the tiny network, <arch>.pth, and <arch>.weights.h5 before it.
    // Which file was taken shows in the kernels.
    fs::copy_file(mic::util::to_path(trained_checkpoint), cwd / "weights" / "tiny.pth");
    done = train_run("<arch>.pth in ./weights", lookup("lookup_tiny_pth"));
    check(contains(done.out, "  pretrained weights: weights") &&
              contains(done.out, "tiny.pth (a trained checkpoint: all but its final layer)\n") &&
              same_kernels(saved(paths.dir("lookup_tiny_pth")), trained),
          "<arch>.pth in ./weights: found, and read by what it holds");
    fs::copy_file(tiny_weights_path, cwd / "weights" / "tiny.weights.h5");
    done = train_run("weights in ./weights", lookup("lookup_local"));
    check(contains(done.out, "  pretrained weights: weights") &&
              contains(done.out, "tiny.weights.h5\n") &&
              same_kernels(saved(paths.dir("lookup_local")), tiny_weights),
          "weights in ./weights: found and loaded, before <arch>.pth");

    // The named folder comes first.
    fs::copy_file(mic::util::to_path(trained_checkpoint), named / "tiny.weights.h5");
    set_weights_dir(named);
    done = train_run("weights in MIC_WEIGHTS_DIR", lookup("lookup_env"));
    check(contains(done.out, "  pretrained weights: " + to_utf8(named)) &&
              same_kernels(saved(paths.dir("lookup_env")), trained),
          "weights in MIC_WEIGHTS_DIR: the folder the variable names is looked in first");

    // A named folder without the file falls through to ./weights.
    set_weights_dir(empty);
    done = train_run("MIC_WEIGHTS_DIR without the file", lookup("lookup_fallback"));
    check(contains(done.out, "  pretrained weights: weights") &&
              contains(done.out, "tiny.weights.h5\n"),
          "MIC_WEIGHTS_DIR without the file: ./weights is used");
    set_weights_dir({});
  }
}

// ---- per-class thresholds --------------------------------------------------------------

void check_per_class(const Paths& paths) {
  const std::string label = "per-class thresholds";
  const std::string h5 = paths.file("model_gray16_per_class.h5");
  const fs::path dir = paths.dir("per_class");
  const Run done = train_run(
      label, with({h5, "--out-dir", to_utf8(dir), "--no-pretrained", "--input-size", "native",
                   "--epochs", "5", "--batch-size", "32", "--target-recall", "0.8",
                   "--recall-agg", "macro", "--threshold-mode", "per-class",
                   "--per-class-min-count", "5"},
                  kCpu));
  check(contains(done.out, "  images: 1-channel uint16 -> 3-channel model input\n"),
        label + ": one band is fed to a three-channel network");
  check(std::regex_search(done.out, std::regex(R"(  thr \d\.\d{3}\.\.\d\.\d{3}  auroc )")),
        label + ": the epoch line shows the range of thresholds");
  const RunDir run = read_run(label, dir, 5, 4);
  if (!run.complete) {
    return;
  }
  bool ranges = true;
  for (std::size_t r = 0; r < 5; ++r) {
    ranges = ranges && run.metrics.cell(r, "threshold_mode") == "per-class" &&
             run.metrics.number(r, "thr_min") <= run.metrics.number(r, "thr_max");
  }
  check(ranges, label + ": metrics.csv has the mode and a range");
  bool inside = true;
  bool any_own = false;
  for (std::size_t r = 0; r < run.classes.rows.size(); ++r) {
    const std::size_t epoch = r / 4;
    const double threshold = run.classes.number(r, "threshold");
    const std::string& fallback = run.classes.cell(r, "fallback");
    inside = inside && (fallback == "0" || fallback == "1") &&
             threshold >= run.metrics.number(epoch, "thr_min") - 1e-6 &&
             threshold <= run.metrics.number(epoch, "thr_max") + 1e-6;
    if (fallback == "1") {
      inside = inside && about(threshold, run.metrics.number(epoch, "threshold"), 1e-6);
    }
    any_own = any_own || fallback == "0";
  }
  check(inside, label + ": each class's threshold is inside the epoch's range, the global one "
                        "where it fell back");
  check(any_own, label + ": some class has a threshold of its own");

  const ckpt::Checkpoint best = ckpt::load(run.best_path());
  check(best.meta.per_class() && best.meta.threshold_mode == "per-class",
        label + ": the checkpoint carries the thresholds");
  {
    // The checkpoint's thresholds are the log's for that epoch.
    const auto epoch = static_cast<std::size_t>(best.meta.epoch);
    bool same = best.meta.class_thresholds.size() >= 4;
    for (std::size_t c = 0; c < 4 && same; ++c) {
      same = about(best.meta.class_thresholds[c], run.classes.number(epoch * 4 + c, "threshold"),
                   1e-6);
    }
    check(same, label + ": the same ones class_thresholds.csv has for that epoch");
  }
  const Run info = run_cli({"ckptinfo", to_utf8(dir), "--verify"});
  check(info.code == 0 && contains(info.out, "thresholds: per-class [") &&
            contains(info.out, " - passed"),
        label + ": ckptinfo shows them");
  const Run scored = run_cli({"evaluate", to_utf8(dir), h5, "--device", "cpu", "--out-dir",
                              to_utf8(paths.dir("per_class_eval"))});
  check(scored.code == 0 && contains(scored.out, "per-class"),
        std::format("{}: mic evaluate applies them (exit {})", label, scored.code));
}

// ---- SGD -------------------------------------------------------------------------------

void check_sgd(const Paths& paths) {
  const std::string label = "sgd";
  const std::string h5 = paths.file("model_rgb8_native.h5");
  const std::vector<std::string> common =
      with({"--no-pretrained", "--input-size", "native", "--batch-size", "32", "--target-recall",
            "0.8", "--recall-agg", "macro", "--optimizer", "sgd", "--lr", "0.02",
            "--lr-schedule", "constant", "--warmup-epochs", "0", "--patience", "0"},
           kCpu);
  const auto arguments = [&](const fs::path& dir, int epochs) {
    return with({h5, "--out-dir", to_utf8(dir), "--epochs", std::to_string(epochs)}, common);
  };
  const fs::path straight_dir = paths.dir("sgd_straight");
  (void)train_run(label, arguments(straight_dir, 4));
  const RunDir straight = read_run(label, straight_dir, 4, 3);
  if (!straight.complete) {
    return;
  }
  check(straight.metrics.number(3, "train_loss") < 0.7 * straight.metrics.number(0, "train_loss"),
        std::format("{}: the loss falls ({} to {})", label, straight.metrics.cell(0, "train_loss"),
                    straight.metrics.cell(3, "train_loss")));
  check(straight.metrics.cell(0, "lr") == "2.000e-02", label + ": the log has the rate");
  const ckpt::Checkpoint last = ckpt::load(straight.last_path(), true, true);
  std::size_t buffers = 0;
  for (const ckpt::Array& array : last.training) {
    buffers += array.name.starts_with("optimizer.") && array.name.ends_with(".momentum_buffer")
                   ? 1
                   : 0;
  }
  check(buffers == tiny_layout().trained && Json::parse(last.meta.extra).at("optimizer") == "sgd",
        std::format("{}: the checkpoint has a momentum buffer per trained tensor ({} for {})",
                    label, buffers, tiny_layout().trained));

  const fs::path halves_dir = paths.dir("sgd_halves");
  (void)train_run(label + ", first half", arguments(halves_dir, 2));
  const Run resumed =
      train_run(label + ", resumed", with(arguments(halves_dir, 4), {"--resume", to_utf8(halves_dir)}));
  check(contains(resumed.out, " at epoch 2\n"), label + ": resumes at epoch 2");
  const RunDir halves = read_run(label + ", resumed", halves_dir, 4, 3);
  if (!halves.complete) {
    return;
  }
  check(rows_without(halves.metrics, "epoch_time_s") ==
            rows_without(straight.metrics, "epoch_time_s"),
        label + ": a resumed run's metrics.csv is the uncut run's");
  std::string where;
  check(same_arrays(last.training, ckpt::load(halves.last_path(), true, true).training, &where),
        label + ": and its momentum buffers are too (" + where + ")");

  // Without momentum the optimizer has no state of its own; the run still
  // carries on from its last checkpoint.
  {
    const std::string plain = label + " without momentum";
    const auto without = [&](const fs::path& dir, int epochs) {
      return with(arguments(dir, epochs), {"--momentum", "0"});
    };
    const fs::path whole_dir = paths.dir("sgd_plain_straight");
    const fs::path cut_dir = paths.dir("sgd_plain_halves");
    (void)train_run(plain, without(whole_dir, 4));
    (void)train_run(plain + ", first half", without(cut_dir, 2));
    const std::vector<std::string> first_last = role_files(cut_dir, "last");
    if (first_last.size() == 1) {
      const ckpt::Checkpoint half = ckpt::load(to_utf8(cut_dir / first_last.front()), false, true);
      check(half.resumable && array_named(half.training, "resumable") != nullptr &&
                std::none_of(half.training.begin(), half.training.end(),
                             [](const ckpt::Array& a) { return a.name.starts_with("optimizer."); }),
            plain + ": the last checkpoint has no optimizer tensors and is marked as one to "
                    "carry on from");
      const Run info = run_cli({"ckptinfo", to_utf8(cut_dir / first_last.front())});
      check(info.code == 0 && contains(info.out, "mic train --resume can carry on from it"),
            plain + ": ckptinfo says it can be resumed");
    } else {
      check(false, plain + ": the first half leaves one last checkpoint");
    }
    const Run carried =
        train_run(plain + ", resumed", with(without(cut_dir, 4), {"--resume", to_utf8(cut_dir)}));
    check(contains(carried.out, " at epoch 2\n"), plain + ": resumes at epoch 2");
    const RunDir whole = read_run(plain, whole_dir, 4, 3);
    const RunDir cut = read_run(plain + ", resumed", cut_dir, 4, 3);
    if (whole.complete && cut.complete) {
      check(rows_without(cut.metrics, "epoch_time_s") ==
                rows_without(whole.metrics, "epoch_time_s"),
            plain + ": a resumed run's metrics.csv is the uncut run's");
    }
  }

  ++checks;
  expect_refusal(
      "sgd resumed with adamw",
      run_cli(with({"train"}, with_option(with(arguments(halves_dir, 6),
                                               {"--resume", to_utf8(halves_dir)}),
                                          "--optimizer", "adamw"))),
      "was trained with 'sgd' but --optimizer adamw was asked for");
}

// ---- the loss options, the progress line -----------------------------------------------

// The genuine classes' counts in a dataset's training split.
std::vector<double> genuine_counts(const std::string& h5) {
  const data::SnippetFile file = data::SnippetFile::open(h5);
  std::vector<double> counts(static_cast<std::size_t>(file.hard_negative_index()), 0.0);
  for (const std::int64_t row : file.split_rows(data::Split::train)) {
    const auto label = static_cast<std::size_t>(file.labels()[static_cast<std::size_t>(row)]);
    if (label < counts.size()) {
      counts[label] += 1.0;
    }
  }
  return counts;
}

// Effective-number class weights: (1 - beta) / (1 - beta^n) for a class of n
// training samples, scaled so that the classes present average 1.
std::vector<double> effective_number_weights(const std::vector<double>& counts, double beta) {
  std::vector<double> raw(counts.size(), 0.0);
  double sum = 0.0;
  double present = 0.0;
  for (std::size_t c = 0; c < counts.size(); ++c) {
    if (counts[c] > 0.0) {
      raw[c] = (1.0 - beta) / (1.0 - std::pow(beta, counts[c]));
      sum += raw[c];
      present += 1.0;
    }
  }
  std::vector<double> weights(counts.size(), 1.0);
  for (std::size_t c = 0; c < counts.size(); ++c) {
    if (counts[c] > 0.0) {
      weights[c] = raw[c] / (sum / present);
    }
  }
  return weights;
}

void check_loss_options(const Paths& paths) {
  const std::string label = "loss options";
  const Json facts = model_case(paths, "rgb8_native");
  const std::string h5 = paths.file(facts.at("dataset").get<std::string>());
  const fs::path dir = paths.dir("loss_options");
  // --class-alpha-auto stands alone, right before the dataset file.
  const Run done = train_run(
      label, {"--class-alpha-auto", h5, "--out-dir", to_utf8(dir), "--no-pretrained",
              "--input-size", "native", "--epochs", "2", "--batch-size", "32", "--class-alpha",
              "alpha=2.5", "--class-alpha", "beta=0.5", "--logit-adjust", "1", "--hn-gamma", "4",
              "--hn-margin", "0.05", "--hn-alpha", "0.5", "--imbalance-ratio", "inf",
              "--no-mining", "--amp", "--threads", "0", "--device", "cpu", "--arch", "tiny"});
  const std::vector<double> automatic = effective_number_weights(genuine_counts(h5), 0.999);

  check(contains(done.out, std::format("effective-number alphas (beta 0.999): alpha={:.3f}, "
                                       "beta={:.3f}, gamma={:.3f}\n",
                                       automatic[0], automatic[1], automatic[2])),
        label + ": the weights from the class counts are printed");
  check(contains(done.out, "asymmetric focal loss: gamma 2 genuine / 4 hard_negative, margin "
                           "0.05\n"),
        label + ": the asymmetric loss is announced");
  check(contains(done.out, "logit adjustment: tau 1 ") &&
            !contains(done.out, "classifier bias initialised"),
        label + ": logit adjustment replaces the prior in the classifier's bias");
  check(contains(done.out, "--amp has no effect on the CPU"),
        label + ": --amp on the CPU is said to do nothing");
  check(contains(done.out, TrainSplit(facts).draw(std::numeric_limits<double>::infinity()) + "\n"),
        label + ": the dataset file after a bare --class-alpha-auto is still the dataset");

  const RunDir run = read_run(label, dir, 2, 3);
  if (!run.complete) {
    return;
  }
  const Json& config = run.config;
  check(config.at("class_alpha_auto") == 0.999 &&
            config.at("class_alpha") == Json::array({"alpha=2.5", "beta=0.5"}) &&
            config.at("logit_adjust") == 1.0 && config.at("hn_gamma") == 4.0 &&
            config.at("hn_margin") == 0.05 && config.at("hn_alpha") == 0.5 &&
            config.at("imbalance_ratio") == "inf" && config.at("no_mining") == true &&
            config.at("amp") == true && config.at("threads") == 0 && config.at("h5") == h5,
        label + ": config.json has them");
  check(run.classes.cell(0, "alpha") == "2.500" && run.classes.cell(1, "alpha") == "0.500" &&
            run.classes.cell(2, "alpha") == std::format("{:.3f}", automatic[2]),
        label + ": --class-alpha overrides single classes of --class-alpha-auto");
  check(run.metrics.cell(0, "hn_alpha") == "0.5000", label + ": the log has --hn-alpha");
  check(!fs::exists(dir / "mined_hard_negatives.csv") &&
            !contains(done.out, "mined hard negatives"),
        label + ": --no-mining writes no mined list");
  const ckpt::Checkpoint last = ckpt::load(run.last_path(), true, true);
  check(array_named(last.training, "miner.scores") == nullptr && last.has_training,
        label + ": and keeps no mining record");
  check(std::isfinite(run.metrics.number(1, "train_loss")) &&
            run.metrics.number(1, "train_loss") < run.metrics.number(0, "train_loss"),
        label + ": the loss is finite and falls");

  // The progress line: on stderr, rewritten in place, wiped before a line of
  // the output.
  check(contains(done.err, "\r  epoch 0 train  ") && contains(done.err, " batches") &&
            contains(done.err, "  loss ") && contains(done.err, "\r  epoch 1 validate  "),
        label + ": the progress line shows the pass, the batches and the loss");
  check(!contains(done.err, "\n") && done.err.ends_with("\r"),
        label + ": it stays on one line and ends wiped");
  check(!contains(done.out, "\r"), label + ": none of it is in the output");

  // An explicit value, and --mined-export 0.
  const fs::path explicit_dir = paths.dir("loss_explicit");
  (void)train_run(label + ", explicit",
                  with({paths.file("u8_no_test_split.h5"), "--out-dir", to_utf8(explicit_dir),
                        "--no-pretrained", "--input-size", "32", "--epochs", "1",
                        "--class-alpha-auto", "0.9", "--mined-export", "0", "--focal-gamma", "0"},
                       kCpu));
  const RunDir explicit_run = read_run(label + ", explicit", explicit_dir, 1, 3);
  check(explicit_run.complete && explicit_run.config.at("class_alpha_auto") == 0.9 &&
            explicit_run.config.at("focal_gamma") == 0.0 &&
            !fs::exists(explicit_dir / "mined_hard_negatives.csv"),
        label + ": --class-alpha-auto takes a value; --mined-export 0 writes no list");
}

// ---- every loss and optimizer option reaches the training loss ---------------------------

void check_option_wiring(const Paths& paths) {
  const std::string label = "option wiring";
  const std::string small = paths.file("u8_no_test_split.h5");
  const data::SnippetFile file = data::SnippetFile::open(small);
  int run_number = 0;
  // The first epoch's training loss of a short run, and its checkpoint's
  // description. The run's directory is removed again.
  struct Outcome {
    double loss = std::numeric_limits<double>::quiet_NaN();
    std::string operating;  // threshold, whether the target was met, recall
    ckpt::Meta meta;
  };
  const auto outcome = [&](const std::vector<std::string>& options) {
    const fs::path dir = paths.dir(std::format("run_{}", run_number++));
    (void)train_run(label, with(with({small, "--out-dir", to_utf8(dir), "--no-pretrained",
                                      "--epochs", "1", "--seed", "2"},
                                     options),
                                kCpu));
    Outcome result;
    const Table metrics = read_csv(dir / "metrics.csv");
    result.loss = metrics.number(0, "train_loss");
    result.operating = metrics.cell(0, "threshold") + " " + metrics.cell(0, "target_met") + " " +
                       metrics.cell(0, "recall");
    const std::vector<std::string> best = role_files(dir, "best");
    if (best.size() == 1) {
      result.meta = ckpt::load(to_utf8(dir / mic::util::to_path(best[0])), false).meta;
    }
    std::error_code error;
    fs::remove_all(dir, error);
    return result;
  };

  // With weights that do not move, the same seed gives the same logits: only
  // the loss made of them changes with a loss option.
  const std::vector<std::string> frozen{"--input-size", "32", "--batch-size", "32", "--lr",
                                        "1e-30", "--weight-decay", "0"};
  const auto frozen_with = [&](const std::vector<std::string>& more) {
    return outcome(with(frozen, more));
  };
  const Outcome reference = frozen_with({});
  const double base = reference.loss;
  check(std::isfinite(base) && base > 0.01, std::format("{}: a loss to compare with ({})", label,
                                                        base));
  check(frozen_with({}).loss == base, label + ": the same run gives the same loss");

  // The objective's options do not touch the loss; they move the operating
  // point chosen on validation.
  {
    const Outcome easier = frozen_with({"--target-recall", "0.3", "--recall-agg", "macro"});
    const Outcome harder = frozen_with({"--target-recall", "0.9", "--recall-agg", "macro"});
    check(easier.loss == base && harder.loss == base,
          label + ": the recall target leaves the training loss alone");
    check(easier.operating != harder.operating,
          std::format("{}: the recall target moves the operating point ('{}' at 0.3, '{}' at "
                      "0.9)", label, easier.operating, harder.operating));
  }

  const auto larger = [&](const std::string& what, const std::vector<std::string>& more) {
    const double loss = frozen_with(more).loss;
    check(loss > base * 1.01,
          std::format("{}: {} raises the loss ({} against {})", label, what, loss, base));
  };
  const auto smaller = [&](const std::string& what, const std::vector<std::string>& more) {
    const double loss = frozen_with(more).loss;
    check(loss < base * 0.99 && loss > 0.0,
          std::format("{}: {} lowers the loss ({} against {})", label, what, loss, base));
  };
  larger("--focal-gamma 0", {"--focal-gamma", "0"});
  larger("--hn-alpha 1", {"--hn-alpha", "1"});
  smaller("--hn-alpha 0", {"--hn-alpha", "0"});
  smaller("--hn-gamma 5", {"--hn-gamma", "5"});
  smaller("--hn-margin 0.3", {"--hn-margin", "0.3"});
  larger("a class weight of 3", {"--class-alpha", file.classes()[0] + "=3"});
  smaller("a class weight of 0", {"--class-alpha", file.classes()[0] + "=0"});

  const auto differs = [&](const std::string& what, double loss, double from) {
    check(std::isfinite(loss) && std::abs(loss - from) > 1e-4 * from,
          std::format("{}: {} changes the loss ({} against {})", label, what, loss, from));
  };
  {
    const std::vector<double> alphas = effective_number_weights(genuine_counts(small), 0.999);
    check(std::abs(alphas[0] - alphas[1]) > 0.01 || std::abs(alphas[1] - alphas[2]) > 0.01,
          label + ": the classes of the dataset are of different sizes");
    differs("--class-alpha-auto", frozen_with({"--class-alpha-auto"}).loss, base);
  }
  // Logit adjustment replaces the prior in the bias, so it is compared with
  // a run that has neither.
  const double no_prior = frozen_with({"--no-prior-init"}).loss;
  differs("--no-prior-init", no_prior, base);
  differs("--logit-adjust 1", frozen_with({"--logit-adjust", "1"}).loss, no_prior);
  differs("--logit-adjust 2", frozen_with({"--logit-adjust", "2"}).loss,
          frozen_with({"--logit-adjust", "1"}).loss);

  // What reaches the network's input, the batches, the initial weights.
  {
    const Outcome normalised = frozen_with({"--imagenet-norm"});
    differs("--imagenet-norm", normalised.loss, base);
    check(normalised.meta.imagenet_norm, label + ": --imagenet-norm is kept in the checkpoint");
    const Outcome sized = outcome({"--input-size", "40x48", "--batch-size", "32", "--lr", "1e-30",
                                   "--weight-decay", "0"});
    differs("--input-size 40x48", sized.loss, base);
    check(sized.meta.input_height == 40 && sized.meta.input_width == 48,
          label + ": --input-size is kept in the checkpoint, height first");
    differs("--batch-size 16",
            outcome({"--input-size", "32", "--batch-size", "16", "--lr", "1e-30",
                     "--weight-decay", "0"}).loss,
            base);
    const std::vector<std::string> reseeded{small, "--out-dir", to_utf8(paths.dir("reseeded")),
                                            "--no-pretrained", "--epochs", "1", "--seed", "3"};
    (void)train_run(label, with(with(reseeded, frozen), kCpu));
    differs("--seed 3", read_csv(paths.dir("reseeded") / "metrics.csv").number(0, "train_loss"),
            base);
    std::error_code error;
    fs::remove_all(paths.dir("reseeded"), error);
  }

  // With weights that move, the optimizer's options show in the loss of the
  // first epoch, which is the mean over its steps.
  const std::vector<std::string> moving{"--input-size", "32", "--batch-size", "16"};
  const auto moving_with = [&](const std::vector<std::string>& more) {
    return outcome(with(moving, more)).loss;
  };
  const double adamw = moving_with({});
  const double fast = moving_with({"--lr", "1e-2"});
  differs("--lr 1e-2", fast, adamw);
  differs("--weight-decay 0.5", moving_with({"--lr", "1e-2", "--weight-decay", "0.5"}), fast);
  differs("--warmup-epochs 0", moving_with({"--lr", "1e-2", "--warmup-epochs", "0"}), fast);
  const double sgd = moving_with({"--optimizer", "sgd", "--lr", "1e-2"});
  differs("--optimizer sgd", sgd, fast);
  differs("--momentum 0.5", moving_with({"--optimizer", "sgd", "--lr", "1e-2", "--momentum",
                                         "0.5"}),
          sgd);
}

// ---- the config file -------------------------------------------------------------------

void check_config_runs(const Paths& paths) {
  const std::string label = "config file";
  const std::string small = paths.file("u8_no_test_split.h5");
  const fs::path config_path = paths.dir("options.json");
  {
    Json config = Json::object();
    config["_note"] = "a comment";
    config["h5"] = small;
    config["epochs"] = 3;
    config["batch-size"] = 16;
    config["input_size"] = 32;
    config["arch"] = "tiny";
    config["no_pretrained"] = true;
    config["device"] = "cpu";
    config["no_progress"] = true;
    config["workers"] = 2;
    config["target-recall"] = 0.5;
    config["no_report"] = true;
    config["smart"] = nullptr;
    std::string text = config.dump(2);
    // As Python's json module writes it.
    text.insert(text.rfind('}'), ", \"imbalance_ratio\": Infinity\n");
    std::ofstream out(config_path, std::ios::binary);
    out << text;
  }
  const fs::path first_dir = paths.dir("config_first");
  const Run done = train_run(label, {"--config", to_utf8(config_path), "--epochs", "1",
                                     "--out-dir", to_utf8(first_dir)});
  check(contains(done.out, "note: --config: 'no_report' is an option of train.py") &&
            contains(done.out, "dataset: " + small),
        label + ": the dataset comes from the file; a train.py option is noted");
  const RunDir first = read_run(label, first_dir, 1, 3);
  if (!first.complete) {
    return;
  }
  check(first.config.at("epochs") == 1 && first.config.at("batch_size") == 16 &&
            first.config.at("target_recall") == 0.5 && first.config.at("threads") == 2 &&
            first.config.at("input_size") == "32" && first.config.at("imbalance_ratio") == "inf" &&
            first.config.at("no_pretrained") == true && first.config.at("arch") == "tiny",
        label + ": the command line wins, the file fills the rest");
  check(done.err.empty(), label + ": no_progress from the file is honoured");

  // The config a run wrote starts the same run again.
  const fs::path second_dir = paths.dir("config_second");
  const Run again = train_run(label + ", written by a run",
                              {"--config", to_utf8(first_dir / "config.json"), "--out-dir",
                               to_utf8(second_dir)});
  const RunDir second = read_run(label + ", written by a run", second_dir, 1, 3);
  if (!second.complete) {
    return;
  }
  Json expected = first.config;
  expected["out_dir"] = to_utf8(second_dir);
  check(second.config == expected && !contains(again.out, "note: "),
        label + ": a run's config.json gives the same options to the next run");
  check(rows_without(second.metrics, "epoch_time_s") == rows_without(first.metrics, "epoch_time_s"),
        label + ": and the same numbers");

  // A dataset on the command line wins over the file's.
  const fs::path third_dir = paths.dir("config_third");
  const Run other = train_run(label + ", another dataset",
                              {paths.file("model_rgb8_native.h5"), "--config",
                               to_utf8(first_dir / "config.json"), "--out-dir",
                               to_utf8(third_dir), "--input-size", "native"});
  check(contains(other.out, TrainSplit(model_case(paths, "rgb8_native")).line()),
        label + ": a dataset on the command line wins over the file's");
}

// ---- early stopping --------------------------------------------------------------------

// The rule a run stops by, replayed on its log.
struct PatienceRule {
  int patience = 0;
  std::optional<train::SelectionKey> best;
  int since = 0;

  // Feeds the rows from `from` on; the row the run must stop after, if any.
  std::optional<std::size_t> stop_row(const Table& metrics, std::size_t from) {
    for (std::size_t r = from; r < metrics.rows.size(); ++r) {
      const train::SelectionKey key =
          train::selection_key(metrics.cell(r, "target_met") == "1",
                               metrics.number(r, "specificity"), metrics.number(r, "recall"));
      if (!best || key > *best) {
        best = key;
        since = 0;
      } else {
        ++since;
      }
      if (since >= patience) {
        return r;
      }
    }
    return std::nullopt;
  }
};

void check_early_stop(const Paths& paths) {
  const std::string label = "early stop";
  const fs::path dir = paths.dir("early_stop");
  // Weights that do not move and a threshold floor an untrained network does
  // not reach: the epochs score alike, so the run should soon stop. Where it
  // stops is worked out from its own log.
  const std::vector<std::string> arguments =
      with({paths.file("u8_no_test_split.h5"), "--out-dir", to_utf8(dir), "--no-pretrained",
            "--input-size", "32", "--epochs", "12", "--lr", "1e-30", "--weight-decay", "0",
            "--min-threshold", "0.99", "--patience", "2", "--save-every", "50"},
           kCpu);
  const Run done = train_run(label, arguments);
  const std::size_t first_epochs = epoch_lines(done.out);
  const RunDir run = read_run(label, dir, first_epochs, 3);
  if (!run.complete) {
    return;
  }
  PatienceRule rule;
  rule.patience = 2;
  const std::optional<std::size_t> stop = rule.stop_row(run.metrics, 0);
  check(first_epochs < 12 && contains(done.out, "early stop: no improvement for 2 epochs\n"),
        std::format("{}: the run stops before its last epoch ({} of 12 run)", label,
                    first_epochs));
  check(result_of(dir).value("stopped_early", false) &&
            result_of(dir).value("epochs_run", -1) == static_cast<int>(first_epochs),
        label + ": result.json says the run stopped early, and after how many epochs");
  check(stop.has_value() && *stop + 1 == first_epochs,
        std::format("{}: it stops after the second epoch in a row without a better one ({} "
                    "epochs run)", label, first_epochs));
  check(epoch_in(run.best) == best_epoch_by_log(run.metrics) &&
            epoch_in(run.last) == static_cast<int>(first_epochs) - 1,
        label + ": the best checkpoint stays; the last is written though --save-every is 50");
  bool floored = true;
  for (std::size_t r = 0; r < run.metrics.rows.size(); ++r) {
    floored = floored && run.metrics.number(r, "threshold") >= 0.99;
  }
  check(floored, label + ": no epoch's threshold is under --min-threshold");
  check(Json::parse(ckpt::load(run.last_path(), false).meta.extra).at("epochs_since_best") ==
            rule.since,
        label + ": the checkpoint remembers how long ago the best epoch was");

  // Resumed, the count carries on where it was.
  const Run resumed = train_run(label + ", resumed", with(arguments, {"--resume", to_utf8(dir)}));
  const std::size_t more = epoch_lines(resumed.out);
  const RunDir after = read_run(label + ", resumed", dir, first_epochs + more, 3);
  if (!after.complete) {
    return;
  }
  const std::optional<std::size_t> second_stop = rule.stop_row(after.metrics, first_epochs);
  check(more >= 1 && second_stop.has_value() && *second_stop + 1 == first_epochs + more &&
            contains(resumed.out, "early stop: no improvement for 2 epochs\n"),
        std::format("{}: a resumed run does not start its patience over ({} more epochs)", label,
                    more));
  check(epoch_in(after.best) == best_epoch_by_log(after.metrics),
        label + ": the best checkpoint is still the log's best epoch");

  // --patience 0 never stops.
  const fs::path patient_dir = paths.dir("early_stop_never");
  const Run patient = train_run(
      label + ", patience 0",
      with_option(with_option(with_option(arguments, "--out-dir", to_utf8(patient_dir)),
                              "--patience", "0"),
                  "--epochs", "5"));
  check(epoch_lines(patient.out) == 5 && !contains(patient.out, "early stop"),
        label + ": --patience 0 runs every epoch");
}

// ---- what the later sections share ------------------------------------------------------

// A small run on the CPU from random weights, at the stored size.
const std::vector<std::string> kSmall =
    with({"--no-pretrained", "--input-size", "native", "--batch-size", "32", "--target-recall",
          "0.8", "--recall-agg", "macro"},
         kCpu);

// The imbalance ratio as metrics.csv has it.
std::string ratio_cell(double ratio) {
  if (std::isinf(ratio)) {
    return "inf";
  }
  std::string text = std::format("{:.4f}", ratio);
  text.erase(text.find_last_not_of('0') + 1);
  if (text.ends_with('.')) {
    text.pop_back();
  }
  return text;
}

// A run cut in two and resumed, against the run that was not cut.
void expect_same_run(const std::string& label, const RunDir& cut, const RunDir& straight) {
  const std::vector<std::string> a = rows_without(straight.metrics, "epoch_time_s");
  const std::vector<std::string> b = rows_without(cut.metrics, "epoch_time_s");
  std::string where;
  for (std::size_t r = 0; r < std::min(a.size(), b.size()) && where.empty(); ++r) {
    if (a[r] != b[r]) {
      where = std::format(" (first at epoch {}: {} against {})", r, b[r], a[r]);
    }
  }
  check(a == b, label + ": metrics.csv is the uncut run's, line for line" + where);
  check(cut.classes.rows == straight.classes.rows,
        label + ": class_thresholds.csv is the uncut run's");
  check(without_stamp(cut.best) == without_stamp(straight.best) &&
            without_stamp(cut.last) == without_stamp(straight.last),
        std::format("{}: the same best and last checkpoints ({} and {} against {} and {})", label,
                    without_stamp(cut.best), without_stamp(cut.last),
                    without_stamp(straight.best), without_stamp(straight.last)));
  const ckpt::Checkpoint whole = ckpt::load(straight.last_path(), true, true);
  const ckpt::Checkpoint halves = ckpt::load(cut.last_path(), true, true);
  check(same_arrays(whole.model, halves.model, &where),
        label + ": the final weights are the uncut run's, bit for bit (" + where + ")");
  check(same_arrays(whole.training, halves.training, &where),
        label + ": and so is the training state (" + where + ")");
  const fs::path mined_whole = straight.dir / "mined_hard_negatives.csv";
  const fs::path mined_halves = cut.dir / "mined_hard_negatives.csv";
  check(fs::exists(mined_whole) == fs::exists(mined_halves) &&
            (!fs::exists(mined_whole) || read_text(mined_whole) == read_text(mined_halves)),
        label + ": and the mined list");
}

bool all_zero(const ckpt::Array& array) {
  return std::all_of(array.data.begin(), array.data.end(),
                     [](auto byte) { return static_cast<unsigned char>(byte) == 0; });
}

// The tensors of `model` before the final layer that are not `reference`'s,
// bit for bit: trained weights, and batch normalisation's running statistics.
struct Moved {
  int weights = 0;
  int statistics = 0;
  bool final_layer = false;
};
Moved moved_from(const std::vector<ckpt::Array>& model, const std::vector<ckpt::Array>& reference) {
  Moved moved;
  for (const ckpt::Array& array : model) {
    const ckpt::Array* const before = array_named(reference, array.name);
    const bool differs = before == nullptr || before->data != array.data;
    if (array.name.starts_with("fc.")) {
      moved.final_layer = moved.final_layer || differs;
      continue;
    }
    (is_statistic(array.name) ? moved.statistics : moved.weights) += differs ? 1 : 0;
  }
  return moved;
}

std::vector<std::string> files_in(const fs::path& dir) {
  std::vector<std::string> names;
  std::error_code error;
  for (const fs::directory_entry& entry : fs::directory_iterator(dir, error)) {
    names.push_back(to_utf8(entry.path().filename()));
  }
  std::sort(names.begin(), names.end());
  return names;
}

// ---- a dry run -------------------------------------------------------------------------

// Names, sizes and write times of a directory's files.
std::vector<std::string> listing_of(const fs::path& dir) {
  std::vector<std::string> lines;
  std::error_code error;
  for (const fs::directory_entry& entry : fs::recursive_directory_iterator(dir, error)) {
    if (entry.is_regular_file()) {
      lines.push_back(std::format(
          "{} {} {}", to_utf8(entry.path().lexically_relative(dir)), entry.file_size(),
          entry.last_write_time().time_since_epoch().count()));
    }
  }
  std::sort(lines.begin(), lines.end());
  return lines;
}

void check_dry_run(const Paths& paths) {
  const std::string label = "dry run";
  const std::string h5 = paths.file("train_mined.h5");
  const fs::path dir = paths.dir("dry");
  const auto arguments = [&](int epochs) {
    return with({"train", h5, "--out-dir", to_utf8(dir), "--epochs", std::to_string(epochs),
                 "--imbalance-ratio", "1"},
                kSmall);
  };
  const std::string said =
      "dry run: the options, the dataset and the starting weights are in order; nothing was "
      "trained and nothing written\n";

  // Everything a run says before its first epoch, and then nothing.
  Run dry = run_cli(with(arguments(2), {"--dry-run"}));
  ++checks;
  check(dry.code == 0 && contains(dry.out, "model: tiny, ") &&
            contains(dry.out, TrainSplit(mined_case(paths)).draw(1.0)) &&
            dry.out.ends_with(said) && epoch_lines(dry.out) == 0,
        std::format("{}: the run is announced and not started ({})", label, tail(dry.out)));
  check(!fs::exists(dir), label + ": nothing is written, not even the directory");

  // Asked for in a config file.
  const fs::path config_path = paths.out / "dry_config.json";
  std::ofstream(config_path, std::ios::binary) << R"({"dry-run": true})";
  dry = run_cli(with(arguments(2), {"--config", to_utf8(config_path)}));
  ++checks;
  check(dry.code == 0 && dry.out.ends_with(said) && !fs::exists(dir),
        label + ": a config file may ask for it");

  // What a run refuses, a dry run refuses.
  ++checks;
  expect_refusal(label + ", an option out of range",
                 run_cli(with(arguments(2), {"--dry-run", "--lr", "-1"})),
                 "--lr must be a positive number");
  ++checks;
  expect_refusal(label + ", a dataset that is not there",
                 run_cli(with({"train", paths.file("no_such_file.h5"), "--out-dir", to_utf8(dir),
                               "--dry-run", "--no-pretrained"},
                              kCpu)),
                 "no_such_file.h5");
  check(!fs::exists(dir), label + ": a refused dry run writes nothing either");

  // The run itself, and then a dry run of carrying it on: the checkpoint is
  // read and checked, and the directory stays as it is.
  std::vector<std::string> real = arguments(2);
  real.erase(real.begin());
  const Run done = train_run(label + ", the run", real);
  const RunDir run = read_run(label + ", the run", dir, 2, 3);
  check(!contains(done.out, "dry run") && result_of(dir).value("epochs_run", -1) == 2 &&
            !result_of(dir).value("stopped_early", true),
        label + ", the run: result.json has the epochs run, and that it ran to its end");
  const std::vector<std::string> before = listing_of(dir);
  dry = run_cli(with(arguments(4), {"--resume", to_utf8(dir), "--dry-run"}));
  ++checks;
  check(dry.code == 0 && contains(dry.out, " at epoch 2\n") && dry.out.ends_with(said) &&
            epoch_lines(dry.out) == 0,
        std::format("{}: resuming is checked too ({})", label, tail(dry.out)));
  check(run.complete && before.size() >= 6 && listing_of(dir) == before,
        label + ": and the run's directory is left exactly as it was");
  ++checks;
  expect_refusal(label + ", a checkpoint that cannot be resumed",
                 run_cli(with(arguments(4), {"--resume", run.best_path(), "--dry-run"})),
                 "holds no training state");

  // A run resumed with nothing left to do still says what the directory holds.
  const Run idle = train_run(label + ", nothing to do", with(real, {"--resume", to_utf8(dir)}));
  const Json after = result_of(dir);
  check(contains(idle.out, "nothing to do") && after.value("epochs_run", -1) == 0 &&
            after.value("last_epoch", -1) == 1 && after.value("best_checkpoint", "") == run.best,
        std::format("{}: a resumed run with no epochs left rewrites result.json for the "
                    "directory ({})", label, after.dump()));
}

// ---- the pressure ramp -----------------------------------------------------------------

void check_ramp(const Paths& paths) {
  const std::string label = "ramp";
  const std::string h5 = paths.file("train_mined.h5");
  const TrainSplit split(mined_case(paths));
  const auto arguments = [&](const fs::path& dir, int epochs) {
    return with({h5, "--out-dir", to_utf8(dir), "--epochs", std::to_string(epochs),
                 "--ramp-epochs", "2", "--imbalance-ratio-start", "1", "--imbalance-ratio", "2",
                 "--hn-alpha", "0.1", "--hn-alpha-end", "0.5", "--lr-schedule", "constant",
                 "--warmup-epochs", "0", "--patience", "0"},
                kSmall);
  };
  const fs::path straight_dir = paths.dir("ramp_straight");
  const Run done = train_run(label, arguments(straight_dir, 7));
  check(contains(done.out,
                 "pressure ramp: 2 steps, one after each epoch that meets the recall target - "
                 "hard_negative's loss weight 0.1 to 0.5, imbalance ratio 1 to 2\n"),
        label + ": the run says what the ramp spans");
  check(contains(done.out, split.draw(1.0)),
        label + ": the first epoch draws at the starting ratio");
  const RunDir straight = read_run(label, straight_dir, 7, 3);
  if (!straight.complete) {
    return;
  }
  // A step after each epoch that met the target, none after one that did not.
  const Table& metrics = straight.metrics;
  int progress = 0;
  int first_step_row = -1;
  int last_step_row = -1;
  std::string wrong;
  for (std::size_t r = 0; r < metrics.rows.size(); ++r) {
    const double f = std::min(1.0, progress / 2.0);
    const std::string hn_alpha = std::format("{:.4f}", 0.1 + 0.4 * f);
    const std::string ratio = ratio_cell(1.0 + f);
    if (metrics.cell(r, "target_met") == "1" && progress < 2) {
      ++progress;
      first_step_row = first_step_row < 0 ? static_cast<int>(r) : first_step_row;
      last_step_row = static_cast<int>(r);
    }
    if (wrong.empty() &&
        (metrics.cell(r, "hn_alpha") != hn_alpha || metrics.cell(r, "imbalance_ratio") != ratio ||
         metrics.cell(r, "ramp_progress") != std::to_string(progress) ||
         !metrics.cell(r, "pressure").empty() || !metrics.cell(r, "cycle").empty() ||
         !metrics.cell(r, "event").empty())) {
      wrong = std::format(" (epoch {}: hn_alpha {}, ratio {}, progress {}; expected {}, {}, {})", r,
                          metrics.cell(r, "hn_alpha"), metrics.cell(r, "imbalance_ratio"),
                          metrics.cell(r, "ramp_progress"), hn_alpha, ratio, progress);
    }
  }
  check(wrong.empty(), label + ": the loss weight and the ratio take a step after each epoch "
                               "that met the target, and only then" + wrong);
  check(progress == 2 && last_step_row < 6,
        std::format("{}: the run walks the whole ramp before its last epoch ({} of 2 steps, the "
                    "last after epoch {})", label, progress, last_step_row));
  check(metrics.cell(0, "hn_alpha") == "0.1000" && metrics.cell(0, "imbalance_ratio") == "1" &&
            metrics.cell(6, "hn_alpha") == "0.5000" && metrics.cell(6, "imbalance_ratio") == "2",
        label + ": from the start values to the end values");
  check(Json::parse(ckpt::load(straight.last_path(), false).meta.extra).at("ramp_progress") ==
            progress,
        label + ": the checkpoint remembers how far the ramp is");

  // Cut where the ramp has taken its first step and no more.
  const int cut_epochs = first_step_row + 1;
  check(first_step_row >= 0 && first_step_row < last_step_row,
        std::format("{}: there is an epoch between the two steps to cut the run at (steps "
                    "after epochs {} and {})", label, first_step_row, last_step_row));
  if (first_step_row >= 0 && cut_epochs < 7) {
    const fs::path cut_dir = paths.dir("ramp_cut");
    (void)train_run(label + ", first part", arguments(cut_dir, cut_epochs));
    const Run resumed = train_run(label + ", resumed",
                                  with(arguments(cut_dir, 7), {"--resume", to_utf8(cut_dir)}));
    check(contains(resumed.out, split.draw(1.5)),
          label + ", resumed: the first epoch draws at the ratio the ramp had reached");
    const RunDir cut = read_run(label + ", resumed", cut_dir, 7, 3);
    if (cut.complete) {
      expect_same_run(label + ", resumed", cut, straight);
    }
  }

  // --recall-first, a level and what stands against it.
  const std::string small = paths.file("u8_no_test_split.h5");
  const auto preset_run = [&](const std::string& name, std::vector<std::string> more) {
    const fs::path dir = paths.dir(name);
    const Run run = train_run(label + ", " + name,
                              with(with({small, "--out-dir", to_utf8(dir), "--epochs", "1",
                                         "--no-pretrained", "--input-size", "32"},
                                        more),
                                   kCpu));
    return std::pair{run, read_run(label + ", " + name, dir, 1, 3)};
  };
  {
    const auto [run, files] = preset_run("recall_first", {"--recall-first"});
    check(contains(run.out,
                   "pressure ramp: 12 steps, one after each epoch that meets the recall target - "
                   "hard_negative's loss weight 0.05 to 0.25, imbalance ratio 1 to inf\n"),
          label + ": --recall-first alone is level 3");
    check(files.complete && files.config.at("recall_first") == 3 &&
              files.config.at("ramp_epochs") == 12 && files.config.at("hn_alpha") == 0.05 &&
              files.config.at("hn_alpha_end") == 0.25 &&
              files.config.at("imbalance_ratio_start") == 1.0 &&
              files.metrics.cell(0, "hn_alpha") == "0.0500",
          label + ": the level's values are the run's, and config.json has them");
  }
  {
    const auto [run, files] =
        preset_run("recall_first_own", {"--recall-first", "2", "--hn-alpha", "0.2"});
    check(files.complete && files.config.at("ramp_epochs") == 6 &&
              files.config.at("hn_alpha") == 0.2 &&
              files.config.at("imbalance_ratio_start") == 2.0 &&
              files.metrics.cell(0, "hn_alpha") == "0.2000" &&
              contains(run.out, "hard_negative's loss weight 0.2 to 0.25, imbalance ratio 2 to inf"),
          label + ": a value given beside --recall-first stands");
  }
}

// ---- smart mode ------------------------------------------------------------------------

// What a smart run was given, for the controller its log is checked against.
struct SmartSetup {
  train::ControllerOptions controller;
  double hn_alpha = 0.25;
  double hn_alpha_end = 0.25;
  double ratio_start = std::numeric_limits<double>::infinity();
  double ratio_end = std::numeric_limits<double>::infinity();
  std::int64_t genuine = 0;
  std::int64_t hard_negatives = 0;
  std::vector<std::string> classes;  // the genuine ones
  std::vector<double> base_alpha;    // their loss weights by the options
};

// Feeds a controller the scores of a run's log, row by row, and checks that
// each row has that controller's rate, cycle, pressure, loss weights, draws
// and decision. Returns the controller as it stands after the last row.
train::SmartController replay_smart(const std::string& label, const RunDir& run,
                                    const SmartSetup& setup) {
  train::SmartController controller(setup.controller);
  const Table& metrics = run.metrics;
  const Table& classes = run.classes;
  const std::size_t genuine_classes = setup.classes.size();
  std::optional<train::SelectionKey> best;
  std::string wrong;
  for (std::size_t r = 0; r < metrics.rows.size(); ++r) {
    const train::Pressure pressure =
        train::pressure_values(controller.pressure(), setup.hn_alpha, setup.hn_alpha_end,
                               setup.ratio_start, setup.ratio_end, setup.genuine,
                               setup.hard_negatives);
    std::string expected =
        std::format("lr {:.3e} cycle {} pressure {:.3f} hn_alpha {:.4f} ratio {}", controller.lr(),
                    controller.cycle(), controller.pressure(), pressure.hn_alpha,
                    ratio_cell(pressure.ratio));
    std::string got = std::format("lr {} cycle {} pressure {} hn_alpha {} ratio {}",
                                  metrics.cell(r, "lr"), metrics.cell(r, "cycle"),
                                  metrics.cell(r, "pressure"), metrics.cell(r, "hn_alpha"),
                                  metrics.cell(r, "imbalance_ratio"));
    // The classes' loss weights and draws: rescue's boost, decided at the
    // last low point, or the options' weight when that is larger.
    std::map<std::int32_t, double> recalls;
    bool boosts = true;
    for (std::size_t k = 0; k < genuine_classes; ++k) {
      const std::size_t row = r * genuine_classes + k;
      const auto index = static_cast<std::int32_t>(k);
      const auto boosted = controller.rescue_alphas().find(index);
      const double alpha = boosted == controller.rescue_alphas().end()
                               ? setup.base_alpha[k]
                               : std::max(setup.base_alpha[k], boosted->second);
      const auto repeated = controller.rescue_repeats().find(index);
      const int repeat = repeated == controller.rescue_repeats().end() ? 1 : repeated->second;
      // A boost that sits on a rounding edge may fall either way for a recall
      // read back at six decimals.
      const double deficit = boosted == controller.rescue_alphas().end()
                                 ? 0.0
                                 : (boosted->second - 1.0) /
                                       std::max(setup.controller.rescue_alpha_max - 1.0, 1e-9);
      const double draws = (setup.controller.rescue_oversample_max - 1) * deficit;
      const bool on_edge = std::abs(draws - std::floor(draws) - 0.5) < 1e-4;
      const int logged = std::stoi(classes.cell(row, "repeat"));
      boosts = boosts && classes.cell(row, "class") == setup.classes[k] &&
               std::abs(classes.number(row, "alpha") - alpha) < 0.0015 &&
               (logged == repeat || (on_edge && std::abs(logged - repeat) == 1));
      recalls[index] = classes.number(row, "recall");
    }
    const train::SelectionKey key =
        train::selection_key(metrics.cell(r, "target_met") == "1",
                             metrics.number(r, "specificity"), metrics.number(r, "recall"));
    const bool improved = !best || key > *best;
    if (improved) {
      best = key;
    }
    (void)controller.observe(key);
    const std::optional<train::CycleEnd> end = controller.finish_epoch(improved, true, recalls);
    std::string event;
    if (end) {
      event = std::string(train::cycle_event_name(end->event));
      std::string rescued;
      for (std::size_t k = 0; k < genuine_classes; ++k) {
        if (controller.rescue_alphas().contains(static_cast<std::int32_t>(k))) {
          rescued += (rescued.empty() ? "" : ",") + setup.classes[k];
        }
      }
      if (!rescued.empty()) {
        event += " rescue:" + rescued;
      }
    }
    expected += std::format(" event '{}'", event);
    got += std::format(" event '{}'", metrics.cell(r, "event"));
    if (wrong.empty() && (expected != got || !boosts)) {
      wrong = std::format(" (epoch {}: {}{}; expected {})", r, got,
                          boosts ? "" : ", and the classes' weights or draws differ", expected);
    }
  }
  check(wrong.empty(),
        label + ": every row has the rate, cycle, pressure, weights, draws and decision of a "
                "controller fed the log's own scores" + wrong);
  return controller;
}

// The record in a checkpoint against a controller.
void expect_controller_record(const std::string& label, const std::string& checkpoint_path,
                              const train::SmartController& controller) {
  const Json extra = Json::parse(ckpt::load(checkpoint_path, false).meta.extra);
  const Json& record = extra.at("controller_state");
  std::vector<std::string> names;
  if (record.is_object()) {
    for (const Json& snapshot : record.at("snapshots")) {
      names.push_back(snapshot.at(1).get<std::string>());
    }
  }
  check(record.is_object() && record.at("cycle") == controller.cycle() &&
            record.at("epoch_in_cycle") == controller.epoch_in_cycle() &&
            about(record.at("p_try").get<double>(), controller.pressure(), 1e-12) &&
            about(record.at("p_stable").get<double>(), controller.stable_pressure(), 1e-12) &&
            about(record.at("step").get<double>(), controller.step(), 1e-12) &&
            record.at("rewinds") == controller.rewinds() &&
            record.at("ceiling") == controller.at_ceiling() &&
            record.at("cycles_since_best") == controller.cycles_since_best() &&
            record.at("milestone_key").is_null() != controller.has_milestone() &&
            names == controller.snapshots(),
        label + ": the last checkpoint holds that controller's record");
}

void check_smart(const Paths& paths) {
  const std::string label = "smart";
  const Json facts = mined_case(paths);
  const std::string h5 = paths.file(facts.at("file").get<std::string>());
  const TrainSplit split(facts);
  std::vector<std::string> genuine_classes = facts.at("classes").get<std::vector<std::string>>();
  genuine_classes.pop_back();
  const auto arguments = [&](const fs::path& dir, int epochs) {
    return with({h5, "--out-dir", to_utf8(dir), "--epochs", std::to_string(epochs), "--smart", "1",
                 "--lr-cycle-epochs", "2", "--pressure-step", "0.5", "--max-rewinds", "1",
                 "--keep-top-k", "2", "--imbalance-ratio-start", "1", "--imbalance-ratio", "2",
                 "--hn-alpha", "0.1", "--hn-alpha-end", "0.3", "--patience", "0"},
                kSmall);
  };
  SmartSetup setup;
  setup.controller.lr_max = 3e-4;
  setup.controller.lr_min = 3e-5;  // level 1: lr / 10
  setup.controller.cycle_epochs = 2;
  setup.controller.pressure_step = 0.5;
  setup.controller.max_rewinds = 1;
  setup.controller.keep_top_k = 2;
  setup.controller.target_recall = 0.8;
  setup.hn_alpha = 0.1;
  setup.hn_alpha_end = 0.3;
  setup.ratio_start = 1.0;
  setup.ratio_end = 2.0;
  setup.genuine = split.genuine;
  setup.hard_negatives = split.negatives;
  setup.classes = genuine_classes;
  setup.base_alpha = {1.0, 1.0, 1.0};
  const std::string suffix(ckpt::kCheckpointSuffix);
  const auto snapshot_files = [&](const train::SmartController& controller) {
    std::vector<std::string> names;
    for (const std::string& name : controller.snapshots()) {
      names.push_back(name + suffix);
    }
    std::sort(names.begin(), names.end());
    return names;
  };

  // ---- six epochs, three cycles
  const fs::path dir = paths.dir("smart_straight");
  const Run done = train_run(label, arguments(dir, 6));
  check(contains(done.out,
                 "smart level 1: 6 epochs in cycles of 2, lr 3.00e-04 down to 3.00e-05, pressure "
                 "step 0.5, at most 1 rewinds, rescue off, no early stop, 2 snapshots kept\n"),
        label + ": the run says how the controller is set");
  const RunDir straight = read_run(label, dir, 6, 3);
  if (!straight.complete) {
    return;
  }
  const train::SmartController after_six = replay_smart(label, straight, setup);
  {
    static const std::regex tagged(R"(^epoch +\d+  loss .*  \[c\d+ p \d\.\d\d lr \d\.\de-0\d\]( \*)?$)");
    std::size_t tagged_lines = 0;
    std::size_t decisions = 0;
    for (const std::string& line : split_lines(done.out)) {
      tagged_lines += std::regex_search(line, tagged) ? 1 : 0;
      decisions += line.starts_with("  cycle ") && contains(line, "  ->  pressure ") ? 1 : 0;
    }
    check(tagged_lines == 6 && decisions == 3,
          std::format("{}: each epoch's line names its cycle, pressure and rate, each cycle's "
                      "end its decision ({} and {})", label, tagged_lines, decisions));
    check(contains(done.out,
                   std::format("  cycle 2: {}  ->  pressure {:.2f} (stable {:.2f}, step {:.3f}, "
                               "rewinds {})\n",
                               straight.metrics.cell(5, "event"), after_six.pressure(),
                               after_six.stable_pressure(), after_six.step(),
                               after_six.rewinds())),
          label + ": the decision's line says where the controller stands after it");
  }
  check(after_six.has_milestone(),
        label + ": a cycle met the target, so there is a milestone (the checks below need one)");
  check(fs::is_regular_file(dir / "cycle_best.ckpt.h5") &&
            fs::is_regular_file(dir / "milestone.ckpt.h5") == after_six.has_milestone(),
        label + ": the cycle's best checkpoint and the milestone are in the run directory");
  check(files_in(dir / "snapshots") == snapshot_files(after_six) &&
            after_six.snapshots().size() <= 2,
        std::format("{}: snapshots/ holds the cycles' best checkpoints the controller kept ({})",
                    label, join(files_in(dir / "snapshots"), ", ")));
  expect_controller_record(label, straight.last_path(), after_six);
  {
    const ckpt::Checkpoint milestone = ckpt::load(to_utf8(dir / "milestone.ckpt.h5"), true, true);
    const auto row = static_cast<std::size_t>(milestone.meta.epoch);
    check(milestone.selftest.has_value() && row < 6 &&
              straight.metrics.cell(row, "target_met") == "1" &&
              about(milestone.meta.threshold, straight.metrics.number(row, "threshold"), 1e-6) &&
              std::none_of(milestone.training.begin(), milestone.training.end(),
                           [](const ckpt::Array& a) { return a.name.starts_with("optimizer."); }),
          label + ": the milestone is an epoch that met the target, with its threshold and no "
                  "optimizer state");
    const Run info = run_cli({"ckptinfo", to_utf8(dir / "milestone.ckpt.h5"), "--verify"});
    check(info.code == 0 && contains(info.out, " - passed"),
          label + ": ckptinfo --verify passes on the milestone");
    ++checks;
    expect_refusal(label + ", resuming from the milestone",
                   run_cli(with({"train"}, with(arguments(paths.dir("smart_refused"), 8),
                                                {"--resume", to_utf8(dir / "milestone.ckpt.h5")}))),
                   "holds no training state");
    check(!fs::exists(paths.dir("smart_refused")),
          label + ": a refused resume leaves no directory");
  }

  // ---- the same run cut in the middle of its second cycle
  {
    const fs::path cut_dir = paths.dir("smart_cut");
    (void)train_run(label + ", first part", arguments(cut_dir, 3));
    const Run resumed = train_run(label + ", resumed",
                                  with(arguments(cut_dir, 6), {"--resume", to_utf8(cut_dir)}));
    check(contains(resumed.out, " at epoch 3\n") && epoch_lines(resumed.out) == 3,
          label + ", resumed: carries on in the middle of a cycle");
    const RunDir cut = read_run(label + ", resumed", cut_dir, 6, 3);
    if (cut.complete) {
      expect_same_run(label + ", resumed", cut, straight);
      check(files_in(cut_dir / "snapshots") == files_in(dir / "snapshots"),
            label + ", resumed: the same snapshots");
      std::string where;
      check(same_arrays(ckpt::load(to_utf8(cut_dir / "milestone.ckpt.h5")).model,
                        ckpt::load(to_utf8(dir / "milestone.ckpt.h5")).model, &where) &&
                same_arrays(ckpt::load(to_utf8(cut_dir / "cycle_best.ckpt.h5")).model,
                            ckpt::load(to_utf8(dir / "cycle_best.ckpt.h5")).model, &where),
            label + ", resumed: the same milestone and cycle's best (" + where + ")");
    }
  }

  // ---- resumed from a checkpoint older than the controller's files. The run
  // went on to epoch 5 after the checkpoint of epoch 2 was written, so the
  // cycle's best on disk is of epoch 4 or 5 - not the epoch the checkpoint's
  // record ranks. Carried on for one epoch under a floor no sample reaches,
  // that epoch is the cycle's best there is: the file left from later must
  // not stand for it (and become the milestone).
  {
    const std::string behind = label + ", resumed behind its files";
    const fs::path behind_dir = paths.dir("smart_behind");
    const fs::path kept_dir = paths.dir("smart_behind_kept");
    (void)train_run(behind + ", first part", arguments(behind_dir, 3));
    const std::vector<std::string> early = role_files(behind_dir, "last");
    if (early.size() != 1) {
      check(false, behind + ": the first part leaves one last checkpoint");
    } else {
      const fs::path kept = kept_dir / mic::util::to_path(early.front());
      fs::create_directories(kept_dir);
      fs::copy_file(behind_dir / mic::util::to_path(early.front()), kept);
      (void)train_run(behind + ", second part",
                      with(arguments(behind_dir, 6), {"--resume", to_utf8(behind_dir)}));
      const fs::path cycle_best = behind_dir / "cycle_best.ckpt.h5";
      const int later = ckpt::load(to_utf8(cycle_best), false).meta.epoch;
      check(later > 2, behind + ": the cycle's best on disk is of a later epoch than the "
                                "checkpoint (the check needs that)");
      const Run again = train_run(behind, with(arguments(behind_dir, 4),
                                               {"--resume", to_utf8(kept), "--min-threshold",
                                                "0.999999"}));
      check(contains(again.out,
                     std::format("  cycle_best.ckpt.h5 is of epoch {}, after the checkpoint: the "
                                 "cycle's best starts over\n",
                                 later)) &&
                contains(again.out, "its 3 line(s) from epoch 3 on are dropped"),
            behind + ": says which files are of later epochs, and that the logs' later lines "
                     "are dropped");
      const Table metrics = read_csv(behind_dir / "metrics.csv");
      check(metrics.rows.size() == 4 && metrics.cell(3, "epoch") == "3" &&
                metrics.cell(3, "target_met") == "0",
            behind + ": metrics.csv has each epoch once, the last below the target");
      check(ckpt::load(to_utf8(cycle_best), false).meta.epoch == 3,
            behind + ": the cycle's best is the epoch that was run, not the file left from "
                     "later");
      std::error_code error;
      if (fs::is_regular_file(behind_dir / "milestone.ckpt.h5", error)) {
        const ckpt::Checkpoint milestone =
            ckpt::load(to_utf8(behind_dir / "milestone.ckpt.h5"), false);
        check(milestone.meta.epoch != 3,
              behind + ": an epoch below the target does not become the milestone");
      }
    }
  }

  // ---- a cycle that fails. A threshold floor no sample reaches keeps every
  // epoch below the target from here on.
  const std::vector<std::string> blocked{"--resume", to_utf8(dir), "--min-threshold", "0.999999"};
  {
    const ckpt::Checkpoint before = ckpt::load(straight.last_path(), true, true);
    const bool moments = std::any_of(before.training.begin(), before.training.end(),
                                     [](const ckpt::Array& a) {
                                       return a.name.starts_with("optimizer.") && !all_zero(a);
                                     });
    check(moments, label + ": before the rewind the optimizer holds moments");
  }
  const Run rewound = train_run(label + ", rewind", with(arguments(dir, 8), blocked));
  const RunDir eight = read_run(label + ", rewind", dir, 8, 3);
  if (!eight.complete) {
    return;
  }
  const train::SmartController after_eight = replay_smart(label + ", rewind", eight, setup);
  check(eight.metrics.cell(6, "target_met") == "0" && eight.metrics.cell(7, "target_met") == "0",
        label + ", rewind: under the floor no epoch meets the target (the check needs that)");
  check(eight.metrics.cell(7, "event") == "rewind" && after_eight.rewinds() == 1 &&
            about(after_eight.step(), 0.25, 1e-12) &&
            about(after_eight.pressure(), after_eight.stable_pressure() + 0.25, 1e-12),
        std::format("{}, rewind: the failed cycle is taken back, and the next try is half a step "
                    "above the milestone's pressure (event '{}', pressure {:.3f})", label,
                    eight.metrics.cell(7, "event"), after_eight.pressure()));
  check(contains(rewound.out,
                 std::format("  cycle 3: rewind  ->  pressure {:.2f} (stable {:.2f}, step 0.250, "
                             "rewinds 1)\n",
                             after_eight.pressure(), after_eight.stable_pressure())),
        label + ", rewind: the run says so");
  {
    const ckpt::Checkpoint last = ckpt::load(eight.last_path(), true, true);
    const ckpt::Checkpoint milestone = ckpt::load(to_utf8(dir / "milestone.ckpt.h5"), true, true);
    std::string where;
    check(same_arrays(last.model, milestone.model, &where),
          label + ", rewind: the weights are the milestone's again, bit for bit (" + where + ")");
    std::size_t slots = 0;
    bool fresh = true;
    for (const ckpt::Array& array : last.training) {
      if (array.name.starts_with("optimizer.")) {
        ++slots;
        fresh = fresh && all_zero(array);
      }
    }
    check(slots == 3 * tiny_layout().trained && fresh,
          std::format("{}, rewind: the optimizer is a fresh one ({} tensors)", label, slots));
    const ckpt::Array* const seen = array_named(last.training, "miner.seen");
    check(seen != nullptr && !all_zero(*seen),
          label + ", rewind: the miner's record is kept");
    check(last.meta.epoch == 7 && last.meta.threshold == milestone.meta.threshold,
          label + ", rewind: the checkpoint's threshold is the one that belongs to its weights");
    expect_controller_record(label + ", rewind", eight.last_path(), after_eight);
  }

  // ---- and again: the ceiling, then holding there
  const Run capped = train_run(label + ", ceiling", with(arguments(dir, 12), blocked));
  const RunDir twelve = read_run(label + ", ceiling", dir, 12, 3);
  if (!twelve.complete) {
    return;
  }
  const train::SmartController after_twelve = replay_smart(label + ", ceiling", twelve, setup);
  check(twelve.metrics.cell(9, "event") == "ceiling" && twelve.metrics.cell(11, "event") == "hold" &&
            after_twelve.at_ceiling() &&
            twelve.metrics.cell(10, "pressure") ==
                std::format("{:.3f}", after_twelve.stable_pressure()) &&
            twelve.metrics.cell(11, "pressure") == twelve.metrics.cell(10, "pressure"),
        std::format("{}, ceiling: a second failure makes the milestone's pressure the ceiling, "
                    "and the run stays there (events '{}' and '{}')", label,
                    twelve.metrics.cell(9, "event"), twelve.metrics.cell(11, "event")));
  check(contains(capped.out, "  cycle 4: ceiling  ->  pressure ") &&
            contains(capped.out, "  cycle 5: hold  ->  pressure "),
        label + ", ceiling: the run says so");
  check(files_in(dir / "snapshots") == snapshot_files(after_twelve),
        label + ", ceiling: snapshots/ still holds what the controller kept");
  expect_controller_record(label + ", ceiling", twelve.last_path(), after_twelve);

  // ---- --smart alone is level 3; its config starts the same run again
  const std::string small = paths.file("u8_no_test_split.h5");
  {
    const fs::path level_dir = paths.dir("smart_level");
    const Run level = train_run(label + ", --smart alone",
                                with({small, "--out-dir", to_utf8(level_dir), "--smart", "--epochs",
                                      "2", "--no-pretrained", "--input-size", "32"},
                                     kCpu));
    check(contains(level.out,
                   "smart level 3: 2 epochs in cycles of 10, lr 3.00e-04 down to 1.20e-05, "
                   "pressure step 0.25, at most 3 rewinds, rescue on (average 0.5), patience 5 "
                   "cycles, 3 snapshots kept\n"),
          label + ": --smart alone is level 3");
    const RunDir first = read_run(label + ", --smart alone", level_dir, 2, 3);
    if (first.complete) {
      const Json& config = first.config;
      check(config.at("smart") == 3 && config.at("lr_cycle_epochs") == 10 &&
                config.at("patience") == 5 && config.at("rescue") == true &&
                config.at("keep_top_k") == 3 && config.at("max_rewinds") == 3 &&
                config.at("pressure_step") == 0.25 && config.at("epochs") == 2 &&
                about(config.at("lr_min").get<double>(), 3e-4 / 25.0, 1e-12),
            label + ": config.json has the level's values and what was given beside it");
      check(first.metrics.cell(0, "cycle") == "0" && first.metrics.cell(1, "cycle") == "0" &&
                first.metrics.cell(1, "event").empty() && first.metrics.cell(0, "lr") == "3.000e-04",
            label + ": two epochs of a cycle of ten make no decision");
      const fs::path again_dir = paths.dir("smart_level_again");
      const Run again = train_run(label + ", from its config",
                                  {"--config", to_utf8(level_dir / "config.json"), "--out-dir",
                                   to_utf8(again_dir)});
      const RunDir second = read_run(label + ", from its config", again_dir, 2, 3);
      check(second.complete && !contains(again.out, "note: ") &&
                rows_without(second.metrics, "epoch_time_s") ==
                    rows_without(first.metrics, "epoch_time_s"),
            label + ": the config a smart run wrote starts the same run again");
      const Json derived = config.value("_derived", Json::object());
      check(derived.contains("lr_cycle_epochs") && derived.contains("patience") &&
                derived.contains("rescue") && !derived.contains("epochs") &&
                !derived.contains("smart"),
            label + ": config.json says which values the level gave (" + derived.dump() + ")");
      // The same file with another level: that level's run, not level 3's
      // values pinned.
      const Run lower = run_cli({"train", "--config", to_utf8(level_dir / "config.json"),
                                 "--smart", "1", "--dry-run", "--out-dir",
                                 to_utf8(paths.dir("smart_level_lower"))});
      check(lower.code == 0 &&
                contains(lower.out,
                         "smart level 1: 2 epochs in cycles of 3, lr 3.00e-04 down to 3.00e-05, "
                         "pressure step 0.5, at most 1 rewinds, rescue off, patience 3 cycles, "
                         "2 snapshots kept\n"),
            label + ": the config of a level 3 run with --smart 1 is a level 1 run (" +
                tail(lower.out) + ")");
    }
  }

  // ---- patience counts cycles
  {
    const fs::path patient_dir = paths.dir("smart_patience");
    const Run patient = train_run(
        label + ", patience",
        with({small, "--out-dir", to_utf8(patient_dir), "--smart", "1", "--lr-cycle-epochs", "2",
              "--epochs", "10", "--patience", "1", "--lr", "1e-30", "--weight-decay", "0",
              "--min-threshold", "0.99", "--no-pretrained", "--input-size", "32"},
             kCpu));
    check(epoch_lines(patient.out) == 4 &&
              contains(patient.out, "early stop: no improvement for 1 cycles\n"),
          std::format("{}: a cycle without a better epoch ends a run with --patience 1 ({} "
                      "epochs run)", label, epoch_lines(patient.out)));
  }
}

// ---- class rescue ----------------------------------------------------------------------

void check_rescue(const Paths& paths) {
  const std::string label = "rescue";
  const Json facts = mined_case(paths);
  const std::string h5 = paths.file(facts.at("file").get<std::string>());
  const TrainSplit split(facts);
  std::vector<std::string> genuine_classes = facts.at("classes").get<std::vector<std::string>>();
  genuine_classes.pop_back();
  // Up to nine draws of a class, so that one a sixteenth of the target behind
  // is drawn twice: over seeds 0 to 7 the class furthest behind after the
  // first cycle was an eighth of the target to all of it behind.
  const auto arguments = [&](const fs::path& dir, int epochs) {
    return with({h5, "--out-dir", to_utf8(dir), "--epochs", std::to_string(epochs), "--smart", "1",
                 "--lr-cycle-epochs", "2", "--rescue", "--rescue-alpha-max", "4",
                 "--rescue-oversample-max", "9", "--keep-top-k", "0", "--class-alpha", "loop=0.5",
                 "--imbalance-ratio", "1", "--patience", "0"},
                kSmall);
  };
  SmartSetup setup;
  setup.controller.lr_max = 3e-4;
  setup.controller.lr_min = 3e-5;
  setup.controller.cycle_epochs = 2;
  setup.controller.pressure_step = 0.5;
  setup.controller.max_rewinds = 1;
  setup.controller.keep_top_k = 0;
  setup.controller.rescue = true;
  setup.controller.rescue_alpha_max = 4.0;
  setup.controller.rescue_oversample_max = 9;
  setup.controller.rescue_ema = 0.5;
  setup.controller.target_recall = 0.8;
  setup.ratio_start = 1.0;
  setup.ratio_end = 1.0;
  setup.genuine = split.genuine;
  setup.hard_negatives = split.negatives;
  setup.classes = genuine_classes;
  setup.base_alpha = {1.0, 0.5, 1.0};

  const fs::path dir = paths.dir("rescue_straight");
  const Run done = train_run(label, arguments(dir, 8));
  check(contains(done.out, "rescue on (average 0.5), no early stop, 0 snapshots kept\n"),
        label + ": the run says rescue is on");
  const RunDir straight = read_run(label, dir, 8, 3);
  if (!straight.complete) {
    return;
  }
  const train::SmartController controller = replay_smart(label, straight, setup);
  bool boosted = false;
  bool repeated = false;
  bool named = false;
  for (std::size_t r = 0; r < straight.classes.rows.size(); ++r) {
    boosted = boosted || straight.classes.number(r, "alpha") > 1.0;
    repeated = repeated || straight.classes.cell(r, "repeat") != "1";
  }
  for (std::size_t r = 0; r < straight.metrics.rows.size(); ++r) {
    named = named || contains(straight.metrics.cell(r, "event"), " rescue:");
  }
  check(boosted && repeated && named,
        std::format("{}: a class behind the target is boosted - a larger loss weight, more "
                    "draws, named in the event (weight {}, draws {}, named {})", label, boosted,
                    repeated, named));
  check(!fs::exists(dir / "snapshots"), label + ": --keep-top-k 0 leaves no snapshots folder");
  {
    const ckpt::Checkpoint last = ckpt::load(straight.last_path(), false);
    bool same = last.meta.rescue.size() == controller.rescue_alphas().size();
    for (const ckpt::Rescue& entry : last.meta.rescue) {
      const auto alpha = controller.rescue_alphas().find(entry.class_index);
      same = same && alpha != controller.rescue_alphas().end() &&
             about(entry.alpha, alpha->second, 1e-4) && entry.repeat >= 1;
    }
    check(same, std::format("{}: the checkpoint lists the classes boosted from here on ({})", label,
                            last.meta.rescue.size()));
    expect_controller_record(label, straight.last_path(), controller);
  }

  // Cut in the middle of a cycle that trains under a boost.
  const fs::path cut_dir = paths.dir("rescue_cut");
  (void)train_run(label + ", first part", arguments(cut_dir, 3));
  (void)train_run(label + ", resumed", with(arguments(cut_dir, 8), {"--resume", to_utf8(cut_dir)}));
  const RunDir cut = read_run(label + ", resumed", cut_dir, 8, 3);
  if (cut.complete) {
    check(straight.classes.cell(6, "repeat") != "1" || straight.classes.cell(7, "repeat") != "1" ||
              straight.classes.cell(8, "repeat") != "1" ||
              straight.classes.number(6, "alpha") > 1.0 ||
              straight.classes.number(7, "alpha") > 1.0 || straight.classes.number(8, "alpha") > 1.0,
          label + ", resumed: the run is cut while a class is boosted (the check needs that)");
    expect_same_run(label + ", resumed", cut, straight);
  }
}

// ---- averaged weights ------------------------------------------------------------------

void check_ema(const Paths& paths) {
  const std::string label = "ema";
  const std::string h5 = paths.file("train_mined.h5");
  const auto arguments = [&](const fs::path& dir, int epochs) {
    return with({h5, "--out-dir", to_utf8(dir), "--epochs", std::to_string(epochs),
                 "--imbalance-ratio", "1", "--lr-schedule", "constant", "--warmup-epochs", "0",
                 "--patience", "0"},
                kSmall);
  };
  const std::vector<std::string> averaged{"--ema", "0.9"};
  const fs::path dir = paths.dir("ema_straight");
  const Run done = train_run(label, with(arguments(dir, 4), averaged));
  check(contains(done.out,
                 "weight averaging: decay 0.9 - validation, the thresholds and the checkpoints "
                 "use the averaged weights\n"),
        label + ": the run says the weights are averaged");
  const RunDir straight = read_run(label, dir, 4, 3);
  if (!straight.complete) {
    return;
  }
  {
    const ckpt::Checkpoint last = ckpt::load(straight.last_path(), true, true);
    std::size_t raw = 0;
    bool paired = true;
    for (const ckpt::Array& array : last.training) {
      if (array.name.starts_with("raw.")) {
        paired = paired && raw < last.model.size() &&
                 array.name == "raw." + last.model[raw].name &&
                 array.shape == last.model[raw].shape;
        ++raw;
      }
    }
    const ckpt::Array* const raw_fc = array_named(last.training, "raw.fc.weight");
    const ckpt::Array* const raw_conv = array_named(last.training, "raw.conv1.weight");
    check(raw == last.model.size() && names_of(last.model) == tiny_layout().names && paired,
          std::format("{}: the last checkpoint keeps the trained weights beside the averaged "
                      "ones ({} tensors)", label, raw));
    check(raw_fc != nullptr && raw_conv != nullptr &&
              raw_fc->data != array_named(last.model, "fc.weight")->data &&
              raw_conv->data != array_named(last.model, "conv1.weight")->data,
          label + ": and the two differ");
    const Json extra = Json::parse(last.meta.extra);
    // Every genuine sample and as many hard negatives an epoch, in batches of
    // 32; the first step of the run sets the average.
    const TrainSplit split(mined_case(paths));
    const std::int64_t steps = (split.genuine + split.budget(1.0) + 31) / 32;
    check(extra.at("ema_decay") == 0.9 && extra.at("ema_updates") == 4 * steps - 1,
          std::format("{}: the checkpoint has the decay and the number of updates ({} after {} "
                      "steps)", label, extra.at("ema_updates").dump(), 4 * steps));
    const ckpt::Checkpoint best = ckpt::load(straight.best_path(), true, true);
    check(!best.has_training && names_of(best.model) == tiny_layout().names,
          label + ": the best checkpoint holds the averaged weights alone");
  }
  {
    Run info = run_cli({"ckptinfo", to_utf8(dir), "--verify"});
    check(info.code == 0 && contains(info.out, " - passed"),
          label + ": ckptinfo --verify passes on the best checkpoint");
    info = run_cli({"ckptinfo", straight.last_path(), "--verify"});
    check(info.code == 0 && contains(info.out, " - passed"), label + ": and on the last");
    // The validation scores in the log are those of the weights in the
    // checkpoint.
    const auto best_row = static_cast<std::size_t>(epoch_in(straight.best));
    const Run scored = run_cli({"evaluate", straight.best_path(), h5, "--split", "validate",
                                "--device", "cpu", "--out-dir", to_utf8(paths.dir("ema_eval"))});
    const double auroc = number_after(scored.out, R"(genuine-vs-HN AUROC\s*:\s*([0-9.]+))");
    check(scored.code == 0 && about(auroc, straight.metrics.number(best_row, "auroc"), 1e-4),
          std::format("{}: mic evaluate on the validation split gives the log's ROC area for the "
                      "best epoch ({} against {})", label, auroc,
                      straight.metrics.cell(best_row, "auroc")));
  }

  // Cut in two.
  const fs::path cut_dir = paths.dir("ema_cut");
  (void)train_run(label + ", first part", with(arguments(cut_dir, 2), averaged));
  (void)train_run(label + ", resumed",
                  with(with(arguments(cut_dir, 4), averaged), {"--resume", to_utf8(cut_dir)}));
  const RunDir cut = read_run(label + ", resumed", cut_dir, 4, 3);
  if (cut.complete) {
    expect_same_run(label + ", resumed", cut, straight);
  }

  // Carried on without averaging: from the trained weights.
  {
    const fs::path plain_dir = paths.dir("ema_dropped");
    const Run plain = train_run(label + ", resumed without --ema",
                                with(arguments(plain_dir, 5), {"--resume", straight.last_path()}));
    const RunDir dropped = read_run(label + ", resumed without --ema", plain_dir, 1, 3, 4);
    if (dropped.complete) {
      const ckpt::Checkpoint last = ckpt::load(dropped.last_path(), true, true);
      const bool raw = std::any_of(last.training.begin(), last.training.end(),
                                   [](const ckpt::Array& a) { return a.name.starts_with("raw."); });
      check(!contains(plain.out, "weight averaging") && !raw &&
                Json::parse(last.meta.extra).at("ema_decay").is_null(),
            label + ": a run resumed without --ema carries on with one set of weights");
    }
  }
  // And averaging switched on for a run that had none.
  {
    const std::string small = paths.file("u8_no_test_split.h5");
    const fs::path late_dir = paths.dir("ema_late");
    const std::vector<std::string> base =
        with({small, "--out-dir", to_utf8(late_dir), "--no-pretrained", "--input-size", "32"},
             kCpu);
    (void)train_run(label + ", a run without", with(base, {"--epochs", "1"}));
    const Run late = train_run(label + ", resumed with --ema",
                               with(base, {"--epochs", "2", "--ema", "--resume", to_utf8(late_dir)}));
    const RunDir files = read_run(label + ", resumed with --ema", late_dir, 2, 3);
    if (files.complete) {
      const ckpt::Checkpoint last = ckpt::load(files.last_path(), true, true);
      check(contains(late.out, "weight averaging: decay 0.999") &&
                array_named(last.training, "raw.fc.weight") != nullptr &&
                Json::parse(last.meta.extra).at("ema_decay") == 0.999,
            label + ": --ema alone is 0.999, and may start at a resume");
    }
  }
  // A smart run's cycle checkpoint keeps the trained weights beside the
  // averaged ones, for a rewind to train on from, and no optimizer. It is
  // not something to resume from, and both commands say so.
  {
    const std::string small = paths.file("u8_no_test_split.h5");
    const fs::path smart_dir = paths.dir("ema_smart");
    const std::vector<std::string> base =
        with({small, "--no-pretrained", "--input-size", "32", "--smart", "1", "--lr-cycle-epochs",
              "2", "--epochs", "2", "--ema", "0.9", "--patience", "0"},
             kCpu);
    (void)train_run(label + ", a smart run", with(base, {"--out-dir", to_utf8(smart_dir)}));
    const fs::path kept_path = smart_dir / "cycle_best.ckpt.h5";
    check(fs::is_regular_file(kept_path), label + ", a smart run: cycle_best.ckpt.h5 is written");
    if (fs::is_regular_file(kept_path)) {
      const ckpt::Checkpoint kept = ckpt::load(to_utf8(kept_path), true, true);
      const Run info = run_cli({"ckptinfo", to_utf8(kept_path), "--verify"});
      check(kept.has_training && !kept.resumable &&
                array_named(kept.training, "raw.fc.weight") != nullptr && info.code == 0 &&
                contains(info.out, " - passed") &&
                contains(info.out,
                         "training state: the trained weights beside the averaged ones, no "
                         "optimizer (a checkpoint for use, not for resuming)\n"),
            label + ", a smart run: the cycle's checkpoint has both sets of weights and no "
                    "optimizer, and ckptinfo says which");
      const fs::path refused_dir = paths.dir("ema_smart_refused");
      ++checks;
      expect_refusal(label + ", resuming from a cycle's checkpoint",
                     run_cli(with({"train"}, with(base, {"--out-dir", to_utf8(refused_dir),
                                                         "--resume", to_utf8(kept_path)}))),
                     "holds no training state");
      check(!fs::exists(refused_dir), label + ": a refused resume leaves no directory");
    }
  }
}

// ---- a frozen backbone -----------------------------------------------------------------

void check_freeze(const Paths& paths) {
  const std::string label = "freeze";
  const std::string h5 = paths.file("train_mined.h5");
  const Layout& tiny = tiny_layout();
  const fs::path weights_file = paths.dir("tiny.weights.h5");
  write_tiny_weights(weights_file);
  const std::string weights_path = to_utf8(weights_file);
  const std::vector<std::string> common =
      with({"--input-size", "native", "--batch-size", "32", "--target-recall", "0.8",
            "--recall-agg", "macro", "--imbalance-ratio", "1", "--patience", "0",
            "--freeze-epochs", "2"},
           kCpu);

  // From weights in a file: what is frozen must still be the file's.
  const fs::path dir = paths.dir("freeze_weights");
  const std::vector<std::string> from_file =
      with({h5, "--out-dir", to_utf8(dir), "--weights", weights_path}, common);
  const Run done = train_run(label, with(from_file, {"--epochs", "2"}));
  check(contains(done.out, "  epoch 0: backbone frozen - training the final layer only (" +
                               millions(tiny.backbone_parameters) + ")\n") &&
            !contains(done.out, "backbone unfrozen") && !contains(done.out, "warning: "),
        label + ": the run says the backbone is frozen");
  const RunDir frozen = read_run(label, dir, 2, 3);
  if (!frozen.complete) {
    return;
  }
  const std::vector<ckpt::Array> start = ckpt::load(weights_path).model;
  check(frozen.metrics.cell(0, "event") == "freeze" && frozen.metrics.cell(1, "event").empty(),
        label + ": the log marks the epoch the freeze starts at");
  {
    const Moved moved = moved_from(ckpt::load(frozen.last_path()).model, start);
    check(moved.weights == 0 && moved.final_layer,
          std::format("{}: after two frozen epochs every weight before the final layer is the "
                      "file's, bit for bit ({} moved), and the final layer has trained", label,
                      moved.weights));
    check(std::cmp_equal(moved.statistics, tiny.statistics),
          std::format("{}: batch normalisation followed the data ({} of {} statistics moved)",
                      label, moved.statistics, tiny.statistics));
  }
  const Run thawed = train_run(label + ", resumed",
                               with(from_file, {"--epochs", "3", "--resume", to_utf8(dir)}));
  check(contains(thawed.out, "  epoch 2: backbone unfrozen - training all of it (" +
                                 millions(tiny.backbone_parameters) + ")\n"),
        label + ": a resumed run unfreezes at the epoch it should");
  const RunDir after = read_run(label + ", resumed", dir, 3, 3);
  if (after.complete) {
    const Moved moved = moved_from(ckpt::load(after.last_path()).model, start);
    check(after.metrics.cell(2, "event") == "unfreeze" &&
              std::cmp_equal(moved.weights, tiny.trained - 2),
          std::format("{}: and then every weight trains ({} of {} before the final layer moved)",
                      label, moved.weights, tiny.trained - 2));
  }

  // Cut while frozen.
  const auto random_start = [&](const fs::path& out, int epochs) {
    return with(with({h5, "--out-dir", to_utf8(out), "--no-pretrained"}, common),
                {"--epochs", std::to_string(epochs)});
  };
  const fs::path straight_dir = paths.dir("freeze_straight");
  const Run straight_done = train_run(label + ", from random weights", random_start(straight_dir, 3));
  check(contains(straight_done.out,
                 "warning: --freeze-epochs with --no-pretrained trains the final layer on "
                 "random, untrained features for those epochs\n"),
        label + ": freezing random weights is warned about");
  const RunDir straight = read_run(label + ", from random weights", straight_dir, 3, 3);
  const fs::path cut_dir = paths.dir("freeze_cut");
  (void)train_run(label + ", first part", random_start(cut_dir, 1));
  // After one frozen epoch from the seed's random weights, everything before
  // the final layer is still what the run started from.
  std::vector<ckpt::Array> initial;
  if (const RunDir first_part = read_run(label + ", first part", cut_dir, 1, 3);
      first_part.complete) {
    initial = ckpt::load(first_part.last_path()).model;
  }
  const Run resumed = train_run(label + ", resumed while frozen",
                                with(random_start(cut_dir, 3), {"--resume", to_utf8(cut_dir)}));
  check(!contains(resumed.out, "backbone frozen") && contains(resumed.out, "  epoch 2: backbone unfrozen"),
        label + ", resumed while frozen: says only what changes");
  const RunDir cut = read_run(label + ", resumed while frozen", cut_dir, 3, 3);
  if (straight.complete && cut.complete) {
    check(straight.metrics.cell(0, "event") == "freeze" && straight.metrics.cell(1, "event").empty() &&
              straight.metrics.cell(2, "event") == "unfreeze",
          label + ": the log marks both changes");
    expect_same_run(label + ", resumed while frozen", cut, straight);
    const Moved moved = moved_from(ckpt::load(straight.last_path()).model, initial);
    check(!initial.empty() && std::cmp_equal(moved.weights, tiny.trained - 2),
          std::format("{}: once released, every weight before the final layer trains ({} of {} "
                      "moved from the starting weights)", label, moved.weights, tiny.trained - 2));
  }
}

// ---- classifier re-training ------------------------------------------------------------

void check_crt(const Paths& paths) {
  const std::string label = "crt";
  const std::string h5 = paths.file("train_mined.h5");
  // A re-training epoch draws as many samples as a main epoch: every genuine
  // one and as many hard negatives.
  const TrainSplit split(mined_case(paths));
  const std::string drawn = std::to_string(split.genuine + split.budget(1.0));
  // The main run answers the imbalance in the ways a re-training puts aside:
  // a lighter hard_negative class (--hn-alpha's default of 0.25), a logit
  // offset and a mined draw.
  const auto arguments = [&](const fs::path& dir) {
    return with({h5, "--out-dir", to_utf8(dir), "--epochs", "4", "--imbalance-ratio", "1",
                 "--lr-schedule", "constant", "--warmup-epochs", "0", "--patience", "0",
                 "--logit-adjust", "0.5"},
                kSmall);
  };
  // The main run alone.
  const fs::path dir = paths.dir("crt_resumed");
  (void)train_run(label + ", the main run", arguments(dir));
  const RunDir main_run = read_run(label + ", the main run", dir, 4, 3);
  if (!main_run.complete) {
    return;
  }
  const std::vector<ckpt::Array> best_before = ckpt::load(main_run.best_path()).model;
  const std::string best_name = main_run.best;
  const std::vector<std::string> resume{"--resume", to_utf8(dir)};
  const auto final_layer = [](const RunDir& run) {
    const std::vector<ckpt::Array> model = ckpt::load(run.last_path()).model;
    const ckpt::Array* const weight = array_named(model, "fc.weight");
    return weight == nullptr ? std::vector<float>{} : floats_of(*weight);
  };
  // A copy of the finished main run, re-trained for one epoch its own way.
  const auto retrained_copy = [&](const std::string& name, const std::vector<std::string>& more) {
    const fs::path copy_dir = paths.dir(name);
    fs::copy(dir, copy_dir, fs::copy_options::recursive);
    Run run = train_run(label + ", " + name,
                        with(arguments(copy_dir),
                             with(with({"--crt-epochs", "1"}, more),
                                  {"--resume", to_utf8(copy_dir)})));
    return std::pair{std::move(run), read_run(label + ", " + name, copy_dir, 5, 3)};
  };

  // Into a fresh directory there is no best checkpoint to start on.
  {
    const fs::path fresh_dir = paths.dir("crt_fresh");
    const Run skipped = train_run(label + ", into a fresh directory",
                                  with(arguments(fresh_dir),
                                       {"--crt-epochs", "1", "--resume", main_run.last_path()}));
    check(contains(skipped.out, "classifier re-training skipped: no best checkpoint in ") &&
              epoch_lines(skipped.out) == 0,
          label + ": with no best checkpoint in the directory the re-training is skipped, and "
                  "the run says why");
  }
  // From a fresh final layer at a rate of its own; at that rate alone; and
  // with the main run's answers to the imbalance changed at the resume.
  const auto [fresh_run, fresh] =
      retrained_copy("crt_reinit", {"--crt-reinit", "--crt-lr", "1e-3"});
  check(contains(fresh_run.out,
                 "classifier re-training: 1 epoch(s) on the frozen features of " + best_name +
                     ", from a fresh final layer; " + drawn +
                     " samples an epoch drawn evenly over the classes, lr 1.00e-03\n"),
        label + ": --crt-reinit and --crt-lr are what the run says it does");
  check(fresh.complete && fresh.metrics.cell(4, "lr") == "1.000e-03" &&
            fresh.metrics.cell(4, "event") == "crt",
        label + ": and what the log has");
  const RunDir rated = retrained_copy("crt_lr", {"--crt-lr", "1e-3"}).second;
  const RunDir plain = retrained_copy("crt_plain", {"--hn-alpha", "1", "--no-mining"}).second;

  // The re-training starts on the directory's best checkpoint, not on the
  // weights the run ended with: a copy with another run's best in its place.
  {
    const fs::path other_dir = paths.dir("crt_other");
    (void)train_run(label + ", another run",
                    with_option(with_option(arguments(other_dir), "--seed", "7"), "--epochs", "1"));
    const RunDir other = read_run(label + ", another run", other_dir, 1, 3);
    const fs::path swapped_dir = paths.dir("crt_swapped");
    fs::copy(dir, swapped_dir, fs::copy_options::recursive);
    if (other.complete) {
      fs::remove(swapped_dir / mic::util::to_path(best_name));
      fs::copy_file(other_dir / mic::util::to_path(other.best),
                    swapped_dir / mic::util::to_path(other.best));
      const Run swapped = train_run(label + ", another best",
                                    with(arguments(swapped_dir),
                                         {"--crt-epochs", "1", "--resume", to_utf8(swapped_dir)}));
      check(contains(swapped.out, "on the frozen features of " + other.best + ", from the trained "
                                  "final layer"),
            label + ", another best: the run names the checkpoint it starts on");
      const std::vector<std::string> last = role_files(swapped_dir, "last");
      check(last.size() == 1, label + ", another best: one last checkpoint");
      if (last.size() == 1) {
        const Moved moved =
            moved_from(ckpt::load(to_utf8(swapped_dir / mic::util::to_path(last[0]))).model,
                       ckpt::load(other.best_path()).model);
        check(moved.weights == 0 && moved.final_layer,
              std::format("{}, another best: the features re-trained on are the best "
                          "checkpoint's, bit for bit, not those the run ended with ({} weights "
                          "differ)", label, moved.weights));
      }
    }
  }

  // One epoch of re-training on the finished run.
  const Run first = train_run(label + ", one epoch", with(arguments(dir), with(resume, {"--crt-epochs", "1"})));
  check(contains(first.out,
                 "classifier re-training: 1 epoch(s) on the frozen features of " + best_name +
                     ", from the trained final layer; " + drawn +
                     " samples an epoch drawn evenly over the classes, lr 3.00e-05\n") &&
            !contains(first.out, "nothing to do"),
        label + ": a finished run takes the re-training at a resume, on its best checkpoint");
  {
    static const std::regex line(R"(^epoch +4  loss .*  \[crt\]( \*)?$)");
    bool tagged = false;
    for (const std::string& text : split_lines(first.out)) {
      tagged = tagged || std::regex_search(text, line);
    }
    check(tagged && epoch_lines(first.out) == 1 &&
              contains(first.out, "classifier re-training done: best is epoch "),
          label + ": its epoch is numbered on from the main run's and marked");
  }
  const RunDir one = read_run(label + ", one epoch", dir, 5, 3);
  if (!one.complete) {
    return;
  }
  check(one.metrics.cell(4, "event") == "crt" && one.metrics.cell(4, "lr") == "3.000e-05" &&
            one.metrics.cell(4, "hn_alpha") == "1.0000" && one.metrics.cell(4, "pressure").empty() &&
            one.classes.cell(12, "alpha") == "1.000" && one.classes.cell(14, "alpha") == "1.000",
        label + ": the log has the event, the rate of --lr / 10 and every loss weight at 1");
  {
    const ckpt::Checkpoint last = ckpt::load(one.last_path(), true, true);
    const Moved moved = moved_from(last.model, best_before);
    check(moved.weights == 0 && moved.final_layer && moved.statistics > 0,
          std::format("{}: only the final layer moved from the best checkpoint's weights ({} "
                      "other weights moved)", label, moved.weights));
    check(last.meta.epoch == 4 && Json::parse(last.meta.extra).at("crt_done") == 1,
          label + ": the last checkpoint says one epoch of re-training is done");
    check(epoch_in(one.best) == best_epoch_by_log(one.metrics) &&
              contains(first.out,
                       std::format("best is epoch {} ({})", epoch_in(one.best),
                                   epoch_in(one.best) == 4 ? "a re-trained final layer"
                                                           : "the main run's; re-training did "
                                                             "not rank higher")),
          label + ": the best checkpoint is replaced only by a re-trained epoch that ranks higher");
    // A new optimizer: it has seen the final layer and nothing else.
    std::size_t before_final = 0;
    bool untouched = true;
    bool final_moments = false;
    for (const ckpt::Array& array : last.training) {
      if (!array.name.starts_with("optimizer.")) {
        continue;
      }
      if (array.name.starts_with("optimizer.fc.")) {
        final_moments = final_moments || !all_zero(array);
      } else {
        ++before_final;
        untouched = untouched && all_zero(array);
      }
    }
    check(before_final == 3 * (tiny_layout().trained - 2) && untouched && final_moments,
          std::format("{}: the optimizer is a new one - moments for the final layer and none "
                      "left of the main run's ({} tensors before it)", label, before_final));
  }
  // What the re-training puts aside, and what it takes.
  const std::vector<float> trained = final_layer(one);
  if (plain.complete) {
    std::string where;
    const bool same_weights = same_arrays(ckpt::load(plain.last_path()).model,
                                          ckpt::load(one.last_path()).model, &where);
    check(rows_without(plain.metrics, "epoch_time_s").back() ==
                  rows_without(one.metrics, "epoch_time_s").back() &&
              same_weights,
          label + ": resumed with --hn-alpha 1 and --no-mining it is the same epoch to the last "
                  "bit - every class weighs 1 and the draw is the even one, whatever the main "
                  "run used (" + where + ")");
  }
  if (rated.complete && fresh.complete) {
    const std::vector<float> at_rate = final_layer(rated);
    check(!trained.empty() && !at_rate.empty() && at_rate != trained,
          label + ": --crt-lr is the rate the final layer trains at");
    check(!at_rate.empty() && final_layer(fresh) != at_rate,
          label + ": --crt-reinit starts it from other weights");
  }

  // A second epoch carries on from the first; in all, the run that did
  // everything in one go.
  const Run second = train_run(label + ", carried on", with(arguments(dir), with(resume, {"--crt-epochs", "2"})));
  check(contains(second.out,
                 "classifier re-training: 1 epoch(s) carrying on after 1 of them; " + drawn +
                     " samples an epoch drawn evenly over the classes, lr 3.00e-05\n") &&
            epoch_lines(second.out) == 1,
        label + ": a run resumed part-way through its re-training carries on");
  const RunDir two = read_run(label + ", carried on", dir, 6, 3);
  const fs::path straight_dir = paths.dir("crt_straight");
  const Run whole = train_run(label + ", in one go", with(arguments(straight_dir), {"--crt-epochs", "2"}));
  check(epoch_lines(whole.out) == 6 &&
            contains(whole.out, "classifier re-training: 2 epoch(s) on the frozen features of "),
        label + ": in one go, the re-training follows the main run");
  const RunDir straight = read_run(label + ", in one go", straight_dir, 6, 3);
  if (two.complete && straight.complete) {
    expect_same_run(label + ", carried on", two, straight);
    check(Json::parse(ckpt::load(two.last_path(), false).meta.extra).at("crt_done") == 2 &&
              epoch_in(two.last) == 5,
          label + ": the last checkpoint is of the last re-trained epoch");
  }
  const Run again = train_run(label + ", nothing left", with(arguments(dir), with(resume, {"--crt-epochs", "2"})));
  check(contains(again.out,
                 "nothing to do: the checkpoint is at epoch 5, past the run's epochs and 2 of "
                 "classifier re-training (--crt-epochs is 2)\n") &&
            read_csv(dir / "metrics.csv").rows.size() == 6,
        label + ": a run whose re-training is done has nothing to do");

  // A main epoch added afterwards ends at other weights than the ones the
  // re-training was made on: it is done again.
  {
    const Run more = train_run(label + ", an epoch more",
                               with(with_option(arguments(dir), "--epochs", "7"),
                                    with(resume, {"--crt-epochs", "2"})));
    const RunDir after = read_run(label + ", an epoch more", dir, 9, 3);
    check(epoch_lines(more.out) == 3 &&
              contains(more.out, "classifier re-training: 2 epoch(s) on the frozen features of ") &&
              after.complete && after.metrics.cell(6, "event").empty() &&
              after.metrics.cell(7, "event") == "crt" && after.metrics.cell(8, "event") == "crt" &&
              Json::parse(ckpt::load(after.last_path(), false).meta.extra).at("crt_done") == 2,
          label + ": a main epoch added after a re-training is followed by the whole of the "
                  "re-training again");
  }

  // Averaged weights end where the re-training starts: its epochs train the
  // one network that is then used.
  {
    const auto averaged = [&](const fs::path& out, int crt_epochs) {
      return with(with_option(arguments(out), "--epochs", "2"),
                  {"--ema", "0.9", "--crt-epochs", std::to_string(crt_epochs)});
    };
    const fs::path whole_dir = paths.dir("crt_ema_straight");
    (void)train_run(label + ", averaged, in one go", averaged(whole_dir, 2));
    const RunDir uncut = read_run(label + ", averaged, in one go", whole_dir, 4, 3);
    const fs::path cut_dir = paths.dir("crt_ema_cut");
    (void)train_run(label + ", averaged, first part", averaged(cut_dir, 1));
    const RunDir part = read_run(label + ", averaged, first part", cut_dir, 3, 3);
    if (part.complete) {
      const ckpt::Checkpoint last = ckpt::load(part.last_path(), true, true);
      const Json extra = Json::parse(last.meta.extra);
      const bool raw = std::any_of(last.training.begin(), last.training.end(),
                                   [](const ckpt::Array& a) { return a.name.starts_with("raw."); });
      check(!raw && extra.at("ema_decay").is_null() && extra.at("ema_updates").is_null() &&
                last.resumable,
            label + ", averaged: a re-trained checkpoint holds one set of weights - the "
                    "averaging ended with the main run");
    }
    (void)train_run(label + ", averaged, carried on",
                    with(averaged(cut_dir, 2), {"--resume", to_utf8(cut_dir)}));
    const RunDir cut = read_run(label + ", averaged, carried on", cut_dir, 4, 3);
    if (uncut.complete && cut.complete) {
      expect_same_run(label + ", averaged, carried on", cut, uncut);
    }
  }
}

// ---- the labeller's confidence ---------------------------------------------------------

void check_confidence(const Paths& paths) {
  const std::string label = "confidence";
  const std::string h5 = paths.file("model_bands4_f16_weighted.h5");
  const auto run_with = [&](const std::string& name, int epochs, std::vector<std::string> more) {
    const fs::path dir = paths.dir(name);
    const Run run = train_run(
        label + ", " + name,
        with(with({h5, "--out-dir", to_utf8(dir), "--epochs", std::to_string(epochs),
                   "--no-pretrained", "--input-size", "native", "--batch-size", "32",
                   "--target-recall", "0.6", "--recall-agg", "macro"},
                  more),
             kCpu));
    return std::pair{run, read_run(label + ", " + name, dir, static_cast<std::size_t>(epochs), 3)};
  };
  // What the file holds.
  std::int64_t train_rated = 0;
  std::int64_t train_genuine = 0;
  std::int64_t val_rated = 0;
  std::int64_t val_genuine = 0;
  {
    const data::SnippetFile file = data::SnippetFile::open(h5);
    const auto count = [&file](data::Split split, std::int64_t& rated, std::int64_t& genuine) {
      for (const std::int64_t row : file.split_rows(split)) {
        const auto i = static_cast<std::size_t>(row);
        if (file.labels()[i] != file.hard_negative_index()) {
          ++genuine;
          rated += file.confidence()[i] > 0 ? 1 : 0;
        }
      }
    };
    count(data::Split::train, train_rated, train_genuine);
    count(data::Split::validate, val_rated, val_genuine);
  }

  const auto [weighted_run, weighted] = run_with("weighted", 2, {"--confidence-weight", "0.2"});
  check(contains(weighted_run.out,
                 std::format("confidence weighting (linear, min 0.2): 5->1.00  4->0.80  3->0.60  "
                             "2->0.40  1->0.20; unrated and hard negatives 1.00; {} of {} genuine "
                             "training samples rated\n",
                             train_rated, train_genuine)),
        label + ": the run lists the weight of each rating and how many samples are rated");
  check(contains(weighted_run.out,
                 std::format("validation recall is weighted the same way ({} of {} genuine "
                             "validation samples rated)",
                             val_rated, val_genuine)),
        label + ": and says validation recall is weighted too");
  const auto [train_only_run, train_only] =
      run_with("train_only", 2, {"--confidence-weight", "0.2", "--confidence-train-only"});
  const auto [plain_run, plain] = run_with("unweighted", 1, {});
  if (!weighted.complete || !train_only.complete || !plain.complete) {
    return;
  }
  check(weighted.metrics.cell(0, "recall_weighted") == "1" &&
            weighted.metrics.cell(1, "recall_weighted") == "1" &&
            train_only.metrics.cell(0, "recall_weighted") == "0" &&
            plain.metrics.cell(0, "recall_weighted") == "0",
        label + ": the log says which runs weighted their validation recall");
  check(!contains(train_only_run.out, "validation recall is weighted") &&
            !contains(plain_run.out, "confidence weighting"),
        label + ": --confidence-train-only and an unweighted run say nothing of it");
  // Training is the same with and without --confidence-train-only; what
  // differs is how validation counts.
  bool same_training = true;
  bool same_recall = true;
  for (std::size_t r = 0; r < 2; ++r) {
    same_training = same_training &&
                    weighted.metrics.cell(r, "train_loss") == train_only.metrics.cell(r, "train_loss") &&
                    weighted.metrics.cell(r, "auroc") == train_only.metrics.cell(r, "auroc");
    same_recall = same_recall &&
                  weighted.metrics.cell(r, "max_recall") == train_only.metrics.cell(r, "max_recall");
  }
  check(same_training,
        label + ": --confidence-train-only leaves the training as it is - the same loss and "
                "ROC area");
  check(!same_recall,
        std::format("{}: weighted, validation recall is another number ({} against {})", label,
                    weighted.metrics.cell(1, "max_recall"), train_only.metrics.cell(1, "max_recall")));
  check(weighted.metrics.cell(0, "train_loss") != plain.metrics.cell(0, "train_loss"),
        std::format("{}: the weights change the training loss ({} against {} unweighted)", label,
                    weighted.metrics.cell(0, "train_loss"), plain.metrics.cell(0, "train_loss")));
  {
    const ckpt::Meta both = ckpt::load(weighted.best_path(), false).meta;
    const ckpt::Meta one = ckpt::load(train_only.best_path(), false).meta;
    const ckpt::Meta none = ckpt::load(plain.best_path(), false).meta;
    check(both.confidence_weighting && both.confidence_weighting->validation &&
              both.confidence_weighting->min == 0.2 && both.confidence_weighting->curve == "linear" &&
              one.confidence_weighting && !one.confidence_weighting->validation &&
              !none.confidence_weighting,
          label + ": the checkpoints say how the run was weighted");
  }
  {
    const auto [stepped_run, stepped] = run_with(
        "stepped", 1, {"--confidence-weight", "0.2", "--confidence-curve", "step:3",
                       "--confidence-train-only"});
    check(contains(stepped_run.out,
                   "confidence weighting (step:3, min 0.2): 5->1.00  4->1.00  3->1.00  2->0.20  "
                   "1->0.20;"),
          label + ": --confidence-curve shapes the weights");
    check(stepped.complete &&
              ckpt::load(stepped.best_path(), false).meta.confidence_weighting->curve == "step:3",
          label + ": and is kept in the checkpoint");
  }
  // A file without the column.
  {
    const std::string small = paths.file("u8_no_test_split.h5");
    const fs::path dir = paths.dir("no_column");
    const Run run = train_run(label + ", no column",
                              with({small, "--out-dir", to_utf8(dir), "--epochs", "1",
                                    "--no-pretrained", "--input-size", "32", "--confidence-weight",
                                    "0.5"},
                                   kCpu));
    const RunDir files = read_run(label + ", no column", dir, 1, 3);
    check(contains(run.out, "note: --confidence-weight 0.5 has no effect: " + small +
                                " has no 'confidence' column") &&
              files.complete && files.metrics.cell(0, "recall_weighted") == "0" &&
              !ckpt::load(files.best_path(), false).meta.confidence_weighting,
          label + ": a file without ratings trains unweighted, with a note");
  }
}

// ---- augmentations ---------------------------------------------------------------------

void check_augment(const Paths& paths) {
  const std::string label = "augment";
  const std::string h5 = paths.file("train_mined.h5");
  const auto arguments = [&](const fs::path& dir, int epochs) {
    return with({h5, "--out-dir", to_utf8(dir), "--epochs", std::to_string(epochs),
                 "--imbalance-ratio", "1", "--patience", "0"},
                kSmall);
  };
  const std::vector<std::string> augmented{"--augment", "hflip", "--augment", "rot90:p=0.5",
                                           "--augment", "rotation:degrees=20"};
  const fs::path dir = paths.dir("augment_straight");
  const Run done = train_run(label, with(arguments(dir, 3), augmented));
  check(contains(done.out,
                 "augmentations (training split only): hflip (p 0.5), rot90 (p 0.5), rotation "
                 "within 20 degrees (p 0.5)\n"),
        label + ": the run lists its augmentations");
  const RunDir straight = read_run(label, dir, 3, 3);
  if (!straight.complete) {
    return;
  }
  check(straight.config.at("augment") ==
            Json::array({"hflip", "rot90:p=0.5", "rotation:degrees=20"}),
        label + ": config.json has them as they were given");
  const fs::path plain_dir = paths.dir("augment_none");
  const Run plain_done = train_run(label + ", none", arguments(plain_dir, 1));
  const RunDir plain = read_run(label + ", none", plain_dir, 1, 3);
  check(!contains(plain_done.out, "augmentations") && plain.complete &&
            plain.metrics.cell(0, "train_loss") != straight.metrics.cell(0, "train_loss"),
        label + ": they change what the network trains on");

  const fs::path cut_dir = paths.dir("augment_cut");
  (void)train_run(label + ", first part", with(arguments(cut_dir, 1), augmented));
  (void)train_run(label + ", resumed",
                  with(with(arguments(cut_dir, 3), augmented), {"--resume", to_utf8(cut_dir)}));
  const RunDir cut = read_run(label + ", resumed", cut_dir, 3, 3);
  if (cut.complete) {
    expect_same_run(label + ", resumed", cut, straight);
  }

  // From a config file, in train.py's two spellings.
  {
    const fs::path config_path = paths.dir("augment.json");
    const fs::path config_dir = paths.dir("augment_config");
    Json config = Json::object();
    config["h5"] = paths.file("u8_no_test_split.h5");
    config["epochs"] = 1;
    config["no_pretrained"] = true;
    config["input_size"] = 32;
    config["device"] = "cpu";
    config["no_progress"] = true;
    config["out_dir"] = to_utf8(config_dir);
    config["augment"] = Json::array(
        {"vflip", Json::object({{"name", "rotation"}, {"degrees", 10}, {"p", 1}})});
    std::ofstream(config_path, std::ios::binary) << config.dump(2);
    const Run from_config = train_run(label + ", from a config", {"--config", to_utf8(config_path)});
    check(contains(from_config.out,
                   "augmentations (training split only): vflip (p 0.5), rotation within 10 "
                   "degrees (p 1)\n"),
          label + ": a config file's list, strings and {\"name\": ...} objects alike");
    const RunDir files = read_run(label + ", from a config", config_dir, 1, 3);
    check(files.complete &&
              files.config.at("augment") == Json::array({"vflip", "rotation:degrees=10,p=1"}),
          label + ": and the run's own config.json has them as text");
  }
}

// ---- refusals --------------------------------------------------------------------------

void check_refusals(const Paths& paths, bool cuda) {
  const std::string h5 = paths.file("model_rgb8_native.h5");
  const fs::path dir = paths.dir("refused");
  const auto arguments = [&](std::vector<std::string> more) {
    return with({"train", "--out-dir", to_utf8(dir), "--no-pretrained", "--device", "cpu",
                 "--no-progress"},
                more);
  };
  const auto write = [&](const std::string& name, const std::string& text) {
    const fs::path path = paths.dir(name);
    std::ofstream out(path, std::ios::binary);
    out << text;
    return to_utf8(path);
  };
  struct Refusal {
    std::string name;
    std::vector<std::string> arguments;
    std::string message;
  };
  std::vector<Refusal> refusals{
      {"no dataset", {}, "the dataset .h5 file is required"},
      {"--epochs 0", {h5, "--epochs", "0"}, "--epochs must be at least 1"},
      {"--batch-size 1", {h5, "--batch-size", "1"}, "--batch-size must be 2 to 65536"},
      {"--input-size 16", {h5, "--input-size", "16"}, "at least 32 pixels a side"},
      {"--input-size big", {h5, "--input-size", "big"}, "--input-size must be a whole number"},
      {"an unknown class", {h5, "--class-alpha", "nope=1"},
       "--class-alpha: unknown class 'nope' (classes: alpha, beta, gamma, hard_negative)"},
      {"hard_negative's weight", {h5, "--class-alpha", "hard_negative=1"}, "use --hn-alpha"},
      {"--display-channel 5", {h5, "--display-channel", "5"},
       "--display-channel 5 is out of range for 3-channel images"},
      {"--imbalance-ratio 0.5", {h5, "--imbalance-ratio", "0.5"},
       "--imbalance-ratio must be at least 1"},
      {"--target-recall 0", {h5, "--target-recall", "0"}, "--target-recall must be in (0, 1]"},
      {"--hn-margin 1", {h5, "--hn-margin", "1"}, "--hn-margin must be in [0, 1)"},
      {"--class-alpha-auto 1", {h5, "--class-alpha-auto", "1"}, "BETA must be in [0, 1)"},
      {"--momentum 1", {h5, "--momentum", "1"}, "--momentum must be in [0, 1)"},
      {"--lr 0", {h5, "--lr", "0"}, "--lr must be a positive number"},
      {"--mining-random-frac 2", {h5, "--mining-random-frac", "2"},
       "--mining-random-frac must be in [0, 1]"},
      {"a config that is not there", {h5, "--config", to_utf8(paths.dir("no_such.json"))},
       "--config: cannot read"},
      {"a config with an unknown key", {h5, "--config", write("bad_key.json", R"({"epoch": 3})")},
       "--config: unknown option 'epoch'"},
      {"a config with a wrong value",
       {h5, "--config", write("bad_value.json", R"({"epochs": "three"})")},
       "--config: 'epochs' must be a whole number"},
      {"a config with the controller and a ramp",
       {h5, "--config", write("both.json", R"({"smart": 3, "ramp_epochs": 2})")},
       "--smart and --ramp-epochs cannot be combined"},
      {"--smart with --ramp-epochs", {h5, "--smart", "2", "--ramp-epochs", "3"},
       "--smart and --ramp-epochs cannot be combined"},
      {"--rescue without --smart", {h5, "--rescue"}, "--rescue needs --smart"},
      {"--smart 9", {h5, "--smart", "9"}, "--smart: the level must be 1 to 5, got 9"},
      {"--recall-first 0", {h5, "--recall-first", "0"},
       "--recall-first: the level must be 1 to 5, got 0"},
      {"--ema 1", {h5, "--ema", "1"}, "--ema: the decay must be in (0, 1)"},
      {"--pressure-step 0", {h5, "--smart", "--pressure-step", "0"},
       "--pressure-step must be in (0, 1]"},
      {"--lr-cycle-epochs 0", {h5, "--smart", "--lr-cycle-epochs", "0"},
       "--lr-cycle-epochs must be at least 1"},
      {"--confidence-curve alone", {h5, "--confidence-curve", "power:2"},
       "--confidence-curve needs --confidence-weight"},
      {"--confidence-curve wavy", {h5, "--confidence-weight", "0.5", "--confidence-curve", "wavy"},
       "--confidence-curve: "},
      {"--confidence-weight 2", {h5, "--confidence-weight", "2"},
       "--confidence-weight: MIN must be in [0, 1]"},
      {"--crt-lr 0", {h5, "--crt-epochs", "1", "--crt-lr", "0"},
       "--crt-lr must be a positive number"},
      {"an unknown augmentation", {h5, "--augment", "blur"},
       "--augment: unknown augmentation 'blur'"},
      {"an augmentation of train.py", {h5, "--augment", "colorjitter"},
       "'colorjitter' is an augmentation of train.py that mic train does not have"},
      {"an augmentation given twice", {h5, "--augment", "hflip", "--augment", "hflip:p=1"},
       "'hflip' is given twice"},
      {"quarter turns of an input that is not square",
       {h5, "--augment", "rot90", "--input-size", "native"},
       "augmentation 'rot90' needs a square input; this run's is 40x36"},
      {"a config that is not JSON", {h5, "--config", write("not_json.json", "epochs = 3\n")},
       "--config: not valid JSON"},
      {"snippets too small for native", {paths.file("u8_no_test_split.h5"), "--input-size",
                                         "native"},
       "the network would get 12x10"},
      {"no training sample", {paths.file("opt_all_removed.h5")},
       "the training split holds no genuine sample"},
      {"not a dataset", {paths.file("bad_not_hdf5.h5")}, "bad_not_hdf5.h5"},
      {"no such dataset", {paths.file("no_such.h5")}, "no_such.h5"},
  };
  if (!cuda) {
    refusals.push_back({"--device cuda without CUDA", {h5, "--device", "cuda"},
                        "CUDA was requested"});
  }
  for (const Refusal& refusal : refusals) {
    ++checks;
    std::vector<std::string> all = arguments(refusal.arguments);
    if (refusal.name == "--device cuda without CUDA") {
      all = with({"train", "--out-dir", to_utf8(dir), "--no-pretrained"}, refusal.arguments);
    }
    expect_refusal("refused, " + refusal.name, run_cli(all), refusal.message);
    check(!fs::exists(dir), std::format("refused, {}: no directory is made", refusal.name));
  }

  // What the command line itself turns down.
  const std::vector<Refusal> usage{
      {"--arch vgg", {h5, "--arch", "vgg"}, "--arch"},
      {"--lr abc", {h5, "--lr", "abc"}, "--lr"},
      {"an option given twice", {h5, "--input-size", "40", "--input-size", "50"}, "--input-size"},
      {"an unknown option", {h5, "--smrt"}, "--smrt"},
      {"two augmentations after one --augment", {h5, "--augment", "hflip", "vflip"}, "vflip"},
      {"two datasets", {h5, h5}, ""},
  };
  for (const Refusal& refusal : usage) {
    const Run done = run_cli(arguments(refusal.arguments));
    check(done.code != 0 && done.code != 1 && contains(done.out + done.err, refusal.message),
          std::format("usage, {}: turned down by the command line (exit {})", refusal.name,
                      done.code));
    check(!fs::exists(dir), std::format("usage, {}: no directory is made", refusal.name));
  }

  const Run help = run_cli({"train", "--help"});
  bool listed = help.code == 0;
  {
    train::Options o;
    for (const train::OptionSpec& spec : train::option_specs(o)) {
      listed = listed && (spec.name == "h5" || contains(help.out, "--" + spec.name));
    }
  }
  check(listed, "help: every option of the table is listed");
}

// ---- CUDA ------------------------------------------------------------------------------

void check_cuda_runs(const Paths& paths) {
  const std::string label = "cuda";
  const std::string h5 = paths.file("model_rgb8_reduced.h5");
  const fs::path dir = paths.dir("cuda");
  const std::vector<std::string> arguments =
      with({h5, "--out-dir", to_utf8(dir), "--no-pretrained", "--input-size", "96", "--epochs",
            "8", "--batch-size", "32", "--target-recall", "0.8", "--recall-agg", "macro",
            "--amp", "--device", "cuda"},
           kQuiet);
  const Run done = train_run(label, arguments);
  check(contains(done.out, "model: resnet18, 11.2 M parameters, on cuda in mixed precision\n") &&
            contains(done.out, "  input size: 96x96 (resized from 80x72 snippets)\n"),
        label + ": trains on the GPU in mixed precision, resizing the snippets");
  const RunDir run = read_run(label, dir, 8, 3);
  if (!run.complete) {
    return;
  }
  const auto best_row = static_cast<std::size_t>(best_epoch_by_log(run.metrics));
  check(run.metrics.number(7, "train_loss") < 0.5 * run.metrics.number(0, "train_loss"),
        std::format("{}: the loss falls ({} to {})", label, run.metrics.cell(0, "train_loss"),
                    run.metrics.cell(7, "train_loss")));
  check(run.metrics.cell(best_row, "target_met") == "1" &&
            run.metrics.number(best_row, "auroc") >= 0.9,
        std::format("{}: the best epoch meets the target (AUROC {})", label,
                    run.metrics.cell(best_row, "auroc")));
  check(epoch_in(run.best) == static_cast<int>(best_row),
        label + ": the best checkpoint is the log's best epoch");
  {
    const ckpt::Checkpoint last = ckpt::load(run.last_path(), true, true);
    const ckpt::Array* const scale = array_named(last.training, "scaler.scale");
    const ckpt::Array* const tracker = array_named(last.training, "scaler.growth_tracker");
    check(scale != nullptr && tracker != nullptr && scale->type == ckpt::ElementType::float32 &&
              tracker->type == ckpt::ElementType::int64 && floats_of(*scale).at(0) > 0.0F,
          label + ": the checkpoint keeps the gradient scaler");
    check(last.meta.input_height == 96 && last.meta.input_width == 96,
          label + ": and the input size");
  }
  Run info = run_cli({"ckptinfo", to_utf8(dir), "--verify"});
  check(info.code == 0 && contains(info.out, " - passed"), label + ": ckptinfo --verify passes");
  const Run scored = run_cli({"evaluate", to_utf8(dir), h5, "--device", "cuda", "--out-dir",
                              to_utf8(paths.dir("cuda_eval"))});
  const double auroc = number_after(scored.out, R"(genuine-vs-HN AUROC\s*:\s*([0-9.]+))");
  check(scored.code == 0 && auroc >= 0.85,
        std::format("{}: mic evaluate scores the test split (exit {}, AUROC {})", label,
                    scored.code, auroc));

  // Two more epochs from the checkpoint.
  const Run resumed = train_run(
      label + ", resumed", with(with_option(arguments, "--epochs", "10"), {"--resume", to_utf8(dir)}));
  check(contains(resumed.out, " at epoch 8\n") && epoch_lines(resumed.out) == 2,
        label + ": resumes for the two epochs that were added");
  const RunDir after = read_run(label + ", resumed", dir, 10, 3);
  if (after.complete) {
    // Carrying on, not starting over: the loss stays where training left it.
    check(after.metrics.number(8, "train_loss") < 0.5 * after.metrics.number(0, "train_loss") &&
              after.metrics.number(9, "train_loss") < 0.5 * after.metrics.number(0, "train_loss"),
          std::format("{}: the resumed epochs carry on from the trained state (loss {} and {} "
                      "against {} at the start)", label, after.metrics.cell(8, "train_loss"),
                      after.metrics.cell(9, "train_loss"), after.metrics.cell(0, "train_loss")));
  }

  // The mined list, with the draw made on the GPU's numbers.
  const auto planted = mined_case(paths).at("planted_rows").get<std::set<std::int64_t>>();
  const fs::path mined_dir = paths.dir("cuda_mined");
  (void)train_run(label + ", mined",
                  with({paths.file("train_mined.h5"), "--out-dir", to_utf8(mined_dir),
                        "--no-pretrained", "--input-size", "native", "--epochs", "6",
                        "--batch-size", "32", "--target-recall", "0.8", "--recall-agg", "macro",
                        "--imbalance-ratio", "1", "--lr-schedule", "constant", "--warmup-epochs",
                        "0", "--patience", "0", "--device", "cuda"},
                       kQuiet));
  const std::size_t top12 = planted_in_top(mined_dir, planted, 12);
  const std::size_t top40 = planted_in_top(mined_dir, planted, 40);
  check(top12 + 3 >= planted.size() && top40 + 1 >= planted.size(),
        std::format("{}: the planted look-alikes head the mined list ({} in the first 12, {} in "
                    "the first 40)", label, top12, top40));

  // The controller, averaged weights, augmentations and re-training at once,
  // in mixed precision.
  const fs::path smart_dir = paths.dir("cuda_smart");
  const std::vector<std::string> smart =
      with({h5, "--out-dir", to_utf8(smart_dir), "--no-pretrained", "--input-size", "96",
            "--batch-size", "32", "--target-recall", "0.8", "--recall-agg", "macro", "--amp",
            "--device", "cuda", "--smart", "1", "--lr-cycle-epochs", "2", "--patience", "0",
            "--ema", "0.9", "--augment", "hflip", "--augment", "rotation", "--crt-epochs", "1"},
           kQuiet);
  const Run smart_done = train_run(label + ", smart", with(smart, {"--epochs", "6"}));
  const RunDir smart_run = read_run(label + ", smart", smart_dir, 7, 3);
  if (!smart_run.complete) {
    return;
  }
  check(contains(smart_done.out, "smart level 1: 6 epochs in cycles of 2") &&
            contains(smart_done.out, "weight averaging: decay 0.9") &&
            contains(smart_done.out, "augmentations (training split only): hflip (p 0.5), "
                                     "rotation within 15 degrees (p 0.5)") &&
            contains(smart_done.out, "classifier re-training: 1 epoch(s) on the frozen features of "),
        label + ", smart: the controller, averaging, augmentations and re-training run together");
  check(smart_run.metrics.number(5, "train_loss") < 0.7 * smart_run.metrics.number(0, "train_loss") &&
            smart_run.metrics.cell(6, "event") == "crt" &&
            !smart_run.metrics.cell(1, "event").empty() && smart_run.metrics.cell(0, "cycle") == "0" &&
            smart_run.metrics.cell(5, "cycle") == "2",
        std::format("{}, smart: it learns, in cycles, and ends on the re-training (loss {} to {})",
                    label, smart_run.metrics.cell(0, "train_loss"),
                    smart_run.metrics.cell(5, "train_loss")));
  check(fs::is_regular_file(smart_dir / "cycle_best.ckpt.h5"),
        label + ", smart: the cycle's best checkpoint is written");
  info = run_cli({"ckptinfo", to_utf8(smart_dir), "--verify"});
  check(info.code == 0 && contains(info.out, " - passed"),
        label + ", smart: ckptinfo --verify passes on its best checkpoint");
  // More main epochs after a re-training: the re-training is done again.
  const Run smart_more = train_run(label + ", smart resumed",
                                   with(smart, {"--epochs", "8", "--resume", to_utf8(smart_dir)}));
  const RunDir smart_after = read_run(label + ", smart resumed", smart_dir, 9, 3);
  check(contains(smart_more.out, " at epoch 7\n") && epoch_lines(smart_more.out) == 2 &&
            smart_after.complete && smart_after.metrics.cell(7, "cycle") == "3" &&
            smart_after.metrics.cell(7, "event").empty() &&
            smart_after.metrics.cell(8, "event") == "crt",
        label + ", smart resumed: an epoch added after a re-training trains all of the network "
                "again, and the re-training follows it");
}

int run(const fs::path& fixtures, const std::vector<std::string>& only) {
  Paths paths;
  paths.fixtures = fs::absolute(fixtures);
  paths.out = paths.fixtures / "train_out";
  std::error_code error;
  fs::remove_all(paths.out, error);
  fs::create_directories(paths.out);
  // Whatever the person running the tests has set must not leak in.
  set_weights_dir({});

  std::vector<std::string> ran;
  const auto wanted = [&](const std::string& name) {
    if (!only.empty() && std::none_of(only.begin(), only.end(), [&](const std::string& part) {
          return contains(name, part);
        })) {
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
  // How long each section took, for the last line.
  std::vector<std::string> times;
  const auto timed = [&](const std::string& name, const std::function<void()>& body) {
    const auto start = std::chrono::steady_clock::now();
    body();
    const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
    times.push_back(std::format("{} {:.1f}", name, took.count()));
  };
  if (wanted("parts")) {
    timed("parts", [&] {
      guarded("rng", check_rng);
      guarded("miner", check_miner);
      guarded("cap sampler", check_cap_sampler);
      guarded("balanced sampler", check_balanced_sampler);
      guarded("gather", check_gather);
      guarded("schedule", check_schedule);
      guarded("controller", check_controller);
      guarded("options", check_options);
    });
  }
  const int part_checks = checks;

  // A section of runs writes into a folder of its own, removed again when
  // the section found nothing wrong.
  const auto section = [&](const std::string& name,
                           const std::function<void(const Paths&)>& body) {
    if (!wanted(name)) {
      return;
    }
    Paths scoped = paths;
    std::string folder = name;
    std::replace(folder.begin(), folder.end(), ' ', '_');
    scoped.out = paths.out / folder;
    fs::create_directories(scoped.out);
    const std::size_t before = problems.size();
    timed(name, [&] { guarded(name, [&] { body(scoped); }); });
    if (problems.size() == before) {
      std::error_code ignored;
      fs::remove_all(scoped.out, ignored);
    }
  };
  const Machine here = machine();
  const bool cuda = here.cuda;
  section("base run", check_base_run);
  section("mined run", check_mined_and_resumed);
  section("weights", check_weights);
  section("per-class thresholds", check_per_class);
  section("sgd", check_sgd);
  section("loss options", check_loss_options);
  section("option wiring", check_option_wiring);
  section("config file", check_config_runs);
  section("early stop", check_early_stop);
  section("dry run", check_dry_run);
  section("ramp", check_ramp);
  section("smart", check_smart);
  section("rescue", check_rescue);
  section("ema", check_ema);
  section("freeze", check_freeze);
  section("crt", check_crt);
  section("confidence", check_confidence);
  section("augment", check_augment);
  section("refusals", [&](const Paths& scoped) { check_refusals(scoped, cuda); });
  if (cuda) {
    section("cuda", check_cuda_runs);
  }

  for (const std::string& problem : problems) {
    std::cout << "FAIL " << problem << '\n';
  }
  if (ran.empty()) {
    std::cout << std::format("FAIL no section is named like '{}'\n", join(only, "', '"));
    return 1;
  }
  std::cout << "seconds: " << join(times, ", ") << '\n';
  std::cout << std::format(
      "{} checks of the parts and {} of whole runs{} - mic train ran {} times and refused {}{}, "
      "{} failed\n",
      part_checks, checks - part_checks,
      std::format(" (on {} CPU threads{})", here.threads, cuda ? " and on CUDA" : ""),
      train_runs, train_refusals,
      only.empty() ? std::string() : " - sections: " + join(ran, ", "), problems.size());
  return problems.empty() ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: mic_train_test FIXTURE_DIR [SECTION...]\n";
    return 2;
  }
  // The tiny network's arithmetic is too small to share among many threads:
  // on a dozen, a run takes several times as long as on two, all of it spent
  // handing work between them. Two, unless the person running the test sets
  // OMP_NUM_THREADS. (Set here, not in the environment: Linux's OpenMP reads
  // that once, as LibTorch loads, before main.)
  if (std::getenv("OMP_NUM_THREADS") == nullptr) {
    at::set_num_threads(2);
  }
  try {
    return run(mic::util::to_path(argv[1]), std::vector<std::string>(argv + 2, argv + argc));
  } catch (const std::exception& error) {
    std::cout << "FAIL stopped by: " << error.what() << '\n';
    return 1;
  }
}
