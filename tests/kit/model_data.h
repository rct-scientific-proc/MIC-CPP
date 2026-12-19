// Dataset files a network can learn, for the tests that train or score one.
#pragma once

#include "kit/kit.h"
#include "kit/snippets.h"

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace mic::kit {

struct LearnableSpec {
  hsize_t height = 40;
  hsize_t width = 36;
  hsize_t channels = 3;
  std::string dtype = "uint8";
  std::vector<std::string> classes;  // the last is hard_negative
  std::array<std::size_t, 3> rows = {240, 160, 200};  // train, validate, test
  bool rated = false;    // a confidence column, 0..5, 0 for hard negatives
  bool curated = false;  // a removed column, about 8% of the rows
};

// A dataset a network can partly learn: each genuine class is a coarse 5x5
// pattern under noise, and a hard negative is a faint copy of some class's
// pattern - close enough to be confused. Every class is in every split.
Snippets learnable_snippets(const LearnableSpec& spec, Random& rng);

// train_mined.h5 and train_cases.json: a dataset whose training split is
// mostly hard negatives. Nearly all of them are easy - a faint trace of a
// class pattern under noise - and a dozen are planted look-alikes, drawn
// exactly as genuine samples are. Under an imbalance cap the miner should
// keep coming back to those, and they should head the list of mined hard
// negatives. train_cases.json names them.
std::string write_train_fixtures(const fs::path& out, std::uint64_t seed);

}  // namespace mic::kit
