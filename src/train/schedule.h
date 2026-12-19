// The small rules of a training run: the learning rate of an epoch, the loss
// weights of the classes, the size the network takes, which of two epochs is
// the better one.
#pragma once

#include "engine/augmentations.h"

#include <array>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace mic::train {

struct LrSchedule {
  double lr = 3e-4;
  double lr_min = 1.2e-5;
  bool cosine = true;  // false: lr throughout
  int warmup_epochs = 1;
  int epochs = 50;
};

// Linear warm-up over warmup_epochs, then a cosine from lr down to lr_min at
// the last epoch. It depends on the epoch alone, so a resumed run lands
// exactly where the schedule left off.
double scheduled_lr(const LrSchedule& schedule, int epoch);

// "N" (N x N), "HxW" or "native" (the stored size); empty means 224 x 224.
// Throws std::invalid_argument for anything else, or a side under 32 pixels:
// a ResNet halves its input five times.
std::pair<std::int64_t, std::int64_t> parse_input_size(const std::string& spec,
                                                      std::int64_t stored_height,
                                                      std::int64_t stored_width);

// Loss weights for the genuine classes from the effective number of samples
// (Cui et al. 2019): (1 - beta) / (1 - beta^n) for a class of n training
// samples, scaled so the weights of the classes present average 1. One value
// per class; classes without training samples, and hard_negative, get 1.
std::vector<double> effective_number_alphas(std::span<const std::int32_t> labels,
                                            std::int32_t hard_negative, double beta);

// "NAME=VALUE" entries as class index -> weight. Throws std::invalid_argument
// for an entry that is not of that form, an unknown class, a weight that is
// not a number, or hard_negative (which --hn-alpha sets).
std::map<std::int32_t, double> parse_class_alphas(const std::vector<std::string>& entries,
                                                  const std::vector<std::string>& classes);

// How epochs are ranked: one that meets the recall target beats one that does
// not; among those that meet it, the higher specificity wins; aggregated
// recall breaks ties (and ranks epochs below the target). Both scores count
// to nine decimals, so that rounding in the last bit ranks nothing.
using SelectionKey = std::array<double, 3>;
SelectionKey selection_key(bool target_met, double specificity, double recall);

// --augment entries as the numbers the trainer takes: "hflip", "vflip",
// "rot90" and "rotation", each alone or with settings as
// "rotation:degrees=20,p=0.3". Every one takes p, the share of samples it is
// applied to; rotation also takes degrees. Throws std::invalid_argument naming
// the entry for a name this trainer does not have, one given twice, a setting
// it does not take or a value out of range.
engine::Augmentations parse_augmentations(const std::vector<std::string>& entries);

}  // namespace mic::train
