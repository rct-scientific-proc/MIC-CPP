// Which samples an epoch trains on.
//
// The imbalance ratio (1 to infinity) caps how many hard negatives the model
// sees per epoch: every genuine sample is drawn, and at most ratio * genuine
// hard negatives. When the cap leaves some out, the miner's record of how
// difficult each hard negative has been decides which: the difficult ones are
// drawn first, mixed with a share picked at random so that the record of the
// others does not go stale.
//
// Positions throughout are indices into the training split's row list, not
// file rows.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <vector>

namespace mic::train {

// A running average, per hard negative, of how wrong the model was about it:
// 1 - P(hard_negative), between 0 and 1.
class HardNegativeMiner {
 public:
  // What a hard negative scores before it has been seen: above anything a
  // seen one can score, so new ones are drawn before those already examined.
  static constexpr double kInitialScore = 2.0;

  HardNegativeMiner(std::span<const std::int32_t> labels, std::int32_t hard_negative,
                    double ema_decay = 0.7);

  // difficulty[i] is what the model made of the sample at positions[i] this
  // epoch. Samples that are not hard negatives, and values that are not
  // finite (a sample that was drawn but not trained on), are passed over. The
  // first value seen for a sample replaces its initial score; later ones are
  // averaged in.
  void update(std::span<const std::int64_t> positions, std::span<const float> difficulty);

  // One entry per position of the split (meaningful for hard negatives).
  // Every value is exactly a float32.
  [[nodiscard]] std::span<const double> scores() const noexcept { return scores_; }
  [[nodiscard]] std::span<const std::uint8_t> seen() const noexcept { return seen_; }
  [[nodiscard]] double ema_decay() const noexcept { return ema_decay_; }

  // Puts back a saved record. Throws std::invalid_argument when it is not for
  // a split of this size.
  void restore(std::span<const double> scores, std::span<const std::uint8_t> seen,
               double ema_decay);

 private:
  std::vector<std::uint8_t> is_hard_negative_;
  std::vector<double> scores_;
  std::vector<std::uint8_t> seen_;
  double ema_decay_;
};

struct MinedSample {
  std::int64_t position = 0;
  double difficulty = 0.0;
};

// The hard negatives the miner found most difficult, most difficult first, at
// most `count` of them; only those it has seen. A hard negative that stays
// difficult is either a confusing background or a positive nobody labelled.
std::vector<MinedSample> hardest(const HardNegativeMiner& miner, std::size_t count);

class ImbalanceCapSampler {
 public:
  // miner may be null: hard negatives are then picked uniformly. Throws
  // std::invalid_argument for a ratio below 1, a random share outside 0 to 1,
  // or a split with no genuine sample.
  ImbalanceCapSampler(std::span<const std::int32_t> labels, std::int32_t hard_negative,
                      double ratio, const HardNegativeMiner* miner, double random_frac,
                      std::uint64_t seed);

  void set_ratio(double ratio);
  // Per genuine class, how many times each of its samples appears in an
  // epoch (1 when absent). The hard-negative budget stays tied to the number
  // of distinct genuine samples, so repeating a class does not bring in more
  // hard negatives.
  void set_genuine_repeats(const std::map<std::int32_t, int>& repeats);

  [[nodiscard]] std::int64_t genuine_count() const noexcept {
    return static_cast<std::int64_t>(genuine_.size());
  }
  [[nodiscard]] std::int64_t hard_negative_count() const noexcept {
    return static_cast<std::int64_t>(hard_negatives_.size());
  }
  [[nodiscard]] double ratio() const noexcept { return ratio_; }
  // Hard negatives per epoch under the current ratio.
  [[nodiscard]] std::int64_t hard_negative_budget() const noexcept;
  // Samples per epoch under the current ratio and repeats.
  [[nodiscard]] std::size_t epoch_size() const noexcept;

  // One epoch's positions, shuffled. The same seed and epoch give the same
  // draw as long as the miner's record is the same.
  [[nodiscard]] std::vector<std::int64_t> draw(int epoch) const;

  // How many samples of each class an epoch draws: the class mix the model is
  // trained under, which the classifier's bias is initialised to and logit
  // adjustment corrects for.
  [[nodiscard]] std::vector<double> epoch_class_counts(std::size_t classes) const;

 private:
  std::vector<std::int32_t> labels_;
  std::int32_t hard_negative_;
  std::vector<std::int64_t> genuine_;         // positions, in rising order
  std::vector<std::int64_t> hard_negatives_;  // likewise: draw() relies on the order
  double ratio_;
  const HardNegativeMiner* miner_;
  double random_frac_;
  std::uint64_t seed_;
  std::map<std::int32_t, int> repeats_;
};

// `count` positions an epoch, each drawn by picking a class at random among
// those present and then one of its samples at random, with replacement:
// every class, hard_negative included, gets the same share. The draw
// classifier re-training uses.
class ClassBalancedSampler {
 public:
  ClassBalancedSampler(std::span<const std::int32_t> labels, std::size_t count,
                       std::uint64_t seed);

  [[nodiscard]] std::size_t epoch_size() const noexcept { return count_; }
  [[nodiscard]] std::vector<std::int64_t> draw(int epoch) const;

 private:
  std::vector<std::vector<std::int64_t>> by_class_;  // classes present only
  std::size_t count_;
  std::uint64_t seed_;
};

// A draw as the trainer takes it: for each position drawn, in the draw's
// order, the sample's row in the file, its label and - in a run that weights
// its samples - its loss weight.
struct EpochSamples {
  std::vector<std::int64_t> rows;
  std::vector<std::int32_t> labels;
  std::vector<float> weights;  // empty when the run is not weighted
};

// rows, labels and weights are the training split's, one entry per position;
// weights may be empty. Throws std::invalid_argument for a position outside the
// split and when the three lists differ in length.
void gather(std::span<const std::int64_t> positions, std::span<const std::int64_t> rows,
            std::span<const std::int32_t> labels, std::span<const float> weights,
            EpochSamples& out);

}  // namespace mic::train
