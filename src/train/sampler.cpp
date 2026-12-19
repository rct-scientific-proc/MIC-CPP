#include "train/sampler.h"

#include "util/rng.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <iterator>
#include <numeric>
#include <stdexcept>

namespace mic::train {

namespace {

void check_ratio(double ratio) {
  if (!(ratio >= 1.0)) {
    throw std::invalid_argument(std::format("the imbalance ratio must be at least 1, got {}", ratio));
  }
}

// The first `count` entries of values become a uniform random subset of it.
void partial_shuffle(std::vector<std::int64_t>& values, std::size_t count, util::Rng& rng) {
  for (std::size_t i = 0; i < count && i + 1 < values.size(); ++i) {
    const std::size_t j = i + static_cast<std::size_t>(rng.below(values.size() - i));
    std::swap(values[i], values[j]);
  }
}

}  // namespace

// ---- HardNegativeMiner ----------------------------------------------------------

HardNegativeMiner::HardNegativeMiner(std::span<const std::int32_t> labels,
                                     std::int32_t hard_negative, double ema_decay)
    : is_hard_negative_(labels.size()),
      scores_(labels.size(), kInitialScore),
      seen_(labels.size(), 0),
      ema_decay_(ema_decay) {
  if (!(ema_decay >= 0.0 && ema_decay < 1.0)) {
    throw std::invalid_argument("the miner's decay must be in [0, 1)");
  }
  for (std::size_t i = 0; i < labels.size(); ++i) {
    is_hard_negative_[i] = labels[i] == hard_negative ? 1 : 0;
  }
}

void HardNegativeMiner::update(std::span<const std::int64_t> positions,
                               std::span<const float> difficulty) {
  if (positions.size() != difficulty.size()) {
    throw std::invalid_argument("the miner needs one difficulty per position");
  }
  for (std::size_t i = 0; i < positions.size(); ++i) {
    const std::int64_t position = positions[i];
    if (position < 0 || position >= static_cast<std::int64_t>(scores_.size())) {
      throw std::invalid_argument("a position handed to the miner is outside the split");
    }
    const auto p = static_cast<std::size_t>(position);
    const double value = difficulty[i];
    if (is_hard_negative_[p] == 0 || !std::isfinite(value)) {
      continue;
    }
    const double score =
        seen_[p] != 0 ? ema_decay_ * scores_[p] + (1.0 - ema_decay_) * value : value;
    // Kept at the precision a checkpoint stores, so that a resumed run draws
    // exactly what the run it continues would have drawn.
    scores_[p] = static_cast<double>(static_cast<float>(score));
    seen_[p] = 1;
  }
}

void HardNegativeMiner::restore(std::span<const double> scores,
                                std::span<const std::uint8_t> seen, double ema_decay) {
  if (scores.size() != scores_.size() || seen.size() != seen_.size()) {
    throw std::invalid_argument(std::format(
        "the saved mining record is for a training split of {} samples; this one has {}",
        scores.size(), scores_.size()));
  }
  if (!(ema_decay >= 0.0 && ema_decay < 1.0)) {
    throw std::invalid_argument("the saved mining record has a decay outside [0, 1)");
  }
  scores_.assign(scores.begin(), scores.end());
  seen_.assign(seen.begin(), seen.end());
  ema_decay_ = ema_decay;
}

std::vector<MinedSample> hardest(const HardNegativeMiner& miner, std::size_t count) {
  const std::span<const double> scores = miner.scores();
  const std::span<const std::uint8_t> seen = miner.seen();
  std::vector<MinedSample> found;
  for (std::size_t p = 0; p < scores.size(); ++p) {
    // Only hard negatives are ever marked seen.
    if (seen[p] != 0) {
      found.push_back({static_cast<std::int64_t>(p), scores[p]});
    }
  }
  std::stable_sort(found.begin(), found.end(), [](const MinedSample& a, const MinedSample& b) {
    return a.difficulty > b.difficulty;
  });
  if (found.size() > count) {
    found.resize(count);
  }
  return found;
}

// ---- ImbalanceCapSampler ----------------------------------------------------------

ImbalanceCapSampler::ImbalanceCapSampler(std::span<const std::int32_t> labels,
                                         std::int32_t hard_negative, double ratio,
                                         const HardNegativeMiner* miner, double random_frac,
                                         std::uint64_t seed)
    : labels_(labels.begin(), labels.end()),
      hard_negative_(hard_negative),
      ratio_(ratio),
      miner_(miner),
      random_frac_(random_frac),
      seed_(seed) {
  check_ratio(ratio);
  if (!(random_frac >= 0.0 && random_frac <= 1.0)) {
    throw std::invalid_argument(
        std::format("the random share of the hard-negative budget must be in [0, 1], got {}",
                    random_frac));
  }
  for (std::size_t i = 0; i < labels_.size(); ++i) {
    (labels_[i] == hard_negative ? hard_negatives_ : genuine_)
        .push_back(static_cast<std::int64_t>(i));
  }
  if (genuine_.empty()) {
    throw std::invalid_argument("the training split holds no genuine sample");
  }
  if (miner != nullptr && miner->scores().size() != labels_.size()) {
    throw std::invalid_argument("the miner is for a split of another size");
  }
}

void ImbalanceCapSampler::set_ratio(double ratio) {
  check_ratio(ratio);
  ratio_ = ratio;
}

void ImbalanceCapSampler::set_genuine_repeats(const std::map<std::int32_t, int>& repeats) {
  std::map<std::int32_t, int> kept;
  for (const auto& [label, repeat] : repeats) {
    if (repeat < 1) {
      throw std::invalid_argument("a class's repeat factor must be at least 1");
    }
    if (repeat > 1 && label != hard_negative_) {
      kept[label] = repeat;
    }
  }
  repeats_ = std::move(kept);
}

std::int64_t ImbalanceCapSampler::hard_negative_budget() const noexcept {
  const auto all = static_cast<std::int64_t>(hard_negatives_.size());
  if (std::isinf(ratio_)) {
    return all;
  }
  const double wanted = std::round(ratio_ * static_cast<double>(genuine_.size()));
  return wanted >= static_cast<double>(all) ? all : static_cast<std::int64_t>(wanted);
}

std::size_t ImbalanceCapSampler::epoch_size() const noexcept {
  std::size_t total = genuine_.size() + static_cast<std::size_t>(hard_negative_budget());
  for (const auto& [label, repeat] : repeats_) {
    const auto of_class = static_cast<std::size_t>(std::count_if(
        genuine_.begin(), genuine_.end(),
        [&](std::int64_t p) { return labels_[static_cast<std::size_t>(p)] == label; }));
    total += of_class * static_cast<std::size_t>(repeat - 1);
  }
  return total;
}

std::vector<std::int64_t> ImbalanceCapSampler::draw(int epoch) const {
  util::Rng rng(seed_ * 100003ULL + static_cast<std::uint64_t>(epoch));

  std::vector<std::int64_t> positions = genuine_;
  for (const auto& [label, repeat] : repeats_) {
    for (int copy = 1; copy < repeat; ++copy) {
      for (const std::int64_t p : genuine_) {
        if (labels_[static_cast<std::size_t>(p)] == label) {
          positions.push_back(p);
        }
      }
    }
  }

  const auto budget = static_cast<std::size_t>(hard_negative_budget());
  if (budget >= hard_negatives_.size()) {
    positions.insert(positions.end(), hard_negatives_.begin(), hard_negatives_.end());
  } else {
    const auto random_share =
        static_cast<std::size_t>(std::llround(random_frac_ * static_cast<double>(budget)));
    const std::size_t mined = miner_ == nullptr || random_share >= budget ? 0 : budget - random_share;
    std::vector<std::int64_t> drawn;
    if (mined > 0) {
      // Weighted sampling without replacement (Efraimidis and Spirakis): give
      // each candidate the key log(u) / weight and keep the largest keys.
      // That is the same distribution as drawing one at a time with
      // probability proportional to weight among those left.
      const std::span<const double> scores = miner_->scores();
      std::vector<std::pair<double, std::int64_t>> keyed(hard_negatives_.size());
      for (std::size_t i = 0; i < hard_negatives_.size(); ++i) {
        const std::int64_t p = hard_negatives_[i];
        const double weight = scores[static_cast<std::size_t>(p)] + 1e-8;
        keyed[i] = {std::log(rng.uniform()) / weight, p};
      }
      std::nth_element(keyed.begin(), keyed.begin() + static_cast<std::ptrdiff_t>(mined),
                       keyed.end(), [](const auto& a, const auto& b) { return a > b; });
      // nth_element settles which candidates are in front, not their order:
      // that is the library's, and differs between compilers. The mined are
      // put in rising order, and so are the rest, so that the epoch's order
      // depends on the seed and the scores alone.
      drawn.resize(mined);
      for (std::size_t i = 0; i < mined; ++i) {
        drawn[i] = keyed[i].second;
      }
      std::sort(drawn.begin(), drawn.end());
      // The rest of the budget, uniformly from those not mined: the hard
      // negatives, which are in rising order, less the mined ones.
      std::vector<std::int64_t> rest;
      rest.reserve(hard_negatives_.size() - mined);
      std::set_difference(hard_negatives_.begin(), hard_negatives_.end(), drawn.begin(),
                          drawn.end(), std::back_inserter(rest));
      partial_shuffle(rest, budget - mined, rng);
      drawn.insert(drawn.end(), rest.begin(),
                   rest.begin() + static_cast<std::ptrdiff_t>(budget - mined));
    } else {
      drawn = hard_negatives_;
      partial_shuffle(drawn, budget, rng);
      drawn.resize(budget);
    }
    positions.insert(positions.end(), drawn.begin(), drawn.end());
  }

  rng.shuffle(positions);
  return positions;
}

std::vector<double> ImbalanceCapSampler::epoch_class_counts(std::size_t classes) const {
  std::vector<double> counts(classes, 0.0);
  for (const std::int64_t p : genuine_) {
    const std::int32_t label = labels_[static_cast<std::size_t>(p)];
    if (label >= 0 && static_cast<std::size_t>(label) < classes) {
      const auto repeat = repeats_.find(label);
      counts[static_cast<std::size_t>(label)] += repeat == repeats_.end() ? 1.0 : repeat->second;
    }
  }
  if (hard_negative_ >= 0 && static_cast<std::size_t>(hard_negative_) < classes) {
    counts[static_cast<std::size_t>(hard_negative_)] =
        static_cast<double>(hard_negative_budget());
  }
  return counts;
}

// ---- ClassBalancedSampler ---------------------------------------------------------

ClassBalancedSampler::ClassBalancedSampler(std::span<const std::int32_t> labels,
                                           std::size_t count, std::uint64_t seed)
    : count_(count), seed_(seed) {
  std::map<std::int32_t, std::vector<std::int64_t>> grouped;
  for (std::size_t i = 0; i < labels.size(); ++i) {
    grouped[labels[i]].push_back(static_cast<std::int64_t>(i));
  }
  if (grouped.empty()) {
    throw std::invalid_argument("the training split is empty");
  }
  for (auto& entry : grouped) {
    by_class_.push_back(std::move(entry.second));
  }
}

std::vector<std::int64_t> ClassBalancedSampler::draw(int epoch) const {
  util::Rng rng(seed_ * 7919ULL + static_cast<std::uint64_t>(epoch));
  std::vector<std::int64_t> positions(count_);
  for (std::int64_t& position : positions) {
    const std::vector<std::int64_t>& members =
        by_class_[static_cast<std::size_t>(rng.below(by_class_.size()))];
    position = members[static_cast<std::size_t>(rng.below(members.size()))];
  }
  return positions;
}

void gather(std::span<const std::int64_t> positions, std::span<const std::int64_t> rows,
            std::span<const std::int32_t> labels, std::span<const float> weights,
            EpochSamples& out) {
  if (labels.size() != rows.size() || (!weights.empty() && weights.size() != rows.size())) {
    throw std::invalid_argument("gather: the split's rows, labels and weights differ in length");
  }
  out.rows.resize(positions.size());
  out.labels.resize(positions.size());
  out.weights.resize(weights.empty() ? 0 : positions.size());
  for (std::size_t i = 0; i < positions.size(); ++i) {
    if (positions[i] < 0 || static_cast<std::size_t>(positions[i]) >= rows.size()) {
      throw std::invalid_argument("gather: a position outside the training split");
    }
    const auto p = static_cast<std::size_t>(positions[i]);
    out.rows[i] = rows[p];
    out.labels[i] = labels[p];
    if (!weights.empty()) {
      out.weights[i] = weights[p];
    }
  }
}

}  // namespace mic::train
