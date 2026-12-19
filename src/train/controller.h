// The smart controller: a cyclic learning rate, with the hard-negative
// pressure raised, held or taken back at the end of each cycle.
//
// A run is a row of cycles. Within one the learning rate falls along half a
// cosine from lr_max to lr_min; decisions are made only at the trough, where
// the network has settled:
//
//   raise    the cycle met the recall target and its best epoch ranks at least
//            as high as the milestone: that epoch becomes the new milestone and
//            the pressure goes up one step
//   hold     the cycle met the target but ranks below the milestone, or there
//            is nothing to raise: another cycle at the same pressure
//   rewind   the cycle never met the target: the milestone's weights come back
//            with a fresh optimizer, the step is halved, and the run tries
//            again from the milestone's pressure plus the smaller step
//   ceiling  more failures at one level than max_rewinds: the milestone's
//            pressure is this run's ceiling, and training carries on there
//
// The pressure, 0 to 1, moves the loss weight of hard_negative and the
// imbalance ratio between their start and end values (pressure_values).
//
// Class rescue (optional): at each trough the per-class validation recalls are
// averaged over the troughs so far, and a class behind the target by more than
// a small margin gets a larger loss weight and is drawn several times an epoch
// during the next cycle. Both follow the size of the gap and are worked out
// anew at every trough, so a class that has caught up loses them. The pressure
// is not raised while any class is under rescue.
//
// The controller decides and keeps the record. It touches no file: the caller
// copies and deletes the checkpoints its decisions name.
#pragma once

#include "train/schedule.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace mic::train {

struct ControllerOptions {
  double lr_max = 3e-4;
  double lr_min = 1.2e-5;
  int cycle_epochs = 10;
  double pressure_step = 0.25;
  int max_rewinds = 3;
  int keep_top_k = 3;  // 0 keeps no snapshot
  bool rescue = false;
  double rescue_alpha_max = 3.0;
  int rescue_oversample_max = 3;
  double rescue_ema = 0.5;
  double target_recall = 0.95;
};

enum class CycleEvent { raise, hold, rewind, ceiling };
std::string_view cycle_event_name(CycleEvent event);

// What the end of a cycle asks of the caller, in this order.
struct CycleEnd {
  CycleEvent event = CycleEvent::hold;
  int cycle = 0;  // the cycle that ended
  // The cycle's best checkpoint becomes the milestone.
  bool new_milestone = false;
  // The cycle's best checkpoint is kept under this name in snapshots/; empty
  // when it does not rank among the top K.
  std::string snapshot;
  // The snapshot that makes room for it; empty when there was room.
  std::string dropped_snapshot;
  // rewind and ceiling: the milestone's weights come back, with a fresh
  // optimizer.
  [[nodiscard]] bool reload_milestone() const noexcept {
    return event == CycleEvent::rewind || event == CycleEvent::ceiling;
  }
};

class SmartController {
 public:
  // A class is rescued only when its averaged recall is below the target by
  // more than this share of the target, so that a hair's breadth does not
  // hold back a raise.
  static constexpr double kRescueDeadband = 0.02;

  // Throws std::invalid_argument for a cycle of less than one epoch, a step
  // outside 0 to 1, or rescue limits below 1.
  explicit SmartController(const ControllerOptions& options);

  // ---- within a cycle
  // The learning rate of the coming epoch: lr_max at the first epoch of a
  // cycle, lr_min at the last.
  [[nodiscard]] double lr() const;
  // Records an epoch's ranking; true when it is the cycle's best so far (the
  // caller then writes the cycle's best checkpoint).
  bool observe(const SelectionKey& key);
  // Counts the epoch just run. `improved` says it was the run's best so far.
  // Returns nothing while the cycle goes on; at its last epoch, the decision.
  // have_cycle_best: the cycle's best checkpoint exists on disk.
  // per_class_recall: the validation recalls of this epoch, for the rescue.
  std::optional<CycleEnd> finish_epoch(bool improved, bool have_cycle_best,
                                       const std::map<std::int32_t, double>& per_class_recall);

  // ---- where the run stands
  [[nodiscard]] double pressure() const noexcept { return p_try_; }
  [[nodiscard]] double stable_pressure() const noexcept { return p_stable_; }
  [[nodiscard]] double step() const noexcept { return step_; }
  [[nodiscard]] int cycle() const noexcept { return cycle_; }
  [[nodiscard]] int epoch_in_cycle() const noexcept { return epoch_in_cycle_; }
  [[nodiscard]] int rewinds() const noexcept { return rewinds_; }
  [[nodiscard]] bool at_ceiling() const noexcept { return ceiling_; }
  [[nodiscard]] bool has_milestone() const noexcept { return milestone_key_.has_value(); }
  // Cycles in a row without a new best epoch of the run: what patience counts.
  [[nodiscard]] int cycles_since_best() const noexcept { return cycles_since_best_; }
  // For the coming cycle, per genuine class under rescue: its loss weight
  // (above 1) and how many times each of its samples is drawn (above 1).
  [[nodiscard]] const std::map<std::int32_t, double>& rescue_alphas() const noexcept {
    return rescue_alphas_;
  }
  [[nodiscard]] const std::map<std::int32_t, int>& rescue_repeats() const noexcept {
    return rescue_repeats_;
  }
  [[nodiscard]] const std::vector<std::string>& snapshots() const { return snapshot_names_; }

  // ---- kept across a resume
  // The record as JSON text, and back. load_state throws
  // std::invalid_argument for text that is not such a record.
  [[nodiscard]] std::string state() const;
  void load_state(const std::string& json_text);
  // After a resume into another directory: the files the record names may not
  // be there. Without the cycle's best checkpoint, the next epoch is the
  // cycle's best so far.
  void forget_milestone();
  void forget_cycle_best();
  void forget_snapshot(const std::string& name);

 private:
  struct Snapshot {
    SelectionKey key{};
    std::string name;
  };
  CycleEnd end_cycle(bool have_cycle_best,
                     const std::map<std::int32_t, double>& per_class_recall);
  void update_rescue(const std::map<std::int32_t, double>& per_class_recall);
  void refresh_snapshot_names();

  ControllerOptions options_;
  double step_;
  double p_stable_ = 0.0;  // the milestone's pressure
  double p_try_ = 0.0;     // the pressure being trained at
  int cycle_ = 0;
  int epoch_in_cycle_ = 0;
  int rewinds_ = 0;  // failures at the current level
  bool ceiling_ = false;
  std::optional<SelectionKey> milestone_key_;
  std::optional<SelectionKey> cycle_best_key_;
  int cycles_since_best_ = 0;
  bool improved_this_cycle_ = false;
  std::vector<Snapshot> snapshots_;
  std::vector<std::string> snapshot_names_;
  std::map<std::int32_t, double> ema_recall_;
  std::map<std::int32_t, double> rescue_alphas_;
  std::map<std::int32_t, int> rescue_repeats_;
  bool rescue_active_ = false;  // a class was under rescue during this cycle
};

// The loss weight of hard_negative and the imbalance ratio at pressure f, 0 to
// 1: straight lines from the start values (hn_alpha, ratio_start) to the end
// values (hn_alpha_end, ratio_end). An infinite ratio counts as the ratio that
// lets every hard negative in, so the number drawn still grows evenly; at
// f = 1 an infinite end ratio is returned as infinite.
struct Pressure {
  double hn_alpha = 0.25;
  double ratio = 1.0;
};
Pressure pressure_values(double f, double hn_alpha, double hn_alpha_end, double ratio_start,
                         double ratio_end, std::int64_t genuine, std::int64_t hard_negatives);

}  // namespace mic::train
