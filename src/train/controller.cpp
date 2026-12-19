#include "train/controller.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace mic::train {

namespace {

using Json = nlohmann::ordered_json;

// A ranking as JSON: minus infinity, which JSON cannot hold, is null.
Json key_json(const std::optional<SelectionKey>& key) {
  if (!key) {
    return nullptr;
  }
  Json out = Json::array();
  for (const double value : *key) {
    out.push_back(std::isfinite(value) ? Json(value) : Json(nullptr));
  }
  return out;
}

std::optional<SelectionKey> key_from(const Json& value, const char* field) {
  if (value.is_null()) {
    return std::nullopt;
  }
  if (!value.is_array() || value.size() != 3) {
    throw std::invalid_argument(std::format("controller state: '{}' is not a ranking", field));
  }
  SelectionKey key{};
  for (std::size_t i = 0; i < 3; ++i) {
    const Json& part = value[i];
    if (part.is_number()) {
      key[i] = part.get<double>();
    } else if (part.is_null()) {
      key[i] = -std::numeric_limits<double>::infinity();
    } else {
      throw std::invalid_argument(std::format("controller state: '{}' is not a ranking", field));
    }
  }
  return key;
}

template <typename Value>
Json map_json(const std::map<std::int32_t, Value>& map) {
  Json out = Json::object();
  for (const auto& [index, value] : map) {
    out[std::to_string(index)] = value;
  }
  return out;
}

template <typename Value>
std::map<std::int32_t, Value> map_from(const Json& value, const char* field) {
  std::map<std::int32_t, Value> out;
  if (value.is_null()) {
    return out;
  }
  if (!value.is_object()) {
    throw std::invalid_argument(std::format("controller state: '{}' is not an object", field));
  }
  for (const auto& [text, entry] : value.items()) {
    try {
      out[static_cast<std::int32_t>(std::stol(text))] = entry.template get<Value>();
    } catch (const std::exception&) {
      throw std::invalid_argument(
          std::format("controller state: '{}' has an entry that cannot be read", field));
    }
  }
  return out;
}

}  // namespace

std::string_view cycle_event_name(CycleEvent event) {
  switch (event) {
    case CycleEvent::raise:
      return "raise";
    case CycleEvent::hold:
      return "hold";
    case CycleEvent::rewind:
      return "rewind";
    case CycleEvent::ceiling:
      return "ceiling";
  }
  return "hold";
}

SmartController::SmartController(const ControllerOptions& options)
    : options_(options), step_(options.pressure_step) {
  if (options.cycle_epochs < 1) {
    throw std::invalid_argument("a learning-rate cycle is at least one epoch");
  }
  if (!(options.pressure_step > 0.0) || options.pressure_step > 1.0) {
    throw std::invalid_argument("the pressure step must be above 0 and at most 1");
  }
  if (options.max_rewinds < 0 || options.keep_top_k < 0) {
    throw std::invalid_argument("rewinds and snapshots cannot be negative");
  }
  if (options.rescue_alpha_max < 1.0 || options.rescue_oversample_max < 1) {
    throw std::invalid_argument("the rescue limits must be at least 1");
  }
  if (options.rescue_ema < 0.0 || options.rescue_ema >= 1.0) {
    throw std::invalid_argument("the rescue average's decay must be at least 0 and below 1");
  }
}

double SmartController::lr() const {
  const int last = std::max(options_.cycle_epochs - 1, 1);
  const double t = static_cast<double>(std::min(epoch_in_cycle_, last)) / last;
  return options_.lr_min +
         0.5 * (options_.lr_max - options_.lr_min) * (1.0 + std::cos(std::numbers::pi * t));
}

bool SmartController::observe(const SelectionKey& key) {
  if (!cycle_best_key_ || key > *cycle_best_key_) {
    cycle_best_key_ = key;
    return true;
  }
  return false;
}

std::optional<CycleEnd> SmartController::finish_epoch(
    bool improved, bool have_cycle_best, const std::map<std::int32_t, double>& per_class_recall) {
  improved_this_cycle_ = improved_this_cycle_ || improved;
  ++epoch_in_cycle_;
  if (epoch_in_cycle_ < options_.cycle_epochs) {
    return std::nullopt;
  }
  cycles_since_best_ = improved_this_cycle_ ? 0 : cycles_since_best_ + 1;
  improved_this_cycle_ = false;
  return end_cycle(have_cycle_best, per_class_recall);
}

CycleEnd SmartController::end_cycle(bool have_cycle_best,
                                    const std::map<std::int32_t, double>& per_class_recall) {
  CycleEnd end;
  end.cycle = cycle_;
  const bool met = cycle_best_key_ && (*cycle_best_key_)[0] > 0.0;

  if (met && have_cycle_best && (!milestone_key_ || *cycle_best_key_ >= *milestone_key_)) {
    end.new_milestone = true;
    milestone_key_ = cycle_best_key_;
    p_stable_ = p_try_;
    rewinds_ = 0;
    if (!ceiling_ && p_try_ < 1.0 && !rescue_active_) {
      p_try_ = std::min(1.0, p_try_ + step_);
      end.event = CycleEvent::raise;
    } else {
      end.event = CycleEvent::hold;
    }
  } else if (met || !milestone_key_ || ceiling_) {
    // Met but below the milestone, nothing to go back to, or already capped.
    end.event = CycleEvent::hold;
  } else {
    ++rewinds_;
    if (rewinds_ > options_.max_rewinds) {
      p_try_ = p_stable_;
      ceiling_ = true;
      end.event = CycleEvent::ceiling;
    } else {
      // Half the step past the milestone's pressure - and never past full
      // pressure, which a milestone made at 1 would otherwise be taken to.
      step_ /= 2.0;
      p_try_ = std::min(1.0, p_stable_ + step_);
      end.event = CycleEvent::rewind;
    }
  }

  // The top K of the cycles' best checkpoints across the run.
  if (cycle_best_key_ && have_cycle_best && options_.keep_top_k > 0) {
    const SelectionKey& key = *cycle_best_key_;
    bool keep = true;
    if (snapshots_.size() >= static_cast<std::size_t>(options_.keep_top_k)) {
      const auto worst = std::min_element(
          snapshots_.begin(), snapshots_.end(),
          [](const Snapshot& a, const Snapshot& b) { return a.key < b.key; });
      if (worst->key >= key) {
        keep = false;
      } else {
        end.dropped_snapshot = worst->name;
        snapshots_.erase(worst);
      }
    }
    if (keep) {
      const std::string specificity =
          std::isfinite(key[1]) ? std::format("{:.4f}", key[1]) : std::string("na");
      end.snapshot = std::format("cycle{:03d}_rec{:.4f}_spec{}", cycle_, key[2], specificity);
      snapshots_.push_back({key, end.snapshot});
    }
    refresh_snapshot_names();
  }

  if (options_.rescue && !per_class_recall.empty()) {
    update_rescue(per_class_recall);
  }
  ++cycle_;
  epoch_in_cycle_ = 0;
  cycle_best_key_.reset();
  return end;
}

void SmartController::update_rescue(const std::map<std::int32_t, double>& per_class_recall) {
  for (const auto& [index, recall] : per_class_recall) {
    const auto found = ema_recall_.find(index);
    if (found == ema_recall_.end()) {
      ema_recall_[index] = recall;
    } else {
      found->second = options_.rescue_ema * found->second + (1.0 - options_.rescue_ema) * recall;
    }
  }
  // Worked out from the gaps as they are now, with nothing carried over: a
  // class that has caught up loses its boost by itself.
  rescue_alphas_.clear();
  rescue_repeats_.clear();
  const double target = std::max(options_.target_recall, 1e-9);
  for (const auto& [index, average] : ema_recall_) {
    const double deficit = std::min(1.0, (options_.target_recall - average) / target);
    if (deficit < kRescueDeadband) {
      continue;
    }
    rescue_alphas_[index] = 1.0 + (options_.rescue_alpha_max - 1.0) * deficit;
    const int repeats =
        1 + static_cast<int>(std::lround((options_.rescue_oversample_max - 1) * deficit));
    if (repeats > 1) {
      rescue_repeats_[index] = repeats;
    }
  }
  rescue_active_ = !rescue_alphas_.empty() || !rescue_repeats_.empty();
}

void SmartController::refresh_snapshot_names() {
  snapshot_names_.clear();
  for (const Snapshot& snapshot : snapshots_) {
    snapshot_names_.push_back(snapshot.name);
  }
}

std::string SmartController::state() const {
  Json out = Json::object();
  out["step"] = step_;
  out["p_stable"] = p_stable_;
  out["p_try"] = p_try_;
  out["cycle"] = cycle_;
  out["epoch_in_cycle"] = epoch_in_cycle_;
  out["rewinds"] = rewinds_;
  out["ceiling"] = ceiling_;
  out["milestone_key"] = key_json(milestone_key_);
  out["cycle_best_key"] = key_json(cycle_best_key_);
  out["cycles_since_best"] = cycles_since_best_;
  out["improved_this_cycle"] = improved_this_cycle_;
  Json snapshots = Json::array();
  for (const Snapshot& snapshot : snapshots_) {
    snapshots.push_back(Json::array({key_json(snapshot.key), snapshot.name}));
  }
  out["snapshots"] = std::move(snapshots);
  out["ema_recall"] = map_json(ema_recall_);
  out["rescue_alphas"] = map_json(rescue_alphas_);
  out["rescue_repeats"] = map_json(rescue_repeats_);
  out["rescue_active"] = rescue_active_;
  return out.dump();
}

void SmartController::load_state(const std::string& json_text) {
  Json in;
  try {
    in = Json::parse(json_text);
  } catch (const Json::exception&) {
    throw std::invalid_argument("controller state: not JSON");
  }
  if (!in.is_object()) {
    throw std::invalid_argument("controller state: not a JSON object");
  }
  try {
    step_ = in.value("step", step_);
    p_stable_ = in.value("p_stable", p_stable_);
    p_try_ = in.value("p_try", p_try_);
    cycle_ = in.value("cycle", cycle_);
    epoch_in_cycle_ = in.value("epoch_in_cycle", epoch_in_cycle_);
    rewinds_ = in.value("rewinds", rewinds_);
    ceiling_ = in.value("ceiling", ceiling_);
    cycles_since_best_ = in.value("cycles_since_best", cycles_since_best_);
    improved_this_cycle_ = in.value("improved_this_cycle", false);
    rescue_active_ = in.value("rescue_active", false);
  } catch (const Json::exception&) {
    throw std::invalid_argument("controller state: a value is of the wrong kind");
  }
  const Json none = nullptr;
  const auto field = [&in, &none](const char* name) -> const Json& {
    const auto found = in.find(name);
    return found == in.end() ? none : *found;
  };
  milestone_key_ = key_from(field("milestone_key"), "milestone_key");
  cycle_best_key_ = key_from(field("cycle_best_key"), "cycle_best_key");
  ema_recall_ = map_from<double>(field("ema_recall"), "ema_recall");
  rescue_alphas_ = map_from<double>(field("rescue_alphas"), "rescue_alphas");
  rescue_repeats_ = map_from<int>(field("rescue_repeats"), "rescue_repeats");
  snapshots_.clear();
  if (const Json& list = field("snapshots"); list.is_array()) {
    for (const Json& entry : list) {
      if (!entry.is_array() || entry.size() != 2 || !entry[1].is_string()) {
        throw std::invalid_argument("controller state: 'snapshots' has an entry that cannot be read");
      }
      const std::optional<SelectionKey> key = key_from(entry[0], "snapshots");
      if (!key) {
        throw std::invalid_argument("controller state: 'snapshots' has an entry without a ranking");
      }
      snapshots_.push_back({*key, entry[1].get<std::string>()});
    }
  }
  refresh_snapshot_names();
  // A record cut off mid-cycle past the cycle's length (the cycle length was
  // lowered for the resumed run) ends its cycle at the next epoch.
  epoch_in_cycle_ = std::max(0, epoch_in_cycle_);
}

void SmartController::forget_milestone() { milestone_key_.reset(); }

void SmartController::forget_cycle_best() { cycle_best_key_.reset(); }

void SmartController::forget_snapshot(const std::string& name) {
  std::erase_if(snapshots_, [&name](const Snapshot& s) { return s.name == name; });
  refresh_snapshot_names();
}

Pressure pressure_values(double f, double hn_alpha, double hn_alpha_end, double ratio_start,
                         double ratio_end, std::int64_t genuine, std::int64_t hard_negatives) {
  // The ratio that lets every hard negative in.
  const double full = std::max(
      1.0, static_cast<double>(hard_negatives) / static_cast<double>(std::max<std::int64_t>(genuine, 1)));
  const double start = std::isinf(ratio_start) ? full : ratio_start;
  const double end = std::isinf(ratio_end) ? full : ratio_end;
  Pressure out;
  out.hn_alpha = hn_alpha + f * (hn_alpha_end - hn_alpha);
  out.ratio = std::max(1.0, start + f * (end - start));
  if (f >= 1.0 && std::isinf(ratio_end)) {
    out.ratio = std::numeric_limits<double>::infinity();
  }
  return out;
}

}  // namespace mic::train
