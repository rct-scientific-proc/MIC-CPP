#include "train/options.h"

#include "metrics/metrics.h"
#include "train/schedule.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <format>
#include <stdexcept>
#include <string_view>

namespace mic::train {

namespace {

using Json = nlohmann::ordered_json;

// The key of a written config file under which the values the run worked out
// for itself are listed again. Both trainers pass over a key that starts
// with an underscore, so train.py reads the file as before.
constexpr const char* kDerivedKey = "_derived";

// Options train.py has and this trainer does not. A config file written for
// train.py may carry them: they are passed over, with a note when they are
// set to something.
constexpr std::array<std::string_view, 11> kPythonOnly{
    "no_report",     "report_test",    "report_thumbs",       "optuna",
    "optuna_space",  "optuna_storage", "optuna_prune_warmup", "optuna_no_prune",
    "augment_plugin", "weights_path",  "workers"};

constexpr std::array<SmartPreset, 5> kSmartPresets{{
    {30, 3, 10.0, 0.50, 1, 2, false, 0.5, 3},
    {50, 6, 20.0, 0.35, 2, 3, false, 0.5, 4},
    {80, 10, 25.0, 0.25, 3, 3, true, 0.5, 5},
    {150, 15, 50.0, 0.15, 4, 5, true, 0.6, 8},
    {300, 20, 100.0, 0.10, 6, 8, true, 0.7, 12},
}};

const std::array<RecallFirstPreset, 5> kRecallFirstPresets{{
    {3, 0.15, 0.25, std::nullopt},
    {6, 0.10, 0.25, 2.0},
    {12, 0.05, 0.25, 1.0},
    {20, 0.02, 0.25, 1.0},
    {35, 0.01, 0.25, 1.0},
}};

// Python's json module writes infinities and NaN as the bare words Infinity,
// -Infinity and NaN, which are not JSON. Outside strings they become "inf",
// "-inf" and null here, so a config file written by train.py parses.
std::string portable_json(const std::string& text) {
  std::string out;
  out.reserve(text.size());
  bool in_string = false;
  for (std::size_t i = 0; i < text.size();) {
    const char c = text[i];
    if (in_string) {
      out += c;
      if (c == '\\' && i + 1 < text.size()) {
        out += text[i + 1];
        i += 2;
        continue;
      }
      in_string = c != '"';
      ++i;
      continue;
    }
    if (c == '"') {
      in_string = true;
      out += c;
      ++i;
    } else if (text.compare(i, 9, "-Infinity") == 0) {
      out += "\"-inf\"";
      i += 9;
    } else if (text.compare(i, 8, "Infinity") == 0) {
      out += "\"inf\"";
      i += 8;
    } else if (text.compare(i, 3, "NaN") == 0) {
      out += "null";
      i += 3;
    } else {
      out += c;
      ++i;
    }
  }
  return out;
}

[[noreturn]] void bad_value(const std::string& key, const std::string& what) {
  throw std::invalid_argument(std::format("--config: '{}' {}", key, what));
}

double to_number(const std::string& key, const Json& value) {
  if (value.is_number()) {
    return value.get<double>();
  }
  if (value.is_string()) {
    const std::string text = value.get<std::string>();
    char* end = nullptr;
    const double parsed = std::strtod(text.c_str(), &end);
    if (!text.empty() && end == text.c_str() + text.size()) {
      return parsed;
    }
  }
  bad_value(key, "must be a number");
}

std::int64_t to_integer(const std::string& key, const Json& value) {
  if (value.is_number_integer()) {
    return value.get<std::int64_t>();
  }
  if (value.is_string()) {
    const std::string text = value.get<std::string>();
    char* end = nullptr;
    const long long parsed = std::strtoll(text.c_str(), &end, 10);
    if (!text.empty() && end == text.c_str() + text.size()) {
      return parsed;
    }
  }
  bad_value(key, "must be a whole number");
}

int to_int(const std::string& key, const Json& value) {
  const std::int64_t wide = to_integer(key, value);
  if (wide < std::numeric_limits<int>::min() || wide > std::numeric_limits<int>::max()) {
    bad_value(key, "is out of range");
  }
  return static_cast<int>(wide);
}

// Sets one option from a JSON value that is neither null nor (for an optional
// number) a boolean.
struct FromJson {
  const OptionSpec& spec;
  const std::string& key;
  const Json& value;

  void operator()(bool* target) const {
    if (!value.is_boolean()) {
      bad_value(key, "must be true or false");
    }
    *target = value.get<bool>();
  }
  void operator()(int* target) const { *target = to_int(key, value); }
  void operator()(std::int64_t* target) const { *target = to_integer(key, value); }
  void operator()(double* target) const { *target = to_number(key, value); }
  void operator()(std::string* target) const {
    if (value.is_string()) {
      *target = value.get<std::string>();
    } else if (value.is_number()) {
      *target = value.dump();  // "input_size": 96
    } else {
      bad_value(key, "must be a string");
    }
    if (!spec.choices.empty() &&
        std::find(spec.choices.begin(), spec.choices.end(), *target) == spec.choices.end()) {
      std::string allowed;
      for (const std::string& choice : spec.choices) {
        allowed += (allowed.empty() ? "" : ", ") + choice;
      }
      bad_value(key, std::format("must be one of {}; got '{}'", allowed, *target));
    }
  }
  void operator()(std::optional<int>* target) const { *target = to_int(key, value); }
  void operator()(std::optional<double>* target) const { *target = to_number(key, value); }
  void operator()(std::vector<std::string>* target) const {
    if (!value.is_array()) {
      bad_value(key, "must be a list of strings");
    }
    target->clear();
    for (const Json& item : value) {
      if (item.is_string()) {
        target->push_back(item.get<std::string>());
      } else if (item.is_object() && item.contains("name") && item["name"].is_string()) {
        // train.py's other spelling of an augmentation: {"name": ..., key: value}.
        std::string text = item["name"].get<std::string>();
        bool first = true;
        for (const auto& [name, setting] : item.items()) {
          if (name == "name") {
            continue;
          }
          text += std::format("{}{}={}", first ? ":" : ",", name,
                              setting.is_string() ? setting.get<std::string>() : setting.dump());
          first = false;
        }
        target->push_back(std::move(text));
      } else {
        bad_value(key, "must be a list of strings");
      }
    }
  }
};

Json number_json(double value) {
  if (std::isnan(value)) {
    return nullptr;
  }
  if (std::isinf(value)) {
    return value > 0 ? "inf" : "-inf";
  }
  return value;
}

struct ToJson {
  Json operator()(const bool* target) const { return *target; }
  Json operator()(const int* target) const { return *target; }
  Json operator()(const std::int64_t* target) const { return *target; }
  Json operator()(const double* target) const { return number_json(*target); }
  Json operator()(const std::string* target) const {
    return target->empty() ? Json(nullptr) : Json(*target);
  }
  Json operator()(const std::optional<int>* target) const {
    return target->has_value() ? Json(**target) : Json(nullptr);
  }
  Json operator()(const std::optional<double>* target) const {
    return target->has_value() ? number_json(**target) : Json(nullptr);
  }
  Json operator()(const std::vector<std::string>* target) const {
    return target->empty() ? Json(nullptr) : Json(*target);
  }
};

// A config key in its canonical form: leading dashes dropped, inner dashes as
// underscores. Empty for a comment (a key that starts with an underscore).
std::string canonical_key(const std::string& raw) {
  if (raw.starts_with('_')) {
    return {};
  }
  std::string key = raw.substr(std::min(raw.find_first_not_of('-'), raw.size()));
  std::replace(key.begin(), key.end(), '-', '_');
  return key;
}

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

void one_of(const std::string& option, const std::string& value,
            std::initializer_list<std::string_view> allowed) {
  if (std::find(allowed.begin(), allowed.end(), value) != allowed.end()) {
    return;
  }
  std::string list;
  for (const std::string_view item : allowed) {
    list += (list.empty() ? "" : ", ") + std::string(item);
  }
  throw std::invalid_argument(std::format("{} must be one of {}; got '{}'", option, list, value));
}

}  // namespace

std::string OptionSpec::key() const {
  std::string key = name;
  std::replace(key.begin(), key.end(), '-', '_');
  return key;
}

std::vector<OptionSpec> option_specs(Options& o) {
  const char* const output = "Output";
  const char* const model = "Model";
  const char* const training = "Training";
  const char* const objective = "Objective";
  const char* const ramp = "Pressure ramp";
  const char* const smart = "Smart mode";
  const char* const mining = "Hard-negative mining";
  const char* const retraining = "Classifier re-training";
  const char* const data = "Data";
  std::vector<OptionSpec> specs;
  const auto add = [&specs](std::string name, OptionTarget target, const char* group,
                            std::string help) -> OptionSpec& {
    specs.push_back({std::move(name), target, group, std::move(help), {}, {}, {}});
    return specs.back();
  };

  add("h5", &o.h5, output, "The dataset .h5 file (h5_format.md)");
  add("config", &o.config, output,
      "A JSON file of options: the keys are the option names, with dashes or underscores; "
      "keys that start with _ are comments. Options given on the command line win over the "
      "file. Every run writes the options it used to <out-dir>/config.json, which is itself "
      "such a file");
  add("out-dir", &o.out_dir, output, "Where the checkpoints and logs go").unset =
      "runs/<local time>";
  add("resume", &o.resume, output,
      "Carry on from a checkpoint: a last_*.ckpt.h5 file, or a run directory (its newest "
      "last_* checkpoint). The optimizer, --imagenet-norm and --input-size must be the "
      "checkpoint's");
  add("dry-run", &o.dry_run, output,
      "Check what a run checks before its first epoch - the options, the dataset, the "
      "starting weights, a --resume checkpoint - print what the run would start with, and "
      "stop: nothing is trained and nothing is written");

  add("arch", &o.arch, model,
      "The network. tiny is ResNet-18 cut to one block per stage and an eighth of the "
      "channels: no pretrained weights exist for it; it is for trying a dataset quickly")
      .choices = {"resnet18", "resnet34", "resnet50", "tiny"};
  add("weights", &o.weights, model,
      "Pretrained weights to start from: a state dict saved by PyTorch (torchvision's "
      "resnet18-f37072fd.pth, as downloaded), a .weights.h5 file, or a checkpoint of an "
      "earlier run. Without this option <arch>.weights.h5, <arch>.pth and torchvision's file "
      "name are looked for in the folder the MIC_WEIGHTS_DIR environment variable names, "
      "then in ./weights")
      .unset = "looked for";
  add("no-pretrained", &o.no_pretrained, model, "Start from random weights");
  add("no-prior-init", &o.no_prior_init, model,
      "Start the classifier from a uniform prediction. By default its bias is set to the "
      "logarithm of the class mix of the first epoch's draw, so the untrained network already "
      "predicts the class frequencies and the first epochs are not spent learning them");
  add("input-size", &o.input_size, model,
      "The size the network takes: N for N x N, HxW, or 'native' for the stored size with no "
      "resize at all. Stored in the checkpoint and used again by evaluate and infer")
      .unset = "224";

  add("epochs", &o.epochs, training, "Training epochs").unset = "50, or by --smart level";
  add("batch-size", &o.batch_size, training, "Images per batch");
  add("lr", &o.lr, training, "Learning rate");
  add("lr-schedule", &o.lr_schedule, training,
      "cosine: from --lr down to --lr-min at the last epoch, after --warmup-epochs of linear "
      "warm-up. constant: --lr throughout")
      .choices = {"cosine", "constant"};
  add("warmup-epochs", &o.warmup_epochs, training,
      "Epochs of linear warm-up before the schedule proper (0 for none)");
  add("lr-min", &o.lr_min, training,
      "Where the cosine schedule ends, and the low point of a --smart cycle")
      .unset = "--lr / 25, or by --smart level";
  add("weight-decay", &o.weight_decay, training, "Weight decay");
  add("optimizer", &o.optimizer, training,
      "adamw, or sgd with Nesterov momentum - which usually wants a --lr about ten times "
      "higher")
      .choices = {"adamw", "sgd"};
  add("momentum", &o.momentum, training, "sgd only");
  add("seed", &o.seed, training, "Seed of the initial weights and of each epoch's draw");
  add("device", &o.device, training, "Where the network runs").choices = {"auto", "cuda", "cpu"};
  add("threads", &o.threads, training, "Reader threads; 0 reads on the main thread");
  add("amp", &o.amp, training, "Mixed precision (CUDA only)");
  add("patience", &o.patience, training,
      "Stop after this many epochs without a better checkpoint - with --smart, this many "
      "cycles; 0 never stops early")
      .unset = "10, or by --smart level";
  add("save-every", &o.save_every, training,
      "Write the checkpoint a run resumes from every N epochs (and always after the last). "
      "It holds the optimizer's state and is three times the size of the weights");
  add("no-progress", &o.no_progress, training, "No progress line during an epoch");
  {
    OptionSpec& spec = add(
        "ema", &o.ema, training,
        "Keep an exponential moving average of the weights and use it for validation, the "
        "thresholds and the checkpoints: the few, noisy steps that rare classes get average "
        "out. DECAY is how long the average remembers; given without a value it is 0.999. The "
        "checkpoint a run resumes from keeps the trained weights beside the average");
    spec.bare = "0.999";
  }
  add("freeze-epochs", &o.freeze_epochs, training,
      "Train only the final layer for the first N epochs, with everything before it frozen "
      "(batch normalisation still follows the data), then all of it. The frozen epochs skip "
      "most of the backward pass, and let the final layer settle before gradients reach the "
      "pretrained features");

  add("target-recall", &o.target_recall, objective,
      "The recall over the genuine classes that the threshold is chosen to reach");
  add("recall-agg", &o.recall_agg, objective,
      "How per-class recalls combine: macro (the mean), harmonic (dominated by the worst "
      "classes) or min (the worst one)")
      .choices = {"macro", "harmonic", "min"};
  add("min-threshold", &o.min_threshold, objective,
      "No threshold goes below this. If the recall target is only reached beneath it, the "
      "epoch operates at this floor and counts as below target");
  add("threshold-mode", &o.threshold_mode, objective,
      "global: one threshold. per-class: one per genuine class, applied by the class a sample "
      "is predicted as")
      .choices = {"global", "per-class"};
  add("per-class-min-count", &o.per_class_min_count, objective,
      "With per-class thresholds: a class predicted for fewer validation samples than this "
      "uses the global threshold");
  add("class-alpha", &o.class_alpha, objective,
      "The loss weight of a genuine class, as NAME=VALUE; may be given several times");
  {
    OptionSpec& spec = add(
        "class-alpha-auto", &o.class_alpha_auto, objective,
        "Loss weights for the genuine classes from their training counts n, as "
        "(1 - BETA) / (1 - BETA^n) scaled to a mean of 1 (the effective number of samples). "
        "BETA 0 is uniform; closer to 1 is closer to inverse frequency. Off unless given; "
        "given without a value, BETA is 0.999. --class-alpha still overrides single classes");
    spec.bare = "0.999";
  }
  add("imbalance-ratio", &o.imbalance_ratio, objective,
      "At most this many hard negatives per genuine sample are drawn each epoch (1 to inf)");
  add("focal-gamma", &o.focal_gamma, objective,
      "The focal loss's exponent: 0 is plain cross-entropy, higher discounts samples the "
      "network already gets right");
  add("hn-alpha", &o.hn_alpha, objective,
      "The loss weight of the hard_negative class (genuine classes weigh 1)");
  add("hn-gamma", &o.hn_gamma, objective, "A separate exponent for the hard_negative class")
      .unset = "--focal-gamma";
  add("hn-margin", &o.hn_margin, objective,
      "A hard negative's probability is raised by this much before the loss, so one already "
      "rejected with that much to spare costs nothing (0 to 1, 0.05 to 0.2 is typical)");
  add("logit-adjust", &o.logit_adjust, objective,
      "TAU: add TAU * log(class mix of the epoch's draw) to the logits inside the training "
      "loss, so the raw scores used for validation and afterwards have the mix taken out. "
      "1 is the standard; 0 is off");

  add("confidence-weight", &o.confidence_weight, objective,
      "MIN: weigh each training sample's loss by the labeller's 1-5 rating in the file's "
      "'confidence' column. A rating of 5 weighs 1, a rating of 1 weighs MIN (0 to 1), those "
      "between follow --confidence-curve; unrated samples and hard negatives weigh 1. "
      "Validation recall counts samples by the same weights unless --confidence-train-only "
      "is given. A file without the column trains unweighted, with a note");
  add("confidence-curve", &o.confidence_curve, objective,
      "How the weight rises from MIN at a rating of 1 to 1 at a rating of 5: linear, power:P "
      "(P above 1 keeps the middle ratings near MIN, P below 1 lifts them) or step:K (MIN "
      "below rating K, 1 from K up)");
  add("confidence-train-only", &o.confidence_train_only, objective,
      "Apply the rating weights to the training loss only: validation recall stays a plain "
      "share of the samples");

  add("ramp-epochs", &o.ramp_epochs, ramp,
      "Start with little pressure from the hard negatives and raise it in this many steps, "
      "from --hn-alpha to --hn-alpha-end and from --imbalance-ratio-start to "
      "--imbalance-ratio. A step is taken after each epoch that meets the recall target and "
      "none after one that does not (0 for no ramp: the end values throughout)");
  add("hn-alpha-end", &o.hn_alpha_end, ramp,
      "The loss weight of hard_negative at the end of the ramp")
      .unset = "--hn-alpha";
  add("imbalance-ratio-start", &o.imbalance_ratio_start, ramp,
      "The imbalance ratio at the start of the ramp; lower than --imbalance-ratio, such as 1, "
      "to begin with few hard negatives")
      .unset = "--imbalance-ratio";
  {
    OptionSpec& spec = add(
        "recall-first", &o.recall_first, ramp,
        "LEVEL: a preset for how long training chases the recall target before the hard "
        "negatives weigh in. 1 is a brief soft start, 5 a long opening on recall alone; given "
        "without a value it is 3. It presets --hn-alpha, --hn-alpha-end, "
        "--imbalance-ratio-start and --ramp-epochs, and any of them given explicitly stands. "
        "With --smart only the end points apply");
    spec.bare = "3";
  }

  {
    OptionSpec& spec = add(
        "smart", &o.smart, smart,
        "LEVEL: let a controller steer the run. The learning rate falls and starts over in "
        "cycles; at the low point of each the pressure from the hard negatives is raised if "
        "the cycle met the recall target, held, or taken back to the last good checkpoint if "
        "it did not. 1 is quick (short cycles, big steps, gives up early), 5 a marathon; given "
        "without a value it is 3. A level presets --epochs, --lr-cycle-epochs, --lr-min, "
        "--pressure-step, --max-rewinds, --keep-top-k, --rescue and --patience (counted in "
        "cycles), and any of them given explicitly stands. Not with --ramp-epochs");
    spec.bare = "3";
  }
  add("lr-cycle-epochs", &o.lr_cycle_epochs, smart,
      "Epochs in a learning-rate cycle; decisions are made at its last epoch")
      .unset = "by --smart level";
  add("pressure-step", &o.pressure_step, smart,
      "How much the pressure (0 to 1) goes up after a cycle that succeeded; halved at each "
      "rewind")
      .unset = "by --smart level";
  add("max-rewinds", &o.max_rewinds, smart,
      "Rewinds at one pressure before the last good one is accepted as the run's ceiling")
      .unset = "by --smart level";
  add("keep-top-k", &o.keep_top_k, smart,
      "How many of the cycles' best checkpoints are kept in snapshots/")
      .unset = "by --smart level";
  add("rescue", &o.rescue, smart,
      "At the low point of each cycle, raise the loss weight and the number of draws of the "
      "genuine classes that lag the recall target; the pressure is not raised while a class "
      "is under rescue. Needs --smart; on by itself from level 3");
  add("rescue-alpha-max", &o.rescue_alpha_max, smart,
      "The most a rescued class's loss weight is raised to");
  add("rescue-oversample-max", &o.rescue_oversample_max, smart,
      "The most times a rescued class's samples are drawn in an epoch");
  add("rescue-ema", &o.rescue_ema, smart,
      "How much of the earlier cycles is kept when a class's recall is averaged over cycles; "
      "0 looks at the last cycle alone")
      .unset = "by --smart level";

  add("no-mining", &o.no_mining, mining,
      "Pick the hard negatives of each epoch at random instead of by how hard they have been");
  add("mined-export", &o.mined_export, mining,
      "After training, list this many of the hard negatives that stayed hardest in "
      "mined_hard_negatives.csv - often positives nobody labelled (0 for no list)");
  add("mining-random-frac", &o.mining_random_frac, mining,
      "The share of each epoch's hard negatives picked at random");

  add("crt-epochs", &o.crt_epochs, retraining,
      "After the main run, train only the final layer for N more epochs on the best "
      "checkpoint, with every class - hard_negative included - drawn equally often and every "
      "loss weight 1. Each epoch is validated like any other and replaces the best "
      "checkpoint only if it ranks higher (0 for none)");
  add("crt-lr", &o.crt_lr, retraining, "The learning rate of those epochs").unset = "--lr / 10";
  add("crt-reinit", &o.crt_reinit, retraining,
      "Start those epochs from a fresh final layer instead of the trained one");

  add("imagenet-norm", &o.imagenet_norm, data,
      "Normalise the input with ImageNet's mean and deviation (three-band input only)");
  add("display-channel", &o.display_channel, data,
      "Which band (from 0) the reports show as a grey image, for data whose bands are not "
      "meant for the eye. Kept in the checkpoints for the reports")
      .unset = "the bands as stored";
  add("augment", &o.augment, data,
      "An augmentation of the training images, as NAME or NAME:KEY=VALUE,...; may be given "
      "several times. hflip and vflip mirror an image (p=0.5); rot90 turns it by one, two or "
      "three quarter turns (p=0.75, square input only); rotation turns it by an angle within "
      "+-degrees (p=0.5, degrees=15). Pixel values are moved, never altered");
  return specs;
}

std::vector<std::string> apply_config(const std::vector<OptionSpec>& specs,
                                      std::vector<bool>& given, const std::string& json_text) {
  if (given.size() != specs.size()) {
    throw std::logic_error("apply_config needs one flag per option");
  }
  Json root;
  try {
    root = Json::parse(portable_json(json_text));
  } catch (const Json::exception& error) {
    throw std::invalid_argument(std::format("--config: not valid JSON ({})", error.what()));
  }
  if (!root.is_object()) {
    throw std::invalid_argument("--config: the top level must be a JSON object");
  }

  // What the run that wrote the file worked out for itself, by key.
  std::vector<std::pair<std::string, Json>> derived;
  if (const auto listed = root.find(kDerivedKey); listed != root.end() && listed->is_object()) {
    for (const auto& [raw, value] : listed->items()) {
      derived.emplace_back(canonical_key(raw), value);
    }
  }
  const auto worked_out = [&derived](const std::string& key, const Json& value) {
    return std::any_of(derived.begin(), derived.end(), [&](const auto& entry) {
      return entry.first == key && entry.second == value;
    });
  };

  std::vector<std::string> notes;
  std::vector<std::string> seen;
  for (const auto& [raw, value] : root.items()) {
    const std::string key = canonical_key(raw);
    if (key.empty() || key == "config") {
      continue;  // a comment; and a config file cannot load another
    }
    if (std::find(seen.begin(), seen.end(), key) != seen.end()) {
      throw std::invalid_argument(
          std::format("--config: '{}' is given twice (dashes and underscores mean the same)", raw));
    }
    seen.push_back(key);

    const auto spec = std::find_if(specs.begin(), specs.end(),
                                   [&key](const OptionSpec& s) { return s.key() == key; });
    if (spec == specs.end()) {
      if (std::find(kPythonOnly.begin(), kPythonOnly.end(), key) != kPythonOnly.end()) {
        const bool unset = value.is_null() || (value.is_boolean() && !value.get<bool>());
        if (key == "workers") {
          // The nearest thing to train.py's worker processes.
          const auto threads = std::find_if(specs.begin(), specs.end(), [](const OptionSpec& s) {
            return s.name == "threads";
          });
          if (!unset && threads != specs.end() &&
              !given[static_cast<std::size_t>(threads - specs.begin())]) {
            **std::get_if<int*>(&threads->target) = to_int(raw, value);
          }
        } else if (!unset && key != "report_thumbs" && key != "optuna_prune_warmup") {
          notes.push_back(std::format(
              "--config: '{}' is an option of train.py that mic train does not have; passed over",
              raw));
        }
        continue;
      }
      throw std::invalid_argument(std::format("--config: unknown option '{}'", raw));
    }

    const auto index = static_cast<std::size_t>(spec - specs.begin());
    if (given[index] || value.is_null()) {
      continue;  // the command line wins; null means not specified
    }
    if (worked_out(key, value)) {
      continue;  // not the person's choice: resolve() works it out again
    }
    const bool optional_number = std::holds_alternative<std::optional<int>*>(spec->target) ||
                                 std::holds_alternative<std::optional<double>*>(spec->target);
    if (optional_number && value.is_boolean()) {
      if (!value.get<bool>()) {
        continue;  // false is the option left out
      }
      if (spec->bare.empty()) {
        bad_value(raw, "needs a value");
      }
      // true is the option given with no value.
      std::visit(FromJson{*spec, raw, Json(spec->bare)}, spec->target);
      given[index] = true;
      continue;
    }
    std::visit(FromJson{*spec, raw, value}, spec->target);
    given[index] = true;
  }
  return notes;
}

std::string dump_config(const std::vector<OptionSpec>& specs,
                        const std::vector<std::string>& derived) {
  Json root = Json::object();
  Json worked_out = Json::object();
  for (const OptionSpec& spec : specs) {
    if (spec.name == "config" || spec.name == "dry-run" || spec.name == "resume") {
      continue;
    }
    const std::string key = spec.key();
    root[key] = std::visit(ToJson{}, spec.target);
    if (std::find(derived.begin(), derived.end(), key) != derived.end()) {
      worked_out[key] = root[key];
    }
  }
  if (!worked_out.empty()) {
    root[kDerivedKey] = std::move(worked_out);
  }
  return root.dump(2) + "\n";
}

const SmartPreset& smart_preset(int level) {
  if (level < 1 || level > static_cast<int>(kSmartPresets.size())) {
    throw std::invalid_argument(std::format("--smart: the level must be 1 to 5, got {}", level));
  }
  return kSmartPresets[static_cast<std::size_t>(level - 1)];
}

const RecallFirstPreset& recall_first_preset(int level) {
  if (level < 1 || level > static_cast<int>(kRecallFirstPresets.size())) {
    throw std::invalid_argument(
        std::format("--recall-first: the level must be 1 to 5, got {}", level));
  }
  return kRecallFirstPresets[static_cast<std::size_t>(level - 1)];
}

std::vector<std::string> resolve(Options& o, const std::vector<std::string>& given) {
  const auto is_given = [&given](std::string_view key) {
    return std::find(given.begin(), given.end(), key) != given.end();
  };
  // The options filled in here, for config.json to tell from the given ones.
  std::vector<std::string> derived;

  // What must hold before a preset fills anything in.
  require(!(o.smart && o.ramp_epochs > 0),
          "--smart and --ramp-epochs cannot be combined: the controller takes the place of the "
          "fixed ramp");
  require(!o.rescue || o.smart.has_value(),
          "--rescue needs --smart: classes are rescued at the low points of its cycles");

  // --recall-first: the ends of the pressure and, without --smart, the
  // ramp's length, for what the person did not set.
  if (o.recall_first) {
    const RecallFirstPreset& preset = recall_first_preset(*o.recall_first);
    if (!is_given("ramp_epochs") && !o.smart) {
      o.ramp_epochs = preset.ramp_epochs;
      derived.emplace_back("ramp_epochs");
    }
    if (!is_given("hn_alpha")) {
      o.hn_alpha = preset.hn_alpha;
      derived.emplace_back("hn_alpha");
    }
    if (!is_given("hn_alpha_end")) {
      o.hn_alpha_end = preset.hn_alpha_end;
      derived.emplace_back("hn_alpha_end");
    }
    if (!is_given("imbalance_ratio_start") && preset.imbalance_ratio_start) {
      o.imbalance_ratio_start = preset.imbalance_ratio_start;
      derived.emplace_back("imbalance_ratio_start");
    }
  }

  // What is still unset: from the --smart level, or the plain defaults.
  SmartPreset preset{50, 10, 25.0, 0.25, 3, 3, false, 0.5, 10};
  if (o.smart) {
    preset = smart_preset(*o.smart);
    if (preset.rescue && !is_given("rescue")) {
      o.rescue = true;
      derived.emplace_back("rescue");
    }
  }
  const auto fill = [&derived](auto& option, const auto& value, const char* key) {
    if (!option) {
      option = value;
      derived.emplace_back(key);
    }
  };
  fill(o.epochs, preset.epochs, "epochs");
  fill(o.patience, preset.patience, "patience");
  fill(o.lr_min, o.lr / preset.lr_min_divisor, "lr_min");
  fill(o.lr_cycle_epochs, preset.lr_cycle_epochs, "lr_cycle_epochs");
  fill(o.pressure_step, preset.pressure_step, "pressure_step");
  fill(o.max_rewinds, preset.max_rewinds, "max_rewinds");
  fill(o.keep_top_k, preset.keep_top_k, "keep_top_k");
  fill(o.rescue_ema, preset.rescue_ema, "rescue_ema");

  one_of("--arch", o.arch, {"resnet18", "resnet34", "resnet50", "tiny"});
  one_of("--lr-schedule", o.lr_schedule, {"cosine", "constant"});
  one_of("--optimizer", o.optimizer, {"adamw", "sgd"});
  one_of("--device", o.device, {"auto", "cuda", "cpu"});
  one_of("--recall-agg", o.recall_agg, {"macro", "harmonic", "min"});
  one_of("--threshold-mode", o.threshold_mode, {"global", "per-class"});

  require(*o.epochs >= 1, "--epochs must be at least 1");
  require(o.batch_size >= 2 && o.batch_size <= 65536, "--batch-size must be 2 to 65536");
  require(o.lr > 0.0 && std::isfinite(o.lr), "--lr must be a positive number");
  require(*o.lr_min >= 0.0 && std::isfinite(*o.lr_min), "--lr-min must not be negative");
  require(o.warmup_epochs >= 0, "--warmup-epochs must not be negative");
  require(o.weight_decay >= 0.0 && std::isfinite(o.weight_decay),
          "--weight-decay must not be negative");
  require(o.momentum >= 0.0 && o.momentum < 1.0, "--momentum must be in [0, 1)");
  require(o.seed >= 0, "--seed must not be negative");
  require(o.threads >= 0 && o.threads <= 256, "--threads must be 0 to 256");
  require(*o.patience >= 0, "--patience must not be negative");
  require(o.save_every >= 1, "--save-every must be at least 1");

  require(o.target_recall > 0.0 && o.target_recall <= 1.0, "--target-recall must be in (0, 1]");
  require(o.min_threshold >= 0.0 && o.min_threshold < 1.0, "--min-threshold must be in [0, 1)");
  require(o.per_class_min_count >= 0, "--per-class-min-count must not be negative");
  require(!o.class_alpha_auto || (*o.class_alpha_auto >= 0.0 && *o.class_alpha_auto < 1.0),
          "--class-alpha-auto: BETA must be in [0, 1)");
  require(o.imbalance_ratio >= 1.0, "--imbalance-ratio must be at least 1 (inf for no cap)");
  require(o.focal_gamma >= 0.0 && std::isfinite(o.focal_gamma),
          "--focal-gamma must not be negative");
  require(o.hn_alpha >= 0.0 && std::isfinite(o.hn_alpha), "--hn-alpha must not be negative");
  require(!o.hn_gamma || (*o.hn_gamma >= 0.0 && std::isfinite(*o.hn_gamma)),
          "--hn-gamma must not be negative");
  require(o.hn_margin >= 0.0 && o.hn_margin < 1.0, "--hn-margin must be in [0, 1)");
  require(o.logit_adjust >= 0.0 && std::isfinite(o.logit_adjust),
          "--logit-adjust must not be negative");
  require(o.mined_export >= 0, "--mined-export must not be negative");
  require(o.mining_random_frac >= 0.0 && o.mining_random_frac <= 1.0,
          "--mining-random-frac must be in [0, 1]");
  require(!o.display_channel || *o.display_channel >= 0,
          "--display-channel must not be negative");

  require(!o.ema || (*o.ema > 0.0 && *o.ema < 1.0), "--ema: the decay must be in (0, 1)");
  require(o.freeze_epochs >= 0, "--freeze-epochs must not be negative");
  require(!o.confidence_weight || (*o.confidence_weight >= 0.0 && *o.confidence_weight <= 1.0),
          "--confidence-weight: MIN must be in [0, 1]");
  require(o.confidence_curve == "linear" || o.confidence_weight.has_value(),
          "--confidence-curve needs --confidence-weight");
  require(!o.confidence_train_only || o.confidence_weight.has_value(),
          "--confidence-train-only needs --confidence-weight");
  try {
    (void)metrics::confidence_weight(1, 0.5, o.confidence_curve);
  } catch (const std::invalid_argument& error) {
    throw std::invalid_argument(std::format("--confidence-curve: {}", error.what()));
  }

  require(o.ramp_epochs >= 0, "--ramp-epochs must not be negative");
  require(!o.hn_alpha_end || (*o.hn_alpha_end >= 0.0 && std::isfinite(*o.hn_alpha_end)),
          "--hn-alpha-end must not be negative");
  require(!o.imbalance_ratio_start || *o.imbalance_ratio_start >= 1.0,
          "--imbalance-ratio-start must be at least 1 (inf for no cap)");

  require(*o.lr_cycle_epochs >= 1, "--lr-cycle-epochs must be at least 1");
  require(*o.pressure_step > 0.0 && *o.pressure_step <= 1.0, "--pressure-step must be in (0, 1]");
  require(*o.max_rewinds >= 0, "--max-rewinds must not be negative");
  require(*o.keep_top_k >= 0, "--keep-top-k must not be negative");
  require(o.rescue_alpha_max >= 1.0 && std::isfinite(o.rescue_alpha_max),
          "--rescue-alpha-max must be at least 1");
  require(o.rescue_oversample_max >= 1 && o.rescue_oversample_max <= 1000,
          "--rescue-oversample-max must be 1 to 1000");
  require(*o.rescue_ema >= 0.0 && *o.rescue_ema < 1.0, "--rescue-ema must be in [0, 1)");

  require(o.crt_epochs >= 0, "--crt-epochs must not be negative");
  require(!o.crt_lr || (*o.crt_lr > 0.0 && std::isfinite(*o.crt_lr)),
          "--crt-lr must be a positive number");

  (void)parse_augmentations(o.augment);  // throws, naming the entry
  return derived;
}

}  // namespace mic::train
