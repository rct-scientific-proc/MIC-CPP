// The options of `mic train`, and the one table that describes them to the
// command line and to the JSON config file alike.
//
// Precedence: options given on the command line > the config file > the
// presets of --smart and --recall-first > defaults.
// Every run writes the options it resolved to <out-dir>/config.json, which is
// itself a valid config file. The values the run worked out for itself - from
// its --smart or --recall-first level, or a default that follows another
// option - are listed again under "_derived": read back, they are worked out
// anew from the options then in force, so that the file with another level
// or rate gives that level's run and not this one's values pinned.
//
// The names are train.py's, so a config file written by either trainer reads
// in the other (options only one of them has are named and passed over).
#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace mic::train {

struct Options {
  std::string h5;       // the dataset file
  std::string config;   // a JSON file of options
  std::string out_dir;  // empty: runs/<local time>

  // ---- model
  std::string arch = "resnet18";
  bool no_pretrained = false;
  std::string weights;  // a .pth, .weights.h5 or .ckpt.h5 file; empty: looked for (find_weights)
  bool no_prior_init = false;
  std::string input_size;  // "N", "HxW" or "native"; empty: 224

  // ---- training
  std::optional<int> epochs;  // 50
  int batch_size = 64;
  double lr = 3e-4;
  std::string lr_schedule = "cosine";
  int warmup_epochs = 1;
  std::optional<double> lr_min;  // lr / 25
  double weight_decay = 1e-4;
  std::string optimizer = "adamw";
  double momentum = 0.9;
  std::int64_t seed = 0;
  std::string device = "auto";
  int threads = 4;
  bool amp = false;
  std::optional<int> patience;  // 10 epochs; with --smart, cycles, per level
  int save_every = 1;
  bool no_progress = false;
  std::string resume;
  bool dry_run = false;  // check what a run checks, then stop before writing anything
  std::optional<double> ema;  // the decay of the averaged weights; unset: none
  int freeze_epochs = 0;

  // ---- objective
  double target_recall = 0.95;
  std::string recall_agg = "harmonic";
  double min_threshold = 0.0;
  std::string threshold_mode = "global";
  int per_class_min_count = 20;
  std::vector<std::string> class_alpha;  // NAME=VALUE
  std::optional<double> class_alpha_auto;
  double imbalance_ratio = std::numeric_limits<double>::infinity();
  double focal_gamma = 2.0;
  double hn_alpha = 0.25;
  std::optional<double> hn_gamma;  // focal_gamma
  double hn_margin = 0.0;
  double logit_adjust = 0.0;
  std::optional<double> confidence_weight;  // the weight of a rating of 1
  std::string confidence_curve = "linear";
  bool confidence_train_only = false;

  // ---- the pressure ramp
  int ramp_epochs = 0;
  std::optional<double> hn_alpha_end;           // hn_alpha
  std::optional<double> imbalance_ratio_start;  // imbalance_ratio
  std::optional<int> recall_first;              // a level, 1 to 5

  // ---- smart mode
  std::optional<int> smart;  // a level, 1 to 5
  std::optional<int> lr_cycle_epochs;
  std::optional<double> pressure_step;
  std::optional<int> max_rewinds;
  std::optional<int> keep_top_k;
  bool rescue = false;
  double rescue_alpha_max = 3.0;
  int rescue_oversample_max = 3;
  std::optional<double> rescue_ema;

  // ---- classifier re-training
  int crt_epochs = 0;
  std::optional<double> crt_lr;  // lr / 10
  bool crt_reinit = false;

  // ---- hard-negative mining
  bool no_mining = false;
  int mined_export = 500;
  double mining_random_frac = 0.2;

  // ---- data
  bool imagenet_norm = false;
  std::optional<int> display_channel;
  std::vector<std::string> augment;  // "name" or "name:key=value,..."
};

using OptionTarget =
    std::variant<bool*, int*, std::int64_t*, double*, std::string*, std::optional<int>*,
                 std::optional<double>*, std::vector<std::string>*>;

struct OptionSpec {
  // The long option without its dashes ("lr-min"); the config key is the
  // same with underscores.
  std::string name;
  OptionTarget target;
  std::string group;  // the heading it is listed under
  std::string help;
  // The values a text option takes; empty for any.
  std::vector<std::string> choices;
  // For an optional number that may be given with no value (--class-alpha-auto
  // on its own, or true in a config file): the value that stands for.
  std::string bare;
  // What --help shows as the default of an option that starts unset.
  std::string unset;

  [[nodiscard]] std::string key() const;  // name with underscores
};

// The table, bound to `options`: the pointers stay valid as long as it does.
// The dataset file ("h5") and the config file ("config") are the first two.
std::vector<OptionSpec> option_specs(Options& options);

// Applies a config file's text to the options. given[i] says that specs[i]
// was set on the command line, which then wins; on return it also says so for
// every option the file set. A value the file lists under "_derived" as the
// one its run worked out is not set - resolve() works it out again - unless
// it was changed in the file since. Returns notes for the person (keys of
// train.py that this trainer does not have). Throws std::invalid_argument
// naming the key for an unknown one or a value of the wrong kind.
std::vector<std::string> apply_config(const std::vector<OptionSpec>& specs,
                                      std::vector<bool>& given, const std::string& json_text);

// The options as the text of a config file. "config", "dry-run" and "resume"
// are left out: they say how one process started, not what the run is - a
// file that kept "resume" would carry on from the old checkpoint when it is
// used to start the run again. `derived` is what resolve() returned: those
// options are written a second time under "_derived" (see apply_config).
std::string dump_config(const std::vector<OptionSpec>& specs,
                        const std::vector<std::string>& derived = {});

// Fills what is still unset and checks every value. `given` names the options
// the person set themselves, on the command line or in the config file, as
// config keys ("hn_alpha"): the presets of --smart and --recall-first fill
// only what is not among them. Returns the config keys of the options it
// filled in. Throws std::invalid_argument naming the option.
std::vector<std::string> resolve(Options& options, const std::vector<std::string>& given = {});

// What --smart LEVEL presets, 1 (quick) to 5 (a marathon).
struct SmartPreset {
  int epochs;
  int lr_cycle_epochs;
  double lr_min_divisor;  // lr-min = lr / this
  double pressure_step;
  int max_rewinds;
  int keep_top_k;
  bool rescue;
  double rescue_ema;
  int patience;  // in cycles
};
const SmartPreset& smart_preset(int level);

// What --recall-first LEVEL presets, 1 (a brief soft start) to 5 (a long
// opening on recall alone).
struct RecallFirstPreset {
  int ramp_epochs;
  double hn_alpha;
  double hn_alpha_end;
  std::optional<double> imbalance_ratio_start;
};
const RecallFirstPreset& recall_first_preset(int level);

}  // namespace mic::train
