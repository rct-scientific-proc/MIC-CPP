// One training run: what `mic train` does once its options are settled.
//
// The objective: reach the target aggregated recall over the genuine classes,
// then make hard-negative specificity at that recall as high as it will go.
// Each epoch ends with a pass over the validation split and a threshold sweep
// that enforces the recall target; the threshold chosen travels in every
// checkpoint beside the weights.
//
// Written to the output directory:
//   best_e<epoch>_rec<recall>_spec<specificity>_<UTC time>.ckpt.h5
//                         the best epoch so far: one that meets the target
//                         beats one that does not, then the higher
//                         specificity, then the higher recall
//   last_*.ckpt.h5        the latest epoch, with the optimizer's state: what
//                         --resume carries on from
//   metrics.csv           one line per epoch
//   class_thresholds.csv  one line per epoch and genuine class
//   config.json           the options the run used; a valid --config file
//   mined_hard_negatives.csv  the hard negatives that stayed hardest
#pragma once

#include "train/options.h"

#include <functional>
#include <iosfwd>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace mic::train {

struct RunResult {
  std::string out_dir;
  std::string best_checkpoint;    // empty when the run wrote none
  std::optional<int> best_epoch;  // of this process's epochs
  bool target_met = false;        // at the best epoch
  double recall = 0.0;
  double specificity = 0.0;
  int epochs_run = 0;
  // Before its epochs were up: by --patience, or by the epoch hook.
  bool stopped_early = false;
  bool stopped_by_hook = false;
};

// An epoch's result on validation, as a caller that follows the run is told
// it.
struct EpochReport {
  int epoch = 0;
  bool target_met = false;
  double recall = 0.0;
  double specificity = 0.0;
};

// What a program that runs many runs - a search - asks of each.
struct RunControl {
  // Called after every epoch, once its line is in metrics.csv. Returning
  // false ends the run there the way an early stop does: a classifier
  // re-training still to come is left out, and the run's files are
  // completed. This is how a search stops a trial that is not keeping up.
  std::function<bool(const EpochReport&)> after_epoch;
  // Leave out the checkpoint a run resumes from (last_*): three times the
  // size of the weights and written every --save-every epochs, for a run
  // nobody will resume.
  bool resumable = true;
};

// options must have been through resolve(). config_json is their text, as
// dump_config gives it. Lines for the person go to `log`; the progress line,
// when wanted, to stderr. Throws on anything that stops the run.
RunResult run(const Options& options, const std::string& config_json, std::ostream& log,
              const RunControl& control = {});

// The pretrained weights file for an architecture when none is named. The
// folder the MIC_WEIGHTS_DIR environment variable names is searched, then
// ./weights; in each, <arch>.weights.h5 comes before <arch>.pth, and that
// before the name torchvision publishes the network's ImageNet weights
// under (published_weights). Empty when there is none.
std::string find_weights(const std::string& arch);

// The file names torchvision publishes an architecture's ImageNet weights
// under, the preferred one first, and the address they are downloaded from
// (address + name). Empty for a name that is no architecture.
std::vector<std::string> published_weights(const std::string& arch);
inline constexpr std::string_view kPublishedWeightsAt = "https://download.pytorch.org/models/";

}  // namespace mic::train
