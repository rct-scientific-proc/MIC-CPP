// A hyper-parameter search: `mic search`.
//
// A study is a row of training runs - trials - each with some of the options
// of `mic train` drawn from a search space. The first trials are drawn at
// random; after them each new trial is drawn where the earlier ones scored
// well (a tree-structured Parzen estimator: for every option, the values of
// the best tenth of the trials are modelled as one density and the rest as
// another, and the candidate where the first most outweighs the second is
// taken). A trial that is clearly behind the others at the same epoch is
// stopped early.
//
// What a trial scores: the share of hard negatives rejected (specificity) at
// its best epoch when that epoch met the recall target; below the target,
// recall - 1, which is negative - so every trial that met the target ranks
// above every trial that did not, and those are ordered by how close they
// came.
//
// Every trial runs in this process, one after the other, through train::run.
// The study directory holds
//   study.json        the space, the options the trials share and every trial
//                     so far; rewritten after each trial, and what the same
//                     --out-dir carries on from
//   trials.csv        one line per trial
//   best_trial.json   the best trial and the command that trains it again
//   trial_NNN/        each trial's run directory, as mic train writes it,
//                     without the checkpoint to resume from; the weights are
//                     kept for the best trial only unless asked otherwise
//   trial_NNN.log     what the run printed
//
// No LibTorch and no JSON library in this header.
#pragma once

#include "train/options.h"

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace mic::train {

// ---- the space ------------------------------------------------------------------

// One option the search sets.
struct Dimension {
  enum class Kind : std::uint8_t { real, integer, categorical };

  std::string key;  // the option's config key ("weight_decay")
  Kind kind = Kind::real;
  // real and integer: the ends, both of which can be drawn.
  double low = 0.0;
  double high = 0.0;
  bool log = false;   // drawn evenly in the logarithm
  double step = 0.0;  // real: 0 for any value, otherwise low + k step; integer: at least 1
  // categorical: each choice as JSON text - "\"sgd\"", "3", "null" (the
  // option left unset), "[\"hflip\"]".
  std::vector<std::string> choices;
};
using Space = std::vector<Dimension>;

// The space searched when no file is given: learning rate, weight decay,
// optimizer, focal gamma, the loss weight the hard negatives end at, and the
// --recall-first level.
Space default_space();

// The text of a space file: a JSON object {option: spec}. The keys are option
// names of mic train, with dashes or underscores; one that starts with '_' is
// a comment. A spec is {"type": "float" | "int" | "categorical"} with "low",
// "high", optional "log" and "step" for the numbers and "choices" for the
// last. Throws std::invalid_argument naming the key. The dimensions come out
// ordered by key.
Space parse_space(const std::string& json_text);

// The space as the text of a space file, the same for the same space.
std::string dump_space(const Space& space);

// "1e-05 .. 0.01, log" / "adamw | sgd" - a dimension for the person.
std::string describe(const Dimension& dimension);

// ---- points -----------------------------------------------------------------------

// A trial's place in the space: per dimension the number drawn, or the index
// of the choice.
using Point = std::vector<double>;

// What one coordinate stands for, as JSON text ("0.00031", "\"sgd\"", "null")
// and as the person reads it ("0.00031", "sgd", "unset").
std::string value_json(const Dimension& dimension, double coordinate);
std::string value_text(const Dimension& dimension, double coordinate);

// A finished trial, as the sampler sees it.
struct Observation {
  Point point;
  double value = 0.0;  // higher is better
};

struct SamplerOptions {
  int startup_trials = 10;  // drawn at random before the densities are used
  int candidates = 24;      // drawn from the density of the good trials, per option
};

// The point of trial number `trial` (from 0). It depends on the seed, the
// trial's number and the observations, and on nothing else: a study that is
// carried on draws what it would have drawn in one go.
Point suggest(const Space& space, const std::vector<Observation>& history, std::uint64_t seed,
              int trial, const SamplerOptions& options = {});

// ---- stopping a trial ---------------------------------------------------------------

// A trial's score for one epoch: specificity at the recall target, or
// recall - 1 below it. At the target on a dataset whose validation split has
// no hard negatives (the specificity is not a number) it is 0: the lowest
// score of a trial at the target, above every trial below it.
double score_of(bool target_met, double recall, double specificity);

// Whether a trial should be given up after its latest epoch. `current` holds
// its score for every epoch so far, `earlier` the same for the trials that
// ended before it. It is behind when the best score it has reached is below
// the median of the best scores the earlier trials had reached by the same
// epoch. Never during the first `warmup_epochs` epochs, and not before
// `startup_trials` earlier trials got as far.
bool falls_behind(const std::vector<std::vector<double>>& earlier,
                  const std::vector<double>& current, int warmup_epochs, int startup_trials);

// ---- the search ----------------------------------------------------------------------

struct SearchOptions {
  int trials = 0;             // how many the study holds when the search is done
  std::string space;          // a space file; empty: default_space()
  std::int64_t search_seed = 0;
  int startup_trials = 10;
  bool no_prune = false;
  int prune_warmup = 3;       // epochs a trial always gets
  int prune_startup = 5;      // earlier trials needed before one is stopped
  bool keep_checkpoints = false;
};

struct SearchRequest {
  // The options of mic train as the command line set them, and for each
  // option of the table (option_specs) whether it did: such an option is
  // pinned, and leaves the space.
  Options base;
  std::vector<bool> given;
  // The text of the --config file, applied beneath the command line and
  // beneath what a trial draws; empty for none.
  std::string config_text;
  SearchOptions search;
};

// Runs the study to its number of trials. base.out_dir is the study's
// directory ("runs/search_<local time>" when empty); one that already holds a
// study over the same space is carried on; any other folder that is not empty
// is refused. Before the first trial the corners of the space are tried as
// mic train --dry-run tries a run - the numbers at both ends, every choice
// once; with base.dry_run that is all, and nothing is written. Lines for the
// person go to `log`. Throws std::invalid_argument for options or a space
// that cannot be used, std::runtime_error when trial after trial fails.
void run_search(const SearchRequest& request, std::ostream& log);

}  // namespace mic::train
