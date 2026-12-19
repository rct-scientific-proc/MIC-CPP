// mic train and mic search: the subcommands' options on the command line.
#pragma once

#include "train/options.h"
#include "train/search.h"

#include <vector>

namespace CLI {
class App;
class Option;
}  // namespace CLI

namespace mic::app {

// The options, the table that describes them, and what the command line made
// of each. The table points into `options`, so this must stay where it is
// from add_train_command until run_train returns.
struct TrainCommand {
  train::Options options;
  std::vector<train::OptionSpec> specs;
  std::vector<CLI::Option*> parsed;  // one per spec
};

// Adds `train` to the program's subcommands.
CLI::App* add_train_command(CLI::App& app, TrainCommand& command);

// Runs it once the command line is parsed: the config file is applied beneath
// what the command line gave, then the run starts.
int run_train(TrainCommand& command);

// mic search takes every option of mic train - one given there is the same
// for every trial - and its own beside them.
struct SearchCommand {
  TrainCommand train;
  train::SearchOptions search;
};

// Adds `search` to the program's subcommands.
CLI::App* add_search_command(CLI::App& app, SearchCommand& command);

// Runs the study once the command line is parsed.
int run_search(SearchCommand& command);

}  // namespace mic::app
