// mic detect-train, mic detect-mine and mic detect: the detection cascade's
// subcommands on the command line (cascade.md, "The commands"). What they do
// is in src/cascade.
#pragma once

#include "cascade/detect.h"
#include "cascade/mine.h"
#include "cascade/train.h"

#include <optional>
#include <string>

namespace CLI {
class App;
}  // namespace CLI

namespace mic::app {

// The three commands' options, as the command line fills them. Must stay
// where it is from add_cascade_commands until run_cascade_command returns.
struct CascadeCommands {
  cascade::TrainOptions train;
  std::string train_split;  // --split as given; empty when it is not
  cascade::MineOptions mine;
  std::string mine_new_split;
  cascade::DetectOptions detect;
  std::string detect_classifier;
  std::string detect_split;
  std::string detect_out_dir;
  CLI::App* train_command = nullptr;
  CLI::App* mine_command = nullptr;
  CLI::App* detect_command = nullptr;
};

// Adds detect-train, detect-mine and detect to the program's subcommands.
void add_cascade_commands(CLI::App& app, CascadeCommands& commands);

// Runs the one the command line chose: its exit code, or nothing when it
// chose another command.
std::optional<int> run_cascade_command(CascadeCommands& commands);

}  // namespace mic::app
