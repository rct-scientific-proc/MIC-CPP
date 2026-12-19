// mic train: train a ResNet on a dataset file. mic search: many such runs,
// each with options drawn from a search space.
//
// The options come from one table (train/options.h) that both the command
// line and the --config file are read through, so the two cannot drift apart.
// What the run does with them is in train/run.h.
#include "apps/mic/cmd_train.h"

#include "train/run.h"
#include "train/search.h"
#include "util/path.h"

#include <CLI/CLI.hpp>

#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <variant>

namespace mic::app {

namespace {

// Registers one option of the table with CLI11.
struct Register {
  CLI::App* command;
  std::string flag;  // "--lr-min"
  const train::OptionSpec& spec;

  CLI::Option* operator()(bool* target) const {
    return command->add_flag(flag, *target, spec.help);
  }
  CLI::Option* operator()(int* target) const {
    return command->add_option(flag, *target, spec.help)->capture_default_str();
  }
  CLI::Option* operator()(std::int64_t* target) const {
    return command->add_option(flag, *target, spec.help)->capture_default_str();
  }
  CLI::Option* operator()(double* target) const {
    return command->add_option(flag, *target, spec.help)->capture_default_str();
  }
  CLI::Option* operator()(std::string* target) const {
    CLI::Option* option = command->add_option(flag, *target, spec.help);
    if (!spec.choices.empty()) {
      option->check(CLI::IsMember(spec.choices));
    }
    if (!target->empty()) {
      option->capture_default_str();
    } else if (!spec.unset.empty()) {
      option->default_str(spec.unset);
    }
    return option;
  }
  CLI::Option* operator()(std::optional<int>* target) const {
    return unset_number(command->add_option(flag, *target, spec.help));
  }
  CLI::Option* operator()(std::optional<double>* target) const {
    return unset_number(command->add_option(flag, *target, spec.help));
  }
  CLI::Option* operator()(std::vector<std::string>* target) const {
    // One value each time the option is given, so that it never swallows the
    // dataset file that follows it.
    return command->add_option(flag, *target, spec.help)
        ->expected(1)
        ->allow_extra_args(false)
        ->multi_option_policy(CLI::MultiOptionPolicy::TakeAll);
  }

 private:
  // A number that starts unset. One that may be given with no value takes
  // the value that stands for; CLI11 uses the default text for that.
  CLI::Option* unset_number(CLI::Option* option) const {
    option->check(CLI::Number);
    if (!spec.bare.empty()) {
      option->expected(0, 1)->default_str(spec.bare);
    } else if (!spec.unset.empty()) {
      option->default_str(spec.unset);
    }
    return option;
  }
};

std::string read_text(const std::string& path) {
  std::ifstream in(util::to_path(path), std::ios::binary);
  if (!in) {
    throw std::runtime_error(std::format("--config: cannot read {}", path));
  }
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

// Registers the option table of mic train with a subcommand.
void register_table(CLI::App* subcommand, TrainCommand& command) {
  // An option that may be given without a value must not take the dataset
  // file for one.
  subcommand->validate_optional_arguments();

  command.specs = train::option_specs(command.options);
  command.parsed.clear();
  for (const train::OptionSpec& spec : command.specs) {
    CLI::Option* option = nullptr;
    if (spec.name == "h5") {
      option = subcommand->add_option("h5", command.options.h5,
                                      spec.help + "; may instead be given in --config as \"h5\"");
    } else {
      option = std::visit(Register{subcommand, "--" + spec.name, spec}, spec.target);
      option->group(spec.group);
    }
    command.parsed.push_back(option);
  }
}

}  // namespace

CLI::App* add_train_command(CLI::App& app, TrainCommand& command) {
  CLI::App* train = app.add_subcommand(
      "train",
      "Train a ResNet on a dataset file: reach the recall target on the genuine classes, "
      "then raise hard-negative specificity at that recall");
  register_table(train, command);
  return train;
}

CLI::App* add_search_command(CLI::App& app, SearchCommand& command) {
  CLI::App* search = app.add_subcommand(
      "search",
      "Search for the options that train best: many runs of mic train, each with options "
      "drawn from a search space, the later ones where the earlier ones scored well. Every "
      "option of mic train is taken; one given here is the same for every trial");
  register_table(search, command.train);

  train::SearchOptions& o = command.search;
  const std::string group = "Search";
  search->add_option("--trials", o.trials,
                     "How many trials the study holds when the search is done. Given the "
                     "--out-dir of an earlier search, the study there is carried on to this "
                     "many")
      ->required()
      ->group(group);
  search->add_option("--space", o.space,
                     "The search space: a JSON file, {option: {\"type\": \"float\" | \"int\" | "
                     "\"categorical\", \"low\", \"high\", \"log\", \"step\", \"choices\"}}")
      ->default_str("lr, weight-decay, optimizer, focal-gamma, hn-alpha-end, recall-first")
      ->group(group);
  search->add_option("--search-seed", o.search_seed, "Seed of the draws from the space")
      ->capture_default_str()
      ->group(group);
  search->add_option("--startup-trials", o.startup_trials,
                     "Trials drawn at random before the search follows the earlier trials' "
                     "scores")
      ->capture_default_str()
      ->group(group);
  search->add_flag("--no-prune", o.no_prune,
                   "Run every trial to its end. Otherwise a trial is stopped when its best score "
                   "is below the median of the earlier trials at the same epoch")
      ->group(group);
  search->add_option("--prune-warmup", o.prune_warmup,
                     "Epochs every trial gets before it can be stopped")
      ->capture_default_str()
      ->group(group);
  search->add_option("--prune-startup", o.prune_startup,
                     "Earlier trials there must be before one is stopped")
      ->capture_default_str()
      ->group(group);
  search->add_flag("--keep-checkpoints", o.keep_checkpoints,
                   "Keep every trial's best checkpoint. Otherwise only the best trial's weights "
                   "stay on disk")
      ->group(group);
  return search;
}

int run_train(TrainCommand& command) {
  train::Options& options = command.options;
  // What the person set: on the command line, then in the config file.
  std::vector<bool> given;
  for (const CLI::Option* option : command.parsed) {
    given.push_back(option->count() > 0);
  }
  if (!options.config.empty()) {
    for (const std::string& note :
         train::apply_config(command.specs, given, read_text(options.config))) {
      std::cout << "note: " << note << '\n';
    }
  }
  if (options.h5.empty()) {
    throw std::invalid_argument(
        "the dataset .h5 file is required: give it on the command line, or as \"h5\" in "
        "--config");
  }
  std::vector<std::string> given_keys;
  for (std::size_t i = 0; i < command.specs.size(); ++i) {
    if (given[i]) {
      given_keys.push_back(command.specs[i].key());
    }
  }
  const std::vector<std::string> derived = train::resolve(options, given_keys);
  train::run(options, train::dump_config(command.specs, derived), std::cout);
  return 0;
}

int run_search(SearchCommand& command) {
  train::SearchRequest request;
  request.base = command.train.options;
  for (const CLI::Option* option : command.train.parsed) {
    request.given.push_back(option->count() > 0);
  }
  if (!request.base.config.empty()) {
    request.config_text = read_text(request.base.config);
  }
  request.search = command.search;
  train::run_search(request, std::cout);
  return 0;
}

}  // namespace mic::app
