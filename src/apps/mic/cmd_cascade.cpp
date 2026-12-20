#include "apps/mic/cmd_cascade.h"

#include "apps/mic/shared.h"
#include "cascade/raster.h"
#include "util/path.h"

#include <CLI/CLI.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#ifndef MIC_VERSION
#define MIC_VERSION "0.0.0"
#endif

namespace mic::app {

namespace {

const std::vector<std::string> kArchs{"resnet18", "resnet34", "resnet50", "tiny"};
const std::vector<std::string> kDevices{"auto", "cuda", "cpu"};
const std::vector<std::string> kSplits{"train", "validate", "test"};

cascade::Split parse_split(const std::string& name) {
  if (name == "train") {
    return cascade::Split::train;
  }
  if (name == "validate") {
    return cascade::Split::validate;
  }
  return cascade::Split::test;
}

// "70,15,15": the shares of train, validate and test.
std::array<double, 3> parse_shares(const std::string& text) {
  std::array<double, 3> shares{};
  std::istringstream in(text);
  std::string part;
  std::size_t i = 0;
  while (std::getline(in, part, ',')) {
    if (i == 3) {
      i = 4;
      break;
    }
    try {
      std::size_t used = 0;
      shares[i] = std::stod(part, &used);
      if (used != part.size() || !std::isfinite(shares[i])) {
        throw std::invalid_argument(part);
      }
    } catch (const std::exception&) {
      throw std::invalid_argument(std::format("--split {}: '{}' is not a number", text, part));
    }
    ++i;
  }
  if (i != 3) {
    throw std::invalid_argument(
        std::format("--split {}: give three shares, train, validate and test (70,15,15)", text));
  }
  if (!(shares[0] > 0.0) || shares[1] < 0.0 || shares[2] < 0.0) {
    throw std::invalid_argument(std::format(
        "--split {}: the train share must be above 0, the others at least 0", text));
  }
  return shares;
}

std::string iso_utc_now() {
  const auto now = std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now());
  return std::format("{:%Y-%m-%dT%H:%M:%S}Z", now);
}

// --images, one folder each time it is given, so that it never swallows the
// project that follows it.
void add_image_dirs(CLI::App* command, std::vector<std::string>& target) {
  command
      ->add_option("--images", target,
                   "A folder to look for the project's images in when they are not where it "
                   "says, nor beside it (may be given more than once)")
      ->expected(1)
      ->allow_extra_args(false)
      ->multi_option_policy(CLI::MultiOptionPolicy::TakeAll)
      ->check(CLI::ExistingDirectory);
}

}  // namespace

void add_cascade_commands(CLI::App& app, CascadeCommands& c) {
  // ---- detect-train -----------------------------------------------------------------
  cascade::TrainOptions& t = c.train;
  auto* train = app.add_subcommand(
      "detect-train",
      "Train the cascade's detector (a CenterNet) on a GeoLabeller project's point labels");
  c.train_command = train;
  train->option_defaults()->always_capture_default();
  train->add_option("project", t.project, "The GeoLabeller project (.geolabel)")
      ->required()
      ->check(CLI::ExistingFile);
  train->add_option("--metres", t.metres, "A chip's side on the ground, in metres")->required();
  train->add_option("--pixels", t.pixels, "A chip's side in pixels: the images are resampled to "
                                          "--pixels over --metres")
      ->required()
      ->check(CLI::Range(1, 4096));
  train->add_option("--arch", t.arch, "The backbone")->check(CLI::IsMember(kArchs));
  train->add_option("--weights", t.weights,
                    "The backbone's start: a .weights.h5, .ckpt.h5 or PyTorch file")
      ->default_str("ImageNet's, looked up as for mic train")
      ->check(CLI::ExistingFile);
  train->add_flag("--no-pretrained", t.no_pretrained, "Start from random weights");
  train->add_option("--object-metres", t.object_metres, "How large the objects are on the ground")
      ->default_str("--metres / 2");
  train->add_option("--match-metres", t.match_metres,
                    "How near an object a proposal must lie to find it")
      ->default_str("--object-metres / 2");
  train->add_option("--suppress-metres", t.suppress_metres,
                    "Of proposals this near each other on the ground, only the highest is "
                    "kept (one object, one proposal); 0 keeps every peak")
      ->default_str("--object-metres");
  train->add_option("--split", c.train_split,
                    "The shares of the images dealt at random to train, validate and test. "
                    "Not for a project whose group_splits says which groups those are, "
                    "unless with --ignore-group-splits")
      ->default_str("the project's group_splits; without one, 70,15,15");
  train->add_flag("--ignore-group-splits", t.ignore_group_splits,
                  "Deal the images at random (--split) even when the project says which of "
                  "its groups train, validate and test");
  train->add_option("--seed", t.seed, "Seeds the splits, the weights and the tiles");
  train->add_option("--epochs", t.epochs, "Passes over the train images")
      ->check(CLI::Range(1, 100000));
  train->add_option("--batch-size", t.batch_size, "Tiles a step")->check(CLI::Range(1, 4096));
  train->add_option("--tile", t.tile, "A tile's side in pixels, a multiple of 32")
      ->check(CLI::Range(32, 8192));
  train->add_option("--lr", t.lr, "AdamW's learning rate, cosine to 0");
  train->add_option("--weight-decay", t.weight_decay, "AdamW's weight decay");
  train->add_option("--recall-target", t.recall_target,
                    "The share of the validation objects the threshold keeps");
  train->add_option("--floor", t.floor, "The lowest score a proposal is taken at");
  train->add_option("--max-proposals", t.max_proposals, "Proposals an image, the highest first")
      ->check(CLI::Range(1, 1000000));
  train->add_flag("--augment,!--no-augment", t.augment,
                  "Turn and flip the tiles at random (the eight symmetries of a square)");
  train->add_option("--gsd", t.gsd,
                    "Metres a pixel, for images the project gives no ground size");
  add_image_dirs(train, t.image_dirs);
  train->add_option("--out-dir", t.out_dir, "Where the outputs go")
      ->default_str("detector_<UTC time>");
  train->add_option("--device", t.device, "Where the network runs")
      ->check(CLI::IsMember(kDevices));
  train->add_flag("--amp,!--no-amp", t.amp, "Train and validate in mixed precision (CUDA only)");
  train->add_flag("--progress,!--no-progress", t.progress, "Show a progress line on stderr");
  train->add_flag("--dry-run", t.dry_run,
                  "Read the project and its images, report the splits and the sizes, and stop");

  // ---- detect-mine ------------------------------------------------------------------
  cascade::MineOptions& m = c.mine;
  auto* mine = app.add_subcommand(
      "detect-mine",
      "Run the detector over a project and write the chips stage 2 trains on (mic's dataset "
      "format): what it found, its mistakes as hard negatives, and the objects it missed");
  c.mine_command = mine;
  mine->option_defaults()->always_capture_default();
  mine->add_option("project", m.project, "The GeoLabeller project (.geolabel)")
      ->required()
      ->check(CLI::ExistingFile);
  mine->add_option("--detector", m.detector, "The detector (mic detect-train's detector.h5)")
      ->required()
      ->check(CLI::ExistingFile);
  mine->add_option("--out", m.out, "The dataset file to write")->required();
  mine->add_option("--threshold", m.threshold,
                   "The lowest score a proposal is taken at (below the detector's own, so "
                   "that stage 2 sees its near misses)");
  mine->add_option("--max-negatives", m.max_negatives,
                   "Hard negatives an image, the highest scores first")
      ->check(CLI::Range(0, 1000000));
  mine->add_option("--new-split", c.mine_new_split,
                   "The split of images the detector's file does not name, when the project "
                   "gives no sets of its own (group_splits); without it such images are "
                   "refused")
      ->check(CLI::IsMember(kSplits));
  mine->add_flag("--ignore-group-splits", m.ignore_group_splits,
                 "Take every image, whatever the project's group_splits says: for a detector "
                 "trained with the same flag");
  mine->add_option("--gsd", m.gsd, "Metres a pixel, for images the project gives no ground size");
  add_image_dirs(mine, m.image_dirs);
  mine->add_option("--device", m.device, "Where the network runs")->check(CLI::IsMember(kDevices));
  mine->add_flag("--amp,!--no-amp", m.amp, "Run the detector in mixed precision (CUDA only)");
  mine->add_flag("--progress,!--no-progress", m.progress, "Show a progress line on stderr");

  // ---- detect -----------------------------------------------------------------------
  cascade::DetectOptions& d = c.detect;
  auto* detect = app.add_subcommand(
      "detect",
      "Run the detector and the classifier over images and write the detections "
      "GeoLabeller's Model Review opens");
  c.detect_command = detect;
  detect->option_defaults()->always_capture_default();
  detect->add_option("inputs", d.images,
                     "Image files and folders (their images, not their subfolders'), with "
                     "--gsd; or give --project");
  detect->add_option("--detector", d.detector, "The detector (mic detect-train's detector.h5)")
      ->required()
      ->check(CLI::ExistingFile);
  detect->add_option("--classifier", c.detect_classifier,
                     "The classifier: a .ckpt.h5 file, or a run directory (its newest best_* "
                     "checkpoint)")
      ->required()
      ->check(CLI::ExistingPath);
  detect->add_option("--project", d.project,
                     "A GeoLabeller project: its images, and its labels to score against")
      ->check(CLI::ExistingFile);
  detect->add_option("--split", c.detect_split,
                     "With --project: only the images of this split, as mic detect-mine "
                     "gives them (the detector's file, then the project's group_splits)")
      ->check(CLI::IsMember(kSplits));
  detect->add_flag("--ignore-group-splits", d.ignore_group_splits,
                   "With --split: the project's group_splits has no say, for a detector "
                   "trained with the same flag");
  detect->add_option("--gsd", d.gsd, "Metres a pixel, for images with no ground size");
  add_image_dirs(detect, d.image_dirs);
  detect->add_option("--threshold", d.threshold, "The lowest detector score taken")
      ->default_str("the detector's own");
  detect->add_flag("--keep-rejected", d.keep_rejected,
                   "Also write the proposals the classifier rejects, with the class it rates "
                   "highest (\"accepted\": false)");
  detect->add_option("--out", d.out, "The detections file to write")
      ->default_str("detections.json in --out-dir");
  detect->add_option("--out-dir", c.detect_out_dir, "Where the output goes")
      ->default_str("detections_<UTC time>");
  detect->add_option("--batch-size", d.batch_size, "Chips a classifier batch")
      ->check(CLI::Range(1, 65536));
  detect->add_option("--device", d.device, "Where the networks run")
      ->check(CLI::IsMember(kDevices));
  detect->add_flag("--amp,!--no-amp", d.amp,
                   "Run both networks in mixed precision (CUDA only)");
  detect->add_flag("--progress,!--no-progress", d.progress, "Show a progress line on stderr");
}

std::optional<int> run_cascade_command(CascadeCommands& c) {
  if (c.train_command != nullptr && *c.train_command) {
    if (c.train_command->get_option("--split")->count() > 0) {
      c.train.split = parse_shares(c.train_split);
    }
    if (c.train.out_dir.empty() && !c.train.dry_run) {
      c.train.out_dir = "detector_" + utc_stamp();
    }
    cascade::run_detect_train(c.train, std::cout);
    return 0;
  }
  if (c.mine_command != nullptr && *c.mine_command) {
    if (!c.mine_new_split.empty()) {
      c.mine.new_split = parse_split(c.mine_new_split);
    }
    cascade::run_detect_mine(c.mine, std::cout);
    return 0;
  }
  if (c.detect_command != nullptr && *c.detect_command) {
    cascade::DetectOptions& d = c.detect;
    if (!c.detect_split.empty()) {
      d.split = parse_split(c.detect_split);
    }
    if (d.out.empty()) {
      const std::string dir =
          c.detect_out_dir.empty() ? "detections_" + utc_stamp() : c.detect_out_dir;
      d.out = util::to_utf8(util::to_path(dir) / "detections.json");
    }
    TrainedCheckpoint classifier = load_trained_checkpoint(c.detect_classifier);
    d.classifier_path = classifier.path;
    d.classifier = std::move(classifier.checkpoint);
    d.creator = std::string("mic ") + MIC_VERSION;
    d.created = iso_utc_now();
    cascade::run_detect(d, std::cout);
    return 0;
  }
  return std::nullopt;
}

}  // namespace mic::app
