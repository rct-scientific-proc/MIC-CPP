// mic - the command line.
//
//   mic info              the LibTorch / CUDA / HDF5 runtime this build uses
//   mic bench             synthetic training-step benchmark
//   mic h5info FILE       datasets in an HDF5 file and how they are stored
//   mic validate FILE     check a dataset file against h5_format.md
//   mic readbench FILE    how fast batches of a split come off the disk
//   mic ckptinfo FILE     what a checkpoint holds; --verify runs its self-test
//   mic evaluate CKPT H5  score a checkpoint on a split at its stored threshold
//   mic infer CKPT IMG..  slide a window over whole images; detections and,
//                         with --gt, how they compare with labelled points
//   mic optimize-h5 IN OUT  rewrite a dataset file into the layout that loads
//                         fastest; optionally purge, regroup, resize
//   mic train H5          train a ResNet on a dataset file
//   mic search H5         many training runs over a search space, to find
//                         the options that train best
//
// mic is self-contained: no command starts another program. Where a message
// names a script (the checkpoint converter, say), it is telling the person
// what to run themselves.
#include "apps/mic/cli.h"

#include "apps/mic/cmd_cascade.h"
#include "apps/mic/cmd_train.h"
#include "apps/mic/commands.h"
#include "engine/bench.h"

#include <CLI/CLI.hpp>

#include <exception>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#ifndef MIC_VERSION
#define MIC_VERSION "0.0.0"
#endif

namespace mic::app {

int run_cli(const std::vector<std::string>& arguments) {
  CLI::App app{"mic - imbalanced snippet classifier trainer (C++ port)", "mic"};
  app.set_version_flag("--version", std::string("mic ") + MIC_VERSION);
  app.require_subcommand(1);

  auto* info = app.add_subcommand("info", "Show the LibTorch, CUDA and HDF5 runtime in use");

  mic::engine::BenchOptions bench_options;
  auto* bench = app.add_subcommand(
      "bench", "Time synthetic training steps (ResNet, mixed precision, fused AdamW)");
  bench->option_defaults()->always_capture_default();
  bench->add_option("--arch", bench_options.arch, "Network")
      ->check(CLI::IsMember(mic::engine::bench_archs()));
  bench->add_option("--device", bench_options.device, "Where to run")
      ->check(CLI::IsMember({"cuda", "cpu"}));
  bench
      ->add_option("--task", bench_options.task,
                   "fixed: one batch reused (pure step time). prototypes: fresh batches "
                   "of a learnable task, scored on unseen batches afterwards")
      ->check(CLI::IsMember({"fixed", "prototypes"}));
  bench->add_option("--size", bench_options.size, "Square input size in pixels")
      ->check(CLI::Range(32, 4096));
  bench->add_option("--batch", bench_options.batch, "Batch size")->check(CLI::Range(1, 65536));
  bench->add_option("--channels", bench_options.channels, "Input channels")
      ->check(CLI::Range(1, 1024));
  bench->add_option("--classes", bench_options.classes, "Output classes")
      ->check(CLI::Range(2, 100000));
  bench->add_option("--warmup", bench_options.warmup, "Untimed steps before the clock starts")
      ->check(CLI::NonNegativeNumber);
  bench->add_option("--steps", bench_options.steps, "Timed steps")->check(CLI::PositiveNumber);
  bench->add_option("--lr", bench_options.lr, "AdamW learning rate")->check(CLI::PositiveNumber);
  bench->add_option("--weight-decay", bench_options.weight_decay, "AdamW weight decay")
      ->check(CLI::NonNegativeNumber);
  bench->add_option("--seed", bench_options.seed, "Random seed");
  bench->add_flag("--amp,!--no-amp", bench_options.amp,
                  "Mixed precision: autocast + gradient scaling (CUDA only)");
  bench->add_flag("--channels-last,!--no-channels-last", bench_options.channels_last,
                  "NHWC weights and input (measure first: it can be much slower)");

  std::string h5_path;
  auto* h5info =
      app.add_subcommand("h5info", "List an HDF5 file's datasets and how they are stored");
  h5info->add_option("file", h5_path, "The .h5 file")->required()->check(CLI::ExistingFile);

  ValidateOptions validate_options;
  auto* validate = app.add_subcommand(
      "validate", "Check a dataset file against h5_format.md and summarise it");
  validate->add_option("file", validate_options.path, "The dataset .h5 file")
      ->required()
      ->check(CLI::ExistingFile);
  validate->add_flag("--checksum", validate_options.checksum,
                     "Also read every image and print the file's checksum");
  validate->add_flag("--hdf5", validate_options.force_hdf5,
                     "Read images through the HDF5 library even where the file allows "
                     "direct reads");

  ReadBenchOptions read_options;
  auto* readbench = app.add_subcommand(
      "readbench", "Time reading one split in batches (no GPU work)");
  readbench->option_defaults()->always_capture_default();
  readbench->add_option("file", read_options.path, "The dataset .h5 file")
      ->required()
      ->check(CLI::ExistingFile);
  readbench->add_option("--split", read_options.split, "Rows to read")
      ->check(CLI::IsMember({"train", "validate", "test", "all"}));
  readbench->add_option("--batch", read_options.batch, "Images per batch")
      ->check(CLI::Range(1, 1 << 20));
  readbench->add_option("--threads", read_options.threads,
                        "Reader threads; 0 reads on the main thread")
      ->check(CLI::Range(0, 256));
  readbench->add_option("--prefetch", read_options.prefetch,
                        "Batches read ahead; 0 means one per thread")
      ->check(CLI::Range(0, 4096));
  readbench->add_option("--epochs", read_options.epochs, "Passes over the split")
      ->check(CLI::PositiveNumber);
  readbench->add_option("--order", read_options.order, "Row order within a pass")
      ->check(CLI::IsMember({"shuffled", "sequential"}));
  readbench->add_option("--seed", read_options.seed, "Shuffle seed");
  readbench->add_flag("--checksum", read_options.checksum,
                      "Print each pass's checksum (slows the pass down)");
  readbench->add_flag("--hdf5", read_options.force_hdf5,
                      "Read images through the HDF5 library even where the file allows "
                      "direct reads");

  CkptInfoOptions ckpt_options;
  auto* ckptinfo = app.add_subcommand(
      "ckptinfo", "Describe a checkpoint or weights file; --verify runs its self-test");
  ckptinfo->option_defaults()->always_capture_default();
  ckptinfo
      ->add_option("file", ckpt_options.path,
                   "A .ckpt.h5 or .weights.h5 file, or a run directory (its newest best_* "
                   "checkpoint)")
      ->required()
      ->check(CLI::ExistingPath);
  ckptinfo->add_flag("--verify", ckpt_options.verify,
                     "Rebuild the network and compare its output for the input stored in "
                     "the file with the output stored beside it");
  ckptinfo->add_option("--device", ckpt_options.device, "Where --verify runs")
      ->check(CLI::IsMember({"auto", "cuda", "cpu"}));

  EvaluateOptions evaluate_options;
  auto* evaluate = app.add_subcommand(
      "evaluate", "Score a trained checkpoint on a dataset split at its stored threshold");
  evaluate->option_defaults()->always_capture_default();
  evaluate
      ->add_option("checkpoint", evaluate_options.checkpoint,
                   "A .ckpt.h5 file, or a run directory (its newest best_* checkpoint)")
      ->required()
      ->check(CLI::ExistingPath);
  evaluate->add_option("h5", evaluate_options.data, "The dataset .h5 file")
      ->required()
      ->check(CLI::ExistingFile);
  evaluate
      ->add_option("--split", evaluate_options.split,
                   "Rows to score: train, validate or test (0, 1, 2 also accepted)")
      ->transform(CLI::CheckedTransformer(
          std::map<std::string, std::string>{{"0", "train"}, {"1", "validate"}, {"2", "test"}}));
  evaluate->add_option("--batch-size", evaluate_options.batch_size, "Images per batch")
      ->check(CLI::Range(1, 65536));
  evaluate->add_option("--device", evaluate_options.device, "Where the network runs")
      ->check(CLI::IsMember({"auto", "cuda", "cpu"}));
  evaluate->add_option("--threads", evaluate_options.threads,
                       "Reader threads; 0 reads on the main thread")
      ->check(CLI::Range(0, 256));
  evaluate->add_flag("--amp,!--no-amp", evaluate_options.amp,
                     "Run the network in mixed precision (CUDA only): faster, scores "
                     "differ from full precision by about 1e-3");
  evaluate->add_option("--out-dir", evaluate_options.out_dir,
                       "Where the outputs go [<checkpoint's directory>/eval_<split>]");

  InferOptions infer_options;
  auto* infer = app.add_subcommand(
      "infer", "Slide a window over whole images and report what the checkpoint accepts");
  infer->option_defaults()->always_capture_default();
  infer
      ->add_option("checkpoint", infer_options.checkpoint,
                   "A .ckpt.h5 file, or a run directory (its newest best_* checkpoint)")
      ->required()
      ->check(CLI::ExistingPath);
  infer
      ->add_option("images", infer_options.images,
                   "Image files and directories (scanned for bmp, jpeg, jpg, png, tif, tiff)")
      ->required();
  infer->add_flag("-r,--recursive", infer_options.recursive,
                  "Scan the directories all the way down, not only their top level");
  infer
      ->add_option("--window-width", infer_options.window_width,
                   "Window size in pixels of the images; windows are resized to the "
                   "checkpoint's input size unless they already have it")
      ->required()
      ->check(CLI::Range(1, 1 << 20));
  infer->add_option("--window-height", infer_options.window_height, "See --window-width")
      ->required()
      ->check(CLI::Range(1, 1 << 20));
  infer->add_option("--stride-x", infer_options.stride_x, "Step between windows, across")
      ->required()
      ->check(CLI::Range(1, 1 << 20));
  infer->add_option("--stride-y", infer_options.stride_y, "Step between windows, down")
      ->default_str("--stride-x")
      ->check(CLI::Range(1, 1 << 20));
  infer->add_option("--batch-size", infer_options.batch_size, "Windows per batch")
      ->check(CLI::Range(1, 65536));
  infer->add_option("--device", infer_options.device, "Where the network runs")
      ->check(CLI::IsMember({"auto", "cuda", "cpu"}));
  infer->add_flag("--amp,!--no-amp", infer_options.amp,
                  "Run the network in mixed precision (CUDA only). On by default: scores "
                  "differ from full precision by about 1e-3, which matters only for a "
                  "window sitting exactly at a threshold");
  infer->add_flag("--grayscale", infer_options.grayscale,
                  "Turn colour images grey before windowing (for models trained on "
                  "one-band snippets)");
  infer
      ->add_option("--gt", infer_options.gt,
                   "Ground-truth JSON (GeoLabeller export). Images are matched by file "
                   "name; a point is hit when an accepted window of its class contains it")
      ->check(CLI::ExistingFile);
  infer
      ->add_option("--windows", infer_options.windows,
                   "Whose windows go to windows.h5: the images with ground truth, all "
                   "images, or none")
      ->check(CLI::IsMember({"gt", "all", "none"}));
  infer->add_option("--out-dir", infer_options.out_dir, "Where the outputs go")
      ->default_str("inference_<UTC time>");

  OptimizeOptions optimize_options;
  auto* optimize = app.add_subcommand(
      "optimize-h5",
      "Rewrite a dataset file with contiguous, uncompressed images - the layout that "
      "loads fastest - carrying every other dataset and attribute along");
  optimize->option_defaults()->always_capture_default();
  optimize->add_option("input", optimize_options.input, "The dataset .h5 file to read")
      ->required()
      ->check(CLI::ExistingFile);
  optimize
      ->add_option("output", optimize_options.output,
                   "The file to write; one already there is replaced once the new one is "
                   "complete")
      ->required();
  optimize
      ->add_option("--resize", optimize_options.resize,
                   "Resize the images to N x N (bilinear, antialiased). Worth it when the "
                   "stored images are larger than the size trained at")
      ->default_str("keep the stored size")
      ->check(CLI::Range(1, 1 << 16));
  optimize
      ->add_option("--compression", optimize_options.compression,
                   "none: contiguous images, each one read at a known offset. gzip: one "
                   "compressed chunk per image - smaller, slower to read")
      ->check(CLI::IsMember({"none", "gzip"}));
  optimize->add_option("--gzip-level", optimize_options.gzip_level, "With --compression gzip")
      ->check(CLI::Range(0, 9));
  optimize->add_flag("--drop-removed", optimize_options.drop_removed,
                     "Purge the snippets flagged in the 'removed' dataset; the output then "
                     "has no 'removed' dataset");
  optimize->add_flag("--sort-split", optimize_options.sort_split,
                     "Group the rows by split (train, validate, test) so each is one run of "
                     "the file. Every row gets a new number: do it before training, not "
                     "between runs that refer to rows");
  optimize->add_option("--batch-size", optimize_options.batch_size,
                       "Most images read, resized and written per step")
      ->check(CLI::Range(1, 1 << 20));
  optimize->add_option("--device", optimize_options.device, "Where --resize runs")
      ->check(CLI::IsMember({"auto", "cuda", "cpu"}));
  optimize->add_flag("--progress,!--no-progress", optimize_options.progress,
                     "Print a progress line every few seconds during a long rewrite");

  TrainCommand train_command;
  auto* train = add_train_command(app, train_command);
  SearchCommand search_command;
  auto* search = add_search_command(app, search_command);
  CascadeCommands cascade_commands;
  add_cascade_commands(app, cascade_commands);

  try {
    // CLI11 takes the arguments last first.
    app.parse(std::vector<std::string>(arguments.rbegin(), arguments.rend()));
  } catch (const CLI::ParseError& error) {
    return app.exit(error);
  }

  try {
    if (*info) {
      return run_info();
    }
    if (*bench) {
      mic::engine::run_bench(bench_options, std::cout);
      return 0;
    }
    if (*h5info) {
      return run_h5info(h5_path);
    }
    if (*validate) {
      return run_validate(validate_options);
    }
    if (*readbench) {
      return run_readbench(read_options);
    }
    if (*ckptinfo) {
      return run_ckptinfo(ckpt_options);
    }
    if (*evaluate) {
      return run_evaluate(evaluate_options);
    }
    if (*infer) {
      return run_infer(infer_options);
    }
    if (*optimize) {
      return run_optimize(optimize_options);
    }
    if (*train) {
      return run_train(train_command);
    }
    if (*search) {
      return run_search(search_command);
    }
    if (const std::optional<int> code = run_cascade_command(cascade_commands)) {
      return *code;
    }
  } catch (const std::exception& error) {
    std::cerr << "mic: error: " << error.what() << '\n';
    return 1;
  }
  return 0;
}

}  // namespace mic::app
