// The subcommands of the mic executable. cli.cpp parses the command line into
// these option structs; each run_* returns the process exit code and reports
// failure by throwing.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mic::app {

int run_info();
int run_h5info(const std::string& path);

struct ValidateOptions {
  std::string path;
  // Read every image and print the file's checksum.
  bool checksum = false;
  // Read images through the HDF5 library even where direct reads are possible.
  bool force_hdf5 = false;
};
int run_validate(const ValidateOptions& options);

struct ReadBenchOptions {
  std::string path;
  std::string split = "train";  // train | validate | test | all
  std::size_t batch = 128;
  int threads = 4;
  int prefetch = 0;  // 0 = one batch per thread
  int epochs = 3;
  std::string order = "shuffled";  // shuffled | sequential
  std::uint64_t seed = 0;
  bool checksum = false;
  bool force_hdf5 = false;
};
int run_readbench(const ReadBenchOptions& options);

struct CkptInfoOptions {
  std::string path;  // a checkpoint or weights file, or a run directory
  // Rebuild the network and run the file's self-test through it.
  bool verify = false;
  std::string device = "auto";  // auto | cuda | cpu
};
int run_ckptinfo(const CkptInfoOptions& options);

struct EvaluateOptions {
  std::string checkpoint;  // a checkpoint file, or a run directory
  std::string data;        // the dataset .h5 file
  std::string split = "test";  // train | validate | test
  std::size_t batch_size = 64;
  std::string device = "auto";  // auto | cuda | cpu
  int threads = 4;
  bool amp = false;
  std::string out_dir;  // empty: <checkpoint's directory>/eval_<split>
};
int run_evaluate(const EvaluateOptions& options);

struct InferOptions {
  std::string checkpoint;           // a checkpoint file, or a run directory
  std::vector<std::string> images;  // image files and directories
  bool recursive = false;           // scan the directories all the way down
  std::int64_t window_width = 0;    // in pixels of the images
  std::int64_t window_height = 0;
  std::int64_t stride_x = 0;
  std::int64_t stride_y = 0;  // 0: the same as stride_x
  std::size_t batch_size = 64;
  std::string device = "auto";  // auto | cuda | cpu
  bool amp = true;              // mixed precision on CUDA, as inference.py
  bool grayscale = false;       // turn colour images grey before windowing
  std::string gt;               // a ground-truth JSON file; empty: none
  // Which images' windows go to windows.h5: those with ground truth ("gt"),
  // every one ("all"), or none.
  std::string windows = "gt";
  std::string out_dir;  // empty: inference_<UTC stamp>
};
int run_infer(const InferOptions& options);

struct OptimizeOptions {
  std::string input;   // a dataset .h5 file
  std::string output;  // the rewritten file; replaced when it exists
  std::int64_t resize = 0;           // images become N x N; 0: size kept
  std::string compression = "none";  // none | gzip
  int gzip_level = 4;
  bool drop_removed = false;  // purge the rows flagged in 'removed'
  bool sort_split = false;    // group the rows by split
  std::size_t batch_size = 1024;
  std::string device = "auto";  // where --resize runs: auto | cuda | cpu
  bool progress = true;
};
int run_optimize(const OptimizeOptions& options);

}  // namespace mic::app
