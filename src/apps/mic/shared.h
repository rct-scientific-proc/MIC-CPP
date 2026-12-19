// What several subcommands do the same way.
#pragma once

#include "ckpt/checkpoint.h"

#include <filesystem>
#include <string>

namespace mic::app {

struct TrainedCheckpoint {
  std::string path;  // the file that was loaded
  ckpt::Checkpoint checkpoint;
};

// A checkpoint argument: a .ckpt.h5 file, or a run directory standing for its
// newest best_* checkpoint. Throws std::runtime_error when there is none
// (naming the converter when the place holds PyTorch checkpoints) or when the
// file is a weights file.
TrainedCheckpoint load_trained_checkpoint(const std::string& argument);

// Writes a text file in one go. Throws std::runtime_error when it cannot.
void write_text(const std::filesystem::path& path, const std::string& text);

// The current UTC time as 20261218T153042Z, for names of output folders.
std::string utc_stamp();

// One field of a CSV line: quoted, with quotes doubled, when it holds a
// comma, a quote or a line break.
std::string csv_field(const std::string& text);

}  // namespace mic::app
