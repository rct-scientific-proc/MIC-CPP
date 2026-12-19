#include "apps/mic/shared.h"

#include "util/path.h"
#include "util/text.h"

#include <chrono>
#include <format>
#include <fstream>
#include <optional>
#include <stdexcept>

namespace mic::app {

TrainedCheckpoint load_trained_checkpoint(const std::string& argument) {
  const std::optional<std::string> found = ckpt::find_checkpoint(argument, "best");
  if (!found) {
    const std::string hint = ckpt::conversion_hint(argument, "best");
    throw std::runtime_error(
        std::format("no checkpoint found at {}{}", argument,
                    hint.empty() ? ""
                                 : ": it holds PyTorch checkpoints. Convert one with: " + hint));
  }
  TrainedCheckpoint loaded{*found, ckpt::load(*found)};
  if (loaded.checkpoint.kind != ckpt::Kind::checkpoint) {
    throw std::runtime_error(std::format(
        "{} is a weights file to start training from, not a trained checkpoint", *found));
  }
  return loaded;
}

void write_text(const std::filesystem::path& path, const std::string& text) {
  std::ofstream out(path);
  out << text;
  out.close();
  if (!out) {
    throw std::runtime_error(std::format("cannot write {}", util::to_utf8(path)));
  }
}

std::string utc_stamp() {
  const auto now = std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now());
  return std::format("{:%Y%m%dT%H%M%S}Z", now);
}

std::string csv_field(const std::string& text) { return util::csv_field(text); }

}  // namespace mic::app
