// A folder made ahead of long work.
//
// A command that writes its results at the end finds out only then that the
// folder for them cannot be made - after the work. Making the folder first
// finds it out before; taking it away again when the work fails keeps the
// rule that a run which fails leaves nothing behind.
#pragma once

#include "util/path.h"

#include <filesystem>
#include <format>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace mic::util {

class MadeDirectories {
 public:
  // Makes `directory` and every level above it that is missing; an empty
  // path (a file named without a folder) makes nothing. Throws
  // std::runtime_error naming the folder when it cannot be made.
  explicit MadeDirectories(const std::filesystem::path& directory) {
    namespace fs = std::filesystem;
    if (directory.empty()) {
      return;
    }
    std::error_code error;
    // The levels that are not there yet, the deepest first.
    for (fs::path at = fs::absolute(directory, error).lexically_normal();
         !error && !at.empty() && !fs::exists(at, error);) {
      made_.push_back(at);
      const fs::path up = at.parent_path();
      if (up == at) {
        break;
      }
      at = up;
    }
    error.clear();
    fs::create_directories(directory, error);
    if (error || !fs::is_directory(directory, error)) {
      const std::string why = error ? error.message() : std::string("a file is in the way");
      remove_made();
      throw std::runtime_error(
          std::format("cannot make the folder {}: {}", to_utf8(directory), why));
    }
  }

  MadeDirectories(const MadeDirectories&) = delete;
  MadeDirectories& operator=(const MadeDirectories&) = delete;

  ~MadeDirectories() { remove_made(); }

  // The work is done: the folders stay.
  void keep() noexcept { made_.clear(); }

 private:
  // Only the levels this object made, and only while they are empty.
  void remove_made() noexcept {
    std::error_code ignored;
    for (const std::filesystem::path& level : made_) {
      std::filesystem::remove(level, ignored);
    }
    made_.clear();
  }

  std::vector<std::filesystem::path> made_;
};

}  // namespace mic::util
