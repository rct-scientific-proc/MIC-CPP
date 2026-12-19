// The line on stderr that shows how far a cascade command has got, rewritten
// in place and wiped before anything else is printed.
#pragma once

#include "util/text.h"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <string>

namespace mic::cascade {

class ProgressLine {
 public:
  explicit ProgressLine(bool enabled) : enabled_(enabled) {}
  ProgressLine(const ProgressLine&) = delete;
  ProgressLine& operator=(const ProgressLine&) = delete;
  ~ProgressLine() { clear(); }

  void show(const std::string& text) {
    if (enabled_) {
      width_ = std::max(width_, text.size());
      std::cerr << '\r' << util::pad_right(text, width_) << std::flush;
    }
  }

  // Wipes the line, so that what is printed next starts on a clean one.
  void clear() {
    if (enabled_ && width_ > 0) {
      std::cerr << '\r' << std::string(width_, ' ') << '\r' << std::flush;
      width_ = 0;
    }
  }

 private:
  bool enabled_;
  std::size_t width_ = 0;
};

}  // namespace mic::cascade
