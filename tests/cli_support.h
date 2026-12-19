// What the test programs that drive the mic command line share: running it
// in-process, and reading what it printed.
#pragma once

#include "apps/mic/cli.h"
#include "util/path.h"

#include <cctype>
#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mic::test {

namespace fs = std::filesystem;

// What went wrong so far; a test program prints the list and fails on it.
inline std::vector<std::string> problems;

inline void fail(std::string problem) { problems.push_back(std::move(problem)); }

// ---- running mic ---------------------------------------------------------------

struct Run {
  int code = 0;
  std::string out;
  std::string err;
};

// Points a stream at a buffer for as long as it lives.
class Capture {
 public:
  Capture(std::ostream& stream, std::streambuf* buffer)
      : stream_(stream), previous_(stream.rdbuf(buffer)) {}
  ~Capture() { stream_.rdbuf(previous_); }
  Capture(const Capture&) = delete;
  Capture& operator=(const Capture&) = delete;

 private:
  std::ostream& stream_;
  std::streambuf* previous_;
};

inline Run run_mic(const std::vector<std::string>& arguments) {
  std::ostringstream out;
  std::ostringstream err;
  Run result;
  {
    const Capture capture_out(std::cout, out.rdbuf());
    const Capture capture_err(std::cerr, err.rdbuf());
    result.code = mic::app::run_cli(arguments);
  }
  result.out = out.str();
  result.err = err.str();
  return result;
}

inline std::vector<std::string> with(std::vector<std::string> arguments,
                              const std::vector<std::string>& more) {
  arguments.insert(arguments.end(), more.begin(), more.end());
  return arguments;
}

// ---- text ----------------------------------------------------------------------

inline bool contains(std::string_view text, std::string_view part) {
  return text.find(part) != std::string_view::npos;
}

inline std::string trimmed(std::string_view text) {
  const auto blank = [](char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; };
  while (!text.empty() && blank(text.front())) {
    text.remove_prefix(1);
  }
  while (!text.empty() && blank(text.back())) {
    text.remove_suffix(1);
  }
  return std::string(text);
}

// Lines without their endings; a final newline starts no empty last line.
inline std::vector<std::string> split_lines(std::string_view text) {
  std::vector<std::string> lines;
  std::size_t start = 0;
  while (start < text.size()) {
    std::size_t end = text.find('\n', start);
    if (end == std::string_view::npos) {
      end = text.size();
    }
    std::string_view line = text.substr(start, end - start);
    if (!line.empty() && line.back() == '\r') {
      line.remove_suffix(1);
    }
    lines.emplace_back(line);
    start = end + 1;
  }
  return lines;
}

inline std::string join(const std::vector<std::string>& parts, std::string_view separator) {
  std::string out;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    out += i == 0 ? "" : separator;
    out += parts[i];
  }
  return out;
}

inline std::string read_text(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error(std::format("cannot read {}", mic::util::to_utf8(path)));
  }
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// What a refusal must look like: exit code 1 and "mic: error: ...<message>...".
inline void expect_refusal(const std::string& label, const Run& done,
                           const std::string& message) {
  if (done.code != 1) {
    const std::string out = trimmed(done.out);
    fail(std::format("{}: exit {}, expected 1 ({})", label, done.code,
                     out.substr(out.size() > 200 ? out.size() - 200 : 0)));
  } else if (!contains(done.err, message)) {
    fail(std::format("{}: error '{}' does not contain '{}'", label, trimmed(done.err),
                     message));
  } else if (!done.err.starts_with("mic: error: ")) {
    fail(std::format("{}: error is not prefixed 'mic: error: ': '{}'", label,
                     trimmed(done.err)));
  }
}

}  // namespace mic::test
