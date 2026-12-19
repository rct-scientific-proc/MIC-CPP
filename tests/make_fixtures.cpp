// mic_make_fixtures - writes every file the tests read, and what each test
// must find in it. ctest runs it before the tests (the fixture "test_data");
// it can also be run by hand:
//
//   mic_make_fixtures DIR                  every group, unless DIR already
//                                          holds what this build of the
//                                          program writes
//   mic_make_fixtures DIR --force          every group, whatever DIR holds
//   mic_make_fixtures DIR GROUP...         those groups only
//
// No Python, and no answer computed by the code under test: see tests/kit.
// The one group that runs mic is "models": its networks are trained by `mic
// train` (a few seconds each), and what the tests check them against - the
// self-test logits, the probabilities of chosen rows - is the kit's own
// arithmetic. A full run takes 20 s on Linux and 40 s on Windows, nearly all
// of it that training.
#include "kit/kit.h"
#include "kit/model_cases.h"
#include "kit/model_data.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <format>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using mic::kit::Json;

struct Group {
  const char* name;
  std::function<std::string(const fs::path&)> write;
};

const std::vector<Group>& groups() {
  static const std::vector<Group> all = {
      {"datasets", [](const fs::path& out) { return mic::kit::write_dataset_fixtures(out, 0); }},
      {"metrics", [](const fs::path& out) { return mic::kit::write_metric_fixtures(out, 0); }},
      {"detect", [](const fs::path& out) { return mic::kit::write_detect_fixtures(out, 0); }},
      {"images", [](const fs::path& out) { return mic::kit::write_image_fixtures(out, 0); }},
      {"train", [](const fs::path& out) { return mic::kit::write_train_fixtures(out, 3); }},
      {"torch", [](const fs::path& out) { return mic::kit::write_torch_fixtures(out, 5); }},
      {"models", [](const fs::path& out) { return mic::kit::write_model_fixtures(out, 0); }},
      {"preprocess",
       [](const fs::path& out) { return mic::kit::write_preprocess_fixtures(out, 0); }},
      {"cascade", [](const fs::path& out) { return mic::kit::write_cascade_fixtures(out, 0); }},
  };
  return all;
}

// What identifies this build of the program: a different one may write
// different files.
std::string build_stamp(const char* argv0) {
  std::error_code error;
  const fs::path self = fs::absolute(mic::kit::from_utf8(argv0), error);
  const auto size = fs::file_size(self, error);
  if (error) {
    return {};
  }
  const auto time = fs::last_write_time(self, error);
  if (error) {
    return {};
  }
  return std::format("{} {}", size, time.time_since_epoch().count());
}

int usage() {
  std::cerr << "usage: mic_make_fixtures DIR [--force] [GROUP...]\ngroups:";
  for (const Group& group : groups()) {
    std::cerr << ' ' << group.name;
  }
  std::cerr << '\n';
  return 2;
}

int run(int argc, char** argv) {
  if (argc < 2) {
    return usage();
  }
  const fs::path out = mic::kit::from_utf8(argv[1]);
  bool force = false;
  std::vector<std::string> wanted;
  for (int i = 2; i < argc; ++i) {
    const std::string argument = argv[i];
    if (argument == "--force") {
      force = true;
    } else {
      wanted.push_back(argument);
    }
  }
  for (const std::string& name : wanted) {
    bool known = false;
    for (const Group& group : groups()) {
      known = known || name == group.name;
    }
    if (!known) {
      std::cerr << "no group named " << name << '\n';
      return usage();
    }
  }

  fs::create_directories(out);
  // The directory is the program's: a full run empties it first, so that no
  // file a test reads can be left over from an older set. A directory that
  // holds files without the mark is refused rather than emptied.
  const fs::path mark = out / "MIC_TEST_FIXTURES";
  const fs::path stamp_file = out / "fixtures.stamp";
  const std::string stamp = build_stamp(argv[0]);
  if (!fs::exists(mark) && !fs::is_empty(out)) {
    std::cerr << mic::kit::to_utf8(out)
              << " holds files mic_make_fixtures did not write: give it a new or empty "
                 "directory\n";
    return 1;
  }
  if (wanted.empty() && !force && !stamp.empty() && fs::exists(stamp_file)) {
    const auto bytes = mic::kit::read_bytes(stamp_file);
    if (std::string(bytes.begin(), bytes.end()) == stamp) {
      std::cout << "the fixtures in " << mic::kit::to_utf8(out)
                << " are this program's: nothing to write (--force writes them again)\n";
      return 0;
    }
  }
  if (wanted.empty()) {
    for (const fs::directory_entry& entry : fs::directory_iterator(out)) {
      fs::remove_all(entry.path());
    }
  } else {
    std::error_code ignored;
    fs::remove(stamp_file, ignored);
  }
  mic::kit::write_text(mark, "Written by mic_make_fixtures, which empties this directory "
                             "whenever it writes every group.\n");

  const auto started = std::chrono::steady_clock::now();
  for (const Group& group : groups()) {
    if (!wanted.empty() && std::find(wanted.begin(), wanted.end(), group.name) == wanted.end()) {
      continue;
    }
    const auto begun = std::chrono::steady_clock::now();
    const std::string summary = group.write(out);
    const std::chrono::duration<double> took = std::chrono::steady_clock::now() - begun;
    std::cout << std::format("{:<10} {} ({:.1f} s)\n", group.name, summary, took.count());
  }
  if (wanted.empty()) {
    mic::kit::write_text(stamp_file, stamp);
  }
  const std::chrono::duration<double> took = std::chrono::steady_clock::now() - started;
  std::cout << std::format("fixtures written to {} in {:.1f} s\n", mic::kit::to_utf8(out),
                           took.count());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "mic_make_fixtures: " << error.what() << '\n';
    return 1;
  }
}
