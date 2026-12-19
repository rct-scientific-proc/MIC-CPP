// The detection cascade end to end, through the command line in-process:
// what mic detect-train refuses, then the kit's learn project through
// detect-train, detect-mine, train and detect - that each leaves what it
// says, that the detector learns the objects, that the mined dataset is one
// mic reads, and that the classifier removes most of the detector's false
// alarms while keeping most of what it finds.
//
//   mic_cascade_cli_test <fixtures>
//
// The fixtures are mic_make_fixtures' (group "cascade"; the answers in
// cascade/cascade_cases.json). Everything written goes to
// <fixtures>/cascade_cli_scratch, removed at the start and, when every check
// passed, at the end. About 15 s on four CPU threads: a tiny network, 60
// epochs of 128-pixel tiles, then 20 of a classifier on 32-pixel chips.
//
// The bounds are loose on purpose. A network this small, trained this
// briefly, comes out differently on another platform's arithmetic as it
// does for another seed. Over seeds 0 to 6 on Windows the detector's
// validation AP was 0.91 to 1.0; at the floor, on the test images, it found
// 16 to 18 of the 18 objects with 4 to 15 false alarms an image, and the
// cascade kept all but at most 2 of those finds and at most a third of the
// false alarms. Objects of 8 m (a Gaussian of radius 1, not a single cell)
// and 60 epochs rather than 40 are what make it that steady: at 6 m and 40
// epochs the validation AP ranged from 0.09 to 1.0.
#include "cascade/detector_file.h"
#include "cli_support.h"
#include "h5/h5.h"

#include <ATen/Parallel.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <iostream>
#include <optional>
#include <regex>
#include <set>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace h5 = mic::h5;
namespace cascade = mic::cascade;
using Json = nlohmann::json;
using mic::test::contains;
using mic::test::expect_refusal;
using mic::test::fail;
using mic::test::read_text;
using mic::test::Run;
using mic::test::run_mic;
using mic::test::trimmed;
using mic::util::to_utf8;

// Fails the check, and says so, unless the run ended with exit code 0.
bool ran(const std::string& label, const Run& done) {
  if (done.code == 0) {
    return true;
  }
  const std::string out = trimmed(done.out);
  fail(std::format("{}: exit {}: {} {}", label, done.code, trimmed(done.err),
                   out.substr(out.size() > 400 ? out.size() - 400 : 0)));
  return false;
}

void expect(bool condition, const std::string& what) {
  if (!condition) {
    fail(what);
  }
}

template <class T>
std::vector<T> read_array(const h5::File& file, const std::string& name, hid_t type) {
  const h5::Dataset dataset = h5::open_dataset(file.get(), name);
  std::vector<T> out(static_cast<std::size_t>(h5::describe(dataset).element_count()));
  if (!out.empty()) {
    h5::read_all(dataset, type, out.data());
  }
  return out;
}

const std::vector<std::string> kCpu{"--device", "cpu", "--no-progress"};

std::vector<std::string> args(std::vector<std::string> first,
                              const std::vector<std::string>& more = kCpu) {
  return mic::test::with(std::move(first), more);
}

// ---- refusals and dry runs -----------------------------------------------------------

void check_refusals(const fs::path& fixtures, const Json& cases) {
  const std::string learn = to_utf8(fixtures / "cascade/learn/learn.geolabel");
  const std::vector<std::string> ground{"--metres", "12", "--pixels", "24", "--dry-run",
                                        "--no-progress"};
  for (const Json& refusal : cases.at("refusals")) {
    const std::string file = to_utf8(fixtures / refusal.at("file").get<std::string>());
    expect_refusal(refusal.at("why").get<std::string>(),
                   run_mic(args({"detect-train", file}, ground)),
                   refusal.at("names").get<std::string>());
  }
  for (const Json& value : cases.at("invalid_splits")) {
    const std::string split = value.get<std::string>();
    expect_refusal("--split " + split,
                   run_mic(args({"detect-train", learn, "--split=" + split}, ground)),
                   "--split");
  }
  expect_refusal("--tile 100", run_mic(args({"detect-train", learn, "--tile", "100"}, ground)),
                 "--tile must be a multiple of 32");

  // The edge project: its images found where the cases say, through --images;
  // without --gsd refused, with it each image at the size the cases give.
  const Json& edge = cases.at("projects").at("edge");
  std::vector<std::string> edge_args{"detect-train",
                                     to_utf8(fixtures / edge.at("file").get<std::string>())};
  for (const Json& dir : edge.at("images_folders")) {
    edge_args.push_back("--images");
    edge_args.push_back(to_utf8(fixtures / dir.get<std::string>()));
  }
  expect_refusal("the edge project without --gsd", run_mic(args(edge_args, ground)), "--gsd");
  const Run dry = run_mic(args(
      args(edge_args, {"--gsd", std::format("{}", edge.at("gsd").get<double>())}), ground));
  if (ran("the edge project's dry run", dry)) {
    expect(contains(dry.out, "dry run: stopping before training"),
           "the edge project's dry run: no closing line");
    for (const Json& image : edge.at("images")) {
      const Json& size = image.at("resampled").at(0);
      const std::string line = std::format(
          "{}  {} x {} -> {} x {}, {} labels", image.at("path").get<std::string>(),
          image.at("width").get<std::int64_t>(), image.at("height").get<std::int64_t>(),
          size.at("width").get<std::int64_t>(), size.at("height").get<std::int64_t>(),
          image.at("labels").size());
      expect(contains(dry.out, line),
             std::format("the edge project's dry run does not report '{}'", line));
    }
  }
}

// ---- the pipeline ------------------------------------------------------------------

struct DetectNumbers {
  std::int64_t found = 0;
  std::int64_t objects = 0;
  double false_alarms = 0.0;
};

// "  detector: 17 of 18 objects found (0.9444), 8.50 false alarms an image"
std::optional<DetectNumbers> numbers(const std::string& out, const std::string& who) {
  const std::regex line(who + R"(:\s+(\d+) of (\d+) objects found .*, ([0-9.]+) false alarms)");
  std::smatch m;
  if (!std::regex_search(out, m, line)) {
    return std::nullopt;
  }
  return DetectNumbers{std::stoll(m[1].str()), std::stoll(m[2].str()), std::stod(m[3].str())};
}

bool rounded(double value, double places) {
  const double scaled = value * places;
  return std::abs(scaled - std::round(scaled)) < 1e-6;
}

void check_pipeline(const fs::path& fixtures, const Json& cases, const fs::path& scratch) {
  const Json& learn = cases.at("projects").at("learn");
  const std::string project = to_utf8(fixtures / learn.at("file").get<std::string>());
  const fs::path detector_dir = scratch / "detector";
  const std::string detector = to_utf8(detector_dir / "detector.h5");
  using Clock = std::chrono::steady_clock;
  const auto seconds = [](Clock::time_point since) {
    return std::chrono::duration<double>(Clock::now() - since).count();
  };

  // ---- detect-train
  auto start = Clock::now();
  const Run trained = run_mic(args({"detect-train", project, "--metres", "12", "--pixels", "24",
                                    "--object-metres", "8", "--tile", "128", "--arch", "tiny",
                                    "--no-pretrained", "--epochs", "60", "--batch-size", "4",
                                    "--lr", "2e-3",
                                    "--out-dir", to_utf8(detector_dir)}));
  std::cout << std::format("detect-train: {:.1f} s\n", seconds(start));
  if (!ran("detect-train", trained)) {
    return;
  }
  for (const char* name : {"detector.h5", "detector_last.h5", "metrics.csv", "splits.json",
                           "config.json"}) {
    expect(fs::exists(detector_dir / name), std::format("detect-train left no {}", name));
  }
  expect(mic::test::split_lines(read_text(detector_dir / "metrics.csv")).size() == 61,
         "metrics.csv: a header and 60 epochs");
  // The splits: each image's, as the cases have them for 70,15,15 and seed 0.
  const Json splits = Json::parse(read_text(detector_dir / "splits.json"));
  std::vector<std::string> want_splits;
  for (const Json& s : learn.at("splits")) {
    if (s.at("seed").get<std::int64_t>() == 0 &&
        s.at("split").get<std::vector<double>>() == std::vector<double>{70, 15, 15}) {
      want_splits = s.at("expected").get<std::vector<std::string>>();
    }
  }
  const Json& listed = splits.at("images");
  expect(listed.size() == learn.at("images").size() && listed.size() == want_splits.size(),
         "splits.json: every image");
  std::vector<std::string> test_images;  // the test split's paths
  for (std::size_t i = 0; i < listed.size() && i < want_splits.size(); ++i) {
    expect(listed[i].at("path") == learn.at("images").at(i).at("path") &&
               listed[i].at("split").get<std::string>() == want_splits[i],
           std::format("splits.json: image {} {} in {}, expected {}", i,
                       listed[i].at("path").dump(), listed[i].at("split").dump(),
                       want_splits[i]));
    if (want_splits[i] == "test") {
      test_images.push_back(listed[i].at("path").get<std::string>());
    }
  }
  const cascade::DetectorFile file = cascade::load_detector(detector, false);
  const cascade::DetectorMeta& meta = file.meta;
  expect(meta.classes == learn.at("classes").get<std::vector<std::string>>() &&
             meta.bands == 3 && meta.metres == 12.0 && meta.pixels == 24 &&
             meta.object_metres == 8.0 && meta.match_metres == 4.0 &&
             meta.suppress_metres == 8.0 && meta.splits.size() == listed.size(),
         "the detector's file: what it was trained for");
  expect(meta.epoch >= 1 && meta.epoch <= 60 &&
             (meta.target_met || meta.threshold == meta.floor),
         std::format("the detector's file: epoch {}, threshold {} (target met: {})", meta.epoch,
                     meta.threshold, meta.target_met));
  // What it learnt: 18 objects on the validation images, 9 each.
  std::cout << std::format("  best epoch {}: recall {:.3f} at the floor, AP {:.3f}, {:.1f} "
                           "false alarms an image\n",
                           meta.epoch, meta.val.recall, meta.val.average_precision,
                           meta.val.false_alarms);
  expect(meta.val.objects == 18 && meta.val.recall >= 0.8 &&
             meta.val.average_precision >= 0.5,
         std::format("the detector learnt too little: recall {} at the floor, AP {}",
                     meta.val.recall, meta.val.average_precision));
  // Not a classifier, nor a dataset.
  expect_refusal("ckptinfo on a detector", run_mic({"ckptinfo", detector}), "is a detector");
  expect_refusal("train on a detector",
                 run_mic(args({"train", detector, "--arch", "tiny", "--no-pretrained",
                               "--out-dir", to_utf8(scratch / "never")})),
                 "detector.h5");
  expect(!fs::exists(scratch / "never"), "train on a detector left a run directory");

  // ---- detect-mine
  const std::string chips = to_utf8(scratch / "chips.h5");
  start = Clock::now();
  const Run mined =
      run_mic(args({"detect-mine", project, "--detector", detector, "--out", chips}));
  std::cout << std::format("detect-mine: {:.1f} s\n", seconds(start));
  if (!ran("detect-mine", mined)) {
    return;
  }
  expect(!fs::exists(chips + ".tmp"), "detect-mine left its temporary file");
  ran("validate the mined dataset", run_mic({"validate", chips}));
  {
    h5::quiet_errors();
    const h5::File h5 = h5::open_file(chips);
    const auto classes = h5::read_strings(h5::open_dataset(h5.get(), "classes"));
    std::vector<std::string> want_classes = meta.classes;
    want_classes.emplace_back("hard_negative");
    expect(classes == want_classes, "the mined dataset's classes");
    const auto labels = read_array<std::uint16_t>(h5, "labels", H5T_NATIVE_UINT16);
    const auto kind = read_array<std::uint8_t>(h5, "kind", H5T_NATIVE_UINT8);
    const auto split = read_array<std::uint8_t>(h5, "split", H5T_NATIVE_UINT8);
    const auto source = read_array<std::int32_t>(h5, "source_index", H5T_NATIVE_INT32);
    const auto score = read_array<float>(h5, "detector_score", H5T_NATIVE_FLOAT);
    const h5::DatasetInfo images = h5::describe(h5::open_dataset(h5.get(), "images"));
    const std::size_t rows = labels.size();
    expect(rows > 0 && kind.size() == rows && split.size() == rows && source.size() == rows &&
               score.size() == rows && images.shape.size() == 4 && images.shape[0] == rows &&
               images.shape[1] == 24 && images.shape[2] == 24 && images.shape[3] == 3,
           "the mined dataset's arrays");
    std::array<std::int64_t, 3> kinds{};
    bool consistent = true;
    for (std::size_t r = 0; r < std::min({rows, kind.size(), split.size(), source.size(),
                                          score.size()});
         ++r) {
      if (kind[r] > 2 || source[r] < 0 || static_cast<std::size_t>(source[r]) >= listed.size()) {
        consistent = false;
        break;
      }
      kinds[kind[r]] += 1;
      const bool mistake = kind[r] == 1;
      consistent = consistent && (labels[r] == 3) == mistake &&
                   (std::isnan(score[r]) == (kind[r] == 2)) &&
                   split[r] == (want_splits[static_cast<std::size_t>(source[r])] == "train"
                                    ? 0
                                    : want_splits[static_cast<std::size_t>(source[r])] ==
                                              "validate"
                                          ? 1
                                          : 2);
    }
    expect(consistent, "the mined rows: label, score and split each as their kind says");
    // Every labelled object once, found or missed; and some ground.
    expect(kinds[0] + kinds[2] == learn.at("objects").get<std::int64_t>() && kinds[1] > 0,
           std::format("the mined rows: {} found, {} hard negatives, {} missed; {} objects",
                       kinds[0], kinds[1], kinds[2], learn.at("objects").get<std::int64_t>()));
    expect(contains(mined.out, std::format("({} rows of 24 x 24 x 3)", rows)),
           "detect-mine does not report its rows");
  }

  // ---- train the classifier on the mined chips
  const fs::path classifier = scratch / "classifier";
  start = Clock::now();
  const Run classified = run_mic(args(
      {"train", chips, "--arch", "tiny", "--no-pretrained", "--input-size", "32", "--epochs",
       "20", "--patience", "20", "--lr", "3e-3", "--batch-size", "32", "--augment", "hflip",
       "--augment", "vflip", "--augment", "rot90", "--out-dir", to_utf8(classifier)}));
  std::cout << std::format("train: {:.1f} s\n", seconds(start));
  if (!ran("train on the mined chips", classified)) {
    return;
  }
  const Json result = Json::parse(read_text(classifier / "result.json"));
  expect(result.at("recall").get<double>() >= 0.9,
         std::format("the classifier: recall {} on validation", result.at("recall").dump()));
  std::string checkpoint;
  for (const fs::directory_entry& entry : fs::directory_iterator(classifier)) {
    if (entry.path().filename().string().starts_with("best_")) {
      checkpoint = to_utf8(entry.path());
    }
  }
  expect_refusal("detect-mine with a classifier",
                 run_mic(args({"detect-mine", project, "--detector", checkpoint, "--out",
                               to_utf8(scratch / "never.h5")})),
                 "not a detector");
  expect_refusal("detect with a detector for the classifier",
                 run_mic(args({"detect", "--detector", detector, "--classifier", detector,
                               "--project", project, "--out", to_utf8(scratch / "never.json")})),
                 "is a detector");

  // ---- detect on the test images, scored against their labels: at the
  // detector's own threshold, then at the floor, where it proposes far more
  // that is not an object and the classifier has the most to remove.
  const auto run_detect = [&](const std::string& label, const fs::path& out,
                              const std::vector<std::string>& more)
      -> std::optional<std::pair<DetectNumbers, DetectNumbers>> {
    const auto began = Clock::now();
    const Run done = run_mic(args(args({"detect", "--detector", detector, "--classifier",
                                        to_utf8(classifier), "--project", project, "--split",
                                        "test", "--out", to_utf8(out)},
                                       more)));
    if (!ran(label, done)) {
      return std::nullopt;
    }
    const auto alone = numbers(done.out, "detector");
    const auto both = numbers(done.out, "cascade");
    if (!alone || !both) {
      fail(label + ": no numbers for the detector and the cascade: " + trimmed(done.out));
      return std::nullopt;
    }
    std::cout << std::format("{}: {:.1f} s\n"
                             "  detector alone: {} of {} found, {:.2f} false alarms an image\n"
                             "  cascade:        {} of {} found, {:.2f} false alarms an image\n",
                             label, seconds(began), alone->found, alone->objects,
                             alone->false_alarms, both->found, both->objects,
                             both->false_alarms);
    expect(both->objects == 18 && alone->objects == 18, label + ": the test images' 18 objects");
    return std::pair{*alone, *both};
  };
  const fs::path detections = scratch / "detections.json";
  const auto own = run_detect("detect", detections, {});
  const auto floor = run_detect("detect at the floor", scratch / "floor.json",
                                {"--threshold", "0.05"});
  if (!own || !floor) {
    return;
  }
  const DetectNumbers* both = &own->second;
  expect(own->second.false_alarms <= own->first.false_alarms,
         "detect: the cascade has more false alarms than its detector");
  const auto& [alone_low, both_low] = *floor;
  expect(alone_low.found >= 14,
         std::format("detect at the floor: the detector finds {} of 18", alone_low.found));
  expect(both_low.found >= alone_low.found - 3,
         std::format("detect at the floor: the classifier rejects {} of the {} objects the "
                     "detector found",
                     alone_low.found - both_low.found, alone_low.found));
  expect(alone_low.false_alarms >= 1.0 && both_low.false_alarms <= 0.5 * alone_low.false_alarms,
         std::format("detect at the floor: the classifier keeps {:.2f} of the detector's {:.2f} "
                     "false alarms an image",
                     both_low.false_alarms, alone_low.false_alarms));

  const Json written = Json::parse(read_text(detections));
  expect(written.at("detector").at("classes") == learn.at("classes") &&
             written.at("detector").at("metres") == 12.0 &&
             written.at("detector").at("pixels") == 24,
         "detections.json: the detector");
  const std::set<std::string> tests(test_images.begin(), test_images.end());
  std::int64_t chips_written = 0;
  for (const Json& chip : written.at("chips")) {
    const double x = chip.at("x").get<double>();
    const double y = chip.at("y").get<double>();
    const bool fine =
        tests.contains(chip.at("image").get<std::string>()) && chip.at("accepted").get<bool>() &&
        x >= 0.0 && y >= 0.0 && x <= chip.at("image_width").get<double>() &&
        y <= chip.at("image_height").get<double>() && rounded(x, 100.0) && rounded(y, 100.0) &&
        rounded(chip.at("score").get<double>(), 1e4) &&
        rounded(chip.at("class_score").get<double>(), 1e4) &&
        rounded(chip.at("size_px").get<double>(), 10.0) &&
        std::find(meta.classes.begin(), meta.classes.end(),
                  chip.at("class").get<std::string>()) != meta.classes.end();
    expect(fine, "detections.json: a chip " + chip.dump());
    chips_written += 1;
  }
  expect(chips_written ==
             both->found + static_cast<std::int64_t>(std::llround(
                               both->false_alarms * static_cast<double>(tests.size()))),
         std::format("detections.json: {} chips, not the cascade's finds and false alarms",
                     chips_written));

  // ---- detect on image files, every proposal down to the floor, the rejected ones kept
  std::vector<std::string> files{"detect"};
  for (const std::string& path : test_images) {
    files.push_back(path);
  }
  const fs::path all = scratch / "all.json";
  const Run kept = run_mic(args(
      args(files, {"--detector", detector, "--classifier", checkpoint, "--gsd", "0.5",
                   "--threshold", "0.05", "--keep-rejected", "--out", to_utf8(all)})));
  if (ran("detect on image files with --keep-rejected", kept)) {
    const Json everything = Json::parse(read_text(all));
    std::int64_t rejected = 0;
    for (const Json& chip : everything.at("chips")) {
      rejected += chip.at("accepted").get<bool>() ? 0 : 1;
      expect(tests.contains(chip.at("image").get<std::string>()),
             "detect on image files: a chip of another image " + chip.dump());
    }
    expect(rejected > 0, "detect --keep-rejected: no rejected proposal written");
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: mic_cascade_cli_test <fixtures directory>\n";
    return 2;
  }
  // As mic_train_test: a tiny network shares its arithmetic badly among many
  // threads. Four, unless the person running the test sets OMP_NUM_THREADS.
  if (std::getenv("OMP_NUM_THREADS") == nullptr) {
    at::set_num_threads(4);
  }
  try {
    const fs::path fixtures = fs::absolute(mic::util::to_path(argv[1]));
    const fs::path scratch = fixtures / "cascade_cli_scratch";
    std::error_code ignored;
    fs::remove_all(scratch, ignored);
    fs::create_directories(scratch);
    const Json cases = Json::parse(read_text(fixtures / "cascade/cascade_cases.json"));

    check_refusals(fixtures, cases);
    check_pipeline(fixtures, cases, scratch);

    if (mic::test::problems.empty()) {
      fs::remove_all(scratch, ignored);
    }
  } catch (const std::exception& error) {
    std::cout << "FAIL stopped by: " << error.what() << '\n';
    return 1;
  }
  for (const std::string& problem : mic::test::problems) {
    std::cout << "FAIL " << problem << '\n';
  }
  std::cout << (mic::test::problems.empty() ? "cascade end to end: ok\n"
                                            : std::format("{} problems\n",
                                                          mic::test::problems.size()));
  return mic::test::problems.empty() ? 0 : 1;
}
