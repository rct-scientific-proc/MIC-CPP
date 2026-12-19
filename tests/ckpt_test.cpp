// The checkpoint file: reading what `mic train` wrote, writing it back,
// finding the newest in a run directory, and refusing what is not one.
//
//   mic_ckpt_test <fixtures>
//
// The directory is the one mic_make_fixtures wrote (model_cases.json lists
// the checkpoints). What mic reads from a file is checked against the kit's
// own reading of it (tests/kit/net_file.h). Files this test writes go into
// <fixtures>/ckpt_test_scratch, removed at the end.
#include "ckpt/checkpoint.h"
#include "kit/net_file.h"
#include "util/path.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <regex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace ckpt = mic::ckpt;
using Json = nlohmann::json;
using mic::util::to_utf8;

int failures = 0;
int checks = 0;

void expect(bool condition, const std::string& what) {
  ++checks;
  if (!condition) {
    ++failures;
    std::cout << "FAIL " << what << '\n';
  }
}

// Runs action, which must throw an Error whose message contains `text`.
template <class Error, class Action>
void expect_error(Action&& action, const std::string& text, const std::string& what) {
  try {
    action();
    expect(false, what + ": no error");
  } catch (const Error& error) {
    expect(std::string(error.what()).find(text) != std::string::npos,
           std::format("{}: error '{}' does not mention '{}'", what, error.what(), text));
  } catch (const std::exception& error) {
    expect(false, std::format("{}: another kind of error: {}", what, error.what()));
  }
}

bool same_number(double a, double b) { return a == b || (std::isnan(a) && std::isnan(b)); }

void expect_same(const ckpt::Checkpoint& a, const ckpt::Checkpoint& b, const std::string& what) {
  const ckpt::Meta& x = a.meta;
  const ckpt::Meta& y = b.meta;
  expect(a.kind == b.kind, what + ": kind");
  expect(x.arch == y.arch && x.outputs == y.outputs && x.classes == y.classes &&
             x.in_channels == y.in_channels && x.input_height == y.input_height &&
             x.input_width == y.input_width && x.imagenet_norm == y.imagenet_norm &&
             x.epoch == y.epoch,
         what + ": network and input");
  expect(same_number(x.threshold, y.threshold) && x.threshold_mode == y.threshold_mode &&
             x.class_thresholds == y.class_thresholds &&
             x.fallback_classes == y.fallback_classes &&
             same_number(x.min_threshold, y.min_threshold) && x.recall_agg == y.recall_agg,
         what + ": operating point");
  expect(x.confidence_weighting.has_value() == y.confidence_weighting.has_value() &&
             (!x.confidence_weighting ||
              (x.confidence_weighting->validation == y.confidence_weighting->validation &&
               x.confidence_weighting->min == y.confidence_weighting->min &&
               x.confidence_weighting->curve == y.confidence_weighting->curve)),
         what + ": confidence weighting");
  expect(x.rescue.size() == y.rescue.size(), what + ": rescue entries");
  for (std::size_t i = 0; i < x.rescue.size() && i < y.rescue.size(); ++i) {
    expect(x.rescue[i].class_index == y.rescue[i].class_index &&
               x.rescue[i].alpha == y.rescue[i].alpha && x.rescue[i].repeat == y.rescue[i].repeat,
           what + ": rescue entry");
  }
  expect(Json::parse(x.extra) == Json::parse(y.extra), what + ": other keys");

  expect(a.model.size() == b.model.size(), what + ": number of tensors");
  for (std::size_t i = 0; i < a.model.size() && i < b.model.size(); ++i) {
    expect(a.model[i].name == b.model[i].name && a.model[i].shape == b.model[i].shape &&
               a.model[i].type == b.model[i].type && a.model[i].data == b.model[i].data,
           what + ": tensor " + a.model[i].name);
  }
  expect(a.selftest.has_value() == b.selftest.has_value(), what + ": self-test present");
  if (a.selftest && b.selftest) {
    expect(a.selftest->input_shape == b.selftest->input_shape &&
               a.selftest->input == b.selftest->input &&
               a.selftest->logits_shape == b.selftest->logits_shape &&
               a.selftest->logits == b.selftest->logits,
           what + ": self-test");
  }
}

void touch(const fs::path& path, const std::string& content = "x") {
  std::ofstream(path, std::ios::binary) << content;
}

void run(const fs::path& fixtures) {
  Json listing;
  std::ifstream(fixtures / "model_cases.json") >> listing;
  const fs::path scratch = fixtures / "ckpt_test_scratch";
  fs::remove_all(scratch);
  fs::create_directories(scratch);

  // ---- every model case: read, write, read again ----------------------------------
  // The checkpoints were trained by `mic train`; what mic's reader makes of
  // each is checked against model_cases.json and against the kit's own read
  // of the file (tests/kit/net_file.h: plain HDF5 calls, none of mic's).
  for (const Json& entry : listing["cases"]) {
    const std::string name = entry["name"].get<std::string>();
    const fs::path file = fixtures / mic::util::to_path(entry["checkpoint"].get<std::string>());
    const std::string path = to_utf8(file);
    const ckpt::Checkpoint loaded = ckpt::load(path);
    const ckpt::Meta& meta = loaded.meta;
    const mic::kit::NetFile plain = mic::kit::read_net_file(file);

    expect(loaded.kind == ckpt::Kind::checkpoint && plain.format == "checkpoint", name + ": kind");
    expect(meta.arch == entry["arch"].get<std::string>(), name + ": network");
    expect(meta.classes == entry["classes"].get<std::vector<std::string>>() &&
               meta.outputs == static_cast<std::int64_t>(meta.classes.size()),
           name + ": classes");
    const auto input_size = entry["input_size"].get<std::vector<std::int64_t>>();
    expect(meta.input_height == input_size[0] && meta.input_width == input_size[1] &&
               meta.imagenet_norm == entry["imagenet_norm"].get<bool>(),
           name + ": model input");
    expect(meta.epoch == entry["epoch"].get<int>(), name + ": epoch");
    expect(meta.per_class() == entry["per_class"].get<bool>(), name + ": threshold mode");
    expect(meta.per_class() ? meta.class_thresholds.size() == meta.classes.size() - 1
                            : meta.class_thresholds.empty(),
           name + ": per-class thresholds");
    expect(meta.threshold == plain.meta["threshold"].get<double>() &&
               meta.min_threshold == plain.meta["min_threshold"].get<double>() &&
               meta.recall_agg == plain.meta["recall_agg"].get<std::string>(),
           name + ": operating point");
    expect(meta.confidence_weighting.has_value() == entry["rated"].get<bool>() &&
               (!meta.confidence_weighting ||
                meta.confidence_weighting->validation == entry["weighted"].get<bool>()),
           name + ": confidence weighting");
    const Json& rescue = entry["rescue"];
    bool rescue_same = meta.rescue.size() == rescue.size();
    for (std::size_t i = 0; rescue_same && i < rescue.size(); ++i) {
      rescue_same = meta.rescue[i].class_index == rescue[i]["class"].get<int>() &&
                    meta.rescue[i].alpha == rescue[i]["alpha"].get<double>() &&
                    meta.rescue[i].repeat == rescue[i]["repeat"].get<int>();
    }
    expect(rescue_same, name + ": rescue");
    // the keys /meta has beyond the ones above are kept as they are
    const Json extra = Json::parse(meta.extra);
    expect(extra.value("written_by", "") == "mic train" && extra.contains("val_metrics") &&
               extra.contains("config") && extra["config"]["arch"] == entry["arch"],
           name + ": what mic train records beside the network");
    Json rest = plain.meta;
    for (const char* key : {"arch", "outputs", "classes", "in_channels", "input_size",
                            "imagenet_norm", "epoch", "threshold", "threshold_mode",
                            "class_thresholds", "fallback_classes", "min_threshold", "recall_agg",
                            "confidence_weighting", "rescue", "hard_negative_index"}) {
      rest.erase(key);
    }
    expect(plain.meta.value("hard_negative_index", -1) == meta.hard_negative_index(),
           name + ": the hard-negative class is the last");
    std::string differing;
    for (const auto& [key, value] : rest.items()) {
      if (!extra.contains(key) || extra[key] != value) {
        differing += " " + key;
      }
    }
    for (const auto& [key, value] : extra.items()) {
      if (!rest.contains(key)) {
        differing += " +" + key;
      }
    }
    expect(differing.empty(), name + ": the other keys are kept; differing:" + differing);

    // every tensor as the file holds it
    bool tensors_same = loaded.model.size() == plain.model.size();
    std::int64_t parameters = 0;
    for (const ckpt::Array& array : loaded.model) {
      const auto found = plain.model.find(array.name);
      if (found == plain.model.end() || found->second.shape != array.shape ||
          found->second.integer != (array.type == ckpt::ElementType::int64)) {
        tensors_same = false;
        continue;
      }
      // learned values only: not BatchNorm's running statistics and step counters
      const bool buffer = array.name.ends_with(".running_mean") ||
                          array.name.ends_with(".running_var") || found->second.integer;
      parameters += buffer ? 0 : array.elements();
      for (std::int64_t i = 0; i < array.elements(); ++i) {
        double value = 0.0;
        if (array.type == ckpt::ElementType::int64) {
          std::int64_t v = 0;
          std::memcpy(&v, array.data.data() + i * 8, 8);
          value = static_cast<double>(v);
        } else {
          float v = 0.0F;
          std::memcpy(&v, array.data.data() + i * 4, 4);
          value = v;
        }
        tensors_same = tensors_same && value == found->second.values[static_cast<std::size_t>(i)];
      }
    }
    expect(tensors_same, name + ": every tensor as the file holds it");
    expect(loaded.parameter_count() == parameters && parameters > 0,
           std::format("{}: {} parameters", name, loaded.parameter_count()));
    expect(loaded.selftest.has_value() && loaded.selftest->input_shape.size() == 4 &&
               loaded.selftest->logits_shape ==
                   std::vector<std::int64_t>{loaded.selftest->input_shape[0], meta.outputs},
           name + ": self-test");

    const ckpt::Checkpoint meta_only = ckpt::load(path, /*with_arrays=*/false);
    expect(meta_only.model.empty() && !meta_only.selftest && meta_only.meta.classes == meta.classes,
           name + ": metadata alone");

    const std::string copy = to_utf8(scratch / (name + std::string(ckpt::kCheckpointSuffix)));
    ckpt::save(loaded, copy);
    expect(!fs::exists(mic::util::to_path(copy + ".tmp")), name + ": no temporary file left");
    expect_same(loaded, ckpt::load(copy), name + " written and read back");
    ckpt::save(loaded, copy);  // over an existing file
    expect_same(loaded, ckpt::load(copy), name + " written over itself");
  }

  // ---- the weights file ---------------------------------------------------------------
  const std::string weights_path = to_utf8(fixtures / listing["weights"].get<std::string>());
  const ckpt::Checkpoint weights = ckpt::load(weights_path);
  expect(weights.kind == ckpt::Kind::weights && weights.meta.arch == "resnet18" &&
             weights.meta.outputs == 1000 && weights.meta.in_channels == 3 &&
             weights.meta.classes.empty(),
         "weights file metadata");
  const mic::kit::NetFile plain_weights = mic::kit::read_net_file(mic::util::to_path(weights_path));
  expect(plain_weights.format == "weights" && weights.model.size() == plain_weights.model.size() &&
             weights.model.size() == 122 && weights.selftest.has_value(),
         std::format("weights file: 122 tensors and a self-test (read {})", weights.model.size()));
  const std::string weights_copy = to_utf8(scratch / "copy.weights.h5");
  ckpt::save(weights, weights_copy);
  expect_same(weights, ckpt::load(weights_copy), "weights written and read back");

  // ---- values JSON cannot hold, names beyond ASCII ---------------------------------------
  ckpt::Checkpoint odd;
  odd.meta.arch = "resnet18";
  odd.meta.classes = {"caf\xC3\xA9", "hard_negative"};
  odd.meta.outputs = 2;
  odd.meta.threshold = std::numeric_limits<double>::quiet_NaN();
  odd.meta.threshold_mode = "per-class";
  odd.meta.class_thresholds = {0.125};
  odd.meta.fallback_classes = {0};
  odd.meta.extra = R"({"note": "kept", "nested": {"a": [1, 2.5, null]}})";
  ckpt::Array scalar;
  scalar.name = "bn1.num_batches_tracked";
  scalar.type = ckpt::ElementType::int64;
  scalar.data.resize(sizeof(std::int64_t));
  const std::int64_t steps = 1234567890123;
  std::memcpy(scalar.data.data(), &steps, sizeof steps);
  ckpt::Array empty;
  empty.name = "empty";
  empty.shape = {0, 3};
  odd.model = {scalar, empty};
  const std::string odd_path = to_utf8(scratch / "odd.ckpt.h5");
  ckpt::save(odd, odd_path);
  expect_same(odd, ckpt::load(odd_path), "a hand-built checkpoint");

  ckpt::Checkpoint broken = odd;
  broken.model[0].data.resize(3);
  expect_error<std::invalid_argument>([&] { ckpt::save(broken, odd_path); }, "bytes",
                                      "a tensor shorter than its shape");
  broken = odd;
  broken.meta.extra = "[1, 2]";
  expect_error<std::invalid_argument>([&] { ckpt::save(broken, odd_path); }, "JSON object",
                                      "other keys that are not an object");
  expect_error<std::system_error>(
      [&] { ckpt::save(odd, to_utf8(scratch / "no_such_folder" / "x.ckpt.h5")); }, "cannot create",
      "saving into a folder that does not exist");

  // ---- what is not a checkpoint ----------------------------------------------------------
  const std::string pytorch = to_utf8(scratch / "model.pt");
  touch(mic::util::to_path(pytorch), "PK\x03\x04 not HDF5");
  expect_error<ckpt::FormatError>([&] { (void)ckpt::load(pytorch); }, "pt_to_mic.py",
                                  "a PyTorch file");
  const std::string dataset =
      to_utf8(fixtures / listing["cases"][0]["dataset"].get<std::string>());
  expect_error<ckpt::FormatError>([&] { (void)ckpt::load(dataset); }, "dataset file",
                                  "a dataset file");
  expect_error<std::system_error>([&] { (void)ckpt::load(to_utf8(scratch / "missing.ckpt.h5")); },
                                  "cannot open", "a missing file");

  // ---- names and discovery ------------------------------------------------------------------
  const std::string name = ckpt::checkpoint_name("best", 41, 0.92114, 1.0);
  expect(std::regex_match(name,
                          std::regex(R"(best_e0041_rec0\.9211_spec1\.0000_\d{8}T\d{6}Z\.ckpt\.h5)")),
         "checkpoint name: " + name);
  expect(ckpt::checkpoint_name("last", 7, 0.5, std::numeric_limits<double>::quiet_NaN())
             .starts_with("last_e0007_rec0.5000_specnan_"),
         "checkpoint name without specificity");

  const fs::path run = scratch / "run";
  fs::create_directories(run);
  expect(!ckpt::find_checkpoint(to_utf8(run), "best").has_value(), "an empty run directory");
  expect(!ckpt::find_checkpoint(to_utf8(scratch / "nowhere"), "best").has_value(),
         "a path that does not exist");
  const fs::path older = run / "best_e0001_rec0.5000_spec0.5000_20260101T000000Z.ckpt.h5";
  const fs::path newer = run / "best_e0002_rec0.4000_spec0.5000_20260101T000100Z.ckpt.h5";
  const fs::path last = run / "last_e0009_rec0.4000_spec0.5000_20260101T000900Z.ckpt.h5";
  touch(newer);
  touch(older);
  touch(last);
  touch(run / "best_notes.txt");
  touch(run / "best_e0009_unconverted.pt");
  const auto now = fs::last_write_time(newer);
  fs::last_write_time(older, now - std::chrono::hours(2));
  fs::last_write_time(last, now + std::chrono::hours(1));
  expect(ckpt::find_checkpoint(to_utf8(run), "best") == to_utf8(newer),
         "the newest best checkpoint of a run");
  expect(ckpt::find_checkpoint(to_utf8(run), "last") == to_utf8(last),
         "the last checkpoint of a run");
  fs::last_write_time(older, now + std::chrono::hours(3));
  expect(ckpt::find_checkpoint(to_utf8(run), "best") == to_utf8(older),
         "newest by time written, not by name");
  expect(ckpt::find_checkpoint(to_utf8(newer), "last") == to_utf8(newer),
         "a file stands for itself");

  const std::string unconverted =
      to_utf8(fixtures / listing["unconverted_run"].get<std::string>());
  expect(!ckpt::find_checkpoint(unconverted, "best").has_value(), "a run never converted");
  expect(ckpt::conversion_hint(unconverted, "best").find("pt_to_mic.py checkpoint") !=
             std::string::npos,
         "the converter is named for a run never converted");
  expect(ckpt::conversion_hint(unconverted, "last").empty() &&
             ckpt::conversion_hint(to_utf8(run / "nothing"), "best").empty(),
         "no hint where there is nothing to convert");
  expect(!ckpt::conversion_hint(pytorch, "best").empty(), "the converter is named for a .pt file");

  fs::remove_all(scratch);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: mic_ckpt_test <fixtures>\n";
    return 2;
  }
  try {
    run(mic::util::to_path(argv[1]));
  } catch (const std::exception& error) {
    std::cerr << "mic_ckpt_test: " << error.what() << '\n';
    return 2;
  }
  if (failures == 0) {
    std::cout << std::format("checkpoint files behave as expected: {} checks\n", checks);
  } else {
    std::cout << std::format("{} of {} checks failed\n", failures, checks);
  }
  return failures == 0 ? 0 : 1;
}
