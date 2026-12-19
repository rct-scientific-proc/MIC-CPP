#include "kit/model_cases.h"

#include "cli_support.h"
#include "kit/h5w.h"
#include "kit/image_files.h"
#include "kit/model_data.h"
#include "kit/net_file.h"
#include "kit/oracle_resize.h"
#include "kit/snippets.h"

#include <torch/csrc/jit/serialization/pickle.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mic::kit {

namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what); }

// ---- the model input, as engine/preprocess.h describes it ---------------------------
//   uint8 / 255, uint16 / 65535, float16 and float32 as they are; one channel
//   repeated to three; resized to the model's input size (PyTorch's bilinear
//   resize with antialiasing: oracle_resize.h) unless the size already
//   matches; ImageNet's mean and deviation taken off when asked.
constexpr std::array<double, 3> kImagenetMean = {0.485, 0.456, 0.406};
constexpr std::array<double, 3> kImagenetStd = {0.229, 0.224, 0.225};

std::int64_t model_channels(std::int64_t stored) { return stored == 1 ? 3 : stored; }

// (C, out_height, out_width) values of one row, appended to `out`, each
// rounded to float32 - the self-test stores float32, and the network must see
// what is stored. Worked out in double precision.
void append_model_input(const Snippets& s, std::size_t row, bool imagenet_norm,
                        std::int64_t out_height, std::int64_t out_width,
                        std::vector<double>& out) {
  const auto height = static_cast<std::int64_t>(s.images.shape[1]);
  const auto width = static_cast<std::int64_t>(s.images.shape[2]);
  const auto stored = static_cast<std::int64_t>(s.images.shape[3]);
  const std::int64_t channels = model_channels(stored);
  const double scale = s.images.dtype == "uint8"    ? 255.0
                       : s.images.dtype == "uint16" ? 65535.0
                                                    : 1.0;
  const std::size_t first = row * static_cast<std::size_t>(height * width * stored);
  std::vector<double> pixels;  // (height, width, channels)
  for (std::int64_t y = 0; y < height; ++y) {
    for (std::int64_t x = 0; x < width; ++x) {
      for (std::int64_t c = 0; c < channels; ++c) {
        const std::int64_t band = stored == 1 ? 0 : c;
        pixels.push_back(element_value(s.images, first + static_cast<std::size_t>(
                                                             (y * width + x) * stored + band)) /
                         scale);
      }
    }
  }
  if (out_height != height || out_width != width) {
    pixels = resize_images(pixels, 1, height, width, channels, out_height, out_width);
  }
  for (std::int64_t c = 0; c < channels; ++c) {
    for (std::int64_t p = 0; p < out_height * out_width; ++p) {
      double value = pixels[static_cast<std::size_t>(p * channels + c)];
      if (imagenet_norm) {
        const auto k = static_cast<std::size_t>(c);
        value = (value - kImagenetMean[k]) / kImagenetStd[k];
      }
      out.push_back(static_cast<double>(static_cast<float>(value)));
    }
  }
}
// Each row of (N, K) logits as probabilities, in double precision.
Json softmax_rows(const Tensor& logits) {
  const auto outputs = static_cast<std::size_t>(logits.shape[1]);
  Json rows = Json::array();
  for (std::size_t first = 0; first < logits.values.size(); first += outputs) {
    const auto begin = logits.values.begin() + static_cast<std::ptrdiff_t>(first);
    const double top = *std::max_element(begin, begin + static_cast<std::ptrdiff_t>(outputs));
    std::vector<double> p(outputs);
    double sum = 0.0;
    for (std::size_t k = 0; k < outputs; ++k) {
      p[k] = std::exp(logits.values[first + k] - top);
      sum += p[k];
    }
    for (double& v : p) {
      v /= sum;
    }
    rows.push_back(p);
  }
  return rows;
}

Tensor rounded_to_float(Tensor tensor) {
  for (double& v : tensor.values) {
    v = static_cast<double>(static_cast<float>(v));
  }
  return tensor;
}

// ---- the cases -------------------------------------------------------------------
struct ModelCase {
  std::string name;
  std::string arch;
  LearnableSpec data;
  std::vector<std::string> options;  // beyond the ones every case is trained with
  bool imagenet_norm = false;
  bool rescue = false;  // give the checkpoint two classes under rescue (see below)
  int epochs = 3;
  int batch_size = 16;
};

std::vector<ModelCase> model_cases() {
  const std::vector<std::string> abc = {"alpha", "beta", "gamma", "hard_negative"};
  std::vector<ModelCase> cases;
  {
    ModelCase c{"rgb8_native", "resnet18", {}, {}, false, false};
    c.batch_size = 32;
    c.data.height = 40;
    c.data.width = 36;
    c.data.channels = 3;
    c.data.dtype = "uint8";
    c.data.classes = abc;
    c.data.curated = true;
    c.options = {"--target-recall", "0.8", "--recall-agg", "macro"};
    cases.push_back(c);
  }
  {
    ModelCase c{"gray16_per_class", "tiny", {}, {}, true, false};
    c.data.height = 36;
    c.data.width = 36;
    c.data.channels = 1;
    c.data.dtype = "uint16";
    c.data.classes = {"se\xC3\xB1" "al", "beta gamma", "delta", "epsilon", "hard_negative"};
    c.options = {"--target-recall", "0.75", "--recall-agg", "harmonic", "--threshold-mode",
                 "per-class", "--per-class-min-count", "12", "--min-threshold", "0.05",
                 "--imagenet-norm"};
    cases.push_back(c);
  }
  {
    ModelCase c{"bands4_f16_weighted", "resnet50", {}, {}, false, true};
    c.epochs = 4;  // the deepest network needs the most steps to learn anything
    c.data.height = 32;
    c.data.width = 32;
    c.data.channels = 4;
    c.data.dtype = "float16";
    c.data.classes = abc;
    c.data.rated = true;
    c.options = {"--target-recall",     "0.7",  "--recall-agg",         "min",
                 "--confidence-weight", "0.25", "--confidence-curve",   "linear"};
    cases.push_back(c);
  }
  {
    ModelCase c{"rgb32_resized", "tiny", {}, {}, true, false};
    c.data.height = 48;
    c.data.width = 40;
    c.data.channels = 3;
    c.data.dtype = "float32";
    c.data.classes = abc;
    c.data.rated = true;
    c.options = {"--target-recall",   "0.8",      "--input-size", "64", "--imagenet-norm",
                 "--confidence-weight", "0.5",    "--confidence-curve", "power:2",
                 "--confidence-train-only"};
    cases.push_back(c);
  }
  {
    ModelCase c{"rgb8_reduced", "tiny", {}, {}, false, false};
    c.data.height = 80;
    c.data.width = 72;
    c.data.channels = 3;
    c.data.dtype = "uint8";
    c.data.classes = abc;
    c.options = {"--target-recall", "0.8", "--input-size", "48x40", "--recall-agg", "harmonic"};
    cases.push_back(c);
  }
  return cases;
}

// ---- scenes tiled from a case's test snippets, for `mic infer` -----------------------
// Three scenes of up to 30 test snippets each, six to a line, with a third of
// a snippet's width of black margin at the right so the last column of
// windows is pulled inward and straddles snippets. A ground-truth file puts a
// point on each genuine snippet (and one of a class the model does not
// have): by file name in fractions for the first scene, by a Windows path in
// pixels of an original twice the size for the second, none for the third.
// Nothing for snippets no scene file holds (float pixels, 2 or 4 bands).
Json write_infer_scenes(const fs::path& out, const std::string& case_name, const Snippets& s) {
  const auto height = static_cast<std::int64_t>(s.images.shape[1]);
  const auto width = static_cast<std::int64_t>(s.images.shape[2]);
  const auto channels = static_cast<std::int64_t>(s.images.shape[3]);
  std::vector<std::string> suffixes;
  if (s.images.dtype == "uint8" && channels == 3) {
    suffixes = {".png", ".tif", ".bmp"};
  } else if (s.images.dtype == "uint16" && channels == 1) {
    suffixes = {".png", ".tif", ".png"};
  } else {
    return nullptr;
  }
  std::vector<std::size_t> rows;
  for (std::size_t row = 0; row < s.split.size(); ++row) {
    if (s.split[row] == 2 && !(s.removed && (*s.removed)[row] != 0)) {
      rows.push_back(row);
    }
  }
  const std::string dir_name = std::format("model_{}_scenes", case_name);
  const fs::path dir = out / dir_name;
  fs::remove_all(dir);
  fs::create_directories(dir);
  const std::size_t hn = s.classes.size() - 1;
  constexpr std::int64_t kColumns = 6;
  constexpr std::size_t kPerScene = 30;

  Json entries = Json::array();
  Json files = Json::array();
  Json tiles = Json::array();
  for (std::size_t number = 0; number < suffixes.size(); ++number) {
    const std::size_t begin = std::min(rows.size(), number * kPerScene);
    const std::size_t end = std::min(rows.size(), begin + kPerScene);
    const auto count = static_cast<std::int64_t>(end - begin);
    const std::int64_t lines = (count + kColumns - 1) / kColumns;
    const std::int64_t canvas_h = lines * height;
    const std::int64_t canvas_w = kColumns * width + width / 3;
    // (canvas_h, canvas_w, channels) values, black where no snippet is
    std::vector<std::uint16_t> canvas(static_cast<std::size_t>(canvas_h * canvas_w * channels), 0);
    Json points = Json::array();
    Json placed = Json::array();
    for (std::int64_t slot = 0; slot < count; ++slot) {
      const std::size_t row = rows[begin + static_cast<std::size_t>(slot)];
      const std::int64_t top = (slot / kColumns) * height;
      const std::int64_t left = (slot % kColumns) * width;
      const std::size_t first = row * static_cast<std::size_t>(height * width * channels);
      for (std::int64_t y = 0; y < height; ++y) {
        for (std::int64_t x = 0; x < width; ++x) {
          for (std::int64_t c = 0; c < channels; ++c) {
            canvas[static_cast<std::size_t>(((top + y) * canvas_w + left + x) * channels + c)] =
                static_cast<std::uint16_t>(element_value(
                    s.images, first + static_cast<std::size_t>((y * width + x) * channels + c)));
          }
        }
      }
      placed.push_back(Json{{"row", row}, {"left", left}, {"top", top}});
      if (s.labels[row] != hn) {
        points.push_back(Json{
            {"id", row},
            {"class_name", s.classes[s.labels[row]]},
            {"pixel_x", (static_cast<double>(left) + 0.37 * static_cast<double>(width)) /
                            static_cast<double>(canvas_w)},
            {"pixel_y", (static_cast<double>(top) + 0.41 * static_cast<double>(height)) /
                            static_cast<double>(canvas_h)}});
      }
    }
    points.push_back(Json{
        {"id", "extra"}, {"class_name", "not a class of this model"}, {"pixel_x", 0.5},
        {"pixel_y", 0.5}});

    const std::string name = std::format("scene_{}{}", number, suffixes[number]);
    const auto w = static_cast<int>(canvas_w);
    const auto h = static_cast<int>(canvas_h);
    if (s.images.dtype == "uint8") {
      std::vector<std::uint8_t> bytes(canvas.begin(), canvas.end());
      if (suffixes[number] == ".png") {
        write_bytes(dir / name, png_stb(bytes, w, h, 3));
      } else if (suffixes[number] == ".bmp") {
        write_bytes(dir / name, bmp_stb_rgb(bytes, w, h));
      } else {
        TiffImage image;
        image.width = static_cast<std::uint32_t>(w);
        image.height = static_cast<std::uint32_t>(h);
        image.samples = 3;
        image.photometric = 2;  // PHOTOMETRIC_RGB
        image.data = std::move(bytes);
        write_tiff(dir / name, image);
      }
    } else if (suffixes[number] == ".png") {
      PngImage image;
      image.width = static_cast<std::uint32_t>(w);
      image.height = static_cast<std::uint32_t>(h);
      image.colour = PngColour::grey;
      image.bit_depth = 16;
      image.samples = canvas;
      write_bytes(dir / name, png_file(image));
    } else {
      TiffImage image;
      image.width = static_cast<std::uint32_t>(w);
      image.height = static_cast<std::uint32_t>(h);
      image.bits = 16;
      image.data.resize(canvas.size() * sizeof(std::uint16_t));
      std::memcpy(image.data.data(), canvas.data(), image.data.size());  // the machine's order
      write_tiff(dir / name, image);
    }
    files.push_back(name);
    tiles.push_back(Json{{"file", name}, {"width", canvas_w}, {"height", canvas_h},
                         {"snippets", placed}});

    if (number == 0) {
      entries.push_back(Json{{"name", name}, {"labels", points}});
    } else if (number == 1) {
      for (Json& point : points) {
        point["pixel_x"] = point["pixel_x"].get<double>() * static_cast<double>(canvas_w * 2);
        point["pixel_y"] = point["pixel_y"].get<double>() * static_cast<double>(canvas_h * 2);
      }
      std::string upper = name;
      std::transform(upper.begin(), upper.end(), upper.begin(),
                     [](char ch) { return ch >= 'a' && ch <= 'z' ? static_cast<char>(ch - 32) : ch; });
      entries.push_back(Json{{"path", "C:\\labelling\\" + upper},
                             {"labels", points},
                             {"original_width", canvas_w * 2},
                             {"original_height", canvas_h * 2}});
    }
  }
  write_json(dir / "gt.json", Json{{"images", entries}}, 1);
  return Json{{"scenes", dir_name},
              {"files", files},
              {"gt", dir_name + "/gt.json"},
              {"window", {width, height}},
              {"stride", {width / 2, height}},
              {"tiles", tiles}};
}

// The best checkpoint of a finished run, every other checkpoint removed (the
// last ones hold the optimizer's state, several times the weights).
fs::path keep_best(const fs::path& run) {
  std::optional<fs::path> best;
  std::vector<fs::path> checkpoints;
  for (const auto& entry : fs::directory_iterator(run)) {
    const std::string name = to_utf8(entry.path().filename());
    if (!name.ends_with(".ckpt.h5")) {
      continue;
    }
    checkpoints.push_back(entry.path());
    // best_eNNNN_...: the newest best has the highest epoch
    if (name.starts_with("best_e") && (!best || name > to_utf8(best->filename()))) {
      best = entry.path();
    }
  }
  if (!best) {
    fail("mic train left no best checkpoint in " + to_utf8(run));
  }
  for (const fs::path& path : checkpoints) {
    if (path != *best) {
      fs::remove(path);
    }
  }
  return *best;
}

void replace_meta(const fs::path& path, const Json& meta) {
  const auto file = h5w::reopen(to_utf8(path));
  h5w::remove(file.get(), "meta");
  h5w::text(file.get(), "meta", meta.dump());
}

std::string one_line(const std::string& text) {
  std::string line = text.substr(0, 400);
  std::replace(line.begin(), line.end(), '\n', ' ');
  return line;
}

Json make_model_case(const fs::path& out, const ModelCase& c, std::uint64_t seed) {
  Random rng(seed);
  const Snippets s = learnable_snippets(c.data, rng);
  const std::string dataset = std::format("model_{}.h5", c.name);
  const fs::path run = out / std::format("model_{}", c.name);
  write_snippets(out / dataset, s);
  fs::remove_all(run);

  std::vector<std::string> arguments = {
      "train",       to_utf8(out / dataset), "--out-dir", to_utf8(run), "--arch", c.arch,
      "--no-pretrained", "--epochs", std::to_string(c.epochs), "--batch-size",
      std::to_string(c.batch_size), "--lr", "3e-3", "--warmup-epochs", "0", "--seed",
      std::to_string(seed), "--device", "cpu", "--no-progress"};
  if (std::find(c.options.begin(), c.options.end(), "--input-size") == c.options.end()) {
    arguments.insert(arguments.end(), {"--input-size", "native"});
  }
  arguments.insert(arguments.end(), c.options.begin(), c.options.end());
  // LibTorch's own threads: a pool of one per core spends more time waiting
  // for itself than working on a network as small as tiny, and stalls when
  // other programs share the machine (a full run took six minutes beside a
  // few builds). One thread for tiny; a few for the real ResNets, which gain
  // from them.
  torch::set_num_threads(c.arch == "tiny" ? 1 : 4);
  const test::Run done = test::run_mic(arguments);
  if (done.code != 0) {
    fail(std::format("mic train of model case {} exited {}: {}", c.name, done.code,
                     one_line(done.err.empty() ? done.out : done.err)));
  }
  const fs::path best = keep_best(run);

  // What the checkpoint holds, read without mic.
  NetFile net = read_net_file(best);
  Json& meta = net.meta;
  if (c.rescue) {
    // The controller rescues a class only when its recall lags, which a short
    // run on easy data need not do. Two entries, so that reading them is
    // tested whatever the run did.
    meta["rescue"] = Json::array({Json{{"class", 1}, {"alpha", 1.5}, {"repeat", 2}},
                                  Json{{"class", 0}, {"alpha", 1.25}, {"repeat", 3}}});
    replace_meta(best, meta);
  }

  // The self-test: test rows as the network takes them, and the logits the
  // kit's own network gives for them.
  const std::vector<std::int64_t> input_size = meta.at("input_size").get<std::vector<std::int64_t>>();
  const std::int64_t in_channels = meta.at("in_channels").get<std::int64_t>();
  std::vector<std::size_t> probe;
  for (std::size_t row = 0; row < s.split.size() && probe.size() < 4; ++row) {
    if (s.split[row] == 2 && !(s.removed && (*s.removed)[row] != 0)) {
      probe.push_back(row);
    }
  }
  Tensor input{{static_cast<std::int64_t>(probe.size()), in_channels, input_size[0], input_size[1]},
               {},
               false};
  for (const std::size_t row : probe) {
    append_model_input(s, row, c.imagenet_norm, input_size[0], input_size[1], input.values);
  }
  const Tensor logits = rounded_to_float(forward(net, input));
  write_selftest(best, input, logits);

  std::size_t test_rows = 0;
  std::size_t train_genuine = 0;
  std::size_t train_negatives = 0;
  const std::size_t hn = c.data.classes.size() - 1;
  for (std::size_t row = 0; row < s.split.size(); ++row) {
    if (s.removed && (*s.removed)[row] != 0) {
      continue;
    }
    test_rows += s.split[row] == 2 ? 1 : 0;
    if (s.split[row] == 0) {
      ++(s.labels[row] == hn ? train_negatives : train_genuine);
    }
  }
  const auto& weighting = meta.at("confidence_weighting");
  const auto& thresholds = meta.at("class_thresholds");
  return Json{
      {"name", c.name},
      {"arch", c.arch},
      {"run", to_utf8(run.filename())},
      {"checkpoint", to_utf8(run.filename()) + "/" + to_utf8(best.filename())},
      {"dataset", dataset},
      {"split", "test"},
      {"rows", test_rows},
      {"classes", c.data.classes},
      {"height", c.data.height},
      {"width", c.data.width},
      {"channels", c.data.channels},
      {"dtype", c.data.dtype},
      {"input_size", input_size},
      {"imagenet_norm", c.imagenet_norm},
      {"train_genuine", train_genuine},
      {"train_hard_negatives", train_negatives},
      {"epoch", meta.at("epoch")},
      {"per_class", meta.at("threshold_mode") == "per-class" && thresholds.is_array() &&
                        !thresholds.empty()},
      {"rated", !weighting.is_null()},
      {"weighted", !weighting.is_null() && weighting.at("validation").get<bool>()},
      {"rescue", meta.value("rescue", Json::array())},
      {"selftest_rows", probe},
      {"selftest_probs", softmax_rows(logits)},
      {"infer", write_infer_scenes(out, c.name, s)},
  };
}

// ---- LibTorch's own torch.save ----------------------------------------------------
void save_state_dict(const fs::path& path,
                     const std::vector<std::pair<std::string, Tensor>>& state) {
  c10::Dict<std::string, at::Tensor> dict;
  for (const auto& [name, tensor] : state) {
    at::Tensor value;
    if (tensor.integer) {
      std::vector<std::int64_t> values;
      for (const double v : tensor.values) {
        values.push_back(static_cast<std::int64_t>(v));
      }
      value = torch::tensor(values, torch::kInt64).reshape(tensor.shape).clone();
    } else {
      std::vector<float> values;
      for (const double v : tensor.values) {
        values.push_back(static_cast<float>(v));
      }
      value = torch::tensor(values, torch::kFloat32).reshape(tensor.shape).clone();
    }
    dict.insert(name, value);
  }
  const std::vector<char> bytes = torch::pickle_save(c10::IValue(dict));
  std::ofstream file(path, std::ios::binary);
  file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!file) {
    fail("cannot write " + to_utf8(path));
  }
}

}  // namespace

std::string write_model_fixtures(const fs::path& out, std::uint64_t seed) {
  Json cases = Json::array();
  std::string summary;
  std::uint64_t case_seed = seed;
  for (const ModelCase& c : model_cases()) {
    Json entry = make_model_case(out, c, case_seed++);
    summary += std::format("{}{} ({}, epoch {})", summary.empty() ? "" : ", ", c.name, c.arch,
                           entry.at("epoch").get<int>());
    cases.push_back(std::move(entry));
  }

  // A run whose checkpoint was never converted from PyTorch's format.
  const fs::path unconverted = out / "model_unconverted";
  fs::create_directories(unconverted);
  write_text(unconverted / "best_e0001_rec0.5000_spec0.5000_20260101T000000Z.pt", "PK");

  write_json(out / "model_cases.json",
             Json{{"cases", cases},
                  {"weights", "random_resnet18.weights.h5"},
                  {"unconverted_run", "model_unconverted"}});
  return summary;
}

std::string write_torch_fixtures(const fs::path& out, std::uint64_t seed) {
  // The same draws with and without the counters, which draw nothing.
  Random plain_rng(seed);
  const auto plain = initial_resnet("resnet18", 1000, 3, /*counters=*/false, plain_rng);
  Random counted_rng(seed);
  const auto counted = initial_resnet("resnet18", 1000, 3, /*counters=*/true, counted_rng);
  save_state_dict(out / "random_resnet18.pth", plain);

  NetFile net;
  net.meta = Json{{"arch", "resnet18"}, {"outputs", 1000}, {"in_channels", 3}};
  for (const auto& [name, tensor] : counted) {
    net.model[name] = tensor;
  }
  Random input_rng(seed + 1);
  Tensor input{{2, 3, 32, 32}, {}, false};
  input.values.resize(static_cast<std::size_t>(input.elements()));
  for (double& v : input.values) {
    v = static_cast<double>(static_cast<float>(input_rng.normal()));
  }
  const Tensor logits = rounded_to_float(forward(net, input));
  write_weights_file(out / "random_resnet18.weights.h5",
                     Json{{"arch", "resnet18"},
                          {"outputs", 1000},
                          {"in_channels", 3},
                          {"source", "random_resnet18.pth"}},
                     counted, input, logits);

  // Files Python's torch.save wrote, in the forms a training script leaves
  // (tests/data/torch/README.md lists them).
  std::size_t copied = 0;
  const fs::path data = from_utf8(MIC_TEST_DATA_DIR) / "torch";
  for (const auto& entry : fs::directory_iterator(data)) {
    if (entry.path().extension() == ".pth") {
      fs::copy_file(entry.path(), out / entry.path().filename(),
                    fs::copy_options::overwrite_existing);
      ++copied;
    }
  }
  return std::format("random_resnet18.pth and .weights.h5 ({} tensors), {} small files",
                     counted.size(), copied);
}

}  // namespace mic::kit
