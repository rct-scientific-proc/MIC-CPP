// The engine's inference side: preprocessing against the kit's plain-loop
// resize, weight loading, and the probabilities a trained checkpoint gives
// against the kit's plain-loop network. Then the pieces training is made of,
// against closed forms and against LibTorch's own optimizers: the focal
// loss, fused SGD, the state a resumed run needs; the augmentations, against
// flips and quarter turns made the plain way; and a trainer's averaged
// weights, frozen backbone, fresh final layer and weighted loss, against what
// each is defined to do. And the reader of
// PyTorch's own files: the tensors of state dicts torch.save wrote, against
// the weights file the kit wrote from the same tensors and against the
// formulas the small files were filled by (tests/data/torch). Last, the
// cascade's detector: its layers and names, the padding of an image, the
// bands it takes, a backbone's weights, and that steps of training lower its
// loss.
//
//   mic_engine_test <fixtures> [SECTION]
//
// With SECTION, only the sections whose name contains it run: preprocess,
// models, refusals, torch files, focal, optimizers, augment, trainer,
// detector.
//
// The directory is the one mic_make_fixtures wrote. Everything runs on the
// CPU and, when LibTorch has one, on the CUDA device too - the trainer's
// checks on the CPU alone, where a pass repeats exactly.
#include "ckpt/checkpoint.h"
#include "data/snippet_file.h"
#include "engine/amp.h"
#include "engine/augment.h"
#include "engine/detector.h"
#include "engine/focal.h"
#include "engine/optim.h"
#include "engine/predict.h"
#include "engine/preprocess.h"
#include "engine/state.h"
#include "engine/torch_file.h"
#include "engine/trainer.h"
#include "h5/h5.h"
#include "util/path.h"

#include <caffe2/serialize/inline_container.h>
#include <nlohmann/json.hpp>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace ckpt = mic::ckpt;
namespace data = mic::data;
namespace engine = mic::engine;
namespace h5 = mic::h5;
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

template <class Action>
void expect_format_error(Action&& action, const std::string& text, const std::string& what) {
  try {
    action();
    expect(false, what + ": no error");
  } catch (const ckpt::FormatError& error) {
    expect(std::string(error.what()).find(text) != std::string::npos,
           std::format("{}: error '{}' does not mention '{}'", what, error.what(), text));
  } catch (const std::exception& error) {
    expect(false, std::format("{}: another kind of error: {}", what, error.what()));
  }
}

std::vector<std::string> devices() {
  std::vector<std::string> names{"cpu"};
  if (torch::cuda::is_available()) {
    names.emplace_back("cuda");
  }
  return names;
}

double max_abs_difference(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return std::numeric_limits<double>::infinity();
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double difference = std::abs(static_cast<double>(a[i]) - b[i]);
    worst = std::isnan(difference) ? std::numeric_limits<double>::infinity()
                                   : std::max(worst, difference);
  }
  return worst;
}

// ---- preprocessing against its steps in plain loops ------------------------------------

// A case of preprocess_cases.h5 (tests/kit/preprocess_cases.cpp): stored
// images, and the tensor scaling, repeating one band to three, resizing and
// normalising make of them, worked out in float32 with PyTorch's arithmetic
// in PyTorch's order (tests/kit/oracle_resize.h).
void run_preprocess_case(hid_t file, const std::string& name) {
  const h5::Group group = h5::open_group(file, name);
  const h5::Dataset stored_dataset = h5::open_dataset(group.get(), "stored");
  const h5::DatasetInfo info = h5::describe(stored_dataset);

  data::ImageFormat format;
  format.height = static_cast<std::int64_t>(info.shape[1]);
  format.width = static_cast<std::int64_t>(info.shape[2]);
  format.channels = static_cast<std::int64_t>(info.shape[3]);
  hid_t memory_type = H5I_INVALID_HID;
  if (info.dtype == "uint8") {
    format.type = data::PixelType::uint8;
    memory_type = H5T_NATIVE_UINT8;
  } else if (info.dtype == "uint16") {
    format.type = data::PixelType::uint16;
    memory_type = H5T_NATIVE_UINT16;
  } else if (info.dtype == "float16") {
    format.type = data::PixelType::float16;
    memory_type = H5T_IEEE_F16LE;
  } else {
    format.type = data::PixelType::float32;
    memory_type = H5T_NATIVE_FLOAT;
  }
  const auto count = static_cast<std::int64_t>(info.shape[0]);
  std::vector<std::byte> stored(static_cast<std::size_t>(count) * format.bytes_per_image());
  h5::read_all(stored_dataset, memory_type, stored.data());

  const h5::Dataset expected_dataset = h5::open_dataset(group.get(), "expected");
  const h5::DatasetInfo expected_info = h5::describe(expected_dataset);
  std::vector<float> expected(expected_info.element_count());
  h5::read_all(expected_dataset, H5T_NATIVE_FLOAT, expected.data());

  engine::PreprocessSpec spec;
  spec.stored = format;
  spec.height = *h5::read_integer_attribute(group.get(), "height");
  spec.width = *h5::read_integer_attribute(group.get(), "width");
  spec.imagenet_norm = *h5::read_integer_attribute(group.get(), "imagenet_norm") != 0;
  const auto differs_by = [&expected](const torch::Tensor& out) {
    const torch::Tensor host = out.to(torch::kCPU).contiguous();
    return max_abs_difference(
        std::vector<float>(host.data_ptr<float>(), host.data_ptr<float>() + host.numel()),
        expected);
  };

  for (const std::string& device_name : devices()) {
    const torch::Device device = engine::resolve_device(device_name);
    const engine::Preprocessor preprocess(spec, device);
    const torch::Tensor batch = torch::from_blob(
        stored.data(), {count, format.height, format.width, format.channels},
        preprocess.stored_type());
    const torch::Tensor out = preprocess(batch);
    const std::string what = std::format("{} on {}", name, device_name);
    // The expected values were worked out in float32 the way LibTorch's CPU
    // kernel works - for a float input the Windows build gives them to the
    // last bit. What may be left on the CPU is a rounding step or two taken
    // another way (the resize's multiply-adds fused, as the Linux build seems
    // to; uint8 scaled by multiplying with a rounded 1/255): a few units in the
    // last place, which normalising, a division by about 0.225, makes up to
    // 4.4 times larger - up to about 1e-6 here. CUDA's kernel works out the
    // resize's weights its own way: up to about 1.5e-6 apart before
    // normalising, 6e-6 after.
    const double tolerance = device.is_cuda() ? 2e-5 : 2e-6;

    const std::vector<std::int64_t> shape(out.sizes().begin(), out.sizes().end());
    const std::vector<std::int64_t> want_shape(expected_info.shape.begin(),
                                               expected_info.shape.end());
    expect(shape == want_shape, what + ": shape");
    expect(out.scalar_type() == torch::kFloat32 && out.is_contiguous() &&
               out.device().type() == device.type() && out.size(1) == preprocess.channels(),
           what + ": float32, standard layout, on the device");
    if (shape != want_shape) {
      continue;
    }
    const double worst = differs_by(out);
    expect(worst <= tolerance, std::format("{}: differs from the expected tensor by {:.3g} "
                                           "(allowed {:.3g})",
                                           what, worst, tolerance));

    // The same batch asked for channels-last (what forward-only passes on
    // CUDA are fed): the same values, laid out the other way.
    engine::PreprocessSpec other = spec;
    other.channels_last = true;
    const torch::Tensor swapped = engine::Preprocessor(other, device)(batch);
    const std::vector<std::int64_t> swapped_shape(swapped.sizes().begin(),
                                                  swapped.sizes().end());
    expect(swapped_shape == want_shape &&
               swapped.is_contiguous(torch::MemoryFormat::ChannelsLast) &&
               swapped.scalar_type() == torch::kFloat32,
           what + ": channels-last when asked for");
    if (swapped_shape == want_shape) {
      const double apart = differs_by(swapped);
      expect(apart <= tolerance,
             std::format("{}: channels-last, differs from the expected tensor by {:.3g} "
                         "(allowed {:.3g})",
                         what, apart, tolerance));
    }
  }
}

void run_preprocess(const fs::path& fixtures) {
  const h5::File file = h5::open_file(to_utf8(fixtures / "preprocess_cases.h5"));
  for (const std::string& name : h5::link_names(file.get())) {
    try {
      run_preprocess_case(file.get(), name);
    } catch (const std::exception& error) {
      expect(false, name + ": " + error.what());
    }
  }

  data::ImageFormat four_bands{40, 36, 4, data::PixelType::uint8};
  try {
    const engine::Preprocessor refused({four_bands, 40, 36, true}, torch::Device(torch::kCPU));
    expect(false, "ImageNet normalisation of 4 bands: no error");
  } catch (const std::invalid_argument&) {
    expect(true, "");
  }
}

// ---- trained checkpoints against the kit's network ----------------------------------

void run_model_case(const fs::path& fixtures, const Json& entry) {
  const std::string name = entry["name"].get<std::string>();
  const ckpt::Checkpoint checkpoint =
      ckpt::load(to_utf8(fixtures / entry["checkpoint"].get<std::string>()));
  const data::SnippetFile file =
      data::SnippetFile::open(to_utf8(fixtures / entry["dataset"].get<std::string>()));
  const std::size_t classes = checkpoint.meta.classes.size();

  // The weights go in and come out unchanged.
  {
    engine::ResNet network = engine::build_network(checkpoint, torch::Device(torch::kCPU));
    expect(!network->is_training(), name + ": the network is in evaluation mode");
    std::map<std::string, const ckpt::Array*> in_file;
    for (const ckpt::Array& array : checkpoint.model) {
      in_file[array.name] = &array;
    }
    const std::vector<ckpt::Array> exported = engine::export_state(*network);
    expect(exported.size() == checkpoint.model.size(), name + ": number of tensors exported");
    for (const ckpt::Array& array : exported) {
      const auto found = in_file.find(array.name);
      expect(found != in_file.end() && found->second->shape == array.shape &&
                 found->second->type == array.type && found->second->data == array.data,
             std::format("{}: tensor {} survives loading and exporting", name, array.name));
    }
  }

  // The test rows the file keeps: every one but those marked removed.
  const std::vector<std::int64_t> rows = file.split_rows(data::Split::test);
  expect(static_cast<std::int64_t>(rows.size()) == entry["rows"].get<std::int64_t>(),
         std::format("{}: {} test rows", name, rows.size()));

  engine::PredictOptions options;
  options.device = "cpu";
  options.batch_size = 64;
  options.threads = 3;
  engine::PredictStats stats;
  const std::vector<float> base = engine::predict(checkpoint, file, rows, options, &stats);
  expect(stats.device == "cpu" && !stats.amp && stats.images == rows.size() &&
             stats.seconds > 0.0 && stats.images_per_second > 0.0,
         name + ": statistics of the pass");
  // The self-test rows: the kit preprocessed them and ran its own network in
  // double precision (tests/kit/model_cases.cpp). What separates the two is
  // float32 rounding.
  const auto probe_rows = entry["selftest_rows"].get<std::vector<std::int64_t>>();
  const auto probe_probs = entry["selftest_probs"].get<std::vector<std::vector<double>>>();
  expect(!probe_rows.empty() && probe_rows.size() == probe_probs.size(),
         name + ": the case lists its self-test rows");
  double worst = 0.0;
  std::size_t found = 0;
  for (std::size_t p = 0; p < probe_rows.size(); ++p) {
    const auto at = std::find(rows.begin(), rows.end(), probe_rows[p]);
    if (at == rows.end() || probe_probs[p].size() != classes) {
      continue;
    }
    ++found;
    const auto i = static_cast<std::size_t>(at - rows.begin());
    for (std::size_t k = 0; k < classes; ++k) {
      worst = std::max(worst, std::abs(static_cast<double>(base[i * classes + k]) -
                                       probe_probs[p][k]));
    }
  }
  expect(found == probe_rows.size() && worst <= 1e-5,
         std::format("{}: probabilities of the self-test rows differ from the kit's network by "
                     "{:.3g} (allowed 1e-5)",
                     name, worst));

  // The passes below repeat the first 50 rows only: enough for several
  // batches of each size, a third of the time.
  const std::size_t some = std::min<std::size_t>(rows.size(), 50);
  const std::vector<std::int64_t> first(rows.begin(),
                                        rows.begin() + static_cast<std::ptrdiff_t>(some));
  const std::vector<float> base_first(
      base.begin(), base.begin() + static_cast<std::ptrdiff_t>(some * classes));

  // Another batch size, no reader threads.
  options.batch_size = 7;
  options.threads = 0;
  expect(max_abs_difference(engine::predict(checkpoint, file, first, options), base_first) <=
             1e-4,
         name + ": batches of 7 read on the calling thread");

  // The rows in reverse: the same numbers, reversed.
  options.batch_size = 16;
  options.threads = 2;
  const std::vector<std::int64_t> reversed(first.rbegin(), first.rend());
  const std::vector<float> backwards = engine::predict(checkpoint, file, reversed, options);
  std::vector<float> restored(backwards.size());
  for (std::size_t i = 0; i < reversed.size(); ++i) {
    std::copy_n(backwards.begin() + static_cast<std::ptrdiff_t>(i * classes), classes,
                restored.begin() +
                    static_cast<std::ptrdiff_t>((reversed.size() - 1 - i) * classes));
  }
  expect(max_abs_difference(restored, base_first) <= 1e-4, name + ": rows given in reverse");
  expect(engine::predict(checkpoint, file, {}, options).empty(), name + ": no rows");

  for (const std::string& device : devices()) {
    const engine::SelfTestResult result = engine::run_selftest(checkpoint, device);
    expect(result.passed,
           std::format("{}: self-test on {} differs by {:.3g} (allowed {:.3g})", name, device,
                       result.max_abs_error, result.tolerance));
  }

  if (torch::cuda::is_available()) {
    options.device = "cuda";
    options.batch_size = 64;
    options.threads = 3;
    // cuDNN's float32 convolutions run in TensorFloat-32 by default: about
    // three digits.
    const double on_gpu =
        max_abs_difference(engine::predict(checkpoint, file, rows, options, &stats), base);
    expect(stats.device == "cuda" && on_gpu <= 2e-2,
           std::format("{}: CUDA differs from the CPU by {:.3g}", name, on_gpu));
    options.amp = true;
    const double mixed =
        max_abs_difference(engine::predict(checkpoint, file, rows, options, &stats), base);
    expect(stats.amp && mixed <= 1e-1,
           std::format("{}: mixed precision differs from the CPU by {:.3g}", name, mixed));
  }
}

void run_refusals(const fs::path& fixtures, const Json& listing) {
  const auto checkpoint_of = [&](std::size_t i) {
    return ckpt::load(to_utf8(fixtures / listing["cases"][i]["checkpoint"].get<std::string>()));
  };
  const auto dataset_of = [&](std::size_t i) {
    return data::SnippetFile::open(
        to_utf8(fixtures / listing["cases"][i]["dataset"].get<std::string>()));
  };
  engine::PredictOptions options;
  options.device = "cpu";
  const std::vector<std::int64_t> rows{0, 1, 2};

  const ckpt::Checkpoint rgb = checkpoint_of(0);  // 3 genuine classes, 3 channels
  const data::SnippetFile other_classes = dataset_of(1);
  expect_format_error([&] { (void)engine::predict(rgb, other_classes, rows, options); },
                      "class list mismatch", "a dataset with other classes");
  const data::SnippetFile four_bands = dataset_of(2);  // the same classes, 4 bands
  expect_format_error([&] { (void)engine::predict(rgb, four_bands, rows, options); },
                      "4-channel images", "a dataset with another band count");

  const ckpt::Checkpoint weights =
      ckpt::load(to_utf8(fixtures / listing["weights"].get<std::string>()));
  const data::SnippetFile own = dataset_of(0);
  expect_format_error([&] { (void)engine::predict(weights, own, rows, options); },
                      "weights file", "a weights file given to predict");
  for (const std::string& device : devices()) {
    expect(engine::run_selftest(weights, device).passed,
           "self-test of the weights file on " + device);
  }

  ckpt::Checkpoint broken = rgb;
  broken.model.erase(broken.model.begin());
  expect_format_error([&] { (void)engine::predict(broken, own, rows, options); },
                      "missing from the file", "a checkpoint with a tensor missing");
  broken = rgb;
  broken.model.push_back(broken.model.front());
  broken.model.back().name = "layer9.0.conv1.weight";
  expect_format_error([&] { (void)engine::predict(broken, own, rows, options); },
                      "not in the network", "a checkpoint with a tensor too many");
  broken = rgb;
  for (ckpt::Array& array : broken.model) {
    if (array.name == "fc.bias") {
      array.shape = {2, 2};
    }
  }
  expect_format_error([&] { (void)engine::predict(broken, own, rows, options); },
                      "another shape", "a checkpoint with a tensor of another shape");
  broken = rgb;
  broken.meta.arch = "resnet101";
  expect_format_error([&] { (void)engine::predict(broken, own, rows, options); }, "resnet101",
                      "an architecture mic does not build");
  broken = rgb;
  broken.meta.arch = "resnet34";
  expect_format_error([&] { (void)engine::predict(broken, own, rows, options); },
                      "missing from the file", "weights of another architecture");
}

// ---- training primitives ------------------------------------------------------------

double largest(const torch::Tensor& difference) {
  return difference.abs().max().item<double>();
}

// The focal loss of one sample, worked out here in double precision.
double focal_by_hand(const std::vector<double>& logits, std::size_t target, double alpha,
                     double gamma, double margin, bool is_hard_negative) {
  double sum = 0.0;
  for (const double logit : logits) {
    sum += std::exp(logit);
  }
  double p = std::exp(logits[target]) / sum;
  if (is_hard_negative && margin > 0.0) {
    p = std::min(p + margin, 1.0);
  }
  return -alpha * std::pow(1.0 - p, gamma) * std::log(p);
}

void run_focal(const std::string& device_name) {
  const torch::Device device(device_name == "cuda" ? torch::kCUDA : torch::kCPU);
  const auto floats = torch::TensorOptions().dtype(torch::kFloat32).device(device);
  const auto longs = torch::TensorOptions().dtype(torch::kInt64).device(device);
  const std::string on = " [" + device_name + "]";

  const std::vector<std::vector<double>> rows{
      {2.0, 0.0, -1.0}, {0.0, 1.0, 0.5}, {-0.5, 0.25, 3.0}, {1.5, 1.4, 1.6}, {0.3, -2.0, 0.1}};
  const std::vector<std::int64_t> targets{0, 2, 2, 1, 2};
  std::vector<float> flat;
  for (const auto& row : rows) {
    for (const double value : row) {
      flat.push_back(static_cast<float>(value));
    }
  }
  const torch::Tensor logits = torch::tensor(flat, floats).view({5, 3});
  const torch::Tensor target = torch::tensor(targets, longs);

  // gamma 0 and unit weights: plain cross-entropy.
  {
    const engine::FocalLoss loss(3, 2, 0.0, 0.0, 0.0, device);
    const torch::Tensor reference = torch::nn::functional::cross_entropy(
        logits, target, torch::nn::functional::CrossEntropyFuncOptions().reduction(torch::kNone));
    expect(largest(loss(logits, target) - reference) < 1e-6,
           "focal loss with gamma 0 is cross-entropy" + on);
  }

  // Weights, two gammas, a margin and an offset, against the formula.
  struct Case {
    std::vector<double> alpha;
    double gamma;
    double hn_gamma;
    double margin;
    std::vector<double> offset;
  };
  const std::vector<Case> cases{
      {{1.0, 1.0, 0.25}, 2.0, 2.0, 0.0, {}},
      {{1.0, 2.5, 0.25}, 2.0, 4.0, 0.0, {}},
      {{1.0, 1.0, 1.0}, 1.0, 3.0, 0.1, {}},
      {{0.5, 1.5, 0.4}, 2.0, 2.0, 0.0, {-0.7, -1.2, -0.3}},
      {{1.0, 1.0, 0.25}, 0.5, 1.5, 0.2, {0.2, 0.0, -0.4}},
  };
  for (std::size_t k = 0; k < cases.size(); ++k) {
    const Case& c = cases[k];
    engine::FocalLoss loss(3, 2, c.gamma, c.hn_gamma, c.margin, device);
    loss.set_alpha(c.alpha);
    loss.set_logit_offset(c.offset);
    const torch::Tensor got = loss(logits, target).to(torch::kCPU);
    double worst = 0.0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      std::vector<double> shifted = rows[i];
      for (std::size_t j = 0; j < c.offset.size(); ++j) {
        shifted[j] += c.offset[j];
      }
      const auto t = static_cast<std::size_t>(targets[i]);
      const bool hn = t == 2;
      const double expected =
          focal_by_hand(shifted, t, c.alpha[t], hn ? c.hn_gamma : c.gamma, c.margin, hn);
      worst = std::max(worst, std::abs(got[static_cast<std::int64_t>(i)].item<double>() -
                                       expected));
    }
    expect(worst < 2e-6, std::format("focal loss case {} is off the formula by {:.3g}{}", k,
                                     worst, on));
    // Taking the offset away again restores the plain loss.
    loss.set_logit_offset({});
    engine::FocalLoss plain(3, 2, c.gamma, c.hn_gamma, c.margin, device);
    plain.set_alpha(c.alpha);
    expect(largest(loss(logits, target) - plain(logits, target)) == 0.0,
           std::format("focal loss case {}: an emptied offset still acts{}", k, on));
  }

  // A hard negative rejected with more than the margin to spare costs nothing
  // and pulls on nothing; the genuine sample beside it still does.
  {
    const engine::FocalLoss loss(3, 2, 2.0, 2.0, 0.2, device);
    torch::Tensor x = torch::tensor(std::vector<float>{0.0F, 0.0F, 4.0F, 1.0F, 0.0F, 0.0F},
                                    floats)
                          .view({2, 3})
                          .requires_grad_(true);
    const torch::Tensor y = torch::tensor(std::vector<std::int64_t>{2, 0}, longs);
    const torch::Tensor each = loss(x, y);
    each.sum().backward();
    const torch::Tensor grad = x.grad().to(torch::kCPU);
    expect(each[0].item<double>() == 0.0, "a hard negative inside the margin costs nothing" + on);
    expect(largest(grad[0]) == 0.0, "a hard negative inside the margin has no gradient" + on);
    expect(std::abs(each[1].item<double>() - 0.0992) < 1e-3 && largest(grad[1]) > 0.01,
           "the genuine sample beside it still has loss and gradient" + on);
  }

  // Probabilities that underflow to 0 or saturate at 1 must not poison the
  // gradient - with a margin, and with a gamma below 1.
  for (const auto& [gamma, margin] :
       std::vector<std::pair<double, double>>{{2.0, 0.1}, {0.5, 0.0}, {0.0, 0.0}, {0.5, 0.3}}) {
    const engine::FocalLoss loss(3, 2, gamma, gamma, margin, device);
    torch::Tensor x =
        torch::tensor(std::vector<float>{-200.0F, 200.0F, 0.0F, 200.0F, -200.0F, 0.0F, 0.0F,
                                         -200.0F, 200.0F, 0.0F, 200.0F, -200.0F},
                      floats)
            .view({4, 3})
            .requires_grad_(true);
    const torch::Tensor y = torch::tensor(std::vector<std::int64_t>{0, 0, 2, 2}, longs);
    const torch::Tensor each = loss(x, y);
    each.sum().backward();
    expect(torch::isfinite(each).all().item<bool>() &&
               torch::isfinite(x.grad()).all().item<bool>(),
           std::format("focal loss gamma {} margin {}: saturated samples give a finite loss and "
                       "gradient{}", gamma, margin, on));
    expect(each[1].item<double>() < 1e-6 && each[2].item<double>() < 1e-6,
           std::format("focal loss gamma {} margin {}: a sample it is sure of costs nothing{}",
                       gamma, margin, on));
  }
}

// A few parameters and a loss whose gradients differ from step to step.
std::vector<torch::Tensor> make_parameters(const torch::Device& device, std::uint64_t seed) {
  torch::manual_seed(seed);
  std::vector<torch::Tensor> parameters{torch::randn({4, 3, 3, 3}), torch::randn({7}),
                                        torch::randn({5, 2})};
  for (torch::Tensor& p : parameters) {
    p = p.to(device).requires_grad_(true);
  }
  return parameters;
}

torch::Tensor toy_loss(const std::vector<torch::Tensor>& parameters, int step) {
  torch::Tensor loss = torch::zeros({}, parameters.front().options());
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    const torch::Tensor& p = parameters[i];
    loss = loss + ((p - 0.3 * static_cast<double>(i + 1)) * (1.0 + 0.1 * step)).pow(2).sum() +
           (p * 0.05 * (step + 1)).sin().sum();
  }
  return loss;
}

void run_optimizers(const std::string& device_name) {
  const torch::Device device(device_name == "cuda" ? torch::kCUDA : torch::kCPU);
  const std::string on = " [" + device_name + "]";

  // Fused SGD against torch::optim::SGD: momentum, Nesterov, weight decay.
  for (const double momentum : {0.9, 0.0}) {
    std::vector<torch::Tensor> mine = make_parameters(device, 11);
    std::vector<torch::Tensor> theirs = make_parameters(device, 11);
    engine::SgdOptions options;
    options.lr = 0.02;
    options.momentum = momentum;
    options.weight_decay = 0.01;
    engine::FusedSgd fused(mine, options);
    torch::optim::SGD reference(
        theirs, torch::optim::SGDOptions(0.02).momentum(momentum).nesterov(momentum > 0.0)
                    .weight_decay(0.01));
    for (int step = 0; step < 6; ++step) {
      if (step == 3) {
        fused.set_lr(0.005);
        for (auto& group : reference.param_groups()) {
          static_cast<torch::optim::SGDOptions&>(group.options()).lr(0.005);
        }
      }
      fused.zero_grad();
      toy_loss(mine, step).backward();
      fused.step();
      reference.zero_grad();
      toy_loss(theirs, step).backward();
      reference.step();
    }
    double worst = 0.0;
    for (std::size_t i = 0; i < mine.size(); ++i) {
      worst = std::max(worst, largest(mine[i].detach() - theirs[i].detach()));
    }
    expect(worst < 1e-5, std::format("fused SGD (momentum {}) is {:.3g} away from torch's SGD{}",
                                     momentum, worst, on));
    expect(fused.slots().size() == (momentum > 0.0 ? mine.size() : 0),
           std::format("fused SGD (momentum {}) names its momentum buffers{}", momentum, on));
  }

  // What slots() hands out is the whole state: an optimizer rebuilt from it
  // carries on exactly as the first one would have.
  for (const std::string kind : {"adamw", "sgd"}) {
    const auto build = [&](std::vector<torch::Tensor> parameters)
        -> std::unique_ptr<engine::Optimizer> {
      if (kind == "sgd") {
        engine::SgdOptions options;
        options.lr = 0.02;
        options.weight_decay = 0.01;
        return std::make_unique<engine::FusedSgd>(std::move(parameters), options);
      }
      engine::AdamWOptions options;
      options.lr = 0.01;
      return std::make_unique<engine::FusedAdamW>(std::move(parameters), options);
    };
    std::vector<torch::Tensor> first = make_parameters(device, 12);
    const std::unique_ptr<engine::Optimizer> optimizer = build(first);
    for (int step = 0; step < 4; ++step) {
      optimizer->zero_grad();
      toy_loss(first, step).backward();
      optimizer->step();
    }
    // A second set of parameters at the same values, and two optimizers for
    // it: one given the state, one starting fresh.
    const auto copy_of = [&] {
      std::vector<torch::Tensor> copy;
      for (const torch::Tensor& p : first) {
        copy.push_back(p.detach().clone().requires_grad_(true));
      }
      return copy;
    };
    std::vector<torch::Tensor> resumed = copy_of();
    std::vector<torch::Tensor> fresh = copy_of();
    const std::unique_ptr<engine::Optimizer> with_state = build(resumed);
    const std::unique_ptr<engine::Optimizer> without_state = build(fresh);
    {
      const std::vector<engine::OptimizerSlot> from = optimizer->slots();
      const std::vector<engine::OptimizerSlot> to = with_state->slots();
      expect(from.size() == to.size() && !from.empty(),
             kind + ": two optimizers of one kind have the same slots" + on);
      const torch::NoGradGuard no_grad;
      for (std::size_t i = 0; i < std::min(from.size(), to.size()); ++i) {
        expect(from[i].parameter == to[i].parameter && from[i].field == to[i].field,
               std::format("{}: slot {} is the same tensor in both{}", kind, i, on));
        to[i].tensor.copy_(from[i].tensor);
      }
    }
    for (int step = 4; step < 7; ++step) {
      optimizer->zero_grad();
      toy_loss(first, step).backward();
      optimizer->step();
      with_state->zero_grad();
      toy_loss(resumed, step).backward();
      with_state->step();
      without_state->zero_grad();
      toy_loss(fresh, step).backward();
      without_state->step();
    }
    double carried = 0.0;
    double restarted = 0.0;
    for (std::size_t i = 0; i < first.size(); ++i) {
      carried = std::max(carried, largest(first[i].detach() - resumed[i].detach()));
      restarted = std::max(restarted, largest(first[i].detach() - fresh[i].detach()));
    }
    expect(carried == 0.0, std::format("{}: an optimizer rebuilt from its slots is {:.3g} away "
                                       "from the one that kept going{}", kind, carried, on));
    expect(restarted > 1e-4, std::format("{}: an optimizer without the state is only {:.3g} "
                                         "away - the check has no force{}", kind, restarted, on));
  }

  // The gradient scaler's state.
  if (device.is_cuda()) {
    engine::GradScaler scaler(device, true);
    scaler.restore(1234.0, 7);
    expect(scaler.scale_value() == 1234.0 && scaler.growth_tracker_value() == 7,
           "a restored gradient scaler has the scale and the step count it was given");
  }
  engine::GradScaler off(device, false);
  off.restore(5.0, 3);
  expect(off.scale_value() == 1.0 && off.growth_tracker_value() == 0,
         "a disabled gradient scaler ignores a restore" + on);
}

// ---- augmentations ---------------------------------------------------------------------

template <class Action>
void expect_invalid(Action&& action, const std::string& text, const std::string& what) {
  try {
    action();
    expect(false, what + ": no error");
  } catch (const std::invalid_argument& error) {
    expect(std::string(error.what()).find(text) != std::string::npos,
           std::format("{}: error '{}' does not mention '{}'", what, error.what(), text));
  } catch (const std::exception& error) {
    expect(false, std::format("{}: another kind of error: {}", what, error.what()));
  }
}

void run_augment(const std::string& device_name) {
  const torch::Device device(device_name);
  const std::string on = " (" + device_name + ")";
  using engine::Augmentations;
  using engine::Augmenter;
  // Every pixel its own value, so that a moved pixel is seen.
  const auto ramp = [&device](std::int64_t n, std::int64_t c, std::int64_t h, std::int64_t w) {
    return (torch::arange(n * c * h * w, torch::kFloat32) / static_cast<double>(n * c * h * w))
        .reshape({n, c, h, w})
        .to(device);
  };
  const torch::Tensor x = ramp(32, 2, 8, 8);
  const torch::Tensor kept = x.clone();
  const auto with = [](double hflip, double vflip, double rot90, double rotation,
                       double degrees = 15.0) {
    Augmentations spec;
    spec.hflip = hflip;
    spec.vflip = vflip;
    spec.rot90 = rot90;
    spec.rotation = rotation;
    spec.degrees = degrees;
    return spec;
  };

  expect(!Augmentations{}.any() && !with(0, 0, 0, 0.5, 0.0).any() && with(0, 0.1, 0, 0).any() &&
             with(0, 0, 0, 0.5, 1.0).any(),
         "an augmentation counts as on when its probability is above zero - a rotation, when "
         "its angle is too");
  expect(Augmenter(Augmentations{}, 1)(x, 0, 0).equal(x),
         "no augmentation leaves the batch alone" + on);
  expect(Augmenter(with(1, 0, 0, 0), 1)(x, 0, 0).equal(x.flip({3})),
         "hflip at p=1 mirrors every sample left to right" + on);
  expect(Augmenter(with(0, 1, 0, 0), 1)(x, 0, 0).equal(x.flip({2})),
         "vflip at p=1 turns every sample upside down" + on);
  expect(Augmenter(with(1, 1, 0, 0), 1)(x, 0, 0).equal(x.flip({2, 3})),
         "both flips at p=1 do both" + on);

  // Half of the samples, and the others bit for bit.
  {
    const Augmenter half(with(0.5, 0, 0, 0), 7);
    int flipped = 0;
    int untouched = 0;
    for (std::uint64_t batch = 0; batch < 10; ++batch) {
      const torch::Tensor out = half(x, 2, batch);
      for (std::int64_t i = 0; i < x.size(0); ++i) {
        flipped += out[i].equal(x[i].flip({2})) ? 1 : 0;  // one sample: (C, H, W)
        untouched += out[i].equal(x[i]) ? 1 : 0;
      }
    }
    expect(flipped + untouched == 320 && flipped > 120 && flipped < 200,
           std::format("hflip at p=0.5 mirrors about half and leaves the rest bit for bit ({} "
                       "mirrored, {} untouched of 320){}", flipped, untouched, on));
    const torch::Tensor first = half(x, 2, 0);
    expect(first.equal(half(x, 2, 0)), "the same seed, epoch and batch choose the same" + on);
    expect(!first.equal(half(x, 2, 1)) && !first.equal(half(x, 3, 0)) &&
               !first.equal(Augmenter(with(0.5, 0, 0, 0), 8)(x, 2, 0)),
           "another batch, another epoch and another seed choose otherwise" + on);
    // One augmentation switched on does not change what another chooses.
    expect(Augmenter(with(0.5, 1, 0, 0), 7)(x, 2, 0).equal(first.flip({2})),
           "switching vflip on leaves hflip's choices as they were" + on);
  }

  // Quarter turns: each sample by one, two or three, all three about as often.
  {
    const Augmenter turner(with(0, 0, 1, 0), 3);
    std::array<int, 3> by_turns{};
    int matched = 0;
    for (std::uint64_t batch = 0; batch < 6; ++batch) {
      const torch::Tensor out = turner(x, 0, batch);
      for (std::int64_t i = 0; i < x.size(0); ++i) {
        for (int k = 1; k <= 3; ++k) {
          if (out[i].equal(torch::rot90(x[i], k, {1, 2}))) {
            ++by_turns[static_cast<std::size_t>(k - 1)];
            ++matched;
          }
        }
      }
    }
    expect(matched == 192 && by_turns[0] > 40 && by_turns[1] > 40 && by_turns[2] > 40,
           std::format("rot90 at p=1 turns every sample by one, two or three quarter turns ({}, "
                       "{} and {} of 192){}", by_turns[0], by_turns[1], by_turns[2], on));
    const torch::Tensor out = Augmenter(with(0, 0, 0.75, 0), 3)(x, 0, 0);
    int upright = 0;
    for (std::int64_t i = 0; i < x.size(0); ++i) {
      upright += out[i].equal(x[i]) ? 1 : 0;
    }
    expect(upright >= 2 && upright <= 16,
           std::format("rot90 at p=0.75 leaves about a quarter upright ({} of 32){}", upright, on));
    expect_invalid([&] { (void)turner(ramp(2, 1, 6, 10), 0, 0); }, "square",
                   "rot90 on an input that is not square" + on);
  }

  // Rotation by an angle, against the turns and flips it must equal.
  {
    const auto angles = [](std::vector<float> degrees) {
      return torch::tensor(degrees, torch::kFloat32);
    };
    const auto apart = [](const torch::Tensor& a, const torch::Tensor& b) {
      return (a - b).abs().max().item<double>();
    };
    const torch::Tensor four = x.narrow(0, 0, 4);
    const torch::Tensor turned = Augmenter::rotate(four, angles({0.0F, 90.0F, 180.0F, 270.0F}));
    const double worst = std::max(
        std::max(apart(turned[0], four[0]), apart(turned[1], torch::rot90(four[1], 1, {1, 2}))),
        std::max(apart(turned[2], four[2].flip({1, 2})),
                 apart(turned[3], torch::rot90(four[3], 3, {1, 2}))));
    expect(worst < 1e-4,
           std::format("each sample is rotated by its own angle, counter-clockwise: 0, 90, 180 "
                       "and 270 degrees are the quarter turns to {:.2g}{}", worst, on));
    expect(apart(Augmenter::rotate(four, angles({-90.0F, 360.0F, -180.0F, 0.0F}))[0],
                 torch::rot90(four[0], 3, {1, 2})) < 1e-4,
           "a negative angle turns clockwise" + on);
    const torch::Tensor wide = ramp(2, 1, 6, 10);
    expect(apart(Augmenter::rotate(wide, angles({180.0F, 0.0F}))[0], wide[0].flip({1, 2})) < 1e-4 &&
               apart(Augmenter::rotate(wide, angles({180.0F, 0.0F}))[1], wide[1]) < 1e-4,
           "an input that is not square turns about its centre too" + on);
    // A plane x + 3y is another plane after a rotation, and bilinear sampling
    // reads a plane exactly: away from the edges the value at a point is the
    // original's at that point turned by the angle - in pixels, so that an
    // input that is not square is turned, not sheared.
    {
      const std::int64_t rows = 6;
      const std::int64_t cols = 10;
      const torch::Tensor xs = (torch::arange(cols, torch::kFloat32) - 4.5).reshape({1, cols});
      const torch::Tensor ys = (torch::arange(rows, torch::kFloat32) - 2.5).reshape({rows, 1});
      const torch::Tensor plane = (xs + 3.0 * ys).reshape({1, 1, rows, cols}).to(device);
      const double theta = 30.0 * std::numbers::pi / 180.0;
      const torch::Tensor expected = (std::cos(theta) * xs - std::sin(theta) * ys) +
                                     3.0 * (std::sin(theta) * xs + std::cos(theta) * ys);
      const torch::Tensor got = Augmenter::rotate(plane, angles({30.0F}))[0][0].cpu();
      // Rows 2-3 and columns 3-6: what they read from lies inside the input.
      const double off = apart(got.narrow(0, 2, 2).narrow(1, 3, 4),
                               expected.narrow(0, 2, 2).narrow(1, 3, 4));
      expect(off < 1e-4,
             std::format("a 6x10 input turned by 30 degrees is turned, not sheared (worst gap "
                         "{:.2g}){}", off, on));
    }
    const torch::Tensor white = torch::ones({1, 1, 8, 8}, torch::kFloat32).to(device);
    const torch::Tensor tilted = Augmenter::rotate(white, angles({45.0F}));
    expect(tilted[0][0][0][0].item<double>() == 0.0 &&
               std::abs(tilted[0][0][3][3].item<double>() - 1.0) < 1e-5 &&
               std::abs(tilted[0][0][4][4].item<double>() - 1.0) < 1e-5,
           "a rotation by 45 degrees keeps the centre and fills the uncovered corners with zeros" +
               on);
    expect_invalid([&] { (void)Augmenter::rotate(four, angles({1.0F, 2.0F})); }, "one angle",
                   "a rotation without an angle for every sample" + on);

    const Augmenter rotator(with(0, 0, 0, 0.5, 30.0), 5);
    const torch::Tensor out = rotator(x, 1, 0);
    int untouched = 0;
    for (std::int64_t i = 0; i < x.size(0); ++i) {
      untouched += out[i].equal(x[i]) ? 1 : 0;
    }
    expect(untouched >= 6 && untouched <= 26 && out.dtype() == torch::kFloat32 &&
               out.isfinite().all().item<bool>(),
           std::format("rotation at p=0.5 leaves the samples it does not pick bit for bit ({} of "
                       "32){}", untouched, on));
    expect(Augmenter(with(0, 0, 0, 1.0, 0.0), 5)(x, 1, 0).equal(x),
           "a rotation within 0 degrees changes nothing" + on);
    // The angles lie on both sides of zero, within the limit. Each sample's
    // is read back from a plane x: turned, its slope down a column is the
    // angle's sine.
    {
      const torch::Tensor across =
          (torch::arange(8, torch::kFloat32) - 3.5).reshape({1, 1, 1, 8});
      const torch::Tensor planes = across.expand({32, 1, 8, 8}).contiguous().to(device);
      const torch::Tensor tilted_planes =
          Augmenter(with(0, 0, 0, 1.0, 30.0), 5)(planes, 0, 0).cpu();
      int clockwise = 0;
      int counter = 0;
      double widest = 0.0;
      for (std::int64_t i = 0; i < 32; ++i) {
        const double sine =
            tilted_planes[i][0][3][4].item<double>() - tilted_planes[i][0][4][4].item<double>();
        const double degrees =
            std::asin(std::clamp(sine, -1.0, 1.0)) * 180.0 / std::numbers::pi;
        (degrees < 0.0 ? clockwise : counter) += 1;
        widest = std::max(widest, std::abs(degrees));
      }
      expect(clockwise >= 8 && counter >= 8 && widest <= 30.0 + 1e-3 && widest > 20.0,
             std::format("rotation within 30 degrees turns samples either way and none "
                         "further ({} clockwise, {} counter-clockwise, the widest by {:.1f}){}",
                         clockwise, counter, widest, on));
    }
  }
  expect(x.equal(kept), "the batch that was handed in is left as it was" + on);

  expect_invalid([&] { Augmenter bad(with(1.5, 0, 0, 0), 1); }, "'hflip'",
                 "a probability above 1");
  expect_invalid([&] { Augmenter bad(with(0, 0, -0.1, 0), 1); }, "'rot90'",
                 "a probability below 0");
  expect_invalid([&] { Augmenter bad(with(0, 0, 0, 0.5, 200.0), 1); }, "degrees",
                 "an angle above 180");
}

// ---- a trainer's parts: averaged weights, freezing, a fresh final layer, weights -------

const ckpt::Array& array_named(const std::vector<ckpt::Array>& arrays, const std::string& name) {
  for (const ckpt::Array& array : arrays) {
    if (array.name == name) {
      return array;
    }
  }
  throw std::runtime_error("no array named " + name);
}

std::vector<float> floats_of(const ckpt::Array& array) {
  std::vector<float> values(array.data.size() / sizeof(float));
  std::memcpy(values.data(), array.data.data(), values.size() * sizeof(float));
  return values;
}

bool same_arrays(const std::vector<ckpt::Array>& a, const std::vector<ckpt::Array>& b) {
  if (a.size() != b.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].name != b[i].name || a[i].shape != b[i].shape || a[i].data != b[i].data) {
      return false;
    }
  }
  return true;
}

void run_trainer(const fs::path& fixtures) {
  const data::SnippetFile file = data::SnippetFile::open(to_utf8(fixtures / "train_mined.h5"));
  // 96 training rows of every class: three batches of 32.
  std::vector<std::int64_t> rows;
  std::vector<std::int32_t> labels;
  {
    const std::vector<std::int64_t> all = file.split_rows(data::Split::train);
    for (std::size_t i = 0; i < all.size() && rows.size() < 96; i += 7) {
      rows.push_back(all[i]);
      labels.push_back(file.labels()[static_cast<std::size_t>(all[i])]);
    }
  }
  expect(rows.size() == 96, "the trainer's checks have 96 rows to train on");
  const auto options_with = [](std::uint64_t seed) {
    engine::TrainerOptions options;
    options.arch = "tiny";  // what these checks need of a network is in tiny too, 100x faster
    options.input_height = 32;
    options.input_width = 32;
    options.device = "cpu";
    options.batch_size = 32;
    options.threads = 2;
    options.lr = 1e-3;
    options.seed = seed;
    return options;
  };
  std::vector<float> difficulty(rows.size());
  // One step: a pass over one batch.
  const auto step = [&](engine::Trainer& trainer, std::size_t batch) {
    return trainer.train_epoch(std::span(rows).subspan(batch * 32, 32),
                               std::span(labels).subspan(batch * 32, 32),
                               std::span(difficulty).subspan(batch * 32, 32));
  };
  const auto worst_gap = [](const std::vector<float>& got, const std::vector<double>& want) {
    double worst = got.size() == want.size() ? 0.0 : std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
      worst = std::max(worst, std::abs(got[i] - want[i]) / (1e-3 + std::abs(want[i])));
    }
    return worst;
  };

  // ---- averaged weights: the first update copies, update n keeps
  // min(decay, (1 + n) / (10 + n)) of the average.
  for (const double decay : {0.999, 0.1}) {
    engine::Trainer trainer(file, options_with(4));
    trainer.enable_ema(decay);
    expect(trainer.ema() && trainer.ema_updates() == 0 &&
               same_arrays(trainer.model_state(), trainer.raw_model_state()),
           "weight averaging starts at the weights themselves");
    double worst = 0.0;
    bool counters = true;
    for (const std::string name : {"fc.weight", "layer1.0.conv1.weight", "bn1.running_var"}) {
      engine::Trainer fresh(file, options_with(4));
      fresh.enable_ema(decay);
      std::vector<double> average;
      for (int n = 0; n < 4; ++n) {
        (void)step(fresh, static_cast<std::size_t>(n % 3));
        const std::vector<float> raw = floats_of(array_named(fresh.raw_model_state(), name));
        if (n == 0) {
          average.assign(raw.begin(), raw.end());
        } else {
          const double keep = std::min(decay, (1.0 + n) / (10.0 + n));
          for (std::size_t i = 0; i < raw.size(); ++i) {
            average[i] = keep * average[i] + (1.0 - keep) * raw[i];
          }
        }
        worst = std::max(worst,
                         worst_gap(floats_of(array_named(fresh.model_state(), name)), average));
        counters = counters && fresh.ema_updates() == n &&
                   array_named(fresh.model_state(), "bn1.num_batches_tracked").data ==
                       array_named(fresh.raw_model_state(), "bn1.num_batches_tracked").data;
      }
    }
    expect(worst < 1e-4 && counters,
           std::format("decay {}: the average follows min(decay, (1 + n) / (10 + n)) for "
                       "weights and running statistics, the step counters are copied (worst "
                       "relative gap {:.2g})", decay, worst));

    // What is validated and saved is the average.
    for (int n = 0; n < 3; ++n) {
      (void)step(trainer, static_cast<std::size_t>(n));
    }
    const std::vector<ckpt::Array> averaged = trainer.model_state();
    const std::vector<ckpt::Array> raw = trainer.raw_model_state();
    const std::vector<float> with_average = trainer.predict(rows);
    engine::Trainer plain(file, options_with(4));
    plain.load_model(averaged);
    const double same = max_abs_difference(with_average, plain.predict(rows));
    plain.load_model(raw);
    const double other = max_abs_difference(with_average, plain.predict(rows));
    expect(same < 1e-6 && other > 1e-4,
           std::format("decay {}: predictions come from the averaged weights ({:.2g} from a "
                       "network holding them, {:.2g} from the trained ones)", decay, same, other));

    // Put back as a checkpoint saved them, averaging carries on.
    engine::Trainer restored(file, options_with(9));
    restored.enable_ema(decay);
    restored.load_averaged(averaged, raw, trainer.ema_updates());
    expect(same_arrays(restored.model_state(), averaged) &&
               same_arrays(restored.raw_model_state(), raw) &&
               restored.ema_updates() == trainer.ema_updates(),
           std::format("decay {}: both sets of weights and the update count are restored", decay));
    restored.load_model(raw);
    expect(same_arrays(restored.model_state(), raw) && restored.ema_updates() == 0,
           "loading plain weights starts the average over from them");
    trainer.disable_ema();
    expect(!trainer.ema() && same_arrays(trainer.model_state(), raw),
           "with averaging switched off the trained weights are the model");
  }
  expect_invalid([&] { engine::Trainer(file, options_with(1)).enable_ema(1.0); }, "(0, 1)",
                 "an averaging decay of 1");

  // ---- a frozen backbone: only the final layer moves; batch normalisation
  // still follows the data.
  {
    engine::Trainer trainer(file, options_with(5));
    const std::int64_t final_layer = 64 * 4 + 4;  // tiny's last stage is 64 wide; 4 classes
    expect(trainer.backbone_parameter_count() == trainer.parameter_count() - final_layer,
           "the backbone is everything but the final layer");
    trainer.set_backbone_trainable(false);
    const std::vector<ckpt::Array> before = trainer.model_state();
    (void)step(trainer, 0);
    (void)step(trainer, 1);
    const std::vector<ckpt::Array> frozen = trainer.model_state();
    int moved_weights = 0;
    int moved_statistics = 0;
    int statistics = 0;
    for (std::size_t i = 0; i < before.size(); ++i) {
      const std::string& name = before[i].name;
      const bool statistic = name.find("running_") != std::string::npos ||
                             name.find("num_batches_tracked") != std::string::npos;
      if (name.starts_with("fc.")) {
        continue;
      }
      statistics += statistic ? 1 : 0;
      (statistic ? moved_statistics : moved_weights) += before[i].data != frozen[i].data ? 1 : 0;
    }
    expect(moved_weights == 0 &&
               array_named(before, "fc.weight").data != array_named(frozen, "fc.weight").data &&
               array_named(before, "fc.bias").data != array_named(frozen, "fc.bias").data,
           std::format("frozen: the final layer trains, {} tensors before it moved", moved_weights));
    expect(statistics > 0 && moved_statistics == statistics,
           std::format("frozen: batch normalisation still follows the data ({} of its {} "
                       "statistics moved)",
                       moved_statistics, statistics));
    trainer.set_backbone_trainable(true);
    (void)step(trainer, 2);
    expect(array_named(trainer.model_state(), "conv1.weight").data !=
               array_named(frozen, "conv1.weight").data,
           "unfrozen: the first convolution trains again");

    // A fresh optimizer is what a new trainer starts with.
    expect(!same_arrays(trainer.training_state(),
                        engine::Trainer(file, options_with(5)).training_state()),
           "an optimizer that has stepped holds moments");
    trainer.reset_optimizer();
    expect(same_arrays(trainer.training_state(),
                       engine::Trainer(file, options_with(5)).training_state()),
           "a reset optimizer is a new one: no moments, no steps");
  }

  // ---- a fresh final layer depends on the seed alone
  {
    engine::Trainer a(file, options_with(6));
    engine::Trainer b(file, options_with(6));
    (void)step(b, 0);
    const std::vector<float> trained = floats_of(array_named(b.model_state(), "fc.weight"));
    a.reinit_classifier();
    b.reinit_classifier();
    const std::vector<float> fresh = floats_of(array_named(a.model_state(), "fc.weight"));
    const std::vector<float> bias = floats_of(array_named(a.model_state(), "fc.bias"));
    expect(fresh == floats_of(array_named(b.model_state(), "fc.weight")) &&
               max_abs_difference(fresh, trained) > 1e-3,
           "a fresh final layer is the same whatever the run did before, and is not the old one");
    expect(std::all_of(bias.begin(), bias.end(), [](float v) { return v == 0.0F; }),
           "a fresh final layer has a zero bias");
    engine::Trainer c(file, options_with(7));
    c.reinit_classifier();
    expect(fresh != floats_of(array_named(c.model_state(), "fc.weight")),
           "another seed gives another fresh final layer");
  }

  // ---- per-sample weights. At a learning rate of zero every pass meets the
  // same network, and a sample's loss follows from the probability the pass
  // reports for it: -(1 - p)^2 log p at the default gamma, every class
  // weighing 1.
  {
    engine::Trainer trainer(file, options_with(8));
    trainer.set_lr(0.0);
    const std::vector<double> even(4, 1.0);
    trainer.set_class_weights(even);
    const engine::TrainPass plain = trainer.train_epoch(rows, labels, difficulty);
    std::vector<double> losses(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const double d = difficulty[i];
      losses[i] = -d * d * std::log(1.0 - d);
    }
    const auto expected = [&](const std::vector<float>& weights) {
      double total = 0.0;
      for (std::size_t batch = 0; batch < 3; ++batch) {
        double weighted = 0.0;
        double sum = 0.0;
        for (std::size_t i = batch * 32; i < batch * 32 + 32; ++i) {
          const double weight = weights.empty() ? 1.0 : weights[i];
          weighted += weight * losses[i];
          sum += weight;
        }
        total += 32.0 * weighted / sum;
      }
      return total / 96.0;
    };
    expect(plain.samples == 96 && std::abs(plain.loss - expected({})) < 1e-4 * plain.loss,
           std::format("unweighted, the pass's loss is the mean of the samples' losses ({:.6f} "
                       "against {:.6f})", plain.loss, expected({})));
    std::vector<float> weights(rows.size());
    for (std::size_t i = 0; i < weights.size(); ++i) {
      weights[i] = labels[i] == 3 ? 1.0F : (i % 3 == 0 ? 0.0F : (i % 3 == 1 ? 0.2F : 0.8F));
    }
    engine::PassOptions pass;
    pass.sample_weights = weights;
    const engine::TrainPass weighted = trainer.train_epoch(rows, labels, difficulty, pass);
    // The weights must move the loss by several times the tolerance, or the
    // check could not tell weighted from unweighted.
    expect(std::abs(weighted.loss - expected(weights)) < 1e-4 * weighted.loss &&
               std::abs(weighted.loss - plain.loss) > 5e-4 * plain.loss,
           std::format("weighted, each batch's loss is the weighted mean of its samples' "
                       "({:.6f} against {:.6f}; unweighted {:.6f})", weighted.loss,
                       expected(weights), plain.loss));
    std::vector<float> tripled = weights;
    for (float& weight : tripled) {
      weight *= 3.0F;
    }
    pass.sample_weights = tripled;
    const engine::TrainPass scaled = trainer.train_epoch(rows, labels, difficulty, pass);
    expect(std::abs(scaled.loss - weighted.loss) < 1e-5 * weighted.loss,
           "weights three times as large give the same loss");
    pass.sample_weights = std::span(weights).first(10);
    expect_invalid([&] { (void)trainer.train_epoch(rows, labels, difficulty, pass); },
                   "one weight per row", "weights for some of the rows");
  }

  // ---- augmentations reach the network, chosen by the epoch's number
  {
    engine::TrainerOptions options = options_with(8);
    options.augment.hflip = 0.5;
    options.augment.rot90 = 0.75;
    engine::Trainer trainer(file, options);
    trainer.set_lr(0.0);
    std::vector<float> first(rows.size());
    std::vector<float> again(rows.size());
    std::vector<float> other(rows.size());
    engine::PassOptions pass;
    pass.epoch = 3;
    (void)trainer.train_epoch(rows, labels, first, pass);
    (void)trainer.train_epoch(rows, labels, again, pass);
    pass.epoch = 4;
    (void)trainer.train_epoch(rows, labels, other, pass);
    engine::Trainer plain(file, options_with(8));
    plain.set_lr(0.0);
    (void)plain.train_epoch(rows, labels, difficulty);
    expect(first == again && max_abs_difference(first, other) > 1e-4 &&
               max_abs_difference(first, difficulty) > 1e-4,
           "a pass is augmented the same way for the same epoch, otherwise for another, and "
           "not at all without augmentations");

    const data::SnippetFile tall = data::SnippetFile::open(to_utf8(fixtures / "model_rgb8_native.h5"));
    engine::TrainerOptions uneven = options_with(1);
    uneven.input_height = 40;
    uneven.input_width = 36;
    uneven.augment.rot90 = 0.75;
    expect_invalid([&] { engine::Trainer refused(tall, uneven); }, "square input",
                   "rot90 for a network input that is not square");
    uneven.augment.rot90 = 0.0;
    uneven.augment.rotation = 2.0;
    expect_invalid([&] { engine::Trainer refused(tall, uneven); }, "'rotation'",
                   "an augmentation probability of 2");
  }
}

}  // namespace

// ---- PyTorch's own files ---------------------------------------------------------------

const ckpt::Array* find_array(const std::vector<ckpt::Array>& arrays, std::string_view name) {
  const auto found = std::find_if(arrays.begin(), arrays.end(),
                                  [name](const ckpt::Array& a) { return a.name == name; });
  return found == arrays.end() ? nullptr : &*found;
}

bool same_array(const ckpt::Array& a, const ckpt::Array& b) {
  return a.shape == b.shape && a.type == b.type && a.data == b.data;
}

// The array's elements as doubles; empty when it is not there or not of the
// type and shape named.
std::vector<double> values_of(const std::vector<ckpt::Array>& arrays, std::string_view name,
                              ckpt::ElementType type, const std::vector<std::int64_t>& shape) {
  const ckpt::Array* const array = find_array(arrays, name);
  if (array == nullptr || array->type != type || array->shape != shape) {
    return {};
  }
  std::vector<double> values(static_cast<std::size_t>(array->elements()));
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (type == ckpt::ElementType::float32) {
      float value = 0.0F;
      std::memcpy(&value, array->data.data() + i * sizeof value, sizeof value);
      values[i] = value;
    } else {
      std::int64_t value = 0;
      std::memcpy(&value, array->data.data() + i * sizeof value, sizeof value);
      values[i] = static_cast<double>(value);
    }
  }
  return values;
}

// Writes a network's state the way LibTorch saves a dictionary of tensors,
// which torch.load reads: the format's other writer, beside Python's torch.save.
void save_state_dict(const fs::path& path, const std::vector<ckpt::Array>& arrays,
                     const std::string& prefix = {}, const std::string& under = {}) {
  c10::Dict<std::string, torch::Tensor> dict;
  for (const ckpt::Array& array : arrays) {
    const torch::Tensor tensor =
        torch::from_blob(const_cast<std::byte*>(array.data.data()), array.shape,
                         array.type == ckpt::ElementType::float32 ? torch::kFloat32 : torch::kInt64)
            .clone();
    dict.insert(prefix + array.name, tensor);
  }
  torch::IValue root(dict);
  if (!under.empty()) {
    c10::impl::GenericDict outer(c10::StringType::get(), c10::AnyType::get());
    outer.insert(std::string("epoch"), std::int64_t{12});
    outer.insert(under, dict);
    root = torch::IValue(outer);
  }
  const std::vector<char> bytes = torch::pickle_save(root);
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!stream) {
    throw std::runtime_error("cannot write " + to_utf8(path));
  }
}

// Writes the archive `source` anew, record by record. `byte_order`, when not
// empty, becomes its byte order mark; `edit_pickle` may change the pickle.
// This makes the files no writer of the format produces.
void rewrite_archive(const fs::path& source, const fs::path& target,
                     const std::string& byte_order,
                     const std::function<void(std::string&)>& edit_pickle = {}) {
  std::ifstream in(source, std::ios::binary);
  caffe2::serialize::PyTorchStreamReader reader(&in);
  std::ofstream out(target, std::ios::binary | std::ios::trunc);
  caffe2::serialize::PyTorchStreamWriter writer(
      [&out](const void* data, std::size_t size) -> std::size_t {
        if (data == nullptr) {
          out.seekp(static_cast<std::streamoff>(size), std::ios::cur);
        } else {
          out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
        }
        return out ? size : 0;
      });
  for (const std::string& name : reader.getAllRecords()) {
    // The writer adds a version and an identifier of its own.
    if (name == "version" || name == ".data/serialization_id" ||
        (name == "byteorder" && !byte_order.empty())) {
      continue;
    }
    const auto record = reader.getRecord(name);
    std::string bytes(static_cast<const char*>(std::get<0>(record).get()), std::get<1>(record));
    if (name == "data.pkl" && edit_pickle) {
      edit_pickle(bytes);
    }
    writer.writeRecord(name, bytes.data(), bytes.size());
  }
  if (!byte_order.empty()) {
    writer.writeRecord("byteorder", byte_order.data(), byte_order.size());
  }
  writer.writeEndOfFile();
  out.close();
  if (!out) {
    throw std::runtime_error("cannot write " + to_utf8(target));
  }
}

void run_torch_files(const fs::path& fixtures) {
  const auto file = [&](const std::string& name) {
    return to_utf8(fixtures / mic::util::to_path(name));
  };
  const fs::path scratch = fixtures / "engine_out";
  std::error_code ignored;
  fs::remove_all(scratch, ignored);
  fs::create_directories(scratch);

  // -- A file laid out like torchvision's ResNet-18 (written by LibTorch's
  //    torch.save): the weights file the kit wrote from the same tensors is
  //    what must be read from it here.
  const std::string pth = file("random_resnet18.pth");
  const std::string converted_path = file("random_resnet18.weights.h5");
  const ckpt::Checkpoint converted = ckpt::load(converted_path);
  try {
    const ckpt::Checkpoint read = engine::read_torch_weights(pth);
    expect(read.kind == ckpt::Kind::weights && read.meta.arch == "resnet18" &&
               read.meta.outputs == 1000 && read.meta.in_channels == 3 && !read.selftest,
           "torchvision layout: a weights file's contents for resnet18, 1000 outputs, 3 bands");
    expect(Json::parse(read.meta.extra).value("source", "") == "random_resnet18.pth",
           "torchvision layout: the file's name is kept as the source");
    expect(read.model.size() == converted.model.size() && read.model.size() == 122,
           std::format("torchvision layout: 122 tensors, as in the converted file (read {})",
                       read.model.size()));
    std::size_t same = 0;
    std::size_t counters = 0;
    for (const ckpt::Array& want : converted.model) {
      const ckpt::Array* const got = find_array(read.model, want.name);
      same += got != nullptr && same_array(*got, want) ? 1 : 0;
      if (want.name.ends_with(".num_batches_tracked")) {
        const std::vector<double> steps =
            values_of(read.model, want.name, ckpt::ElementType::int64, {});
        counters += steps.size() == 1 && steps[0] == 0.0 ? 1 : 0;
      }
    }
    expect(same == converted.model.size(),
           std::format("torchvision layout: every tensor bit for bit the weights file's ({} of {})",
                       same, converted.model.size()));
    expect(counters == 20,
           std::format("torchvision layout: the 20 step counters the file lacks are zeros ({})",
                       counters));
    try {
      engine::check_fit(read);
      expect(true, "torchvision layout: fits");
    } catch (const std::exception& error) {
      expect(false, std::string("torchvision layout: does not fit resnet18: ") + error.what());
    }
    const ckpt::Checkpoint through = engine::load_weights(pth);
    expect(through.model.size() == read.model.size() && through.meta.arch == "resnet18",
           "load_weights reads a PyTorch file");
  } catch (const std::exception& error) {
    expect(false, std::string("torchvision layout: ") + error.what());
  }
  expect(engine::is_torch_file(pth) && !engine::is_torch_file(converted_path) &&
             !engine::is_torch_file(file("no_such_file.pth")) &&
             engine::is_torch_file(file("torch_legacy.pth")),
         "is_torch_file: PyTorch's two containers, not an HDF5 file, not a missing file");
  {
    const ckpt::Checkpoint through = engine::load_weights(converted_path);
    expect(through.kind == ckpt::Kind::weights && through.selftest.has_value() &&
               through.model.size() == 122,
           "load_weights reads a .weights.h5 as before");
  }

  // -- A state dict inside a larger checkpoint, in each pickle protocol: the
  //    values follow the formulas of write_torch_cases.
  for (const int protocol : {2, 4, 5}) {
    const std::string name = std::format("torch_nested_p{}.pth", protocol);
    const std::string label = std::format("nested, protocol {}", protocol);
    try {
      const ckpt::Checkpoint read = engine::read_torch_weights(file(name));
      const std::vector<ckpt::Array>& model = read.model;
      expect(read.meta.arch == "resnet18" && read.meta.outputs == 4 && read.meta.in_channels == 3,
             label + ": resnet18 by its names, 4 outputs, 3 bands");
      std::vector<std::string> names;
      for (const ckpt::Array& array : model) {
        names.push_back(array.name);
      }
      std::sort(names.begin(), names.end());
      const std::vector<std::string> want_names{
          "bn1.num_batches_tracked",          "bn1.running_mean",
          "bn1.running_var",                  "conv1.weight",
          "fc.bias",                          "fc.weight",
          "layer1.0.bn1.num_batches_tracked", "layer1.0.bn1.running_mean",
          "layer1.0.conv1.weight"};
      expect(names == want_names,
             label + ": the names without their module. prefix, one counter added");

      const auto f32 = ckpt::ElementType::float32;
      std::vector<double> ramp(54);
      for (std::size_t i = 0; i < ramp.size(); ++i) {
        ramp[i] = static_cast<double>(i);
      }
      expect(values_of(model, "conv1.weight", f32, {2, 3, 3, 3}) == ramp,
             label + ": a float32 tensor");
      expect(values_of(model, "bn1.running_mean", f32, {2}) == std::vector<double>{0.5, -1.5},
             label + ": a vector");
      expect(values_of(model, "bn1.running_var", f32, {2}) == std::vector<double>{2.0, 3.0},
             label + ": half precision comes out as float32");
      expect(values_of(model, "bn1.num_batches_tracked", ckpt::ElementType::int64, {}) ==
                 std::vector<double>{7.0},
             label + ": a step counter that is in the file keeps its value");
      expect(values_of(model, "layer1.0.bn1.num_batches_tracked", ckpt::ElementType::int64, {}) ==
                 std::vector<double>{0.0},
             label + ": one that is not is added as zero");
      expect(values_of(model, "layer1.0.conv1.weight", f32, {2, 2, 1, 1}) ==
                 std::vector<double>(4, 7.0),
             label + ": a Parameter");
      // base[1].t() of arange(24).reshape(2, 3, 4): element (i, j) is
      // 12 + 4 j + i, read through strides (1, 4) from offset 12.
      std::vector<double> turned;
      for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 3; ++j) {
          turned.push_back(12.0 + 4.0 * j + i);
        }
      }
      expect(values_of(model, "fc.weight", f32, {4, 3}) == turned,
             label + ": a double-precision view that is not contiguous, as float32");
      expect(values_of(model, "fc.bias", f32, {4}) == std::vector<double>{0.0, 1.0, 2.0, 3.0},
             label + ": a second view of the same storage");
      expect_format_error([&] { engine::check_fit(read); }, "do not fit",
                          label + ": tensors of the wrong shapes do not fit the network");
    } catch (const std::exception& error) {
      expect(false, label + ": " + error.what());
    }
  }

  // -- Files LibTorch wrote: the three networks are told apart by their
  //    names, and every tensor comes back.
  struct Written {
    engine::Arch arch;
    const char* name;
    std::int64_t outputs;
    int bands;
    const char* prefix;
    const char* under;
  };
  const std::array<Written, 4> written{{
      {engine::Arch::resnet18, "resnet18", 7, 3, "", ""},
      {engine::Arch::resnet34, "resnet34", 5, 4, "module.", ""},
      {engine::Arch::resnet50, "resnet50", 3, 1, "", "model_state_dict"},
      {engine::Arch::resnet50, "resnet50", 9, 3, "module.", "model"},
  }};
  for (const Written& item : written) {
    const std::string label =
        std::format("written by LibTorch, {}{}{}", item.name, *item.prefix ? ", module." : "",
                    *item.under ? std::format(", under {}", item.under) : "");
    try {
      torch::manual_seed(11);
      engine::ResNet network(item.arch, item.outputs, item.bands);
      const std::vector<ckpt::Array> state = engine::export_state(*network);
      // A name outside ASCII: the file is opened by its UTF-8 path.
      const fs::path target =
          scratch / mic::util::to_path(std::format("gewichte_\xc3\xa4_{}_{}.pth", item.name,
                                                   item.outputs));
      save_state_dict(target, state, item.prefix, item.under);
      const ckpt::Checkpoint read = engine::read_torch_weights(to_utf8(target));
      expect(read.meta.arch == item.name && read.meta.outputs == item.outputs &&
                 read.meta.in_channels == item.bands,
             label + ": the network, its outputs and its bands");
      std::size_t same = 0;
      for (const ckpt::Array& want : state) {
        const ckpt::Array* const got = find_array(read.model, want.name);
        same += got != nullptr && same_array(*got, want) ? 1 : 0;
      }
      expect(same == state.size() && read.model.size() == state.size(),
             std::format("{}: every tensor bit for bit ({} of {})", label, same, state.size()));
      try {
        engine::check_fit(read);
        expect(true, label + ": fits");
      } catch (const std::exception& error) {
        expect(false, label + ": does not fit: " + error.what());
      }
    } catch (const std::exception& error) {
      expect(false, label + ": " + error.what());
    }
  }

  // -- What must be refused, each naming the file.
  struct Refusal {
    std::string name;
    std::string file;
    std::string message;
  };
  // Half of a good file: the archive's directory, which sits at its end, is gone.
  const fs::path cut = scratch / "cut.pth";
  {
    std::ifstream source(fixtures / "torch_nested_p2.pth", std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(source)),
                                  std::istreambuf_iterator<char>());
    std::ofstream target(cut, std::ios::binary | std::ios::trunc);
    target.write(bytes.data(), static_cast<std::streamsize>(bytes.size() / 2));
  }
  const fs::path not_a_dict = scratch / "tensor_alone.pth";
  {
    const std::vector<char> bytes = torch::pickle_save(torch::IValue(torch::zeros({3})));
    std::ofstream target(not_a_dict, std::ios::binary | std::ios::trunc);
    target.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  }
  // A good file written anew by the test reads as it did - and with the mark
  // of a big-endian machine it is refused.
  const fs::path rewritten = scratch / "rewritten.pth";
  const fs::path big_endian = scratch / "big_endian.pth";
  try {
    rewrite_archive(fixtures / "torch_nested_p2.pth", rewritten, "little");
    rewrite_archive(fixtures / "torch_nested_p2.pth", big_endian, "big");
    const ckpt::Checkpoint first = engine::read_torch_weights(file("torch_nested_p2.pth"));
    const ckpt::Checkpoint again = engine::read_torch_weights(to_utf8(rewritten));
    std::size_t same = 0;
    for (const ckpt::Array& want : first.model) {
      const ckpt::Array* const got = find_array(again.model, want.name);
      same += got != nullptr && same_array(*got, want) ? 1 : 0;
    }
    expect(!first.model.empty() && same == first.model.size() &&
               again.model.size() == first.model.size(),
           std::format("a file written anew by the test: every tensor as in the file it was made "
                       "from ({} of {})",
                       same, first.model.size()));
  } catch (const std::exception& error) {
    expect(false, std::string("a file written anew by the test: ") + error.what());
  }
  // Two tensors under one name: no dictionary holds that, a pickle can. The
  // file is LibTorch's for the names aa and ab, with the second renamed.
  const fs::path pair = scratch / "pair.pth";
  const fs::path twice = scratch / "twice.pth";
  try {
    c10::Dict<std::string, torch::Tensor> two;
    two.insert("aa", torch::zeros({2}));
    two.insert("ab", torch::ones({2}));
    const std::vector<char> bytes = torch::pickle_save(torch::IValue(two));
    {
      std::ofstream target(pair, std::ios::binary | std::ios::trunc);
      target.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
    std::size_t renamed = 0;
    rewrite_archive(pair, twice, {}, [&renamed](std::string& pickle) {
      const std::string name{'X', '\x02', '\0', '\0', '\0', 'a', 'b'};  // a string of two bytes
      for (std::size_t at = pickle.find(name); at != std::string::npos;
           at = pickle.find(name, at + 1)) {
        pickle[at + name.size() - 1] = 'a';
        ++renamed;
      }
    });
    expect(renamed == 1,
           std::format("a name twice: the pickle held the name ab {} times, expected once", renamed));
  } catch (const std::exception& error) {
    expect(false, std::string("a name twice: ") + error.what());
  }
  // Pickles no writer makes, each in the place of a good archive's own.
  const auto crafted = [&](const char* name, const std::function<void(std::string&)>& edit) {
    const fs::path target = scratch / name;
    try {
      rewrite_archive(pair, target, {}, edit);
    } catch (const std::exception& error) {
      expect(false, std::format("{}: {}", name, error.what()));
    }
    return to_utf8(target);
  };
  constexpr std::size_t kDeep = 200'000;
  // Lists one inside the other: read with a stack of values, and freed with
  // a list of them - not with one call inside the other for each level.
  const std::string deep_lists = crafted("deep_lists.pth", [](std::string& pickle) {
    pickle = "\x80\x02" + std::string(kDeep, ']') + std::string(kDeep - 1, 'a') + ".";
  });
  // A tensor rebuilt by a function that is handed a tensor rebuilt by a
  // function, and so on: (function, None, (function, None, (...))).
  const std::string deep_rebuild = crafted("deep_rebuild.pth", [](std::string& pickle) {
    const std::string get{'h', '\0', 'N'};  // the function again, and None
    pickle = "\x80\x02" "ctorch._tensor\n_rebuild_from_type_v2\n";
    pickle += std::string{'q', '\0'};  // remembered as 0
    for (std::size_t i = 0; i < kDeep; ++i) {
      pickle += get;
    }
    pickle += ")" + std::string(kDeep, '\x87') + "R.";
  });
  // A tensor of 2^30 elements over the two its data holds, by a stride of 0.
  std::size_t stretched = 0;
  const std::string longer = crafted("longer_than_data.pth", [&stretched](std::string& pickle) {
    const std::string was{'(', 'K', '\x02', 't', '(', 'K', '\x01', 't'};  // shape (2,), stride (1,)
    const std::string now{'(', 'J', '\0', '\0', '\0', '\x40', 't', '(', 'K', '\0', 't'};
    if (const std::size_t at = pickle.find(was); at != std::string::npos) {
      pickle.replace(at, was.size(), now);
      ++stretched;
    }
  });
  expect(stretched == 1, "a tensor longer than its data: the pickle has no shape (2,) with "
                         "stride (1,) to change");
  const std::vector<Refusal> refusals{
      {"lists nested 200,000 deep", deep_lists, "does not hold a state dict"},
      {"a tensor rebuilt through 200,000 functions", deep_rebuild, "one inside the other"},
      {"a tensor longer than its data", longer, "more elements than its data holds"},
      {"the container of PyTorch before 1.6", file("torch_legacy.pth"), "older than 1.6"},
      {"a zip archive of something else", file("torch_other_zip.pth"), "torch.save"},
      {"a list", file("torch_list.pth"), "does not hold a state dict"},
      {"a dictionary without tensors", file("torch_no_state.pth"), "its keys: epoch, note"},
      {"tensors of another network", file("torch_not_resnet.pth"),
       "not the state dict of a ResNet"},
      {"a tensor by itself", to_utf8(not_a_dict), "does not hold a state dict"},
      {"a file from a big-endian machine", to_utf8(big_endian), "big-endian"},
      {"two tensors that are no network", to_utf8(pair), "not the state dict of a ResNet"},
      {"two tensors under one name", to_utf8(twice), "holds 'aa' twice"},
      {"half a file", to_utf8(cut), "torch.save"},
      {"an HDF5 file", converted_path, "not a file torch.save wrote"},
      {"a file that is not there", file("no_such_file.pth"), "not a file torch.save wrote"},
  };
  for (const Refusal& refusal : refusals) {
    expect_format_error([&] { (void)engine::read_torch_weights(refusal.file); }, refusal.message,
                        "refused: " + refusal.name);
    expect_format_error([&] { (void)engine::read_torch_weights(refusal.file); }, refusal.file,
                        "refused: " + refusal.name + ", naming the file");
  }
  fs::remove_all(scratch, ignored);
}

// ---- the cascade's detector ------------------------------------------------------------

// Bytes (height, width, bands) that vary across the image and between bands.
std::vector<std::uint8_t> pattern(std::int64_t height, std::int64_t width, std::int64_t bands,
                                  std::uint32_t salt) {
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(height * width * bands));
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<std::uint8_t>(((i * 2654435761U) + salt) >> 13);
  }
  return bytes;
}

void run_detector(const std::string& device) {
  const std::string on = " (" + device + ")";
  const auto options_of = [&](const std::string& arch, std::int64_t classes, std::int64_t bands,
                              std::uint64_t seed) {
    engine::DetectorOptions options;
    options.arch = arch;
    options.classes = classes;
    options.bands = bands;
    options.device = device;
    options.seed = seed;
    return options;
  };

  // ---- the layers, by name ----
  const engine::DetectorWidths tiny = engine::detector_widths("tiny");
  const engine::DetectorWidths resnet = engine::detector_widths("resnet18");
  expect(tiny.neck[0] == 32 && tiny.neck[1] == 32 && tiny.neck[2] == 32 && tiny.head == 16,
         "tiny's detector widths are 32, 32, 32 and 16");
  expect(resnet.neck[0] == 256 && resnet.neck[1] == 128 && resnet.neck[2] == 64 &&
             resnet.head == 64,
         "a ResNet's detector widths are 256, 128, 64 and 64");
  engine::Detector detector(options_of("tiny", 2, 3, 7));
  expect(detector.device() == device, "the detector runs where it is asked to" + on);
  expect(detector.in_channels() == 3, "three bands: three input channels" + on);
  const std::vector<ckpt::Array> state = detector.state();
  bool named = true;
  bool no_fc = true;
  for (const ckpt::Array& array : state) {
    named = named && (array.name.starts_with("backbone.") || array.name.starts_with("neck.") ||
                      array.name.starts_with("heat.") || array.name.starts_with("offset."));
    no_fc = no_fc && !array.name.starts_with("backbone.fc.");
  }
  expect(named, "every tensor is the backbone's, the neck's or a head's" + on);
  expect(no_fc, "the backbone has no final layer" + on);
  const auto shape_is = [&](const std::string& name, const std::vector<std::int64_t>& shape) {
    const ckpt::Array* array = find_array(state, name);
    expect(array != nullptr && array->shape == shape,
           std::format("{} has the shape cascade.md's table gives{}", name, on));
  };
  shape_is("backbone.conv1.weight", {8, 3, 7, 7});
  shape_is("neck.0.weight", {64, 32, 4, 4});  // transposed: (in, out, kh, kw)
  shape_is("neck.1.weight", {32});
  shape_is("neck.3.weight", {32, 32, 4, 4});
  shape_is("neck.6.weight", {32, 32, 4, 4});
  shape_is("heat.0.weight", {16, 32, 3, 3});
  shape_is("heat.2.weight", {2, 16, 1, 1});
  shape_is("offset.2.weight", {2, 16, 1, 1});
  expect(find_array(state, "neck.0.bias") == nullptr,
         "the transposed convolutions have no bias" + on);
  if (const ckpt::Array* bias = find_array(state, "heat.2.bias")) {
    const auto prior = static_cast<float>(-std::log(9.0));
    bool all = true;
    for (const float value : floats_of(*bias)) {
      all = all && value == prior;
    }
    expect(all, "the heat's bias starts at -log(9): a prior of 0.1" + on);
  } else {
    expect(false, "the detector has heat.2.bias" + on);
  }

  // ---- whole images: the grid, and the padding ----
  const std::vector<std::uint8_t> image = pattern(37, 50, 3, 1);
  const engine::Detector::Maps maps = detector.run(image, 37, 50);
  expect(maps.height == 10 && maps.width == 13, "a 37 x 50 image gives 10 x 13 cells" + on);
  expect(maps.heat.size() == 2U * 10 * 13 && maps.offset.size() == 2U * 10 * 13,
         "a map per class and two offsets, cell by cell" + on);
  expect(std::all_of(maps.heat.begin(), maps.heat.end(),
                     [](float v) { return v > 0.0F && v < 1.0F; }),
         "the heat is a sigmoid's" + on);
  std::vector<std::uint8_t> padded(64 * 64 * 3, 0);
  for (std::size_t y = 0; y < 37; ++y) {
    std::memcpy(padded.data() + y * 64 * 3, image.data() + y * 50 * 3, 50 * 3);
  }
  const engine::Detector::Maps whole = detector.run(padded, 64, 64);
  double worst = 0.0;
  for (std::int64_t c = 0; c < 2; ++c) {
    for (std::int64_t i = 0; i < 10; ++i) {
      for (std::int64_t j = 0; j < 13; ++j) {
        const auto at = static_cast<std::size_t>((c * 10 + i) * 13 + j);
        const auto there = static_cast<std::size_t>((c * 16 + i) * 16 + j);
        worst = std::max(
            {worst, std::abs(static_cast<double>(maps.heat[at]) - whole.heat[there]),
             std::abs(static_cast<double>(maps.offset[at]) - whole.offset[there])});
      }
    }
  }
  expect(worst < 1e-5, std::format("an image is padded with zeros to a multiple of 32: {:.2e} "
                                   "from the padded image's maps{}",
                                   worst, on));

  // ---- the bands ----
  engine::Detector one_band(options_of("tiny", 2, 1, 11));
  expect(one_band.in_channels() == 3, "one band: three input channels" + on);
  engine::Detector three_bands(options_of("tiny", 2, 3, 12));
  three_bands.load_state(one_band.state());
  const std::vector<std::uint8_t> grey = pattern(32, 32, 1, 5);
  std::vector<std::uint8_t> repeated;
  for (const std::uint8_t value : grey) {
    repeated.insert(repeated.end(), 3, value);
  }
  expect(max_abs_difference(one_band.run(grey, 32, 32).heat,
                            three_bands.run(repeated, 32, 32).heat) < 1e-6,
         "one band is the same band three times" + on);
  engine::Detector four_bands(options_of("tiny", 1, 4, 13));
  expect(four_bands.in_channels() == 4, "four bands: four input channels" + on);
  {
    engine::DetectorOptions bad = options_of("tiny", 1, 4, 13);
    bad.imagenet_norm = true;
    expect_invalid([&] { const engine::Detector refused(bad); }, "ImageNet",
                   "ImageNet's normalisation is refused for four bands" + on);
    expect_invalid([&] { const engine::Detector refused(options_of("tiny", 0, 3, 1)); }, "class",
                   "a detector of no class is refused" + on);
  }

  // ---- a backbone's weights ----
  ckpt::Checkpoint weights;
  weights.kind = ckpt::Kind::weights;
  weights.meta.arch = "tiny";
  for (const ckpt::Array& array : state) {
    if (array.name.starts_with("backbone.")) {
      ckpt::Array copy = array;
      copy.name = array.name.substr(9);
      weights.model.push_back(std::move(copy));
    }
  }
  {
    ckpt::Array fc;
    fc.name = "fc.weight";
    fc.shape = {5, 64};
    fc.data.resize(5 * 64 * sizeof(float));
    weights.model.push_back(std::move(fc));
  }
  engine::Detector fresh(options_of("tiny", 1, 3, 99));
  fresh.load_backbone(weights);
  bool same = true;
  for (const ckpt::Array& array : fresh.state()) {
    if (array.name.starts_with("backbone.")) {
      const ckpt::Array* source = find_array(state, array.name);
      same = same && source != nullptr && source->data == array.data;
    }
  }
  expect(same, "a classifier's weights load into the backbone, its final layer left out" + on);
  four_bands.load_backbone(weights);
  {
    const ckpt::Array* source = find_array(weights.model, "conv1.weight");
    const std::vector<ckpt::Array> four_state = four_bands.state();
    const ckpt::Array* fitted = find_array(four_state, "backbone.conv1.weight");
    bool fits = source != nullptr && fitted != nullptr &&
                fitted->shape == std::vector<std::int64_t>{8, 4, 7, 7};
    if (fits) {
      const std::vector<float> from = floats_of(*source);
      const std::vector<float> to = floats_of(*fitted);
      for (std::size_t o = 0; o < 8 && fits; ++o) {
        for (std::size_t c = 0; c < 4; ++c) {
          for (std::size_t k = 0; k < 49; ++k) {
            const float want = from[((o * 3) + (c % 3)) * 49 + k] * 0.75F;
            fits = fits && std::abs(to[((o * 4) + c) * 49 + k] - want) <= 1e-6F;
          }
        }
      }
    }
    expect(fits, "the first convolution is tiled across four bands and scaled by 3/4" + on);
  }
  weights.meta.arch = "resnet18";
  expect_format_error([&] { fresh.load_backbone(weights); }, "resnet18",
                      "another network's weights are refused" + on);

  // ---- the state, back ----
  engine::Detector copy(options_of("tiny", 2, 3, 1234));
  copy.load_state(state);
  expect(max_abs_difference(copy.run(image, 37, 50).heat, maps.heat) == 0.0,
         "a detector given another's state answers as it does" + on);

  // ---- steps of training ----
  // One class, two tiles of 64 pixels, one object each: a hot cell and its
  // offset. Thirty steps on the same batch must bring the loss well down, and
  // leave the object's cell the hottest of its tile.
  engine::Detector learner(options_of("tiny", 1, 3, 3));
  const std::int64_t size = 64;
  const std::int64_t cells = size / 4;
  const auto grid = static_cast<std::size_t>(cells * cells);
  const std::vector<std::uint8_t> tiles = pattern(2 * size, size, 3, 9);
  std::vector<float> heat(2 * grid, 0.0F);
  std::vector<float> offset(2 * 2 * grid, 0.0F);
  std::vector<std::uint8_t> centre(2 * grid, 0);
  const std::array<std::array<std::int64_t, 2>, 2> hot{{{5, 9}, {12, 3}}};  // (row, column)
  for (std::size_t t = 0; t < 2; ++t) {
    const auto cell = static_cast<std::size_t>(hot[t][0] * cells + hot[t][1]);
    heat[t * grid + cell] = 1.0F;
    centre[t * grid + cell] = 1;
    offset[t * 2 * grid + cell] = 0.25F;
    offset[(t * 2 + 1) * grid + cell] = 0.75F;
  }
  try {
    (void)learner.train_step(tiles, 2, size, heat, offset, centre, 2);
    expect(false, "train_step before start_training is refused" + on);
  } catch (const std::logic_error&) {
    expect(true, "train_step before start_training is refused" + on);
  }
  learner.start_training(1e-2, 0.0);
  expect_invalid([&] { (void)learner.train_step(tiles, 2, 48, heat, offset, centre, 2); }, "32",
                 "a tile that is not a multiple of 32 is refused" + on);
  expect_invalid([&] { (void)learner.train_step(tiles, 2, size, offset, offset, centre, 2); },
                 "size", "targets of the wrong size are refused" + on);
  const engine::Detector::Loss first = learner.train_step(tiles, 2, size, heat, offset, centre, 2);
  engine::Detector::Loss last = first;
  for (int step = 0; step < 30; ++step) {
    last = learner.train_step(tiles, 2, size, heat, offset, centre, 2);
  }
  expect(std::isfinite(first.heat) && std::isfinite(first.offset) && first.heat > 0.0,
         "the loss is a finite number" + on);
  expect(last.heat < 0.5 * first.heat && last.offset < first.offset,
         std::format("thirty steps on one batch bring the loss down: heat {:.4f} -> {:.4f}, "
                     "offset {:.4f} -> {:.4f}{}",
                     first.heat, last.heat, first.offset, last.offset, on));
  const engine::Detector::Maps learned =
      learner.run(std::span(tiles).subspan(0, static_cast<std::size_t>(size * size * 3)), size,
                  size);
  const auto hot_cell = static_cast<std::size_t>(hot[0][0] * cells + hot[0][1]);
  const float hottest = *std::max_element(learned.heat.begin(), learned.heat.end());
  expect(learned.heat[hot_cell] == hottest,
         std::format("after training, the object's cell scores highest of its tile ({:.3f}, "
                     "the highest {:.3f}){}",
                     learned.heat[hot_cell], hottest, on));

  // ---- mixed precision ----
  // Off CUDA it is not used, whatever is asked. On CUDA the same weights
  // answer within a few thousandths of what they answer in single precision
  // - and not the same to the bit, or the network did not run in half - and
  // training brings the loss down as it does without.
  {
    engine::DetectorOptions mixed = options_of("tiny", 2, 3, 7);
    mixed.amp = true;
    engine::Detector half(mixed);
    const bool cuda = device == "cuda";
    expect(half.amp() == cuda && !detector.amp(),
           "mixed precision is used on CUDA when asked for, and nowhere else" + on);
    half.load_state(state);
    const engine::Detector::Maps answered = half.run(image, 37, 50);
    const double apart = std::max(max_abs_difference(answered.heat, maps.heat),
                                  max_abs_difference(answered.offset, maps.offset));
    expect(cuda ? apart > 0.0 && apart < 1e-2 : apart == 0.0,
           std::format("mixed precision answers {:.2e} from single precision{}", apart, on));
    expect(std::all_of(answered.heat.begin(), answered.heat.end(),
                       [](float v) { return v > 0.0F && v < 1.0F; }),
           "in mixed precision the heat is a sigmoid's" + on);

    engine::DetectorOptions learning = options_of("tiny", 1, 3, 3);
    learning.amp = true;
    engine::Detector mixed_learner(learning);
    mixed_learner.start_training(1e-2, 0.0);
    const engine::Detector::Loss before =
        mixed_learner.train_step(tiles, 2, size, heat, offset, centre, 2);
    engine::Detector::Loss after = before;
    for (int step = 0; step < 30; ++step) {
      after = mixed_learner.train_step(tiles, 2, size, heat, offset, centre, 2);
    }
    expect(std::isfinite(after.heat) && std::isfinite(after.offset) &&
               after.heat < 0.5 * before.heat && after.offset < before.offset,
           std::format("in mixed precision thirty steps bring the loss down: heat {:.4f} -> "
                       "{:.4f}, offset {:.4f} -> {:.4f}{}",
                       before.heat, after.heat, before.offset, after.offset, on));
    const engine::Detector::Maps taught = mixed_learner.run(
        std::span(tiles).subspan(0, static_cast<std::size_t>(size * size * 3)), size, size);
    expect(taught.heat[hot_cell] == *std::max_element(taught.heat.begin(), taught.heat.end()),
           "in mixed precision the object's cell scores highest of its tile" + on);
  }
}

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) {
    std::cerr << "usage: mic_engine_test <fixtures> [SECTION]\n";
    return 2;
  }
  const std::string only = argc == 3 ? argv[2] : "";
  std::string ran;
  const auto wanted = [&](const std::string& name) {
    if (!only.empty() && name.find(only) == std::string::npos) {
      return false;
    }
    ran += (ran.empty() ? "" : ", ") + name;
    return true;
  };
  const bool preprocess = wanted("preprocess");
  const bool models = wanted("models");
  const bool refusals = wanted("refusals");
  const bool torch_files = wanted("torch files");
  const bool focal = wanted("focal");
  const bool optimizers = wanted("optimizers");
  const bool augment = wanted("augment");
  const bool trainer = wanted("trainer");
  const bool detector = wanted("detector");
  if (ran.empty()) {
    std::cout << std::format("FAIL no section is named like '{}'\n", only);
    return 1;
  }
  try {
    h5::quiet_errors();
    const fs::path fixtures = mic::util::to_path(argv[1]);
    Json listing;
    if (models || refusals) {
      std::ifstream(fixtures / "model_cases.json") >> listing;
    }

    if (preprocess) {
      run_preprocess(fixtures);
    }
    if (models) {
      for (const Json& entry : listing["cases"]) {
        try {
          run_model_case(fixtures, entry);
        } catch (const std::exception& error) {
          expect(false, entry["name"].get<std::string>() + ": " + error.what());
        }
      }
    }
    if (refusals) {
      run_refusals(fixtures, listing);
    }
    if (torch_files) {
      run_torch_files(fixtures);
    }
    for (const std::string& device : devices()) {
      if (focal) {
        run_focal(device);
      }
      if (optimizers) {
        run_optimizers(device);
      }
      if (augment) {
        run_augment(device);
      }
      if (detector) {
        run_detector(device);
      }
    }
    if (trainer) {
      // cuDNN's autotuning is on inside its guard and nowhere else: a trainer
      // switches it on for its full batches alone, and leaves it off.
      const auto tuning = [] { return at::globalContext().benchmarkCuDNN(); };
      expect(!tuning(), "cuDNN's autotuning is off to begin with");
      {
        const engine::CudnnAutotune on(true);
        expect(tuning(), "cuDNN's autotuning is on inside its guard");
        {
          const engine::CudnnAutotune not_asked(false);
          expect(tuning(), "a guard that is not asked changes nothing");
        }
        expect(tuning(), "a guard that was not asked leaves it as it was");
      }
      expect(!tuning(), "cuDNN's autotuning is off again after its guard");
      run_trainer(fixtures);
      expect(!tuning(), "a trainer leaves cuDNN's autotuning off");
    }
  } catch (const std::exception& error) {
    std::cerr << "mic_engine_test: " << error.what() << '\n';
    return 2;
  }
  const std::string sections = only.empty() ? std::string() : " - sections: " + ran;
  if (failures == 0) {
    std::cout << std::format("the engine passed all {} checks{}{}\n", checks,
                             torch::cuda::is_available() ? " (CPU and CUDA)" : " (CPU only)",
                             sections);
  } else {
    std::cout << std::format("{} of {} checks failed{}\n", failures, checks, sections);
  }
  return failures == 0 ? 0 : 1;
}
