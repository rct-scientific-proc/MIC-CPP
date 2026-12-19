#include "engine/trainer.h"

#include "data/batch_loader.h"
#include "engine/amp.h"
#include "engine/augment.h"
#include "engine/focal.h"
#include "engine/optim.h"
#include "engine/preprocess.h"
#include "engine/resnet.h"
#include "engine/state.h"

#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>

namespace mic::engine {

namespace {

// Batches between reads of anything back from the device during a training
// pass. Reading the loss every step makes the host wait for the GPU each
// batch instead of queuing the next kernels and reading the next batch.
constexpr std::size_t kTrainSyncEvery = 32;
// Batches of probabilities kept on the device before they are copied back.
constexpr std::size_t kPredictSyncEvery = 64;

constexpr const char* kOptimizerPrefix = "optimizer.";
// Full-batch training steps before cuDNN's autotuning is switched on for them
// (engine/state.h). What it saves depends on the network and the batch: 0.8
// ms a step for ResNet-18 on 256 images of 64 pixels, nothing that can be
// measured on images of 96. The seconds it costs come back only in a
// long run, and a run that has made this many steps is likely to be one.
constexpr std::size_t kAutotuneAfter = 2000;

constexpr const char* kScalerScale = "scaler.scale";
constexpr const char* kScalerTracker = "scaler.growth_tracker";

ckpt::Array to_array(std::string name, const torch::Tensor& tensor) {
  ckpt::Array array;
  array.name = std::move(name);
  array.shape.assign(tensor.sizes().begin(), tensor.sizes().end());
  array.type = tensor.is_floating_point() ? ckpt::ElementType::float32 : ckpt::ElementType::int64;
  const torch::Tensor host =
      tensor.detach()
          .to(torch::kCPU,
              array.type == ckpt::ElementType::float32 ? torch::kFloat32 : torch::kInt64)
          .contiguous();
  array.data.resize(static_cast<std::size_t>(host.numel()) * ckpt::element_bytes(array.type));
  if (!array.data.empty()) {
    std::memcpy(array.data.data(), host.data_ptr(), array.data.size());
  }
  return array;
}

// A tensor over an array's bytes: valid only while the array is.
torch::Tensor as_tensor(const ckpt::Array& array) {
  return torch::from_blob(const_cast<std::byte*>(array.data.data()), array.shape,
                          array.type == ckpt::ElementType::float32 ? torch::kFloat32
                                                                   : torch::kInt64);
}

}  // namespace

struct Trainer::Impl {
  TrainerOptions options;
  torch::Device device{torch::kCPU};
  bool cuda = false;
  bool amp = false;
  std::string device_name;
  data::ImageFormat image;
  std::int64_t classes = 0;
  int in_channels = 3;

  ResNet model{nullptr};
  std::vector<std::string> parameter_names;  // in the optimizer's order
  std::unique_ptr<Optimizer> optimizer;
  std::optional<GradScaler> scaler;
  std::size_t full_steps = 0;  // training steps on a full batch, for cuDNN's autotuning
  std::optional<FocalLoss> loss;
  std::optional<Preprocessor> train_preprocess;
  std::optional<Preprocessor> eval_preprocess;
  std::optional<Augmenter> augmenter;

  // The averaged weights: a second network that is never trained, only
  // moved towards the first after each step.
  ResNet ema_model{nullptr};
  double ema_decay = 0.0;
  bool ema_started = false;  // set from the weights once already
  std::int64_t ema_updates = 0;
  // Parameters and floating-point buffers of the two networks, pairwise; and
  // the buffers that count (batch normalisation's step counters).
  std::vector<torch::Tensor> ema_float, model_float, ema_whole, model_whole;

  // The loader reads straight into these: page-locked when the batches go to
  // a GPU. Declared before the loader, whose threads write here until it is
  // destroyed.
  std::vector<torch::Tensor> buffers;
  std::unique_ptr<data::BatchLoader> loader;

  Impl(const data::SnippetFile& file, const TrainerOptions& o) : options(o) {
    if (o.batch_size < 2) {
      throw std::invalid_argument("training needs a batch size of at least 2");
    }
    if (o.input_height < 32 || o.input_width < 32) {
      throw std::invalid_argument("a ResNet needs an input of at least 32 pixels a side");
    }
    if (o.optimizer != "adamw" && o.optimizer != "sgd") {
      throw std::invalid_argument("the optimizer must be adamw or sgd, got '" + o.optimizer + "'");
    }
    if (o.augment.rot90 > 0.0 && o.input_height != o.input_width) {
      throw std::invalid_argument(std::format(
          "augmentation 'rot90' needs a square input; this run's is {}x{}", o.input_height,
          o.input_width));
    }
    {
      Augmenter checked(o.augment, o.seed);  // throws for values out of range
      if (o.augment.any()) {
        augmenter.emplace(std::move(checked));
      }
    }
    device = resolve_device(o.device);
    cuda = device.is_cuda();
    amp = o.amp && cuda;
    device_name = cuda ? "cuda" : "cpu";
    image = file.image();
    classes = static_cast<std::int64_t>(file.classes().size());
    in_channels = data::model_channels(image.channels);

    torch::manual_seed(o.seed);
    model = ResNet(parse_arch(o.arch), classes, in_channels);
    model->to(device);
    model->train();
    for (const auto& item : model->named_parameters()) {
      parameter_names.push_back(item.key());
    }
    build_optimizer();
    scaler.emplace(device, amp);
    loss.emplace(classes, classes - 1, o.focal_gamma, o.hn_gamma, o.hn_margin, device);
    train_preprocess.emplace(
        PreprocessSpec{image, o.input_height, o.input_width, o.imagenet_norm, false}, device);
    // Forward-only passes are faster channels-last on CUDA even with the
    // weights left as training needs them; cuDNN then converts the weights
    // per call, which costs less than the layout gains.
    eval_preprocess.emplace(PreprocessSpec{image, o.input_height, o.input_width, o.imagenet_norm,
                                           inference_channels_last(device)},
                            device);

    data::LoaderOptions loader_options;
    loader_options.batch_size = o.batch_size;
    loader_options.threads = o.threads;
    loader_options.allocate = [this](std::size_t /*index*/, std::size_t bytes) {
      torch::Tensor buffer = torch::empty(
          {static_cast<std::int64_t>(options.batch_size), image.height, image.width,
           image.channels},
          torch::TensorOptions().dtype(train_preprocess->stored_type()).pinned_memory(cuda));
      if (buffer.nbytes() != bytes) {
        throw std::logic_error("the batch buffer does not match the loader's size");
      }
      buffers.push_back(buffer);
      return static_cast<std::byte*>(buffer.data_ptr());
    };
    loader = std::make_unique<data::BatchLoader>(file, loader_options);
  }

  void build_optimizer() {
    // model->parameters() and named_parameters() walk the modules in the
    // same order, which is what ties the optimizer's slots to names.
    if (options.optimizer == "sgd") {
      SgdOptions sgd;
      sgd.lr = options.lr;
      sgd.momentum = options.momentum;
      sgd.weight_decay = options.weight_decay;
      optimizer = std::make_unique<FusedSgd>(model->parameters(), sgd);
    } else {
      AdamWOptions adamw;
      adamw.lr = options.lr;
      adamw.weight_decay = options.weight_decay;
      optimizer = std::make_unique<FusedAdamW>(model->parameters(), adamw);
    }
  }

  // The network a checkpoint and a validation pass are for.
  [[nodiscard]] ResNet& deployed() { return ema_model.is_empty() ? model : ema_model; }
  [[nodiscard]] const ResNet& deployed() const { return ema_model.is_empty() ? model : ema_model; }

  void copy_to_ema() {
    const torch::NoGradGuard no_grad;
    for (std::size_t i = 0; i < ema_float.size(); ++i) {
      ema_float[i].copy_(model_float[i]);
    }
    for (std::size_t i = 0; i < ema_whole.size(); ++i) {
      ema_whole[i].copy_(model_whole[i]);
    }
  }

  // After an optimizer step.
  void update_ema() {
    if (ema_model.is_empty()) {
      return;
    }
    if (!ema_started) {
      copy_to_ema();
      ema_started = true;
      return;
    }
    const torch::NoGradGuard no_grad;
    ++ema_updates;
    const auto n = static_cast<double>(ema_updates);
    const double decay = std::min(ema_decay, (1.0 + n) / (10.0 + n));
    at::_foreach_lerp_(ema_float, model_float, 1.0 - decay);
    for (std::size_t i = 0; i < ema_whole.size(); ++i) {
      ema_whole[i].copy_(model_whole[i]);
    }
  }
};

Trainer::Trainer(const data::SnippetFile& file, const TrainerOptions& options)
    : impl_(std::make_unique<Impl>(file, options)) {}
Trainer::~Trainer() = default;
Trainer::Trainer(Trainer&&) noexcept = default;
Trainer& Trainer::operator=(Trainer&&) noexcept = default;

const std::string& Trainer::device() const noexcept { return impl_->device_name; }
bool Trainer::amp() const noexcept { return impl_->amp; }
int Trainer::in_channels() const noexcept { return impl_->in_channels; }

std::int64_t Trainer::parameter_count() const noexcept {
  std::int64_t total = 0;
  for (const auto& parameter : impl_->model->parameters()) {
    total += parameter.numel();
  }
  return total;
}

std::int64_t Trainer::backbone_parameter_count() const noexcept {
  std::int64_t total = 0;
  for (const auto& item : impl_->model->named_parameters()) {
    if (!item.key().starts_with("fc.")) {
      total += item.value().numel();
    }
  }
  return total;
}

// ---- weights ----------------------------------------------------------------------

void Trainer::load_pretrained(const ckpt::Checkpoint& weights) {
  Impl& s = *impl_;
  if (weights.meta.arch != s.options.arch) {
    throw ckpt::FormatError(std::format("the weights are for {}; this run trains {}",
                                        weights.meta.arch, s.options.arch));
  }
  // The file's state with the final layer swapped for this network's own and
  // the first kernel fitted to its band count: that must then fit exactly.
  std::vector<ckpt::Array> arrays;
  for (const ckpt::Array& array : weights.model) {
    if (array.name == "fc.weight" || array.name == "fc.bias") {
      continue;
    }
    if (array.name == "conv1.weight" && array.shape.size() == 4 &&
        array.type == ckpt::ElementType::float32 && array.shape[1] != s.in_channels &&
        array.shape[1] > 0) {
      const std::int64_t have = array.shape[1];
      const std::int64_t want = s.in_channels;
      const torch::Tensor kernel = as_tensor(array);
      const torch::Tensor fitted =
          (kernel.repeat({1, (want + have - 1) / have, 1, 1}).narrow(1, 0, want) *
           (static_cast<double>(have) / static_cast<double>(want)))
              .contiguous();
      arrays.push_back(to_array(array.name, fitted));
      continue;
    }
    arrays.push_back(array);
  }
  arrays.push_back(to_array("fc.weight", s.model->fc->weight));
  arrays.push_back(to_array("fc.bias", s.model->fc->bias));
  load_state(*s.model, arrays);
}

void Trainer::load_model(const std::vector<ckpt::Array>& arrays) {
  Impl& s = *impl_;
  load_state(*s.model, arrays);
  if (!s.ema_model.is_empty()) {
    s.copy_to_ema();
    s.ema_started = false;
    s.ema_updates = 0;
  }
}

std::vector<ckpt::Array> Trainer::model_state() const { return export_state(*impl_->deployed()); }

void Trainer::set_classifier_bias(std::span<const double> bias) {
  Impl& s = *impl_;
  if (static_cast<std::int64_t>(bias.size()) != s.classes) {
    throw std::invalid_argument("the classifier's bias needs one value per class");
  }
  std::vector<float> values(bias.size());
  for (std::size_t i = 0; i < bias.size(); ++i) {
    values[i] = static_cast<float>(bias[i]);
  }
  const torch::NoGradGuard no_grad;
  s.model->fc->bias.copy_(torch::tensor(values, torch::TensorOptions().dtype(torch::kFloat32)));
}

void Trainer::reinit_classifier() {
  Impl& s = *impl_;
  // Seeded here, so that the new layer does not depend on how many random
  // numbers the run has drawn before.
  torch::manual_seed(s.options.seed + 0x5EEDULL);
  s.model->fc->reset_parameters();
  const torch::NoGradGuard no_grad;
  s.model->fc->bias.zero_();
}

// ---- averaged weights ---------------------------------------------------------------

void Trainer::enable_ema(double decay) {
  Impl& s = *impl_;
  if (!(decay > 0.0 && decay < 1.0)) {
    throw std::invalid_argument(std::format("the averaging decay must be in (0, 1), got {}", decay));
  }
  s.ema_model = ResNet(parse_arch(s.options.arch), s.classes, s.in_channels);
  s.ema_model->to(s.device);
  s.ema_model->eval();
  s.ema_float.clear();
  s.model_float.clear();
  s.ema_whole.clear();
  s.model_whole.clear();
  // Two networks of one architecture list their tensors in the same order.
  const auto averaged_parameters = s.ema_model->named_parameters();
  const auto parameters = s.model->named_parameters();
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    averaged_parameters[i].value().set_requires_grad(false);
    s.ema_float.push_back(averaged_parameters[i].value());
    s.model_float.push_back(parameters[i].value());
  }
  const auto averaged_buffers = s.ema_model->named_buffers();
  const auto buffers = s.model->named_buffers();
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    const bool floating = buffers[i].value().is_floating_point();
    (floating ? s.ema_float : s.ema_whole).push_back(averaged_buffers[i].value());
    (floating ? s.model_float : s.model_whole).push_back(buffers[i].value());
  }
  s.ema_decay = decay;
  s.ema_started = false;
  s.ema_updates = 0;
  s.copy_to_ema();
}

void Trainer::disable_ema() {
  Impl& s = *impl_;
  s.ema_model = ResNet(nullptr);
  s.ema_float.clear();
  s.model_float.clear();
  s.ema_whole.clear();
  s.model_whole.clear();
  s.ema_started = false;
  s.ema_updates = 0;
}

bool Trainer::ema() const noexcept { return !impl_->ema_model.is_empty(); }

std::int64_t Trainer::ema_updates() const noexcept { return impl_->ema_updates; }

std::vector<ckpt::Array> Trainer::raw_model_state() const { return export_state(*impl_->model); }

void Trainer::load_averaged(const std::vector<ckpt::Array>& averaged,
                            const std::vector<ckpt::Array>& raw, std::int64_t updates) {
  Impl& s = *impl_;
  if (s.ema_model.is_empty()) {
    throw std::logic_error("load_averaged needs averaging switched on");
  }
  load_state(*s.model, raw);
  load_state(*s.ema_model, averaged);
  s.ema_started = true;
  s.ema_updates = std::max<std::int64_t>(updates, 0);
}

// ---- which part trains --------------------------------------------------------------

void Trainer::set_backbone_trainable(bool trainable) {
  for (const auto& item : impl_->model->named_parameters()) {
    if (!item.key().starts_with("fc.")) {
      item.value().set_requires_grad(trainable);
    }
  }
  // Gradients left from the last step would otherwise still be applied.
  impl_->optimizer->zero_grad();
}

void Trainer::reset_optimizer() {
  Impl& s = *impl_;
  s.build_optimizer();
  s.scaler.emplace(s.device, s.amp);
}

// ---- per-epoch settings -------------------------------------------------------------

void Trainer::set_lr(double lr) { impl_->optimizer->set_lr(lr); }

void Trainer::set_class_weights(std::span<const double> alpha) { impl_->loss->set_alpha(alpha); }

void Trainer::set_logit_offset(std::span<const double> offset) {
  impl_->loss->set_logit_offset(offset);
}

// ---- passes -------------------------------------------------------------------------

TrainPass Trainer::train_epoch(std::span<const std::int64_t> rows,
                               std::span<const std::int32_t> labels,
                               std::span<float> difficulty, const PassOptions& pass_options,
                               const PassProgress& progress) {
  Impl& s = *impl_;
  if (labels.size() != rows.size() || difficulty.size() != rows.size()) {
    throw std::invalid_argument("a training pass needs one label and one difficulty per row");
  }
  if (!pass_options.sample_weights.empty() && pass_options.sample_weights.size() != rows.size()) {
    throw std::invalid_argument("a training pass needs one weight per row, or none");
  }
  std::fill(difficulty.begin(), difficulty.end(), std::numeric_limits<float>::quiet_NaN());
  const std::size_t batch_size = s.options.batch_size;
  // Batch normalisation in training mode cannot run on a single sample.
  const std::size_t usable = rows.size() % batch_size == 1 ? rows.size() - 1 : rows.size();
  if (usable == 0) {
    throw std::invalid_argument("a training pass needs at least two samples");
  }

  s.model->train();
  const auto started = std::chrono::steady_clock::now();
  const torch::Tensor targets =
      torch::from_blob(const_cast<std::int32_t*>(labels.data()),
                       {static_cast<std::int64_t>(usable)}, torch::kInt32)
          .to(s.device, torch::kInt64);
  torch::Tensor weights;  // one per sample on the device, when the pass is weighted
  if (!pass_options.sample_weights.empty()) {
    weights = torch::from_blob(const_cast<float*>(pass_options.sample_weights.data()),
                               {static_cast<std::int64_t>(usable)}, torch::kFloat32)
                  .to(s.device);
  }
  torch::Tensor total = torch::zeros(
      {}, torch::TensorOptions().dtype(torch::kFloat64).device(s.device));

  s.loader->start(std::vector<std::int64_t>(rows.begin(), rows.begin() + static_cast<std::ptrdiff_t>(usable)));
  const std::size_t batches = s.loader->batch_count();
  std::vector<torch::Tensor> pending;  // difficulties still on the device
  std::size_t flushed = 0;             // samples whose difficulty is back on the host
  std::size_t done = 0;                // batches
  std::size_t samples = 0;

  const auto flush = [&] {
    if (!pending.empty()) {
      const torch::Tensor host = torch::cat(pending).to(torch::kCPU).contiguous();
      std::memcpy(difficulty.data() + flushed, host.data_ptr<float>(),
                  static_cast<std::size_t>(host.numel()) * sizeof(float));
      flushed += static_cast<std::size_t>(host.numel());
      pending.clear();
    }
    const double sum = total.item<double>();
    if (!std::isfinite(sum)) {
      throw std::runtime_error(std::format(
          "the training loss stopped being a finite number within batch {} of {}: the run has "
          "diverged (lower --lr; with --optimizer sgd it usually wants --warmup-epochs)",
          done, batches));
    }
    if (progress) {
      progress(done, batches, samples > 0 ? sum / static_cast<double>(samples) : 0.0);
    }
  };

  data::Batch batch;
  while (s.loader->next(batch)) {
    const auto count = static_cast<std::int64_t>(batch.count);
    const torch::Tensor stored = s.buffers[batch.buffer].narrow(0, 0, count);
    torch::Tensor input = (*s.train_preprocess)(stored);
    if (s.augmenter) {
      input = (*s.augmenter)(input, pass_options.epoch, done);
    }
    const torch::Tensor target = targets.narrow(0, static_cast<std::int64_t>(batch.first), count);

    // Through the step: the full batch is the one shape a run meets often
    // enough for cuDNN's timing of its algorithms to pay.
    const bool full_batch = batch.count == s.options.batch_size;
    const CudnnAutotune autotune(s.cuda && full_batch && s.full_steps >= kAutotuneAfter);
    s.full_steps += full_batch ? 1 : 0;
    s.optimizer->zero_grad();
    torch::Tensor logits;
    {
      const AutocastGuard autocast(s.device.type(), s.amp);
      logits = s.model->forward(input);
    }
    // The loss is formed in single precision whatever the network ran in.
    logits = logits.to(torch::kFloat32);
    const torch::Tensor per_sample = (*s.loss)(logits, target);
    torch::Tensor batch_loss;
    if (weights.defined()) {
      const torch::Tensor weight =
          weights.narrow(0, static_cast<std::int64_t>(batch.first), count);
      batch_loss = (per_sample * weight).sum() / weight.sum().clamp_min(1e-12);
    } else {
      batch_loss = per_sample.mean();
    }
    s.scaler->scale(batch_loss).backward();
    s.optimizer->step(&*s.scaler);
    s.scaler->update();
    s.update_ema();

    {
      const torch::NoGradGuard no_grad;
      // 1 - P(true class): free of the loss's weights and bounded by 0 and 1,
      // so mining scores stay comparable as the weights change.
      pending.push_back(1.0 - torch::softmax(logits.detach(), 1)
                                  .gather(1, target.unsqueeze(1))
                                  .squeeze(1));
      total += batch_loss.detach().to(torch::kFloat64) * static_cast<double>(count);
    }
    samples += batch.count;
    ++done;
    if (done % kTrainSyncEvery == 0) {
      flush();
    }
  }
  flush();

  TrainPass pass;
  pass.loss = total.item<double>() / static_cast<double>(samples);
  pass.samples = samples;
  pass.batches = done;
  pass.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  return pass;
}

std::vector<float> Trainer::predict(std::span<const std::int64_t> rows,
                                    const PassProgress& progress) {
  Impl& s = *impl_;
  const auto classes = static_cast<std::size_t>(s.classes);
  std::vector<float> probabilities(rows.size() * classes);

  ResNet& network = s.deployed();
  network->eval();
  const torch::NoGradGuard no_grad;
  s.loader->start(std::vector<std::int64_t>(rows.begin(), rows.end()));
  const std::size_t batches = s.loader->batch_count();
  std::vector<torch::Tensor> pending;
  std::size_t flushed = 0;  // rows
  std::size_t done = 0;

  const auto flush = [&] {
    if (pending.empty()) {
      return;
    }
    const torch::Tensor host = torch::cat(pending).to(torch::kCPU).contiguous();
    std::memcpy(probabilities.data() + flushed * classes, host.data_ptr<float>(),
                static_cast<std::size_t>(host.numel()) * sizeof(float));
    flushed += static_cast<std::size_t>(host.size(0));
    pending.clear();
    if (progress) {
      progress(done, batches, std::numeric_limits<double>::quiet_NaN());
    }
  };

  data::Batch batch;
  while (s.loader->next(batch)) {
    const torch::Tensor stored =
        s.buffers[batch.buffer].narrow(0, 0, static_cast<std::int64_t>(batch.count));
    const torch::Tensor input = (*s.eval_preprocess)(stored);
    torch::Tensor logits;
    {
      const AutocastGuard autocast(s.device.type(), s.amp);
      logits = network->forward(input);
    }
    pending.push_back(torch::softmax(logits.to(torch::kFloat32), 1));
    ++done;
    if (done % kPredictSyncEvery == 0) {
      flush();
    }
  }
  flush();
  s.model->train();
  return probabilities;
}

ckpt::SelfTest Trainer::make_selftest(std::size_t samples) {
  Impl& s = *impl_;
  const auto n = static_cast<std::int64_t>(samples);
  const std::int64_t height = s.options.input_height;
  const std::int64_t width = s.options.input_width;
  // Values spread over 0 to 1 that depend on nothing but their position, so
  // the random number generator is left alone.
  const std::int64_t elements = n * s.in_channels * height * width;
  const torch::Tensor input =
      (torch::arange(elements, torch::TensorOptions().dtype(torch::kFloat64)) *
       0.6180339887498949)
          .frac()
          .to(torch::kFloat32)
          .view({n, s.in_channels, height, width});

  // cuDNN runs float32 convolutions in TensorFloat-32 by default, which keeps
  // about three decimal digits; the stored answer is true float32.
  struct FullPrecision {
    bool previous = at::globalContext().allowTF32CuDNN();
    FullPrecision() { at::globalContext().setAllowTF32CuDNN(false); }
    ~FullPrecision() { at::globalContext().setAllowTF32CuDNN(previous); }
  } const full_precision;

  ResNet& network = s.deployed();
  network->eval();
  torch::Tensor logits;
  {
    const torch::NoGradGuard no_grad;
    logits = network->forward(input.to(s.device)).to(torch::kFloat32).to(torch::kCPU).contiguous();
  }
  s.model->train();

  ckpt::SelfTest test;
  test.input_shape = {n, s.in_channels, height, width};
  test.input.assign(input.data_ptr<float>(), input.data_ptr<float>() + input.numel());
  test.logits_shape = {n, s.classes};
  test.logits.assign(logits.data_ptr<float>(), logits.data_ptr<float>() + logits.numel());
  return test;
}

// ---- resuming -----------------------------------------------------------------------

std::vector<ckpt::Array> Trainer::training_state() const {
  const Impl& s = *impl_;
  std::vector<ckpt::Array> arrays;
  for (const OptimizerSlot& slot : s.optimizer->slots()) {
    arrays.push_back(to_array(
        std::format("{}{}.{}", kOptimizerPrefix, s.parameter_names.at(slot.parameter), slot.field),
        slot.tensor));
  }
  if (s.scaler->enabled()) {
    arrays.push_back(to_array(kScalerScale, s.scaler->scale_tensor()));
    arrays.push_back(to_array(
        kScalerTracker,
        torch::tensor(s.scaler->growth_tracker_value(),
                      torch::TensorOptions().dtype(torch::kInt64))));
  }
  return arrays;
}

void Trainer::load_training_state(const std::vector<ckpt::Array>& arrays) {
  Impl& s = *impl_;
  std::map<std::string, const ckpt::Array*> saved;
  std::size_t optimizer_arrays = 0;
  for (const ckpt::Array& array : arrays) {
    saved[array.name] = &array;
    optimizer_arrays += array.name.starts_with(kOptimizerPrefix) ? 1 : 0;
  }

  const std::vector<OptimizerSlot> slots = s.optimizer->slots();
  if (optimizer_arrays != slots.size()) {
    throw ckpt::FormatError(std::format(
        "the checkpoint holds {} optimizer tensors and this run's {} optimizer needs {}: it was "
        "saved by another optimizer or for another network",
        optimizer_arrays, s.options.optimizer, slots.size()));
  }
  const torch::NoGradGuard no_grad;
  for (const OptimizerSlot& slot : slots) {
    const std::string name = std::format("{}{}.{}", kOptimizerPrefix,
                                         s.parameter_names.at(slot.parameter), slot.field);
    const auto found = saved.find(name);
    if (found == saved.end()) {
      throw ckpt::FormatError(std::format(
          "the checkpoint's optimizer state has no '{}': it was saved by another optimizer or "
          "for another network", name));
    }
    const ckpt::Array& array = *found->second;
    const std::vector<std::int64_t> shape(slot.tensor.sizes().begin(), slot.tensor.sizes().end());
    if (array.shape != shape || array.type != ckpt::ElementType::float32) {
      throw ckpt::FormatError(std::format(
          "the checkpoint's optimizer tensor '{}' does not have this network's shape", name));
    }
    slot.tensor.copy_(as_tensor(array));
  }

  if (s.scaler->enabled()) {
    const auto scale = saved.find(kScalerScale);
    const auto tracker = saved.find(kScalerTracker);
    // A checkpoint saved without mixed precision has neither: the scaler
    // then starts fresh.
    if (scale != saved.end() && tracker != saved.end() &&
        scale->second->elements() == 1 && tracker->second->elements() == 1 &&
        scale->second->type == ckpt::ElementType::float32 &&
        tracker->second->type == ckpt::ElementType::int64) {
      s.scaler->restore(as_tensor(*scale->second).item<double>(),
                        as_tensor(*tracker->second).item<std::int64_t>());
    }
  }
}

}  // namespace mic::engine
