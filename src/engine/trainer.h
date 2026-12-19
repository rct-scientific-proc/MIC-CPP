// A network being trained on a dataset file: the engine's public face for
// `mic train`. It owns the network, the optimizer, the loss and the batch
// reader, and runs one pass at a time over the rows it is given. Which rows,
// in what order, at what learning rate and what happens between passes is
// the caller's business (src/train). Nothing from LibTorch in this header.
#pragma once

#include "ckpt/checkpoint.h"
#include "data/snippet_file.h"
#include "engine/augmentations.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace mic::engine {

struct TrainerOptions {
  std::string arch = "resnet18";
  std::int64_t input_height = 224;  // what the network takes
  std::int64_t input_width = 224;
  bool imagenet_norm = false;
  std::string device = "auto";  // "auto" (CUDA when there is one), "cuda", "cpu"
  bool amp = false;             // mixed precision (CUDA only)
  std::size_t batch_size = 64;
  int threads = 4;  // reader threads; 0 reads on the calling thread

  std::string optimizer = "adamw";  // "adamw" | "sgd"
  double lr = 3e-4;
  double weight_decay = 1e-4;
  double momentum = 0.9;  // sgd; Nesterov's form when above zero

  double focal_gamma = 2.0;
  double hn_gamma = 2.0;   // the hard_negative class's own gamma
  double hn_margin = 0.0;

  // Flips, quarter turns and rotations of the training batches.
  Augmentations augment;

  std::uint64_t seed = 0;  // the initial weights, and which samples are augmented
};

// What one training pass is run with beside its rows.
struct PassOptions {
  // The weight of each row's loss, in the rows' order; empty for 1 each. A
  // batch's loss is the weighted mean of its samples' losses.
  std::span<const float> sample_weights;
  // The epoch's number: with the batch's number it decides which samples are
  // augmented, so a resumed run repeats the choices.
  std::uint64_t epoch = 0;
};

// Called from the pass now and then - not every batch - with the batches done
// so far and, in a training pass, the mean loss so far (NaN in a scoring
// pass).
using PassProgress =
    std::function<void(std::size_t batches_done, std::size_t batches, double mean_loss)>;

struct TrainPass {
  double loss = 0.0;        // mean over the samples trained on
  std::size_t samples = 0;  // trained on
  std::size_t batches = 0;
  double seconds = 0.0;
};

class Trainer {
 public:
  // Builds the network for the file's classes and band count, with random
  // weights, on the device. The file must outlive the trainer. Throws
  // std::invalid_argument for options that do not fit the file.
  Trainer(const data::SnippetFile& file, const TrainerOptions& options);
  ~Trainer();
  Trainer(Trainer&&) noexcept;
  Trainer& operator=(Trainer&&) noexcept;

  [[nodiscard]] const std::string& device() const noexcept;  // "cuda" or "cpu"
  [[nodiscard]] bool amp() const noexcept;
  [[nodiscard]] int in_channels() const noexcept;
  [[nodiscard]] std::int64_t parameter_count() const noexcept;
  // The parameters before the final layer.
  [[nodiscard]] std::int64_t backbone_parameter_count() const noexcept;

  // ---- weights ------------------------------------------------------------------
  // Starts from pretrained weights: every tensor but the final layer's comes
  // from the weights file (the final layer keeps its fresh weights, sized for
  // this dataset's classes). When the network takes neither one nor three
  // bands, the first convolution's kernel is made from the file's RGB one:
  // tiled across the bands and scaled by 3 / bands, so an input of similar
  // size gives activations of similar size. Throws ckpt::FormatError when the
  // file is for another architecture or does not fit it.
  void load_pretrained(const ckpt::Checkpoint& weights);
  // The whole state, as a checkpoint holds it. Throws ckpt::FormatError when
  // it does not fit the network. With averaging on, the average starts over
  // from these weights.
  void load_model(const std::vector<ckpt::Array>& arrays);
  // The weights a checkpoint is for: the average when averaging is on, the
  // trained weights otherwise.
  [[nodiscard]] std::vector<ckpt::Array> model_state() const;
  // The final layer's bias, one value per class.
  void set_classifier_bias(std::span<const double> bias);
  // The final layer set back to fresh random weights and a zero bias. The
  // weights depend on the trainer's seed alone.
  void reinit_classifier();

  // ---- averaged weights ---------------------------------------------------------
  // From here on an exponential moving average of the weights is kept,
  // updated after every step. It warms up - the decay of update n is
  // min(decay, (1 + n) / (10 + n)) - so that it follows the network from the
  // first steps. predict(), model_state() and make_selftest() then use the
  // average; training goes on with the weights themselves.
  void enable_ema(double decay);
  // Back to one set of weights: the trained ones.
  void disable_ema();
  [[nodiscard]] bool ema() const noexcept;
  // Updates averaged in so far.
  [[nodiscard]] std::int64_t ema_updates() const noexcept;
  // The weights being trained; what model_state() gives while averaging is
  // off.
  [[nodiscard]] std::vector<ckpt::Array> raw_model_state() const;
  // Puts both back as a checkpoint saved them: `averaged` (its model state)
  // into the average, `raw` into the trained weights, and the update count,
  // so that averaging carries on instead of starting over. Averaging must be
  // on. Throws ckpt::FormatError when either does not fit the network.
  void load_averaged(const std::vector<ckpt::Array>& averaged,
                     const std::vector<ckpt::Array>& raw, std::int64_t updates);

  // ---- which part trains --------------------------------------------------------
  // false: everything before the final layer stops receiving gradients (and
  // the backward pass stops at the final layer). Batch normalisation still
  // follows the data it sees.
  void set_backbone_trainable(bool trainable);
  // A fresh optimizer and gradient scaler: no moments, no momentum. The
  // learning rate is the options' until set_lr is called.
  void reset_optimizer();

  // ---- per-epoch settings -------------------------------------------------------
  void set_lr(double lr);
  // The loss's weight per class (hard_negative's included).
  void set_class_weights(std::span<const double> alpha);
  // Added to the logits inside the training loss only; empty for none.
  void set_logit_offset(std::span<const double> offset);

  // ---- passes ---------------------------------------------------------------------
  // One training pass over the file rows given, in the order given, labels[i]
  // being the class of rows[i]. difficulty[i] receives 1 - P(true class) of
  // rows[i] as the network saw it before the step it was part of, or NaN for
  // a sample that was not trained on: a final batch of a single sample is
  // left out, because batch normalisation cannot run on one. Throws
  // std::runtime_error when the loss stops being a finite number.
  TrainPass train_epoch(std::span<const std::int64_t> rows, std::span<const std::int32_t> labels,
                        std::span<float> difficulty, const PassOptions& pass = {},
                        const PassProgress& progress = {});

  // Softmax probabilities for the file rows given, in the order given:
  // rows.size() x classes float32, row-major. The network (the average, when
  // averaging is on) runs in evaluation mode and, on CUDA, on channels-last
  // input.
  [[nodiscard]] std::vector<float> predict(std::span<const std::int64_t> rows,
                                           const PassProgress& progress = {});

  // A small input and what the network answers for it now, in evaluation
  // mode and full precision: stored in a checkpoint, it lets a reader check
  // that it rebuilt the same network (`mic ckptinfo --verify`).
  [[nodiscard]] ckpt::SelfTest make_selftest(std::size_t samples = 2);

  // ---- resuming -------------------------------------------------------------------
  // The optimizer's and the gradient scaler's state. Throws ckpt::FormatError
  // when a saved state does not fit this optimizer and network.
  [[nodiscard]] std::vector<ckpt::Array> training_state() const;
  void load_training_state(const std::vector<ckpt::Array>& arrays);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mic::engine
