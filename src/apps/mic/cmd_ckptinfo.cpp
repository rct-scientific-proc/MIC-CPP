// mic ckptinfo: what a checkpoint or weights file holds, and whether the
// network rebuilt from it answers as the one that wrote it did.
#include "apps/mic/commands.h"

#include "ckpt/checkpoint.h"
#include "engine/predict.h"
#include "engine/torch_file.h"

#include <algorithm>
#include <format>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

namespace mic::app {

int run_ckptinfo(const CkptInfoOptions& options) {
  const std::optional<std::string> found = ckpt::find_checkpoint(options.path, "best");
  if (!found) {
    throw std::runtime_error(std::format("no checkpoint found at {}", options.path));
  }
  // A state dict saved by PyTorch is a weights file in another container.
  const bool torch_file = engine::is_torch_file(*found);
  const ckpt::Checkpoint checkpoint = engine::load_weights(*found);
  const ckpt::Meta& meta = checkpoint.meta;
  const bool weights = checkpoint.kind == ckpt::Kind::weights;

  std::cout << (weights ? "weights: " : "checkpoint: ") << *found
            << (torch_file ? " (a PyTorch state dict)" : "") << '\n';
  std::cout << std::format("  network: {}, {:.2f} M parameters in {} tensors\n", meta.arch,
                           static_cast<double>(checkpoint.parameter_count()) / 1e6,
                           checkpoint.model.size());
  if (weights) {
    std::cout << std::format("  outputs: {} (the final layer is replaced when training "
                             "starts from these weights)\n", meta.outputs);
    std::cout << std::format("  input: {} channels\n", meta.in_channels);
  } else {
    std::cout << std::format("  classes: {} ({} genuine + hard_negative)\n", meta.classes.size(),
                             meta.classes.size() - 1);
    std::cout << std::format("  input: {} channels, {}x{}, ImageNet normalisation {}\n",
                             meta.in_channels, meta.input_height, meta.input_width,
                             meta.imagenet_norm ? "on" : "off");
    std::cout << std::format("  epoch: {}\n", meta.epoch);
    if (meta.per_class()) {
      const auto [low, high] =
          std::minmax_element(meta.class_thresholds.begin(), meta.class_thresholds.end());
      std::cout << std::format(
          "  thresholds: per-class [{:.4f} .. {:.4f}], global fallback {:.4f} for {} class{}\n",
          *low, *high, meta.threshold, meta.fallback_classes.size(),
          meta.fallback_classes.size() == 1 ? "" : "es");
    } else {
      std::cout << std::format("  threshold: {:.6f}\n", meta.threshold);
    }
    std::cout << std::format("  threshold floor: {:.4f}, recall aggregate: {}\n",
                             meta.min_threshold, meta.recall_agg);
    if (meta.confidence_weighting) {
      std::cout << std::format("  confidence weighting: {}, min {:g}{}\n",
                               meta.confidence_weighting->curve, meta.confidence_weighting->min,
                               meta.confidence_weighting->validation
                                   ? ", validation recall weighted too"
                                   : "");
    }
    for (const ckpt::Rescue& rescue : meta.rescue) {
      std::cout << std::format("  under rescue: {} (alpha {:.2f}, repeat {})\n",
                               meta.classes[static_cast<std::size_t>(rescue.class_index)],
                               rescue.alpha, rescue.repeat);
    }
    std::cout << (checkpoint.resumable
                      ? "  training state: in the file (mic train --resume can carry on from it)\n"
                      : checkpoint.has_training
                            ? "  training state: the trained weights beside the averaged ones, no "
                              "optimizer (a checkpoint for use, not for resuming)\n"
                            : "  training state: none (a checkpoint for use, not for resuming)\n");
  }

  if (torch_file) {
    // Such a file has no self-test; what can be checked is that it holds
    // the network's tensors, each in its shape, and nothing else.
    engine::check_fit(checkpoint);
    std::cout << std::format("  fit: every tensor of {} is in the file in its shape, and "
                             "nothing else is\n", meta.arch);
    if (options.verify) {
      throw std::runtime_error("--verify: the file carries no self-test to run");
    }
    return 0;
  }
  if (!checkpoint.selftest) {
    std::cout << "  self-test: none in the file\n";
    if (options.verify) {
      throw std::runtime_error("--verify: the file carries no self-test to run");
    }
    return 0;
  }
  if (!options.verify) {
    std::cout << std::format("  self-test: {} samples in the file (run with --verify)\n",
                             checkpoint.selftest->logits_shape[0]);
    return 0;
  }
  const engine::SelfTestResult result = engine::run_selftest(checkpoint, options.device);
  std::cout << std::format(
      "  self-test on {}: {} samples x {} outputs, largest difference {:.3g} against logits "
      "up to {:.3g} (allowed {:.3g}) - {}\n",
      result.device, result.samples, result.outputs, result.max_abs_error, result.max_abs_logit,
      result.tolerance, result.passed ? "passed" : "FAILED");
  if (!result.passed) {
    throw std::runtime_error(
        "the network rebuilt from this file does not reproduce the outputs stored in it");
  }
  return 0;
}

}  // namespace mic::app
