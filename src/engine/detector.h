// The cascade's detector (cascade.md, "The detector"): a CenterNet on a
// ResNet backbone - three transposed convolutions from the backbone's last
// map back up to a quarter of the input's size, and two heads on that grid:
// heat, one map per class (a sigmoid), and offset, two maps (x, y).
//
// Its state's names: the backbone's under "backbone." (torchvision's names
// after it, without the final layer), "neck.<i>.", "heat.<i>." and
// "offset.<i>.". No LibTorch in this header.
#pragma once

#include "ckpt/checkpoint.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace mic::engine {

struct DetectorOptions {
  std::string arch = "resnet18";  // resnet18, resnet34, resnet50 or tiny
  std::int64_t classes = 1;       // heat maps
  std::int64_t bands = 3;         // of the images it is given
  // Input normalised with ImageNet's mean and deviation (three bands, after
  // the bytes are scaled to 0..1).
  bool imagenet_norm = false;
  std::string device = "auto";    // "auto", "cuda" or "cpu"
  // Mixed precision (CUDA only): the network in half precision where that is
  // safe, the losses and the scores in single.
  bool amp = false;
  std::uint64_t seed = 0;         // the initial weights
};

class Detector {
 public:
  // Throws std::invalid_argument for options it cannot build, and
  // std::runtime_error when CUDA is asked for and not there.
  explicit Detector(const DetectorOptions& options);
  ~Detector();
  Detector(Detector&&) noexcept;
  Detector& operator=(Detector&&) noexcept;

  [[nodiscard]] const std::string& device() const noexcept;  // "cuda" or "cpu"
  [[nodiscard]] bool amp() const noexcept;  // mixed precision asked for, and on CUDA
  // The width of the first convolution: 3 for one band (repeated) or three,
  // the band count otherwise.
  [[nodiscard]] std::int64_t in_channels() const noexcept;
  [[nodiscard]] std::int64_t parameter_count() const;

  // A ResNet's weights (a weights file, a PyTorch state dict or a classifier
  // checkpoint) into the backbone: everything but its final layer, the first
  // convolution fitted to the band count as mic train fits it. Throws
  // ckpt::FormatError when they are for another network or do not fit.
  void load_backbone(const ckpt::Checkpoint& weights);

  // The whole state, by name; load_state takes back exactly what state gave.
  [[nodiscard]] std::vector<ckpt::Array> state() const;
  void load_state(const std::vector<ckpt::Array>& arrays);

  // AdamW over every parameter. Call before train_step.
  void start_training(double lr, double weight_decay);
  void set_learning_rate(double lr);

  struct Loss {
    double heat = 0.0;    // the focal loss of the heat maps, over the points
    double offset = 0.0;  // the L1 loss of the offsets, over the cells taught one
  };
  // One step on n tiles of size x size pixels: tiles holds (n, size, size,
  // bands) bytes; heat (n, classes, size / 4, size / 4) and offset (n, 2,
  // size / 4, size / 4) the targets, centre (n, size / 4, size / 4) the cells
  // an offset is taught at, points the points drawn. size must be a multiple
  // of 32.
  Loss train_step(std::span<const std::uint8_t> tiles, std::int64_t n, std::int64_t size,
                  std::span<const float> heat, std::span<const float> offset,
                  std::span<const std::uint8_t> centre, std::int64_t points);

  // What the network answers for one image of height x width x bands bytes,
  // padded with zeros on the right and below to a multiple of 32: the grid
  // of ceil(height / 4) x ceil(width / 4) cells, heat as scores 0..1.
  struct Maps {
    std::int64_t height = 0;
    std::int64_t width = 0;
    std::vector<float> heat;    // (classes, height, width)
    std::vector<float> offset;  // (2, height, width)
  };
  Maps run(std::span<const std::uint8_t> image, std::int64_t height, std::int64_t width);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// The widths of the transposed convolutions and of the heads (cascade.md's
// table): 256, 128, 64 and 64 for the ResNets, 32, 32, 32 and 16 for tiny.
struct DetectorWidths {
  std::int64_t neck[3];
  std::int64_t head;
};
DetectorWidths detector_widths(const std::string& arch);

}  // namespace mic::engine
