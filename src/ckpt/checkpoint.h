// A checkpoint file: the network's weights and what is needed to use them.
//
// One HDF5 file, readable with h5py or any HDF5 viewer:
//
//   /                 attributes mic_format ("checkpoint" or "weights") and
//                     mic_format_version (1)
//   /meta             one variable-length UTF-8 string: a JSON object (below)
//   /model/<name>     one dataset per tensor of the network's state, under
//                     its torchvision name ("layer1.0.conv1.weight",
//                     "bn1.running_mean", "fc.bias", ...): float32, or int64
//                     for BatchNorm's num_batches_tracked
//   /selftest/input   optional. float32 (N, C, H, W): a model input, and
//   /selftest/logits  float32 (N, outputs): what the network that wrote the
//                     file answered for it, so a reader can check that it
//                     rebuilt the same network
//   /training/<name>  optional, in the checkpoints a run resumes from
//                     (last_*): the optimizer's tensors
//                     ("optimizer.<tensor>.exp_avg", ...), the gradient
//                     scaler's ("scaler.scale", ...) and the hard-negative
//                     miner's record ("miner.scores", "miner.seen"); float32
//                     or int64. An optimizer with no tensors of its own
//                     (SGD without momentum) leaves "resumable", one int64,
//                     in their place
//
// /meta of a checkpoint:
//   arch                 "resnet18" | "resnet34" | "resnet50" | "tiny"
//   classes              class names in label order; the last is hard_negative
//   hard_negative_index  the index of hard_negative: always the last class
//   in_channels          channels of the model input (3 unless the dataset
//                        has neither 1 nor 3 bands)
//   input_size           [height, width] the images are resized to
//   imagenet_norm        whether the input is normalised with ImageNet's
//                        mean and deviation
//   epoch                the epoch the weights are from
//   threshold            the operating threshold chosen on validation:
//                        accept a sample as genuine iff
//                        1 - P(hard_negative) >= threshold
//   threshold_mode       "global" | "per-class"
//   class_thresholds     null, or one threshold per genuine class (applied by
//                        predicted class) when threshold_mode is "per-class"
//   fallback_classes     genuine classes whose threshold is the global one
//   min_threshold        the floor the threshold was chosen above
//   recall_agg           "macro" | "harmonic" | "min"
//   confidence_weighting null, or {"validation", "min", "curve"}
//   rescue               [{"class", "alpha", "repeat"}]: classes the
//                        controller was still boosting at this checkpoint
// Any other key (config, val_metrics, source, ...) is kept as it is.
//
// /meta of a weights file (pretrained weights to start training from):
//   arch, outputs (width of the final layer), in_channels, plus other keys.
//
// This header is free of HDF5, LibTorch and the JSON library.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mic::ckpt {

inline constexpr std::string_view kCheckpointSuffix = ".ckpt.h5";
// The /training array that stands in for an optimizer's tensors when it has
// none, so that the file is still known as one a run carries on from.
inline constexpr std::string_view kResumeMarker = "resumable";
inline constexpr std::string_view kWeightsSuffix = ".weights.h5";
inline constexpr std::int64_t kFormatVersion = 1;

// The file is not a checkpoint this program can use. The message names the
// file and what is wrong with it.
class FormatError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

enum class Kind : std::uint8_t { checkpoint, weights };

enum class ElementType : std::uint8_t { float32, int64 };
std::size_t element_bytes(ElementType type);

// One tensor of the network's state. data holds the elements in row-major
// order, little-endian.
struct Array {
  std::string name;
  std::vector<std::int64_t> shape;
  ElementType type = ElementType::float32;
  std::vector<std::byte> data;

  [[nodiscard]] std::int64_t elements() const noexcept;
};

struct ConfidenceWeighting {
  bool validation = false;  // recall on validation was weighted too
  double min = 0.0;         // weight of a rating of 1
  std::string curve = "linear";
};

struct Rescue {
  int class_index = 0;
  double alpha = 1.0;
  int repeat = 1;
};

struct Meta {
  std::string arch;
  // Width of the network's final layer: classes.size() for a checkpoint.
  std::int64_t outputs = 0;
  std::vector<std::string> classes;  // empty for a weights file
  int in_channels = 3;
  std::int64_t input_height = 224;
  std::int64_t input_width = 224;
  bool imagenet_norm = false;
  int epoch = 0;
  double threshold = 0.5;
  std::string threshold_mode = "global";
  std::vector<double> class_thresholds;  // empty unless per-class
  std::vector<int> fallback_classes;
  double min_threshold = 0.0;
  std::string recall_agg = "macro";
  std::optional<ConfidenceWeighting> confidence_weighting;
  std::vector<Rescue> rescue;
  // Every other key of /meta, as the text of a JSON object.
  std::string extra = "{}";

  [[nodiscard]] bool per_class() const noexcept {
    return threshold_mode == "per-class" && !class_thresholds.empty();
  }
  [[nodiscard]] std::int64_t hard_negative_index() const noexcept {
    return static_cast<std::int64_t>(classes.size()) - 1;
  }
};

struct SelfTest {
  std::vector<std::int64_t> input_shape;   // (N, C, H, W)
  std::vector<float> input;
  std::vector<std::int64_t> logits_shape;  // (N, outputs)
  std::vector<float> logits;
};

struct Checkpoint {
  Kind kind = Kind::checkpoint;
  Meta meta;
  std::vector<Array> model;
  std::optional<SelfTest> selftest;
  // What training needs beside the weights to carry on where it stopped.
  // Empty in a checkpoint that is only for use (best_*).
  std::vector<Array> training;
  // Whether the file has a /training group, known even when load() was told
  // to leave the arrays out; and whether that group holds an optimizer's
  // state (or the mark of an optimizer that has none), which is what a run
  // needs to carry on (a smart run's milestone has the group for the trained
  // weights beside averaged ones, and no optimizer).
  bool has_training = false;
  bool resumable = false;

  // Elements of the trainable tensors: everything but BatchNorm's running
  // statistics and step counters.
  [[nodiscard]] std::int64_t parameter_count() const noexcept;
};

// Reads a checkpoint or weights file. path is UTF-8. Throws FormatError when
// the file is not one (a PyTorch .pt file gets a message naming the
// converter), mic::h5::Error or std::system_error when it cannot be read.
// with_arrays = false leaves model and selftest empty: the metadata alone.
// The training state is read only when asked for: it is twice the size of
// the weights and only a resumed run has a use for it.
Checkpoint load(const std::string& path, bool with_arrays = true, bool with_training = false);

// Writes a checkpoint through a temporary file beside path and one rename, so
// a reader never sees a half-written file. Storage that is still busy with
// the previous file (a network share, a scanned or synced folder) is retried
// for about a minute, each wait reported on stderr.
void save(const Checkpoint& checkpoint, const std::string& path);

// "best_e0041_rec0.9211_spec1.0000_20261218T153042Z.ckpt.h5". role is "best"
// or "last"; the stamp is the current UTC time.
std::string checkpoint_name(std::string_view role, int epoch, double recall, double specificity);

// What a checkpoint argument on the command line means: a file is used as it
// is; a run directory stands for its newest "<role>_*.ckpt.h5". Nothing when
// the path is neither or the directory holds none.
std::optional<std::string> find_checkpoint(const std::string& path, std::string_view role);

// Deletes the directory's other checkpoints of a role, and temporary files a
// failed write left, so that `keep` is the only one. A file that cannot be
// deleted is reported on stderr and left: a stale extra checkpoint does no
// harm, because find_checkpoint takes the newest.
void prune_role(const std::string& directory, std::string_view role, const std::string& keep);

// ---- the same layout for another kind of network ------------------------------------

// A file laid out as a checkpoint for a network that is not a classifier
// (the cascade's detector, engine/detector.h): the attribute mic_format names
// its kind, /meta is a JSON object of its own, /model holds its tensors.
struct Archive {
  std::string format;       // mic_format: neither "checkpoint" nor "weights"
  std::string meta = "{}";  // the text of a JSON object
  std::vector<Array> model;
};

// Written as save() writes a checkpoint: through a temporary file and a rename.
void save_archive(const Archive& archive, const std::string& path);

// Reads one whose mic_format is `format`. Throws FormatError, naming the file,
// for anything else: another kind, a checkpoint, not HDF5.
Archive load_archive(const std::string& path, std::string_view format, bool with_arrays = true);

// For the error after find_checkpoint finds nothing: if the path is a .pt
// file or a directory holding <role>_*.pt, the converter command that turns
// it into a checkpoint this program reads. Empty otherwise.
std::string conversion_hint(const std::string& path, std::string_view role);

}  // namespace mic::ckpt
