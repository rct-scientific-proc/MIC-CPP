#include "ckpt/checkpoint.h"

#include "h5/h5.h"
#include "util/path.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace mic::ckpt {

namespace {

namespace fs = std::filesystem;
// Keys stay in the order they were written, so a file read and saved again
// reads the same to a person.
using Json = nlohmann::ordered_json;

// The command a person runs to convert a PyTorch checkpoint. It is text for
// error messages and nothing else: this program starts no other program.
constexpr const char* kConvertCommand = "python cpp/tools/pt_to_mic.py";

// ---- storage that is still settling -----------------------------------------
// A slow or networked disk can refuse to reopen, replace or delete a file the
// process wrote a moment ago. Those refusals are worth waiting out; a missing
// folder or a full disk is not.
constexpr std::array<double, 8> kRetryDelays{0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 16.0, 16.0};

bool transient(const std::error_code& code) {
  for (const std::errc condition :
       {std::errc::permission_denied, std::errc::operation_not_permitted,
        std::errc::device_or_resource_busy, std::errc::resource_unavailable_try_again,
        std::errc::text_file_busy, std::errc::no_lock_available}) {
    if (code == condition) {
      return true;
    }
  }
  return false;
}

template <class Action>
void retry_io(Action&& action, const std::string& what) {
  for (std::size_t attempt = 0; attempt < kRetryDelays.size(); ++attempt) {
    try {
      action();
      return;
    } catch (const std::system_error& error) {
      if (!transient(error.code())) {
        throw;
      }
      std::cerr << std::format("[io] {}: {} - retry {}/{} in {:g}s\n", what,
                               error.code().message(), attempt + 1, kRetryDelays.size(),
                               kRetryDelays[attempt]);
      std::this_thread::sleep_for(std::chrono::duration<double>(kRetryDelays[attempt]));
    }
  }
  action();
}

// Opens the file through the C++ runtime and closes it again. HDF5 reports a
// file it cannot open without saying why; this does, which is what tells a
// busy file from a missing one.
void probe(const fs::path& path, std::ios::openmode mode, const char* verb) {
  errno = 0;
  const std::fstream stream(path, mode | std::ios::binary);
  if (!stream) {
    const int code = errno != 0 ? errno : EIO;
    throw std::system_error(code, std::generic_category(),
                            std::format("cannot {} '{}'", verb, util::to_utf8(path)));
  }
}

// Asks the system to put a file that was just written on the disk itself.
// Best effort: where it cannot be done the file is as safe as it was before.
void flush_to_disk(const fs::path& path) noexcept {
#ifdef _WIN32
  const HANDLE handle = CreateFileW(path.c_str(), GENERIC_WRITE,
                                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                    nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (handle != INVALID_HANDLE_VALUE) {
    FlushFileBuffers(handle);
    CloseHandle(handle);
  }
#else
  const int descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (descriptor >= 0) {
    ::fsync(descriptor);
    ::close(descriptor);
  }
#endif
}

// The same for a folder's list of names, after a rename in it. Windows keeps
// that list safe by itself.
void flush_folder(const fs::path& folder) noexcept {
#ifndef _WIN32
  const fs::path where = folder.empty() ? fs::path(".") : folder;
  const int descriptor = ::open(where.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (descriptor >= 0) {
    ::fsync(descriptor);
    ::close(descriptor);
  }
#else
  (void)folder;
#endif
}

bool ends_with(std::string_view text, std::string_view suffix) {
  return text.size() >= suffix.size() && text.substr(text.size() - suffix.size()) == suffix;
}

bool is_pytorch_name(std::string_view name) {
  return ends_with(name, ".pt") || ends_with(name, ".pth");
}

// ---- /meta ------------------------------------------------------------------

[[noreturn]] void bad_meta(const std::string& path, const std::string& what) {
  throw FormatError(std::format("{}: /meta: {}", path, what));
}

// A JSON number, or null for a value that was not finite when written.
double number(const std::string& path, const Json& object, const char* key, double fallback) {
  const auto found = object.find(key);
  if (found == object.end()) {
    return fallback;
  }
  if (found->is_null()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (!found->is_number()) {
    bad_meta(path, std::format("'{}' must be a number", key));
  }
  return found->get<double>();
}

std::int64_t integer(const std::string& path, const Json& object, const char* key,
                     std::int64_t fallback) {
  const auto found = object.find(key);
  if (found == object.end() || found->is_null()) {
    return fallback;
  }
  if (!found->is_number_integer()) {
    bad_meta(path, std::format("'{}' must be an integer", key));
  }
  return found->get<std::int64_t>();
}

bool boolean(const std::string& path, const Json& object, const char* key, bool fallback) {
  const auto found = object.find(key);
  if (found == object.end() || found->is_null()) {
    return fallback;
  }
  if (!found->is_boolean()) {
    bad_meta(path, std::format("'{}' must be true or false", key));
  }
  return found->get<bool>();
}

std::string text(const std::string& path, const Json& object, const char* key,
                 const std::string& fallback) {
  const auto found = object.find(key);
  if (found == object.end() || found->is_null()) {
    return fallback;
  }
  if (!found->is_string()) {
    bad_meta(path, std::format("'{}' must be a string", key));
  }
  return found->get<std::string>();
}

constexpr std::array<const char*, 16> kTypedKeys{
    "arch",          "outputs",        "classes",          "in_channels",
    "input_size",    "imagenet_norm",  "epoch",            "threshold",
    "threshold_mode", "class_thresholds", "fallback_classes", "min_threshold",
    "recall_agg",    "confidence_weighting", "rescue",     "hard_negative_index"};

Meta parse_meta(const std::string& path, Kind kind, const std::string& json_text) {
  Json root;
  try {
    root = Json::parse(json_text);
  } catch (const Json::exception& error) {
    bad_meta(path, std::format("not valid JSON ({})", error.what()));
  }
  if (!root.is_object()) {
    bad_meta(path, "must be a JSON object");
  }

  Meta meta;
  meta.arch = text(path, root, "arch", "");
  if (meta.arch.empty()) {
    bad_meta(path, "'arch' is missing");
  }
  meta.in_channels = static_cast<int>(integer(path, root, "in_channels", 3));
  if (meta.in_channels < 1) {
    bad_meta(path, "'in_channels' must be at least 1");
  }

  if (kind == Kind::weights) {
    meta.outputs = integer(path, root, "outputs", 0);
    if (meta.outputs < 1) {
      bad_meta(path, "'outputs' must be at least 1");
    }
  } else {
    const auto classes = root.find("classes");
    if (classes == root.end() || !classes->is_array() || classes->empty()) {
      bad_meta(path, "'classes' must be a list of class names");
    }
    for (const Json& name : *classes) {
      if (!name.is_string()) {
        bad_meta(path, "'classes' must be a list of class names");
      }
      meta.classes.push_back(name.get<std::string>());
    }
    if (meta.classes.back() != "hard_negative") {
      bad_meta(path, std::format("the last class must be 'hard_negative', got '{}'",
                                 meta.classes.back()));
    }
    meta.outputs = static_cast<std::int64_t>(meta.classes.size());
    const auto genuine = meta.classes.size() - 1;

    if (const auto size = root.find("input_size"); size != root.end() && !size->is_null()) {
      if (!size->is_array() || size->size() != 2 || !(*size)[0].is_number_integer() ||
          !(*size)[1].is_number_integer()) {
        bad_meta(path, "'input_size' must be [height, width]");
      }
      meta.input_height = (*size)[0].get<std::int64_t>();
      meta.input_width = (*size)[1].get<std::int64_t>();
    }
    if (meta.input_height < 32 || meta.input_width < 32) {
      bad_meta(path, "'input_size' must be at least 32 pixels a side");
    }
    meta.imagenet_norm = boolean(path, root, "imagenet_norm", false);
    meta.epoch = static_cast<int>(integer(path, root, "epoch", 0));
    if (!root.contains("threshold")) {
      bad_meta(path, "'threshold' is missing");
    }
    meta.threshold = number(path, root, "threshold", 0.0);
    meta.min_threshold = number(path, root, "min_threshold", 0.0);
    meta.threshold_mode = text(path, root, "threshold_mode", "global");
    if (meta.threshold_mode != "global" && meta.threshold_mode != "per-class") {
      bad_meta(path, std::format("'threshold_mode' must be 'global' or 'per-class', got '{}'",
                                 meta.threshold_mode));
    }
    meta.recall_agg = text(path, root, "recall_agg", "macro");
    if (meta.recall_agg != "macro" && meta.recall_agg != "harmonic" &&
        meta.recall_agg != "min") {
      bad_meta(path, std::format("'recall_agg' must be macro, harmonic or min, got '{}'",
                                 meta.recall_agg));
    }

    if (const auto found = root.find("class_thresholds");
        found != root.end() && !found->is_null()) {
      if (!found->is_array() || found->size() != genuine) {
        bad_meta(path, std::format("'class_thresholds' must hold one number per genuine "
                                   "class ({})", genuine));
      }
      for (const Json& value : *found) {
        if (!value.is_number()) {
          bad_meta(path, "'class_thresholds' must hold numbers");
        }
        meta.class_thresholds.push_back(value.get<double>());
      }
    }
    if (const auto found = root.find("fallback_classes");
        found != root.end() && !found->is_null()) {
      if (!found->is_array()) {
        bad_meta(path, "'fallback_classes' must be a list of class indices");
      }
      for (const Json& value : *found) {
        if (!value.is_number_integer() || value.get<std::int64_t>() < 0 ||
            value.get<std::int64_t>() >= static_cast<std::int64_t>(genuine)) {
          bad_meta(path, "'fallback_classes' must be a list of genuine class indices");
        }
        meta.fallback_classes.push_back(value.get<int>());
      }
    }
    if (const auto found = root.find("confidence_weighting");
        found != root.end() && !found->is_null()) {
      if (!found->is_object()) {
        bad_meta(path, "'confidence_weighting' must be an object or null");
      }
      ConfidenceWeighting weighting;
      weighting.validation = boolean(path, *found, "validation", false);
      weighting.min = number(path, *found, "min", 0.0);
      weighting.curve = text(path, *found, "curve", "linear");
      meta.confidence_weighting = weighting;
    }
    if (const auto found = root.find("rescue"); found != root.end() && !found->is_null()) {
      if (!found->is_array()) {
        bad_meta(path, "'rescue' must be a list");
      }
      for (const Json& entry : *found) {
        if (!entry.is_object()) {
          bad_meta(path, "'rescue' must be a list of objects");
        }
        Rescue rescue;
        rescue.class_index = static_cast<int>(integer(path, entry, "class", -1));
        if (rescue.class_index < 0 || rescue.class_index >= static_cast<int>(genuine)) {
          bad_meta(path, "'rescue' names a class that is not a genuine class");
        }
        rescue.alpha = number(path, entry, "alpha", 1.0);
        rescue.repeat = static_cast<int>(integer(path, entry, "repeat", 1));
        meta.rescue.push_back(rescue);
      }
    }
  }

  Json extra = Json::object();
  for (const auto& [key, value] : root.items()) {
    bool typed = false;
    for (const char* known : kTypedKeys) {
      typed = typed || key == known;
    }
    if (!typed) {
      extra[key] = value;
    }
  }
  meta.extra = extra.dump();
  return meta;
}

std::string dump_meta(const Checkpoint& checkpoint) {
  const Meta& meta = checkpoint.meta;
  Json root = Json::object();
  root["arch"] = meta.arch;
  if (checkpoint.kind == Kind::weights) {
    root["outputs"] = meta.outputs;
    root["in_channels"] = meta.in_channels;
  } else {
    root["classes"] = meta.classes;
    root["hard_negative_index"] = meta.hard_negative_index();
    root["in_channels"] = meta.in_channels;
    root["input_size"] = {meta.input_height, meta.input_width};
    root["imagenet_norm"] = meta.imagenet_norm;
    root["epoch"] = meta.epoch;
    root["threshold"] = meta.threshold;
    root["threshold_mode"] = meta.threshold_mode;
    if (meta.class_thresholds.empty()) {
      root["class_thresholds"] = nullptr;
    } else {
      root["class_thresholds"] = meta.class_thresholds;
    }
    root["fallback_classes"] = meta.fallback_classes;
    root["min_threshold"] = meta.min_threshold;
    root["recall_agg"] = meta.recall_agg;
    if (meta.confidence_weighting) {
      root["confidence_weighting"] = {{"validation", meta.confidence_weighting->validation},
                                      {"min", meta.confidence_weighting->min},
                                      {"curve", meta.confidence_weighting->curve}};
    } else {
      root["confidence_weighting"] = nullptr;
    }
    Json rescue = Json::array();
    for (const Rescue& entry : meta.rescue) {
      rescue.push_back(
          {{"class", entry.class_index}, {"alpha", entry.alpha}, {"repeat", entry.repeat}});
    }
    root["rescue"] = std::move(rescue);
  }

  Json extra;
  try {
    extra = Json::parse(meta.extra.empty() ? std::string("{}") : meta.extra);
  } catch (const Json::exception& error) {
    throw std::invalid_argument(std::format("Meta::extra is not valid JSON ({})", error.what()));
  }
  if (!extra.is_object()) {
    throw std::invalid_argument("Meta::extra must be a JSON object");
  }
  for (const auto& [key, value] : extra.items()) {
    if (!root.contains(key)) {
      root[key] = value;
    }
  }
  // Non-finite numbers are written as null, which reads back as NaN.
  return root.dump(1);
}

// ---- arrays -----------------------------------------------------------------

std::vector<std::int64_t> signed_shape(const std::vector<hsize_t>& shape) {
  return std::vector<std::int64_t>(shape.begin(), shape.end());
}

std::vector<hsize_t> unsigned_shape(const std::vector<std::int64_t>& shape) {
  return std::vector<hsize_t>(shape.begin(), shape.end());
}

std::int64_t product(const std::vector<std::int64_t>& shape) {
  std::int64_t n = 1;
  for (const std::int64_t d : shape) {
    n *= d;
  }
  return n;
}

std::vector<float> read_floats(const std::string& path, hid_t group, const std::string& name,
                               std::vector<std::int64_t>& shape) {
  const h5::Dataset dataset = h5::open_dataset(group, name);
  const h5::DatasetInfo info = h5::describe(dataset);
  if (info.dtype != "float32") {
    throw FormatError(std::format("{}: /selftest/{} must be float32, found {}", path, name,
                                  info.dtype));
  }
  shape = signed_shape(info.shape);
  std::vector<float> values(info.element_count());
  h5::read_all(dataset, H5T_NATIVE_FLOAT, values.data());
  return values;
}

// Every dataset of a group of tensors, float32 or int64.
std::vector<Array> read_arrays(const std::string& path, hid_t file, const char* group_name) {
  std::vector<Array> arrays;
  const h5::Group group = h5::open_group(file, group_name);
  for (const std::string& name : h5::link_names(group.get())) {
    const h5::Dataset dataset = h5::open_dataset(group.get(), name);
    const h5::DatasetInfo info = h5::describe(dataset);
    Array array;
    array.name = name;
    array.shape = signed_shape(info.shape);
    hid_t memory_type = H5I_INVALID_HID;
    if (info.dtype == "float32") {
      array.type = ElementType::float32;
      memory_type = H5T_NATIVE_FLOAT;
    } else if (info.dtype == "int64") {
      array.type = ElementType::int64;
      memory_type = H5T_NATIVE_INT64;
    } else {
      throw FormatError(std::format("{}: /{}/{} must be float32 or int64, found {}", path,
                                    group_name, name, info.dtype));
    }
    array.data.resize(info.element_count() * element_bytes(array.type));
    h5::read_all(dataset, memory_type, array.data.data());
    arrays.push_back(std::move(array));
  }
  return arrays;
}

void write_arrays(hid_t file, const char* group_name, const std::vector<Array>& arrays) {
  const h5::Group group = h5::create_group(file, group_name);
  for (const Array& array : arrays) {
    const bool floats = array.type == ElementType::float32;
    h5::write_dataset(group.get(), array.name, floats ? H5T_IEEE_F32LE : H5T_STD_I64LE,
                      floats ? H5T_NATIVE_FLOAT : H5T_NATIVE_INT64, unsigned_shape(array.shape),
                      array.data.data());
  }
}

Checkpoint read_file(const std::string& path, bool with_arrays, bool with_training) {
  const std::scoped_lock lock(h5::library_mutex());
  h5::quiet_errors();
  if (H5Fis_accessible(path.c_str(), H5P_DEFAULT) <= 0) {
    H5Eclear2(H5E_DEFAULT);
    std::string message = std::format("{} is not an HDF5 file", path);
    if (is_pytorch_name(path)) {
      message += std::format(": it looks like a PyTorch checkpoint. Convert it with: {} "
                             "checkpoint \"{}\"", kConvertCommand, path);
    }
    throw FormatError(message);
  }
  const h5::File file = h5::open_file(path);

  const std::optional<std::string> format = h5::read_string_attribute(file.get(), "mic_format");
  if (!format) {
    throw FormatError(std::format(
        "{} is an HDF5 file but not a mic checkpoint (it has no mic_format attribute){}", path,
        h5::link_exists(file.get(), "images") ? ": it looks like a dataset file" : ""));
  }
  Checkpoint checkpoint;
  if (*format == "checkpoint") {
    checkpoint.kind = Kind::checkpoint;
  } else if (*format == "weights") {
    checkpoint.kind = Kind::weights;
  } else if (*format == "detector") {
    throw FormatError(std::format(
        "{} is a detector (mic detect-train), not a classifier's checkpoint", path));
  } else {
    throw FormatError(std::format("{}: unknown mic_format '{}'", path, *format));
  }
  const std::int64_t version =
      h5::read_integer_attribute(file.get(), "mic_format_version").value_or(1);
  if (version > kFormatVersion) {
    throw FormatError(std::format("{} is in format version {}; this mic reads up to version {}",
                                  path, version, kFormatVersion));
  }

  if (!h5::is_dataset(file.get(), "meta")) {
    throw FormatError(std::format("{}: missing /meta", path));
  }
  const std::vector<std::string> meta_text = h5::read_strings(h5::open_dataset(file.get(), "meta"));
  if (meta_text.size() != 1) {
    throw FormatError(std::format("{}: /meta must hold one string", path));
  }
  checkpoint.meta = parse_meta(path, checkpoint.kind, meta_text.front());

  if (!h5::link_exists(file.get(), "model")) {
    throw FormatError(std::format("{}: missing /model", path));
  }
  checkpoint.has_training = h5::link_exists(file.get(), "training");
  if (checkpoint.has_training) {
    const h5::Group group = h5::open_group(file.get(), "training");
    for (const std::string& name : h5::link_names(group.get())) {
      checkpoint.resumable = checkpoint.resumable || name.starts_with("optimizer.") ||
                             name == kResumeMarker;
    }
  }
  if (with_training && checkpoint.has_training) {
    checkpoint.training = read_arrays(path, file.get(), "training");
  }
  if (!with_arrays) {
    return checkpoint;
  }

  checkpoint.model = read_arrays(path, file.get(), "model");
  if (checkpoint.model.empty()) {
    throw FormatError(std::format("{}: /model holds no tensors", path));
  }

  if (h5::link_exists(file.get(), "selftest")) {
    const h5::Group group = h5::open_group(file.get(), "selftest");
    if (!h5::is_dataset(group.get(), "input") || !h5::is_dataset(group.get(), "logits")) {
      throw FormatError(std::format("{}: /selftest must hold 'input' and 'logits'", path));
    }
    SelfTest selftest;
    selftest.input = read_floats(path, group.get(), "input", selftest.input_shape);
    selftest.logits = read_floats(path, group.get(), "logits", selftest.logits_shape);
    if (selftest.input_shape.size() != 4 || selftest.logits_shape.size() != 2 ||
        selftest.input_shape[0] != selftest.logits_shape[0] || selftest.input_shape[0] < 1) {
      throw FormatError(std::format(
          "{}: /selftest must be an (N, C, H, W) input and its (N, outputs) logits", path));
    }
    checkpoint.selftest = std::move(selftest);
  }
  return checkpoint;
}

void write_file(const Checkpoint& checkpoint, const std::string& path) {
  const std::string meta = dump_meta(checkpoint);
  const std::scoped_lock lock(h5::library_mutex());
  h5::quiet_errors();
  const h5::File file = h5::create_file(path);
  h5::write_attribute(file.get(), "mic_format",
                      std::string(checkpoint.kind == Kind::weights ? "weights" : "checkpoint"));
  h5::write_attribute(file.get(), "mic_format_version", kFormatVersion);
  h5::write_string(file.get(), "meta", meta);

  write_arrays(file.get(), "model", checkpoint.model);
  if (!checkpoint.training.empty()) {
    write_arrays(file.get(), "training", checkpoint.training);
  }
  if (checkpoint.selftest) {
    const h5::Group group = h5::create_group(file.get(), "selftest");
    h5::write_dataset(group.get(), "input", H5T_IEEE_F32LE, H5T_NATIVE_FLOAT,
                      unsigned_shape(checkpoint.selftest->input_shape),
                      checkpoint.selftest->input.data());
    h5::write_dataset(group.get(), "logits", H5T_IEEE_F32LE, H5T_NATIVE_FLOAT,
                      unsigned_shape(checkpoint.selftest->logits_shape),
                      checkpoint.selftest->logits.data());
  }
  h5::flush(file);
}

void check_arrays(const Checkpoint& checkpoint) {
  for (const std::vector<Array>* arrays : {&checkpoint.model, &checkpoint.training}) {
    for (const Array& array : *arrays) {
      if (array.name.empty() || array.name.find('/') != std::string::npos) {
        throw std::invalid_argument(std::format("'{}' is not a usable tensor name", array.name));
      }
      const auto expected =
          static_cast<std::size_t>(product(array.shape)) * element_bytes(array.type);
      if (array.data.size() != expected) {
        throw std::invalid_argument(std::format("tensor '{}' holds {} bytes, its shape needs {}",
                                                array.name, array.data.size(), expected));
      }
    }
  }
  if (checkpoint.selftest) {
    const SelfTest& selftest = *checkpoint.selftest;
    if (selftest.input.size() != static_cast<std::size_t>(product(selftest.input_shape)) ||
        selftest.logits.size() != static_cast<std::size_t>(product(selftest.logits_shape))) {
      throw std::invalid_argument("the self-test's data does not match its shapes");
    }
  }
}

// When a file was last written, for ordering only.
fs::file_time_type modified(const fs::path& path) {
  std::error_code error;
  const fs::file_time_type time = fs::last_write_time(path, error);
  return error ? fs::file_time_type::min() : time;
}

// Files in directory named "<role>_*<suffix>", oldest first (name order
// within one timestamp: the names carry their own time stamp).
std::vector<fs::path> role_files(const fs::path& directory, std::string_view role,
                                 std::string_view suffix) {
  std::vector<std::pair<fs::file_time_type, fs::path>> found;
  std::error_code error;
  const std::string prefix = std::string(role) + "_";
  for (fs::directory_iterator it(directory, error), end; !error && it != end;
       it.increment(error)) {
    const std::string name = util::to_utf8(it->path().filename());
    if (name.size() > prefix.size() + suffix.size() && name.starts_with(prefix) &&
        ends_with(name, suffix) && it->is_regular_file(error)) {
      found.emplace_back(modified(it->path()), it->path());
    }
  }
  std::sort(found.begin(), found.end());
  std::vector<fs::path> paths;
  for (auto& entry : found) {
    paths.push_back(std::move(entry.second));
  }
  return paths;
}

}  // namespace

std::size_t element_bytes(ElementType type) {
  return type == ElementType::float32 ? sizeof(float) : sizeof(std::int64_t);
}

std::int64_t Array::elements() const noexcept { return product(shape); }

std::int64_t Checkpoint::parameter_count() const noexcept {
  std::int64_t total = 0;
  for (const Array& array : model) {
    const bool buffer = ends_with(array.name, ".running_mean") ||
                        ends_with(array.name, ".running_var") ||
                        ends_with(array.name, ".num_batches_tracked");
    total += buffer ? 0 : array.elements();
  }
  return total;
}

Checkpoint load(const std::string& path, bool with_arrays, bool with_training) {
  const fs::path file = util::to_path(path);
  retry_io([&file] { probe(file, std::ios::in, "open"); },
           "open " + util::to_utf8(file.filename()));
  return read_file(path, with_arrays, with_training);
}

void save(const Checkpoint& checkpoint, const std::string& path) {
  check_arrays(checkpoint);
  const fs::path target = util::to_path(path);
  fs::path temporary = target;
  temporary += ".tmp";
  const std::string temporary_text = util::to_utf8(temporary);

  try {
    retry_io(
        [&] {
          probe(temporary, std::ios::out | std::ios::trunc, "create");
          write_file(checkpoint, temporary_text);
        },
        "write " + util::to_utf8(temporary.filename()));
  } catch (...) {
    // Half a file is of no use to anyone: it does not stay behind.
    std::error_code ignored;
    fs::remove(temporary, ignored);
    throw;
  }
  // On the disk before it takes the place of the file that was there - and
  // before the caller deletes the checkpoint before that one. A rename is
  // safe against a crash only for data that has left the system's cache;
  // without this, power lost just after a save can leave a run with no
  // checkpoint it can read.
  flush_to_disk(temporary);
  retry_io([&] { fs::rename(temporary, target); },
           "replace " + util::to_utf8(target.filename()));
  flush_folder(target.parent_path());
}

std::string checkpoint_name(std::string_view role, int epoch, double recall,
                            double specificity) {
  const auto now = std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now());
  const std::string spec = std::isnan(specificity) ? "nan" : std::format("{:.4f}", specificity);
  return std::format("{}_e{:04d}_rec{:.4f}_spec{}_{:%Y%m%dT%H%M%S}Z{}", role, epoch, recall,
                     spec, now, kCheckpointSuffix);
}

std::optional<std::string> find_checkpoint(const std::string& path, std::string_view role) {
  const fs::path given = util::to_path(path);
  std::error_code error;
  if (fs::is_regular_file(given, error)) {
    return path;
  }
  if (fs::is_directory(given, error)) {
    const std::vector<fs::path> candidates = role_files(given, role, kCheckpointSuffix);
    if (!candidates.empty()) {
      return util::to_utf8(candidates.back());
    }
  }
  return std::nullopt;
}

void prune_role(const std::string& directory, std::string_view role, const std::string& keep) {
  const fs::path folder = util::to_path(directory);
  const fs::path kept = util::to_path(keep);
  std::vector<fs::path> doomed;
  for (const fs::path& path : role_files(folder, role, kCheckpointSuffix)) {
    // The one to keep is told by its name first: asking the file system
    // whether two paths are one file can fail (a busy share), and a failure
    // must not read as "another file".
    std::error_code error;
    const bool same = path.filename() == kept.filename() ||
                      (fs::equivalent(path, kept, error) && !error);
    if (!same) {
      doomed.push_back(path);
    }
  }
  const std::string temporary_suffix = std::string(kCheckpointSuffix) + ".tmp";
  for (const fs::path& path : role_files(folder, role, temporary_suffix)) {
    doomed.push_back(path);
  }
  for (const fs::path& path : doomed) {
    try {
      retry_io(
          [&path] {
            std::error_code error;
            fs::remove(path, error);
            if (error) {
              throw std::system_error(error, "cannot delete '" + util::to_utf8(path) + "'");
            }
          },
          "delete " + util::to_utf8(path.filename()));
    } catch (const std::system_error& error) {
      std::cerr << std::format("WARNING: could not delete {} ({}); leaving it in place\n",
                               util::to_utf8(path), error.code().message());
    }
  }
}

std::string conversion_hint(const std::string& path, std::string_view role) {
  const fs::path given = util::to_path(path);
  std::error_code error;
  bool pytorch = false;
  if (fs::is_regular_file(given, error)) {
    pytorch = is_pytorch_name(path);
  } else if (fs::is_directory(given, error)) {
    pytorch = !role_files(given, role, ".pt").empty() ||
              fs::exists(given / (std::string(role) + ".pt"), error);
  }
  return pytorch ? std::format("{} checkpoint \"{}\"", kConvertCommand, path) : std::string();
}

}  // namespace mic::ckpt

namespace mic::ckpt {

namespace {

Archive read_archive(const std::string& path, std::string_view expected, bool with_arrays) {
  const std::scoped_lock lock(h5::library_mutex());
  h5::quiet_errors();
  if (H5Fis_accessible(path.c_str(), H5P_DEFAULT) <= 0) {
    H5Eclear2(H5E_DEFAULT);
    throw FormatError(std::format("{} is not an HDF5 file", path));
  }
  const h5::File file = h5::open_file(path);
  const std::optional<std::string> format = h5::read_string_attribute(file.get(), "mic_format");
  if (!format) {
    throw FormatError(std::format("{} is an HDF5 file but not one mic wrote", path));
  }
  if (*format != expected) {
    const std::string kind = *format == "checkpoint" ? "a classifier's checkpoint"
                             : *format == "weights"  ? "a weights file"
                                                     : "a " + *format;
    throw FormatError(std::format("{} is {}, not a {}", path, kind, expected));
  }
  const std::int64_t version =
      h5::read_integer_attribute(file.get(), "mic_format_version").value_or(1);
  if (version > kFormatVersion) {
    throw FormatError(std::format("{} is in format version {}; this mic reads up to version {}",
                                  path, version, kFormatVersion));
  }
  if (!h5::is_dataset(file.get(), "meta")) {
    throw FormatError(std::format("{}: missing /meta", path));
  }
  const std::vector<std::string> meta = h5::read_strings(h5::open_dataset(file.get(), "meta"));
  if (meta.size() != 1) {
    throw FormatError(std::format("{}: /meta must hold one string", path));
  }
  Archive archive;
  archive.format = *format;
  archive.meta = meta.front();
  if (with_arrays) {
    if (!h5::link_exists(file.get(), "model")) {
      throw FormatError(std::format("{}: missing /model", path));
    }
    archive.model = read_arrays(path, file.get(), "model");
  }
  return archive;
}

}  // namespace

void save_archive(const Archive& archive, const std::string& path) {
  if (archive.format.empty() || archive.format == "checkpoint" || archive.format == "weights") {
    throw std::invalid_argument("an archive's format names a kind of its own");
  }
  Checkpoint arrays;
  arrays.model = archive.model;
  check_arrays(arrays);
  const fs::path target = util::to_path(path);
  fs::path temporary = target;
  temporary += ".tmp";
  const std::string temporary_text = util::to_utf8(temporary);
  retry_io(
      [&] {
        probe(temporary, std::ios::out | std::ios::trunc, "create");
        const std::scoped_lock lock(h5::library_mutex());
        h5::quiet_errors();
        const h5::File file = h5::create_file(temporary_text);
        h5::write_attribute(file.get(), "mic_format", archive.format);
        h5::write_attribute(file.get(), "mic_format_version", kFormatVersion);
        h5::write_string(file.get(), "meta", archive.meta);
        write_arrays(file.get(), "model", archive.model);
        h5::flush(file);
      },
      "write " + util::to_utf8(temporary.filename()));
  retry_io([&] { fs::rename(temporary, target); },
           "replace " + util::to_utf8(target.filename()));
}

Archive load_archive(const std::string& path, std::string_view format, bool with_arrays) {
  const fs::path file = util::to_path(path);
  retry_io([&file] { probe(file, std::ios::in, "open"); },
           "open " + util::to_utf8(file.filename()));
  return read_archive(path, format, with_arrays);
}

}  // namespace mic::ckpt
