#include "cascade/detector_file.h"

#include <nlohmann/json.hpp>

#include <format>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace mic::cascade {

namespace {

using Json = nlohmann::ordered_json;

Json evaluation_object(const Evaluation& e) {
  Json out;
  out["images"] = e.images;
  out["objects"] = e.objects;
  out["proposals"] = e.proposals;
  out["recall"] = e.recall;
  out["false_alarms"] = e.false_alarms;
  out["average_precision"] = e.average_precision;
  out["threshold"] = e.threshold ? Json(*e.threshold) : Json(nullptr);
  out["recall_at_threshold"] = e.recall_at_threshold;
  out["false_alarms_at_threshold"] = e.false_alarms_at_threshold;
  return out;
}

Evaluation read_evaluation(const Json& j) {
  Evaluation e;
  e.images = j.value("images", std::int64_t{0});
  e.objects = j.value("objects", std::int64_t{0});
  e.proposals = j.value("proposals", std::int64_t{0});
  e.recall = j.value("recall", 0.0);
  e.false_alarms = j.value("false_alarms", 0.0);
  e.average_precision = j.value("average_precision", 0.0);
  if (const auto t = j.find("threshold"); t != j.end() && t->is_number()) {
    e.threshold = t->get<float>();
  }
  e.recall_at_threshold = j.value("recall_at_threshold", 0.0);
  e.false_alarms_at_threshold = j.value("false_alarms_at_threshold", 0.0);
  return e;
}

Split parse_split(const std::string& name) {
  if (name == "train") {
    return Split::train;
  }
  if (name == "validate") {
    return Split::validate;
  }
  if (name == "test") {
    return Split::test;
  }
  throw std::invalid_argument(std::format("'{}' is not a split", name));
}

}  // namespace

std::optional<Split> DetectorMeta::split_of(const std::string& path) const {
  for (const auto& [name, split] : splits) {
    if (name == path) {
      return split;
    }
  }
  return std::nullopt;
}

ImageSplits image_splits(const Project& project, const DetectorMeta& meta, bool use_group_splits,
                         std::optional<Split> new_split) {
  const bool by_group = use_group_splits && project.gives_sets();
  std::unordered_map<std::string, Split> trained;
  for (const auto& [path, split] : meta.splits) {
    trained.emplace(path, split);  // the first, as split_of
  }
  ImageSplits out;
  out.split.resize(project.images.size());
  for (std::size_t i = 0; i < project.images.size(); ++i) {
    const ProjectImage& image = project.images[i];
    if (by_group && !image.set) {
      out.in_no_set.push_back(i);
      continue;
    }
    if (const auto found = trained.find(image.path); found != trained.end()) {
      out.split[i] = found->second;
      if (by_group && *image.set != found->second) {
        out.moved.push_back(i);
      }
    } else if (by_group) {
      out.split[i] = image.set;
      out.by_project.push_back(i);
    } else if (new_split) {
      out.split[i] = new_split;
    } else {
      out.unnamed.push_back(i);
    }
  }
  return out;
}

std::string ImageSplits::notes(const Project& project, const std::string& detector) const {
  std::string text;
  if (!in_no_set.empty()) {
    text += std::format("  images in no set (the project's group_splits), left out: {} of "
                        "{}\n",
                        in_no_set.size(), project.images.size());
  }
  if (!by_project.empty()) {
    text += std::format("  images {} was not trained with, in the set the project gives "
                        "their group: {}\n",
                        detector, by_project.size());
  }
  if (!moved.empty()) {
    text += std::format("note: images the project gives another set than {} was trained "
                        "with: {}. The detector's is kept (train the detector again to move "
                        "them):\n",
                        detector, moved.size());
    for (std::size_t k = 0; k < moved.size() && k < 5; ++k) {
      const ProjectImage& image = project.images[moved[k]];
      text += std::format("    {}: {}, the project says {}\n", image.path,
                          split_name(*split[moved[k]]), split_name(*image.set));
    }
    if (moved.size() > 5) {
      text += std::format("    and {} more\n", moved.size() - 5);
    }
  }
  return text;
}

engine::DetectorOptions DetectorMeta::network(const std::string& device, bool amp) const {
  engine::DetectorOptions options;
  options.arch = arch;
  options.classes = static_cast<std::int64_t>(classes.size());
  options.bands = bands;
  options.imagenet_norm = imagenet_norm;
  options.device = device;
  options.amp = amp;
  return options;
}

std::vector<Proposal> propose(engine::Detector& detector, const GroundImage& image,
                              std::int64_t classes, double floor, double suppress,
                              std::int64_t max_count) {
  const engine::Detector::Maps maps =
      detector.run(image.bytes.values, image.bytes.height, image.bytes.width);
  const std::vector<Proposal> peaks =
      decode(maps.heat, maps.offset, classes, maps.height, maps.width, static_cast<float>(floor),
             std::numeric_limits<std::size_t>::max());
  return thin(image, peaks, suppress, static_cast<std::size_t>(max_count));
}

std::string evaluation_json(const Evaluation& evaluation) {
  return evaluation_object(evaluation).dump();
}

void save_detector(const DetectorFile& file, const std::string& path) {
  const DetectorMeta& m = file.meta;
  Json meta;
  meta["arch"] = m.arch;
  meta["classes"] = m.classes;
  meta["bands"] = m.bands;
  meta["in_channels"] = m.in_channels;
  meta["imagenet_norm"] = m.imagenet_norm;
  meta["metres"] = m.metres;
  meta["pixels"] = m.pixels;
  meta["object_metres"] = m.object_metres;
  meta["match_metres"] = m.match_metres;
  meta["suppress_metres"] = m.suppress_metres;
  meta["stride"] = m.stride;
  meta["threshold"] = m.threshold;
  meta["target_met"] = m.target_met;
  meta["floor"] = m.floor;
  meta["recall_target"] = m.recall_target;
  meta["max_proposals"] = m.max_proposals;
  meta["epoch"] = m.epoch;
  meta["val"] = evaluation_object(m.val);
  Json splits = Json::array();
  for (const auto& [name, split] : m.splits) {
    splits.push_back({{"path", name}, {"split", split_name(split)}});
  }
  meta["splits"] = std::move(splits);
  meta["config"] = Json::parse(m.config);
  ckpt::Archive archive;
  archive.format = "detector";
  archive.meta = meta.dump(1);
  archive.model = file.model;
  ckpt::save_archive(archive, path);
}

DetectorFile load_detector(const std::string& path, bool with_arrays) {
  ckpt::Archive archive = ckpt::load_archive(path, "detector", with_arrays);
  DetectorFile file;
  file.model = std::move(archive.model);
  DetectorMeta& m = file.meta;
  try {
    const Json meta = Json::parse(archive.meta);
    m.arch = meta.at("arch").get<std::string>();
    m.classes = meta.at("classes").get<std::vector<std::string>>();
    m.bands = meta.at("bands").get<std::int64_t>();
    m.in_channels = meta.at("in_channels").get<std::int64_t>();
    m.imagenet_norm = meta.at("imagenet_norm").get<bool>();
    m.metres = meta.at("metres").get<double>();
    m.pixels = meta.at("pixels").get<std::int64_t>();
    m.object_metres = meta.at("object_metres").get<double>();
    m.match_metres = meta.at("match_metres").get<double>();
    m.suppress_metres = meta.at("suppress_metres").get<double>();
    m.stride = meta.at("stride").get<std::int64_t>();
    m.threshold = meta.at("threshold").get<double>();
    m.target_met = meta.value("target_met", false);
    m.floor = meta.at("floor").get<double>();
    m.recall_target = meta.at("recall_target").get<double>();
    m.max_proposals = meta.value("max_proposals", std::int64_t{1000});
    m.epoch = meta.value("epoch", 0);
    if (const auto val = meta.find("val"); val != meta.end() && val->is_object()) {
      m.val = read_evaluation(*val);
    }
    for (const Json& entry : meta.at("splits")) {
      m.splits.emplace_back(entry.at("path").get<std::string>(),
                            parse_split(entry.at("split").get<std::string>()));
    }
    if (const auto config = meta.find("config"); config != meta.end()) {
      m.config = config->dump();
    }
  } catch (const std::exception& error) {
    throw ckpt::FormatError(std::format("{}: its /meta is not a detector's: {}", path, error.what()));
  }
  if (m.classes.empty() || m.bands < 1 || !(m.metres > 0.0) || m.pixels < 1 ||
      !(m.match_metres > 0.0) || m.max_proposals < 1) {
    throw ckpt::FormatError(std::format("{}: its /meta is not a detector's", path));
  }
  if (m.stride != kStride) {
    throw ckpt::FormatError(
        std::format("{}: a detector of stride {}; this mic reads stride {}", path, m.stride, kStride));
  }
  return file;
}

}  // namespace mic::cascade
