#include "cascade/detect.h"

#include "cascade/detector_file.h"
#include "cascade/ground.h"
#include "cascade/match.h"
#include "cascade/progress.h"
#include "cascade/project.h"
#include "engine/scorer.h"
#include "image/image.h"
#include "metrics/metrics.h"
#include "util/made_dirs.h"
#include "util/path.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <ostream>
#include <span>
#include <stdexcept>
#include <system_error>

namespace mic::cascade {

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;

// An image to run over, with its labels when it comes from a project.
struct Source {
  ProjectImage image;
  bool labelled = false;
};

std::vector<Source> image_sources(const std::vector<std::string>& arguments) {
  std::vector<Source> out;
  for (const std::string& argument : arguments) {
    const fs::path path = util::to_path(argument);
    std::vector<std::string> files;
    if (fs::is_directory(path)) {
      for (const fs::directory_entry& entry : fs::directory_iterator(path)) {
        const std::string name = util::to_utf8(entry.path());
        if (entry.is_regular_file() && image::has_image_extension(name)) {
          files.push_back(name);
        }
      }
      std::sort(files.begin(), files.end());
      if (files.empty()) {
        throw std::runtime_error(std::format("{}: no image files in this folder", argument));
      }
    } else if (fs::is_regular_file(path)) {
      files.push_back(argument);
    } else {
      throw std::runtime_error(std::format("{}: no such file or folder", argument));
    }
    for (std::string& file : files) {
      Source source;
      source.image.path = file;
      source.image.resolved = file;
      source.image.name = util::to_utf8(util::to_path(file).filename());
      out.push_back(std::move(source));
    }
  }
  return out;
}

std::string percent(double value) { return std::format("{:.0f}%", value * 100.0); }

// As GeoLabeller writes its own detections: positions to 2 decimals, scores
// to 4, sizes to 1.
double rounded(double value, int decimals) {
  const double scale = std::pow(10.0, decimals);
  return std::nearbyint(value * scale) / scale;
}

}  // namespace

DetectResult run_detect(const DetectOptions& o, std::ostream& log) {
  if (o.project.empty() == o.images.empty()) {
    throw std::invalid_argument("give a project or image files, not both");
  }
  if (o.split && o.project.empty()) {
    throw std::invalid_argument("--split goes with --project");
  }
  if (o.threshold && (!(*o.threshold > 0.0) || *o.threshold >= 1.0)) {
    throw std::invalid_argument("--threshold must be above 0 and below 1");
  }
  if (o.gsd && !(*o.gsd > 0.0)) {
    throw std::invalid_argument("--gsd must be above 0");
  }
  if (o.out.empty()) {
    throw std::invalid_argument("no output file");
  }
  const DetectorFile file = load_detector(o.detector);
  const DetectorMeta& meta = file.meta;
  const double threshold = o.threshold.value_or(meta.threshold);
  const auto classes = static_cast<std::int64_t>(meta.classes.size());

  // ---- the images ---------------------------------------------------------------------
  std::vector<Source> sources;
  std::string split_notes;
  if (!o.project.empty()) {
    const Project project = read_project(o.project, o.image_dirs);
    if (project.classes != meta.classes) {
      throw ProjectError(std::format(
          "{}: its classes are not the ones {} was trained on (the same names, in the same "
          "order)",
          project.path, o.detector));
    }
    // Every image; or, of a split, the ones mining gives it.
    bool by_group = false;
    if (o.split) {
      const ImageSplits sets =
          image_splits(project, meta, !o.ignore_group_splits, std::nullopt);
      for (std::size_t i = 0; i < project.images.size(); ++i) {
        if (sets.split[i] == o.split) {
          sources.push_back(Source{project.images[i], true});
        }
      }
      split_notes = sets.notes(project, o.detector);
      by_group = !o.ignore_group_splits && project.gives_sets();
    } else {
      for (const ProjectImage& image : project.images) {
        sources.push_back(Source{image, true});
      }
    }
    if (sources.empty()) {
      throw ProjectError(std::format(
          "{}: no image {}", project.path,
          o.split ? std::format("in the {} split of {}{}", split_name(*o.split), o.detector,
                                by_group ? ", nor by the project's group_splits" : "")
                  : std::string("to run over")));
    }
    // Each of them with a file of its own, known before the first is read.
    std::vector<const ProjectImage*> chosen;
    for (const Source& source : sources) {
      chosen.push_back(&source.image);
    }
    require_image_files(project.path, chosen);
  } else {
    sources = image_sources(o.images);
  }

  // The folder for the detections is made, and a file written in it, before
  // the networks run: a path that cannot be written is found now. The file
  // itself is written beside its name and renamed, so detections that are
  // there stay whole until the new ones are.
  const fs::path out = util::to_path(o.out);
  fs::path temporary = out;
  temporary += ".tmp";
  util::MadeDirectories folder(out.parent_path());
  const auto write_text = [&](const std::string& text) {
    std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
    stream << text;
    stream.close();
    if (!stream) {
      std::error_code ignored;
      fs::remove(temporary, ignored);
      throw std::runtime_error(std::format("cannot write {}", o.out));
    }
  };
  write_text("");
  {
    std::error_code ignored;
    fs::remove(temporary, ignored);
  }

  // ---- the two networks ---------------------------------------------------------------
  engine::Detector detector(meta.network(o.device, o.amp));
  detector.load_state(file.model);
  const ckpt::Meta& cmeta = o.classifier.meta;
  engine::ScorerOptions scorer_options;
  scorer_options.device = o.device;
  scorer_options.amp = o.amp;
  scorer_options.batch_size = o.batch_size;
  engine::Scorer scorer(o.classifier, scorer_options);
  metrics::Thresholds thresholds;
  thresholds.global = cmeta.threshold;
  if (cmeta.per_class()) {
    thresholds.per_class = cmeta.class_thresholds;
  }
  const std::size_t classifier_classes = cmeta.classes.size();
  log << std::format("detector: {} (epoch {}), proposals at {:.4f} and above, on {}{}\n",
                     o.detector, meta.epoch, threshold, detector.device(),
                     detector.amp() ? ", mixed precision" : "");
  log << std::format("classifier: {} ({}, threshold {:.4f}{}), on {}\n", o.classifier_path,
                     cmeta.arch, cmeta.threshold, cmeta.per_class() ? " and per class" : "",
                     scorer.device());
  log << split_notes;

  // ---- each image -----------------------------------------------------------------------
  ProgressLine progress(o.progress);
  DetectResult result;
  DetectScore score;
  bool labelled = false;
  Json chips = Json::array();
  const std::int64_t p = meta.pixels;
  std::vector<const ProjectImage*> listed;
  for (const Source& source : sources) {
    listed.push_back(&source.image);
  }
  GroundImageLoader loader(std::move(listed), meta.metres, p, o.gsd);
  for (std::size_t i = 0; i < sources.size(); ++i) {
    progress.show(std::format("  detecting {}/{}", i + 1, sources.size()));
    const Source& source = sources[i];
    const GroundImage ground = loader.next();
    if (ground.bytes.channels != meta.bands) {
      throw std::runtime_error(std::format("{} has {} bands; the detector was trained on {}",
                                           source.image.path, ground.bytes.channels, meta.bands));
    }
    const std::vector<Proposal> proposals =
        propose(detector, ground, classes, threshold, meta.suppress_metres, meta.max_proposals);
    result.images += 1;
    result.proposals += static_cast<std::int64_t>(proposals.size());

    // The chips one above the other: one image the scorer cuts windows from.
    const auto chip_bytes = static_cast<std::size_t>(p * p * meta.bands);
    std::vector<std::uint8_t> stacked(chip_bytes * proposals.size());
    std::vector<std::int64_t> xs(proposals.size(), 0);
    std::vector<std::int64_t> ys(proposals.size(), 0);
    for (std::size_t k = 0; k < proposals.size(); ++k) {
      cut_chip_into(ground.bytes, proposals[k].x, proposals[k].y, p,
                    std::span(stacked).subspan(k * chip_bytes, chip_bytes));
      ys[k] = static_cast<std::int64_t>(k) * p;
    }
    std::vector<float> probabilities;
    std::vector<std::int32_t> decided;
    std::vector<std::int32_t> likeliest;
    if (!proposals.empty()) {
      const data::ImageFormat format{static_cast<std::int64_t>(proposals.size()) * p, p,
                                     meta.bands, data::PixelType::uint8};
      probabilities = scorer.score(std::as_bytes(std::span(stacked)), format, p, p, xs, ys);
      const metrics::Probabilities view{probabilities, proposals.size(), classifier_classes};
      decided = metrics::final_prediction(view, thresholds);
      likeliest = metrics::genuine_argmax(view);
    }
    const auto hard_negative = static_cast<std::int32_t>(classifier_classes) - 1;

    std::vector<Proposal> accepted;
    std::vector<std::int32_t> accepted_class;
    for (std::size_t k = 0; k < proposals.size(); ++k) {
      const bool accept = decided[k] != hard_negative;
      if (accept) {
        accepted.push_back(proposals[k]);
        accepted_class.push_back(decided[k]);
        result.accepted += 1;
      }
      if (!accept && !o.keep_rejected) {
        continue;
      }
      const std::int32_t c = accept ? decided[k] : likeliest[k];
      const double class_score = probabilities[k * classifier_classes + static_cast<std::size_t>(c)];
      const std::string& name = cmeta.classes[static_cast<std::size_t>(c)];
      Json chip;
      chip["image"] = source.image.path;
      chip["image_width"] = ground.width;
      chip["image_height"] = ground.height;
      chip["x"] = rounded(ground.from_ground_x(proposals[k].x), 2);
      chip["y"] = rounded(ground.from_ground_y(proposals[k].y), 2);
      chip["class"] = name;
      chip["score"] = rounded(proposals[k].score, 4);
      chip["class_score"] = rounded(class_score, 4);
      chip["accepted"] = accept;
      chip["size_px"] = rounded(ground.from_ground_x(static_cast<double>(p) / 2.0), 1);
      chip["description"] =
          std::format("Detector: {} sure something is here, {} that it is a {}{}",
                      percent(proposals[k].score), percent(class_score), name,
                      accept ? "" : " (rejected by the classifier)");
      chips.push_back(std::move(chip));
      result.written += 1;
    }

    if (source.labelled) {
      labelled = true;
      score.objects += static_cast<std::int64_t>(ground.labels.size());
      const std::vector<std::int64_t> by_detector =
          match_labels(ground, proposals, meta.match_metres);
      for (const std::int64_t object : by_detector) {
        (object >= 0 ? score.detector_found : score.detector_false_alarms) += 1;
      }
      const std::vector<std::int64_t> by_cascade =
          match_labels(ground, accepted, meta.match_metres);
      for (std::size_t k = 0; k < accepted.size(); ++k) {
        const std::int64_t object = by_cascade[k];
        if (object < 0) {
          score.cascade_false_alarms += 1;
          continue;
        }
        score.cascade_found += 1;
        const std::size_t labelled_class =
            static_cast<std::size_t>(ground.labels[static_cast<std::size_t>(object)].class_index);
        if (cmeta.classes[static_cast<std::size_t>(accepted_class[k])] ==
            meta.classes[labelled_class]) {
          score.cascade_right_class += 1;
        }
      }
    }
  }
  progress.clear();

  Json document;
  document["created"] = o.created;
  document["creator"] = o.creator;
  document["detector"] = {{"metres", meta.metres},
                          {"pixels", meta.pixels},
                          {"classes", meta.classes},
                          {"threshold", threshold},
                          {"detector_file", o.detector},
                          {"classifier_file", o.classifier_path}};
  document["chips"] = std::move(chips);
  // A path that is not UTF-8 (Linux allows any bytes in a name) goes in with
  // the bytes JSON cannot hold replaced: the work is not lost to a name.
  write_text(document.dump(1, ' ', false, Json::error_handler_t::replace) + "\n");
  {
    std::error_code error;
    fs::rename(temporary, out, error);
    folder.keep();
    if (error) {
      throw std::runtime_error(std::format(
          "cannot put the detections at {} ({}); they are complete in {} - rename that file",
          o.out, error.message(), util::to_utf8(temporary)));
    }
  }

  log << std::format("{} images: {} proposals, {} accepted by the classifier\n", result.images,
                     result.proposals, result.accepted);
  if (labelled) {
    const double images = static_cast<double>(result.images);
    const double objects = static_cast<double>(std::max<std::int64_t>(score.objects, 1));
    log << std::format("  detector: {} of {} objects found ({:.4f}), {:.2f} false alarms an "
                       "image\n",
                       score.detector_found, score.objects,
                       static_cast<double>(score.detector_found) / objects,
                       static_cast<double>(score.detector_false_alarms) / images);
    log << std::format("  cascade:  {} of {} objects found ({:.4f}; {} named as labelled), "
                       "{:.2f} false alarms an image\n",
                       score.cascade_found, score.objects,
                       static_cast<double>(score.cascade_found) / objects,
                       score.cascade_right_class,
                       static_cast<double>(score.cascade_false_alarms) / images);
    result.score = score;
  }
  log << std::format("detections: {} ({} chips)\n", o.out, result.written);
  return result;
}

}  // namespace mic::cascade
