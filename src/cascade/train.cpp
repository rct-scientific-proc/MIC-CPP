#include "cascade/train.h"

#include "cascade/detector_file.h"
#include "cascade/ground.h"
#include "cascade/heatmap.h"
#include "cascade/progress.h"
#include "cascade/project.h"
#include "cascade/raster.h"
#include "engine/detector.h"
#include "engine/torch_file.h"
#include "train/run.h"
#include "util/path.h"
#include "util/rng.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <numbers>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <utility>

namespace mic::cascade {

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;

void check_options(const TrainOptions& o) {
  const auto refuse = [](const std::string& why) { throw std::invalid_argument(why); };
  if (!(o.metres > 0.0) || !std::isfinite(o.metres)) {
    refuse("--metres must be above 0");
  }
  if (o.pixels < 1) {
    refuse("--pixels must be at least 1");
  }
  if (o.object_metres && !(*o.object_metres > 0.0)) {
    refuse("--object-metres must be above 0");
  }
  if (o.match_metres && !(*o.match_metres > 0.0)) {
    refuse("--match-metres must be above 0");
  }
  if (o.suppress_metres && (*o.suppress_metres < 0.0 || !std::isfinite(*o.suppress_metres))) {
    refuse("--suppress-metres must be at least 0");
  }
  if (o.tile < 32 || o.tile % 32 != 0) {
    refuse(std::format("--tile must be a multiple of 32, not {}", o.tile));
  }
  if (o.epochs < 1 || o.batch_size < 1 || o.max_proposals < 1) {
    refuse("--epochs, --batch-size and --max-proposals must be at least 1");
  }
  if (o.tile == 32 && o.batch_size < 2) {
    // The backbone takes a 32-pixel tile down to one cell, and batch
    // normalisation cannot train on one value per channel.
    refuse("--tile 32 needs --batch-size 2 or more: the network's deepest layer sees one cell "
           "of such a tile, and batch normalisation needs more than one value");
  }
  if (!(o.lr > 0.0) || o.weight_decay < 0.0) {
    refuse("--lr must be above 0 and --weight-decay at least 0");
  }
  if (!(o.recall_target > 0.0) || o.recall_target > 1.0) {
    refuse("--recall-target must be above 0 and at most 1");
  }
  if (!(o.floor > 0.0) || o.floor >= 1.0) {
    refuse("--floor must be above 0 and below 1");
  }
  if (o.gsd && !(*o.gsd > 0.0)) {
    refuse("--gsd must be above 0");
  }
  if (!o.dry_run && o.out_dir.empty()) {
    refuse("no output folder");
  }
}

void write_text(const fs::path& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << text;
  out.close();
  if (!out) {
    throw std::runtime_error(std::format("cannot write {}", util::to_utf8(path)));
  }
}

std::string number(double value) { return std::format("{:.4f}", value); }

// The eight symmetries of a square: bit 4 swaps the axes, then bit 1 turns
// x over and bit 2 y.
void transform_point(double& x, double& y, int symmetry, double size) noexcept {
  if ((symmetry & 4) != 0) {
    std::swap(x, y);
  }
  if ((symmetry & 1) != 0) {
    x = size - x;
  }
  if ((symmetry & 2) != 0) {
    y = size - y;
  }
}

struct Tile {
  std::size_t image = 0;
  std::int64_t x0 = 0;
  std::int64_t y0 = 0;
  int symmetry = 0;
};

// Where a tile of `size` starts along an axis of `extent` pixels, given where
// it would start: inside the image when it fits, else at 0.
std::int64_t clamp_start(double start, std::int64_t extent, std::int64_t size) {
  if (extent <= size) {
    return 0;
  }
  return std::clamp(static_cast<std::int64_t>(std::floor(start)), std::int64_t{0}, extent - size);
}

// The detector's proposals on each image, matched to its labels.
Evaluation validate(engine::Detector& detector, std::span<const GroundImage* const> images,
                    std::int64_t classes, double floor, double suppress_metres,
                    std::int64_t max_proposals, double match_metres, double recall_target,
                    ProgressLine& progress, int epoch) {
  std::vector<Matched> matched;
  matched.reserve(images.size());
  for (std::size_t i = 0; i < images.size(); ++i) {
    progress.show(std::format("  epoch {} validate {}/{} images", epoch, i + 1, images.size()));
    const GroundImage& image = *images[i];
    const std::vector<Proposal> proposals =
        propose(detector, image, classes, floor, suppress_metres, max_proposals);
    const std::vector<std::int64_t> found = match_labels(image, proposals, match_metres);
    Matched m;
    m.objects = static_cast<std::int64_t>(image.labels.size());
    for (std::size_t p = 0; p < proposals.size(); ++p) {
      m.scores.push_back(proposals[p].score);
      m.found.push_back(found[p] >= 0);
    }
    matched.push_back(std::move(m));
  }
  progress.clear();
  return evaluate(matched, recall_target);
}

std::string evaluation_line(const Evaluation& e) {
  std::string line = std::format("recall {} and {} false alarms an image at the floor",
                                 number(e.recall), number(e.false_alarms));
  if (e.threshold) {
    line += std::format("; at {}: recall {}, {} false alarms an image", number(*e.threshold),
                        number(e.recall_at_threshold), number(e.false_alarms_at_threshold));
  } else {
    line += "; the target is not reached";
  }
  line += std::format("; AP {}", number(e.average_precision));
  return line;
}

}  // namespace

std::string config_json(const TrainOptions& o) {
  Json j;
  j["project"] = o.project;
  j["images"] = o.image_dirs;
  j["metres"] = o.metres;
  j["pixels"] = o.pixels;
  j["arch"] = o.arch;
  j["weights"] = o.weights;
  j["no_pretrained"] = o.no_pretrained;
  j["object_metres"] = o.object_metres ? Json(*o.object_metres) : Json(nullptr);
  j["match_metres"] = o.match_metres ? Json(*o.match_metres) : Json(nullptr);
  j["suppress_metres"] = o.suppress_metres ? Json(*o.suppress_metres) : Json(nullptr);
  j["split"] = o.split ? Json(*o.split) : Json(nullptr);
  j["ignore_group_splits"] = o.ignore_group_splits;
  j["seed"] = o.seed;
  j["epochs"] = o.epochs;
  j["batch_size"] = o.batch_size;
  j["tile"] = o.tile;
  j["lr"] = o.lr;
  j["weight_decay"] = o.weight_decay;
  j["recall_target"] = o.recall_target;
  j["floor"] = o.floor;
  j["max_proposals"] = o.max_proposals;
  j["augment"] = o.augment;
  j["gsd"] = o.gsd ? Json(*o.gsd) : Json(nullptr);
  j["device"] = o.device;
  j["amp"] = o.amp;
  return j.dump(1);
}

TrainResult run_detect_train(const TrainOptions& o, std::ostream& log) {
  check_options(o);
  const double object_metres = o.object_metres.value_or(o.metres / 2.0);
  const double match_metres = o.match_metres.value_or(object_metres / 2.0);
  const double suppress_metres = o.suppress_metres.value_or(object_metres);
  const std::int64_t radius = object_radius(object_metres, o.metres, o.pixels);

  // ---- the project and its splits ---------------------------------------------------
  const Project project = read_project(o.project, o.image_dirs);
  const std::size_t n = project.images.size();
  const auto classes = static_cast<std::int64_t>(project.classes.size());
  std::vector<std::size_t> order(n);
  for (std::size_t i = 0; i < n; ++i) {
    order[i] = i;
  }
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return project.images[a].path < project.images[b].path;
  });
  for (std::size_t i = 1; i < n; ++i) {
    if (project.images[order[i]].path == project.images[order[i - 1]].path) {
      throw ProjectError(std::format("{}: the image {} is listed twice", project.path,
                                     project.images[order[i]].path));
    }
  }
  // The project's own sets when it gives any: an image in no set has no part
  // in the run. Else the images are dealt at random.
  const bool by_group = project.gives_sets() && !o.ignore_group_splits;
  if (by_group && o.split) {
    throw std::invalid_argument(std::format(
        "--split: {} says which of its groups train, validate and test (its group_splits); "
        "leave --split out to follow it, or add --ignore-group-splits to deal the images at "
        "random instead",
        project.path));
  }
  const std::array<double, 3> shares = o.split.value_or(std::array<double, 3>{70.0, 15.0, 15.0});
  std::vector<std::optional<Split>> split(n);
  if (by_group) {
    for (std::size_t i = 0; i < n; ++i) {
      split[i] = project.images[i].set;
    }
  } else {
    const std::vector<Split> drawn = assign_splits(n, shares, o.seed);
    for (std::size_t i = 0; i < n; ++i) {
      split[order[i]] = drawn[i];
    }
  }
  {
    std::vector<const ProjectImage*> used;
    for (std::size_t i = 0; i < n; ++i) {
      if (split[i]) {
        used.push_back(&project.images[i]);
      }
    }
    require_image_files(project.path, used);
  }

  TrainResult result;
  result.out_dir = o.out_dir;
  result.by_group = by_group;
  std::int64_t left_out_labels = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto labels = static_cast<std::int64_t>(project.images[i].labels.size());
    if (!split[i]) {
      result.left_out += 1;
      left_out_labels += labels;
      continue;
    }
    const auto s = static_cast<std::size_t>(*split[i]);
    result.images[s] += 1;
    result.objects[s] += labels;
  }
  log << std::format("project: {}\n", project.path);
  log << std::format("  {} classes: {}\n", classes, [&] {
    std::string names;
    for (const std::string& name : project.classes) {
      names += (names.empty() ? "" : ", ") + name;
    }
    return names;
  }());
  if (by_group) {
    log << "  sets: by group, as the project's group_splits gives them\n";
  } else if (project.gives_sets()) {
    log << "  sets: dealt at random (--ignore-group-splits); the project's group_splits is not "
           "followed\n";
  }
  for (int s = 0; s < 3; ++s) {
    log << std::format("  {:<8}  {} images, {} labels\n", split_name(static_cast<Split>(s)),
                       result.images[static_cast<std::size_t>(s)],
                       result.objects[static_cast<std::size_t>(s)]);
  }
  if (result.left_out > 0) {
    log << std::format("  {:<8}  {} images, {} labels: left out\n", "no set", result.left_out,
                       left_out_labels);
  }
  if (!o.ignore_group_splits && !project.unread_group_splits.empty()) {
    std::string names;
    for (const std::string& name : project.unread_group_splits) {
      names += (names.empty() ? "" : ", ") + name;
    }
    log << std::format("warning: group_splits: {} of its entries are not train, validate, test "
                       "or none, and say nothing: {}\n",
                       project.unread_group_splits.size(), names);
  }
  if (by_group && result.images[static_cast<std::size_t>(Split::train)] == 0) {
    throw ProjectError(std::format(
        "{}: no image trains: its group_splits gives the train set to no group with an image "
        "in it (give a group Train in GeoLabeller, or deal the images at random with "
        "--ignore-group-splits)",
        project.path));
  }
  if (project.rejected() > 0 || project.unknown() > 0) {
    log << std::format("  left out: {} rejected labels, {} of classes the project does not list\n",
                       project.rejected(), project.unknown());
  }
  log << std::format(
      "ground: {} pixels over {} m ({:.4g} pixels a metre); objects {} m across, a Gaussian "
      "of radius {} cells; one proposal within {} m; a proposal finds an object within {} m\n",
      o.pixels, o.metres, static_cast<double>(o.pixels) / o.metres, object_metres, radius,
      suppress_metres, match_metres);

  // ---- the images -------------------------------------------------------------------
  ProgressLine progress(o.progress);
  std::vector<std::optional<GroundImage>> ground(n);
  std::int64_t bands = 0;
  std::string bands_from;
  // The test images are read by a dry run alone; those in no set never.
  const auto is_read = [&](std::size_t i) {
    return split[i] && (o.dry_run || *split[i] != Split::test);
  };
  std::vector<const ProjectImage*> wanted;
  for (std::size_t i = 0; i < n; ++i) {
    if (is_read(i)) {
      wanted.push_back(&project.images[i]);
    }
  }
  const std::size_t to_read = wanted.size();
  std::size_t reading = 0;
  GroundImageLoader loader(std::move(wanted), o.metres, o.pixels, o.gsd);
  for (std::size_t i = 0; i < n; ++i) {
    if (!is_read(i)) {
      continue;
    }
    progress.show(std::format("  reading images {}/{}", ++reading, to_read));
    ground[i] = loader.next();
    const std::int64_t have = ground[i]->bytes.channels;
    if (bands == 0) {
      bands = have;
      bands_from = project.images[i].path;
    } else if (have != bands) {
      progress.clear();
      throw ProjectError(std::format("{} has {} bands and {} has {}: every image of a project "
                                     "must have the same number",
                                     project.images[i].path, have, bands_from, bands));
    }
  }
  progress.clear();
  if (bands == 0) {
    throw ProjectError(std::format("{}: no image to train on", project.path));
  }
  std::vector<std::size_t> train_images;
  std::vector<const GroundImage*> eval_images;
  for (std::size_t i = 0; i < n; ++i) {
    if (split[i] == Split::train) {
      train_images.push_back(i);
    } else if (split[i] == Split::validate) {
      eval_images.push_back(&*ground[i]);
    }
  }
  if (train_images.empty()) {
    throw ProjectError(std::format("{}: no image trains", project.path));
  }
  // Without a labelled object to find, every epoch scores the same and the
  // first would be kept as the best.
  const bool no_objects = result.objects[static_cast<std::size_t>(Split::validate)] == 0;
  if (eval_images.empty() || no_objects) {
    log << std::format("warning: {}: the threshold and the best epoch are chosen on the train "
                       "images\n",
                       eval_images.empty() ? "no image validates"
                                           : "the images that validate hold no label");
    eval_images.clear();
    for (const std::size_t i : train_images) {
      eval_images.push_back(&*ground[i]);
    }
  }
  double area = 0.0;
  for (const std::size_t i : train_images) {
    area += static_cast<double>(std::max(ground[i]->bytes.width * ground[i]->bytes.height,
                                         o.tile * o.tile));
  }
  auto tiles_per_epoch = std::max<std::int64_t>(
      static_cast<std::int64_t>(train_images.size()),
      static_cast<std::int64_t>(std::ceil(area / static_cast<double>(o.tile * o.tile))));
  if (o.tile == 32 && tiles_per_epoch % o.batch_size == 1) {
    // One 32-pixel tile left over would be a batch batch normalisation
    // cannot train on (see check_options): it gets company.
    ++tiles_per_epoch;
  }
  const std::int64_t steps_per_epoch = (tiles_per_epoch + o.batch_size - 1) / o.batch_size;
  log << std::format("images: {} bands; {} tiles of {} pixels an epoch, {} batches\n", bands,
                     tiles_per_epoch, o.tile, steps_per_epoch);
  if (o.dry_run) {
    for (std::size_t i = 0; i < n; ++i) {
      if (!split[i]) {
        log << std::format("  {:<8}  {}  left out, {} labels\n", "no set",
                           project.images[i].path, project.images[i].labels.size());
        continue;
      }
      const GroundImage& g = *ground[i];
      log << std::format("  {:<8}  {}  {} x {} -> {} x {}, {} labels\n", split_name(*split[i]),
                         project.images[i].path, g.width, g.height, g.bytes.width,
                         g.bytes.height, g.points.size());
    }
    log << "dry run: stopping before training\n";
    return result;
  }

  // ---- the network --------------------------------------------------------------------
  const std::int64_t in_channels = bands == 1 ? 3 : bands;
  std::optional<ckpt::Checkpoint> weights;
  std::string weights_path;
  if (o.no_pretrained) {
    log << "  random initial weights (--no-pretrained)\n";
  } else {
    weights_path = o.weights.empty() ? train::find_weights(o.arch) : o.weights;
    if (weights_path.empty()) {
      const std::vector<std::string> published = train::published_weights(o.arch);
      throw std::runtime_error(
          published.empty()
              ? std::format("no pretrained weights exist for {}: start from random weights with "
                            "--no-pretrained, or name a file with --weights",
                            o.arch)
              : std::format("no pretrained weights for {}: name a file with --weights, or put {} "
                            "in the folder the MIC_WEIGHTS_DIR environment variable names (or in "
                            "./weights), or start from random weights with --no-pretrained",
                            o.arch, published.front()));
    }
    weights = engine::load_weights(weights_path);
  }
  // ImageNet's normalisation goes with ImageNet's weights; a classifier's
  // checkpoint says what it was trained with.
  const bool imagenet_norm =
      weights && in_channels == 3 &&
      (weights->kind == ckpt::Kind::checkpoint ? weights->meta.imagenet_norm : true);
  engine::DetectorOptions network;
  network.arch = o.arch;
  network.classes = classes;
  network.bands = bands;
  network.imagenet_norm = imagenet_norm;
  network.device = o.device;
  network.amp = o.amp;
  network.seed = o.seed;
  engine::Detector detector(network);
  if (weights) {
    detector.load_backbone(*weights);
    log << std::format("  pretrained backbone: {}{}\n", weights_path,
                       imagenet_norm ? " (ImageNet normalisation)" : "");
  }
  log << std::format("model: CenterNet on {}, {:.2f} M parameters, on {}{}\n", o.arch,
                     static_cast<double>(detector.parameter_count()) / 1e6, detector.device(),
                     detector.amp() ? ", mixed precision" : "");
  detector.start_training(o.lr, o.weight_decay);

  // ---- the output ---------------------------------------------------------------------
  const fs::path out_dir = util::to_path(o.out_dir);
  fs::create_directories(out_dir);
  const std::string config = config_json(o);
  write_text(out_dir / "config.json", config + "\n");
  {
    Json splits;
    splits["project"] = project.path;
    // Where the splits come from: the project's group_splits, or dealt by
    // the seed in these shares. "none": in no set, and left out.
    splits["sets"] = by_group ? "group_splits" : "dealt";
    splits["seed"] = o.seed;
    splits["shares"] = by_group ? Json(nullptr) : Json(shares);
    Json list = Json::array();
    for (std::size_t i = 0; i < n; ++i) {
      list.push_back({{"path", project.images[i].path},
                      {"group", project.images[i].group},
                      {"split", split[i] ? split_name(*split[i]) : "none"},
                      {"labels", project.images[i].labels.size()}});
    }
    splits["images"] = std::move(list);
    write_text(out_dir / "splits.json", splits.dump(1) + "\n");
  }
  std::ofstream metrics(out_dir / "metrics.csv", std::ios::binary | std::ios::trunc);
  metrics << "epoch,heat_loss,offset_loss,recall,false_alarms,threshold,recall_at_threshold,"
             "false_alarms_at_threshold,average_precision,proposals,lr,seconds\n";
  metrics.flush();

  DetectorFile file;
  DetectorMeta& meta = file.meta;
  meta.arch = o.arch;
  meta.classes = project.classes;
  meta.bands = bands;
  meta.in_channels = detector.in_channels();
  meta.imagenet_norm = imagenet_norm;
  meta.metres = o.metres;
  meta.pixels = o.pixels;
  meta.object_metres = object_metres;
  meta.match_metres = match_metres;
  meta.suppress_metres = suppress_metres;
  meta.floor = o.floor;
  meta.recall_target = o.recall_target;
  meta.max_proposals = o.max_proposals;
  meta.config = config;
  for (std::size_t i = 0; i < n; ++i) {
    if (split[i]) {
      meta.splits.emplace_back(project.images[i].path, *split[i]);
    }
  }

  // ---- the epochs ---------------------------------------------------------------------
  struct Labelled {
    std::size_t image;
    std::size_t point;
  };
  std::vector<Labelled> labelled;
  std::vector<double> cumulative;  // the train images' areas, for the uniform tiles
  double total = 0.0;
  for (const std::size_t i : train_images) {
    for (std::size_t p = 0; p < ground[i]->points.size(); ++p) {
      labelled.push_back(Labelled{i, p});
    }
    total += static_cast<double>(std::max(ground[i]->bytes.width * ground[i]->bytes.height,
                                          o.tile * o.tile));
    cumulative.push_back(total);
  }
  if (labelled.empty()) {
    log << "warning: no train image has a label: the detector learns that there is nothing\n";
  }
  const std::int64_t centred = labelled.empty() ? 0 : tiles_per_epoch - tiles_per_epoch / 2;
  const std::int64_t cells = o.tile / kStride;
  const auto tile_bytes = static_cast<std::size_t>(o.tile * o.tile * bands);
  const double size = static_cast<double>(o.tile);
  const std::int64_t total_steps = steps_per_epoch * o.epochs;

  util::Rng rng(o.seed ^ 0x6A09E667F3BCC908ULL);
  std::optional<Evaluation> best;
  std::int64_t step = 0;
  for (int epoch = 1; epoch <= o.epochs; ++epoch) {
    const auto started = std::chrono::steady_clock::now();
    std::vector<Tile> tiles;
    tiles.reserve(static_cast<std::size_t>(tiles_per_epoch));
    for (std::int64_t t = 0; t < tiles_per_epoch; ++t) {
      Tile tile;
      if (t < centred) {
        const Labelled& at = labelled[static_cast<std::size_t>(rng.below(labelled.size()))];
        const GroundImage& g = *ground[at.image];
        const Point& point = g.points[at.point];
        const double jitter = size / 4.0;
        const double cx = point.x + (rng.uniform() * 2.0 - 1.0) * jitter;
        const double cy = point.y + (rng.uniform() * 2.0 - 1.0) * jitter;
        tile.image = at.image;
        tile.x0 = clamp_start(cx - size / 2.0, g.bytes.width, o.tile);
        tile.y0 = clamp_start(cy - size / 2.0, g.bytes.height, o.tile);
      } else {
        const double draw = rng.uniform() * total;
        const auto k = static_cast<std::size_t>(
            std::upper_bound(cumulative.begin(), cumulative.end(), draw) - cumulative.begin());
        tile.image = train_images[std::min(k, train_images.size() - 1)];
        const GroundImage& g = *ground[tile.image];
        tile.x0 = g.bytes.width > o.tile
                      ? static_cast<std::int64_t>(rng.below(static_cast<std::uint64_t>(
                            g.bytes.width - o.tile + 1)))
                      : 0;
        tile.y0 = g.bytes.height > o.tile
                      ? static_cast<std::int64_t>(rng.below(static_cast<std::uint64_t>(
                            g.bytes.height - o.tile + 1)))
                      : 0;
      }
      tile.symmetry = o.augment ? static_cast<int>(rng.below(8)) : 0;
      tiles.push_back(tile);
    }
    rng.shuffle(tiles);

    double heat_loss = 0.0;
    double offset_loss = 0.0;
    std::vector<std::uint8_t> batch_tiles;
    std::vector<float> batch_heat;
    std::vector<float> batch_offset;
    std::vector<std::uint8_t> batch_centre;
    std::vector<Point> points;
    double lr = o.lr;
    for (std::int64_t b = 0; b < steps_per_epoch; ++b) {
      const std::int64_t first = b * o.batch_size;
      const std::int64_t count = std::min(o.batch_size, tiles_per_epoch - first);
      batch_tiles.assign(tile_bytes * static_cast<std::size_t>(count), 0);
      batch_heat.clear();
      batch_offset.clear();
      batch_centre.clear();
      std::int64_t drawn_points = 0;
      for (std::int64_t t = 0; t < count; ++t) {
        const Tile& tile = tiles[static_cast<std::size_t>(first + t)];
        const GroundImage& g = *ground[tile.image];
        cut_tile(g.bytes, tile.x0, tile.y0, o.tile, tile.symmetry,
                 std::span(batch_tiles).subspan(static_cast<std::size_t>(t) * tile_bytes,
                                                tile_bytes));
        points.clear();
        for (const Point& point : g.points) {
          double x = point.x - static_cast<double>(tile.x0);
          double y = point.y - static_cast<double>(tile.y0);
          if (x < 0.0 || y < 0.0 || x >= size || y >= size) {
            continue;
          }
          transform_point(x, y, tile.symmetry, size);
          points.push_back(Point{x, y, point.class_index});
        }
        Targets targets(classes, cells, cells);
        draw_targets(points, radius, targets);
        drawn_points += targets.points;
        batch_heat.insert(batch_heat.end(), targets.heat.begin(), targets.heat.end());
        batch_offset.insert(batch_offset.end(), targets.offset.begin(), targets.offset.end());
        batch_centre.insert(batch_centre.end(), targets.centre.begin(), targets.centre.end());
      }
      lr = o.lr * 0.5 *
           (1.0 + std::cos(std::numbers::pi * static_cast<double>(step) /
                           static_cast<double>(total_steps)));
      detector.set_learning_rate(lr);
      const engine::Detector::Loss loss =
          detector.train_step(batch_tiles, count, o.tile, batch_heat, batch_offset, batch_centre,
                              drawn_points);
      ++step;
      heat_loss += loss.heat;
      offset_loss += loss.offset;
      progress.show(std::format("  epoch {} train {}/{} batches  loss {:.4f}", epoch, b + 1,
                                steps_per_epoch, (heat_loss + offset_loss) /
                                                     static_cast<double>(b + 1)));
    }
    progress.clear();
    heat_loss /= static_cast<double>(steps_per_epoch);
    offset_loss /= static_cast<double>(steps_per_epoch);

    const Evaluation val =
        validate(detector, eval_images, classes, o.floor, suppress_metres, o.max_proposals,
                 match_metres, o.recall_target, progress, epoch);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    const bool improved = !best || better(val, *best);

    meta.epoch = epoch;
    meta.val = val;
    meta.threshold = val.threshold ? static_cast<double>(*val.threshold) : o.floor;
    meta.target_met = val.threshold.has_value();
    if (improved || epoch == o.epochs) {
      file.model = detector.state();
    }
    if (improved) {
      best = val;
      result.best_epoch = epoch;
      save_detector(file, util::to_utf8(out_dir / "detector.h5"));
    }
    if (epoch == o.epochs) {
      save_detector(file, util::to_utf8(out_dir / "detector_last.h5"));
    }

    metrics << std::format("{},{},{},{},{},{},{},{},{},{},{},{:.1f}\n", epoch, heat_loss,
                           offset_loss, val.recall, val.false_alarms,
                           val.threshold ? std::format("{}", *val.threshold) : std::string(),
                           val.recall_at_threshold, val.false_alarms_at_threshold,
                           val.average_precision, val.proposals, lr, seconds);
    metrics.flush();
    log << std::format("epoch {}/{}  loss {} (heat {}, offset {})  {}{}  {:.1f} s\n", epoch,
                       o.epochs, number(heat_loss + offset_loss), number(heat_loss),
                       number(offset_loss), evaluation_line(val), improved ? "  [best]" : "",
                       seconds);
  }
  if (!metrics) {
    throw std::runtime_error(std::format("cannot write {}", util::to_utf8(out_dir / "metrics.csv")));
  }
  result.detector = util::to_utf8(out_dir / "detector.h5");
  result.best = *best;
  log << std::format("best: epoch {}: {}\n", result.best_epoch, evaluation_line(result.best));
  if (!result.best.threshold) {
    log << std::format("  recall never reached {}: the detector's threshold is the floor, {}\n",
                       o.recall_target, o.floor);
  }
  log << std::format("detector: {}\n", result.detector);
  return result;
}

}  // namespace mic::cascade
