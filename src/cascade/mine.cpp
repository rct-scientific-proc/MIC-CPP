#include "cascade/mine.h"

#include "cascade/detector_file.h"
#include "cascade/ground.h"
#include "cascade/match.h"
#include "cascade/progress.h"
#include "cascade/project.h"
#include "h5/h5.h"
#include "util/made_dirs.h"
#include "util/path.h"

#include <algorithm>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <ostream>
#include <span>
#include <stdexcept>
#include <system_error>

namespace mic::cascade {

namespace {

namespace fs = std::filesystem;

// The chips that go from their file to the dataset at a time.
constexpr std::size_t kStepBytes = std::size_t{64} << 20;

// One chip to cut.
struct Row {
  double x = 0.0;  // where it is cut, in pixels of the resampled image
  double y = 0.0;
  double source_x = 0.0;  // the same place in the image's own pixels
  double source_y = 0.0;
  std::uint16_t label = 0;
  MinedKind kind = MinedKind::found;
  float score = std::numeric_limits<float>::quiet_NaN();
};

// h5py's bool: an 8-bit enumeration of FALSE and TRUE, over `base`.
h5::Datatype bool_type(hid_t base) {
  h5::Datatype type(H5Tenum_create(base));
  const std::int8_t no = 0;
  const std::int8_t yes = 1;
  if (!type || H5Tenum_insert(type.get(), "FALSE", &no) < 0 ||
      H5Tenum_insert(type.get(), "TRUE", &yes) < 0) {
    h5::fail("cannot make the boolean type");
  }
  return type;
}

// The chips on their way to the dataset. How many rows it has is known only
// once the detector has been over every image, and its images are one block
// of that size: the chips wait in a file beside it, cut while their image is
// in memory, so that no image is read a second time. The file goes with the
// object.
class Spool {
 public:
  explicit Spool(fs::path path)
      : path_(std::move(path)), out_(path_, std::ios::binary | std::ios::trunc) {
    if (!out_) {
      throw std::runtime_error(std::format("cannot write {}", util::to_utf8(path_)));
    }
  }
  ~Spool() {
    out_.close();
    in_.close();
    std::error_code ignored;
    fs::remove(path_, ignored);
  }
  Spool(const Spool&) = delete;
  Spool& operator=(const Spool&) = delete;

  void write(std::span<const std::uint8_t> bytes) {
    out_.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    if (!out_) {
      throw std::runtime_error(std::format(
          "cannot write {} (the chips on their way to the dataset): is the disk full?",
          util::to_utf8(path_)));
    }
  }

  // After the last write, before the first read.
  void rewind() {
    out_.close();
    in_.open(path_, std::ios::binary);
    if (out_.fail() || !in_) {
      throw std::runtime_error(std::format("cannot read {} back", util::to_utf8(path_)));
    }
  }

  // The next bytes, in the order they were written.
  void read(std::span<std::uint8_t> bytes) {
    in_.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (in_.gcount() != static_cast<std::streamsize>(bytes.size())) {
      throw std::runtime_error(std::format("cannot read {} back", util::to_utf8(path_)));
    }
  }

 private:
  fs::path path_;
  std::ofstream out_;
  std::ifstream in_;
};

}  // namespace

std::vector<MinedRow> mined_rows(std::span<const std::int64_t> found,
                                 const std::vector<bool>& near, std::span<const Point> labels,
                                 std::int64_t max_negatives, std::uint16_t hard_negative) {
  std::vector<MinedRow> rows;
  std::vector<bool> taken(labels.size(), false);
  std::int64_t mistakes = 0;
  for (std::size_t p = 0; p < found.size(); ++p) {
    MinedRow row;
    row.proposal = static_cast<std::int64_t>(p);
    if (found[p] >= 0) {
      const auto object = static_cast<std::size_t>(found[p]);
      taken[object] = true;
      row.kind = MinedKind::found;
      row.object = found[p];
      row.label = static_cast<std::uint16_t>(labels[object].class_index);
    } else if (!near[p] && mistakes < max_negatives) {
      ++mistakes;
      row.kind = MinedKind::mistake;
      row.label = hard_negative;
    } else {
      continue;
    }
    rows.push_back(row);
  }
  for (std::size_t object = 0; object < labels.size(); ++object) {
    if (!taken[object]) {
      MinedRow row;
      row.kind = MinedKind::missed;
      row.object = static_cast<std::int64_t>(object);
      row.label = static_cast<std::uint16_t>(labels[object].class_index);
      rows.push_back(row);
    }
  }
  return rows;
}

MineResult run_detect_mine(const MineOptions& o, std::ostream& log) {
  if (!(o.threshold > 0.0) || o.threshold >= 1.0) {
    throw std::invalid_argument("--threshold must be above 0 and below 1");
  }
  if (o.max_negatives < 0) {
    throw std::invalid_argument("--max-negatives must be at least 0");
  }
  if (o.gsd && !(*o.gsd > 0.0)) {
    throw std::invalid_argument("--gsd must be above 0");
  }
  if (o.out.empty()) {
    throw std::invalid_argument("no output file");
  }
  // The dataset's folder is made, and a file written in it, before anything
  // is read: a path that cannot be written is found now, not after the
  // detector has been over every image. A run that stops leaves neither.
  const fs::path target = util::to_path(o.out);
  fs::path temporary = target;
  temporary += ".tmp";
  util::MadeDirectories folder(target.parent_path());
  {
    std::ofstream probe(temporary, std::ios::binary | std::ios::trunc);
    const bool writable = probe.is_open();
    probe.close();
    std::error_code ignored;
    fs::remove(temporary, ignored);
    if (!writable) {
      throw std::runtime_error(std::format("cannot write {}", o.out));
    }
  }
  const DetectorFile file = load_detector(o.detector);
  const DetectorMeta& meta = file.meta;
  const Project project = read_project(o.project, o.image_dirs);
  if (project.classes != meta.classes) {
    throw ProjectError(std::format(
        "{}: its classes are not the ones {} was trained on (the same names, in the same order)",
        project.path, o.detector));
  }
  const std::size_t n = project.images.size();
  const ImageSplits sets = image_splits(project, meta, !o.ignore_group_splits, o.new_split);
  const std::vector<std::optional<Split>>& split = sets.split;
  std::vector<bool> left_out(n, false);
  for (const std::size_t i : sets.in_no_set) {
    left_out[i] = true;
  }
  std::vector<std::string> unnamed;
  for (const std::size_t i : sets.unnamed) {
    unnamed.push_back(project.images[i].path);
  }
  // Each image that has a part, with a file of its own.
  std::vector<const ProjectImage*> every;
  for (std::size_t i = 0; i < n; ++i) {
    if (!left_out[i]) {
      every.push_back(&project.images[i]);
    }
  }
  const auto list = [](const std::vector<std::string>& paths) {
    std::string text;
    for (std::size_t i = 0; i < paths.size() && i < 5; ++i) {
      text += "\n  " + paths[i];
    }
    if (paths.size() > 5) {
      text += std::format("\n  and {} more", paths.size() - 5);
    }
    return text;
  };
  require_image_files(project.path, every);
  if (!unnamed.empty()) {
    throw ProjectError(std::format(
        "{} gives no split for {} of the project's images (it was not trained on them); say "
        "where they go with --new-split train|validate|test:{}",
        o.detector, unnamed.size(), list(unnamed)));
  }
  if (every.empty() && n > 0) {
    throw ProjectError(std::format(
        "{}: none of its images is in a set (its group_splits): there is nothing to mine",
        project.path));
  }

  engine::Detector detector(meta.network(o.device, o.amp));
  detector.load_state(file.model);
  const auto classes = static_cast<std::int64_t>(meta.classes.size());
  const auto hard_negative = static_cast<std::uint16_t>(classes);
  log << std::format("detector: {} (epoch {}, {} on {}{}); proposals at {} and above\n",
                     o.detector, meta.epoch, meta.arch, detector.device(),
                     detector.amp() ? ", mixed precision" : "", o.threshold);
  log << std::format("chips: {} pixels over {} m; a proposal finds an object within {} m\n",
                     meta.pixels, meta.metres, meta.match_metres);
  log << sets.notes(project, o.detector);
  if (o.new_split && !o.ignore_group_splits && project.gives_sets()) {
    log << "  --new-split is not used: the project's group_splits says where each image goes\n";
  }

  // ---- the detector over every image: which chips to cut, and the chips ----------------
  ProgressLine progress(o.progress);
  MineResult result;
  result.images = static_cast<std::int64_t>(every.size());
  result.left_out = static_cast<std::int64_t>(sets.in_no_set.size());
  std::vector<std::vector<Row>> rows(n);
  const auto chip_bytes = static_cast<std::size_t>(meta.pixels * meta.pixels * meta.bands);
  fs::path waiting = target;
  waiting += ".chips.tmp";
  Spool spool(waiting);
  std::vector<std::uint8_t> chips;
  const std::size_t to_detect = every.size();
  std::size_t detecting = 0;
  GroundImageLoader loader(std::move(every), meta.metres, meta.pixels, o.gsd);
  for (std::size_t i = 0; i < n; ++i) {
    if (left_out[i]) {
      continue;
    }
    progress.show(std::format("  detecting {}/{}", ++detecting, to_detect));
    const ProjectImage& image = project.images[i];
    const GroundImage ground = loader.next();
    if (ground.bytes.channels != meta.bands) {
      progress.clear();
      throw ProjectError(std::format("{} has {} bands; the detector was trained on {}",
                                     image.path, ground.bytes.channels, meta.bands));
    }
    const std::vector<Proposal> proposals =
        propose(detector, ground, classes, o.threshold, meta.suppress_metres, meta.max_proposals);
    const std::vector<std::int64_t> found = match_labels(ground, proposals, meta.match_metres);
    const std::vector<Proposal> placed = in_image(ground, proposals);
    // A proposal on an object no nearer than the reach: a second peak on it,
    // or one off its centre - not ground.
    const std::vector<bool> near = within_reach(placed, ground.labels, meta.object_metres,
                                                ground.metres_x, ground.metres_y);
    for (std::size_t p = 0; p < proposals.size(); ++p) {
      if (found[p] < 0 && near[p]) {
        result.near_objects += 1;
      }
    }
    const auto s = static_cast<std::size_t>(*split[i]);
    std::int64_t mistakes = 0;
    for (const MinedRow& mined :
         mined_rows(found, near, ground.labels, o.max_negatives, hard_negative)) {
      Row row;
      row.label = mined.label;
      row.kind = mined.kind;
      if (mined.kind == MinedKind::missed) {
        const auto object = static_cast<std::size_t>(mined.object);
        row.x = ground.points[object].x;
        row.y = ground.points[object].y;
        row.source_x = ground.labels[object].x;
        row.source_y = ground.labels[object].y;
        result.missed[s] += 1;
      } else {
        const auto p = static_cast<std::size_t>(mined.proposal);
        row.x = proposals[p].x;
        row.y = proposals[p].y;
        row.source_x = placed[p].x;
        row.source_y = placed[p].y;
        row.score = proposals[p].score;
        if (mined.kind == MinedKind::found) {
          result.found[s] += 1;
        } else {
          result.mistakes[s] += 1;
          ++mistakes;
        }
      }
      rows[i].push_back(row);
    }
    std::int64_t unmatched = 0;
    for (std::size_t p = 0; p < proposals.size(); ++p) {
      unmatched += found[p] < 0 && !near[p] ? 1 : 0;
    }
    result.mistakes_dropped += unmatched - mistakes;
    result.rows += static_cast<std::int64_t>(rows[i].size());
    if (!rows[i].empty()) {
      chips.assign(chip_bytes * rows[i].size(), 0);
      for (std::size_t r = 0; r < rows[i].size(); ++r) {
        cut_chip_into(ground.bytes, rows[i][r].x, rows[i][r].y, meta.pixels,
                      std::span(chips).subspan(r * chip_bytes, chip_bytes));
      }
      spool.write(chips);
    }
  }
  progress.clear();

  // ---- the chips and what is known of each, into the dataset file ---------------------
  const std::int64_t p = meta.pixels;
  const auto total = static_cast<hsize_t>(result.rows);
  std::vector<std::uint16_t> labels;
  std::vector<std::int8_t> gt;
  std::vector<std::uint8_t> splits;
  std::vector<std::int32_t> source_index;
  std::vector<double> source_x;
  std::vector<double> source_y;
  std::vector<float> score;
  std::vector<std::uint8_t> kind;
  std::vector<std::string> source_paths;
  for (std::size_t i = 0; i < n; ++i) {
    source_paths.push_back(project.images[i].path);
    for (const Row& row : rows[i]) {
      labels.push_back(row.label);
      gt.push_back(row.kind == MinedKind::mistake ? 0 : 1);
      splits.push_back(static_cast<std::uint8_t>(*split[i]));
      source_index.push_back(static_cast<std::int32_t>(i));
      source_x.push_back(row.source_x);
      source_y.push_back(row.source_y);
      score.push_back(row.score);
      kind.push_back(static_cast<std::uint8_t>(row.kind));
    }
  }
  std::vector<std::string> class_names = meta.classes;
  class_names.emplace_back("hard_negative");
  try {
    const std::scoped_lock lock(h5::library_mutex());
    h5::quiet_errors();
    const h5::File out = h5::create_file(util::to_utf8(temporary));
    const hid_t f = out.get();
    const h5::Dataset images =
        h5::create_dataset(f, "images", H5T_STD_U8LE,
                           {total, static_cast<hsize_t>(p), static_cast<hsize_t>(p),
                            static_cast<hsize_t>(meta.bands)});
    spool.rewind();
    const hsize_t step = std::max<std::size_t>(1, kStepBytes / chip_bytes);
    chips.resize(static_cast<std::size_t>(std::min(step, total)) * chip_bytes);
    for (hsize_t written = 0; written < total;) {
      const hsize_t count = std::min(step, total - written);
      progress.show(std::format("  writing chips {}/{}", written + count, total));
      spool.read(std::span(chips.data(), static_cast<std::size_t>(count) * chip_bytes));
      h5::write_rows(images, written, count, H5T_NATIVE_UINT8, chips.data());
      written += count;
    }
    progress.clear();
    h5::write_dataset(f, "labels", H5T_STD_U16LE, H5T_NATIVE_UINT16, {total}, labels.data());
    // HDF5 converts no integer to an enumeration: the values go in as one.
    const h5::Datatype boolean = bool_type(H5T_STD_I8LE);
    const h5::Datatype in_memory = bool_type(H5T_NATIVE_INT8);
    h5::write_dataset(f, "gt", boolean.get(), in_memory.get(), {total}, gt.data());
    h5::write_dataset(f, "split", H5T_STD_U8LE, H5T_NATIVE_UINT8, {total}, splits.data());
    h5::write_strings(f, "classes", class_names);
    h5::write_dataset(f, "source_index", H5T_STD_I32LE, H5T_NATIVE_INT32, {total},
                      source_index.data());
    h5::write_strings(f, "source_paths", source_paths);
    h5::write_dataset(f, "source_x", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, {total}, source_x.data());
    h5::write_dataset(f, "source_y", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, {total}, source_y.data());
    h5::write_dataset(f, "detector_score", H5T_IEEE_F32LE, H5T_NATIVE_FLOAT, {total},
                      score.data());
    h5::write_dataset(f, "kind", H5T_STD_U8LE, H5T_NATIVE_UINT8, {total}, kind.data());
    h5::flush(out);
  } catch (...) {
    progress.clear();
    std::error_code ignored;
    fs::remove(temporary, ignored);
    throw;
  }
  {
    // The dataset is whole in the temporary file: a target that cannot be
    // replaced (it is open in another program) must not cost the run.
    std::error_code error;
    fs::rename(temporary, target, error);
    if (error) {
      folder.keep();
      throw std::runtime_error(std::format(
          "cannot put the dataset at {} ({}); it is complete in {} - rename that file",
          o.out, error.message(), util::to_utf8(temporary)));
    }
  }
  folder.keep();

  for (int s = 0; s < 3; ++s) {
    const auto k = static_cast<std::size_t>(s);
    log << std::format("  {:<8}  {} found, {} hard negatives, {} missed\n",
                       split_name(static_cast<Split>(s)), result.found[k], result.mistakes[k],
                       result.missed[k]);
  }
  if (result.near_objects > 0) {
    log << std::format("  {} proposals left out: within {} m of a label they did not find (a "
                       "second peak on an object, or one off its centre)\n",
                       result.near_objects, meta.object_metres);
  }
  if (result.mistakes_dropped > 0) {
    log << std::format("  {} more hard negatives left out past --max-negatives {}\n",
                       result.mistakes_dropped, o.max_negatives);
  }
  log << std::format("dataset: {} ({} rows of {} x {} x {})\n", o.out, result.rows, p, p,
                     meta.bands);
  return result;
}

}  // namespace mic::cascade
