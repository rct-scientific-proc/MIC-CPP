#include "cascade/ground.h"

#include "cascade/match.h"
#include "engine/resize.h"
#include "image/image.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <format>
#include <limits>
#include <map>
#include <mutex>
#include <utility>
#include <span>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace mic::cascade {

Bytes resample(const Bytes& bytes, std::int64_t width, std::int64_t height) {
  if (width == bytes.width && height == bytes.height) {
    return bytes;
  }
  const data::ImageFormat stored{bytes.height, bytes.width, bytes.channels,
                                 data::PixelType::uint8};
  const engine::BatchResizer resizer(stored, height, width, "cpu");
  Bytes out;
  out.width = width;
  out.height = height;
  out.channels = bytes.channels;
  out.values.resize(static_cast<std::size_t>(width * height * bytes.channels));
  resizer(std::as_bytes(std::span(bytes.values)), 1, std::as_writable_bytes(std::span(out.values)));
  return out;
}

GroundImage load_ground_image(const ProjectImage& image, double metres, std::int64_t pixels,
                              std::optional<double> gsd) {
  if (image.resolved.empty()) {
    throw std::runtime_error(std::format(
        "{}: the image file is not there, nor beside the project, nor in any --images folder",
        image.path));
  }
  const image::Scene scene = image::read(image.resolved);
  const auto ground = metres_per_pixel(image, scene.width, scene.height, gsd);
  if (!ground) {
    throw std::runtime_error(std::format(
        "{}: the project gives no ground size for this image (no geodesic size, no UTM "
        "affine): give its pixel size with --gsd METRES",
        image.path));
  }
  GroundImage out;
  out.width = scene.width;
  out.height = scene.height;
  out.metres_x = ground->first;
  out.metres_y = ground->second;
  const auto [width, height] =
      resampled_size(scene.width, scene.height, ground->first, ground->second, metres, pixels);
  out.bytes = resample(to_bytes(scene), width, height);
  out.labels.reserve(image.labels.size());
  out.points.reserve(image.labels.size());
  for (const Label& label : image.labels) {
    const auto [x, y] = label_position(image, label, scene.width, scene.height);
    out.labels.push_back(Point{x, y, label.class_index});
    out.points.push_back(Point{out.to_ground_x(x), out.to_ground_y(y), label.class_index});
  }
  return out;
}

struct GroundImageLoader::Impl {
  std::vector<const ProjectImage*> images;
  double metres = 0.0;
  std::int64_t pixels = 0;
  std::optional<double> gsd;

  std::mutex mutex;
  std::condition_variable changed;  // an image is read, one is handed out, or the loader stops
  std::size_t claimed = 0;          // images a thread has taken to read
  std::size_t handed = 0;           // images handed out
  std::size_t ahead = 1;            // how many may be taken and not yet handed out
  bool stopping = false;
  struct Slot {
    bool ready = false;
    std::optional<GroundImage> image;
    std::exception_ptr error;
  };
  std::vector<Slot> slots;
  std::vector<std::thread> threads;

  void work() {
    std::unique_lock lock(mutex);
    for (;;) {
      changed.wait(lock, [&] {
        return stopping || claimed == images.size() || claimed < handed + ahead;
      });
      if (stopping || claimed == images.size()) {
        return;
      }
      const std::size_t i = claimed++;
      lock.unlock();
      Slot read;
      try {
        read.image = load_ground_image(*images[i], metres, pixels, gsd);
      } catch (...) {
        read.error = std::current_exception();
      }
      read.ready = true;
      lock.lock();
      slots[i] = std::move(read);
      changed.notify_all();
    }
  }
};

GroundImageLoader::GroundImageLoader(std::vector<const ProjectImage*> images, double metres,
                                     std::int64_t pixels, std::optional<double> gsd,
                                     std::size_t threads)
    : impl_(std::make_unique<Impl>()) {
  Impl& s = *impl_;
  s.images = std::move(images);
  s.metres = metres;
  s.pixels = pixels;
  s.gsd = gsd;
  s.slots.resize(s.images.size());
  if (threads == 0) {
    threads = std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 4);
  }
  threads = std::min(threads, s.images.size());
  s.ahead = std::max<std::size_t>(threads, 1);
  try {
    for (std::size_t t = 0; t < threads; ++t) {
      s.threads.emplace_back([&s] { s.work(); });
    }
  } catch (const std::system_error&) {
    // A thread that could not be started: the ones that were do the
    // reading, and with none next() reads each image itself.
  }
}

GroundImageLoader::~GroundImageLoader() {
  Impl& s = *impl_;
  {
    const std::scoped_lock lock(s.mutex);
    s.stopping = true;
  }
  s.changed.notify_all();
  for (std::thread& thread : s.threads) {
    thread.join();
  }
}

GroundImage GroundImageLoader::next() {
  Impl& s = *impl_;
  std::unique_lock lock(s.mutex);
  if (s.handed == s.images.size()) {
    throw std::logic_error("GroundImageLoader::next: past the last image");
  }
  const std::size_t i = s.handed;
  if (s.threads.empty() && s.claimed == i) {
    // No thread to read it: read here.
    ++s.claimed;
    lock.unlock();
    GroundImage image = load_ground_image(*s.images[i], s.metres, s.pixels, s.gsd);
    lock.lock();
    ++s.handed;
    return image;
  }
  s.changed.wait(lock, [&] { return s.slots[i].ready; });
  Impl::Slot slot = std::move(s.slots[i]);
  s.slots[i] = Impl::Slot{};
  ++s.handed;
  s.changed.notify_all();
  lock.unlock();
  if (slot.error) {
    std::rethrow_exception(slot.error);
  }
  return std::move(*slot.image);
}

std::vector<Proposal> in_image(const GroundImage& image, std::span<const Proposal> proposals) {
  std::vector<Proposal> out(proposals.begin(), proposals.end());
  for (Proposal& proposal : out) {
    proposal.x = image.from_ground_x(proposal.x);
    proposal.y = image.from_ground_y(proposal.y);
  }
  return out;
}

std::vector<Proposal> thin(const GroundImage& image, std::span<const Proposal> proposals,
                           double radius, std::size_t max_count) {
  std::vector<Proposal> kept;
  // The kept ones by square buckets `radius` metres across, so that only
  // the nine buckets round a proposal need looking at.
  const double bucket_x = radius > 0.0 ? radius / image.metres_x : 1.0;
  const double bucket_y = radius > 0.0 ? radius / image.metres_y : 1.0;
  std::map<std::pair<std::int64_t, std::int64_t>, std::vector<std::size_t>> buckets;
  const auto bucket_of = [&](const Proposal& p) {
    return std::pair{static_cast<std::int64_t>(std::floor(p.x / bucket_x)),
                     static_cast<std::int64_t>(std::floor(p.y / bucket_y))};
  };
  std::vector<Proposal> placed;  // the kept ones in the image's own pixels
  for (const Proposal& proposal : proposals) {
    if (kept.size() >= max_count) {
      break;
    }
    if (proposal.x < 0.0 || proposal.y < 0.0 ||
        proposal.x >= static_cast<double>(image.bytes.width) ||
        proposal.y >= static_cast<double>(image.bytes.height)) {
      continue;  // a peak in the padding
    }
    Proposal at = proposal;
    at.x = image.from_ground_x(proposal.x);
    at.y = image.from_ground_y(proposal.y);
    const auto [bx, by] = bucket_of(at);
    bool near = false;
    if (radius > 0.0) {
      for (std::int64_t dy = -1; dy <= 1 && !near; ++dy) {
        for (std::int64_t dx = -1; dx <= 1 && !near; ++dx) {
          const auto found = buckets.find({bx + dx, by + dy});
          if (found == buckets.end()) {
            continue;
          }
          for (const std::size_t k : found->second) {
            const double ex = (at.x - placed[k].x) * image.metres_x;
            const double ey = (at.y - placed[k].y) * image.metres_y;
            if (std::sqrt(ex * ex + ey * ey) <= radius) {
              near = true;
              break;
            }
          }
        }
      }
    }
    if (near) {
      continue;
    }
    buckets[{bx, by}].push_back(placed.size());
    placed.push_back(at);
    kept.push_back(proposal);
  }
  return kept;
}

std::vector<std::int64_t> match_labels(const GroundImage& image,
                                       std::span<const Proposal> proposals, double match_metres) {
  return match(in_image(image, proposals), image.labels, match_metres, image.metres_x,
               image.metres_y);
}

}  // namespace mic::cascade
