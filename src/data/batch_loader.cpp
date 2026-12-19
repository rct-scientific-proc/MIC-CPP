#include "data/batch_loader.h"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace mic::data {

namespace {

enum class SlotState { empty, filling, ready };

struct Slot {
  std::span<std::byte> pixels;
  std::vector<std::byte> owned;  // empty when the caller supplied the memory
  SlotState state = SlotState::empty;
  std::exception_ptr error;
};

}  // namespace

// Batch b is read into slot b % slots.size(). A worker may claim batch b only
// once batch b - slots.size() has been handed back, which is what bounds the
// read-ahead: with the consumer holding batch k, batches up to k + prefetch
// are in memory or on their way.
struct BatchLoader::State {
  ImageFormat format;
  std::size_t image_bytes = 0;
  LoaderOptions options;

  std::mutex mutex;
  std::condition_variable work;   // workers: a batch may be claimable
  std::condition_variable ready;  // consumer: a slot was filled, or a worker went idle

  std::vector<Slot> slots;
  std::vector<std::int64_t> rows;  // this epoch's rows; fixed while workers are active
  std::size_t batch_count = 0;
  std::size_t next_claim = 0;    // first batch no worker has taken
  std::size_t next_deliver = 0;  // first batch the consumer has not received
  std::size_t released = 0;      // batches the consumer has handed back
  bool holding = false;          // the consumer holds batch next_deliver - 1
  bool running = false;          // an epoch is in progress
  bool shutdown = false;
  int active = 0;                // workers inside a read
  std::exception_ptr failure;    // the epoch's first read error

  ImageReader inline_reader;  // threads == 0
  std::vector<std::thread> threads;

  [[nodiscard]] std::size_t batch_first(std::size_t batch) const {
    return batch * options.batch_size;
  }
  [[nodiscard]] std::size_t batch_size_of(std::size_t batch) const {
    return std::min(options.batch_size, rows.size() - batch_first(batch));
  }

  void fill(ImageReader& reader, std::size_t batch, Slot& slot) const {
    const std::size_t count = batch_size_of(batch);
    reader.read(std::span<const std::int64_t>(rows).subspan(batch_first(batch), count),
                slot.pixels.first(count * image_bytes));
  }

  void work_loop(ImageReader reader) {
    std::unique_lock lock(mutex);
    for (;;) {
      work.wait(lock, [this] {
        return shutdown ||
               (running && next_claim < batch_count && next_claim < released + slots.size());
      });
      if (shutdown) {
        return;
      }
      const std::size_t batch = next_claim++;
      Slot& slot = slots[batch % slots.size()];
      slot.state = SlotState::filling;
      ++active;
      lock.unlock();

      std::exception_ptr error;
      try {
        fill(reader, batch, slot);
      } catch (...) {
        error = std::current_exception();
      }

      lock.lock();
      --active;
      slot.error = error;
      slot.state = SlotState::ready;
      ready.notify_all();
    }
  }
};

BatchLoader::BatchLoader(const SnippetFile& file, const LoaderOptions& options)
    : state_(std::make_unique<State>()) {
  if (options.batch_size == 0) {
    throw std::invalid_argument("BatchLoader: the batch size must be at least 1");
  }
  State& s = *state_;
  s.format = file.image();
  s.image_bytes = s.format.bytes_per_image();
  s.options = options;
  s.options.threads = std::max(0, options.threads);
  s.options.prefetch = options.prefetch > 0 ? options.prefetch : std::max(1, s.options.threads);

  const std::size_t slot_count =
      s.options.threads == 0 ? 1 : static_cast<std::size_t>(s.options.prefetch) + 1;
  s.slots.resize(slot_count);
  const std::size_t buffer_bytes = s.options.batch_size * s.image_bytes;
  for (std::size_t i = 0; i < slot_count; ++i) {
    Slot& slot = s.slots[i];
    if (s.options.allocate) {
      std::byte* const memory = s.options.allocate(i, buffer_bytes);
      if (memory == nullptr) {
        throw std::invalid_argument("BatchLoader: the buffer allocator returned no memory");
      }
      slot.pixels = std::span<std::byte>(memory, buffer_bytes);
    } else {
      slot.owned.resize(buffer_bytes);
      slot.pixels = slot.owned;
    }
  }

  if (s.options.threads == 0) {
    s.inline_reader = file.reader();
    return;
  }
  // Every reader is opened before any thread starts, so a file that cannot be
  // opened fails here, on the caller's thread.
  std::vector<ImageReader> readers;
  for (int i = 0; i < s.options.threads; ++i) {
    readers.push_back(file.reader());
  }
  try {
    for (ImageReader& reader : readers) {
      s.threads.emplace_back(
          [&s, reader = std::move(reader)]() mutable { s.work_loop(std::move(reader)); });
    }
  } catch (...) {
    {
      const std::scoped_lock lock(s.mutex);
      s.shutdown = true;
    }
    s.work.notify_all();
    for (std::thread& thread : s.threads) {
      thread.join();
    }
    throw;
  }
}

BatchLoader::~BatchLoader() {
  State& s = *state_;
  {
    const std::scoped_lock lock(s.mutex);
    s.shutdown = true;
  }
  s.work.notify_all();
  for (std::thread& thread : s.threads) {
    thread.join();
  }
}

void BatchLoader::start(std::vector<std::int64_t> rows) {
  State& s = *state_;
  std::unique_lock lock(s.mutex);
  // Stop new claims, then wait out the reads already under way: they still
  // use the old row list and their slots.
  s.running = false;
  s.ready.wait(lock, [&s] { return s.active == 0; });

  s.rows = std::move(rows);
  s.batch_count = s.options.drop_last ? s.rows.size() / s.options.batch_size
                                      : (s.rows.size() + s.options.batch_size - 1) /
                                            s.options.batch_size;
  s.next_claim = 0;
  s.next_deliver = 0;
  s.released = 0;
  s.holding = false;
  s.failure = nullptr;
  for (Slot& slot : s.slots) {
    slot.state = SlotState::empty;
    slot.error = nullptr;
  }
  s.running = true;
  lock.unlock();
  s.work.notify_all();
}

bool BatchLoader::next(Batch& batch) {
  State& s = *state_;
  std::unique_lock lock(s.mutex);
  if (s.failure) {
    std::rethrow_exception(s.failure);
  }
  if (s.holding) {
    // The batch handed out last time is done with: its slot may be refilled.
    s.slots[(s.next_deliver - 1) % s.slots.size()].state = SlotState::empty;
    ++s.released;
    s.holding = false;
    s.work.notify_all();
  }
  if (!s.running || s.next_deliver == s.batch_count) {
    return false;
  }

  const std::size_t index = s.next_deliver;
  Slot& slot = s.slots[index % s.slots.size()];
  if (s.options.threads == 0) {
    lock.unlock();
    s.fill(s.inline_reader, index, slot);
    lock.lock();
  } else {
    s.ready.wait(lock, [&slot] { return slot.state == SlotState::ready; });
    if (slot.error) {
      s.failure = slot.error;
      s.running = false;  // no further batches are claimed
      std::rethrow_exception(s.failure);
    }
  }

  batch.index = index;
  batch.first = s.batch_first(index);
  batch.count = s.batch_size_of(index);
  batch.pixels = std::span<const std::byte>(slot.pixels).first(batch.count * s.image_bytes);
  batch.buffer = index % s.slots.size();
  ++s.next_deliver;
  s.holding = true;
  return true;
}

std::size_t BatchLoader::batch_count() const noexcept { return state_->batch_count; }

std::size_t BatchLoader::buffer_count() const noexcept { return state_->slots.size(); }

const ImageFormat& BatchLoader::image() const noexcept { return state_->format; }

}  // namespace mic::data
