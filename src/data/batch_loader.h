// Reads batches of images ahead of the consumer, on worker threads.
#pragma once

#include "data/snippet_file.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace mic::data {

struct LoaderOptions {
  std::size_t batch_size = 64;
  // Reader threads. 0 reads on the calling thread, inside next().
  int threads = 4;
  // Batches read ahead of the one the consumer holds; 0 means one per thread.
  // The loader keeps prefetch + 1 batch buffers.
  int prefetch = 0;
  // Leave out a last batch smaller than batch_size.
  bool drop_last = false;
  // Memory for the batch buffers, in place of the loader's own. Called on the
  // constructing thread, once per buffer, as allocate(index, bytes); what it
  // returns must stay valid for as long as the loader lives. The engine hands
  // out page-locked memory here, which the GPU can be fed from directly.
  std::function<std::byte*(std::size_t index, std::size_t bytes)> allocate;
};

struct Batch {
  // count images as stored, (count, H, W, C), little-endian values. Valid
  // until the next call to next() or start().
  std::span<const std::byte> pixels;
  std::size_t index = 0;  // which batch of the epoch
  std::size_t first = 0;  // position of its first image in the epoch's row list
  std::size_t count = 0;
  std::size_t buffer = 0;  // which of the loader's buffers pixels points into
};

// One epoch at a time: start() with the file rows to deliver, in order, then
// next() until it returns false. Batches come back in order whatever order
// the threads finish in. The threads live as long as the loader, so later
// epochs pay no start-up cost.
class BatchLoader {
 public:
  BatchLoader(const SnippetFile& file, const LoaderOptions& options);
  ~BatchLoader();
  BatchLoader(const BatchLoader&) = delete;
  BatchLoader& operator=(const BatchLoader&) = delete;

  // Begins an epoch, abandoning whatever is left of the previous one.
  void start(std::vector<std::int64_t> rows);
  // The next batch, waiting for it if need be; false once the epoch is over.
  // A read error on a worker thread is rethrown here.
  bool next(Batch& batch);

  [[nodiscard]] std::size_t batch_count() const noexcept;
  // How many batch buffers the loader keeps: prefetch + 1, or 1 without
  // threads.
  [[nodiscard]] std::size_t buffer_count() const noexcept;
  [[nodiscard]] const ImageFormat& image() const noexcept;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace mic::data
