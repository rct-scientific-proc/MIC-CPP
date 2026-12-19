// Things made one after another, the next ones on threads while the first
// is in use: images read from disk ahead of the network that runs over them.
#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace mic::util {

// make(0), make(1), ... make(count - 1), worked out on `threads` threads and
// handed out by next() in that order. Never more than `threads` of them are
// made and not yet handed out, so no more than that many are in memory
// beside the one in use. make must be safe to call from several threads at
// once, and what it refers to must outlive this object.
template <class T>
class ReadAhead {
 public:
  // threads 0: as many as the machine has cores, at most 4.
  ReadAhead(std::size_t count, std::function<T(std::size_t)> make, std::size_t threads = 0)
      : make_(std::move(make)), slots_(count) {
    if (threads == 0) {
      threads = std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 4);
    }
    threads = std::min(threads, count);
    ahead_ = std::max<std::size_t>(threads, 1);
    try {
      for (std::size_t t = 0; t < threads; ++t) {
        threads_.emplace_back([this] { work(); });
      }
    } catch (const std::system_error&) {
      // A thread that could not be started: the ones that were do the work,
      // and with none next() makes each thing itself.
    }
  }

  ~ReadAhead() {
    {
      const std::scoped_lock lock(mutex_);
      stopping_ = true;
    }
    changed_.notify_all();
    for (std::thread& thread : threads_) {
      thread.join();
    }
  }

  ReadAhead(const ReadAhead&) = delete;
  ReadAhead& operator=(const ReadAhead&) = delete;

  // The next thing: what make returned for it, or what it threw - for that
  // one, whatever became of those made ahead, which still come after it.
  // Throws std::logic_error past the last.
  T next() {
    std::unique_lock lock(mutex_);
    if (handed_ == slots_.size()) {
      throw std::logic_error("ReadAhead::next: past the last");
    }
    const std::size_t i = handed_;
    if (threads_.empty() && claimed_ == i) {
      ++claimed_;
      ++handed_;
      lock.unlock();
      return make_(i);
    }
    changed_.wait(lock, [&] { return slots_[i].ready; });
    Slot slot = std::move(slots_[i]);
    slots_[i] = Slot{};
    ++handed_;
    changed_.notify_all();
    lock.unlock();
    if (slot.error) {
      std::rethrow_exception(slot.error);
    }
    return std::move(*slot.value);
  }

 private:
  struct Slot {
    bool ready = false;
    std::optional<T> value;
    std::exception_ptr error;
  };

  void work() {
    std::unique_lock lock(mutex_);
    for (;;) {
      changed_.wait(lock, [&] {
        return stopping_ || claimed_ == slots_.size() || claimed_ < handed_ + ahead_;
      });
      if (stopping_ || claimed_ == slots_.size()) {
        return;
      }
      const std::size_t i = claimed_++;
      lock.unlock();
      Slot made;
      try {
        made.value.emplace(make_(i));
      } catch (...) {
        made.error = std::current_exception();
      }
      made.ready = true;
      lock.lock();
      slots_[i] = std::move(made);
      changed_.notify_all();
    }
  }

  std::function<T(std::size_t)> make_;
  std::mutex mutex_;
  std::condition_variable changed_;  // one is made, one is handed out, or it all stops
  std::size_t claimed_ = 0;          // taken by a thread to make
  std::size_t handed_ = 0;           // handed out
  std::size_t ahead_ = 1;            // how many may be taken and not yet handed out
  bool stopping_ = false;
  std::vector<Slot> slots_;
  std::vector<std::thread> threads_;
};

}  // namespace mic::util
