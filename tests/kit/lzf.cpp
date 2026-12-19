#include "kit/lzf.h"

#include <algorithm>

namespace mic::kit {

void lzf_append_literals(std::vector<std::uint8_t>& stream, const std::uint8_t* data,
                         std::size_t count) {
  while (count > 0) {
    const std::size_t run = std::min<std::size_t>(count, 32);
    stream.push_back(static_cast<std::uint8_t>(run - 1));
    stream.insert(stream.end(), data, data + run);
    data += run;
    count -= run;
  }
}

void lzf_append_reference(std::vector<std::uint8_t>& stream, std::size_t length,
                          std::size_t distance) {
  const std::size_t stored = length - 2;
  const std::size_t back = distance - 1;
  if (stored < 7) {
    stream.push_back(static_cast<std::uint8_t>(stored << 5 | back >> 8));
  } else {
    stream.push_back(static_cast<std::uint8_t>(7U << 5 | back >> 8));
    stream.push_back(static_cast<std::uint8_t>(stored - 7));
  }
  stream.push_back(static_cast<std::uint8_t>(back & 0xFF));
}

std::vector<std::uint8_t> lzf_compress(const std::vector<std::uint8_t>& data,
                                       std::size_t window) {
  std::vector<std::uint8_t> stream;
  std::size_t literal_start = 0;
  std::size_t at = 0;
  const auto flush = [&](std::size_t end) {
    lzf_append_literals(stream, data.data() + literal_start, end - literal_start);
  };
  while (at < data.size()) {
    std::size_t best_length = 0;
    std::size_t best_distance = 0;
    const std::size_t furthest = std::min(at, window);
    for (std::size_t distance = 1; distance <= furthest; ++distance) {
      std::size_t length = 0;
      while (length < 264 && at + length < data.size() &&
             data[at + length - distance] == data[at + length]) {
        ++length;
      }
      if (length > best_length) {
        best_length = length;
        best_distance = distance;
      }
    }
    if (best_length >= 3) {
      flush(at);
      lzf_append_reference(stream, best_length, best_distance);
      at += best_length;
      literal_start = at;
    } else {
      ++at;
    }
  }
  flush(data.size());
  return stream;
}

}  // namespace mic::kit
