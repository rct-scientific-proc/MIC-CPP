// An LZF compressor for the tests: mic only ever decodes the format, so the
// streams it is given to decode are made here.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mic::kit {

// Literal runs of up to 32 bytes.
void lzf_append_literals(std::vector<std::uint8_t>& stream, const std::uint8_t* data,
                         std::size_t count);
// A back reference of `length` bytes (3 to 264) from `distance` back (1 to 8192).
void lzf_append_reference(std::vector<std::uint8_t>& stream, std::size_t length,
                          std::size_t distance);
// At each position the longest match among the last `window` bytes, else a
// literal. Slow, and good enough to produce every length and distance.
std::vector<std::uint8_t> lzf_compress(const std::vector<std::uint8_t>& data,
                                       std::size_t window = 8192);

}  // namespace mic::kit
