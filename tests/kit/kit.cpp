#include "kit/kit.h"

#include "util/path.h"

#include <bit>
#include <fstream>

namespace mic::kit {

std::string to_utf8(const fs::path& path) { return mic::util::to_utf8(path); }

fs::path from_utf8(std::string_view text) { return mic::util::to_path(std::string(text)); }

void write_text(const fs::path& path, std::string_view text) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  stream.write(text.data(), static_cast<std::streamsize>(text.size()));
  if (!stream) {
    throw std::runtime_error("cannot write " + to_utf8(path));
  }
}

void write_bytes(const fs::path& path, const std::vector<std::uint8_t>& bytes) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  stream.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
  if (!stream) {
    throw std::runtime_error("cannot write " + to_utf8(path));
  }
}

std::vector<std::uint8_t> read_bytes(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("cannot read " + to_utf8(path));
  }
  return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(stream)),
                                   std::istreambuf_iterator<char>());
}

void write_json(const fs::path& path, const Json& value, int indent) {
  write_text(path, value.dump(indent) + "\n");
}

std::uint16_t to_half(float value) {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000U);
  const int exponent = static_cast<int>((bits >> 23) & 0xFFU) - 127;
  std::uint32_t mantissa = bits & 0x7FFFFFU;
  if (exponent == 128) {  // infinity or not a number
    return static_cast<std::uint16_t>(sign | 0x7C00U | (mantissa != 0 ? 0x200U : 0U));
  }
  if (exponent > 15) {
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  }
  if (exponent >= -14) {  // a normal half: ten bits of the mantissa, the rest rounded
    std::uint32_t half = (static_cast<std::uint32_t>(exponent + 15) << 10) | (mantissa >> 13);
    const std::uint32_t rest = mantissa & 0x1FFFU;
    if (rest > 0x1000U || (rest == 0x1000U && (half & 1U) != 0)) {
      ++half;  // may carry into the exponent, which is then the right answer
    }
    return static_cast<std::uint16_t>(sign | half);
  }
  if (exponent < -25) {
    return sign;
  }
  // Below the smallest normal half: the leading one moves into the mantissa.
  mantissa |= 0x800000U;
  const int shift = -exponent - 14 + 13;
  std::uint32_t half = mantissa >> shift;
  const std::uint32_t rest = mantissa & ((1U << shift) - 1U);
  const std::uint32_t middle = 1U << (shift - 1);
  if (rest > middle || (rest == middle && (half & 1U) != 0)) {
    ++half;
  }
  return static_cast<std::uint16_t>(sign | half);
}

float from_half(std::uint16_t bits) {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000U) << 16;
  const std::uint32_t exponent = (bits >> 10) & 0x1FU;
  const std::uint32_t mantissa = bits & 0x3FFU;
  if (exponent == 0) {
    const float value = static_cast<float>(mantissa) * 0x1p-24F;
    return sign != 0 ? -value : value;
  }
  if (exponent == 31) {
    return std::bit_cast<float>(sign | 0x7F800000U | (mantissa << 13));
  }
  return std::bit_cast<float>(sign | ((exponent + 112) << 23) | (mantissa << 13));
}

}  // namespace mic::kit
