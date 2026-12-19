// Column padding for UTF-8 text, and digit grouping.
//
// std::format's width counts differently per standard library when the text is
// not ASCII: bytes on GCC 13, estimated display columns on MSVC. Reports must
// read the same on every platform (and line up with the ones the Python code
// writes, which count code points), so padding is done here instead.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace mic::util {

// Number of code points in UTF-8 text (bytes that are not continuation bytes).
inline std::size_t utf8_length(std::string_view text) {
  std::size_t count = 0;
  for (const char c : text) {
    if ((static_cast<unsigned char>(c) & 0xC0U) != 0x80U) {
      ++count;
    }
  }
  return count;
}

// Whether the bytes are well-formed UTF-8: no stray or missing continuation
// byte, no overlong form, no surrogate, nothing past U+10FFFF. What a JSON
// writer needs of a string before it will write it.
inline bool valid_utf8(std::string_view text) {
  const auto* at = reinterpret_cast<const unsigned char*>(text.data());
  const unsigned char* const end = at + text.size();
  while (at < end) {
    const unsigned char lead = *at;
    if (lead < 0x80U) {
      ++at;
      continue;
    }
    // The bytes that follow, and the range of the first of them.
    int more = 0;
    unsigned char low = 0x80U;
    unsigned char high = 0xBFU;
    if (lead >= 0xC2U && lead <= 0xDFU) {
      more = 1;
    } else if (lead >= 0xE0U && lead <= 0xEFU) {
      more = 2;
      low = lead == 0xE0U ? 0xA0U : 0x80U;
      high = lead == 0xEDU ? 0x9FU : 0xBFU;
    } else if (lead >= 0xF0U && lead <= 0xF4U) {
      more = 3;
      low = lead == 0xF0U ? 0x90U : 0x80U;
      high = lead == 0xF4U ? 0x8FU : 0xBFU;
    } else {
      return false;
    }
    if (end - at <= more || at[1] < low || at[1] > high) {
      return false;
    }
    for (int i = 2; i <= more; ++i) {
      if ((at[i] & 0xC0U) != 0x80U) {
        return false;
      }
    }
    at += more + 1;
  }
  return true;
}

// 1234567 as "1,234,567": the same on every platform, with no locale involved.
inline std::string group_digits(std::int64_t value) {
  std::string digits = std::to_string(value);
  const std::size_t first = value < 0 ? 1 : 0;
  for (std::size_t at = digits.size(); at > first + 3; at -= 3) {
    digits.insert(at - 3, 1, ',');
  }
  return digits;
}

// One field of a CSV line: quoted, with quotes doubled, when it holds a
// comma, a quote or a line break.
inline std::string csv_field(std::string_view text) {
  if (text.find_first_of(",\"\r\n") == std::string_view::npos) {
    return std::string(text);
  }
  std::string quoted = "\"";
  for (const char c : text) {
    quoted += c;
    if (c == '"') {
      quoted += '"';
    }
  }
  return quoted + '"';
}

// Text followed by spaces up to `width` code points; never truncates.
inline std::string pad_right(std::string_view text, std::size_t width) {
  std::string out(text);
  const std::size_t length = utf8_length(text);
  if (length < width) {
    out.append(width - length, ' ');
  }
  return out;
}

}  // namespace mic::util
