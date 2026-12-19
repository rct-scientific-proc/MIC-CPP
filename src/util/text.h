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
