// Paths cross this program as UTF-8 std::string (what CLI11 hands over and
// what HDF5 takes). These convert to and from std::filesystem::path, whose
// narrow-string constructor would read the bytes in the system code page on
// Windows.
#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace mic::util {

inline std::filesystem::path to_path(std::string_view utf8) {
  return std::filesystem::path(std::u8string(utf8.begin(), utf8.end()));
}

inline std::string to_utf8(const std::filesystem::path& path) {
  const std::u8string text = path.u8string();
  return std::string(text.begin(), text.end());
}

}  // namespace mic::util
