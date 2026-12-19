// A file opened for reads at explicit byte offsets.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace mic::data {

// Reads take their offset as an argument, so they never race on a shared file
// position. Give each thread its own PositionalFile all the same: Windows
// serialises every operation made through one synchronous handle, and reads
// through separate handles run in parallel.
class PositionalFile {
 public:
  PositionalFile() noexcept = default;
  // path is UTF-8. Throws std::system_error if the file cannot be opened.
  explicit PositionalFile(const std::string& path);
  PositionalFile(const PositionalFile&) = delete;
  PositionalFile& operator=(const PositionalFile&) = delete;
  PositionalFile(PositionalFile&& other) noexcept;
  PositionalFile& operator=(PositionalFile&& other) noexcept;
  ~PositionalFile();

  [[nodiscard]] bool is_open() const noexcept;
  [[nodiscard]] std::uint64_t size() const;

  // Fills out from the bytes at offset. Throws if the read fails or the file
  // ends first: a short read is never returned.
  void read_at(std::uint64_t offset, std::span<std::byte> out) const;

 private:
  void close() noexcept;

  std::string path_;
#ifdef _WIN32
  void* handle_ = nullptr;  // a HANDLE; nullptr when closed
#else
  int fd_ = -1;
#endif
};

}  // namespace mic::data
