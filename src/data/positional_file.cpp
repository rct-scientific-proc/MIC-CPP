#include "data/positional_file.h"

#include <algorithm>
#include <stdexcept>
#include <system_error>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace mic::data {

namespace {

// One system call never moves more than this: ReadFile counts in 32 bits and
// Linux caps a read just under 2 GiB.
constexpr std::size_t kMaxReadBytes = std::size_t{1} << 30;

[[noreturn]] void fail_short(const std::string& path, std::uint64_t offset) {
  throw std::runtime_error("'" + path + "' ends before byte " + std::to_string(offset) +
                           ": the file is shorter than its contents say");
}

#ifdef _WIN32
std::wstring widen(const std::string& utf8) {
  if (utf8.empty()) {
    return {};
  }
  const int length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(),
                                         static_cast<int>(utf8.size()), nullptr, 0);
  if (length <= 0) {
    throw std::runtime_error("'" + utf8 + "' is not a valid UTF-8 path");
  }
  std::wstring wide(static_cast<std::size_t>(length), L'\0');
  MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(),
                      static_cast<int>(utf8.size()), wide.data(), length);
  return wide;
}

[[noreturn]] void fail_system(const std::string& what) {
  throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), what);
}
#else
static_assert(sizeof(off_t) == 8, "file offsets must be 64-bit");

[[noreturn]] void fail_system(const std::string& what) {
  throw std::system_error(errno, std::generic_category(), what);
}
#endif

}  // namespace

#ifdef _WIN32

PositionalFile::PositionalFile(const std::string& path) : path_(path) {
  // Every sharing mode: the file stays readable, writable and renamable by
  // others, as a file opened on Linux is. HDF5's own lock keeps writers out
  // while the dataset is in use.
  const HANDLE handle =
      CreateFileW(widen(path).c_str(), GENERIC_READ,
                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                  FILE_ATTRIBUTE_NORMAL, nullptr);
  if (handle == INVALID_HANDLE_VALUE) {
    fail_system("cannot open '" + path + "'");
  }
  handle_ = handle;
}

bool PositionalFile::is_open() const noexcept { return handle_ != nullptr; }

std::uint64_t PositionalFile::size() const {
  LARGE_INTEGER size{};
  if (!GetFileSizeEx(static_cast<HANDLE>(handle_), &size)) {
    fail_system("cannot read the size of '" + path_ + "'");
  }
  return static_cast<std::uint64_t>(size.QuadPart);
}

void PositionalFile::read_at(std::uint64_t offset, std::span<std::byte> out) const {
  while (!out.empty()) {
    const DWORD wanted = static_cast<DWORD>(std::min(out.size(), kMaxReadBytes));
    OVERLAPPED position{};
    position.Offset = static_cast<DWORD>(offset & 0xFFFFFFFFu);
    position.OffsetHigh = static_cast<DWORD>(offset >> 32);
    DWORD got = 0;
    if (!ReadFile(static_cast<HANDLE>(handle_), out.data(), wanted, &got, &position)) {
      if (GetLastError() == ERROR_HANDLE_EOF) {
        fail_short(path_, offset);
      }
      fail_system("cannot read '" + path_ + "'");
    }
    if (got == 0) {
      fail_short(path_, offset);
    }
    offset += got;
    out = out.subspan(got);
  }
}

void PositionalFile::close() noexcept {
  if (handle_ != nullptr) {
    CloseHandle(static_cast<HANDLE>(handle_));
    handle_ = nullptr;
  }
}

PositionalFile::PositionalFile(PositionalFile&& other) noexcept
    : path_(std::move(other.path_)), handle_(std::exchange(other.handle_, nullptr)) {}

PositionalFile& PositionalFile::operator=(PositionalFile&& other) noexcept {
  if (this != &other) {
    close();
    path_ = std::move(other.path_);
    handle_ = std::exchange(other.handle_, nullptr);
  }
  return *this;
}

#else  // POSIX

PositionalFile::PositionalFile(const std::string& path) : path_(path) {
  fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd_ < 0) {
    fail_system("cannot open '" + path + "'");
  }
}

bool PositionalFile::is_open() const noexcept { return fd_ >= 0; }

std::uint64_t PositionalFile::size() const {
  struct stat info {};
  if (::fstat(fd_, &info) != 0) {
    fail_system("cannot read the size of '" + path_ + "'");
  }
  return static_cast<std::uint64_t>(info.st_size);
}

void PositionalFile::read_at(std::uint64_t offset, std::span<std::byte> out) const {
  while (!out.empty()) {
    const std::size_t wanted = std::min(out.size(), kMaxReadBytes);
    const ssize_t got = ::pread(fd_, out.data(), wanted, static_cast<off_t>(offset));
    if (got < 0) {
      if (errno == EINTR) {
        continue;
      }
      fail_system("cannot read '" + path_ + "'");
    }
    if (got == 0) {
      fail_short(path_, offset);
    }
    offset += static_cast<std::uint64_t>(got);
    out = out.subspan(static_cast<std::size_t>(got));
  }
}

void PositionalFile::close() noexcept {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

PositionalFile::PositionalFile(PositionalFile&& other) noexcept
    : path_(std::move(other.path_)), fd_(std::exchange(other.fd_, -1)) {}

PositionalFile& PositionalFile::operator=(PositionalFile&& other) noexcept {
  if (this != &other) {
    close();
    path_ = std::move(other.path_);
    fd_ = std::exchange(other.fd_, -1);
  }
  return *this;
}

#endif

PositionalFile::~PositionalFile() { close(); }

}  // namespace mic::data
