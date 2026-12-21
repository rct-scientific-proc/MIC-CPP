# What mic's build downloads for itself, and where it keeps it.
#
#   MIC_DEPS_DIR       Where fetched dependencies live. Defaults to a per-user
#                      cache, so that deleting a build directory does not cost
#                      the downloads again:
#                        Windows  %LOCALAPPDATA%/mic-deps
#                        Linux    $XDG_CACHE_HOME/mic-deps or ~/.cache/mic-deps
#                      The environment variable MIC_DEPS_DIR overrides the
#                      default too.
#   MIC_KEEP_ARCHIVES  Keep the downloaded archives after unpacking them.
#
# Used by MicLibTorch.cmake and MicNinja.cmake. Nothing here needs project().
include_guard(GLOBAL)

set(MIC_DEPS_DIR "" CACHE PATH
    "Where downloaded dependencies are unpacked (empty: a per-user cache directory)")
option(MIC_KEEP_ARCHIVES "Keep downloaded archives after unpacking them" OFF)

function(_mic_deps_dir out)
  if(MIC_DEPS_DIR)
    set(dir "${MIC_DEPS_DIR}")
  elseif(NOT "$ENV{MIC_DEPS_DIR}" STREQUAL "")
    set(dir "$ENV{MIC_DEPS_DIR}")
  elseif(CMAKE_HOST_WIN32 AND NOT "$ENV{LOCALAPPDATA}" STREQUAL "")
    set(dir "$ENV{LOCALAPPDATA}/mic-deps")
  elseif(NOT "$ENV{XDG_CACHE_HOME}" STREQUAL "")
    set(dir "$ENV{XDG_CACHE_HOME}/mic-deps")
  elseif(NOT "$ENV{HOME}" STREQUAL "")
    set(dir "$ENV{HOME}/.cache/mic-deps")
  else()
    message(FATAL_ERROR
      "mic: cannot choose a dependency cache directory. Set MIC_DEPS_DIR.")
  endif()
  file(TO_CMAKE_PATH "${dir}" dir)
  set(${out} "${dir}" PARENT_SCOPE)
endfunction()

# Leaves a file with the expected SHA-256 at `archive`, downloading it unless
# one is already there. Anything else at that path is replaced.
function(_mic_download what url archive expected size)
  if(EXISTS "${archive}")
    message(STATUS "mic: checking ${archive}")
    file(SHA256 "${archive}" actual)
    if(actual STREQUAL expected)
      return()
    endif()
    file(REMOVE "${archive}")
  endif()
  get_filename_component(dir "${archive}" DIRECTORY)
  file(MAKE_DIRECTORY "${dir}")
  message(STATUS "mic: downloading ${what} (${size}), once, into ${dir}")
  file(DOWNLOAD "${url}" "${archive}"
       STATUS status SHOW_PROGRESS TLS_VERIFY ON INACTIVITY_TIMEOUT 120)
  list(GET status 0 code)
  if(NOT code EQUAL 0)
    list(GET status 1 reason)
    file(REMOVE "${archive}")
    message(FATAL_ERROR "mic: downloading ${url} failed: ${reason}")
  endif()
  file(SHA256 "${archive}" actual)
  if(NOT actual STREQUAL expected)
    file(REMOVE "${archive}")
    message(FATAL_ERROR
      "mic: ${url} does not match its pinned SHA-256.\n"
      "  expected ${expected}\n"
      "  received ${actual}\n"
      "The download was removed. If the publisher has replaced the file, "
      "update the hash pinned in mic's cmake/ folder after checking it.")
  endif()
endfunction()
