# Ninja for the mic build, on a machine that has none.
#
# The presets build with Ninja, and CMake stops at once when it finds no
# ninja: "CMake was unable to find a build program corresponding to Ninja".
# mic_provide_ninja(), called before project(), sees to it that there is one:
#
#   - Another generator, or CMAKE_MAKE_PROGRAM given: nothing to do.
#   - A ninja on PATH (ninja-build, ninja or samu, as CMake looks): it is used,
#     as it always was.
#   - Otherwise the official release binary for MIC_NINJA_VERSION is downloaded
#     from github.com/ninja-build/ninja, checked against the SHA-256 pinned
#     below and unpacked under MIC_DEPS_DIR (MicDeps.cmake), once per machine;
#     CMAKE_MAKE_PROGRAM then names it. It is also put first on PATH for the
#     configure step, where what that step starts (vcpkg) can find it.
#
#   MIC_FETCH_NINJA    ON (the default) as above; OFF never to download one,
#                      and to stop with the ways of installing it instead.
include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/MicDeps.cmake")

set(MIC_NINJA_VERSION "1.13.2")
option(MIC_FETCH_NINJA
       "Download Ninja ${MIC_NINJA_VERSION} for the build when none is on PATH" ON)

# <host>: the archive on github.com/ninja-build/ninja/releases/download/v<version>/,
# its SHA-256, and the program inside. The hashes are the ones GitHub
# publishes for the release's assets, and the ones of the files as downloaded
# on 2026-12-21. The Linux binary runs on glibc 2.28 (RHEL 8).
set(_mic_ninja_windows "ninja-win.zip"
    "07fc8261b42b20e71d1720b39068c2e14ffcee6396b76fb7a795fb460b78dc65" "ninja.exe")
set(_mic_ninja_linux "ninja-linux.zip"
    "5749cbc4e668273514150a80e387a957f933c6ed3f5f11e03fb30955e2bbead6" "ninja")

# What to tell someone whose machine has no Ninja and is to get none from here.
function(_mic_ninja_missing why)
  message(FATAL_ERROR
    "mic: the build uses Ninja and none is on PATH; ${why}.\n"
    "Install one, or name one with -DCMAKE_MAKE_PROGRAM=<path to ninja>:\n"
    "  Windows  Visual Studio's \"C++ CMake tools\" bring it (configure from a\n"
    "           Native Tools prompt), or: winget install Ninja-build.Ninja\n"
    "  RHEL     dnf install ninja-build   (from the powertools or crb repository)\n"
    "  Debian   apt install ninja-build")
endfunction()

function(mic_provide_ninja)
  if(NOT CMAKE_GENERATOR MATCHES "Ninja")
    return()
  endif()
  _mic_deps_dir(deps)

  # The Ninja a run before this one fetched stays this build directory's,
  # unless it is gone from the cache: then it is fetched again.
  set(ours FALSE)
  if(CMAKE_MAKE_PROGRAM)
    string(FIND "${CMAKE_MAKE_PROGRAM}" "${deps}/ninja-" at)
    if(at EQUAL 0)
      set(ours TRUE)
    endif()
    if(NOT ours OR (EXISTS "${CMAKE_MAKE_PROGRAM}" AND MIC_FETCH_NINJA))
      if(ours)
        get_filename_component(dir "${CMAKE_MAKE_PROGRAM}" DIRECTORY)
        _mic_ninja_on_path("${dir}")
      endif()
      return()  # the user's choice, or ours and still there
    endif()
    unset(CMAKE_MAKE_PROGRAM CACHE)
    unset(CMAKE_MAKE_PROGRAM)
  endif()

  find_program(_mic_ninja_found NAMES ninja-build ninja samu NAMES_PER_DIR NO_CACHE)
  if(_mic_ninja_found)
    return()
  endif()
  if(NOT MIC_FETCH_NINJA)
    _mic_ninja_missing("MIC_FETCH_NINJA=OFF forbids downloading it")
  endif()

  # The machine's processor, not this cmake's: Visual Studio's cmake.exe is a
  # 32-bit program, and Windows tells such a program "x86".
  if(CMAKE_HOST_WIN32)
    set(host windows)
    set(processor "$ENV{PROCESSOR_ARCHITEW6432}")
    if(processor STREQUAL "")
      set(processor "$ENV{PROCESSOR_ARCHITECTURE}")
    endif()
  elseif(CMAKE_HOST_UNIX AND NOT CMAKE_HOST_APPLE)
    set(host linux)
    cmake_host_system_information(RESULT processor QUERY OS_PLATFORM)
  else()
    _mic_ninja_missing("no Ninja binary is pinned for this system")
  endif()
  if(NOT processor MATCHES "^(x86_64|AMD64|amd64)$")
    _mic_ninja_missing("no Ninja binary is pinned for a ${processor} machine")
  endif()
  list(GET _mic_ninja_${host} 0 file_name)
  list(GET _mic_ninja_${host} 1 expected)
  list(GET _mic_ninja_${host} 2 program)

  # A finished unpack is marked by a stamp holding the archive's hash, as
  # LibTorch's is.
  set(root "${deps}/ninja-${MIC_NINJA_VERSION}-${host}-x64")
  set(stamp "${root}/.mic-sha256")
  set(unpacked "")
  if(EXISTS "${stamp}")
    file(READ "${stamp}" unpacked)
  endif()
  if(NOT unpacked STREQUAL expected OR NOT EXISTS "${root}/${program}")
    set(archive "${deps}/downloads/ninja-${MIC_NINJA_VERSION}-${file_name}")
    _mic_download("Ninja ${MIC_NINJA_VERSION}"
      "https://github.com/ninja-build/ninja/releases/download/v${MIC_NINJA_VERSION}/${file_name}"
      "${archive}" "${expected}" "under 1 MB")
    file(REMOVE_RECURSE "${root}" "${root}.partial")
    file(ARCHIVE_EXTRACT INPUT "${archive}" DESTINATION "${root}.partial")
    if(NOT EXISTS "${root}.partial/${program}")
      message(FATAL_ERROR "mic: ${archive} holds no ${program}.")
    endif()
    # A zip keeps no permissions for CMake to restore.
    file(CHMOD "${root}.partial/${program}" PERMISSIONS
         OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
    file(RENAME "${root}.partial" "${root}" RESULT renamed)
    if(NOT renamed STREQUAL "0")
      message(FATAL_ERROR "mic: could not move ${root}.partial into place: ${renamed}.")
    endif()
    file(WRITE "${stamp}" "${expected}")
    if(NOT MIC_KEEP_ARCHIVES)
      file(REMOVE "${archive}")
    endif()
  endif()

  message(STATUS "mic: no Ninja on PATH; using ${MIC_NINJA_VERSION} at ${root}/${program}")
  set(CMAKE_MAKE_PROGRAM "${root}/${program}" CACHE FILEPATH
      "Ninja ${MIC_NINJA_VERSION}, fetched by mic (cmake/MicNinja.cmake)" FORCE)
  _mic_ninja_on_path("${root}")
endfunction()

# First on PATH for what this configure step starts (vcpkg). The build itself
# calls CMAKE_MAKE_PROGRAM by its full path.
function(_mic_ninja_on_path dir)
  if(CMAKE_HOST_WIN32)
    file(TO_NATIVE_PATH "${dir}" native)
    set(ENV{PATH} "${native};$ENV{PATH}")
  else()
    set(ENV{PATH} "${dir}:$ENV{PATH}")
  endif()
endfunction()
