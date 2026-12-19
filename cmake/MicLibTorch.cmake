# LibTorch for the mic build.
#
# mic_provide_libtorch() sets MIC_TORCH_DIR, the prefix to hand to
# find_package(Torch). It comes from one of two places:
#
#   MIC_TORCH_ROOT     An existing LibTorch: any directory holding
#                      share/cmake/Torch (an unpacked archive, or the torch
#                      folder of a pip install). Nothing is downloaded.
#
#   MIC_TORCH_VARIANT  Otherwise the official prebuilt archive for
#                      MIC_TORCH_VERSION is downloaded from download.pytorch.org,
#                      checked against the SHA-256 pinned below and unpacked
#                      under MIC_DEPS_DIR. "cu132" is the CUDA 13.2 build,
#                      "cpu" the CPU-only one. This happens once per machine.
#
#   MIC_DEPS_DIR       Where fetched dependencies live. Defaults to a per-user
#                      cache so that deleting a build directory does not cost
#                      a multi-gigabyte download again:
#                        Windows  %LOCALAPPDATA%/mic-deps
#                        Linux    $XDG_CACHE_HOME/mic-deps or ~/.cache/mic-deps
#                      The environment variable MIC_DEPS_DIR overrides the
#                      default too.
include_guard(GLOBAL)

set(MIC_TORCH_VERSION "2.15.0")

set(MIC_TORCH_ROOT "" CACHE PATH
    "Use this LibTorch (the directory holding share/cmake/Torch) instead of downloading one")
set(MIC_TORCH_VARIANT "cu132" CACHE STRING
    "Official LibTorch build to download when MIC_TORCH_ROOT is empty: cu132 or cpu")
set_property(CACHE MIC_TORCH_VARIANT PROPERTY STRINGS cu132 cpu)
set(MIC_DEPS_DIR "" CACHE PATH
    "Where downloaded dependencies are unpacked (empty: a per-user cache directory)")
option(MIC_KEEP_ARCHIVES "Keep downloaded archives after unpacking them" OFF)

# <system>_<variant>: archive name on download.pytorch.org/libtorch/<variant>/,
# its SHA-256, and its size for the progress message. PyTorch publishes no
# checksums for these archives; the hashes below were computed from the files
# as downloaded on 2026-12-18.
set(_mic_torch_Windows_cu132
    "libtorch-win-shared-with-deps-${MIC_TORCH_VERSION}+cu132.zip"
    "06c8bd772e381aefeceee173dcf28033aae21848aa40993842505645f6c06820"
    "4.2 GB")
set(_mic_torch_Linux_cu132
    "libtorch-shared-with-deps-${MIC_TORCH_VERSION}+cu132.zip"
    "37935f5f267e4dcc8ea388a5cb13d63e3fb8365357e5d8bf22a68d747e0ee50d"
    "2.0 GB")
set(_mic_torch_Windows_cpu
    "libtorch-win-shared-with-deps-${MIC_TORCH_VERSION}+cpu.zip"
    "390bdedd984c71c6b8120a99f7179269f8c17c4d53a3b00c76c73915eba5412f"
    "204 MB")
set(_mic_torch_Linux_cpu
    "libtorch-shared-with-deps-${MIC_TORCH_VERSION}+cpu.zip"
    "f26d7550019005bac238fec4ae316b220b006cfcca29b40d7313c50f26875f60"
    "129 MB")

# The Linux CUDA archive is incomplete: it ships cuDNN's loader, libcudnn.so.9,
# but none of the libraries that loader opens at run time (libcudnn_graph,
# _ops, _cnn, ...). Without them the first convolution aborts with "Cannot load
# symbol cudnnGetVersion". The Windows archive has them all. So on Linux the
# missing libraries are added from NVIDIA's own cuDNN redistributable, at the
# exact version the loader asks for. URL, SHA-256 (as published in NVIDIA's
# redistrib_9.26.0.json), size, version.
set(_mic_cudnn_Linux_cu132
    "https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/linux-x86_64/cudnn-linux-x86_64-9.26.0.51_cuda13-archive.tar.xz"
    "e62c9b4af62ea130765ea5b13244c05c9452edf1690072373d193d19766d9850"
    "910 MB"
    "9.26.0")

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
      "update the hash in cmake/MicLibTorch.cmake after checking it.")
  endif()
endfunction()

# Copies cuDNN's run-time libraries from NVIDIA's redistributable into
# `lib_dir`, beside the loader that looks for them there.
function(_mic_add_cudnn deps scratch lib_dir url expected size version)
  get_filename_component(name "${url}" NAME)
  set(archive "${deps}/downloads/${name}")
  _mic_download("cuDNN ${version} for LibTorch" "${url}" "${archive}" "${expected}" "${size}")
  message(STATUS "mic: adding cuDNN ${version} to LibTorch")
  file(REMOVE_RECURSE "${scratch}")
  file(ARCHIVE_EXTRACT INPUT "${archive}" DESTINATION "${scratch}"
       PATTERNS "*/lib/libcudnn_*.so.*" "*/LICENSE")
  # The archive holds each library once plus .so and .so.9 symlinks to it; the
  # loader asks for the fully versioned name first, so the real files suffice.
  file(GLOB candidates "${scratch}/*/lib/libcudnn_*.so.${version}")
  set(added 0)
  foreach(lib IN LISTS candidates)
    if(NOT IS_SYMLINK "${lib}")
      file(COPY "${lib}" DESTINATION "${lib_dir}")
      math(EXPR added "${added} + 1")
    endif()
  endforeach()
  if(added EQUAL 0)
    message(FATAL_ERROR
      "mic: ${archive} holds no lib/libcudnn_*.so.${version} files.")
  endif()
  file(GLOB license "${scratch}/*/LICENSE")
  if(license)
    list(GET license 0 license)
    file(COPY_FILE "${license}" "${lib_dir}/../cudnn-LICENSE.txt")
  endif()
  file(REMOVE_RECURSE "${scratch}")
  if(NOT MIC_KEEP_ARCHIVES)
    file(REMOVE "${archive}")
  endif()
endfunction()

# Downloads (if needed), verifies and unpacks the archive; returns the LibTorch
# prefix. A completed unpack is marked by a stamp file holding the archive
# hashes, so an interrupted run is redone and a finished one costs nothing.
function(_mic_fetch_libtorch out)
  if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    message(FATAL_ERROR
      "mic: no prebuilt LibTorch is pinned for ${CMAKE_SYSTEM_PROCESSOR}. "
      "Set MIC_TORCH_ROOT to a LibTorch built for this machine.")
  endif()
  set(key "_mic_torch_${CMAKE_SYSTEM_NAME}_${MIC_TORCH_VARIANT}")
  if(NOT DEFINED ${key})
    message(FATAL_ERROR
      "mic: no prebuilt LibTorch is pinned for ${CMAKE_SYSTEM_NAME} / "
      "MIC_TORCH_VARIANT=${MIC_TORCH_VARIANT} (variants: cu132, cpu). "
      "Set MIC_TORCH_ROOT to use a LibTorch of your own.")
  endif()
  list(GET ${key} 0 file_name)
  list(GET ${key} 1 expected)
  list(GET ${key} 2 size)
  set(stamp_value "${expected}")
  set(cudnn_key "_mic_cudnn_${CMAKE_SYSTEM_NAME}_${MIC_TORCH_VARIANT}")
  if(DEFINED ${cudnn_key})
    list(GET ${cudnn_key} 0 cudnn_url)
    list(GET ${cudnn_key} 1 cudnn_expected)
    list(GET ${cudnn_key} 2 cudnn_size)
    list(GET ${cudnn_key} 3 cudnn_version)
    string(APPEND stamp_value "+cudnn-${cudnn_expected}")
  endif()

  _mic_deps_dir(deps)
  string(TOLOWER "${CMAKE_SYSTEM_NAME}" system)
  set(root "${deps}/libtorch-${MIC_TORCH_VERSION}-${MIC_TORCH_VARIANT}-${system}-x64")
  set(stamp "${root}/.mic-sha256")
  if(EXISTS "${stamp}")
    file(READ "${stamp}" unpacked)
    if(unpacked STREQUAL stamp_value AND
       EXISTS "${root}/libtorch/share/cmake/Torch/TorchConfig.cmake")
      set(${out} "${root}/libtorch" PARENT_SCOPE)
      return()
    endif()
  endif()

  set(archive "${deps}/downloads/${file_name}")
  string(REPLACE "+" "%2B" url_name "${file_name}")
  set(url "https://download.pytorch.org/libtorch/${MIC_TORCH_VARIANT}/${url_name}")
  _mic_download("LibTorch ${MIC_TORCH_VERSION} ${MIC_TORCH_VARIANT}"
                "${url}" "${archive}" "${expected}" "${size}")

  message(STATUS "mic: unpacking LibTorch into ${root}")
  file(REMOVE_RECURSE "${root}" "${root}.partial")
  file(ARCHIVE_EXTRACT INPUT "${archive}" DESTINATION "${root}.partial")
  if(NOT EXISTS "${root}.partial/libtorch/share/cmake/Torch/TorchConfig.cmake")
    message(FATAL_ERROR
      "mic: ${archive} did not unpack to a libtorch/ folder with a CMake package.")
  endif()
  if(DEFINED ${cudnn_key})
    _mic_add_cudnn("${deps}" "${root}.cudnn" "${root}.partial/libtorch/lib"
                   "${cudnn_url}" "${cudnn_expected}" "${cudnn_size}" "${cudnn_version}")
  endif()
  file(RENAME "${root}.partial" "${root}" RESULT renamed)
  if(NOT renamed STREQUAL "0")
    message(FATAL_ERROR
      "mic: could not move ${root}.partial into place: ${renamed}. "
      "Close anything holding files there and configure again.")
  endif()
  file(WRITE "${stamp}" "${stamp_value}")
  if(NOT MIC_KEEP_ARCHIVES)
    file(REMOVE "${archive}")
  endif()
  set(${out} "${root}/libtorch" PARENT_SCOPE)
endfunction()

function(mic_provide_libtorch)
  if(MIC_TORCH_ROOT)
    file(TO_CMAKE_PATH "${MIC_TORCH_ROOT}" dir)
    if(NOT EXISTS "${dir}/share/cmake/Torch/TorchConfig.cmake")
      message(FATAL_ERROR
        "mic: MIC_TORCH_ROOT=${MIC_TORCH_ROOT} holds no "
        "share/cmake/Torch/TorchConfig.cmake.")
    endif()
    message(STATUS "mic: LibTorch from MIC_TORCH_ROOT")
  else()
    if(MIC_TORCH_VARIANT MATCHES "^cu")
      # LibTorch's CMake package for a CUDA build insists on a CUDA toolkit.
      # Say so here, in plain words, before it fails deep inside that package.
      include(CheckLanguage)
      check_language(CUDA)
      if(NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR
          "mic: MIC_TORCH_VARIANT=${MIC_TORCH_VARIANT} needs the NVIDIA CUDA toolkit "
          "(nvcc) to configure, and CMake found none. Install the toolkit, or "
          "configure with -DMIC_TORCH_VARIANT=cpu for a CPU-only build.")
      endif()
    endif()
    _mic_fetch_libtorch(dir)
    message(STATUS "mic: LibTorch ${MIC_TORCH_VERSION} ${MIC_TORCH_VARIANT} (official prebuilt)")
  endif()

  # find_package(Torch) caches a dozen library paths. Pointing an existing
  # build directory at a different LibTorch would leave half of them stale.
  if(DEFINED CACHE{MIC_TORCH_DIR_USED} AND NOT "$CACHE{MIC_TORCH_DIR_USED}" STREQUAL "${dir}")
    message(FATAL_ERROR
      "mic: this build directory was configured with the LibTorch at\n"
      "  $CACHE{MIC_TORCH_DIR_USED}\n"
      "and is now asked to use\n  ${dir}\n"
      "Configure again with --fresh, or use another build directory.")
  endif()
  set(MIC_TORCH_DIR_USED "${dir}" CACHE INTERNAL "LibTorch prefix this build directory uses")
  set(MIC_TORCH_DIR "${dir}" PARENT_SCOPE)
endfunction()
