# Libraries taken from the system instead of from vcpkg, on Linux.
#
# vcpkg builds every library of vcpkg.json from source that it downloads. For
# the two compression libraries that is more than a machine needs where the
# distribution's development package is installed, and it is one more
# download that can fail: zstd's source comes from github.com/facebook/zstd,
# an address some networks refuse.
#
# mic_use_system_libraries(), called before project(), looks for each library
# of the table below, and hands vcpkg an overlay port for every one it finds:
# a port that downloads and builds nothing, and points find_package at the
# system's files. vcpkg then builds the libraries that need it (HDF5, libtiff,
# libspng) against the system's copy. This is what vcpkg itself recommends in
# place of its retired VCPKG_PREFER_SYSTEM_LIBS.
#
# A library is taken from the system only when
#   - pkg-config knows it with PKG_CONFIG_PATH left out: the distribution's
#     package, not one from an environment that happens to be active;
#   - its header and its shared library are in the system's own directories
#     (/usr/include, /usr/lib64, /usr/lib/<arch>-linux-gnu, ...), where the
#     compiler and the loader find them with no help; and
#   - it is no older than the version mic is tested with.
# Each library is reported in the configure output: where it comes from and,
# when that is vcpkg, which package would have supplied it.
#
#   MIC_SYSTEM_LIBS    AUTO (the default): the libraries the system has, as
#                      above; the others from vcpkg.
#                      ON:   as AUTO, but a library the system lacks stops the
#                            configure step, naming the package to install.
#                      OFF:  everything from vcpkg, as on Windows.
#
# With a library from the system, the executable loads libz.so.1 or
# libzstd.so.1 at run time, where vcpkg's copy would have been linked into it.
#
# The other libraries (HDF5, libtiff, libjpeg-turbo, nlohmann-json, CLI11,
# stb) always come from vcpkg: mic needs newer versions of them than
# distributions such as RHEL 8 and 9 ship.
include_guard(GLOBAL)

set(MIC_SYSTEM_LIBS "AUTO" CACHE STRING
    "Linux: take zlib and zstd from the system instead of vcpkg: AUTO (those it has), ON (required) or OFF")
set_property(CACHE MIC_SYSTEM_LIBS PROPERTY STRINGS AUTO ON OFF)

# <vcpkg port>: its pkg-config module, header and shared library; the oldest
# version accepted (RHEL 8's, the oldest mic is tested with); and the package
# that brings it on RHEL and Fedora, and on Debian and Ubuntu.
set(_mic_system_libs zlib zstd)
set(_mic_system_zlib zlib    zlib.h libz.so    1.2.11 zlib-devel    zlib1g-dev)
set(_mic_system_zstd libzstd zstd.h libzstd.so 1.4.4  libzstd-devel libzstd-dev)

# What the overlay port of each library installs: the file that makes
# find_package give the system's copy, in vcpkg's ports and in mic alike.
# @version@, @include@, @libdir@ and @library@ are filled in below.
#
# zlib: everything finds it with CMake's FindZLIB, which vcpkg lets a port
# steer with a wrapper (its own zlib port does the same for its copy).
set(_mic_system_zlib_file "share/zlib/vcpkg-cmake-wrapper.cmake")
set(_mic_system_zlib_text [==[
# The system's zlib @version@, for mic (cmake/MicSystemLibs.cmake).
find_path(ZLIB_INCLUDE_DIR NAMES zlib.h PATHS "@include@" NO_DEFAULT_PATH)
find_library(ZLIB_LIBRARY_RELEASE NAMES z PATHS "@libdir@" NO_DEFAULT_PATH)
_find_package(${ARGS})
]==])
# zstd: libtiff looks for zstd's own CMake package and its targets, which
# distributions do not all install; this stands in for it.
set(_mic_system_zstd_file "share/zstd/zstdConfig.cmake")
set(_mic_system_zstd_text [==[
# The system's zstd @version@, for mic (cmake/MicSystemLibs.cmake).
if(NOT TARGET zstd::libzstd_shared)
  add_library(zstd::libzstd_shared SHARED IMPORTED)
  set_target_properties(zstd::libzstd_shared PROPERTIES
    IMPORTED_CONFIGURATIONS RELEASE
    IMPORTED_LOCATION_RELEASE "@library@")
  if(NOT "@include@" STREQUAL "/usr/include")
    set_target_properties(zstd::libzstd_shared PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "@include@")
  endif()
endif()
if(NOT TARGET zstd::libzstd)
  add_library(zstd::libzstd INTERFACE IMPORTED)
  set_target_properties(zstd::libzstd PROPERTIES
    INTERFACE_LINK_LIBRARIES zstd::libzstd_shared)
endif()
set(zstd_VERSION "@version@")
]==])

# Asks pkg-config for the system's copy of a library. Sets <port>_version,
# <port>_include, <port>_libdir and <port>_library in the caller when it is
# usable, and <port>_why (what is missing) when it is not.
#
# The library is looked for beside the .pc file before the directory the .pc
# file names: RHEL 8's libzstd.pc sits in /usr/lib64/pkgconfig and says
# libdir=/usr/lib, where a 32-bit libzstd.so would be. What is found has to
# be a library for this processor.
function(_mic_system_probe port pkg_config processor)
  list(GET _mic_system_${port} 0 module)
  list(GET _mic_system_${port} 1 header)
  list(GET _mic_system_${port} 2 file_name)
  list(GET _mic_system_${port} 3 oldest)
  set(${port}_why "" PARENT_SCOPE)
  if(NOT pkg_config)
    set(${port}_why "there is no pkg-config to ask" PARENT_SCOPE)
    return()
  endif()
  foreach(asked IN ITEMS "version;--modversion" "include;--variable=includedir"
                         "libdir;--variable=libdir" "pcdir;--variable=pcfiledir")
    list(GET asked 0 name)
    list(GET asked 1 query)
    execute_process(
      COMMAND "${CMAKE_COMMAND}" -E env --unset=PKG_CONFIG_PATH --unset=PKG_CONFIG_LIBDIR
              --unset=PKG_CONFIG_SYSROOT_DIR "${pkg_config}" ${query} ${module}
      RESULT_VARIABLE code OUTPUT_VARIABLE answer ERROR_QUIET
      OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT code EQUAL 0 OR (answer STREQUAL "" AND NOT name STREQUAL "pcdir"))
      set(${port}_why "pkg-config knows no ${module}" PARENT_SCOPE)
      return()
    endif()
    set(${name} "${answer}")
  endforeach()
  string(REGEX MATCH "^[0-9]+(\\.[0-9]+)*" numbers "${version}")  # 1.3.1.zlib-ng

  set(system_libdir "^(/usr)?/lib(64)?(/[^/]+-linux-gnu[^/]*)?$")
  set(library "")
  set(seen "")
  if(pcdir MATCHES "/pkgconfig$")
    get_filename_component(beside "${pcdir}" DIRECTORY)
  else()
    set(beside "")
  endif()
  foreach(dir IN ITEMS "${beside}" "${libdir}")
    if(dir MATCHES "${system_libdir}" AND NOT dir IN_LIST seen)
      list(APPEND seen "${dir}")
      if(library STREQUAL "" AND EXISTS "${dir}/${file_name}")
        set(libdir "${dir}")
        set(library "${dir}/${file_name}")
      endif()
    endif()
  endforeach()

  if(NOT include MATCHES "^/usr/include(/[^/]+-linux-gnu[^/]*)?$" OR NOT seen)
    set(${port}_why "pkg-config finds ${module} outside the system's directories, in ${libdir}"
        PARENT_SCOPE)
  elseif(NOT EXISTS "${include}/${header}")
    set(${port}_why "${include}/${header} is missing" PARENT_SCOPE)
  elseif(library STREQUAL "")
    list(JOIN seen " and " seen)
    set(${port}_why "there is no ${file_name} in ${seen}" PARENT_SCOPE)
  elseif(numbers STREQUAL "" OR numbers VERSION_LESS oldest)
    set(${port}_why "the system's is ${version}, older than ${oldest}" PARENT_SCOPE)
  else()
    # An ELF file's class (64-bit: 02) and machine (x86-64: 3e, AArch64: b7).
    file(READ "${library}" class OFFSET 0 LIMIT 5 HEX)
    file(READ "${library}" machine OFFSET 18 LIMIT 2 HEX)
    if(processor STREQUAL "x86_64")
      set(ours "3e00")
    else()
      set(ours "b700")
    endif()
    if(NOT class STREQUAL "7f454c4602" OR NOT machine STREQUAL ours)
      set(${port}_why "${library} is not a library for ${processor}" PARENT_SCOPE)
      return()
    endif()
    set(${port}_version "${version}" PARENT_SCOPE)
    set(${port}_include "${include}" PARENT_SCOPE)
    set(${port}_libdir "${libdir}" PARENT_SCOPE)
    set(${port}_library "${library}" PARENT_SCOPE)
  endif()
endfunction()

# vcpkg rebuilds what depends on a port whose files change, so a file is
# written only when its text does.
function(_mic_system_write path text)
  set(now "")
  if(EXISTS "${path}")
    file(READ "${path}" now)
  endif()
  if(NOT now STREQUAL text)
    file(WRITE "${path}" "${text}")
  endif()
endfunction()

function(mic_use_system_libraries)
  string(TOUPPER "${MIC_SYSTEM_LIBS}" mode)
  if(NOT mode MATCHES "^(AUTO|ON|OFF)$")
    message(FATAL_ERROR "mic: MIC_SYSTEM_LIBS=${MIC_SYSTEM_LIBS} is not AUTO, ON or OFF.")
  endif()

  # Only where vcpkg installs the dependencies, for this machine, on Linux.
  # Anywhere else nothing changes, and ON is not an error.
  set(applies FALSE)
  if(CMAKE_HOST_UNIX AND NOT CMAKE_HOST_APPLE AND CMAKE_TOOLCHAIN_FILE MATCHES "vcpkg\\.cmake$")
    cmake_host_system_information(RESULT system QUERY OS_NAME)
    cmake_host_system_information(RESULT processor QUERY OS_PLATFORM)
    if(system STREQUAL "Linux"
       AND ((processor STREQUAL "x86_64"
             AND (NOT VCPKG_TARGET_TRIPLET OR VCPKG_TARGET_TRIPLET MATCHES "^x64-linux"))
            OR (processor STREQUAL "aarch64"
                AND (NOT VCPKG_TARGET_TRIPLET OR VCPKG_TARGET_TRIPLET MATCHES "^arm64-linux"))))
      set(applies TRUE)
    endif()
  endif()

  set(root "${CMAKE_BINARY_DIR}/mic-system-ports")
  set(used "")
  set(missing "")
  if(applies AND NOT mode STREQUAL "OFF")
    find_program(_mic_pkg_config NAMES pkg-config pkgconf NO_CACHE)
    foreach(port IN LISTS _mic_system_libs)
      list(GET _mic_system_${port} 4 rpm)
      list(GET _mic_system_${port} 5 deb)
      _mic_system_probe(${port} "${_mic_pkg_config}" "${processor}")
      if(${port}_why STREQUAL "")
        list(APPEND used ${port})
        set(version "${${port}_version}")
        set(include "${${port}_include}")
        set(libdir "${${port}_libdir}")
        set(library "${${port}_library}")
        string(CONFIGURE "${_mic_system_${port}_text}" text @ONLY)
        _mic_system_write("${root}/${port}/vcpkg.json"
"{
  \"name\": \"${port}\",
  \"version-string\": \"${version}\",
  \"description\": \"The system's ${port}, for mic: nothing is downloaded or built.\"
}
")
        _mic_system_write("${root}/${port}/portfile.cmake"
"# Written by mic (cmake/MicSystemLibs.cmake): ${library}, headers in ${include}.
set(VCPKG_POLICY_EMPTY_PACKAGE enabled)
file(WRITE \"\${CURRENT_PACKAGES_DIR}/${_mic_system_${port}_file}\" [====[${text}]====])
")
        message(STATUS "mic: ${port} ${version} from the system (${library})")
      else()
        file(REMOVE_RECURSE "${root}/${port}")
        string(APPEND missing
          "\n  ${port}: ${${port}_why}. Install ${rpm} (RHEL, Fedora) or ${deb} (Debian, Ubuntu).")
        message(STATUS "mic: ${port} from vcpkg, which downloads and builds it: ${${port}_why}. "
                       "For the system's, install ${rpm} (RHEL, Fedora) or ${deb} (Debian, Ubuntu).")
      endif()
    endforeach()
    if(mode STREQUAL "ON" AND NOT missing STREQUAL "")
      message(FATAL_ERROR
        "mic: MIC_SYSTEM_LIBS=ON, and the system does not have every library:${missing}\n"
        "With -DMIC_SYSTEM_LIBS=AUTO vcpkg downloads and builds the ones that are missing.")
    endif()
  endif()
  if(NOT used)
    file(REMOVE_RECURSE "${root}")
  endif()

  # vcpkg's toolchain reads this list in project() and keeps it in the cache;
  # ours is taken out of what the run before left there, then put back.
  set(overlays "${VCPKG_OVERLAY_PORTS}")
  list(REMOVE_ITEM overlays "${root}")
  if(used)
    list(APPEND overlays "${root}")
  endif()
  set(VCPKG_OVERLAY_PORTS "${overlays}" PARENT_SCOPE)

  # A build directory remembers where find_package found zlib. When that
  # changes hands between vcpkg and the system, it has to look again.
  if(DEFINED CACHE{ZLIB_INCLUDE_DIR} OR DEFINED CACHE{ZLIB_LIBRARY_RELEASE})
    if(NOT DEFINED CACHE{MIC_SYSTEM_LIBS_USED} OR NOT "${MIC_SYSTEM_LIBS_USED}" STREQUAL "${used}")
      foreach(name ZLIB_INCLUDE_DIR ZLIB_LIBRARY ZLIB_LIBRARY_RELEASE ZLIB_LIBRARY_DEBUG)
        unset(${name} CACHE)
      endforeach()
    endif()
  endif()
  set(MIC_SYSTEM_LIBS_USED "${used}" CACHE INTERNAL
      "The libraries the last configure step took from the system")
endfunction()
