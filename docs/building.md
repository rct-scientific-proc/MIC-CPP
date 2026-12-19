# Building

`mic` is built with CMake presets: LibTorch is downloaded by CMake, everything
else comes from vcpkg. Each preset has a `-cpu` twin that needs no CUDA.

## Dependencies

| | Where it comes from |
|---|---|
| LibTorch 2.15.0 | The official prebuilt archive from download.pytorch.org, downloaded by CMake on the first configure |
| HDF5 (C library only), CLI11, nlohmann-json | vcpkg, versions pinned in `vcpkg.json` |
| libtiff, libjpeg-turbo, stb_image (reading whole images for `mic infer` and the cascade) | vcpkg, the same way |

The LibTorch download is checked against a SHA-256 pinned in
`cmake/MicLibTorch.cmake` and unpacked into a per-user cache, so it happens once
per machine, not once per build directory:

| | Cache | CUDA 13.2 build | CPU build |
|---|---|---|---|
| Windows | `%LOCALAPPDATA%\mic-deps` | 4.2 GB download | 204 MB download |
| Linux | `~/.cache/mic-deps` | 2.9 GB download (LibTorch 2.0 GB + cuDNN 0.9 GB) | 129 MB download |

The Linux CUDA archive from PyTorch is incomplete: it carries cuDNN's loader
but not the libraries the loader opens, and training aborts with `Cannot load
symbol cudnnGetVersion`. The build therefore adds cuDNN 9.26.0 from NVIDIA's
own redistributable, checked against the SHA-256 NVIDIA publishes. The Windows
archive needs nothing added.

- `-DMIC_TORCH_VARIANT=cpu` (or a `*-cpu` preset) picks the CPU-only build.
- `-DMIC_TORCH_ROOT=<dir>` uses a LibTorch you already have and downloads
  nothing: an archive you unpacked yourself, or the `torch` folder of a pip
  install (`.venv/Lib/site-packages/torch`).
- `-DMIC_DEPS_DIR=<dir>` (or the environment variable) moves the cache.

A CUDA build of LibTorch needs the **CUDA toolkit** installed to configure:
its CMake package looks for `nvcc` and wants 12.6 or newer. At run time only
the NVIDIA driver is needed; the CUDA and cuDNN libraries sit in the cache
beside LibTorch.

PyTorch publishes no Windows debug archive for 2.15.0, and a Debug build
cannot link the release one. Use `RelWithDebInfo` for debugging.

## Windows

You need Visual Studio with the C++ workload (the Build Tools are enough),
which brings CMake and Ninja, and vcpkg with `VCPKG_ROOT` pointing at it.

From an "x64 Native Tools Command Prompt" (or after running `vcvars64.bat`):

```bat
set VCPKG_ROOT=C:\vcpkg
cmake --preset windows-release
cmake --build build/windows-release
```

The first configure downloads LibTorch and builds HDF5 and the image libraries
from source (a few minutes); all of it is cached after that.

If `cmake --preset` answers `Could not use disabled preset`, the `cmake` on
`PATH` is an MSYS2 or Cygwin one. Use the CMake that came with Visual Studio or
from cmake.org.

LibTorch's DLLs are several gigabytes, so the build does not copy them next to
the executable. Run through the launcher the build writes, which puts them on
`PATH`:

```bat
build\windows-release\mic.cmd info
build\windows-release\mic.cmd bench --arch resnet50 --size 224 --batch 64
build\windows-release\mic.cmd bench --task prototypes --steps 200
build\windows-release\mic.cmd h5info path\to\data.h5
```

## Linux (RHEL 8 and compatible)

RHEL 8's glibc 2.28 is the oldest the LibTorch archives run on. Its default
gcc 8 cannot build C++20, so the build uses the gcc 13 toolset; the result
still runs against the stock system libraries.

```sh
sudo dnf config-manager --set-enabled powertools        # ninja-build lives there
sudo dnf install gcc-toolset-13 git curl zip unzip tar cmake ninja-build make \
                 pkgconf-pkg-config perl nasm           # nasm: libjpeg-turbo's SIMD code
git clone https://github.com/microsoft/vcpkg ~/vcpkg && ~/vcpkg/bootstrap-vcpkg.sh
```

For the CUDA build, add the toolkit from NVIDIA's repository:

```sh
sudo dnf config-manager --add-repo \
    https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo
sudo dnf install cuda-toolkit-13-2
```

Then:

```sh
export VCPKG_ROOT=~/vcpkg
source /opt/rh/gcc-toolset-13/enable
export PATH=/usr/local/cuda/bin:$PATH                   # CUDA build only
cmake --preset linux-release                     # or linux-release-cpu
cmake --build build/linux-release
build/linux-release/mic info
```

The executable's RPATH points at the cached LibTorch, so it runs straight from
the build directory.

## Checking the build

| Command | What it does |
|---|---|
| `mic info` | LibTorch, CUDA, cuDNN and HDF5 versions the build is running on |
| `mic bench` | Times synthetic training steps: ResNet-18/34/50, mixed precision, fused AdamW, optional channels_last |

`ctest --test-dir build/<preset>` runs the tests ([tests.md](tests.md)).

## A folder that runs on its own

```sh
cmake --install build/<preset> --prefix <folder>
```

| | Layout | Size (CUDA build) |
|---|---|---|
| Windows | `<folder>\bin\mic.exe` with every DLL beside it | 2.8 GB |
| Linux | `<folder>/bin/mic` and `<folder>/lib/*.so` | 3.6 GB (436 MB for the CPU build) |

The folder can be moved or copied to another machine. It needs an NVIDIA
driver there for the CUDA build, and nothing else: no CUDA toolkit, no Python.
LibTorch is distributed as shared libraries only, so a single-file executable
is not possible.

## Tested with

| | Windows | Linux |
|---|---|---|
| System | Windows 11 | AlmaLinux 8.10 under WSL 2 (glibc 2.28) |
| Compiler | Visual Studio 18 Build Tools, MSVC 14.51 | gcc-toolset-13 (GCC 13.3) |
| CMake | 4.3 | 3.26 |
| CUDA toolkit | 13.5 | 13.2 |
| LibTorch | 2.15.0 cu132 and cpu | 2.15.0 cu132 and cpu |
