cmake_minimum_required(VERSION 3.25)

# ---- Before project() -------------------------------------------------------
# project() is where CMake looks for the build program and where vcpkg's
# toolchain installs the dependencies, so both of these come first:
# a Ninja for a machine that has none (cmake/MicNinja.cmake), and, on Linux,
# the system's zlib and zstd in place of vcpkg's (cmake/MicSystemLibs.cmake).
include(cmake/MicNinja.cmake)
mic_provide_ninja()
include(cmake/MicSystemLibs.cmake)
mic_use_system_libraries()

project(mic VERSION 0.0.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---- LibTorch ---------------------------------------------------------------
# The official prebuilt archive, downloaded once and cached per user, unless
# MIC_TORCH_ROOT names a LibTorch to use instead. See cmake/MicLibTorch.cmake.
include(cmake/MicLibTorch.cmake)
mic_provide_libtorch()
# Only the LibTorch chosen above: never one that happens to be on the machine.
find_package(Torch REQUIRED CONFIG PATHS "${MIC_TORCH_DIR}" NO_DEFAULT_PATH)
message(STATUS "mic: LibTorch ${Torch_VERSION} at ${TORCH_INSTALL_PREFIX}")

# ---- vcpkg dependencies -----------------------------------------------------
find_package(hdf5 CONFIG REQUIRED)
find_package(CLI11 CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(TIFF REQUIRED)
find_package(libjpeg-turbo CONFIG REQUIRED)
find_package(Stb REQUIRED)
find_package(Threads REQUIRED)
# For the compressed chunks mic inflates itself, off the HDF5 lock. HDF5
# brings the same library in for its own gzip filter.
find_package(ZLIB REQUIRED)
if(TARGET libjpeg-turbo::turbojpeg)
  set(MIC_TURBOJPEG_TARGET libjpeg-turbo::turbojpeg)
else()
  set(MIC_TURBOJPEG_TARGET libjpeg-turbo::turbojpeg-static)
endif()

# The HDF5 C library only: the C++ wrapper library is deliberately not used.
if(TARGET hdf5::hdf5-shared)
  set(MIC_HDF5_TARGET hdf5::hdf5-shared)
elseif(TARGET hdf5::hdf5-static)
  set(MIC_HDF5_TARGET hdf5::hdf5-static)
elseif(TARGET hdf5::hdf5)
  set(MIC_HDF5_TARGET hdf5::hdf5)
else()
  message(FATAL_ERROR "mic: no HDF5 C library target found")
endif()
message(STATUS "mic: HDF5 C library target ${MIC_HDF5_TARGET}")

# ---- warnings ---------------------------------------------------------------
add_library(mic_warnings INTERFACE)
if(MSVC)
  target_compile_options(mic_warnings INTERFACE /W4 /permissive- /utf-8)
  target_compile_definitions(mic_warnings INTERFACE NOMINMAX _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(mic_warnings INTERFACE -Wall -Wextra -Wpedantic)
endif()

# ---- mic_h5: RAII over the HDF5 C API (no torch) ------------------------------
add_library(mic_h5 STATIC
  src/h5/h5.cpp
)
target_include_directories(mic_h5 PUBLIC src)
target_link_libraries(mic_h5 PUBLIC ${MIC_HDF5_TARGET} PRIVATE ZLIB::ZLIB mic_warnings)

# ---- mic_data: the dataset file and the batch loader (no torch) ---------------
# Its public headers are free of HDF5 too: images leave it as the bytes the
# file stores.
add_library(mic_data STATIC
  src/data/batch_loader.cpp
  src/data/positional_file.cpp
  src/data/rewrite.cpp
  src/data/snippet_file.cpp
)
target_include_directories(mic_data PUBLIC src)
target_link_libraries(mic_data PUBLIC Threads::Threads PRIVATE mic_h5 mic_warnings)

# ---- mic_ckpt: the checkpoint file - weights and JSON metadata (no torch) -------
# Its public header is free of HDF5 and of the JSON library.
add_library(mic_ckpt STATIC
  src/ckpt/checkpoint.cpp
)
target_include_directories(mic_ckpt PUBLIC src)
target_link_libraries(mic_ckpt PRIVATE mic_h5 nlohmann_json::nlohmann_json mic_warnings)

# ---- mic_metrics: threshold sweep, recall, specificity, ROC area (no torch) ----
add_library(mic_metrics STATIC
  src/metrics/metrics.cpp
)
target_include_directories(mic_metrics PUBLIC src)
target_link_libraries(mic_metrics PRIVATE mic_warnings)

# ---- mic_image: whole images off the disk - PNG, BMP, JPEG, TIFF (no torch) -----
# stb_image's implementation is third-party code: built on its own, without
# mic's warning flags.
add_library(mic_stb STATIC src/image/stb_image_impl.cpp)
target_include_directories(mic_stb SYSTEM PUBLIC "${Stb_INCLUDE_DIR}")
add_library(mic_image STATIC
  src/image/image.cpp
)
target_include_directories(mic_image PUBLIC src)
target_link_libraries(mic_image PUBLIC mic_data
                                PRIVATE mic_stb TIFF::TIFF ${MIC_TURBOJPEG_TARGET} mic_warnings)

# ---- mic_detect: window grids, detections, ground-truth scoring (no torch) ------
add_library(mic_detect STATIC
  src/detect/detect.cpp
)
target_include_directories(mic_detect PUBLIC src)
target_link_libraries(mic_detect PUBLIC mic_metrics
                                 PRIVATE nlohmann_json::nlohmann_json mic_warnings)

# ---- mic_engine: the only code that includes LibTorch headers ----------------
# Its public headers (engine/bench.h, engine/detector.h, engine/predict.h,
# engine/resize.h, engine/scorer.h, engine/torch_file.h, engine/trainer.h) are
# torch-free, so everything outside this library compiles without the LibTorch
# headers.
add_library(mic_engine STATIC
  src/engine/amp.cpp
  src/engine/augment.cpp
  src/engine/bench.cpp
  src/engine/detector.cpp
  src/engine/focal.cpp
  src/engine/optim.cpp
  src/engine/predict.cpp
  src/engine/preprocess.cpp
  src/engine/resize.cpp
  src/engine/resnet.cpp
  src/engine/scorer.cpp
  src/engine/state.cpp
  src/engine/torch_file.cpp
  src/engine/trainer.cpp
)
target_include_directories(mic_engine PUBLIC src)
if(MSVC)
  # Both fire inside LibTorch's own headers (templates instantiated at the end
  # of our translation units), where /external cannot silence them.
  target_compile_options(mic_engine PRIVATE /wd4267 /wd4702)
endif()
# TORCH_LIBRARIES, not just the torch target: it also carries the CUDA
# libraries (c10_cuda, ...) the build was made with.
target_link_libraries(mic_engine PUBLIC mic_ckpt mic_data
                                 PRIVATE ${TORCH_LIBRARIES} nlohmann_json::nlohmann_json
                                         mic_warnings)

# ---- mic_train: a training run - the draw, the schedule, the epochs (no torch) ----
add_library(mic_train STATIC
  src/train/controller.cpp
  src/train/options.cpp
  src/train/run.cpp
  src/train/sampler.cpp
  src/train/schedule.cpp
  src/train/search.cpp
)
target_include_directories(mic_train PUBLIC src)
target_link_libraries(mic_train PUBLIC mic_engine mic_metrics mic_ckpt mic_data
                                PRIVATE nlohmann_json::nlohmann_json mic_warnings)

# ---- mic_cascade: the detection cascade - projects, chips, heat maps (no torch) ----
add_library(mic_cascade STATIC
  src/cascade/detect.cpp
  src/cascade/detector_file.cpp
  src/cascade/ground.cpp
  src/cascade/heatmap.cpp
  src/cascade/match.cpp
  src/cascade/mine.cpp
  src/cascade/project.cpp
  src/cascade/raster.cpp
  src/cascade/train.cpp
)
target_include_directories(mic_cascade PUBLIC src)
target_link_libraries(mic_cascade PUBLIC mic_engine mic_image mic_ckpt mic_data
                                  PRIVATE mic_train mic_metrics mic_h5 nlohmann_json::nlohmann_json
                                          mic_warnings)

# ---- mic_cli: the command line and its subcommands ------------------------------
# A library so the tests can run the whole command line in-process.
add_library(mic_cli STATIC
  src/apps/mic/cli.cpp
  src/apps/mic/cmd_cascade.cpp
  src/apps/mic/cmd_ckptinfo.cpp
  src/apps/mic/cmd_evaluate.cpp
  src/apps/mic/cmd_infer.cpp
  src/apps/mic/cmd_info.cpp
  src/apps/mic/cmd_optimize.cpp
  src/apps/mic/cmd_readbench.cpp
  src/apps/mic/cmd_train.cpp
  src/apps/mic/cmd_validate.cpp
  src/apps/mic/shared.cpp
)
target_include_directories(mic_cli PUBLIC src)
target_compile_definitions(mic_cli PRIVATE MIC_VERSION="${PROJECT_VERSION}")
target_link_libraries(mic_cli PRIVATE mic_cascade mic_train mic_engine mic_ckpt mic_metrics mic_detect
                                      mic_image mic_data mic_h5
                                      CLI11::CLI11 nlohmann_json::nlohmann_json mic_warnings)

# ---- mic: the executable --------------------------------------------------------
add_executable(mic src/apps/mic/main.cpp)
target_link_libraries(mic PRIVATE mic_cli CLI11::CLI11 mic_warnings)

# ---- tests --------------------------------------------------------------------
#   ctest --test-dir <build dir>
# The first test, make_fixtures, runs mic_make_fixtures: it writes every file
# the other tests read, and what each must find there, into the fixture
# directory (once per build of the program; later runs find them written).
# Everything is C++: nothing here runs Python.
option(MIC_BUILD_TESTS "Build mic's tests" ON)
if(MIC_BUILD_TESTS)
  enable_testing()
  set(MIC_TEST_FIXTURES "${CMAKE_BINARY_DIR}/test-fixtures" CACHE PATH
      "Directory mic_make_fixtures writes the test files into")

  # tests/kit: writing the test files, and the plain-code answers the tests
  # are checked against. It shares no code with mic but the HDF5 handles.
  add_library(mic_kit STATIC
    tests/kit/cascade_cases.cpp
    tests/kit/cascade_fixtures.cpp
    tests/kit/cascade_projects.cpp
    tests/kit/datasets.cpp
    tests/kit/detect_cases.cpp
    tests/kit/h5w.cpp
    tests/kit/image_files.cpp
    tests/kit/kit.cpp
    tests/kit/lzf.cpp
    tests/kit/metric_cases.cpp
    tests/kit/model_data.cpp
    tests/kit/net_file.cpp
    tests/kit/oracle_cascade.cpp
    tests/kit/oracle_detect.cpp
    tests/kit/oracle_image.cpp
    tests/kit/oracle_metrics.cpp
    tests/kit/oracle_resize.cpp
    tests/kit/preprocess_cases.cpp
    tests/kit/scene_files.cpp
    tests/kit/snippets.cpp
  )
  target_include_directories(mic_kit PUBLIC src tests)
  target_link_libraries(mic_kit PUBLIC mic_h5 nlohmann_json::nlohmann_json
                                PRIVATE mic_warnings)
  # Image files: TIFF through libtiff, JPEG through TurboJPEG, 8-bit PNG and
  # BMP through stb_image_write (third-party code: its header is a system
  # one, so mic's warning flags pass over it), the other PNGs on zlib.
  target_include_directories(mic_kit SYSTEM PRIVATE "${Stb_INCLUDE_DIR}")
  target_link_libraries(mic_kit PRIVATE TIFF::TIFF ${MIC_TURBOJPEG_TARGET} ZLIB::ZLIB)

  # The part of the kit that runs mic: the model cases are trained by `mic
  # train` itself, and LibTorch writes a .pth the way torch.save does.
  add_library(mic_kit_models STATIC tests/kit/model_cases.cpp)
  if(MSVC)
    # As for mic_engine; the pickle header also instantiates one of LibTorch's
    # templates that narrows (torch/csrc/dynamo/compiled_autograd.h).
    target_compile_options(mic_kit_models PRIVATE /wd4244 /wd4267 /wd4702)
  endif()
  target_compile_definitions(mic_kit_models PRIVATE
                             MIC_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
  target_link_libraries(mic_kit_models PUBLIC mic_kit
                                       PRIVATE mic_cli ${TORCH_LIBRARIES} mic_warnings)

  add_executable(mic_make_fixtures tests/make_fixtures.cpp)
  target_link_libraries(mic_make_fixtures PRIVATE mic_kit mic_kit_models mic_warnings)
  add_test(NAME make_fixtures COMMAND mic_make_fixtures "${MIC_TEST_FIXTURES}")
  set_tests_properties(make_fixtures PROPERTIES FIXTURES_SETUP test_data)

  add_executable(mic_loader_test tests/loader_test.cpp)
  target_link_libraries(mic_loader_test PRIVATE mic_data mic_warnings)
  add_test(NAME loader COMMAND mic_loader_test "${MIC_TEST_FIXTURES}/u8_rgb.h5")

  add_executable(mic_metrics_test tests/metrics_test.cpp)
  target_link_libraries(mic_metrics_test PRIVATE mic_metrics mic_h5
                                                 nlohmann_json::nlohmann_json mic_warnings)
  add_test(NAME metrics COMMAND mic_metrics_test "${MIC_TEST_FIXTURES}/metrics_cases.h5")

  # The HDF5 layer: LZF streams and files, datasets written in pieces, copies
  # between files.
  add_executable(mic_h5_test tests/h5_test.cpp)
  target_link_libraries(mic_h5_test PRIVATE mic_data mic_h5 mic_kit
                                            nlohmann_json::nlohmann_json mic_warnings)
  add_test(NAME h5 COMMAND mic_h5_test "${MIC_TEST_FIXTURES}")

  add_executable(mic_ckpt_test tests/ckpt_test.cpp)
  target_link_libraries(mic_ckpt_test PRIVATE mic_ckpt mic_kit nlohmann_json::nlohmann_json
                                              mic_warnings)
  add_test(NAME checkpoint COMMAND mic_ckpt_test "${MIC_TEST_FIXTURES}")

  # libtiff directly: the test writes more TIFF forms of its own (tiles,
  # planes, many bands, deep integers) and reads them back.
  add_executable(mic_image_test tests/image_test.cpp)
  target_link_libraries(mic_image_test PRIVATE mic_image mic_h5 TIFF::TIFF
                                               nlohmann_json::nlohmann_json mic_warnings)
  add_test(NAME image COMMAND mic_image_test "${MIC_TEST_FIXTURES}")

  add_executable(mic_detect_test tests/detect_test.cpp)
  target_link_libraries(mic_detect_test PRIVATE mic_detect mic_h5
                                                nlohmann_json::nlohmann_json mic_warnings)
  add_test(NAME detect COMMAND mic_detect_test "${MIC_TEST_FIXTURES}")

  # The detection cascade's rules against the kit's oracle: projects, ground,
  # stretch, splits, chips, targets, proposals, matching, mining. Nothing
  # trains; LibTorch is linked only because mic_cascade is.
  add_executable(mic_cascade_test tests/cascade_test.cpp)
  target_link_libraries(mic_cascade_test PRIVATE mic_cascade mic_image mic_h5
                                                 nlohmann_json::nlohmann_json mic_warnings)
  add_test(NAME cascade COMMAND mic_cascade_test "${MIC_TEST_FIXTURES}")

  # The one test that sees LibTorch's headers: it reaches into the engine.
  add_executable(mic_engine_test tests/engine_test.cpp)
  if(MSVC)
    target_compile_options(mic_engine_test PRIVATE /wd4267 /wd4702)
  endif()
  target_link_libraries(mic_engine_test PRIVATE mic_engine mic_ckpt mic_data mic_h5
                                                ${TORCH_LIBRARIES}
                                                nlohmann_json::nlohmann_json mic_warnings)
  add_test(NAME engine COMMAND mic_engine_test "${MIC_TEST_FIXTURES}")
  if(WIN32)
    set_tests_properties(engine PROPERTIES ENVIRONMENT_MODIFICATION
                         "PATH=path_list_prepend:${TORCH_INSTALL_PREFIX}/lib")
  endif()

  # The command line end to end, in-process: validate and readbench over the
  # dataset files, ckptinfo and evaluate over the model cases, infer over
  # scenes tiled from their test snippets.
  add_executable(mic_cli_test tests/cli_test.cpp)
  target_link_libraries(mic_cli_test PRIVATE mic_cli mic_h5 mic_kit TIFF::TIFF
                                             nlohmann_json::nlohmann_json mic_warnings)
  add_test(NAME fixtures COMMAND mic_cli_test fixtures "${MIC_TEST_FIXTURES}")
  add_test(NAME evaluate COMMAND mic_cli_test evaluate "${MIC_TEST_FIXTURES}")
  add_test(NAME infer COMMAND mic_cli_test infer "${MIC_TEST_FIXTURES}")

  # mic optimize-h5 end to end, against the files' own contents and the kit's
  # plain-loop resize.
  add_executable(mic_optimize_test tests/optimize_test.cpp)
  target_link_libraries(mic_optimize_test PRIVATE mic_cli mic_data mic_h5 mic_kit
                                                  nlohmann_json::nlohmann_json mic_warnings)
  add_test(NAME optimize COMMAND mic_optimize_test "${MIC_TEST_FIXTURES}")

  # mic train: its parts against closed forms, then whole runs on the small
  # datasets - what they leave, that they learn, that a resumed run is the run
  # it continues.
  add_executable(mic_train_test tests/train_test.cpp)
  target_link_libraries(mic_train_test PRIVATE mic_cli mic_train mic_ckpt mic_data mic_kit
                                               ${TORCH_LIBRARIES}
                                               nlohmann_json::nlohmann_json mic_warnings)
  add_test(NAME train COMMAND mic_train_test "${MIC_TEST_FIXTURES}")

  # The cascade end to end: detect-train, detect-mine, train and detect on
  # the kit's learn project, and what they refuse.
  add_executable(mic_cascade_cli_test tests/cascade_cli_test.cpp)
  if(MSVC)
    target_compile_options(mic_cascade_cli_test PRIVATE /wd4267 /wd4702)
  endif()
  target_link_libraries(mic_cascade_cli_test PRIVATE mic_cli mic_cascade mic_h5
                                                     ${TORCH_LIBRARIES}
                                                     nlohmann_json::nlohmann_json mic_warnings)
  add_test(NAME cascade_pipeline COMMAND mic_cascade_cli_test "${MIC_TEST_FIXTURES}")
  # Four torch threads: the tiny networks' runs are slower on more.
  set_tests_properties(cascade_pipeline PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")

  # mic search: the space file, the sampler on functions with a known best
  # point, the stopping rule, the hook a run offers a search - then whole
  # studies, each checked against what the sampler and the rule give for the
  # study's own record.
  add_executable(mic_search_test tests/search_test.cpp)
  target_link_libraries(mic_search_test PRIVATE mic_cli mic_train
                                                nlohmann_json::nlohmann_json mic_warnings)
  add_test(NAME search COMMAND mic_search_test "${MIC_TEST_FIXTURES}")
  # Its trials train a network of 0.1 M parameters on a few hundred samples,
  # which one torch thread does fastest - a pool of one per core spends more
  # time waiting for itself, the more so beside other tests.
  set_tests_properties(search PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
  if(WIN32)
    set_tests_properties(make_fixtures cascade cascade_pipeline fixtures evaluate infer
                         optimize train search
                         PROPERTIES ENVIRONMENT_MODIFICATION
                         "PATH=path_list_prepend:${TORCH_INSTALL_PREFIX}/lib")
  endif()
  set_tests_properties(loader metrics h5 checkpoint image detect cascade engine fixtures
                       evaluate infer optimize train search cascade_pipeline
                       PROPERTIES FIXTURES_REQUIRED test_data)
endif()

# ---- running from the build tree -----------------------------------------------
# LibTorch's libraries are several GB, so the build does not copy them next to
# the executable. On Linux the executable's RPATH points at them. On Windows,
# run through the generated launcher, which puts LibTorch's lib directory on
# PATH first:  build/<preset>/mic.cmd <args>
if(WIN32)
  file(TO_NATIVE_PATH "${TORCH_INSTALL_PREFIX}/lib" MIC_TORCH_LIB_DIR)
  file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/mic.cmd" CONTENT
"@echo off
set \"PATH=@MIC_TORCH_LIB_DIR@;%PATH%\"
\"%~dp0mic.exe\" %*
" @ONLY NEWLINE_STYLE CRLF)
endif()

# ---- install: a folder that runs on its own -------------------------------------
#   cmake --install <build dir> --prefix <folder>
# Windows:  <folder>/bin/mic.exe with every DLL beside it
# Linux:    <folder>/bin/mic and <folder>/lib/*.so, found through its RPATH
# LibTorch opens several of its libraries by name at run time (cuDNN's engines,
# the nvrtc builtins), which dependency scanning cannot see, so the whole set
# the archive ships is installed.
if(WIN32)
  install(TARGETS mic RUNTIME DESTINATION bin)
  install(DIRECTORY "${TORCH_INSTALL_PREFIX}/lib/" DESTINATION bin
          FILES_MATCHING PATTERN "*.dll")
  # The vcpkg DLLs (hdf5, zlib, the image libraries and what they load), which
  # the build already placed beside mic.exe.
  install(CODE "
    file(GLOB mic_local_dlls \"$<TARGET_FILE_DIR:mic>/*.dll\")
    file(INSTALL \${mic_local_dlls} DESTINATION \"\${CMAKE_INSTALL_PREFIX}/bin\")
  ")
else()
  set_target_properties(mic PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
  install(TARGETS mic RUNTIME DESTINATION bin)
  install(DIRECTORY "${TORCH_INSTALL_PREFIX}/lib/" DESTINATION lib
          USE_SOURCE_PERMISSIONS FILES_MATCHING PATTERN "*.so*")
endif()
