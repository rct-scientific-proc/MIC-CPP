# Source layout

```
cmake/         MicLibTorch.cmake: fetches and verifies LibTorch
src/h5/        RAII over the HDF5 C API (no HDF5 C++ library, no torch), and
               the LZF reader
src/data/      the dataset file (validation, labels and columns in memory,
               image reads), the threaded batch loader and the rewrite behind
               optimize-h5; no torch, and no HDF5 in its headers
src/ckpt/      the checkpoint file: weights and JSON metadata; no torch
src/metrics/   threshold sweep, recall, specificity, ROC area, calibration;
               no torch, no HDF5
src/image/     whole images off the disk: PNG and BMP (stb_image), JPEG
               (libjpeg-turbo), TIFF (libtiff); no torch, no HDF5
src/detect/    sliding-window grids, detections, ground-truth scoring and its
               analytics; no torch, no HDF5
src/train/     a training run: the options and config files, each epoch's
               draw and the hard-negative miner, the learning-rate schedule,
               the controller that steers a smart run, the loop over epochs
               with its logs and checkpoints; and the search over runs: the
               space file, the sampler, the rule that stops a trial, the
               study; no torch
src/engine/    everything that includes LibTorch: ResNet, autocast and
               gradient scaling, the fused AdamW and SGD steppers, the focal
               loss, flips and rotations, one epoch of training and of
               validation, the averaged weights, the bench loop, loading
               weights, reading PyTorch state dicts, preprocessing, inference
               over a dataset split and over windows cut from an image, batch
               resizing, the cascade's detector
src/util/      UTF-8 paths, text padding, digit grouping, the random generator
src/cascade/   the detection cascade: GeoLabeller projects, the ground
               scale and the pixels (stretch, resampling, chips, splits), the
               detector's targets and proposals, matching and its numbers,
               the detector's file, and detect-train, detect-mine and detect;
               LibTorch only through src/engine
src/apps/mic/  the CLI: cli.cpp parses, one cmd_*.cpp per group of
               subcommands, main.cpp is a few lines
docs/          what the README names: one document per subject
tests/         the C++ tests and mic_make_fixtures, which writes their files
tests/kit/     the files' writers and the plain-code answers the tests are
               checked against; shares nothing with src/ but the HDF5 handles
tests/data/    the few input files C++ cannot write: PyTorch pickles
```

Only `src/engine` sees LibTorch's headers. Its public headers are torch-free, so
the rest of the program compiles in seconds. `src/data` hands images over as
the bytes the file stores; turning them into tensors is the engine's job.

LibTorch has no `torch.autocast`, `GradScaler`, `fused=True` optimizers,
`Module.to(memory_format=...)` or torchvision models. `src/engine` supplies
each of those on top of the kernels LibTorch does ship.

The random numbers that decide a run - each epoch's draw, the share picked at
random, which samples of a batch are flipped or turned and by how much - come
from a generator in `src/util/rng.h` (xoshiro256**), not from the standard
library's distributions, whose results differ between compilers. The same
seed gives the same draw and the same augmentation choices on Windows and on
Linux.
