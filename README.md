# mic - C++ port

A command-line port of the MIC trainer to C++20 on LibTorch, built with CMake
and vcpkg. Reports and figures stay in Python, in the trainer's own
repository; this one only ever produces the `mic` executable.

Nothing here runs Python: not `mic`, not the build, not the tests. `mic`
starts no other program at all, and nothing it does needs Python first: it
trains from the ImageNet weights as PyTorch publishes them, and it searches
for hyper-parameters itself. `mic` and the Python trainer are two programs.
Neither needs the other; the Python programs of the trainer's repository that
read what `mic` writes, and its converter of old checkpoints, are a
convenience ([From Python](#from-python)).

**Status: phase 10.** The build, the LibTorch/CUDA link and the training
primitives are in place (phase 0); a `.h5` dataset is checked against
`h5_format.md` and read in batches by worker threads (phase 1); a trained
checkpoint can be loaded and scored on a split with `mic evaluate` (phase 2);
it can be slid over whole images with `mic infer` (phase 3); a dataset file
can be rewritten into the layout that loads fastest with `mic optimize-h5`
(phase 4); and a network can be trained with `mic train`: the capped draw
with hard-negative mining, the focal loss and its options, the threshold
sweep, checkpoints and resuming (phase 5), and what steers a run - the smart
controller with class rescue, the pressure ramp, averaged weights, a frozen
backbone, classifier re-training, confidence weights, and flips and rotations
as augmentations (phase 6). The Python side reads what `mic train` writes:
`report.py`, `evaluate.py` and `inference.py` take a `.ckpt.h5`, and
`mic_optuna.py` runs a hyper-parameter search by starting `mic train` once
per trial (phase 7). The CPU presets build and pass the tests on both systems
(phase 8). `mic` reads PyTorch's `.pth` weights files
itself, and `mic search` is a hyper-parameter search of its own (phase 9).
The Python trainer, `train.py`, lives on in its own repository: it has the
augmentations and plugins `mic train` leaves out. A detection cascade finds
objects in whole images labelled in GeoLabeller: a detector proposes places,
the proposals are mined into a dataset `mic train` learns to accept or reject,
and the two together write the file GeoLabeller's Model Review opens
(phase 10, [cascade.md](cascade.md)).

| Subcommand | What it does |
|---|---|
| `mic info` | LibTorch, CUDA, cuDNN and HDF5 versions the build is running on |
| `mic bench` | Times synthetic training steps: ResNet-18/34/50, mixed precision, fused AdamW, optional channels_last |
| `mic h5info FILE` | Lists an HDF5 file's datasets: dtype, shape, layout, filters, data offset |
| `mic validate FILE` | Checks a dataset file against `h5_format.md` and prints what `train.py` prints at start-up: classes, rows per split, image format. `--checksum` also reads every image |
| `mic readbench FILE` | Times reading one split in batches, with no GPU work: `--split`, `--batch`, `--threads`, `--order shuffled\|sequential` |
| `mic ckptinfo FILE` | What a checkpoint or weights file holds: network, classes, input size, thresholds. `--verify` rebuilds the network and runs the file's self-test. Also takes a PyTorch state dict (`.pth`), and says whether it fits the network |
| `mic evaluate CKPT H5` | Scores a checkpoint on one split at the threshold stored in it: `--split`, `--batch-size`, `--device`, `--threads`, `--amp`, `--out-dir` |
| `mic infer CKPT IMG...` | Slides a window over whole images (PNG, JPEG, BMP, TIFF) and reports the windows the checkpoint accepts: `--window-width`, `--window-height`, `--stride-x`, `--stride-y`, `--gt`, `--windows`, `--grayscale`, `-r`, `--no-amp`, `--out-dir` |
| `mic train H5` | Trains ResNet-18/34/50 (or `tiny`, a ResNet-18 at an eighth of the width, for tests) on a dataset file: reach the recall target on the genuine classes, then raise hard-negative specificity at that recall. `--arch`, `--input-size`, `--epochs`, `--batch-size`, `--amp`, `--target-recall`, `--imbalance-ratio`, `--smart`, `--recall-first`, `--ema`, `--augment`, `--crt-epochs`, `--config`, `--resume`, `--dry-run`, `--out-dir`, and the loss and threshold options of `train.py` |
| `mic search H5` | Trains many runs, each with options drawn from a search space - at random first, then where earlier runs scored well - stops the ones that fall behind, and names the best: `--trials`, `--space`, `--search-seed`, `--startup-trials`, `--no-prune`, `--prune-warmup`, `--prune-startup`, `--keep-checkpoints`, and every option of `mic train` |
| `mic optimize-h5 IN OUT` | Rewrites a dataset file with contiguous, uncompressed images, carrying everything else in it along: `--resize`, `--compression gzip`, `--gzip-level`, `--drop-removed`, `--sort-split`, `--batch-size`, `--device` |
| `mic detect-train PROJECT` | Trains the cascade's detector, a CenterNet over a ResNet backbone, on a GeoLabeller project's point labels: `--metres`, `--pixels`, `--arch`, `--object-metres`, `--match-metres`, `--suppress-metres`, `--split`, `--epochs`, `--tile`, `--recall-target`, `--gsd`, `--images`, `--amp`, `--dry-run`, `--out-dir` |
| `mic detect-mine PROJECT` | Runs the detector over a project and writes a dataset file for `mic train`: what it found, its mistakes as hard negatives, and the objects it missed. `--detector`, `--out`, `--threshold`, `--max-negatives`, `--new-split`, `--amp` |
| `mic detect` | Runs the detector, then the classifier on a chip round each proposal, over a project or image files, and writes the `detections.json` GeoLabeller's Model Review opens; with a project, scores both against its labels. `--detector`, `--classifier`, `--project`, `--split`, `--gsd`, `--keep-rejected`, `--out` |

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

## Reading a dataset

`mic validate` applies the rules of `dataset.py`'s `validate_h5` and words its
errors the same way, with the offending row added where there is one. Two
checks are stricter: float images holding NaN or infinity are refused, and so
is a file whose images use a filter `mic` does not have (Blosc, say).

Images are read one of three ways, chosen per file:

| Images dataset | How it is read |
|---|---|
| Contiguous, uncompressed, little-endian: what `mic optimize-h5`, `optimize_h5.py` and `tests/make_real_h5.py` write | Straight from the file at the dataset's byte offset, with no HDF5 call and no lock. Every reader thread has its own file handle. |
| One image to a chunk, little-endian, with gzip, LZF, shuffle or no filter: what `mic optimize-h5 --compression gzip` writes | Each reader thread takes an image's chunk from the file and decompresses it itself, again with no HDF5 call and no lock, so the threads decompress side by side. |
| Anything else: several images to a chunk, an image cut into chunks, a checksum filter, big-endian values | Through the HDF5 library, one thread at a time: the library is not thread-safe, so a process-wide mutex guards it. |

`mic optimize-h5 in.h5 out.h5` turns any file into the first kind (next
section). `mic validate` says which of the three a file is, and names it when
a file stores compressed chunks of several images each, the layout that makes
shuffled reads crawl.

The second kind is as fast as the cores it is given. 6250 gzip images of
224 x 224 x 3, on a desktop SSD:

| `mic readbench`, images per second | 1 thread | 2 threads | 4 threads | 8 threads |
|---|---|---|---|---|
| Chunks decoded by the reader threads | 4,200 | 8,100 | 15,300 | 27,300 |
| `--hdf5` (the locked path, and how these files were read before) | 4,000 | 3,900 | 3,900 | 3,900 |

What a run gains is what its reader was holding back. On that file and an
RTX 4070, an epoch of ResNet-18 (5,000 training images and 625 validation
images) went from 3.2 s to 2.8 s, the GPU being the limit either way; an
epoch of the `tiny` network, which the reader was limiting, from 1.6 s to
0.6 s.

A chunk that was never written, or that does not decompress, is asked of the
library, which fills the first in and refuses the second in its own words.

h5py's default chunks cut the images themselves into pieces: 100,000 images
of 224 x 224 x 3 become chunks of 3125 images by 7 x 14 pixels of one band,
and one image lies in 1536 of them, 470 MB once decompressed. `mic` keeps the
decompressed chunks of one such run of images in memory, up to 1 GiB, so that
a pass through the file decompresses each chunk once: on 6250 of those images
`mic validate --checksum` takes 6 s and `mic optimize-h5` 6 s (they took 193 s
and 18 s when the chunks were given 256 MiB and every read decompressed them
all again). A file whose images lie in more than 1 GiB of chunks is still
read that slowly; converting it in Python, a run of images at a time, is the
way out.

LZF is h5py's own compressor: it ships inside h5py, not with HDF5, so an HDF5
library by itself cannot read a file written with `compression="lzf"`. `mic`
carries a decoder for the format, registered with HDF5 as a read-only filter
(`src/h5/h5.cpp`, about fifty lines), so such files validate, are read for
evaluation and are rewritten like any other. `mic` never writes LZF.

Rows per second for the training split of the CIFAR-100 test file (36,000
images of 32x32x3 uint8, shuffled, batch 128, file in the page cache) on a
12-thread desktop:

| | Windows 11 | AlmaLinux 8 (WSL 2) |
|---|---|---|
| `mic readbench`, 1 thread | 320,000 | 1,400,000 |
| `mic readbench`, 4 threads | 430,000 | 4,400,000 |
| `mic readbench --hdf5` (the locked path) | 67,000 | 61,000 |
| Python: h5py, one image per read | 70,000 | |
| Python: `DataLoader`, 4 workers, no resize | 27,000 | |
| Python: `DataLoader`, 4 workers, resized to 96 px | 12,000 | |

The `mic` rows deliver the stored bytes; scaling and resizing are GPU work in
this port and are not in these numbers yet. Only the h5py row is like for
like. The `DataLoader` rows are there for scale: they are what the Python
trainer's data path delivers on the same file, conversion and resize included.
The fastest network measured so far (ResNet-18 at 64 px) consumes about 11,000
images a second.

## Rewriting a dataset

```sh
mic optimize-h5 in.h5 out.h5                      # contiguous, uncompressed
mic optimize-h5 in.h5 out.h5 --resize 224         # and resized to the model's input
mic optimize-h5 in.h5 out.h5 --drop-removed --sort-split
mic optimize-h5 in.h5 out.h5 --compression gzip   # smaller, slower to read
```

The C++ counterpart of `optimize_h5.py`, with its options. Any file in the
`h5_format.md` layout comes out with its images contiguous, uncompressed and
little-endian, so that each image is one read at a known offset.

| Option | What it does |
|---|---|
| `--resize N` | Images become N x N: bilinear with antialiasing, on the GPU when there is one (`--device`). The pixel type is kept; integer imagery is rounded back to whole levels. Worth it when the stored images are larger than the size trained at; when they are smaller the file grows by the square of the factor, and `mic` says so before it starts. |
| `--compression gzip`, `--gzip-level 0-9` | One compressed chunk per image instead of contiguous images: smaller on disk, and each image is decompressed by the thread that reads it. |
| `--drop-removed` | Leaves out the rows flagged in the `removed` dataset (curation) and the dataset itself. |
| `--sort-split` | Groups the rows by split - train, validate, test - keeping the order within each. Every row gets a new number, so do it before training, not between runs that refer to rows. |
| `--batch-size N` | The most images per step (1024). Fewer are taken when that many would need more than about a gigabyte. |

Everything else in the file travels along:

- every dataset with one entry per image - `labels`, `gt`, `split`, `removed`,
  `confidence`, and whatever the writer added (GeoLabeller's `locations`,
  `object_ids`, `orientation_*`, ...) - follows the images' new row order with
  its element type kept: strings of either kind, booleans, compound types,
  variable-length sequences, either byte order;
- GeoLabeller's mask table (`mask_pixels` / `mask_sample` / `mask_names`)
  keeps the masks of the rows that remain, re-keyed to their new row numbers
  and resized with the images (nearest neighbour);
- datasets that are not aligned to the image rows, and groups, are copied as
  they are;
- the attributes of the file and of its datasets. A `height` or `width`
  attribute on the file is updated when the images are resized.

The one thing left behind is what cannot mean anything in another file:
datasets and attributes that hold HDF5 references. `mic` names each one.

The output is written to `OUT.part`, opened and checked the way every reader
checks a dataset, and only then renamed to `OUT`. A run that fails or is
interrupted never leaves a file that looks finished, and an `OUT` that was
already there stays until its replacement is complete. `IN` and `OUT` must be
different files.

Where it differs from `optimize_h5.py`:

- The images are always written little-endian (the values are the same); a
  big-endian input is the one case where Python's output is not read directly.
- Python carries the per-image datasets and the file's attributes only. `mic`
  also copies what is not aligned to the rows, and the datasets' attributes.
- A mask table that does not hold together (layers without row keys, lengths
  that differ) is refused instead of being carried half.
- `--compression lzf` is not offered: gzip is in every HDF5, LZF only in h5py.
- Resizing uint8 images, Python works in whole grey levels on the CPU; `mic`
  resizes in float32 and rounds. A pixel differs by at most one level. uint16
  and float images come out the same on the CPU, and within one level (one
  float16 step, 5e-7 in float32) on the GPU.

Seconds for the whole command, start of the program to its last line, on the
CIFAR-100 file (60,000 images of 32x32x3 uint8, 184.6 MB, RTX 4070). The lower
of two runs:

| Run | `optimize_h5.py` (Windows) | `mic` (Windows) | `mic` (AlmaLinux 8) |
|---|---|---|---|
| no options | 3.7 | 0.5 | 0.3 |
| `--sort-split` | 4.4 | 0.7 | 0.3 |
| input in h5py's default gzip chunks | 27.6 | 2.6 | 2.5 |
| input in h5py's default LZF chunks | 7.6 | 2.2 | 1.8 |
| input in per-image gzip chunks | 4.9 | 1.7 | 1.4 |
| `--compression gzip` | 7.6 | 4.3 | 3.5 |
| `--resize 64` on the GPU | 4.3 | 1.1 | 0.9 |
| `--resize 16` on the GPU | 3.9 | 0.8 | 0.5 |
| `--resize 64 --device cpu` | 4.3 | 1.8 | 1.8 |

Both programs finish by timing random reads of the input and of the output.
Python always makes 512 reads of each, which is about 20 of its 27.6 seconds on
the default-gzip input; `mic` stops each timing after one second. With no
options `mic` copies about 2,400 MB/s, and writing gzip it is held to about
50 MB/s by the compressor.

## Training

```sh
mic train data.h5 --amp                          # ResNet-18 at 224 px, into runs/<local time>
mic train data.h5 --arch resnet50 --input-size 96 --batch-size 128 --amp \
    --target-recall 0.9 --imbalance-ratio 3 --out-dir runs/r50
mic train --config runs/r50/config.json --out-dir runs/r50_again        # the same run again
mic train --config runs/r50/config.json --resume runs/r50 --epochs 80   # carry on, to 80 epochs
mic train data.h5 --amp --smart --recall-first   # a controller steers the rate and the pressure
mic train data.h5 --amp --ema --augment hflip --augment rotation:degrees=10 --crt-epochs 5
```

The aim is `train.py`'s: reach `--target-recall` over the genuine classes,
then raise the share of hard negatives rejected at that recall. `mic train
--help` lists every option with its default. An epoch is four steps:

1. **The draw.** Every genuine training sample, and at most
   `--imbalance-ratio` hard negatives for each of them. When that leaves hard
   negatives out, the ones the network has found hardest go first: the miner
   keeps a running average of 1 - P(hard_negative) per sample, and a sample
   it has not seen yet counts as harder than any it has. `--mining-random-frac`
   of the places go to others picked at random, so that no record goes stale;
   `--no-mining` picks all of them at random.
2. **Training.** The stored bytes of a batch are copied to the device and
   scaled, resized and normalised there; the network runs in NCHW, in mixed
   precision with `--amp`, under the focal loss. `--focal-gamma`, `--hn-alpha`,
   `--hn-gamma`, `--hn-margin`, `--class-alpha`, `--class-alpha-auto` and
   `--logit-adjust` mean what they mean in `train.py`.
3. **Validation.** The whole validation split goes through the network
   (channels-last on CUDA). The threshold on 1 - P(hard_negative) is then set
   as high as it can go with the genuine classes' recall (`--recall-agg`)
   still at the target, and the specificity at that threshold is the epoch's
   result. `--threshold-mode per-class` sets one threshold per class instead.
   An epoch that cannot reach the target at any threshold above
   `--min-threshold` is marked `(below target)`.
4. **Checkpoints.** An epoch at the target beats one below it; at the target
   the higher specificity wins, below it the higher recall. The best epoch so
   far is kept as `best_*.ckpt.h5`. After `--patience` epochs without a better
   one the run stops (with `--smart`, `--patience` cycles).

A run writes into `--out-dir`:

| File | What it holds |
|---|---|
| `config.json` | The options the run used, without `--resume` and `--dry-run`. It is itself a `--config` file. The values the run worked out for itself, from its `--smart` or `--recall-first` level or from another option, are listed again under `_derived` |
| `metrics.csv` | One line per epoch, with the columns of `train.py`'s file: loss, threshold, whether the target was met, recall, specificity, the highest recall any threshold reaches, ROC area, the loss weight of hard_negative and the imbalance ratio the epoch ran at, the ramp's progress or the controller's pressure and cycle, an event (`raise`, `hold`, `rewind`, `ceiling`, `freeze`, `unfreeze`, `crt`), learning rate, seconds |
| `class_thresholds.csv` | One line per epoch and genuine class: its threshold, its recall, how many validation samples were predicted as it and how many of those accepted, its loss weight, how many times its samples were drawn |
| `best_e<epoch>_rec<recall>_spec<specificity>_<UTC time>.ckpt.h5` | The best epoch: what `mic evaluate` and `mic infer` take. Only the newest is kept |
| `last_e<epoch>_....ckpt.h5` | The latest epoch together with the optimizer's state and the miner's record: what `--resume` takes. Three times the size of the weights, written every `--save-every` epochs and after the last one; only the newest is kept |
| `mined_hard_negatives.csv` | After the last epoch: the `--mined-export` hard negatives that stayed hardest, with their rows in the file. They are often positives nobody labelled; `python curate.py data.h5 --rows FILE` shows them |
| `result.json` | Written when the run ends, for a program that started it: `epochs_run` (by this process), `last_epoch`, `stopped_early` (by `--patience`, or by a search that gave the trial up), and of the directory's best checkpoint `best_checkpoint` (its file name), `best_epoch`, `target_met`, `recall`, `specificity`, `threshold`, `auroc`. A run that is resumed removes the file first, so one that is there belongs to a run that finished |
| `cycle_best.ckpt.h5`, `milestone.ckpt.h5`, `snapshots/` | With `--smart`: the best epoch of the cycle under way; the epoch the pressure was last raised from, which a rewind goes back to; and the best epochs of the `--keep-top-k` best cycles. Each is a checkpoint `mic evaluate` and `mic infer` take, with its own threshold |

A run that is refused - a bad option, a dataset with no genuine training
sample, a checkpoint that cannot be resumed - writes nothing, not even the
directory.

`--dry-run` goes as far as a refusal can come from and stops there: the
options are checked, the dataset is opened and its splits counted, the
starting weights or the `--resume` checkpoint are loaded into the network on
the device, the lines a run prints before its first epoch are printed, and
then `dry run: ... nothing was trained and nothing written`. The exit code is
the one the run would have failed with, or 0. It writes nothing, and it is
not kept in `config.json`.

**Starting weights.** `mic` downloads nothing, and reads the files PyTorch
publishes as they are. `--weights FILE` names one of

- a PyTorch state dict (`.pth`, `.pt`): what `torch.save(model.state_dict(),
  ...)` writes for a torchvision ResNet-18, -34 or -50;
- a `.weights.h5` file;
- a `.ckpt.h5` of an earlier run: all of it but the final layer is taken.

Without the option, the folder the `MIC_WEIGHTS_DIR` environment variable
names is searched, then `./weights`; in each, `<arch>.weights.h5` comes first,
then `<arch>.pth`, then the name torchvision publishes the network's ImageNet
weights under:

| Network | File | Download |
|---|---|---|
| resnet18 | `resnet18-f37072fd.pth` (47 MB) | `https://download.pytorch.org/models/resnet18-f37072fd.pth` |
| resnet34 | `resnet34-b627a593.pth` (87 MB) | `https://download.pytorch.org/models/resnet34-b627a593.pth` |
| resnet50 | `resnet50-11ad3fa6.pth` (103 MB), or the older `resnet50-0676ba61.pth` | `https://download.pytorch.org/models/resnet50-11ad3fa6.pth` |
| tiny | none: it exists for the tests, and starts from `--no-pretrained` or a file you name | |

A machine that has run torchvision already holds them:
`MIC_WEIGHTS_DIR=~/.cache/torch/hub/checkpoints` is enough. When no file is
found the run is refused, and the refusal names the file, the address and the
three ways out: name a file, put one there, or pass `--no-pretrained`.

A `.pth` file is a zip archive around a Python pickle. `mic` opens the archive
with LibTorch and reads the pickle with a small interpreter of its own
(`src/engine/torch_file.cpp`) that builds tensors, lists and dicts and nothing
else: no code from the file runs, whatever the file holds. The state dict may
be the file itself or sit under `state_dict`, `model_state_dict` or `model`; a
`module.` prefix on every name (`DataParallel`) is dropped; half and double
precision become float32; the counters torchvision's older files leave out
are added. Which of the three networks it is follows from the tensors' names,
and it must then fit that network tensor for tensor. `mic ckptinfo FILE.pth`
shows all of it without training anything. A file saved by a PyTorch older
than 1.6, which is not a zip archive, is refused by that name.

The final layer is always new, with its bias set to the logarithm of the class
mix of the first epoch's draw, so that the untrained network already predicts
the class frequencies (`--no-prior-init` leaves the bias at its small random
start). For images that do not have three bands the first convolution is
fitted: band *b* takes the kernels of band *b* mod 3, scaled by 3 / bands.

**Resuming.** `--resume` takes a `last_*` checkpoint, or a run directory for
its newest one. The weights (the trained ones and, with `--ema`, the averaged
ones), the optimizer's state (AdamW's moments and step counts, or SGD's
momentum), the gradient scaler, the miner's record, the ranking of the best
epoch and the patience count, the ramp's progress, the controller's record
(cycle, pressure, step, milestone, snapshots, the classes under rescue) and
how much of a classifier re-training is done come back; the learning rate
depends on the epoch alone, or on the place in the cycle. The options do not
come from the checkpoint, so give them again - `--config <run>/config.json`
is the short way - and change what should change, `--epochs` usually. The
network, the optimizer, `--imagenet-norm` and `--input-size` must be the
checkpoint's. Under the cosine schedule a larger `--epochs` stretches the
rest of the schedule to the new length. Resumed into another directory, a
smart run does not find its milestone and snapshots there: the controller
keeps its pressure and makes a new milestone of the next cycle that meets the
target.

A checkpoint can be older than the directory's logs: `--save-every` above 1,
or a run killed between an epoch's lines and its checkpoint. The epochs after
it are run again, so their lines are first dropped from `metrics.csv` and
`class_thresholds.csv`, and the run says so. A best, cycle-best or milestone
file of a later epoch than the checkpoint is not taken for the one the
checkpoint ranks: the run's best, the cycle's best or the milestone starts
over. A run with `--optimizer sgd --momentum 0` resumes like any other, though
its optimizer has nothing to save.

On the CPU a run that is stopped and resumed ends exactly where the run that
was never stopped ends: the same `metrics.csv`, the same mined list, the same
weights bit for bit (with `--lr-schedule constant` or `--smart`, so that the
two share a schedule). The tests hold it to that - also under the ramp, in
the middle of a smart cycle, with a class under rescue, with averaged
weights, while the backbone is frozen, with augmentations, and through a
classifier re-training. On CUDA cuDNN's kernels are not deterministic and two
runs of the same command already differ in the last digits.

On CUDA a run that has made 2000 steps on full batches lets cuDNN time its
algorithms for that batch and keep the fastest (PyTorch's
`cudnn.benchmark`). The timing takes 2 to 3 seconds, once; what it saves
depends on the network and the input - a 120-epoch ResNet-18 run on 256
images of 64 pixels a batch took 97 s with it from the first step against
101 s without, one on images of 96 pixels the same either way - so a short
run is left alone. `mic bench` has it on throughout.

**Config files.** A JSON object whose keys are the option names, written with
dashes or underscores; keys that start with `_` are comments, `"h5"` is the
dataset. The command line wins over the file. A `config.json` written by
`train.py` reads as it is: `workers` becomes `--threads`, and an option only
`train.py` has is named and passed over.

A run's own `config.json` starts the same run again. With something changed
on the command line it gives the run that change asks for: the values listed
under `_derived` are not read back but worked out anew, so
`--config runs/a/config.json --smart 5` is a level 5 run, not level 3's cycle
length and patience under another name, and `--lr 1e-3` moves `lr_min` with
it. A derived value changed in the file by hand is kept. (`train.py` passes
`_derived` over and pins every value in the file.)

### Steering a run

**The pressure from the hard negatives.** Two numbers set how hard the hard
negatives push on the network: their loss weight (`--hn-alpha`) and how many
of them an epoch draws (`--imbalance-ratio`). A run can start with less of
both. `--ramp-epochs N` walks from `--hn-alpha` to `--hn-alpha-end` and from
`--imbalance-ratio-start` to `--imbalance-ratio` in N equal steps, one after
each epoch that met the recall target and none after one that did not, so the
pressure rises only as fast as recall holds. Towards `--imbalance-ratio inf`
the ratio grows evenly to the one that lets every hard negative in.
`--recall-first LEVEL` presets the four options; one given beside it stands:

| `--recall-first` | `--ramp-epochs` | `--hn-alpha` | `--hn-alpha-end` | `--imbalance-ratio-start` |
|---|---|---|---|---|
| 1 | 3 | 0.15 | 0.25 | as `--imbalance-ratio` |
| 2 | 6 | 0.10 | 0.25 | 2 |
| 3, also with no level given | 12 | 0.05 | 0.25 | 1 |
| 4 | 20 | 0.02 | 0.25 | 1 |
| 5 | 35 | 0.01 | 0.25 | 1 |

**Smart mode.** `--smart LEVEL` hands the learning rate and the pressure to a
controller. The run becomes a row of cycles of `--lr-cycle-epochs` epochs.
Within a cycle the rate falls along half a cosine from `--lr` to `--lr-min`;
at the cycle's last epoch, where the network has settled, the controller
decides:

| Decision | When | What follows |
|---|---|---|
| `raise` | The cycle met the recall target, and its best epoch ranks at least as high as the milestone | That epoch becomes the milestone (`milestone.ckpt.h5`), and the pressure goes up by `--pressure-step` |
| `hold` | The cycle met the target but ranks below the milestone; or the pressure is at its end, or at the ceiling; or a class was under rescue; or the cycle failed and there is no milestone yet | Another cycle at the same pressure |
| `rewind` | The cycle never met the target | The milestone's weights come back with a fresh optimizer, the step is halved, and the next cycle tries the milestone's pressure plus the smaller step. The miner's record stays: it is what makes the second try wiser |
| `ceiling` | One failure more than `--max-rewinds` at the same level | The milestone's weights come back and its pressure is this run's ceiling; training carries on there |

The pressure runs from 0 to 1 between the same ends as the ramp, so `--smart`
goes with `--recall-first` (which then gives the ends alone) or with
`--hn-alpha-end` and `--imbalance-ratio-start`; without them both ends are the
same and the controller only cycles the rate. `--ramp-epochs` is refused with
`--smart`. Each epoch's line ends in `[c<cycle> p <pressure> lr <rate>]`, each
cycle's end prints its decision, and `--patience` counts cycles. A level
presets the following; an option given beside it stands:

| `--smart` | `--epochs` | `--lr-cycle-epochs` | `--lr-min` | `--pressure-step` | `--max-rewinds` | `--keep-top-k` | `--rescue` | `--rescue-ema` | `--patience` |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 30 | 3 | lr / 10 | 0.5 | 1 | 2 | off | 0.5 | 3 |
| 2 | 50 | 6 | lr / 20 | 0.35 | 2 | 3 | off | 0.5 | 4 |
| 3, also with no level given | 80 | 10 | lr / 25 | 0.25 | 3 | 3 | on | 0.5 | 5 |
| 4 | 150 | 15 | lr / 50 | 0.15 | 4 | 5 | on | 0.6 | 8 |
| 5 | 300 | 20 | lr / 100 | 0.10 | 6 | 8 | on | 0.7 | 12 |

**Class rescue.** With `--rescue` (smart mode only), the validation recall of
each genuine class is averaged over the cycle ends so far (`--rescue-ema` is
how much of the earlier ones is kept). A class more than 2% short of the
target gets a larger loss weight, up to `--rescue-alpha-max`, and its samples
are drawn several times an epoch, up to `--rescue-oversample-max`, for the
next cycle - both in proportion to how far short it is, and worked out anew
at every cycle end, so a class that has caught up loses them. The pressure is
not raised after a cycle trained under a boost. The event names the classes
(`hold rescue:kite,mast`), `class_thresholds.csv` has every class's weight
and draws for every epoch, and a checkpoint lists the boosts in force.

**Averaged weights.** `--ema DECAY` (0.999 when given alone) keeps an
exponential moving average of the weights, updated after every step; update
*n* keeps min(DECAY, (1 + n) / (10 + n)) of the average, so that it follows
the network from the first steps. Batch normalisation's running statistics
are averaged with the weights. Validation, the thresholds and the weights in
every checkpoint are the averaged ones; training goes on with the trained
ones, which a `last_*` checkpoint keeps beside them for `--resume`.

**A frozen backbone.** `--freeze-epochs N` trains the final layer alone for
the first N epochs: nothing before it receives a gradient or decays, while
batch normalisation still follows the data it sees. It is meant for
pretrained weights - with `--no-pretrained` the run warns that the final
layer is fitted to random features. `metrics.csv` marks the two changes as
`freeze` and `unfreeze`.

**Classifier re-training.** `--crt-epochs N` adds N epochs after the main run
- also after one that stopped early - that train the final layer alone on
the best checkpoint's weights: the backbone frozen, a fresh optimizer at
`--crt-lr` (a tenth of `--lr`), every class drawn equally often,
hard_negative included, every class's loss weight 1, no logit adjustment and
no weight averaging. `--crt-reinit` starts them from a fresh final layer. Each
of these epochs is validated like any other, logged with the event `crt` and
numbered on from the main run's last epoch, and it replaces the best
checkpoint only if it ranks higher. A finished run takes `--crt-epochs` at a
resume into its own directory; a run stopped part-way through the
re-training carries on with it; and when main epochs are added after a
re-training, they train the whole network again and the re-training is done
again after them.

**Confidence weights.** `--confidence-weight MIN` weighs each training
sample's loss by the labeller's rating in the file's `confidence` column: a 5
weighs 1, a 1 weighs MIN, the ratings between follow `--confidence-curve`
(`linear`, `power:P` or `step:K`), and unrated samples and hard negatives
weigh 1. A batch's loss is the weighted mean of its samples'. Validation
recall - the threshold sweep, the target, the per-class recalls - counts
samples by the same weights unless `--confidence-train-only` is given;
specificity and the ROC area stay plain fractions. The checkpoint records the
weighting and `mic evaluate` applies it. A file without the column trains
unweighted, with a note.

**Augmentations.** `--augment NAME` or `--augment NAME:KEY=VALUE,...`, once
for each:

| Name | What it does to a sample | Settings |
|---|---|---|
| `hflip` | Mirrors it left to right | `p=0.5` |
| `vflip` | Mirrors it top to bottom | `p=0.5` |
| `rot90` | Turns it by one, two or three quarter turns, each as often as the others. The network's input must be square | `p=0.75`, which leaves a quarter upright |
| `rotation` | Rotates it about its centre by an angle drawn evenly from -degrees to +degrees; bilinear, and the corners a rotation uncovers are zero | `p=0.5,degrees=15` |

They are applied on the device to the training batches, after the resize,
each sample deciding for itself; validation is never augmented. Which samples
are changed, and how, follows from `--seed`, the epoch and the batch's number
in it, so a resumed run makes the same choices. None of them alters a pixel's
value. In a config file `augment` is a list of such strings; `train.py`'s
`{"name": "rotation", "degrees": 10}` objects are read too.

### Against `train.py`

Where `mic train` differs from `train.py`:

- Augmentations are the four above. `train.py`'s others - colour jitter,
  blur, perspective, erasing, AutoAugment and the rest - alter pixel values
  and are refused by name. `--augment` is given once per augmentation, where
  `train.py` takes several names after one.
- Two epochs whose scores agree to nine decimals rank the same, so the last
  bit of a mean of recalls never makes an epoch the best.
- During a classifier re-training the `last_*` checkpoint is written every
  `--save-every` epochs, and a resumed run carries on from it; `train.py`
  writes it once at the end and starts the re-training over.
- `--keep-top-k 0` keeps no snapshots.
- Staying in Python: the PDF report and the figures. `mic train` writes the
  files above and stops there; `python report.py RUN data.h5` makes the
  report from them ([From Python](#from-python)). `train.py`'s augmentation
  plugins have no counterpart.
- The hyper-parameter search is a command of its own, `mic search`
  ([Searching for options](#searching-for-options)), with its own sampler and
  stopping rule where `train.py --optuna` uses Optuna's. It keeps its study in
  a JSON file in the study's folder; there is no database storage, and one
  process runs the trials one after another.
- `--weights FILE` instead of `--weights-path`, and no download: the `.pth`
  file torchvision publishes is read as it is. `--threads` (reader threads in
  the one process) instead of `--workers` (processes).
- Results are not `train.py`'s number for number: the random streams and the
  order of the draw are its own. What the two are held to is below: the time
  an epoch takes, and how good the trained network is.

**Speed.** Seconds per epoch on the CIFAR-100 test file: a training pass over
36,000 images (18,000 genuine samples of 50 classes and as many hard
negatives, 32 px stored) and a validation pass over 12,000, in mixed
precision on an RTX 4070, `train.py` with `--workers 4` and `mic` with
`--threads 4`. Writing the checkpoints is in neither figure:

| | ResNet-18, 96 px, batch 128 | ResNet-34, 96 px, batch 128 | ResNet-50, 96 px, batch 128 | ResNet-18, 224 px, batch 64 |
|---|---|---|---|---|
| `train.py`, Windows 11 | 5.2 | 7.9 | 12.6 | 25.0 |
| `mic train`, Windows 11 | 4.3 | 7.3 | 12.0 | 21.7 |
| `mic train`, AlmaLinux 8 (WSL 2) | 4.3 | 7.2 | 12.0 | 21.6 |

These are epochs after the first. The first epoch of `train.py` takes about
29 seconds longer while its worker processes start; the first epoch of `mic`
takes about half a second longer.

What steers a run adds little to a step. ResNet-18 at 96 px, on Windows:

| | Seconds per epoch |
|---|---|
| Plain | 4.3 |
| `--ema` | 4.4 |
| `--augment hflip --augment vflip` | 4.4 |
| `--augment rot90 --augment rotation` | 4.6 |
| All five | 4.7 |

ResNet-50 goes from 12.0 to 12.5 seconds with all five.

**Quality.** The same file and the same recipe in both trainers: ImageNet
weights, 96 px, 30 epochs, batch 128, `--lr 3e-4 --target-recall 0.8
--recall-agg harmonic --patience 0 --amp --seed 0`. `mic train` read the
`config.json` of the `train.py` runs as it was. Each run's checkpoint is scored
on the test split (12,000 images) at the threshold it carries:

| Test split | ResNet-18 | ResNet-34 | ResNet-50 |
|---|---|---|---|
| Harmonic recall, `train.py` | 0.805 | 0.812 | 0.816 |
| Harmonic recall, `mic train` | 0.798 | 0.805 | 0.798 |
| Hard negatives rejected, `train.py` | 0.267 | 0.544 | 0.806 |
| Hard negatives rejected, `mic train` | 0.300 | 0.574 | 0.873 |
| ROC area, genuine against hard negative, `train.py` | 0.930 | 0.934 | 0.955 |
| ROC area, genuine against hard negative, `mic train` | 0.929 | 0.934 | 0.953 |
| Minutes for the 30 epochs, `mic train` | 2.4 | 3.9 | 6.0 |

Both trainers set the threshold where validation recall is 0.80, so the two
rows that depend on it move against each other: a little less recall, more
hard negatives rejected. The ROC area does not depend on the threshold, and
the two trainers agree on it to 0.002. The `train.py` ResNet-50 column is that
run's checkpoint of epoch 16; the others are the best epoch of 30.

The same ResNet-18 run of `mic train` with steering options added, on the same
test split:

| Added to the recipe | Harmonic recall | Hard negatives rejected | ROC area |
|---|---|---|---|
| Nothing (the column above) | 0.798 | 0.300 | 0.929 |
| `--ema --augment hflip` | 0.804 | 0.670 | 0.939 |
| `--smart 3 --lr-cycle-epochs 10 --hn-alpha 0.05 --hn-alpha-end 0.25 --imbalance-ratio-start 1 --ema --augment hflip` | 0.810 | 0.595 | 0.927 |
| `--crt-epochs 3` | 0.798 | 0.300 | 0.929 |

Averaged weights with flips more than double the hard negatives rejected at
the same recall. The smart run stayed at a quarter of the pressure: with fifty
classes and a harmonic target, some class is always short of it, so rescue
never let the pressure rise again. The three re-training epochs did not rank
above the main run's best epoch, which therefore stands - the row repeats the
first, to the last digit.

### From Python

The programs in the root of the trainer's repository that are not the trainer
work on a `mic train` run as they do on a `train.py` run. Each takes a `.ckpt.h5` file
or a run directory (its newest `best_*` checkpoint); `checkpoints.py` tells
the two formats apart by the file's first bytes.

```sh
python report.py runs/r50 data.h5            # the PDF report and its figures
python evaluate.py runs/r50 data.h5          # the same numbers as mic evaluate, with plots
python inference.py runs/r50 scene.tif --gt gt.json
python curate.py data.h5 --rows runs/r50/mined_hard_negatives.csv
```

The report's page of mined hard negatives is made from
`mined_hard_negatives.csv`, the history from `metrics.csv` and
`class_thresholds.csv`, and the command line it prints is a `mic train` one.

`mic search` needs none of this. For a search under Optuna itself - its
samplers, its database storage - `mic_optuna.py` is the search `train.py
--optuna` was, with `mic train` doing every trial:

```sh
python mic_optuna.py 40 --out-dir runs/search -- data.h5 --amp --epochs 30 --arch resnet34
python mic_optuna.py 40 --space example_optuna_space.json --storage sqlite:///search.db -- data.h5 --amp
```

What follows the `--` is a `mic train` command line without `--out-dir`: the
options every trial shares. An option given there is pinned and leaves the
search space; a `--config` file there is merged with each trial's values. The
space is `train.py`'s (`--space FILE` for another, in the format of
`example_optuna_space.json`). Before the first trial the two ends of the space
go through `mic train --dry-run`, so that a space `mic` refuses is found in a
second, not after an hour. Each trial is a run directory `trial_NNN` under
`--out-dir`, with the options it was given beside it in
`trial_NNN.options.json`. After every epoch the driver reads the trial's
`metrics.csv` and reports the score to Optuna - the specificity when the
recall target is met, the recall minus one when it is not - and stops a trial
the median pruner gives up on (`--no-prune`, `--prune-warmup`). A trial `mic`
refuses or that crashes is recorded as failed and the search goes on. At the
end `trials.csv` lists every trial and `best_trial.json` names the best one,
with the command that repeats it.

`mic` is found through `--mic PATH`, the `MIC_EXE` environment variable, the
`PATH`, or `cpp/build/<preset>/` of the trainer's repository.

## Searching for options

```sh
mic search data.h5 --trials 40 --amp --epochs 30 --arch resnet34 --out-dir runs/search
mic search data.h5 --trials 60 --amp --epochs 30 --arch resnet34 --out-dir runs/search   # carry it on to 60
mic search data.h5 --trials 40 --space space.json --lr 3e-4 --amp --dry-run              # check it, train nothing
```

`mic search` trains a row of runs - trials - one after another in one process,
each with some of the options of `mic train` drawn from a search space, and
names the trial that came out best. Every option of `mic train` is taken and
then holds for every trial; one that is also in the space is pinned by it and
leaves the space.

**The space.** Without `--space`, six options are searched:

| Option | Drawn from |
|---|---|
| `lr` | 1e-5 to 1e-2, evenly in the logarithm |
| `weight_decay` | 1e-6 to 1e-2, evenly in the logarithm |
| `optimizer` | `adamw` or `sgd` |
| `focal_gamma` | 0.5 to 4 |
| `hn_alpha_end` | 0.1 to 1 |
| `recall_first` | unset, or a level 1 to 5 |

`--space FILE` gives another: a JSON object with an entry per option, named as
in a config file.

```json
{
  "lr":           {"type": "float", "low": 1e-5, "high": 1e-2, "log": true},
  "batch_size":   {"type": "int", "low": 32, "high": 128, "step": 32},
  "focal_gamma":  {"type": "float", "low": 0.5, "high": 4.0, "step": 0.5},
  "optimizer":    {"type": "categorical", "choices": ["adamw", "sgd"]},
  "recall_first": {"type": "categorical", "choices": [null, 1, 2, 3]},
  "augment":      {"type": "categorical", "choices": [[], ["hflip"], ["hflip", "vflip"]]}
}
```

A `float` or an `int` is drawn between `low` and `high`, both of which can
come up. `"log": true` draws evenly in the logarithm; `"step"` keeps to `low`,
`low + step`, and so on. A `categorical` takes one of its `choices`, each a
value the option takes in a config file; `null` leaves the option unset, and
unset it stays whatever a `--config` file says. Keys that start with `_` are
comments. The options that say where a run reads and writes (`h5`, `out_dir`,
`resume`, `config`, `dry_run`) cannot be searched. What sets an option, from
the strongest: the command line, the trial's draw, the `--config` file, the
default.

**What a trial scores.** At its best epoch: the share of hard negatives
rejected, when that epoch met the recall target; the recall minus one when it
did not. So every trial that met the target ranks above every trial that did
not, and those rank by how close they came. When the validation split has no
hard negatives there is no such share, and a trial that met the target scores
0.

**Where the points come from.** The first `--startup-trials` (10) are drawn at
random. From then on, for each option, the values of the best tenth of the
trials so far (at most 25) are modelled as one density and the values of the
rest as another; 24 candidates are drawn from the first, and the one where the
first most outweighs the second is taken (a tree-structured Parzen estimator,
the method Optuna uses by default). A draw depends on `--search-seed`, the
trial's number and the trials before it, and on nothing else.

**Stopping a trial.** After each epoch, the best score a trial has reached is
set against what the earlier trials had reached by the same epoch. Below their
median, the trial is stopped: its run ends as an early stop does, with its
files complete. This never happens in a trial's first `--prune-warmup` epochs
(3), nor before `--prune-startup` earlier trials (5) got as far.
`--no-prune` runs every trial to its end. A trial that was stopped still
counts when later points are drawn.

**Before the first trial** the corners of the space go through everything
`mic train --dry-run` checks - every number at its low end, then at its high
end, and every choice once - so a space `mic train` refuses is found in
seconds, not an hour in. With `--dry-run` the search stops there and writes
nothing.

**The study's folder** is `--out-dir`, or `runs/search_<local time>`:

| File | What it holds |
|---|---|
| `study.json` | The space, the options the trials share, and every trial: its values, its score after each epoch, how it ended. Rewritten after every trial |
| `trials.csv` | One line per trial: state (`complete`, `pruned`, `failed`), score, whether the target was met, recall, specificity, best epoch, epochs run, seconds, its values, its error |
| `best_trial.json` | The best trial that ran to its end: its values and scores, its checkpoint, and the `mic train` command that trains it again |
| `trial_NNN/` | The trial's run directory, as `mic train` writes it, without the `last_*` checkpoint - nobody resumes a trial. The weights stay for the best trial only; `--keep-checkpoints` keeps every trial's best checkpoint |
| `trial_NNN.log` | Everything the run printed. The console shows its epoch lines |

**Carrying a study on.** Given the `--out-dir` of an earlier search,
`mic search` carries that study on until it holds `--trials` trials. The
trials it holds are not run again, and the new ones are drawn from them just
as they would have been in one go. A trial the search was interrupted in is
run again from its start, at the point it had. The space must be the one the
study was started with - the same file, the same options pinned; other
options that differ from the earlier trials' are pointed out, since trials
are compared with each other. A folder that holds something other than a
study is refused: a search starts in a new or an empty folder.

**Trials that fail.** A trial `mic train` refuses - a combination of options
inside the space that does not go together - or one that breaks off, out of
memory say, is recorded as `failed` with the error, and the search goes on.
Five in a row end it.

**A measured search.** The CIFAR-100 test file, a ResNet-18 from torchvision's
`.pth` file at 96 pixels, the default space, on an RTX 4070:

```sh
mic search cifar100_hn50.h5 --trials 16 --epochs 6 --arch resnet18 --input-size 96 --batch-size 128 --amp --target-recall 0.8
```

```
trial 007: score -0.2043 (recall 0.7957, below the target), best epoch 5 of 6, 25 s - the best so far
trial 008: stopped after epoch 3, behind the earlier trials - score -0.8299 (recall 0.1701, below the target), 17 s
...
trial 014: score 0.2740 (recall 0.8001, specificity 0.2740), best epoch 4 of 6, 25 s - the best so far
trial 015: score -0.2048 (recall 0.7952, below the target), best epoch 5 of 6, 26 s
search done: 16 trials - 13 ran to their end, 3 stopped early, 0 failed
best: trial 014, score 0.2740 (recall 0.8001, specificity 0.2740), at its epoch 4
  focal_gamma 1.075, hn_alpha_end 0.3326, lr 0.0005816, optimizer adamw, recall_first 3, weight_decay 7.283e-06
```

It took 6 min 27 s, an epoch 4.3 s as in `mic train`, and left a folder of
44 MB. None of the ten random trials met the recall target in its six epochs;
two of the six drawn from them did. One search on one file: it shows the
search at work, not how much a search gains.

## Checkpoints

A checkpoint is one HDF5 file, readable with any HDF5 tool:

| In the file | What it holds |
|---|---|
| attributes `mic_format`, `mic_format_version` | `checkpoint` or `weights`, and 1 |
| `/meta` | One JSON string: network, class names, input size, epoch, threshold (global or per class), threshold floor, recall aggregate, confidence weighting, rescue settings. Keys `mic` does not know are kept when the file is rewritten |
| `/model/<name>` | One dataset per tensor, under torchvision's names (`layer1.0.conv1.weight`, ...) |
| `/selftest/input`, `/selftest/logits` | Optional: a small input and the output the network gave for it when the file was written |
| `/training/<name>` | Only in checkpoints of `mic train`. In `last_*`: the optimizer's state per parameter, the gradient scaler's, the miner's record of every hard negative and, with `--ema`, the trained weights as `raw.<name>` beside the averaged ones in `/model` - what `--resume` reads. A smart run's `cycle_best` and `milestone` hold the `raw.<name>` weights alone, for a rewind |

`.ckpt.h5` is a trained model. `.weights.h5` is a network alone: weights to
start training from, in `mic`'s own format. A PyTorch state dict (`.pth`)
serves the same purpose and needs no conversion
([Starting weights](#training)).

`mic train` writes checkpoints, each with a self-test. The Python trainer's
checkpoints - `.pt` files that hold a pickled dict of more than tensors - come
through the converter, which a person runs in the trainer's environment (it
needs torch, torchvision and h5py):

```sh
python cpp/tools/pt_to_mic.py checkpoint runs/my_run            # newest best_*.pt of a run
python cpp/tools/pt_to_mic.py checkpoint runs/my_run/best_x.pt  # one file
python cpp/tools/pt_to_mic.py weights resnet50-11ad3fa6.pth     # a .weights.h5 with a self-test
```

The converter stores a self-test: a seeded random input and the logits PyTorch
computed for it on the CPU. `mic ckptinfo FILE --verify` rebuilds the network
in C++ and compares. On the CPU the two agree exactly; on CUDA to about 2e-5.
This is how a conversion is known to be right before anything is scored. The
self-test in a checkpoint of `mic train` is the same thing with the logits the
training process computed, so it shows that the file gives back the network
that was trained.

A converted checkpoint can be evaluated but not resumed: the optimizer, miner
and controller state of the Python run are not carried over. Point `mic` at a
`.pt` file or an unconverted run directory and it says so and names the
command above. It does not run it.

## Evaluating

```sh
mic evaluate runs/my_run data.h5                 # the test split, on the GPU if there is one
mic evaluate runs/my_run data.h5 --split validate --amp --out-dir runs/my_run/eval_val
```

The threshold was chosen on the validation split during training and travels
in the checkpoint. It is never re-tuned here. Written to
`<checkpoint's directory>/eval_<split>` unless `--out-dir` says otherwise:

| File | What it holds |
|---|---|
| `report.txt` | The summary `evaluate.py` writes, line for line, without its two lines about figures |
| `confusion.csv` | The confusion matrix, rows = true class |
| `metrics.json` | Everything in the report as numbers, plus calibration bins, per-class ROC areas and the inference speed |
| `predictions.h5` | Per sample: file row, label, decision and all class probabilities, so Python can draw figures without running the network again |

Preprocessing runs on the device: the stored bytes are copied over, then
scaled, resized and normalised there. With CUDA, `--amp` runs the network in
mixed precision; the default is full precision, as in `evaluate.py`.

On CUDA these forward-only passes run channels-last, the network's weights
and its input both. cuDNN is 10 to 40 % faster that way for the three
networks, most in mixed precision. Training is the other way round - its
backward pass is several times slower channels-last on torch 2.15 - so the
layout is chosen per kind of pass, not once for the program.

**One difference from `evaluate.py`.** When a file stores uint8 images at a
size other than the model's input size, `dataset.py` resizes them as uint8 and
rounds each pixel to a whole grey level; `mic` resizes in floating point and
does not round. Pixels differ by up to one grey level. On the CIFAR-100 test
file (32 px stored, 96 px input) that moved 10 of 2,000 decisions; with the
rounding taken out of the Python side the two agree to 5e-6 with no decision
changed. For every other kind of file (uint8 at the native size, uint16,
float) the two agree to rounding error, and the reports are identical.

Images per second on the CIFAR-100 test split (12,000 images, 32 px stored,
resized to 96 px, batch 64, RTX 4070), reading, preprocessing and copying the
scores back included:

| | ResNet-18 | ResNet-34 | ResNet-50 |
|---|---|---|---|
| `mic evaluate`, Windows 11 | 12,700 | 7,000 | 5,500 |
| `mic evaluate --amp`, Windows 11 | 19,100 | 13,700 | 10,000 |
| `mic evaluate`, AlmaLinux 8 (WSL 2) | 12,800 | 7,200 | 5,500 |
| `mic evaluate --amp`, AlmaLinux 8 (WSL 2) | 19,000 | 13,600 | 10,000 |
| `evaluate.py`, Windows 11 (`--workers 0`, its default) | 2,800 | 2,200 | 2,100 |
| the same in mixed precision | 2,600 | 2,400 | 2,400 |
| `evaluate.py --workers 4`, Windows 11 | 820 | 690 | 770 |

The Python rows are limited by per-image preprocessing on one CPU core, which
is why the three networks score alike; with four workers, starting the worker
processes costs more than this small split takes to read.

## Inference on whole images

```sh
mic infer runs/my_run scenes/ --window-width 64 --window-height 64 --stride-x 32
mic infer runs/my_run a.tif b.png --window-width 64 --window-height 64 --stride-x 32 \
    --gt labels.json --out-dir runs/my_run/infer
```

Every image is cut into windows of the given size, row by row, `--stride-x`
apart and `--stride-y` down (the same unless given). The last row and column
are pulled inward so that the right and bottom edges are covered, and an image
smaller than the window is one window of its own size. Each window goes
through the network with the preprocessing of a dataset row of that size, and
is a detection when the threshold stored in the checkpoint accepts it as a
genuine class. Directories are scanned for `.bmp .jpeg .jpg .png .tif .tiff`,
their top level only unless `-r` is given.

Images are read in C++. What a file is comes from its first bytes, not from
its name:

| Format | Read with | What comes out |
|---|---|---|
| PNG, BMP | stb_image | 8-bit or 16-bit, grey or colour, alpha as one more band; palettes expanded to colour |
| JPEG | libjpeg-turbo | 8-bit grey or RGB (CMYK files through stb_image) |
| TIFF, GeoTIFF, BigTIFF | libtiff | Strips or tiles, chunky or planar, any number of bands; 8-bit and 16-bit integers (deeper ones clipped to 0..65535) and 32- or 64-bit floats (as float32); LZW, Deflate, PackBits, JPEG and Zstandard compression. Palette, bilevel and CMYK files come out as 8-bit RGB. Georeferencing is not read |

For a three-channel checkpoint (one trained on one-band or three-band files)
alpha is dropped and a single band is repeated to three on the device.
`--grayscale` turns colour into ITU-R 601 luma first, for models trained on
one-band snippets. A checkpoint of any other band count takes images with
exactly that many bands.

`--gt FILE` takes a GeoLabeller export (`{"images": [{"name", "path",
"original_width", "original_height", "labels": [{"id", "class_name", "pixel_x",
"pixel_y"}]}]}`). Images are matched to its entries by file name. A point is
hit when an accepted window of its class contains it; an accepted window
holding no point of its class is a false-positive window.

Written to `--out-dir`, or to `inference_<UTC time>` in the working directory:

| File | What it holds |
|---|---|
| `detections.csv` | Every accepted window: image, x, y, w, h, class, score (1 - P(hard_negative)) |
| `gt_results.csv` | With `--gt`: every labelled point in pixels, hit or missed, and the best score among the windows that hit it |
| `summary.json` | The run's settings, one entry per image, and with `--gt` the analytics over every window of the labelled images: false positives per image, specificity at 85/90/95/98 % recall, per-class counts and ROC areas, window-level confusion matrices |
| `windows.h5` | Position and class probabilities of every window of the images with ground truth (`--windows all`: of every image; `--windows none`: not written), so Python can draw overlays and figures without running the network again |

The PDF report and the overlay images of `inference.py` are figures and stay in
Python. Mixed precision is on by default on CUDA, as in `inference.py`;
`--no-amp` turns it off. The images are read on up to four threads, a few
ahead of the one being scored, and scored in the order they were named: on
sixteen PNG scenes of 2500 x 2500 that takes `mic infer` from 4.8 s to 3.0 s
on an RTX 4070.

**Against `inference.py`.** On the test scenes `mic infer` prints the lines
`inference.py` prints and writes the same detections and ground-truth results
(the uint8 resize rounding described under Evaluating applies here too, when
the windows are not the model's input size). Where the two differ:

- 16-bit and float colour images, and images of more than three bands, are
  read at full depth, with no GDAL or rasterio. Pillow, which `inference.py`
  reads three-channel inputs with, reduces 16-bit colour to 8 bits.
- Ground-truth names are compared without case for ASCII letters only, and
  directory listings are sorted by byte; Python lower-cases all of Unicode.
- An image that cannot be read stops the run with an error naming it, and
  nothing is written.

Windows per second over one 4096x3072 RGB scene (48,705 windows of 32 px,
16 px apart, resized to 96 px, batch 64, RTX 4070). Cutting the windows, the
transfer, preprocessing, the network and the copy back are in the figure, and
so is the first batch's warm-up:

| | ResNet-18 | ResNet-34 | ResNet-50 |
|---|---|---|---|
| `mic infer`, Windows 11 | 27,700 | 18,000 | 12,000 |
| `mic infer --no-amp`, Windows 11 | 14,900 | 7,700 | 5,900 |
| `mic infer`, AlmaLinux 8 (WSL 2) | 27,800 | 17,800 | 12,000 |
| `mic infer --no-amp`, AlmaLinux 8 (WSL 2) | 14,900 | 7,700 | 5,900 |
| `inference.py`, Windows 11 | 19,500 | 12,800 | 9,600 |
| `inference.py --no-amp`, Windows 11 | 13,600 | 7,100 | 5,600 |

`inference.py` already ships each batch of windows to the GPU as stored bytes
and preprocesses there, so the two are close in full precision. The rest of the
difference is the memory layout the network runs in (see Evaluating).

## The detection cascade

`mic infer` slides one classifier over every window of an image. The cascade
finds objects in whole images with two networks instead: a detector that
marks where it thinks an object's centre is, tuned to miss as few as it can,
and a classifier - `mic train`, unchanged - that accepts or rejects a chip
cut round each mark. Both learn from a GeoLabeller project whose images are
fully labelled with points. [cascade.md](cascade.md) is the specification:
every rule below is stated there exactly.

```sh
mic detect-train survey.geolabel --metres 12 --pixels 24 --out-dir det
mic detect-mine survey.geolabel --detector det/detector.h5 --out chips.h5
mic train chips.h5 --out-dir cls
mic detect --detector det/detector.h5 --classifier cls --project survey.geolabel --split test
mic detect --detector det/detector.h5 --classifier cls new_scenes/ --gsd 0.5
```

| Step | What it does | What it writes |
|---|---|---|
| `detect-train` | Splits the project's images into train, validate and test as wholes, and resamples each so that `--metres` of ground is `--pixels` pixels. Trains a CenterNet - a heat map of object centres a quarter of the image's size, one map a class, and an offset within each cell - on tiles of the train images, half of them centred near labels. After each epoch it runs over the validation images and keeps the best epoch: one that reaches `--recall-target` (0.98) of the validation objects with the fewest false alarms, or, while none does, the one that finds the most. The threshold is the highest score at which the target is reached, or the floor when it is not | `detector.h5` (the best epoch), `detector_last.h5`, `metrics.csv`, `splits.json`, `config.json` |
| `detect-mine` | Runs the detector over every image of the project at `--threshold` (0.1, below the detector's own so that the classifier sees its near misses) and matches its proposals to the labels | A dataset file in `mic`'s format: a chip of every object found, of every mistake (as `hard_negative`) and of every object missed, with each image's split, and where each chip came from |
| `train` | `mic train`, as for any dataset file | A classifier's run directory |
| `detect` | The detector's proposals, a chip cut round each, and the classifier's verdict on it by its checkpoint's thresholds | `detections.json`: each accepted proposal's position, class, the detector's and the classifier's scores; `--keep-rejected` adds the rest. With a project, the summary says what the detector alone and the cascade found and missed |

Two rules keep the classifier's chips honest. The detector often puts more
than one peak on an object; of proposals within `--suppress-metres` (the
object's size) of each other on the ground, only the highest is kept. And a
proposal that found no object but lies within `--object-metres` of a label
is not mined as a hard negative: it sits on an object, off its centre, and a
chip of it would teach the classifier to reject the objects themselves.

Images are read as `mic infer` reads them, with libtiff for (Geo)TIFFs and
nothing for map projections: the ground an image covers comes from the
project (GeoLabeller's geodesic size, or the pixel size of a UTM affine), or
from `--gsd`. 16-bit and float images are stretched to bytes from their 2nd
to their 98th percentile, band by band. A project's image that is not where
it says is looked for beside the project and in each `--images` folder, by
its file name; two images found as one file that way are refused.

Each command finds what would stop it before its long pass, not after: the
images that are not there, and an `--out` or `--out-dir` whose folder cannot
be made (it is made first, and taken away again if the run stops). When the
images that validate hold no label, `detect-train` chooses the threshold and
the best epoch on the train images, and says so. `--tile 32` needs
`--batch-size` 2 or more.

On CUDA the three commands run their networks in mixed precision, with the
losses and the scores in single precision; `--no-amp` turns it off. A
ResNet-18 detector on tiles of 256 pixels trains 1.6 times as fast with it
(72 batches of 16 in 1.4 s against 2.3 s on an RTX 4070), to the same recall
and average precision. The three commands read the images on up to four
threads, a few ahead of the one the network is on, and always in the
project's order. `detect-mine` cuts the chips while each image is in memory
and keeps them in `<out>.chips.tmp` beside the dataset until its last step.

On the tests' project - 12 RGB scenes of about 120 m square at 0.4 to 0.6 m a
pixel, each with 9 objects of three classes and 4 unlabelled look-alikes -
with the `tiny` networks from random weights, on the CPU with four threads
(Windows 11, the desktop of the timings under Tests):

| Step | Options | Seconds | Result |
|---|---|---|---|
| `detect-train` | `--object-metres 8 --tile 128 --epochs 60 --batch-size 4 --lr 2e-3` | 11.1 | best epoch 40: all 18 validation objects found, average precision 0.91; the 0.98 recall target is reached at 0.1252, the threshold, with 1.5 false alarms an image |
| `detect-mine` | | 0.1 | 146 chips: 101 objects found, 7 missed, 38 mistakes as hard negatives; 12 proposals left out as lying on an object |
| `train` | `--input-size 32 --epochs 20 --augment hflip --augment vflip --augment rot90` | 2.6 | validation recall 1.0, specificity 0.5 (3 of 6 hard negatives rejected) |
| `detect` on the 2 test scenes | | 0.1 | detector alone: 17 of 18 objects, 2.5 false alarms an image; cascade: 17 of 18, 1.5 |
| `detect --threshold 0.05` | | 0.1 | detector alone: 17 of 18 objects, 9.5 false alarms an image; cascade: 17 of 18, 3.0 |

The `cascade_pipeline` test runs exactly this, and holds each step to bounds
looser than these numbers: a network this small, trained this briefly, comes
out differently for another seed, and for another platform's arithmetic.
Over seeds 0 to 6 the detector's validation AP ranged from 0.91 to 1.0; at
the floor it found 16 to 18 of the 18 test objects with 4 to 15 false alarms
an image, and the cascade kept all but at most 2 of those finds and 0 to 3 of
the false alarms. Small objects train less steadily. CenterNet's rule gives
an object 3 cells across or less (12 pixels at the stride of 4) a Gaussian of
radius 0, a single hot cell. At the objects' true size, 6 m, and 40 epochs,
the AP over seeds 0 to 6 ranged from 0.09 to 1.0; with 60 epochs, over seeds 1
to 6, from 0.88 to 1.0. More epochs, or a larger `--object-metres`, steady it.

## Tests

```sh
ctest --test-dir build/<preset>
```

Everything is C++ and nothing runs Python. `ctest` first runs
`make_fixtures`, which writes the files the tests read, and then the fifteen
tests.

`mic_make_fixtures DIR` writes every file a test reads and, beside it, what
the test must find there. `ctest` gives it `build/<preset>/test-fixtures`;
`-DMIC_TEST_FIXTURES=<dir>` points elsewhere, and `-DMIC_BUILD_TESTS=OFF`
leaves the tests out. A full set is 280 MB, most of it the weights of a
ResNet-18 and a ResNet-50, and takes 20 to 40 s to write (see below). A
directory that already holds what this build of the program writes is left
alone: `--force` writes it again, and naming groups writes only those.

The answers come from `tests/kit`, which shares no code with `src/` but the
HDF5 handles. The kit is plain where `mic` is quick: it loops where `mic`
calls a library, tries every cut where `mic` sorts, and runs its resize and
its ResNet in double precision. A test that checked `mic` against itself would
pass whatever `mic` did.

| Group | What it writes |
|---|---|
| `datasets` | 21 valid dataset files, written through the HDF5 C API with h5py's conventions: every image dtype and band count, contiguous, chunked, gzip, shuffle, Fletcher-32, LZF, big-endian, another writer's column types, one without a test split, one of five rows, one with everything a writer may add around the snippets (per-image datasets of every element type, a mask table, groups, attributes), references and soft links. 16 files that each break one rule of [h5_format.md](h5_format.md), and 6 valid files `mic optimize-h5` must still refuse. `expected.json` holds what `mic validate` must report for each, with checksums worked out from the arrays written. |
| `metrics` | 55 cases of softmax outputs and labels (random, heavily tied, weighted by the labeller's confidence, with populations missing) and what every metric gives for them. |
| `detect` | 7 sliding-window cases (52 images, 1050 windows of made-up probabilities, GeoLabeller ground truth) and for each the window grid, the decisions, the ground-truth scores and the analytics. |
| `images` | 33 image files in every form a scene comes in (PNG from 1 to 16 bits with palettes and transparency, BMP, JPEG, TIFF), with the pixels a reader must return and the scene a model is given; and 3 files that are not images. |
| `train` | `train_mined.h5`, whose training split is nearly all hard negatives, 12 of them planted look-alikes that the miner must find. |
| `torch` | A ResNet-18 as torchvision initialises it, saved as a PyTorch state dict through LibTorch and as a weights file with a self-test; and the eight small PyTorch files of [tests/data/torch](tests/data/torch/README.md), which only Python can write and which are kept in the repository. |
| `models` | Five small networks trained by `mic train` on datasets they can learn, a few seconds each: ResNet-18, ResNet-50 and `tiny`; RGB, grey and four bands; uint8, uint16, float16 and float32; native and resized inputs; per-class thresholds, confidence weights and class rescue. Each checkpoint carries a self-test whose logits the kit's own network computed from real test rows. For `mic infer`, scenes tiled from test snippets in PNG, TIFF and BMP, with ground truth. This is the one group that runs `mic`: the networks are inputs to the tests, and the answers about them are still the kit's. |
| `preprocess` | 144 batches of stored images, each with the tensor preprocessing must make of it: every pixel type and band count; enlarged, reduced, along one axis or not resized; with and without ImageNet normalisation. |
| `cascade` | Two GeoLabeller projects and their GeoTIFFs. `learn`: 12 RGB scenes with 9 labelled objects of three classes each, 4 unlabelled look-alikes, and labels `mic` must leave out (rejected, of a class the project does not list), drawn for the cascade to learn in seconds. `edge`: 20 small images, one for each way an image is found (as named, under the project's folder, by name beside it, in an `--images` folder), each source of its ground (geodesic size, UTM affine north and south, `--gsd` for the rest), 16-bit and float pixels, labels as fractions and as pixels. Two projects `mic` must refuse. `cascade_cases`: what the stretch, the splits, the Gaussian radius, chips, the detector's targets, its proposals and their thinning, matching, the numbers at every threshold and mining give for made-up inputs. |

| Test | What it checks |
|---|---|
| `h5` | The HDF5 layer. LZF: hand-made streams in every form the format has, sixty buffers through a compressor written in the test and back, malformed streams, the kit's LZF files read against its checksums, and files with a damaged chunk, which must fail with an error. The chunks `mic` decodes itself: shuffle and LZF on buffers built in the test, whole and with stages left out, and what is not a chunk refused; then files of one image to a chunk under gzip, shuffle and no filter in four pixel types, read by their chunks with no image through the library, the same through it, and on four threads at once; a checksum filter, several images to a chunk and big-endian values left to the library; a damaged chunk refused in the library's words with the rows around it intact; a chunk never written read as the fill value. The room a file's decompressed chunks get, by the rule. Datasets written in pieces, and rows, attributes and whole objects carried between files for every element type; an attribute stored as an array where one value is expected, refused. |
| `loader` | Every batch byte for byte against a plain read, an epoch abandoned at each of its batches, a read error on a worker thread, destruction mid-epoch, caller-supplied buffers. |
| `metrics` | Threshold sweep, per-class thresholds, recall aggregates, specificity, ROC area, calibration and confidence weights on the 55 cases: every decision exactly, every fraction to a few units in the last place. |
| `checkpoint` | The five checkpoints `mic train` wrote, read against the kit's own reading of them: the metadata, every tensor, the parameter count. Files written and read back, every malformed file refused with its message, run-directory lookup, the converter named for a run that holds only a PyTorch file. |
| `image` | The image reader: the 33 files pixel for pixel (JPEG within the error its encoder and decoder make, CMYK within a few levels), about thirty TIFFs the test writes itself with libtiff in the forms it has not seen yet (tiles, separate planes, up to eight bands, signed and 32/64-bit samples, floats, min-is-white, BigTIFF, Zstandard), files that are not images, a JPEG cut short, names outside ASCII, and how a scene is fitted to a model's bands. |
| `detect` | Window grids, decisions, detections, ground-truth scoring and the analytics over all windows on the 7 cases, scores and thresholds exactly; ground-truth files that are broken, empty or ambiguous. |
| `cascade` | The cascade's rules against the kit's: both projects read (each image's file, labels, counts left out, ground, resampled size at five scales, the resampled image and its labels), the refusals, the stretch of 16-bit and float bands (and its two percentiles, found without sorting the band, against a full sort for 16 sizes of band and five spreads of values, NaN among them), 23 split draws, the Gaussian radius, chips mirrored past the edges, the detector's targets, proposals decoded and thinned, what each proposal finds, recall, false alarms and average precision at every threshold, the threshold for a recall target, and the rows mining makes - positions and pixels exactly. A training tile cut at seven places under each of the eight symmetries, for one, three and four bands, against the rule pixel by pixel. The images read ahead on 0, 1, 3 and 64 threads: handed out in the project's order, an image that is not there refused at its own place with the ones after it still read. Nothing trains. |
| `engine` | Preprocessing on the 144 cases in both memory layouts, against the kit's resize. Weights loaded into the C++ networks, and the probabilities of the five networks against the kit's network, on the CPU and on CUDA. PyTorch state dicts through `mic`'s own reader: the ResNet-18 file against the kit's weights file of the same tensors bit for bit, the small files' values by formula under the three pickle protocols, files written by LibTorch's pickler for the three architectures (also with a `module.` prefix, nested in a dict, under a name outside ASCII), and fifteen files refused, each by name - six of them made in the test by writing a good archive anew with a change: the mark of a big-endian machine, two tensors under one name beside the same two under two names, and three that no pickler writes - lists nested 200,000 deep, a tensor rebuilt through as many functions, a tensor longer than its data. The focal loss against its formula worked in double precision for every option, and at logits of +-200; the SGD stepper against LibTorch's own; AdamW and SGD rebuilt from their saved state carrying on bit for bit; the gradient scaler put back. The augmentations against flips and quarter turns made the plain way: rotations by 0, 90, 180 and 270 degrees, a plane turned by 30 degrees on an input that is not square, angles on both sides of zero, how often each is chosen, untouched samples bit for bit, the same choices for the same seed, epoch and batch. A trainer's averaged weights against the update rule step by step, a frozen backbone, a fresh final layer, a reset optimizer, and the weighted loss against the samples' own losses. The cascade's detector: its layers by name, the heat head's starting prior, an image padded to a multiple of 32, one band and four, a classifier's weights in its backbone, and training steps that must lower both losses; in mixed precision on CUDA, answers within a hundredth of the float32 ones and thirty steps that still lower the loss. cuDNN's timing of its algorithms: on inside its guard and nowhere else, and off once a trainer has run. `mic_engine_test DIR SECTION` runs one section. |
| `fixtures` | The command line in-process: `mic validate` and `mic readbench` over every dataset file. Counts, image format and checksums must be the kit's through both read paths and several thread and batch settings, and every broken file must be refused with its message. |
| `evaluate` | The command line in-process: `mic ckptinfo --verify` and `mic evaluate` over the five networks. The self-test rows must get the probabilities of the kit's network, which covers the whole path from the file to the softmax; every decision, the confusion matrix, recalls, specificity, ROC areas, calibration and recall by confidence must be what the kit works out from the probabilities `mic` wrote. On CUDA the same, in full and mixed precision, with the probabilities held to looser bounds. Then the options and eight refusals (wrong classes, wrong bands, a weights file, an unconverted run, ...). |
| `infer` | The command line in-process: `mic infer` over the scenes of the model cases, with their ground truth. The window grid, decisions, detections, ground-truth scores and analytics must be what the kit works out from the window probabilities `mic` wrote. A window that lies exactly on a snippet must get the probabilities `mic evaluate` gives that row, and for the `tiny` network a few windows straddling snippets those of the kit's network. The two networks no scene file can hold (float pixels, four bands) run over a TIFF mosaic of their snippets. Then `--grayscale`, the options (directories, `-r` and the order it lists files in, `--windows`, the default output directory) and the refusals, an output folder that cannot be made among them, found before an image is scored. |
| `train` | The parts first: the random generator against its published values, the miner, the capped and the class-balanced draw (budgets, the random share, repeated classes, the same draw for the same seed on every platform), a draw turned into rows, labels and loss weights, the learning-rate schedule, the controller through scripted cycles (every decision, the snapshots it keeps, class rescue, its record written and read back from the start, the middle of a cycle and the ceiling), the two ends of the pressure, the option table with the `--smart` and `--recall-first` presets, config files. Then `mic train` in-process, about 125 short runs on the CPU, nearly all of the `tiny` network: everything a run prints and writes, `result.json` against the run's own files, a dry run that must write nothing, the checkpoints through `mic ckptinfo --verify` and `mic evaluate`, a network that learns its dataset (its validation ROC area well above the first epoch's), the planted look-alikes at the head of the mined list, a run stopped and resumed against the same run left alone (logs, mined list, weights and optimizer state identical), a run resumed from a checkpoint older than its logs (the later lines dropped, the files ahead of it put aside), starting weights (a file, a PyTorch state dict, a checkpoint, the order of the lookup, four bands, the bias, and one short ResNet-18 run from a PyTorch state dict whose every kernel must be the kit's weights file's), every loss option moving the first epoch's loss the way it should, per-class thresholds, SGD, config precedence and a `train.py` config, early stopping replayed from the run's own log. Then what steers a run: the ramp and a smart run replayed from their own logs by a controller in the test (the rate, pressure, loss weight, ratio and event of every epoch), a rewind to the milestone and the ceiling after it, class rescue reaching the loss weights and the draw, averaged weights in validation and in the checkpoints, a frozen backbone whose weights must not move and must move once released, classifier re-training in each of its forms (the checkpoint it starts on, a new optimizer, the class weights, logit offset, mined draw and averaging it puts aside, its own rate, a fresh final layer, done again after another main epoch), augmentations, and confidence weights from the file's column - all but the last also stopped and resumed against the run left alone. About 67 refusals, each of which must leave nothing behind. On CUDA: mixed precision, the scaler in the checkpoint, a resume, and a smart run with averaging, augmentations and re-training at once. The counts, class names and planted rows the runs are held to are read from the kit's `model_cases.json` and `train_cases.json`. `mic_train_test DIR SECTION...` runs those sections. |
| `search` | The parts first: the space file (what it may say, read back as written, 34 refusals), draws before any trial has scored (in range, on the steps, the end values as often as the others, evenly in the logarithm, the same for the same seed and trial), draws once trials have scored (on functions with a known best point they gather round it - a number, a logarithmic one, a choice, stepped whole numbers, all four at once - and beat random draws; the best tenth of the trials lead the draw, whatever order they ran in, and never more than 25 of them), the stopping rule case by case. Then the hook a run offers a search, through `train::run` itself: every epoch reported as `metrics.csv` has it, a run stopped where it is told with its files complete and the epochs before it unchanged, no checkpoint to resume from, classifier re-training left out. Then `mic search` in-process on the CPU. A study over a learning rate that learns and one that does not, in an order that forces a stop whichever way they differ: every draw must be the sampler's for the study's own record and every stop the rule's for its own scores, the folders, logs and tables the ones the record names, the weights kept for the best trial alone. A study whose scores are fixed by its options, so that which trials are stopped, and after which epoch, is known beforehand: two of six are, the stopped ones count when the next point is drawn, and `--no-prune`, `--prune-warmup` and `--prune-startup` each change the outcome as they should; a trial of a study carried on is stopped by the scores of the trials before it, read back from the study file. A study run in two goes against the sampler, the command it names for the best trial run and compared, a trial the search was stopped in run again at the point the record holds for it, study files it did not write refused and left alone. What wins between command line, space, config file and defaults; trials that fail, and five in a row; about thirty refusals, none of which leaves a folder; `--dry-run`. `mic_search_test DIR SECTION` runs one section. |
| `optimize` | The command line in-process: `mic optimize-h5` over every valid dataset file, plain and with `--drop-removed --sort-split`. The output must hold the rows, counts and image checksum the kit computed for the input, read straight from the file, and everything else in the input is walked and looked up in the output. Twenty sets of options, dataset by dataset; resized images against the kit's resize, rounded as their type is, on the CPU and on CUDA. Then gzip, sizes, names outside ASCII, the `.part` file, and about forty refusals, each of which must leave nothing behind. |
| `cascade_pipeline` | The cascade end to end, in-process on the CPU: `mic detect-train` refusing the kit's two projects, six bad `--split` values and a bad `--tile`; a dry run over the `edge` project, which must find every image and report its resampled size. Then the `learn` project through `detect-train`, `detect-mine`, `train` and `detect`: the files each leaves, the splits the kit gives, a detector that finds at least 80 % of the validation objects with an average precision of 0.5 or more, a mined file `mic validate` accepts with every labelled object in it once, `detections.json` rounded as GeoLabeller rounds and holding what the summary counts. At the floor, a detector that finds at least 14 of the 18 test objects, and a cascade that keeps all but at most 3 of those and at most half of its false alarms. Detector and classifier files each refused where the other belongs. Projects out of the ordinary: validation images without a label (the train images choose the threshold, with a warning), two images found as one file, and `--tile 32` with a batch of one. What stops `detect-mine` and `detect` is found before the detector runs: an output that cannot be written, an image that is not there - and the files of the run before are left as they were. `detect-mine` leaves `chips.h5` with nothing beside it, and stopped by an image it cannot read it leaves no folder at all. |

A whole `ctest` run, with the test files written afresh, takes about two
minutes on Windows and under a minute on Linux, on a desktop with 20 hardware
threads and an RTX 4070; a CUDA build adds 20 to 30 s for the same checks on
the GPU. Writing the files is 40 s of that on Windows and 20 s on Linux,
most of it training the ResNet-50 case, and a build whose files are already
written skips it. The longest tests are `train` (40 s on Windows, 12 s on
Linux), `engine` (15 s and 5 s) and `cascade_pipeline` (15 s and 4 s).
`train`, `search` and `cascade_pipeline` run LibTorch on two threads, one and
four: their networks are too small to share among more, and a larger pool
spends its time handing work between threads.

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

## Layout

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
tools/         pt_to_mic.py, the checkpoint converter (Python, run by hand)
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
