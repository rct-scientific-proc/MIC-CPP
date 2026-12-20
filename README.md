# mic - C++ port

A command-line port of the MIC trainer to C++20 on LibTorch, built with CMake
and vcpkg. `mic` trains ResNet classifiers on HDF5 files of image snippets:
reach a recall target on the genuine classes, then reject as many hard
negatives as that recall allows. It scores a trained network on a dataset
split, slides it over whole images, and finds objects in whole images with a
two-stage detection cascade.

Nothing here runs Python: not `mic`, not the build, not the tests. `mic`
starts no other program and downloads nothing; it trains from the ImageNet
weights as PyTorch publishes them, and it searches for hyper-parameters
itself. `mic` and the Python trainer are two programs, and neither needs the
other. Reports and figures stay in Python, in the trainer's own repository,
whose programs read what `mic` writes ([docs/python.md](docs/python.md)).

**Status: phase 10.** Everything below is in place, and builds and passes its
tests on Windows and on Linux, with CUDA and on the CPU alone.

## What it does

| | In short | Described in |
|---|---|---|
| Dataset files | A file is checked against the format, read in batches by worker threads - straight from the file where its layout allows - and rewritten into the layout that loads fastest. | [datasets.md](docs/datasets.md), [h5_format.md](docs/h5_format.md) |
| Training | Each epoch draws every genuine sample and the hard negatives the network finds hardest, trains under the focal loss, and sets the threshold where validation recall meets the target. Runs are checkpointed and resumed, and can be steered: a controller for the learning rate and the pressure from the hard negatives, class rescue, averaged weights, a frozen backbone, classifier re-training, confidence weights, flips and rotations. | [training.md](docs/training.md) |
| Search | Many runs with options drawn from a search space, at random first and then where earlier runs scored well; the ones that fall behind are stopped. | [search.md](docs/search.md) |
| Checkpoints | A trained model is one HDF5 file that carries its classes, its threshold and a self-test. PyTorch state dicts (`.pth`) are read as they are, with no code from the file run. | [checkpoints.md](docs/checkpoints.md) |
| Evaluation | A checkpoint scored on one split at the threshold stored in it: report, confusion matrix, metrics, per-sample predictions. | [evaluation.md](docs/evaluation.md) |
| Inference | A window slid over whole images (PNG, JPEG, BMP, TIFF), the accepted windows written out and scored against GeoLabeller ground truth. | [inference.md](docs/inference.md) |
| Detection cascade | For whole images labelled in GeoLabeller: a detector proposes places, its proposals are mined into a dataset `mic train` learns to accept or reject, and the two together write the file GeoLabeller's Model Review opens. | [cascade.md](docs/cascade.md) |

## Commands

| Command | What it does |
|---|---|
| `mic info`, `mic bench` | The library versions the build runs on; synthetic training steps, timed |
| `mic h5info`, `mic validate`, `mic readbench` | What an HDF5 file holds; a dataset file checked and summarised; reading it timed |
| `mic optimize-h5` | A dataset file rewritten into the layout that loads fastest, optionally resized |
| `mic train` | A classifier trained on a dataset file |
| `mic search` | A hyper-parameter search over `mic train` runs |
| `mic ckptinfo` | What a checkpoint or weights file holds, and whether it gives back its network |
| `mic evaluate` | A checkpoint scored on a dataset split |
| `mic infer` | A checkpoint slid over whole images |
| `mic detect-train`, `mic detect-mine`, `mic detect` | The detection cascade: train the detector, mine chips for the classifier, run both |

`mic COMMAND --help` lists every option with its default.
[docs/commands.md](docs/commands.md) has every command with its main options
on one page.

## Getting started

### Build

Windows, from an "x64 Native Tools Command Prompt", with Visual Studio's C++
workload and vcpkg:

```bat
set VCPKG_ROOT=C:\vcpkg
cmake --preset windows-release
cmake --build build/windows-release
build\windows-release\mic.cmd info
```

Linux (RHEL 8 and compatible), with the gcc 13 toolset and vcpkg:

```sh
export VCPKG_ROOT=~/vcpkg
source /opt/rh/gcc-toolset-13/enable
cmake --preset linux-release
cmake --build build/linux-release
build/linux-release/mic info
```

The first configure downloads LibTorch and builds the other libraries from
source; all of it is cached after that. `windows-release-cpu` and
`linux-release-cpu` build without CUDA. The packages to install first, the
CUDA toolkit, the caches and a folder that runs on another machine are in
[docs/building.md](docs/building.md).

### A classifier from a dataset file

```sh
mic validate data.h5                        # check the file, count its splits
mic optimize-h5 data.h5 fast.h5             # the layout that loads fastest
mic train fast.h5 --amp --out-dir runs/a    # ResNet-18 at 224 px
mic evaluate runs/a fast.h5                 # the test split, at the checkpoint's threshold
mic infer runs/a scenes/ --window-width 64 --window-height 64 --stride-x 32
```

`mic train` starts from torchvision's ImageNet weights, which it looks for in
the folder `MIC_WEIGHTS_DIR` names and in `./weights`; `--no-pretrained`
starts from random weights instead
([Starting weights](docs/training.md#starting-weights)).

### Objects in whole images

```sh
mic detect-train survey.geolabel --metres 12 --pixels 24 --out-dir det
mic detect-mine survey.geolabel --detector det/detector.h5 --out chips.h5
mic train chips.h5 --out-dir cls
mic detect --detector det/detector.h5 --classifier cls --project survey.geolabel --split test
mic detect --detector det/detector.h5 --classifier cls new_scenes/ --gsd 0.5
```

`mic infer` slides one classifier over every window of an image. The cascade
uses two networks instead: a detector that marks where it thinks an object's
centre is, tuned to miss as few as it can, and a classifier - `mic train`,
unchanged - that accepts or rejects a chip cut round each mark. Both learn
from a GeoLabeller project whose images are fully labelled with points
([docs/cascade.md](docs/cascade.md)). Which images train, validate and test
is the project's to say: groups given a set in GeoLabeller (Train, Validate,
Test) are followed, and images in no set are left out. A project that names
no set has its images dealt 70/15/15 at random
([Splits](docs/cascade.md#splits)).

## Documentation

| Document | What is in it |
|---|---|
| [building.md](docs/building.md) | Dependencies and where they come from, building on Windows and on Linux, checking the build, a folder that runs on its own, the systems it is tested with |
| [commands.md](docs/commands.md) | Every command with its main options |
| [h5_format.md](docs/h5_format.md) | The dataset file format |
| [datasets.md](docs/datasets.md) | How a dataset file is checked and read, read speeds, and `mic optimize-h5` |
| [training.md](docs/training.md) | `mic train`: an epoch, the files of a run, starting weights, resuming, config files, and everything that steers a run |
| [search.md](docs/search.md) | `mic search`: the space, how points are drawn, how trials are stopped, the study's folder |
| [checkpoints.md](docs/checkpoints.md) | What a checkpoint file holds, the self-test, the converter for the Python trainer's checkpoints |
| [evaluation.md](docs/evaluation.md) | `mic evaluate`: what it writes, and its speed |
| [inference.md](docs/inference.md) | `mic infer`: windows, image formats, ground truth, what it writes, and its speed |
| [cascade.md](docs/cascade.md) | The detection cascade: how to run it, and its specification rule by rule |
| [python.md](docs/python.md) | Where `mic train` differs from `train.py`, the two compared in speed and quality, and the Python programs that read what `mic` writes |
| [tests.md](docs/tests.md) | What the tests check and what they are checked against |
| [layout.md](docs/layout.md) | The source tree, and which part may see which library |

## Tests

```sh
ctest --test-dir build/<preset>
```

Everything is C++. `ctest` first writes the files the tests read, then runs
fifteen tests: the parts on their own, and every command in-process from its
command line to the files it leaves. The answers come from `tests/kit`, which
shares no code with `src/` but the HDF5 handles - a test that checked `mic`
against itself would pass whatever `mic` did. A whole run takes about two
minutes on Windows and under a minute on Linux
([docs/tests.md](docs/tests.md)).

## Layout

```
cmake/     fetches and verifies LibTorch
src/       the program: the HDF5 layer, dataset files, checkpoints, metrics,
           image reading, sliding windows, training and search, the cascade,
           the command line - and src/engine, the one part that sees LibTorch
tests/     the C++ tests, and the kit that writes their files and works out
           their answers
docs/      the documents listed above
```

[docs/layout.md](docs/layout.md) goes through `src/` folder by folder.
