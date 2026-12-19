# Evaluating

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

## One difference from `evaluate.py`

When a file stores uint8 images at a size other than the model's input size,
`dataset.py` resizes them as uint8 and rounds each pixel to a whole grey
level; `mic` resizes in floating point and does not round. Pixels differ by up
to one grey level. On the CIFAR-100 test file (32 px stored, 96 px input) that
moved 10 of 2,000 decisions; with the rounding taken out of the Python side
the two agree to 5e-6 with no decision changed. For every other kind of file
(uint8 at the native size, uint16, float) the two agree to rounding error, and
the reports are identical.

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
