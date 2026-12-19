# mic and the Python trainer

`mic` and the Python trainer are two programs, and neither needs the other.
This page is where they meet: how `mic train` differs from `train.py`, how
the two compare in speed and in the quality of what they train, and the
Python programs that work on what `mic` writes. The differences of the other
commands are described with them: `optimize_h5.py` in
[datasets.md](datasets.md#rewriting-a-dataset), `evaluate.py` in
[evaluation.md](evaluation.md), `inference.py` in
[inference.md](inference.md), and the converter of the Python trainer's
checkpoints in [checkpoints.md](checkpoints.md).

## Against `train.py`

Where `mic train` differs from `train.py`:

- Augmentations are the four of [training.md](training.md#augmentations).
  `train.py`'s others - colour jitter, blur, perspective, erasing,
  AutoAugment and the rest - alter pixel values and are refused by name.
  `--augment` is given once per augmentation, where `train.py` takes several
  names after one.
- Two epochs whose scores agree to nine decimals rank the same, so the last
  bit of a mean of recalls never makes an epoch the best.
- During a classifier re-training the `last_*` checkpoint is written every
  `--save-every` epochs, and a resumed run carries on from it; `train.py`
  writes it once at the end and starts the re-training over.
- `--keep-top-k 0` keeps no snapshots.
- Staying in Python: the PDF report and the figures. `mic train` writes the
  files of its run directory ([training.md](training.md#what-a-run-writes))
  and stops there; `python report.py RUN data.h5` makes the report from
  them ([From Python](#from-python)). `train.py`'s augmentation plugins
  have no counterpart.
- The hyper-parameter search is a command of its own, `mic search`
  ([search.md](search.md)), with its own sampler and
  stopping rule where `train.py --optuna` uses Optuna's. It keeps its study in
  a JSON file in the study's folder; there is no database storage, and one
  process runs the trials one after another.
- `--weights FILE` instead of `--weights-path`, and no download: the `.pth`
  file torchvision publishes is read as it is. `--threads` (reader threads in
  the one process) instead of `--workers` (processes).
- Results are not `train.py`'s number for number: the random streams and the
  order of the draw are its own. What the two are held to is below: the time
  an epoch takes, and how good the trained network is.

### Speed

Seconds per epoch on the CIFAR-100 test file: a training pass over 36,000
images (18,000 genuine samples of 50 classes and as many hard negatives, 32 px
stored) and a validation pass over 12,000, in mixed precision on an RTX 4070,
`train.py` with `--workers 4` and `mic` with `--threads 4`. Writing the
checkpoints is in neither figure:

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

### Quality

The same file and the same recipe in both trainers: ImageNet weights, 96 px,
30 epochs, batch 128, `--lr 3e-4 --target-recall 0.8 --recall-agg harmonic
--patience 0 --amp --seed 0`. `mic train` read the `config.json` of the
`train.py` runs as it was. Each run's checkpoint is scored on the test split
(12,000 images) at the threshold it carries:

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

## From Python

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
