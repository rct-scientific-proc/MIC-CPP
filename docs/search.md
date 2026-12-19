# Searching for options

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

## The space

Without `--space`, six options are searched:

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

## What a trial scores

At its best epoch: the share of hard negatives rejected, when that epoch met
the recall target; the recall minus one when it did not. So every trial that
met the target ranks above every trial that did not, and those rank by how
close they came. When the validation split has no hard negatives there is no
such share, and a trial that met the target scores 0.

## Where the points come from

The first `--startup-trials` (10) are drawn at random. From then on, for each
option, the values of the best tenth of the trials so far (at most 25) are
modelled as one density and the values of the rest as another; 24 candidates
are drawn from the first, and the one where the first most outweighs the
second is taken (a tree-structured Parzen estimator, the method Optuna uses by
default). A draw depends on `--search-seed`, the trial's number and the trials
before it, and on nothing else.

## Stopping a trial

After each epoch, the best score a trial has reached is set against what the
earlier trials had reached by the same epoch. Below their median, the trial is
stopped: its run ends as an early stop does, with its files complete. This
never happens in a trial's first `--prune-warmup` epochs (3), nor before
`--prune-startup` earlier trials (5) got as far. `--no-prune` runs every trial
to its end. A trial that was stopped still counts when later points are drawn.

## Before the first trial

The corners of the space go through everything `mic train --dry-run` checks -
every number at its low end, then at its high end, and every choice once - so
a space `mic train` refuses is found in seconds, not an hour in. With
`--dry-run` the search stops there and writes nothing.

## The study's folder

The study's folder is `--out-dir`, or `runs/search_<local time>`:

| File | What it holds |
|---|---|
| `study.json` | The space, the options the trials share, and every trial: its values, its score after each epoch, how it ended. Rewritten after every trial |
| `trials.csv` | One line per trial: state (`complete`, `pruned`, `failed`), score, whether the target was met, recall, specificity, best epoch, epochs run, seconds, its values, its error |
| `best_trial.json` | The best trial that ran to its end: its values and scores, its checkpoint, and the `mic train` command that trains it again |
| `trial_NNN/` | The trial's run directory, as `mic train` writes it, without the `last_*` checkpoint - nobody resumes a trial. The weights stay for the best trial only; `--keep-checkpoints` keeps every trial's best checkpoint |
| `trial_NNN.log` | Everything the run printed. The console shows its epoch lines |

## Carrying a study on

Given the `--out-dir` of an earlier search, `mic search` carries that study on
until it holds `--trials` trials. The trials it holds are not run again, and
the new ones are drawn from them just as they would have been in one go. A
trial the search was interrupted in is run again from its start, at the point
it had. The space must be the one the study was started with - the same file,
the same options pinned; other options that differ from the earlier trials'
are pointed out, since trials are compared with each other. A folder that
holds something other than a study is refused: a search starts in a new or an
empty folder.

## Trials that fail

A trial `mic train` refuses - a combination of options inside the space that
does not go together - or one that breaks off, out of memory say, is recorded
as `failed` with the error, and the search goes on. Five in a row end it.

## A measured search

The CIFAR-100 test file, a ResNet-18 from torchvision's `.pth` file at 96
pixels, the default space, on an RTX 4070:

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
