# Training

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

## What a run writes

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

## A dry run

`--dry-run` goes as far as a refusal can come from and stops there: the
options are checked, the dataset is opened and its splits counted, the
starting weights or the `--resume` checkpoint are loaded into the network on
the device, the lines a run prints before its first epoch are printed, and
then `dry run: ... nothing was trained and nothing written`. The exit code is
the one the run would have failed with, or 0. It writes nothing, and it is
not kept in `config.json`.

## Starting weights

`mic` downloads nothing, and reads the files PyTorch publishes as they are.
`--weights FILE` names one of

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

## Resuming

`--resume` takes a `last_*` checkpoint, or a run directory for its newest one.
The weights (the trained ones and, with `--ema`, the averaged ones), the
optimizer's state (AdamW's moments and step counts, or SGD's momentum), the
gradient scaler, the miner's record, the ranking of the best epoch and the
patience count, the ramp's progress, the controller's record (cycle, pressure,
step, milestone, snapshots, the classes under rescue) and how much of a
classifier re-training is done come back; the learning rate depends on the
epoch alone, or on the place in the cycle. The options do not come from the
checkpoint, so give them again - `--config <run>/config.json` is the short way
- and change what should change, `--epochs` usually. The network, the
optimizer, `--imagenet-norm` and `--input-size` must be the checkpoint's.
Under the cosine schedule a larger `--epochs` stretches the rest of the
schedule to the new length. Resumed into another directory, a smart run does
not find its milestone and snapshots there: the controller keeps its pressure
and makes a new milestone of the next cycle that meets the target.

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

## Long runs on CUDA

On CUDA a run that has made 2000 steps on full batches lets cuDNN time its
algorithms for that batch and keep the fastest (PyTorch's
`cudnn.benchmark`). The timing takes 2 to 3 seconds, once; what it saves
depends on the network and the input - a 120-epoch ResNet-18 run on 256
images of 64 pixels a batch took 97 s with it from the first step against
101 s without, one on images of 96 pixels the same either way - so a short
run is left alone. `mic bench` has it on throughout.

## Config files

A JSON object whose keys are the option names, written with dashes or
underscores; keys that start with `_` are comments, `"h5"` is the dataset. The
command line wins over the file. A `config.json` written by `train.py` reads
as it is: `workers` becomes `--threads`, and an option only `train.py` has is
named and passed over.

A run's own `config.json` starts the same run again. With something changed
on the command line it gives the run that change asks for: the values listed
under `_derived` are not read back but worked out anew, so
`--config runs/a/config.json --smart 5` is a level 5 run, not level 3's cycle
length and patience under another name, and `--lr 1e-3` moves `lr_min` with
it. A derived value changed in the file by hand is kept. (`train.py` passes
`_derived` over and pins every value in the file.)

## Steering a run

### The pressure from the hard negatives

Two numbers set how hard the hard negatives push on the network: their loss
weight (`--hn-alpha`) and how many of them an epoch draws
(`--imbalance-ratio`). A run can start with less of both. `--ramp-epochs N`
walks from `--hn-alpha` to `--hn-alpha-end` and from `--imbalance-ratio-start`
to `--imbalance-ratio` in N equal steps, one after each epoch that met the
recall target and none after one that did not, so the pressure rises only as
fast as recall holds. Towards `--imbalance-ratio inf` the ratio grows evenly
to the one that lets every hard negative in. `--recall-first LEVEL` presets
the four options; one given beside it stands:

| `--recall-first` | `--ramp-epochs` | `--hn-alpha` | `--hn-alpha-end` | `--imbalance-ratio-start` |
|---|---|---|---|---|
| 1 | 3 | 0.15 | 0.25 | as `--imbalance-ratio` |
| 2 | 6 | 0.10 | 0.25 | 2 |
| 3, also with no level given | 12 | 0.05 | 0.25 | 1 |
| 4 | 20 | 0.02 | 0.25 | 1 |
| 5 | 35 | 0.01 | 0.25 | 1 |

### Smart mode

`--smart LEVEL` hands the learning rate and the pressure to a controller. The
run becomes a row of cycles of `--lr-cycle-epochs` epochs. Within a cycle the
rate falls along half a cosine from `--lr` to `--lr-min`; at the cycle's last
epoch, where the network has settled, the controller decides:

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

### Class rescue

With `--rescue` (smart mode only), the validation recall of each genuine class
is averaged over the cycle ends so far (`--rescue-ema` is how much of the
earlier ones is kept). A class more than 2% short of the target gets a larger
loss weight, up to `--rescue-alpha-max`, and its samples are drawn several
times an epoch, up to `--rescue-oversample-max`, for the next cycle - both in
proportion to how far short it is, and worked out anew at every cycle end, so
a class that has caught up loses them. The pressure is not raised after a
cycle trained under a boost. The event names the classes (`hold
rescue:kite,mast`), `class_thresholds.csv` has every class's weight and draws
for every epoch, and a checkpoint lists the boosts in force.

### Averaged weights

`--ema DECAY` (0.999 when given alone) keeps an exponential moving average of
the weights, updated after every step; update *n* keeps min(DECAY, (1 + n) /
(10 + n)) of the average, so that it follows the network from the first steps.
Batch normalisation's running statistics are averaged with the weights.
Validation, the thresholds and the weights in every checkpoint are the
averaged ones; training goes on with the trained ones, which a `last_*`
checkpoint keeps beside them for `--resume`.

### A frozen backbone

`--freeze-epochs N` trains the final layer alone for the first N epochs:
nothing before it receives a gradient or decays, while batch normalisation
still follows the data it sees. It is meant for pretrained weights - with
`--no-pretrained` the run warns that the final layer is fitted to random
features. `metrics.csv` marks the two changes as `freeze` and `unfreeze`.

### Classifier re-training

`--crt-epochs N` adds N epochs after the main run - also after one that
stopped early - that train the final layer alone on the best checkpoint's
weights: the backbone frozen, a fresh optimizer at `--crt-lr` (a tenth of
`--lr`), every class drawn equally often, hard_negative included, every
class's loss weight 1, no logit adjustment and no weight averaging.
`--crt-reinit` starts them from a fresh final layer. Each of these epochs is
validated like any other, logged with the event `crt` and numbered on from the
main run's last epoch, and it replaces the best checkpoint only if it ranks
higher. A finished run takes `--crt-epochs` at a resume into its own
directory; a run stopped part-way through the re-training carries on with it;
and when main epochs are added after a re-training, they train the whole
network again and the re-training is done again after them.

### Confidence weights

`--confidence-weight MIN` weighs each training sample's loss by the labeller's
rating in the file's `confidence` column: a 5 weighs 1, a 1 weighs MIN, the
ratings between follow `--confidence-curve` (`linear`, `power:P` or `step:K`),
and unrated samples and hard negatives weigh 1. A batch's loss is the weighted
mean of its samples'. Validation recall - the threshold sweep, the target, the
per-class recalls - counts samples by the same weights unless
`--confidence-train-only` is given; specificity and the ROC area stay plain
fractions. The checkpoint records the weighting and `mic evaluate` applies it.
A file without the column trains unweighted, with a note.

### Augmentations

`--augment NAME` or `--augment NAME:KEY=VALUE,...`, once for each:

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

## See also

- [search.md](search.md): `mic search`, which trains many runs with options
  drawn from a search space.
- [checkpoints.md](checkpoints.md): what the checkpoint files hold.
- [python.md](python.md): where `mic train` differs from `train.py`, how the
  two compare in speed and quality, and the Python programs that read a run.
