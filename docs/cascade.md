# The detection cascade

`mic train` classifies snippets someone has already cut. The cascade finds
them first, in whole images labelled in GeoLabeller:

```
GeoLabeller project ──> mic detect-train ──> detector.h5
        │                                        │
        └──────────────> mic detect-mine <───────┘
                               │
                       chips.h5 (mic's dataset format)
                               │
                          mic train ──> classifier checkpoint
                               │
images ──> mic detect (detector, then classifier) ──> detections.json
                                                      (GeoLabeller Model Review)
```

1. **Stage 1, the detector**, looks at whole images and marks every place it
   thinks an object's centre is. It is tuned to miss as few objects as it can.
2. **Mining** runs the detector over the project's images. Its proposals that
   land on a labelled object become genuine chips of that object's class; the
   ones that land on nothing become hard negatives, the mistakes stage 2 must
   learn to reject. Labelled objects the detector missed are kept as genuine
   chips too.
3. **Stage 2, the classifier**, is `mic train` on those chips, unchanged.
4. **`mic detect`** runs both over new images and writes the detector's
   proposals that the classifier accepts, in the file GeoLabeller's Model
   Review opens.

Every image is fully labelled: an object nobody marked is taken for ground.
Images are split into train, validate and test as wholes, so that the
hard negatives of validation come from images the detector never trained on.
Which images those are is the project's to say, group by group (in
GeoLabeller: right-click a group in the Layers panel > Train / Validate /
Test); of a project that does not say, they are dealt at random
([Splits](#splits)).

## Running it

```sh
mic detect-train survey.geolabel --metres 12 --pixels 24 --out-dir det
mic detect-mine survey.geolabel --detector det/detector.h5 --out chips.h5
mic train chips.h5 --out-dir cls
mic detect --detector det/detector.h5 --classifier cls --project survey.geolabel --split test
mic detect --detector det/detector.h5 --classifier cls new_scenes/ --gsd 0.5
```

| Step | What it does | What it writes |
|---|---|---|
| `detect-train` | Takes each image's set - train, validate or test - from the project's groups, or deals the images at random when the project names none, and resamples each so that `--metres` of ground is `--pixels` pixels. Trains a CenterNet - a heat map of object centres a quarter of the image's size, one map a class, and an offset within each cell - on tiles of the train images, half of them centred near labels. After each epoch it runs over the validation images and keeps the best epoch: one that reaches `--recall-target` (0.98) of the validation objects with the fewest false alarms, or, while none does, the one that finds the most. The threshold is the highest score at which the target is reached, or the floor when it is not | `detector.h5` (the best epoch), `detector_last.h5`, `metrics.csv`, `splits.json`, `config.json` |
| `detect-mine` | Runs the detector over every image of the project that is in a set at `--threshold` (0.1, below the detector's own so that the classifier sees its near misses) and matches its proposals to the labels | A dataset file in `mic`'s format: a chip of every object found, of every mistake (as `hard_negative`) and of every object missed, with each image's split, and where each chip came from |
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

The sections that follow are the specification: every rule above is stated
there exactly.

## The project file

GeoLabeller's project (`*.geolabel`, JSON, format 5.x). What `mic` reads:

| Field | |
|---|---|
| `classes` | The class names, in order. |
| `group_splits` | From format 5.4, and only when a group has been given a set: which groups of images train, validate and test ([Splits](#splits)). |
| `images[].path` | The image file (a relative path is under the project's folder). When it is not there: the file's name in the project's folder, then in each `--images DIR` given, the first that has it. |
| `images[].name` | Reported, not used. |
| `images[].group` | The image's group in the project, as a path: `survey/north`. Its set is looked up by it. |
| `images[].original_width`, `original_height` | The image's size in pixels. Missing or 0: unknown. |
| `images[].geodesic_width_m`, `geodesic_height_m` | The ground the image covers, in metres: top left to top right, and top left to bottom left. |
| `images[].affine_coeffs`, `crs_epsg` | Used for the ground size only when the geodesic size is missing and the CRS is a UTM zone (EPSG 32601-32660, 32701-32760), whose units are metres: `abs(a)` and `abs(e)` of `[a, b, c, d, e, f]` are then the pixel's width and height. |
| `images[].labels[].class_name` | One of `classes`; a label of another class is left out and counted. |
| `images[].labels[].pixel_x`, `pixel_y` | The object's centre. With the original size known: fractions of it (0 the left or top edge, 1 the right or bottom). Without: pixels. |
| `images[].labels[].review` | `"rejected"`: left out and counted. Any other value, or none, keeps the label. |

Positions are GeoLabeller's: in pixels from the image's top-left
**corner**, fractions allowed, so that pixel `i` covers `[i, i + 1)` and the
centre of the top-left pixel is `(0.5, 0.5)`. Every position `mic` reads or
writes (labels, proposals, chips, `detections.json`) is in these
coordinates. A label given as a fraction `f` lies at `f * W` on an image
`mic` reads `W` pixels wide (normally the original width); a label given in
pixels is taken as it is.

## Splits

`mic detect-train` gives each image one split, and the detector's file
records it for mining. The splits are the project's own when it names any;
else the images are dealt at random.

### By group

A project says which of its images train, validate and test with
`group_splits`, which GeoLabeller writes when a group of the Layers panel is
given a set:

```json
"group_splits": {
  "survey": "train",
  "survey/north": "validate",
  "survey/north/rejects": "none",
  "wrecks": "test"
}
```

An image is in the set of its group: the entry whose key is the image's
`group`, or failing that the entry of the nearest group above it - the path
cut back one `/` at a time. `"none"`, or no entry at or above the group,
means the image is in no set, and so does an image with no group. Here an
image in `survey/south` trains, one in `survey/north` or
`survey/north/pass_2` validates, one in `survey/north/rejects` is in no set
and one in `wrecks/deep` tests. `mic` reads it as GeoLabeller does: a `/` at
either end of an image's group is not part of its path, the keys are taken
as they are written, and an entry that is not one of the four words is
passed over (`detect-train` names such entries in a warning).

A project gives sets when at least one entry is `train`, `validate` or
`test`. `mic detect-train` then follows it:

- Each image takes its group's set. An image in no set has no part in the
  run: it is not read, need not be there, and is not in the detector's file.
  `splits.json` lists it as `"none"`.
- `--split` beside such a project is refused: one of the two has to give
  way. `--ignore-group-splits` deals the images at random instead, by
  `--split` and `--seed`, as for a project that names no set.
- At least one image must train. When none validates - or the ones that do
  hold no label - the threshold and the best epoch are chosen on the train
  images, with a warning.

`mic detect-train ... --dry-run` lists each image with its set and stops.

Once a detector is trained, `mic detect-mine` and `mic detect --split` place
each image by the same three rules, in this order:

1. An image the project puts in no set is left out.
2. An image the detector's file names keeps the split it was trained with,
   whatever set the project gives its group now: the detector has seen it,
   and calling it a test image would not make it one. The images whose set
   in the project is another are counted and the first few named; to move
   them, train the detector again.
3. An image the detector's file does not name - added to the project since,
   or in no set when the detector was trained - takes its group's set.

Of a project that gives no sets, rule 2 alone applies: an image the
detector's file does not name is refused by `detect-mine` unless
`--new-split` places it, and is in no split for `detect --split`.
`--ignore-group-splits` on either command reads the project that way
whatever it holds: for a detector trained with the same flag.

### Dealt at random

`--split T,V,S` (default `70,15,15`) are the shares of train, validate and
test; `--seed` (0) seeds the draw.

The images, in the order of their paths as the project names them (byte
order), are shuffled with `mic`'s random numbers (`src/util/rng.h`:
xoshiro256** seeded through splitmix64 with the seed; `Rng::shuffle`). Of
`n` images (at least one), `nv = round(n * V / (T + V + S))` validate and `ns = round(n *
S / (T + V + S))` test (a half to the even number). Then: if `V > 0`, `nv`
is 0 and at least two images would train, one more validates; then the same
for test; and while no image would train, test gives one back (validate
when test has none). The first `n - nv - ns` shuffled images train, the next
`nv` validate, the rest test. `T` must be above 0, `V` and `S` at least 0.

## Ground scale

The detector and the chips see every image at one ground resolution, so an
object of a given size on the ground is the same size in pixels whatever
the image's resolution. Two options set it, for all three commands (the
detector file records them, and mining and detection use its values):

- `--metres M`: the side of a chip on the ground.
- `--pixels P`: the side of a chip in pixels.

The ground resolution is `P / M` pixels per metre. An image `W x H` pixels
covering `Gw x Gh` metres is resampled to

```
W' = round(W * (Gw / W) * P / M) = round(Gw * P / M)     (at least 1)
H' = round(Gh * P / M)
```

(`round`: to the nearest whole number, a half to the even one). A position
`(x, y)` in the image is `(x * W' / W, y * H' / H)` in the resampled image,
and back the same way.

An image without a ground size (no geodesic size and no UTM affine) is
refused, unless `--gsd METRES` gives the pixel size for every such image.

## Pixels

Each image is read whole (`mic`'s image reader: PNG, BMP, JPEG, TIFF and
GeoTIFF), every band as it is stored (an alpha channel is one more band).
Every image of a project must have the same number of bands.

1. **To bytes.** An 8-bit image is used as stored. Any other is stretched,
   band by band, from its 2nd to its 98th percentile:
   `round(255 * (v - lo) / (hi - lo))`, clipped to 0..255 (a half rounds to
   the even level), where `lo` and `hi` are the band's percentiles over all
   its pixels (not-a-number left out), each by linear interpolation between
   the two nearest of the sorted values (numpy's default). A band with
   `hi <= lo` is 0 where `v <= lo` and 255 elsewhere. NaN is 0.
2. **To the ground resolution.** The bytes are resampled to `W' x H'`:
   bilinear with antialiasing, as `mic`'s preprocessing resizes
   (`engine/preprocess.h`), each value rounded back to a whole level. This
   runs on the CPU whatever `--device` says, so that every machine cuts the
   same chips.
3. **Chips.** A chip is `P x P` pixels of the resampled image around a
   position `(x', y')`: its centre pixel `cx = floor(x')`, its columns
   `cx - P/2 ... cx - P/2 + P - 1` (`P/2` rounded down), rows likewise. A
   chip that reaches past the image's edge is filled by mirroring it, the
   edge pixel repeated (numpy's `"symmetric"` padding): column `-1` is
   column `0`, column `-2` column `1`, column `W'` column `W' - 1`, and so
   on, as far as needed.

## The detector

A CenterNet: a ResNet backbone (`resnet18`, `resnet34`, `resnet50` or
`tiny`; ImageNet weights load as they do for `mic train`), three transposed
convolutions back up to a quarter of the input's size, and two heads on that
grid (one cell for each 4 x 4 pixels of the resampled image):

- **heat**, one map per class: how sure the network is that an object of
  that class is centred in the cell (a sigmoid, 0..1);
- **offset**, two maps: where in the cell the centre lies.

| | resnet18/34/50 | tiny |
|---|---|---|
| transposed convolutions (4 x 4, stride 2, BatchNorm, ReLU) | 256, 128, 64 channels | 32, 32, 32 |
| each head | 3 x 3 convolution to 64 channels, ReLU, 1 x 1 convolution | 16 channels |

The input is the resampled bytes over 255, and with ImageNet's mean and
deviation for a one- or three-band image when the backbone starts from
ImageNet's weights (from a classifier's checkpoint: as that was trained).
One band is repeated to three; any other count rebuilds the first
convolution as `mic train` does.

### What it is taught

A labelled point at `(x', y')` in the resampled image lies in cell
`(j, i) = (floor(x' / 4), floor(y' / 4))`, at offset `(x' / 4 - j,
y' / 4 - i)` within it.

- **heat**: in its class's map, a Gaussian round the cell, `exp(-(dx^2 +
  dy^2) / (2 s^2))` at the cells `dx, dy` away for `|dx|, |dy| <= r` (0
  beyond), the larger value where two overlap; 1 at the cell itself.
  `s = (2 r + 1) / 6`, and `r` is CenterNet's radius (`gaussian_radius` of
  its reference code, with its `/ 2`) for an object `D x D` cells, `D =
  ceil(object_metres * P / M / 4)`, at an overlap of 0.7, cut to a whole
  number, at least 0:

  ```
  r1 = (2D + sqrt(4D^2 - 4 D^2 * 0.3 / 1.7)) / 2
  r2 = (4D + sqrt(16D^2 - 16 * 0.3 D^2)) / 2
  r3 = (-2.8D + sqrt(7.84D^2 + 4 * 2.8 * 0.3 D^2)) / 2
  r  = max(0, trunc(min(r1, r2, r3)))
  ```

  `--object-metres` defaults to `M / 2`.
- **offset**: at the point's cell, its offset.

The loss is CenterNet's: the focal loss of the heat maps (alpha 2, beta 4,
the scores clamped to 0.0001..0.9999) over the number of points, plus the L1
loss of the offsets (x and y added) over the number of cells taught one.

Training reads the train and validation images whole into memory (the
images are not large), and each epoch draws tiles of `T = --tile` pixels
(256): `ceil(sum of max(W' H', T^2) / T^2)` over the train images, at least
one per image. The first half (rounded up) are centred on a label drawn at
random from all the train images' labels, moved up to `T / 4` either way on
each axis; the rest lie anywhere, on an image drawn in proportion to
`max(W' H', T^2)`. A tile stays inside its image when the image is at least
a tile across; a smaller image is padded with zeros on the right and below.
Each tile is turned or flipped at random (the eight symmetries of a square),
unless `--no-augment`. The learning rate falls from `--lr` to 0 along a
cosine, step by step.

### What it proposes

A cell is a peak when its highest class score is at least the score of each
of its neighbours (a 3 x 3 max pool, as CenterNet; neighbours beyond the
grid do not count) and at least the floor, compared in float32. The peak's
score is that highest score, its class the class it belongs to (the first
of equals), and its position `((j + ox) * 4, (i + oy) * 4)` in the
resampled image, mapped back to the image's own pixels. The peaks are taken
from the highest score down (equal scores in the order of the cells, row by
row), and a peak becomes a proposal unless

- it lies outside the resampled image (a peak in the zero padding of its
  last row or column of cells), or
- it lies within `--suppress-metres` (default `object_metres`; 0 turns it
  off) on the ground of a proposal already taken - measured as matching
  measures, below. CenterNet's 3 x 3 pool leaves an object that spans
  several cells with more than one peak; one object, one proposal.

At most `--max-proposals` (1000) per image. A whole image is run at once,
padded with zeros on the right and below to a multiple of 32.

### Proposals against the labels

A proposal finds a labelled object when it lies within `--match-metres`
(default `object_metres / 2`) of it on the ground, whatever either's class
(the distance `sqrt((dx * mx)^2 + (dy * my)^2)`, `dx` and `dy` in the
image's own pixels, `mx` and `my` its metres a pixel across and down, the
reach included):
the detector's work is to find objects, the classifier's to name them. The
proposals are taken from the highest score down (the first of equals in the
order the image's cells are read, row by row); each finds the nearest object
in reach that none before it has found (the first of equally near ones in
the project's order), or nothing. Taken that way, the objects found by the
proposals above any threshold are the ones the same pass over those
proposals alone would find, so one pass gives every threshold's numbers:

- **recall**: objects found over objects;
- **false alarms per image**: proposals that found nothing, over images;
- **average precision**: the sum, over the objects found, of the precision
  (found over proposals) of the proposals scoring at least as high as the
  one that found it, divided by all objects (so equal scores count as one
  rank).

### Choosing the threshold and the epoch

After each epoch the detector runs over the validation images (the train
images when no image validates, or when those that do hold no label), with
a floor of `--floor` (0.05). The
threshold is the highest proposal score at which recall reaches
`--recall-target` (0.98); when no score does, the detector's file records
the floor as its threshold, and `target_met` false. The best epoch is the one that
reaches the target with the fewest false alarms per image (then the higher
average precision); while none reaches it, the one with the highest recall
at the floor (then the higher average precision).

### The file

The detector is one HDF5 file in the layout of `mic`'s checkpoints
(`src/ckpt/checkpoint.h`), with `mic_format` `"detector"`: `/meta`, a JSON
object, and `/model/<name>`, one dataset per tensor. `/meta` holds `arch`,
`classes`, `bands`, `in_channels`, `imagenet_norm`, `metres`, `pixels`,
`object_metres`, `match_metres`, `suppress_metres`, `stride` (4), `threshold`, `target_met`,
`floor`, `recall_target`, `max_proposals`, `epoch`, `val` (the epoch's
validation numbers), `splits` (each image's path as the project names it,
and its split) and `config`. `mic train`, `mic evaluate` and the other
classifier commands refuse it by name.

## Mining

`mic detect-mine PROJECT --detector D --out FILE.h5` runs the detector over
every image of the project that is in a set (the project's classes must be
the detector's, in the same order) at `--threshold` (default 0.1, below the
detector's own threshold on purpose: stage 2 should see the detector's
near misses too) and matches the proposals to the labels as above. Then,
from each image:

| row | where the chip is cut | `labels` | `gt` |
|---|---|---|---|
| a proposal that found an object | at the proposal | the object's class | true |
| a proposal that found nothing, and lies farther than `object_metres` from every label | at the proposal | `hard_negative` | false |
| an object no proposal found | at the object | its class | true |

A proposal that found nothing but lies within `object_metres` of a label is
left out: it sits on an object (off its centre, or a second peak on it),
and a chip of it would teach stage 2 to reject the objects themselves. At
most `--max-negatives` (500) hard negatives an image, the highest scores
first. The rows go image by image in the project's order: the proposals from
the highest score down, then the objects no proposal found, in the
project's order. Each row's `split` is its image's ([Splits](#splits)):
from the detector's file, or for an image the file does not name, from the
project's groups. Of a project that gives no sets, an
image the file does not name is refused, naming it, unless `--new-split
train|validate|test` says where such images go. `source_paths` lists every
image of the project, the ones left out too. The file is in `mic`'s dataset format (`h5_format.md`): `images`
(N, P, P, bands) uint8, `labels`, `gt`, `split`, `classes` (the project's,
then `hard_negative`), and beside them, aligned to the rows: `source_index`
(int32) into `source_paths` (text, one per image), `source_x` and `source_y`
(float64, the chip's centre in the image's own pixels), `detector_score`
(float32, NaN for an object no proposal found) and `kind` (uint8: 0 found,
1 mistake, 2 missed). `mic train` reads it as it reads any dataset file.

## Detection

`mic detect --detector D --classifier C` with a project (`--project P`,
every image, or with `--split` the ones mining gives that split:
[Splits](#splits)) or image files and folders (with
`--gsd METRES` for their pixel size). For each image: the detector's
proposals at `--threshold` (default the detector's own); a chip cut round
each, as mining cuts them; the classifier's probabilities for the chip
(its preprocessing, as `mic evaluate`'s). A proposal the classifier accepts
(by its checkpoint's thresholds) is written with the classifier's class.
`--keep-rejected` writes the rest too, with the class the classifier rates
highest; each record's `accepted` says which it is.

The output, `detections.json`, is the file GeoLabeller's Model Review opens:

```json
{
 "created": "2026-12-19T12:00:00Z",
 "creator": "mic 0.x",
 "detector": {"metres": 16.0, "pixels": 32, "classes": [...],
              "threshold": 0.31, "detector_file": "...",
              "classifier_file": "..."},
 "chips": [
  {"image": "C:/data/scene_01.tif", "image_width": 1600,
   "image_height": 1600, "x": 950.2, "y": 266.1, "class": "bird",
   "score": 0.97, "class_score": 0.91, "accepted": true, "size_px": 20.0,
   "description": "Detector: 97% sure something is here, 91% that it is a bird"}
 ]
}
```

`x` and `y` are the centre in the image's own pixels (to 2 decimals);
`score` is the detector's, `class_score` the classifier's probability of
the class written (to 4); `size_px` is half a chip's side in the image's own
pixels (to 1), as GeoLabeller writes its own detections. A project's images
are named as the project names them; Model Review matches them by file
name. With a
project, its labels are the ground truth: the summary then says what the
detector alone and the cascade found and missed.

## The commands

```
mic detect-train PROJECT --metres M --pixels P [options]
  --arch resnet18|resnet34|resnet50|tiny      (resnet18)
  --weights FILE | --no-pretrained            ImageNet weights are looked up as for mic train
  --object-metres D                           (M / 2)
  --match-metres R                            (object_metres / 2)
  --split T,V,S  --seed N                     (the project's group_splits, else 70,15,15; 0)
  --ignore-group-splits                       deal the images at random whatever the project says
  --suppress-metres S                         (object_metres)
  --epochs N  --batch-size N  --tile N        (30, 16, 256; the tile a multiple of 32)
  --lr X  --weight-decay X                    (1e-3 and 1e-4; AdamW, cosine to 0)
  --recall-target X  --floor X                (0.98 and 0.05)
  --max-proposals N                           (1000)
  --no-augment  --gsd METRES  --images DIR...
  --out-dir DIR  --device auto|cpu|cuda  --no-amp  --no-progress  --dry-run

mic detect-mine PROJECT --detector FILE --out FILE.h5
  --threshold X  --max-negatives N            (0.1 and 500)
  --new-split train|validate|test  --ignore-group-splits
  --gsd METRES  --images DIR...  --device ...  --no-amp

mic detect --detector FILE --classifier FILE|RUN_DIR (--project P [--split S] | IMAGE|DIR... --gsd METRES)
  --ignore-group-splits                       with --split: the detector's file alone says
  --threshold X                               (the detector's)
  --keep-rejected  --out FILE                 (detections.json in --out-dir)
  --out-dir DIR                               (detections_<UTC time>)
  --batch-size N  --no-amp  --device ...  --no-progress
```

On CUDA the networks run in mixed precision unless `--no-amp` is given: the
convolutions in half precision, the losses and the scores in single.

`detect-train` writes into its output folder (`detector_<UTC time>` unless
`--out-dir`): `detector.h5` (the best epoch), `detector_last.h5`,
`metrics.csv` (one line per epoch: loss, recall and false alarms per image
at the floor and at the threshold, average precision, threshold, seconds),
`splits.json` (each image's path, group, split and labels, and whether the
splits are the project's, `"sets": "group_splits"`, or `"dealt"` by the
seed in the shares it gives) and `config.json`.

## A measured run

On the tests' project - 12 RGB scenes of about 120 m square at 0.4 to 0.6 m a
pixel, each with 9 objects of three classes and 4 unlabelled look-alikes -
with the `tiny` networks from random weights, on the CPU with four threads
(Windows 11, the desktop of the timings in [tests.md](tests.md)):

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
