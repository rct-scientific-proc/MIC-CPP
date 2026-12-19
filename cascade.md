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

## The project file

GeoLabeller's project (`*.geolabel`, JSON, format 5.x). What `mic` reads:

| Field | |
|---|---|
| `classes` | The class names, in order. |
| `images[].path` | The image file (a relative path is under the project's folder). When it is not there: the file's name in the project's folder, then in each `--images DIR` given, the first that has it. |
| `images[].name`, `group` | Reported, not used. |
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
records it for mining. `--split T,V,S` (default `70,15,15`) are the shares
of train, validate and test; `--seed` (0) seeds the draw.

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
every image of the project (whose classes must be the detector's, in the
same order) at `--threshold` (default 0.1, below the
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
project's order. Each row's `split` is its image's, from the detector's
file. An
image the file does not name is refused, naming it, unless `--new-split
train|validate|test` says where such images go. The file is in `mic`'s dataset format (`h5_format.md`): `images`
(N, P, P, bands) uint8, `labels`, `gt`, `split`, `classes` (the project's,
then `hard_negative`), and beside them, aligned to the rows: `source_index`
(int32) into `source_paths` (text, one per image), `source_x` and `source_y`
(float64, the chip's centre in the image's own pixels), `detector_score`
(float32, NaN for an object no proposal found) and `kind` (uint8: 0 found,
1 mistake, 2 missed). `mic train` reads it as it reads any dataset file.

## Detection

`mic detect --detector D --classifier C` with a project (`--project P`,
every image or those of `--split`) or image files and folders (with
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
  --split T,V,S  --seed N                     (70,15,15 and 0)
  --suppress-metres S                         (object_metres)
  --epochs N  --batch-size N  --tile N        (30, 16, 256; the tile a multiple of 32)
  --lr X  --weight-decay X                    (1e-3 and 1e-4; AdamW, cosine to 0)
  --recall-target X  --floor X                (0.98 and 0.05)
  --max-proposals N                           (1000)
  --no-augment  --gsd METRES  --images DIR...
  --out-dir DIR  --device auto|cpu|cuda  --no-amp  --no-progress  --dry-run

mic detect-mine PROJECT --detector FILE --out FILE.h5
  --threshold X  --max-negatives N            (0.1 and 500)
  --new-split train|validate|test  --gsd METRES  --images DIR...  --device ...  --no-amp

mic detect --detector FILE --classifier FILE|RUN_DIR (--project P [--split S] | IMAGE|DIR... --gsd METRES)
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
`splits.json` and `config.json`.
