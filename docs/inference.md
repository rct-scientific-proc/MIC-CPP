# Inference on whole images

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

## Against `inference.py`

On the test scenes `mic infer` prints the lines `inference.py` prints and
writes the same detections and ground-truth results (the uint8 resize rounding
described under [Evaluating](evaluation.md#one-difference-from-evaluatepy)
applies here too, when the windows are not the model's input size). Where the
two differ:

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
difference is the memory layout the network runs in (see [Evaluating](evaluation.md)).
