# Dataset files

A dataset is one HDF5 file: image snippets with a label, a split and a
ground-truth flag each. [h5_format.md](h5_format.md) is the format. Four
commands work on such a file:

| Command | What it does |
|---|---|
| `mic h5info FILE` | Lists an HDF5 file's datasets: dtype, shape, layout, filters, data offset |
| `mic validate FILE` | Checks the file against the format and prints its classes, rows per split and image format. `--checksum` also reads every image |
| `mic readbench FILE` | Times reading one split in batches, with no GPU work: `--split`, `--batch`, `--threads`, `--order shuffled\|sequential` |
| `mic optimize-h5 IN OUT` | Rewrites the file with contiguous, uncompressed images, the layout that loads fastest |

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
[h5_format.md](h5_format.md) layout comes out with its images contiguous, uncompressed and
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
