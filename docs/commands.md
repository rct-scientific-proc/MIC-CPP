# Commands

Every subcommand of `mic`, with its main options. `mic COMMAND --help` lists
all of a command's options with their defaults.

| Subcommand | What it does | Described in |
|---|---|---|
| `mic info` | LibTorch, CUDA, cuDNN and HDF5 versions the build is running on | [building.md](building.md) |
| `mic bench` | Times synthetic training steps: ResNet-18/34/50, mixed precision, fused AdamW, optional channels_last | [building.md](building.md) |
| `mic h5info FILE` | Lists an HDF5 file's datasets: dtype, shape, layout, filters, data offset | [datasets.md](datasets.md) |
| `mic validate FILE` | Checks a dataset file against [h5_format.md](h5_format.md) and prints what `train.py` prints at start-up: classes, rows per split, image format. `--checksum` also reads every image | [datasets.md](datasets.md) |
| `mic readbench FILE` | Times reading one split in batches, with no GPU work: `--split`, `--batch`, `--threads`, `--order shuffled\|sequential` | [datasets.md](datasets.md) |
| `mic ckptinfo FILE` | What a checkpoint or weights file holds: network, classes, input size, thresholds. `--verify` rebuilds the network and runs the file's self-test. Also takes a PyTorch state dict (`.pth`), and says whether it fits the network | [checkpoints.md](checkpoints.md) |
| `mic evaluate CKPT H5` | Scores a checkpoint on one split at the threshold stored in it: `--split`, `--batch-size`, `--device`, `--threads`, `--amp`, `--out-dir` | [evaluation.md](evaluation.md) |
| `mic infer CKPT IMG...` | Slides a window over whole images (PNG, JPEG, BMP, TIFF) and reports the windows the checkpoint accepts: `--window-width`, `--window-height`, `--stride-x`, `--stride-y`, `--gt`, `--windows`, `--grayscale`, `-r`, `--no-amp`, `--out-dir` | [inference.md](inference.md) |
| `mic train H5` | Trains ResNet-18/34/50 (or `tiny`, a ResNet-18 at an eighth of the width, for tests) on a dataset file: reach the recall target on the genuine classes, then raise hard-negative specificity at that recall. `--arch`, `--input-size`, `--epochs`, `--batch-size`, `--amp`, `--target-recall`, `--imbalance-ratio`, `--smart`, `--recall-first`, `--ema`, `--augment`, `--crt-epochs`, `--config`, `--resume`, `--dry-run`, `--out-dir`, and the loss and threshold options of `train.py` | [training.md](training.md) |
| `mic search H5` | Trains many runs, each with options drawn from a search space - at random first, then where earlier runs scored well - stops the ones that fall behind, and names the best: `--trials`, `--space`, `--search-seed`, `--startup-trials`, `--no-prune`, `--prune-warmup`, `--prune-startup`, `--keep-checkpoints`, and every option of `mic train` | [search.md](search.md) |
| `mic optimize-h5 IN OUT` | Rewrites a dataset file with contiguous, uncompressed images, carrying everything else in it along: `--resize`, `--compression gzip`, `--gzip-level`, `--drop-removed`, `--sort-split`, `--batch-size`, `--device` | [datasets.md](datasets.md) |
| `mic detect-train PROJECT` | Trains the cascade's detector, a CenterNet over a ResNet backbone, on a GeoLabeller project's point labels: `--metres`, `--pixels`, `--arch`, `--object-metres`, `--match-metres`, `--suppress-metres`, `--split`, `--ignore-group-splits`, `--epochs`, `--tile`, `--recall-target`, `--gsd`, `--images`, `--amp`, `--dry-run`, `--out-dir` | [cascade.md](cascade.md) |
| `mic detect-mine PROJECT` | Runs the detector over a project and writes a dataset file for `mic train`: what it found, its mistakes as hard negatives, and the objects it missed. `--detector`, `--out`, `--threshold`, `--max-negatives`, `--new-split`, `--ignore-group-splits`, `--amp` | [cascade.md](cascade.md) |
| `mic detect` | Runs the detector, then the classifier on a chip round each proposal, over a project or image files, and writes the `detections.json` GeoLabeller's Model Review opens; with a project, scores both against its labels. `--detector`, `--classifier`, `--project`, `--split`, `--ignore-group-splits`, `--gsd`, `--keep-rejected`, `--out` | [cascade.md](cascade.md) |
