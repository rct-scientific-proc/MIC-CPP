# Checkpoints

A checkpoint is one HDF5 file, readable with any HDF5 tool:

| In the file | What it holds |
|---|---|
| attributes `mic_format`, `mic_format_version` | `checkpoint` or `weights`, and 1 |
| `/meta` | One JSON string: network, class names, input size, epoch, threshold (global or per class), threshold floor, recall aggregate, confidence weighting, rescue settings. Keys `mic` does not know are kept when the file is rewritten |
| `/model/<name>` | One dataset per tensor, under torchvision's names (`layer1.0.conv1.weight`, ...) |
| `/selftest/input`, `/selftest/logits` | Optional: a small input and the output the network gave for it when the file was written |
| `/training/<name>` | Only in checkpoints of `mic train`. In `last_*`: the optimizer's state per parameter, the gradient scaler's, the miner's record of every hard negative and, with `--ema`, the trained weights as `raw.<name>` beside the averaged ones in `/model` - what `--resume` reads. A smart run's `cycle_best` and `milestone` hold the `raw.<name>` weights alone, for a rewind |

`.ckpt.h5` is a trained model. `.weights.h5` is a network alone: weights to
start training from, in `mic`'s own format. A PyTorch state dict (`.pth`)
serves the same purpose and needs no conversion
([Starting weights](training.md#starting-weights)).

`mic train` writes checkpoints, each with a self-test. The Python trainer's
checkpoints - `.pt` files that hold a pickled dict of more than tensors - come
through the converter, which a person runs in the trainer's environment (it
needs torch, torchvision and h5py):

```sh
python cpp/tools/pt_to_mic.py checkpoint runs/my_run            # newest best_*.pt of a run
python cpp/tools/pt_to_mic.py checkpoint runs/my_run/best_x.pt  # one file
python cpp/tools/pt_to_mic.py weights resnet50-11ad3fa6.pth     # a .weights.h5 with a self-test
```

The converter stores a self-test: a seeded random input and the logits PyTorch
computed for it on the CPU. `mic ckptinfo FILE --verify` rebuilds the network
in C++ and compares. On the CPU the two agree exactly; on CUDA to about 2e-5.
This is how a conversion is known to be right before anything is scored. The
self-test in a checkpoint of `mic train` is the same thing with the logits the
training process computed, so it shows that the file gives back the network
that was trained.

A converted checkpoint can be evaluated but not resumed: the optimizer, miner
and controller state of the Python run are not carried over. Point `mic` at a
`.pt` file or an unconverted run directory and it says so and names the
command above. It does not run it.
