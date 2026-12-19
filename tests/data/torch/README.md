# PyTorch files for the tests

Small files written by Python's `torch.save`, kept here because PyTorch's own
pickles of Python objects cannot be written from C++. `mic_make_fixtures`
copies them into the fixture directory, beside the large
`random_resnet18.pth` it writes itself through LibTorch.

| File | What it holds | What `mic` must do |
| --- | --- | --- |
| `torch_nested_p2.pth`, `_p4`, `_p5` | A state dict inside a larger dictionary, saved with pickle protocols 2, 4 and 5. The other keys hold an `argparse.Namespace`, a numpy float64, a `pathlib.Path`, a list of numbers, a set and a tuple. The state dict was saved from `DataParallel`, so its names start with `module.`. It holds a Parameter, a float16 and a float64 tensor, and two views of one storage, one of them neither contiguous nor at its start. | Read the tensors (see `check_torch_files` in `engine_test.cpp` for their values), stepping over everything else |
| `torch_legacy.pth` | The same tensors without `module.`, in the container PyTorch wrote before 1.6 | Refuse it: "older than 1.6" |
| `torch_other_zip.pth` | A zip archive that is not PyTorch's | Refuse it |
| `torch_list.pth` | A list | Refuse it: "does not hold a state dict" |
| `torch_no_state.pth` | A dictionary without tensors | Refuse it, naming its keys |
| `torch_not_resnet.pth` | Tensors of another network | Refuse it |

The tensors of `torch_nested_*` follow formulas that `engine_test.cpp`
repeats, so the files and that test must change together.
