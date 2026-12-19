// PyTorch's bilinear resize with antialiasing, in plain loops: what
// torch.nn.functional.interpolate does with mode "bilinear", align_corners
// false and antialias true - the resize of mic's preprocessing
// (engine/preprocess.h) and of `mic optimize-h5 --resize` (engine/resize.h).
//
// Each axis is resampled on its own: the width first, then the height, the
// way PyTorch does it (an axis that keeps its size is left out). When an axis
// of `in` positions becomes `out`, scale = in / out, and output position i
// sits at center = scale * (i + 0.5) in input coordinates. It is a weighted
// sum of the input positions j from trunc(center - support + 0.5) up to, not
// including, trunc(center + support + 0.5), clipped to the axis, where
// support = max(scale, 1): a triangle filter (PIL's), position j weighing
// 1 - |j + 0.5 - center| / support, the weights divided by their sum. When
// enlarging, the support is 1 and this is plain bilinear interpolation with
// align_corners false, clamped at the edges; when shrinking, the triangle
// widens by the factor, so that every input pixel counts.
//
// The arithmetic is PyTorch's own (aten/src/ATen/native/cpu/UpSampleKernel.cpp:
// _compute_indices_min_size_weights_aa, aa_filter, interpolate_aa_single_dim)
// for a tensor of element type T: the weights are worked out in T, through
// double where its expressions go through double; each output value is a sum
// in T taken in the order of the taps; and the width pass's result is stored
// in T before the height pass reads it. With T = float the values are
// LibTorch's for a float32 tensor to the last bit, or to a bit or two where a
// build of LibTorch fuses the multiply-adds. With T = double they are within
// double rounding of the exact resize - what a test needs to know whether a
// float32 result lies too near a half for its rounding to whole levels to be
// certain.
#pragma once

#include <cstdint>
#include <vector>

namespace mic::kit {

// The taps of one output position: the input positions first, first + 1, ...
// with their weights, which sum to one.
template <class T>
struct Taps {
  std::int64_t first = 0;
  std::vector<T> weights;
};

// The taps of every output position when an axis of `in` positions is
// resized to `out`.
template <class T>
std::vector<Taps<T>> resize_taps(std::int64_t in, std::int64_t out);

// One layer of height x width values resized to out_height x out_width. The
// value at row y, column x is in[(y * width + x) * step]: a step of 1 for a
// plane of its own, the channel count for one channel of (H, W, C) pixels.
// Returns the out_height * out_width values row by row.
template <class T>
std::vector<T> resize_layer(const T* in, std::int64_t height, std::int64_t width,
                            std::int64_t step, std::int64_t out_height, std::int64_t out_width);

// `count` images of (height, width, channels) values, one after another, each
// resized to (out_height, out_width, channels).
template <class T>
std::vector<T> resize_images(const std::vector<T>& in, std::int64_t count, std::int64_t height,
                             std::int64_t width, std::int64_t channels, std::int64_t out_height,
                             std::int64_t out_width);

}  // namespace mic::kit
