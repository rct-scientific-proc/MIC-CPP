// Writing HDF5 files the way the tools that export datasets do: straight
// through the C API, with h5py's conventions - a boolean is an enumeration of
// FALSE and TRUE over one byte, text is a variable-length UTF-8 string, and
// LZF is a filter of its own. None of mic's writing code is used, so a file
// written here says nothing about what mic would have written.
#pragma once

#include "h5/h5.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mic::kit::h5w {

using mic::h5::Datatype;
using mic::h5::File;
using mic::h5::Group;

// ---- element types --------------------------------------------------------------
Datatype bool_type();                       // enum { FALSE = 0, TRUE = 1 } over int8
Datatype text_type();                       // variable-length, UTF-8
Datatype fixed_text_type(std::size_t size);  // fixed length, padded with zero bytes
Datatype half_type(bool big_endian = false);  // IEEE half precision
// The stored type of an image dtype by its numpy name: uint8, uint16, int16,
// float16, float32, float64.
Datatype image_type(const std::string& dtype, bool big_endian = false);
std::size_t image_element_size(const std::string& dtype);

// ---- how a dataset is laid out ----------------------------------------------------
struct Layout {
  std::vector<hsize_t> chunk;   // empty: contiguous
  int gzip = -1;                // deflate level, or -1 for none
  bool shuffle = false;
  bool fletcher32 = false;
  bool lzf = false;             // h5py's LZF filter, number 32000
  // A filter no HDF5 here has, flagged optional: the chunks are stored as
  // they are, and the pipeline still names the filter.
  int unknown_filter = 0;
};

File create(const std::string& path);
File reopen(const std::string& path);

// Writes `data`, which holds the elements as `memory_type` lays them out.
void dataset(hid_t location, const std::string& name, hid_t file_type, hid_t memory_type,
             const std::vector<hsize_t>& shape, const void* data, const Layout& layout = {});

// Numbers of one kind, stored little-endian in the type of T (or in
// `file_type` when given, which HDF5 converts to).
template <class T>
hid_t native_of();
template <class T>
void numbers(hid_t location, const std::string& name, const std::vector<T>& values,
             std::vector<hsize_t> shape = {}, hid_t file_type = -1, const Layout& layout = {}) {
  if (shape.empty()) {
    shape = {static_cast<hsize_t>(values.size())};
  }
  dataset(location, name, file_type < 0 ? native_of<T>() : file_type, native_of<T>(), shape,
          values.data(), layout);
}
template <class T>
void scalar(hid_t location, const std::string& name, T value);

// One byte per element, 0 or 1, stored as the boolean enumeration.
void bools(hid_t location, const std::string& name, const std::vector<std::uint8_t>& values,
           std::vector<hsize_t> shape = {});
void texts(hid_t location, const std::string& name, const std::vector<std::string>& values);
void fixed_texts(hid_t location, const std::string& name,
                 const std::vector<std::string>& values, std::size_t size);
void text(hid_t location, const std::string& name, const std::string& value);  // a scalar

void remove(hid_t location, const std::string& name);
Group group(hid_t location, const std::string& name);
void soft_link(hid_t location, const std::string& name, const std::string& target);
// A dataset of `count` references to the object at `target`.
void references(hid_t file, const std::string& name, const std::string& target,
                std::size_t count);

// ---- attributes ---------------------------------------------------------------------
void attr_text(hid_t object, const std::string& name, const std::string& value);
void attr_texts(hid_t object, const std::string& name, const std::vector<std::string>& values);
void attr_reference(hid_t object, hid_t file, const std::string& name,
                    const std::string& target);
void attr_empty_float(hid_t object, const std::string& name);  // a value with no elements
void attr_raw(hid_t object, const std::string& name, hid_t file_type, hid_t memory_type,
              const std::vector<hsize_t>& shape, const void* data);
template <class T>
void attr(hid_t object, const std::string& name, T value) {
  attr_raw(object, name, native_of<T>(), native_of<T>(), {}, &value);
}
template <class T>
void attr_numbers(hid_t object, const std::string& name, const std::vector<T>& values) {
  attr_raw(object, name, native_of<T>(), native_of<T>(),
           {static_cast<hsize_t>(values.size())}, values.data());
}

// ---- what was stored -------------------------------------------------------------------
// Of a chunked dataset: how many chunks went through every filter, and how
// many were stored with one skipped (LZF leaves a chunk it cannot shrink).
struct ChunkCount {
  std::size_t filtered = 0;
  std::size_t skipped = 0;
};
ChunkCount chunk_count(const std::string& path, const std::string& name);

template <>
inline hid_t native_of<std::uint8_t>() { return H5T_NATIVE_UINT8; }
template <>
inline hid_t native_of<std::int8_t>() { return H5T_NATIVE_INT8; }
template <>
inline hid_t native_of<std::uint16_t>() { return H5T_NATIVE_UINT16; }
template <>
inline hid_t native_of<std::int16_t>() { return H5T_NATIVE_INT16; }
template <>
inline hid_t native_of<std::uint32_t>() { return H5T_NATIVE_UINT32; }
template <>
inline hid_t native_of<std::int32_t>() { return H5T_NATIVE_INT32; }
template <>
inline hid_t native_of<std::int64_t>() { return H5T_NATIVE_INT64; }
template <>
inline hid_t native_of<std::uint64_t>() { return H5T_NATIVE_UINT64; }
template <>
inline hid_t native_of<float>() { return H5T_NATIVE_FLOAT; }
template <>
inline hid_t native_of<double>() { return H5T_NATIVE_DOUBLE; }

template <class T>
void scalar(hid_t location, const std::string& name, T value) {
  dataset(location, name, native_of<T>(), native_of<T>(), {}, &value);
}

}  // namespace mic::kit::h5w
