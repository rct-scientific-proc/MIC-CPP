// Reading any dataset or attribute into a form two files can be compared in.
// Shared by the tests that check what is carried from one file to another.
#pragma once

#include "h5/h5.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <format>
#include <string>
#include <vector>

namespace mic::test {

using Bytes = std::vector<unsigned char>;

// Each element of a dataset or attribute as the bytes that define it: the
// stored bytes of a fixed-size element, the characters of a variable-length
// string, the stored bytes of a variable-length sequence.
inline std::vector<std::string> elements(hid_t type, hid_t space, const Bytes& raw) {
  const hssize_t count = H5Sget_simple_extent_npoints(space);
  const std::size_t size = H5Tget_size(type);
  std::vector<std::string> out;
  const H5T_class_t type_class = H5Tget_class(type);
  for (hssize_t i = 0; i < count; ++i) {
    const unsigned char* at = raw.data() + static_cast<std::size_t>(i) * size;
    if (type_class == H5T_STRING && H5Tis_variable_str(type) > 0) {
      char* text = nullptr;
      std::memcpy(&text, at, sizeof text);
      out.emplace_back(text != nullptr ? text : "");
    } else if (type_class == H5T_VLEN) {
      hvl_t sequence{};
      std::memcpy(&sequence, at, sizeof sequence);
      const mic::h5::Datatype base(H5Tget_super(type));
      out.emplace_back(static_cast<const char*>(sequence.p),
                       sequence.len * H5Tget_size(base.get()));
    } else {
      out.emplace_back(reinterpret_cast<const char*>(at), size);
    }
  }
  return out;
}

struct Content {
  std::string dtype;
  std::vector<hsize_t> shape;
  std::vector<std::string> values;
};

inline Content dataset_content(const mic::h5::Dataset& dataset) {
  Content out;
  const mic::h5::DatasetInfo info = mic::h5::describe(dataset);
  out.dtype = info.dtype;
  out.shape = info.shape;
  const mic::h5::Datatype type = mic::h5::stored_type(dataset);
  const mic::h5::Dataspace space(H5Dget_space(dataset.get()));
  Bytes raw(info.element_count() * H5Tget_size(type.get()));
  if (!raw.empty()) {
    if (H5Dread(dataset.get(), type.get(), H5S_ALL, H5S_ALL, H5P_DEFAULT, raw.data()) < 0) {
      mic::h5::fail("cannot read a dataset to compare");
    }
    out.values = elements(type.get(), space.get(), raw);
    H5Treclaim(type.get(), space.get(), H5P_DEFAULT, raw.data());
  }
  return out;
}

inline Content attribute_content(hid_t object, const std::string& name) {
  Content out;
  const mic::h5::Attribute attribute(H5Aopen(object, name.c_str(), H5P_DEFAULT));
  if (!attribute) {
    mic::h5::fail("cannot open attribute " + name);
  }
  const mic::h5::Datatype file_type(H5Aget_type(attribute.get()));
  const mic::h5::Datatype type(H5Tcopy(file_type.get()));
  const mic::h5::Dataspace space(H5Aget_space(attribute.get()));
  const int rank = H5Sget_simple_extent_ndims(space.get());
  out.shape.resize(static_cast<std::size_t>(std::max(rank, 0)));
  if (rank > 0) {
    H5Sget_simple_extent_dims(space.get(), out.shape.data(), nullptr);
  }
  out.dtype = std::format("class {} size {} order {} sign {}",
                          static_cast<int>(H5Tget_class(type.get())), H5Tget_size(type.get()),
                          static_cast<int>(H5Tget_order(type.get())),
                          static_cast<int>(H5Tget_class(type.get()) == H5T_INTEGER
                                               ? H5Tget_sign(type.get())
                                               : H5T_SGN_ERROR));
  H5Eclear2(H5E_DEFAULT);
  const hssize_t count = H5Sget_simple_extent_npoints(space.get());
  Bytes raw(static_cast<std::size_t>(std::max<hssize_t>(count, 0)) * H5Tget_size(type.get()));
  if (!raw.empty()) {
    if (H5Aread(attribute.get(), type.get(), raw.data()) < 0) {
      mic::h5::fail("cannot read attribute " + name);
    }
    out.values = elements(type.get(), space.get(), raw);
    H5Treclaim(type.get(), space.get(), H5P_DEFAULT, raw.data());
  }
  return out;
}

inline bool same(const Content& a, const Content& b) {
  return a.dtype == b.dtype && a.shape == b.shape && a.values == b.values;
}

}  // namespace mic::test
