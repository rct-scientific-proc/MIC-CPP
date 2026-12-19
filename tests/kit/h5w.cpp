#include "kit/h5w.h"

#include "kit/lzf.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace mic::kit::h5w {
namespace {

using mic::h5::Attribute;
using mic::h5::Dataset;
using mic::h5::Dataspace;
using mic::h5::PropertyList;

[[noreturn]] void fail(const std::string& what) {
  throw std::runtime_error("the fixture writer: " + what);
}

void must(herr_t status, const std::string& what) {
  if (status < 0) {
    fail(what);
  }
}

Dataspace space_of(const std::vector<hsize_t>& shape) {
  Dataspace space(shape.empty()
                      ? H5Screate(H5S_SCALAR)
                      : H5Screate_simple(static_cast<int>(shape.size()), shape.data(), nullptr));
  if (!space) {
    fail("cannot make a dataspace");
  }
  return space;
}

// ---- h5py's LZF filter, compressing with the kit's own compressor ----------------
constexpr H5Z_filter_t kLzf = 32000;
constexpr unsigned kLzfFilterRevision = 4;  // H5PY_FILTER_LZF_VERSION
constexpr unsigned kLzfVersion = 0x0105;

// Records, as h5py's filter does, the size of a chunk beside the versions.
herr_t lzf_set_local(hid_t dcpl, hid_t type, hid_t) {
  unsigned flags = 0;
  std::size_t count = 8;
  unsigned values[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (H5Pget_filter_by_id2(dcpl, kLzf, &flags, &count, values, 0, nullptr, nullptr) < 0) {
    return -1;
  }
  count = std::max<std::size_t>(count, 3);
  if (values[0] == 0) {
    values[0] = kLzfFilterRevision;
  }
  if (values[1] == 0) {
    values[1] = kLzfVersion;
  }
  hsize_t chunk[32];
  const int rank = H5Pget_chunk(dcpl, 32, chunk);
  if (rank < 0) {
    return -1;
  }
  std::size_t bytes = H5Tget_size(type);
  for (int i = 0; i < rank; ++i) {
    bytes *= static_cast<std::size_t>(chunk[i]);
  }
  values[2] = static_cast<unsigned>(bytes);
  return H5Pmodify_filter(dcpl, kLzf, flags, count, values) < 0 ? -1 : 1;
}

// Compresses a chunk, or fails when that would not make it smaller: the
// filter is optional, and HDF5 then stores the chunk as it is.
std::size_t lzf_filter(unsigned flags, std::size_t count, const unsigned values[],
                       std::size_t bytes, std::size_t* buffer_size, void** buffer) {
  if ((flags & H5Z_FLAG_REVERSE) != 0) {
    const std::size_t room = count >= 3 && values[2] > 0 ? values[2] : *buffer_size * 8;
    void* const out = H5allocate_memory(room, false);
    if (out == nullptr) {
      return 0;
    }
    std::size_t written = 0;
    const mic::h5::LzfStatus status = mic::h5::lzf_decode(
        std::span<const std::byte>(static_cast<const std::byte*>(*buffer), bytes),
        std::span<std::byte>(static_cast<std::byte*>(out), room), written);
    if (status != mic::h5::LzfStatus::ok) {
      H5free_memory(out);
      return 0;
    }
    H5free_memory(*buffer);
    *buffer = out;
    *buffer_size = room;
    return written;
  }
  const auto* const in = static_cast<const std::uint8_t*>(*buffer);
  const std::vector<std::uint8_t> packed = lzf_compress(std::vector<std::uint8_t>(in, in + bytes));
  if (packed.size() + 1 > bytes) {  // as liblzf: no room left for the result
    return 0;
  }
  void* const out = H5allocate_memory(packed.size(), false);
  if (out == nullptr) {
    return 0;
  }
  std::memcpy(out, packed.data(), packed.size());
  H5free_memory(*buffer);
  *buffer = out;
  *buffer_size = packed.size();
  return packed.size();
}

void register_lzf() {
  static const H5Z_class2_t filter = {H5Z_CLASS_T_VERS, kLzf,       1,          1,
                                      "lzf",            nullptr,    lzf_set_local, lzf_filter};
  must(H5Zregister(&filter), "cannot register the LZF filter");
}

PropertyList creation(const Layout& layout) {
  PropertyList plist(H5Pcreate(H5P_DATASET_CREATE));
  if (!plist) {
    fail("cannot make a creation property list");
  }
  if (layout.chunk.empty()) {
    if (layout.gzip >= 0 || layout.shuffle || layout.fletcher32 || layout.lzf ||
        layout.unknown_filter != 0) {
      fail("a filter needs chunks");
    }
    return plist;
  }
  must(H5Pset_chunk(plist.get(), static_cast<int>(layout.chunk.size()), layout.chunk.data()),
       "cannot set the chunk shape");
  // The order h5py gives them: shuffle, the compressor, the checksum.
  if (layout.shuffle) {
    must(H5Pset_shuffle(plist.get()), "cannot add the shuffle filter");
  }
  if (layout.gzip >= 0) {
    must(H5Pset_deflate(plist.get(), static_cast<unsigned>(layout.gzip)),
         "cannot add the gzip filter");
  }
  if (layout.lzf) {
    register_lzf();
    must(H5Pset_filter(plist.get(), kLzf, H5Z_FLAG_OPTIONAL, 0, nullptr),
         "cannot add the LZF filter");
  }
  if (layout.unknown_filter != 0) {
    const unsigned values[4] = {0, 0, 0, 0};
    must(H5Pset_filter(plist.get(), static_cast<H5Z_filter_t>(layout.unknown_filter),
                       H5Z_FLAG_OPTIONAL, 4, values),
         "cannot name an unknown filter");
  }
  if (layout.fletcher32) {
    must(H5Pset_fletcher32(plist.get()), "cannot add the checksum filter");
  }
  return plist;
}

// Names outside ASCII are stored as UTF-8, as h5py stores them.
PropertyList utf8_attribute_names() {
  PropertyList plist(H5Pcreate(H5P_ATTRIBUTE_CREATE));
  if (!plist || H5Pset_char_encoding(plist.get(), H5T_CSET_UTF8) < 0) {
    fail("cannot make an attribute property list");
  }
  return plist;
}

std::vector<const char*> pointers(const std::vector<std::string>& values) {
  std::vector<const char*> out;
  out.reserve(values.size());
  for (const std::string& value : values) {
    out.push_back(value.c_str());
  }
  return out;
}

}  // namespace

Datatype bool_type() {
  Datatype type(H5Tenum_create(H5T_STD_I8LE));
  const std::int8_t no = 0;
  const std::int8_t yes = 1;
  if (!type || H5Tenum_insert(type.get(), "FALSE", &no) < 0 ||
      H5Tenum_insert(type.get(), "TRUE", &yes) < 0) {
    fail("cannot make the boolean type");
  }
  return type;
}

Datatype text_type() {
  Datatype type(H5Tcopy(H5T_C_S1));
  if (!type || H5Tset_size(type.get(), H5T_VARIABLE) < 0 ||
      H5Tset_cset(type.get(), H5T_CSET_UTF8) < 0) {
    fail("cannot make the text type");
  }
  return type;
}

Datatype fixed_text_type(std::size_t size) {
  Datatype type(H5Tcopy(H5T_C_S1));
  if (!type || H5Tset_size(type.get(), size) < 0 ||
      H5Tset_strpad(type.get(), H5T_STR_NULLPAD) < 0) {
    fail("cannot make the fixed text type");
  }
  return type;
}

Datatype half_type(bool big_endian) {
  Datatype type(H5Tcopy(H5T_IEEE_F32LE));
  if (!type || H5Tset_fields(type.get(), 15, 10, 5, 0, 10) < 0 ||
      H5Tset_size(type.get(), 2) < 0 || H5Tset_ebias(type.get(), 15) < 0 ||
      (big_endian && H5Tset_order(type.get(), H5T_ORDER_BE) < 0)) {
    fail("cannot make the half-precision type");
  }
  return type;
}

Datatype image_type(const std::string& dtype, bool big_endian) {
  hid_t base = -1;
  if (dtype == "uint8") {
    base = H5T_STD_U8LE;
  } else if (dtype == "uint16") {
    base = big_endian ? H5T_STD_U16BE : H5T_STD_U16LE;
  } else if (dtype == "int16") {
    base = big_endian ? H5T_STD_I16BE : H5T_STD_I16LE;
  } else if (dtype == "float32") {
    base = big_endian ? H5T_IEEE_F32BE : H5T_IEEE_F32LE;
  } else if (dtype == "float64") {
    base = big_endian ? H5T_IEEE_F64BE : H5T_IEEE_F64LE;
  } else if (dtype == "float16") {
    return half_type(big_endian);
  } else {
    fail("no image type " + dtype);
  }
  Datatype type(H5Tcopy(base));
  if (!type) {
    fail("cannot copy a type");
  }
  return type;
}

std::size_t image_element_size(const std::string& dtype) {
  if (dtype == "uint8") {
    return 1;
  }
  if (dtype == "uint16" || dtype == "int16" || dtype == "float16") {
    return 2;
  }
  if (dtype == "float32") {
    return 4;
  }
  if (dtype == "float64") {
    return 8;
  }
  fail("no image type " + dtype);
}

File create(const std::string& path) {
  File file(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT));
  if (!file) {
    fail("cannot create " + path);
  }
  return file;
}

File reopen(const std::string& path) {
  File file(H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT));
  if (!file) {
    fail("cannot open " + path);
  }
  return file;
}

void dataset(hid_t location, const std::string& name, hid_t file_type, hid_t memory_type,
             const std::vector<hsize_t>& shape, const void* data, const Layout& layout) {
  const Dataspace space = space_of(shape);
  const PropertyList plist = creation(layout);
  const Dataset made(H5Dcreate2(location, name.c_str(), file_type, space.get(), H5P_DEFAULT,
                                plist.get(), H5P_DEFAULT));
  if (!made) {
    fail("cannot create dataset " + name);
  }
  bool empty = false;
  for (const hsize_t extent : shape) {
    empty = empty || extent == 0;
  }
  if (!empty) {
    must(H5Dwrite(made.get(), memory_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data),
         "cannot write dataset " + name);
  }
}

void bools(hid_t location, const std::string& name, const std::vector<std::uint8_t>& values,
           std::vector<hsize_t> shape) {
  if (shape.empty()) {
    shape = {static_cast<hsize_t>(values.size())};
  }
  const Datatype type = bool_type();
  dataset(location, name, type.get(), type.get(), shape, values.data());
}

void texts(hid_t location, const std::string& name, const std::vector<std::string>& values) {
  const Datatype type = text_type();
  const std::vector<const char*> data = pointers(values);
  dataset(location, name, type.get(), type.get(), {static_cast<hsize_t>(values.size())},
          data.data());
}

void fixed_texts(hid_t location, const std::string& name,
                 const std::vector<std::string>& values, std::size_t size) {
  const Datatype type = fixed_text_type(size);
  std::vector<char> data(values.size() * size, '\0');
  for (std::size_t i = 0; i < values.size(); ++i) {
    std::memcpy(data.data() + i * size, values[i].data(), std::min(size, values[i].size()));
  }
  dataset(location, name, type.get(), type.get(), {static_cast<hsize_t>(values.size())},
          data.data());
}

void text(hid_t location, const std::string& name, const std::string& value) {
  const Datatype type = text_type();
  const char* const data = value.c_str();
  dataset(location, name, type.get(), type.get(), {}, &data);
}

void remove(hid_t location, const std::string& name) {
  must(H5Ldelete(location, name.c_str(), H5P_DEFAULT), "cannot remove " + name);
}

Group group(hid_t location, const std::string& name) {
  Group made(H5Gcreate2(location, name.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
  if (!made) {
    fail("cannot create group " + name);
  }
  return made;
}

void soft_link(hid_t location, const std::string& name, const std::string& target) {
  must(H5Lcreate_soft(target.c_str(), location, name.c_str(), H5P_DEFAULT, H5P_DEFAULT),
       "cannot link " + name);
}

void references(hid_t file, const std::string& name, const std::string& target,
                std::size_t count) {
  hobj_ref_t one{};
  must(H5Rcreate(&one, file, target.c_str(), H5R_OBJECT, -1), "cannot refer to " + target);
  const std::vector<hobj_ref_t> all(count, one);
  dataset(file, name, H5T_STD_REF_OBJ, H5T_STD_REF_OBJ, {static_cast<hsize_t>(count)},
          all.data());
}

void attr_raw(hid_t object, const std::string& name, hid_t file_type, hid_t memory_type,
              const std::vector<hsize_t>& shape, const void* data) {
  const Dataspace space = space_of(shape);
  const PropertyList names = utf8_attribute_names();
  const Attribute made(
      H5Acreate2(object, name.c_str(), file_type, space.get(), names.get(), H5P_DEFAULT));
  if (!made) {
    fail("cannot create attribute " + name);
  }
  must(H5Awrite(made.get(), memory_type, data), "cannot write attribute " + name);
}

void attr_text(hid_t object, const std::string& name, const std::string& value) {
  const Datatype type = text_type();
  const char* const data = value.c_str();
  attr_raw(object, name, type.get(), type.get(), {}, &data);
}

void attr_texts(hid_t object, const std::string& name, const std::vector<std::string>& values) {
  const Datatype type = text_type();
  const std::vector<const char*> data = pointers(values);
  attr_raw(object, name, type.get(), type.get(), {static_cast<hsize_t>(values.size())},
           data.data());
}

void attr_reference(hid_t object, hid_t file, const std::string& name,
                    const std::string& target) {
  hobj_ref_t one{};
  must(H5Rcreate(&one, file, target.c_str(), H5R_OBJECT, -1), "cannot refer to " + target);
  attr_raw(object, name, H5T_STD_REF_OBJ, H5T_STD_REF_OBJ, {}, &one);
}

void attr_empty_float(hid_t object, const std::string& name) {
  const Dataspace space(H5Screate(H5S_NULL));
  const PropertyList names = utf8_attribute_names();
  const Attribute made(H5Acreate2(object, name.c_str(), H5T_IEEE_F32LE, space.get(), names.get(),
                                  H5P_DEFAULT));
  if (!space || !made) {
    fail("cannot create attribute " + name);
  }
}

ChunkCount chunk_count(const std::string& path, const std::string& name) {
  const File file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT));
  const Dataset opened(file ? H5Dopen2(file.get(), name.c_str(), H5P_DEFAULT) : -1);
  if (!opened) {
    fail("cannot open " + name + " of " + path);
  }
  hsize_t chunks = 0;
  must(H5Dget_num_chunks(opened.get(), H5S_ALL, &chunks), "cannot count the chunks");
  ChunkCount count;
  for (hsize_t i = 0; i < chunks; ++i) {
    unsigned mask = 0;
    must(H5Dget_chunk_info(opened.get(), H5S_ALL, i, nullptr, &mask, nullptr, nullptr),
         "cannot look at a chunk");
    ++(mask == 0 ? count.filtered : count.skipped);
  }
  return count;
}

}  // namespace mic::kit::h5w
