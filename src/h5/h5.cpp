#include "h5/h5.h"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>

namespace mic::h5 {

namespace {

// H5Ewalk2 callback: collects each stack entry's description. Called from C,
// so nothing may escape it.
herr_t collect_error(unsigned /*n*/, const H5E_error2_t* entry, void* data) noexcept {
  try {
    auto* out = static_cast<std::vector<std::string>*>(data);
    if (entry != nullptr && entry->desc != nullptr && entry->desc[0] != '\0') {
      out->emplace_back(entry->desc);
    }
  } catch (...) {
  }
  return 0;
}

// H5Literate2 callback: collects link names.
herr_t collect_link(hid_t /*group*/, const char* name, const H5L_info2_t* /*info*/,
                    void* data) noexcept {
  try {
    static_cast<std::vector<std::string>*>(data)->emplace_back(name);
  } catch (...) {
    return -1;
  }
  return 0;
}

// H5Aiterate2 callback: collects attribute names.
herr_t collect_attribute(hid_t /*object*/, const char* name, const H5A_info_t* /*info*/,
                         void* data) noexcept {
  try {
    static_cast<std::vector<std::string>*>(data)->emplace_back(name);
  } catch (...) {
    return -1;
  }
  return 0;
}

// h5py stores numpy bool as an enum over int8 with members FALSE and TRUE.
bool is_h5py_bool(hid_t type) {
  if (H5Tget_class(type) != H5T_ENUM || H5Tget_nmembers(type) != 2) {
    return false;
  }
  bool has_false = false;
  bool has_true = false;
  for (unsigned i = 0; i < 2; ++i) {
    char* name = H5Tget_member_name(type, i);
    if (name == nullptr) {
      return false;
    }
    has_false = has_false || std::strcmp(name, "FALSE") == 0;
    has_true = has_true || std::strcmp(name, "TRUE") == 0;
    H5free_memory(name);
  }
  return has_false && has_true;
}

std::string dtype_name(hid_t type) {
  const std::size_t bits = H5Tget_size(type) * 8;
  switch (H5Tget_class(type)) {
    case H5T_INTEGER:
      return (H5Tget_sign(type) == H5T_SGN_NONE ? "uint" : "int") + std::to_string(bits);
    case H5T_FLOAT:
      return "float" + std::to_string(bits);
    case H5T_STRING:
      return H5Tis_variable_str(type) > 0 ? "str" : "bytes" + std::to_string(bits / 8);
    case H5T_ENUM:
      return is_h5py_bool(type) ? "bool" : "enum" + std::to_string(bits);
    case H5T_COMPOUND:
      return "compound";
    case H5T_ARRAY:
      return "array";
    case H5T_VLEN:
      return "vlen";
    case H5T_REFERENCE:
      return "reference";
    case H5T_OPAQUE:
      return "opaque";
    case H5T_BITFIELD:
      return "bitfield" + std::to_string(bits);
    default:
      return "unknown";
  }
}

std::string filter_name(H5Z_filter_t id, const char* reported) {
  switch (id) {
    case H5Z_FILTER_DEFLATE:
      return "gzip";
    case H5Z_FILTER_SHUFFLE:
      return "shuffle";
    case H5Z_FILTER_FLETCHER32:
      return "fletcher32";
    case H5Z_FILTER_SZIP:
      return "szip";
    case H5Z_FILTER_NBIT:
      return "nbit";
    case H5Z_FILTER_SCALEOFFSET:
      return "scaleoffset";
    case 32000:  // registered id of h5py's LZF filter
      return "lzf";
    default:
      break;
  }
  if (reported != nullptr && reported[0] != '\0') {
    return reported;
  }
  return "filter" + std::to_string(static_cast<int>(id));
}

std::uint64_t element_count_of(hid_t space) {
  const hssize_t n = H5Sget_simple_extent_npoints(space);
  if (n < 0) {
    fail("cannot read the dataspace size");
  }
  return static_cast<std::uint64_t>(n);
}

// Whether the stored bytes of an element are its x86-64 in-memory value.
bool is_plain_little_endian(hid_t type) {
  const std::size_t size = H5Tget_size(type);
  switch (H5Tget_class(type)) {
    case H5T_INTEGER:
      return H5Tget_precision(type) == size * 8 && H5Tget_offset(type) == 0 &&
             (size == 1 || H5Tget_order(type) == H5T_ORDER_LE);
    case H5T_FLOAT:
      return (size == 2 && H5Tequal(type, H5T_IEEE_F16LE) > 0) ||
             (size == 4 && H5Tequal(type, H5T_IEEE_F32LE) > 0) ||
             (size == 8 && H5Tequal(type, H5T_IEEE_F64LE) > 0);
    default:
      return false;
  }
}

// One native integer of the given width at p, widened to 64 bits.
std::int64_t widen_integer(const unsigned char* p, std::size_t size, bool is_signed) {
  switch (size) {
    case 1: {
      std::uint8_t v = 0;
      std::memcpy(&v, p, sizeof v);
      return is_signed ? static_cast<std::int8_t>(v) : static_cast<std::int64_t>(v);
    }
    case 2: {
      std::uint16_t v = 0;
      std::memcpy(&v, p, sizeof v);
      return is_signed ? static_cast<std::int16_t>(v) : static_cast<std::int64_t>(v);
    }
    case 4: {
      std::uint32_t v = 0;
      std::memcpy(&v, p, sizeof v);
      return is_signed ? static_cast<std::int32_t>(v) : static_cast<std::int64_t>(v);
    }
    default: {
      std::int64_t v = 0;
      std::memcpy(&v, p, sizeof v);
      return v;
    }
  }
}

// ---- LZF ----------------------------------------------------------------------

// The most a stream of in_size bytes can decode to: the densest item is a
// three-byte back reference that copies 264 bytes.
std::size_t lzf_largest_output(std::size_t in_size) noexcept {
  const std::size_t limit = std::numeric_limits<std::size_t>::max();
  return in_size > (limit - 264) / 88 ? limit : in_size * 88 + 264;
}

// The filter HDF5 calls for a chunk. Reading only: asked to compress, it
// reports failure (0), as the registration says it has no encoder. Called
// from C, so nothing may escape it.
std::size_t lzf_filter(unsigned flags, std::size_t value_count, const unsigned values[],
                       std::size_t byte_count, std::size_t* buffer_size,
                       void** buffer) noexcept {
  if ((flags & H5Z_FLAG_REVERSE) == 0 || buffer == nullptr || *buffer == nullptr ||
      buffer_size == nullptr) {
    return 0;
  }
  // h5py records the chunk's decoded size as the filter's third value.
  std::size_t capacity = value_count >= 3 && values != nullptr && values[2] != 0
                             ? static_cast<std::size_t>(values[2])
                             : *buffer_size;
  const std::size_t largest = lzf_largest_output(byte_count);
  capacity = std::clamp<std::size_t>(capacity, 1, largest);
  const std::span<const std::byte> in(static_cast<const std::byte*>(*buffer), byte_count);
  for (;;) {
    // HDF5 frees the buffer a filter hands back, so it must come from HDF5.
    void* out = H5allocate_memory(capacity, false);
    if (out == nullptr) {
      return 0;
    }
    std::size_t written = 0;
    const LzfStatus status =
        lzf_decode(in, std::span<std::byte>(static_cast<std::byte*>(out), capacity), written);
    if (status == LzfStatus::ok) {
      H5free_memory(*buffer);
      *buffer = out;
      *buffer_size = capacity;
      return written;
    }
    H5free_memory(out);
    if (status == LzfStatus::corrupt || capacity >= largest) {
      return 0;
    }
    capacity = capacity > largest / 2 ? largest : capacity * 2;
  }
}

}  // namespace

std::recursive_mutex& library_mutex() {
  static std::recursive_mutex mutex;
  return mutex;
}

bool filter_available(H5Z_filter_t filter) { return H5Zfilter_avail(filter) > 0; }

void fail(const std::string& what) {
  std::vector<std::string> stack;
  // Upward = most specific entry first.
  H5Ewalk2(H5E_DEFAULT, H5E_WALK_UPWARD, collect_error, &stack);
  H5Eclear2(H5E_DEFAULT);
  std::string message = what;
  const std::size_t shown = std::min<std::size_t>(stack.size(), 2);
  for (std::size_t i = 0; i < shown; ++i) {
    message += i == 0 ? " (HDF5: " : "; ";
    message += stack[i];
  }
  if (shown > 0) {
    message += ")";
  }
  throw Error(message);
}

void quiet_errors() {
  if (H5open() < 0) {
    throw Error("the HDF5 library failed to initialise");
  }
  H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
  register_filters();
}

std::string library_version() {
  unsigned major = 0;
  unsigned minor = 0;
  unsigned release = 0;
  if (H5get_libversion(&major, &minor, &release) < 0) {
    fail("cannot read the HDF5 library version");
  }
  return std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(release);
}

File open_file(const std::string& path, unsigned flags) {
  register_filters();
  File file(H5Fopen(path.c_str(), flags, H5P_DEFAULT));
  if (!file) {
    fail("cannot open '" + path + "'");
  }
  return file;
}

Dataset open_dataset(hid_t location, const std::string& name) {
  Dataset dataset(H5Dopen2(location, name.c_str(), H5P_DEFAULT));
  if (!dataset) {
    fail("cannot open dataset '" + name + "'");
  }
  return dataset;
}

Dataset open_dataset(hid_t location, const std::string& name, std::size_t chunk_cache_bytes,
                     std::size_t chunks) {
  // Chunks are found in the cache by a hash of their position, and two that
  // share a slot evict each other: far more slots than chunks keeps a cache
  // that has the room from thrashing. The default is 521.
  const std::size_t slots = std::max<std::size_t>(20011, 16 * chunks + 1);
  const PropertyList access(H5Pcreate(H5P_DATASET_ACCESS));
  if (!access || H5Pset_chunk_cache(access.get(), slots, chunk_cache_bytes,
                                    H5D_CHUNK_CACHE_W0_DEFAULT) < 0) {
    fail("cannot size the chunk cache for dataset '" + name + "'");
  }
  Dataset dataset(H5Dopen2(location, name.c_str(), access.get()));
  if (!dataset) {
    fail("cannot open dataset '" + name + "'");
  }
  return dataset;
}

bool link_exists(hid_t location, const std::string& name) {
  const htri_t found = H5Lexists(location, name.c_str(), H5P_DEFAULT);
  if (found < 0) {
    fail("cannot look up '" + name + "'");
  }
  return found > 0;
}

bool is_dataset(hid_t location, const std::string& name) {
  if (!link_exists(location, name)) {
    return false;
  }
  H5O_info2_t info{};
  if (H5Oget_info_by_name3(location, name.c_str(), &info, H5O_INFO_BASIC, H5P_DEFAULT) < 0) {
    fail("cannot inspect '" + name + "'");
  }
  return info.type == H5O_TYPE_DATASET;
}

ObjectKind object_kind(hid_t location, const std::string& name) {
  if (!link_exists(location, name)) {
    return ObjectKind::missing;
  }
  // A soft or external link can be there and lead nowhere.
  const htri_t reachable = H5Oexists_by_name(location, name.c_str(), H5P_DEFAULT);
  if (reachable <= 0) {
    H5Eclear2(H5E_DEFAULT);
    return ObjectKind::missing;
  }
  H5O_info2_t info{};
  if (H5Oget_info_by_name3(location, name.c_str(), &info, H5O_INFO_BASIC, H5P_DEFAULT) < 0) {
    fail("cannot inspect '" + name + "'");
  }
  switch (info.type) {
    case H5O_TYPE_DATASET:
      return ObjectKind::dataset;
    case H5O_TYPE_GROUP:
      return ObjectKind::group;
    case H5O_TYPE_NAMED_DATATYPE:
      return ObjectKind::named_type;
    default:
      return ObjectKind::other;
  }
}

std::vector<std::string> link_names(hid_t location) {
  std::vector<std::string> names;
  if (H5Literate2(location, H5_INDEX_NAME, H5_ITER_INC, nullptr, collect_link, &names) < 0) {
    fail("cannot list the group's members");
  }
  return names;
}

std::vector<std::string> attribute_names(hid_t object) {
  std::vector<std::string> names;
  if (H5Aiterate2(object, H5_INDEX_NAME, H5_ITER_INC, nullptr, collect_attribute, &names) < 0) {
    fail("cannot list the object's attributes");
  }
  return names;
}

std::uint64_t DatasetInfo::element_count() const noexcept {
  std::uint64_t n = 1;
  for (const hsize_t d : shape) {
    n *= static_cast<std::uint64_t>(d);
  }
  return n;
}

DatasetInfo describe(const Dataset& dataset) {
  DatasetInfo info;

  const Dataspace space(H5Dget_space(dataset.get()));
  if (!space) {
    fail("cannot read the dataset's dataspace");
  }
  const int rank = H5Sget_simple_extent_ndims(space.get());
  if (rank < 0) {
    fail("cannot read the dataset's rank");
  }
  info.shape.resize(static_cast<std::size_t>(rank));
  if (rank > 0 && H5Sget_simple_extent_dims(space.get(), info.shape.data(), nullptr) < 0) {
    fail("cannot read the dataset's shape");
  }

  const Datatype type(H5Dget_type(dataset.get()));
  if (!type) {
    fail("cannot read the dataset's datatype");
  }
  info.dtype = dtype_name(type.get());
  info.element_size = H5Tget_size(type.get());

  const PropertyList plist(H5Dget_create_plist(dataset.get()));
  if (!plist) {
    fail("cannot read the dataset's creation properties");
  }
  switch (H5Pget_layout(plist.get())) {
    case H5D_COMPACT:
      info.layout = Layout::compact;
      break;
    case H5D_CONTIGUOUS:
      info.layout = Layout::contiguous;
      break;
    case H5D_CHUNKED:
      info.layout = Layout::chunked;
      break;
    case H5D_VIRTUAL:
      info.layout = Layout::virtual_;
      break;
    default:
      info.layout = Layout::unknown;
      break;
  }
  if (info.layout == Layout::chunked) {
    info.chunk.resize(info.shape.size());
    if (H5Pget_chunk(plist.get(), rank, info.chunk.data()) < 0) {
      fail("cannot read the dataset's chunk shape");
    }
  }

  const int filter_count = H5Pget_nfilters(plist.get());
  if (filter_count < 0) {
    fail("cannot read the dataset's filter pipeline");
  }
  for (int i = 0; i < filter_count; ++i) {
    unsigned flags = 0;
    std::size_t value_count = 0;
    unsigned config = 0;
    std::array<char, 64> name{};
    const H5Z_filter_t id = H5Pget_filter2(plist.get(), static_cast<unsigned>(i), &flags,
                                           &value_count, nullptr, name.size(), name.data(),
                                           &config);
    if (id < 0) {
      fail("cannot read a filter in the dataset's pipeline");
    }
    info.filters.push_back(filter_name(id, name.data()));
    info.filter_ids.push_back(id);
    if (!filter_available(id)) {
      info.unavailable_filters.push_back(info.filters.back());
    }
  }

  info.plain_little_endian = is_plain_little_endian(type.get());
  info.holds_references = H5Tdetect_class(type.get(), H5T_REFERENCE) > 0;

  // Variable-length data lives in the file's heap, not at the dataset's
  // address, so only fixed-size numeric elements qualify. A dataset kept in
  // external files has no address in this one.
  const H5T_class_t type_class = H5Tget_class(type.get());
  const bool fixed_numeric =
      type_class == H5T_INTEGER || type_class == H5T_FLOAT || type_class == H5T_ENUM;
  const bool in_this_file = H5Pget_external_count(plist.get()) == 0;
  if (info.layout == Layout::contiguous && info.filters.empty() && fixed_numeric &&
      in_this_file) {
    const haddr_t offset = H5Dget_offset(dataset.get());
    if (offset != HADDR_UNDEF) {
      info.file_offset = static_cast<std::uint64_t>(offset);
    }
  }
  return info;
}

std::string shape_text(const std::vector<hsize_t>& shape) {
  std::string out = "(";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    out += std::to_string(shape[i]);
    if (i + 1 < shape.size()) {
      out += ", ";
    } else if (shape.size() == 1) {
      out += ",";
    }
  }
  return out + ")";
}

std::string layout_text(const DatasetInfo& info) {
  std::string out;
  switch (info.layout) {
    case Layout::compact:
      out = "compact";
      break;
    case Layout::contiguous:
      out = "contiguous";
      break;
    case Layout::chunked:
      out = "chunked " + shape_text(info.chunk);
      break;
    case Layout::virtual_:
      out = "virtual";
      break;
    case Layout::unknown:
      out = "unknown layout";
      break;
  }
  for (const auto& filter : info.filters) {
    out += " +" + filter;
  }
  return out;
}

std::vector<std::string> read_strings(const Dataset& dataset) {
  const Datatype file_type(H5Dget_type(dataset.get()));
  if (!file_type) {
    fail("cannot read the dataset's datatype");
  }
  if (H5Tget_class(file_type.get()) != H5T_STRING) {
    throw Error("the dataset does not hold strings");
  }
  const Dataspace space(H5Dget_space(dataset.get()));
  if (!space) {
    fail("cannot read the dataset's dataspace");
  }
  const std::uint64_t count = element_count_of(space.get());
  std::vector<std::string> out;
  out.reserve(count);
  if (count == 0) {
    return out;
  }

  if (H5Tis_variable_str(file_type.get()) > 0) {
    // HDF5 allocates one C string per element; H5Treclaim frees them.
    const Datatype memory_type(H5Tcopy(H5T_C_S1));
    if (!memory_type || H5Tset_size(memory_type.get(), H5T_VARIABLE) < 0 ||
        H5Tset_cset(memory_type.get(), H5Tget_cset(file_type.get())) < 0) {
      fail("cannot build the in-memory string type");
    }
    std::vector<char*> raw(count, nullptr);
    if (H5Dread(dataset.get(), memory_type.get(), H5S_ALL, H5S_ALL, H5P_DEFAULT, raw.data()) <
        0) {
      fail("cannot read the string dataset");
    }
    try {
      for (const char* s : raw) {
        out.emplace_back(s != nullptr ? s : "");
      }
    } catch (...) {
      H5Treclaim(memory_type.get(), space.get(), H5P_DEFAULT, raw.data());
      throw;
    }
    H5Treclaim(memory_type.get(), space.get(), H5P_DEFAULT, raw.data());
    return out;
  }

  // Fixed-length: read the stored bytes as they are, then trim the padding.
  const std::size_t width = H5Tget_size(file_type.get());
  std::vector<char> raw(count * width);
  if (H5Dread(dataset.get(), file_type.get(), H5S_ALL, H5S_ALL, H5P_DEFAULT, raw.data()) < 0) {
    fail("cannot read the string dataset");
  }
  const bool space_padded = H5Tget_strpad(file_type.get()) == H5T_STR_SPACEPAD;
  for (std::uint64_t i = 0; i < count; ++i) {
    const char* begin = raw.data() + i * width;
    std::size_t length = 0;
    while (length < width && begin[length] != '\0') {
      ++length;
    }
    if (space_padded) {
      while (length > 0 && begin[length - 1] == ' ') {
        --length;
      }
    }
    out.emplace_back(begin, length);
  }
  return out;
}

std::vector<std::int64_t> read_integers(const Dataset& dataset) {
  const Datatype file_type(H5Dget_type(dataset.get()));
  if (!file_type) {
    fail("cannot read the dataset's datatype");
  }
  const H5T_class_t type_class = H5Tget_class(file_type.get());
  if (type_class != H5T_INTEGER && type_class != H5T_ENUM) {
    throw Error("the dataset does not hold integers");
  }
  const Dataspace space(H5Dget_space(dataset.get()));
  if (!space) {
    fail("cannot read the dataset's dataspace");
  }
  const std::uint64_t count = element_count_of(space.get());
  std::vector<std::int64_t> out(count);
  if (count == 0) {
    return out;
  }

  if (type_class == H5T_INTEGER) {
    if (H5Dread(dataset.get(), H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data()) <
        0) {
      fail("cannot read the integer dataset");
    }
    return out;
  }

  // An enumeration: read its values in the native form of its own integer
  // base type, then widen them here.
  const Datatype native_type(H5Tget_native_type(file_type.get(), H5T_DIR_ASCEND));
  if (!native_type) {
    fail("cannot build the in-memory enumeration type");
  }
  const Datatype base_type(H5Tget_super(native_type.get()));
  if (!base_type) {
    fail("cannot read the enumeration's base type");
  }
  const std::size_t size = H5Tget_size(native_type.get());
  if (size != 1 && size != 2 && size != 4 && size != 8) {
    throw Error("the enumeration has an unsupported width");
  }
  const bool is_signed = H5Tget_sign(base_type.get()) != H5T_SGN_NONE;
  std::vector<unsigned char> raw(count * size);
  if (H5Dread(dataset.get(), native_type.get(), H5S_ALL, H5S_ALL, H5P_DEFAULT, raw.data()) < 0) {
    fail("cannot read the enumeration dataset");
  }
  for (std::uint64_t i = 0; i < count; ++i) {
    out[i] = widen_integer(raw.data() + i * size, size, is_signed);
  }
  return out;
}

void read_rows(const Dataset& dataset, hsize_t first, hsize_t count, hid_t memory_type,
               void* out) {
  const Dataspace file_space(H5Dget_space(dataset.get()));
  if (!file_space) {
    fail("cannot read the dataset's dataspace");
  }
  const int rank = H5Sget_simple_extent_ndims(file_space.get());
  if (rank < 1) {
    throw Error("the dataset has no rows");
  }
  std::vector<hsize_t> extent(static_cast<std::size_t>(rank));
  if (H5Sget_simple_extent_dims(file_space.get(), extent.data(), nullptr) < 0) {
    fail("cannot read the dataset's shape");
  }
  if (first > extent[0] || count > extent[0] - first) {
    throw Error("rows " + std::to_string(first) + " to " + std::to_string(first + count) +
                " are outside the dataset's " + std::to_string(extent[0]) + " rows");
  }
  if (count == 0) {
    return;
  }
  std::vector<hsize_t> start(extent.size(), 0);
  start[0] = first;
  extent[0] = count;
  if (H5Sselect_hyperslab(file_space.get(), H5S_SELECT_SET, start.data(), nullptr,
                          extent.data(), nullptr) < 0) {
    fail("cannot select rows of the dataset");
  }
  const Dataspace memory_space(H5Screate_simple(rank, extent.data(), nullptr));
  if (!memory_space) {
    fail("cannot build the in-memory dataspace");
  }
  if (H5Dread(dataset.get(), memory_type, memory_space.get(), file_space.get(), H5P_DEFAULT,
              out) < 0) {
    fail("cannot read rows " + std::to_string(first) + " to " +
         std::to_string(first + count) + " of the dataset");
  }
}

void read_all(const Dataset& dataset, hid_t memory_type, void* out) {
  const Dataspace space(H5Dget_space(dataset.get()));
  if (!space) {
    fail("cannot read the dataset's dataspace");
  }
  if (element_count_of(space.get()) == 0) {
    return;
  }
  if (H5Dread(dataset.get(), memory_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, out) < 0) {
    fail("cannot read the dataset");
  }
}

namespace {

// A variable-length UTF-8 string type, as h5py writes for str.
Datatype utf8_string_type() {
  Datatype type(H5Tcopy(H5T_C_S1));
  if (!type || H5Tset_size(type.get(), H5T_VARIABLE) < 0 ||
      H5Tset_cset(type.get(), H5T_CSET_UTF8) < 0) {
    fail("cannot build the string type");
  }
  return type;
}

Dataspace scalar_space() {
  Dataspace space(H5Screate(H5S_SCALAR));
  if (!space) {
    fail("cannot build a scalar dataspace");
  }
  return space;
}

// Opens an attribute, or returns an empty handle when there is none.
Attribute open_attribute(hid_t object, const std::string& name) {
  const htri_t found = H5Aexists(object, name.c_str());
  if (found < 0) {
    fail("cannot look up attribute '" + name + "'");
  }
  if (found == 0) {
    return Attribute();
  }
  Attribute attribute(H5Aopen(object, name.c_str(), H5P_DEFAULT));
  if (!attribute) {
    fail("cannot open attribute '" + name + "'");
  }
  return attribute;
}

Attribute replace_attribute(hid_t object, const std::string& name, hid_t type, hid_t space) {
  const htri_t found = H5Aexists(object, name.c_str());
  if (found < 0 || (found > 0 && H5Adelete(object, name.c_str()) < 0)) {
    fail("cannot replace attribute '" + name + "'");
  }
  Attribute attribute(H5Acreate2(object, name.c_str(), type, space, H5P_DEFAULT, H5P_DEFAULT));
  if (!attribute) {
    fail("cannot create attribute '" + name + "'");
  }
  return attribute;
}

}  // namespace

std::optional<std::string> read_string_attribute(hid_t object, const std::string& name) {
  const Attribute attribute = open_attribute(object, name);
  if (!attribute) {
    return std::nullopt;
  }
  const Datatype file_type(H5Aget_type(attribute.get()));
  if (!file_type) {
    fail("cannot read the type of attribute '" + name + "'");
  }
  if (H5Tget_class(file_type.get()) != H5T_STRING) {
    throw Error("attribute '" + name + "' is not a string");
  }
  // One string, whichever way it is stored: H5Aread fills as many elements
  // as the attribute has, and there is room here for one.
  const Dataspace space(H5Aget_space(attribute.get()));
  if (!space) {
    fail("cannot read the dataspace of attribute '" + name + "'");
  }
  if (element_count_of(space.get()) != 1) {
    throw Error("attribute '" + name + "' is not a single string");
  }
  if (H5Tis_variable_str(file_type.get()) > 0) {
    const Datatype memory_type(H5Tcopy(H5T_C_S1));
    if (!memory_type || H5Tset_size(memory_type.get(), H5T_VARIABLE) < 0 ||
        H5Tset_cset(memory_type.get(), H5Tget_cset(file_type.get())) < 0) {
      fail("cannot build the in-memory string type");
    }
    // HDF5 allocates the C string; H5Treclaim frees it.
    char* raw = nullptr;
    if (H5Aread(attribute.get(), memory_type.get(), &raw) < 0) {
      fail("cannot read attribute '" + name + "'");
    }
    std::string value;
    try {
      value = raw != nullptr ? raw : "";
    } catch (...) {
      H5Treclaim(memory_type.get(), space.get(), H5P_DEFAULT, &raw);
      throw;
    }
    H5Treclaim(memory_type.get(), space.get(), H5P_DEFAULT, &raw);
    return value;
  }
  const std::size_t width = H5Tget_size(file_type.get());
  std::string value(width, '\0');
  if (width > 0 && H5Aread(attribute.get(), file_type.get(), value.data()) < 0) {
    fail("cannot read attribute '" + name + "'");
  }
  value.resize(std::char_traits<char>::length(value.c_str()));
  if (H5Tget_strpad(file_type.get()) == H5T_STR_SPACEPAD) {
    while (!value.empty() && value.back() == ' ') {
      value.pop_back();
    }
  }
  return value;
}

std::optional<std::int64_t> read_integer_attribute(hid_t object, const std::string& name) {
  const Attribute attribute = open_attribute(object, name);
  if (!attribute) {
    return std::nullopt;
  }
  const Datatype file_type(H5Aget_type(attribute.get()));
  if (!file_type) {
    fail("cannot read the type of attribute '" + name + "'");
  }
  if (H5Tget_class(file_type.get()) != H5T_INTEGER) {
    throw Error("attribute '" + name + "' is not an integer");
  }
  // As for a string: an array of integers would be read past the one below.
  const Dataspace space(H5Aget_space(attribute.get()));
  if (!space) {
    fail("cannot read the dataspace of attribute '" + name + "'");
  }
  if (element_count_of(space.get()) != 1) {
    throw Error("attribute '" + name + "' is not a single integer");
  }
  std::int64_t value = 0;
  if (H5Aread(attribute.get(), H5T_NATIVE_INT64, &value) < 0) {
    fail("cannot read attribute '" + name + "'");
  }
  return value;
}

File create_file(const std::string& path) {
  register_filters();
  File file(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT));
  if (!file) {
    fail("cannot create '" + path + "'");
  }
  return file;
}

void flush(const File& file) {
  if (H5Fflush(file.get(), H5F_SCOPE_GLOBAL) < 0) {
    fail("cannot flush the file");
  }
}

Group create_group(hid_t location, const std::string& name) {
  Group group(H5Gcreate2(location, name.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
  if (!group) {
    fail("cannot create group '" + name + "'");
  }
  return group;
}

Group open_group(hid_t location, const std::string& name) {
  Group group(H5Gopen2(location, name.c_str(), H5P_DEFAULT));
  if (!group) {
    fail("cannot open group '" + name + "'");
  }
  return group;
}

void write_dataset(hid_t location, const std::string& name, hid_t file_type, hid_t memory_type,
                   const std::vector<hsize_t>& shape, const void* data) {
  const Dataspace space(shape.empty()
                            ? H5Screate(H5S_SCALAR)
                            : H5Screate_simple(static_cast<int>(shape.size()), shape.data(),
                                               nullptr));
  if (!space) {
    fail("cannot build the dataspace of '" + name + "'");
  }
  const Dataset dataset(H5Dcreate2(location, name.c_str(), file_type, space.get(), H5P_DEFAULT,
                                   H5P_DEFAULT, H5P_DEFAULT));
  if (!dataset) {
    fail("cannot create dataset '" + name + "'");
  }
  if (element_count_of(space.get()) == 0) {
    return;
  }
  if (H5Dwrite(dataset.get(), memory_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data) < 0) {
    fail("cannot write dataset '" + name + "'");
  }
}

void write_strings(hid_t location, const std::string& name,
                   const std::vector<std::string>& values) {
  const Datatype type = utf8_string_type();
  std::vector<const char*> pointers;
  pointers.reserve(values.size());
  for (const std::string& value : values) {
    pointers.push_back(value.c_str());
  }
  write_dataset(location, name, type.get(), type.get(), {static_cast<hsize_t>(values.size())},
                pointers.data());
}

void write_string(hid_t location, const std::string& name, const std::string& value) {
  const Datatype type = utf8_string_type();
  const char* pointer = value.c_str();
  write_dataset(location, name, type.get(), type.get(), {}, &pointer);
}

void write_attribute(hid_t object, const std::string& name, const std::string& value) {
  const Datatype type = utf8_string_type();
  const Dataspace space = scalar_space();
  const Attribute attribute = replace_attribute(object, name, type.get(), space.get());
  const char* pointer = value.c_str();
  if (H5Awrite(attribute.get(), type.get(), &pointer) < 0) {
    fail("cannot write attribute '" + name + "'");
  }
}

void write_attribute(hid_t object, const std::string& name, std::int64_t value) {
  const Dataspace space = scalar_space();
  const Attribute attribute =
      replace_attribute(object, name, H5T_STD_I64LE, space.get());
  if (H5Awrite(attribute.get(), H5T_NATIVE_INT64, &value) < 0) {
    fail("cannot write attribute '" + name + "'");
  }
}

// ---- chunks decoded without the library ------------------------------------------

namespace {

// H5Dchunk_iter callback: notes where each chunk lies. Called from C, so
// nothing may escape it.
int note_chunk(const hsize_t* offset, unsigned mask, haddr_t address, hsize_t size,
               void* data) noexcept {
  auto& places = *static_cast<std::vector<ChunkPlace>*>(data);
  if (offset != nullptr && offset[0] < places.size() && address != HADDR_UNDEF &&
      size <= std::numeric_limits<std::uint32_t>::max()) {
    places[static_cast<std::size_t>(offset[0])] = {static_cast<std::uint64_t>(address),
                                                   static_cast<std::uint32_t>(size), mask};
  }
  return 0;
}

// HDF5's shuffle filter stores the first byte of every element, then the
// second of every element, and so on; this puts them back together.
void unshuffle(std::span<const std::byte> from, std::byte* to, std::size_t width) noexcept {
  const std::size_t count = width > 1 ? from.size() / width : 0;
  for (std::size_t b = 0; b < width && count > 0; ++b) {
    const std::byte* const source = from.data() + b * count;
    for (std::size_t i = 0; i < count; ++i) {
      to[i * width + b] = source[i];
    }
  }
  // One-byte elements, which the filter leaves alone, and what is left over.
  std::memcpy(to + count * width, from.data() + count * width, from.size() - count * width);
}

}  // namespace

std::optional<std::vector<ChunkStage>> chunk_stages(const DatasetInfo& info) {
  std::vector<ChunkStage> stages;
  int compressors = 0;
  for (const H5Z_filter_t id : info.filter_ids) {
    if (id == H5Z_FILTER_SHUFFLE) {
      if (compressors > 0) {
        return std::nullopt;
      }
      stages.push_back(ChunkStage::shuffle);
    } else if (id == H5Z_FILTER_DEFLATE) {
      stages.push_back(ChunkStage::gzip);
      ++compressors;
    } else if (id == kLzfFilter) {
      stages.push_back(ChunkStage::lzf);
      ++compressors;
    } else {
      return std::nullopt;
    }
  }
  if (compressors > 1 || stages.size() > 32) {
    return std::nullopt;
  }
  return stages;
}

std::vector<ChunkPlace> row_chunks(const Dataset& dataset, hsize_t rows) {
  std::vector<ChunkPlace> places(static_cast<std::size_t>(rows));
  if (H5Dchunk_iter(dataset.get(), H5P_DEFAULT, note_chunk, &places) < 0) {
    fail("cannot list the dataset's chunks");
  }
  return places;
}

bool decode_chunk(std::span<const ChunkStage> stages, std::uint32_t skipped,
                  std::size_t element_size, std::span<std::byte> work, std::size_t stored,
                  std::span<std::byte> spare, std::span<std::byte> out) noexcept {
  const std::size_t size = out.size();
  if (stored > work.size() || work.size() < size || spare.size() < size ||
      size > std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }
  const auto applied = [&](std::size_t i) { return ((skipped >> i) & 1u) == 0; };
  std::size_t left = 0;
  for (std::size_t i = 0; i < stages.size(); ++i) {
    left += applied(i) ? 1 : 0;
  }
  if (left == 0) {
    if (stored == size && size > 0) {
      std::memcpy(out.data(), work.data(), size);
    }
    return stored == size;
  }
  // The stages are undone last first, each from one buffer into the other
  // and the last of them into `out`. The compressor is the last stage that
  // was applied and the shuffles before it keep the size, so whatever a
  // stage gives is `size` bytes or the chunk is damaged.
  std::span<const std::byte> from = work.first(stored);
  bool in_work = true;
  for (std::size_t i = stages.size(); i-- > 0;) {
    if (!applied(i)) {
      continue;
    }
    --left;
    std::byte* const to = left == 0 ? out.data() : (in_work ? spare.data() : work.data());
    switch (stages[i]) {
      case ChunkStage::gzip: {
        uLongf got = static_cast<uLongf>(size);
        if (uncompress(reinterpret_cast<Bytef*>(to), &got,
                       reinterpret_cast<const Bytef*>(from.data()),
                       static_cast<uLong>(from.size())) != Z_OK ||
            got != size) {
          return false;
        }
        break;
      }
      case ChunkStage::lzf: {
        std::size_t got = 0;
        if (lzf_decode(from, std::span<std::byte>(to, size), got) != LzfStatus::ok ||
            got != size) {
          return false;
        }
        break;
      }
      case ChunkStage::shuffle:
        if (from.size() != size) {
          return false;
        }
        unshuffle(from, to, element_size);
        break;
    }
    from = std::span<const std::byte>(to, size);
    in_work = !in_work;
  }
  return true;
}

// ---- LZF ----------------------------------------------------------------------

LzfStatus lzf_decode(std::span<const std::byte> in, std::span<std::byte> out,
                     std::size_t& written) noexcept {
  const auto* const source = reinterpret_cast<const unsigned char*>(in.data());
  auto* const target = reinterpret_cast<unsigned char*>(out.data());
  const std::size_t in_size = in.size();
  const std::size_t capacity = out.size();
  std::size_t ip = 0;
  std::size_t op = 0;
  while (ip < in_size) {
    const unsigned control = source[ip++];
    if (control < 32) {
      // A literal run: the next control + 1 bytes, as they are.
      const std::size_t run = control + 1;
      if (run > in_size - ip) {
        return LzfStatus::corrupt;
      }
      if (run > capacity - op) {
        return LzfStatus::output_full;
      }
      std::memcpy(target + op, source + ip, run);
      ip += run;
      op += run;
      continue;
    }
    // A back reference: three length bits and the high five bits of the
    // distance, a further length byte when the three bits are all set, then
    // the low byte of the distance.
    std::size_t length = control >> 5;
    if (length == 7) {
      if (ip >= in_size) {
        return LzfStatus::corrupt;
      }
      length += source[ip++];
    }
    if (ip >= in_size) {
      return LzfStatus::corrupt;
    }
    const std::size_t distance = (static_cast<std::size_t>(control & 0x1FU) << 8 | source[ip++]) + 1;
    length += 2;
    if (distance > op) {
      return LzfStatus::corrupt;
    }
    if (length > capacity - op) {
      return LzfStatus::output_full;
    }
    // The bytes copied may include ones this copy writes (a distance of one
    // repeats a byte), so they go one at a time, front to back.
    const unsigned char* from = target + op - distance;
    for (std::size_t i = 0; i < length; ++i) {
      target[op + i] = from[i];
    }
    op += length;
  }
  written = op;
  return LzfStatus::ok;
}

void register_filters() {
  static std::once_flag once;
  std::call_once(once, [] {
    static const H5Z_class2_t lzf = {
        H5Z_CLASS_T_VERS, kLzfFilter,
        0,  // no encoder
        1,  // a decoder
        "lzf (read only)", nullptr, nullptr, lzf_filter,
    };
    if (H5Zregister(&lzf) < 0) {
      fail("cannot register the LZF reader with HDF5");
    }
  });
}

// ---- writing a dataset in pieces ------------------------------------------------

Dataset create_dataset(hid_t location, const std::string& name, hid_t file_type,
                       const std::vector<hsize_t>& shape, const DatasetLayout& layout) {
  const Dataspace space(shape.empty()
                            ? H5Screate(H5S_SCALAR)
                            : H5Screate_simple(static_cast<int>(shape.size()), shape.data(),
                                               nullptr));
  if (!space) {
    fail("cannot build the dataspace of '" + name + "'");
  }
  const PropertyList plist(H5Pcreate(H5P_DATASET_CREATE));
  if (!plist) {
    fail("cannot build the creation properties of '" + name + "'");
  }
  // No fill pass - except for variable-length elements, which HDF5 will not
  // store without a fill value to stand for the unwritten ones.
  const bool variable = H5Tdetect_class(file_type, H5T_VLEN) > 0 ||
                        H5Tdetect_class(file_type, H5T_STRING) > 0;
  if (!variable && H5Pset_fill_time(plist.get(), H5D_FILL_TIME_NEVER) < 0) {
    fail("cannot build the creation properties of '" + name + "'");
  }
  if (!layout.chunk.empty()) {
    if (layout.chunk.size() != shape.size()) {
      throw Error("the chunk shape of '" + name + "' needs one extent per dimension");
    }
    if (H5Pset_chunk(plist.get(), static_cast<int>(layout.chunk.size()), layout.chunk.data()) <
        0) {
      fail("cannot set the chunk shape of '" + name + "'");
    }
    if (layout.gzip_level >= 0 &&
        H5Pset_deflate(plist.get(), static_cast<unsigned>(layout.gzip_level)) < 0) {
      fail("cannot set gzip compression on '" + name + "'");
    }
  } else if (layout.gzip_level >= 0) {
    throw Error("'" + name + "' cannot be compressed without chunks");
  }
  Dataset dataset(H5Dcreate2(location, name.c_str(), file_type, space.get(), H5P_DEFAULT,
                             plist.get(), H5P_DEFAULT));
  if (!dataset) {
    fail("cannot create dataset '" + name + "'");
  }
  return dataset;
}

void write_rows(const Dataset& dataset, hsize_t first, hsize_t count, hid_t memory_type,
                const void* data) {
  const Dataspace file_space(H5Dget_space(dataset.get()));
  if (!file_space) {
    fail("cannot read the dataset's dataspace");
  }
  const int rank = H5Sget_simple_extent_ndims(file_space.get());
  if (rank < 1) {
    throw Error("the dataset has no rows");
  }
  std::vector<hsize_t> extent(static_cast<std::size_t>(rank));
  if (H5Sget_simple_extent_dims(file_space.get(), extent.data(), nullptr) < 0) {
    fail("cannot read the dataset's shape");
  }
  if (first > extent[0] || count > extent[0] - first) {
    throw Error("rows " + std::to_string(first) + " to " + std::to_string(first + count) +
                " are outside the dataset's " + std::to_string(extent[0]) + " rows");
  }
  if (count == 0) {
    return;
  }
  std::vector<hsize_t> start(extent.size(), 0);
  start[0] = first;
  extent[0] = count;
  if (H5Sselect_hyperslab(file_space.get(), H5S_SELECT_SET, start.data(), nullptr,
                          extent.data(), nullptr) < 0) {
    fail("cannot select rows of the dataset");
  }
  const Dataspace memory_space(H5Screate_simple(rank, extent.data(), nullptr));
  if (!memory_space) {
    fail("cannot build the in-memory dataspace");
  }
  if (H5Dwrite(dataset.get(), memory_type, memory_space.get(), file_space.get(), H5P_DEFAULT,
               data) < 0) {
    fail("cannot write rows " + std::to_string(first) + " to " +
         std::to_string(first + count) + " of the dataset");
  }
}

// ---- copying between files --------------------------------------------------------

namespace {

// Elements read with a variable-length part (a string, a sequence) point into
// memory HDF5 allocated for them; this gives it back.
class Reclaim {
 public:
  Reclaim(hid_t type, hid_t space, void* data) noexcept
      : type_(type), space_(space), data_(data) {}
  Reclaim(const Reclaim&) = delete;
  Reclaim& operator=(const Reclaim&) = delete;
  ~Reclaim() {
    if (data_ != nullptr && (H5Tdetect_class(type_, H5T_VLEN) > 0 ||
                             H5Tdetect_class(type_, H5T_STRING) > 0)) {
      H5Treclaim(type_, space_, H5P_DEFAULT, data_);
    }
  }

 private:
  hid_t type_;
  hid_t space_;
  void* data_;
};

}  // namespace

Datatype stored_type(const Dataset& dataset) {
  const Datatype file_type(H5Dget_type(dataset.get()));
  if (!file_type) {
    fail("cannot read the dataset's datatype");
  }
  // A committed (named) type belongs to its file; a copy of it does not.
  Datatype type(H5Tcopy(file_type.get()));
  if (!type) {
    fail("cannot copy the dataset's datatype");
  }
  return type;
}

Dataset copy_rows(const Dataset& source, hid_t location, const std::string& name,
                  std::span<const std::int64_t> order) {
  const Datatype type = stored_type(source);
  const Dataspace space(H5Dget_space(source.get()));
  if (!space) {
    fail("cannot read the dataspace of '" + name + "'");
  }
  const int rank = H5Sget_simple_extent_ndims(space.get());
  if (rank < 1) {
    throw Error("'" + name + "' has no rows");
  }
  std::vector<hsize_t> shape(static_cast<std::size_t>(rank));
  if (H5Sget_simple_extent_dims(space.get(), shape.data(), nullptr) < 0) {
    fail("cannot read the shape of '" + name + "'");
  }
  const std::size_t rows = static_cast<std::size_t>(shape[0]);
  std::size_t row_bytes = H5Tget_size(type.get());
  for (std::size_t i = 1; i < shape.size(); ++i) {
    row_bytes *= static_cast<std::size_t>(shape[i]);
  }
  for (const std::int64_t row : order) {
    if (row < 0 || static_cast<std::uint64_t>(row) >= rows) {
      throw Error("row " + std::to_string(row) + " is outside the " + std::to_string(rows) +
                  " rows of '" + name + "'");
    }
  }

  std::vector<unsigned char> in(rows * row_bytes);
  const bool read = !in.empty();
  if (read && H5Dread(source.get(), type.get(), H5S_ALL, H5S_ALL, H5P_DEFAULT, in.data()) < 0) {
    fail("cannot read dataset '" + name + "'");
  }
  // The rows written below share the variable-length memory of the rows read,
  // which is given back once the write is done.
  const Reclaim reclaim(type.get(), space.get(), read ? in.data() : nullptr);

  std::vector<unsigned char> out(order.size() * row_bytes);
  if (row_bytes > 0) {
    for (std::size_t i = 0; i < order.size(); ++i) {
      std::memcpy(out.data() + i * row_bytes,
                  in.data() + static_cast<std::size_t>(order[i]) * row_bytes, row_bytes);
    }
  }
  shape[0] = static_cast<hsize_t>(order.size());
  Dataset copy = create_dataset(location, name, type.get(), shape);
  if (!out.empty() &&
      H5Dwrite(copy.get(), type.get(), H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data()) < 0) {
    fail("cannot write dataset '" + name + "'");
  }
  return copy;
}

bool attribute_holds_references(hid_t object, const std::string& name) {
  const Attribute attribute(H5Aopen(object, name.c_str(), H5P_DEFAULT));
  if (!attribute) {
    fail("cannot open attribute '" + name + "'");
  }
  const Datatype type(H5Aget_type(attribute.get()));
  if (!type) {
    fail("cannot read the type of attribute '" + name + "'");
  }
  return H5Tdetect_class(type.get(), H5T_REFERENCE) > 0;
}

AttributeCopy copy_attributes(hid_t from, hid_t to) {
  AttributeCopy result;
  for (const std::string& name : attribute_names(from)) {
    const Attribute source(H5Aopen(from, name.c_str(), H5P_DEFAULT));
    if (!source) {
      fail("cannot open attribute '" + name + "'");
    }
    const Datatype file_type(H5Aget_type(source.get()));
    if (!file_type) {
      fail("cannot read the type of attribute '" + name + "'");
    }
    if (H5Tdetect_class(file_type.get(), H5T_REFERENCE) > 0) {
      result.skipped.push_back(name);
      continue;
    }
    const Datatype type(H5Tcopy(file_type.get()));
    const Dataspace space(H5Aget_space(source.get()));
    // Carries the character encoding of the name.
    const PropertyList creation(H5Aget_create_plist(source.get()));
    if (!type || !space || !creation) {
      fail("cannot read attribute '" + name + "'");
    }
    const htri_t found = H5Aexists(to, name.c_str());
    if (found < 0 || (found > 0 && H5Adelete(to, name.c_str()) < 0)) {
      fail("cannot replace attribute '" + name + "'");
    }
    const Attribute target(
        H5Acreate2(to, name.c_str(), type.get(), space.get(), creation.get(), H5P_DEFAULT));
    if (!target) {
      fail("cannot create attribute '" + name + "'");
    }
    // Zero for an attribute with a null dataspace (h5py's Empty): it has a
    // type and nothing to copy.
    const std::uint64_t count = element_count_of(space.get());
    std::vector<unsigned char> data(count * H5Tget_size(type.get()));
    if (!data.empty()) {
      if (H5Aread(source.get(), type.get(), data.data()) < 0) {
        fail("cannot read attribute '" + name + "'");
      }
      const Reclaim reclaim(type.get(), space.get(), data.data());
      if (H5Awrite(target.get(), type.get(), data.data()) < 0) {
        fail("cannot write attribute '" + name + "'");
      }
    }
    result.copied.push_back(name);
  }
  return result;
}

void copy_object(hid_t from, const std::string& name, hid_t to) {
  if (H5Ocopy(from, name.c_str(), to, name.c_str(), H5P_DEFAULT, H5P_DEFAULT) < 0) {
    fail("cannot copy '" + name + "'");
  }
}

}  // namespace mic::h5
