// RAII over the HDF5 C API.
//
// The project uses the HDF5 C library only - no HDF5 C++ wrapper library. This
// header is the whole abstraction: a move-only owner per identifier kind, an
// exception type that carries HDF5's own error text, and a few read helpers.
#pragma once

#include <hdf5.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mic::h5 {

// Every failure in this layer is reported as an Error; the message ends with
// the most specific entries of HDF5's error stack.
class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Throws Error(what + HDF5's error stack for the calling thread).
[[noreturn]] void fail(const std::string& what);

// Stops HDF5 printing its error stack to stderr; errors surface as Error
// instead. Call once before any other HDF5 work. Also registers the filters
// below.
void quiet_errors();

// ---- LZF ----------------------------------------------------------------------
// h5py's default "fast" compressor, HDF5 filter 32000. It ships inside h5py,
// not with HDF5, so an HDF5 library on its own cannot read a dataset written
// with it. mic carries its own decoder for the format (LibLZF's: a stream of
// literal runs and back references) and registers it as a read-only filter,
// so such files validate, train and can be rewritten. mic never writes LZF.
inline constexpr H5Z_filter_t kLzfFilter = 32000;

// Registers the LZF reader with the HDF5 library; the second and later calls
// do nothing. quiet_errors(), open_file() and create_file() call it.
void register_filters();

enum class LzfStatus {
  ok,
  output_full,  // the decoded data does not fit in the output given
  corrupt,      // not an LZF stream: cut short, or a reference before its start
};
// Decodes one LZF stream. written is set only when the result is ok.
LzfStatus lzf_decode(std::span<const std::byte> in, std::span<std::byte> out,
                     std::size_t& written) noexcept;

// "2.3.0" - the version of the HDF5 library linked into this executable.
std::string library_version();

// The HDF5 library this project links is not thread-safe: it keeps global
// state (identifier tables, caches, the error stack) with no locking. Any HDF5
// call made while another thread may also be inside HDF5 must hold this mutex
// for the whole call sequence, closing handles included. Nothing in this
// header takes it; the code that runs threads does. It is recursive so that a
// handle owner may lock in its destructor and still be destroyed by code that
// already holds the lock.
std::recursive_mutex& library_mutex();

// Whether this build of HDF5 can run a filter (H5Z_FILTER_DEFLATE, ...).
bool filter_available(H5Z_filter_t filter);

// Move-only owner of one hid_t. Closer is a stateless functor (not a function
// pointer: the HDF5 close functions are dllimport on Windows, which cannot be
// a template argument).
template <class Closer>
class Handle {
 public:
  Handle() noexcept = default;
  explicit Handle(hid_t id) noexcept : id_(id) {}
  Handle(const Handle&) = delete;
  Handle& operator=(const Handle&) = delete;
  Handle(Handle&& other) noexcept : id_(std::exchange(other.id_, H5I_INVALID_HID)) {}
  Handle& operator=(Handle&& other) noexcept {
    if (this != &other) {
      reset();
      id_ = std::exchange(other.id_, H5I_INVALID_HID);
    }
    return *this;
  }
  ~Handle() { reset(); }

  [[nodiscard]] hid_t get() const noexcept { return id_; }
  [[nodiscard]] bool valid() const noexcept { return id_ >= 0; }
  explicit operator bool() const noexcept { return valid(); }

  void reset() noexcept {
    if (valid()) {
      Closer{}(id_);
      id_ = H5I_INVALID_HID;
    }
  }

 private:
  hid_t id_ = H5I_INVALID_HID;
};

struct FileCloser {
  void operator()(hid_t id) const noexcept { H5Fclose(id); }
};
struct GroupCloser {
  void operator()(hid_t id) const noexcept { H5Gclose(id); }
};
struct DatasetCloser {
  void operator()(hid_t id) const noexcept { H5Dclose(id); }
};
struct DataspaceCloser {
  void operator()(hid_t id) const noexcept { H5Sclose(id); }
};
struct DatatypeCloser {
  void operator()(hid_t id) const noexcept { H5Tclose(id); }
};
struct AttributeCloser {
  void operator()(hid_t id) const noexcept { H5Aclose(id); }
};
struct PropertyListCloser {
  void operator()(hid_t id) const noexcept { H5Pclose(id); }
};

using File = Handle<FileCloser>;
using Group = Handle<GroupCloser>;
using Dataset = Handle<DatasetCloser>;
using Dataspace = Handle<DataspaceCloser>;
using Datatype = Handle<DatatypeCloser>;
using Attribute = Handle<AttributeCloser>;
using PropertyList = Handle<PropertyListCloser>;

// ---- opening ----------------------------------------------------------------

// path is UTF-8. flags is H5F_ACC_RDONLY or H5F_ACC_RDWR.
File open_file(const std::string& path, unsigned flags = H5F_ACC_RDONLY);
Dataset open_dataset(hid_t location, const std::string& name);
// The same, with room for chunk_cache_bytes of decompressed chunks, which
// are `chunks` chunks or fewer. HDF5's default holds one megabyte: a larger
// chunk is then decompressed again on every read that touches it.
Dataset open_dataset(hid_t location, const std::string& name, std::size_t chunk_cache_bytes,
                     std::size_t chunks = 0);

bool link_exists(hid_t location, const std::string& name);
bool is_dataset(hid_t location, const std::string& name);

// What a link under a group leads to. `missing` covers a name that is not
// there and a soft or external link whose target cannot be reached.
enum class ObjectKind { dataset, group, named_type, missing, other };
ObjectKind object_kind(hid_t location, const std::string& name);

// Names of the links directly under a group, in name order.
std::vector<std::string> link_names(hid_t location);
// Names of the attributes on an object, in name order.
std::vector<std::string> attribute_names(hid_t object);

// ---- describing ---------------------------------------------------------------

enum class Layout { compact, contiguous, chunked, virtual_, unknown };

struct DatasetInfo {
  std::vector<hsize_t> shape;
  // "uint8", "uint16", "float16", "float32", "bool", "str", ... The names
  // match numpy's so they read the same as h5py's output.
  std::string dtype;
  std::size_t element_size = 0;  // bytes per element as stored
  Layout layout = Layout::unknown;
  std::vector<hsize_t> chunk;        // empty unless chunked
  std::vector<std::string> filters;  // "gzip", "shuffle", "lzf", ...
  std::vector<H5Z_filter_t> filter_ids;  // the same filters by number
  // The filters among them that this build of HDF5 cannot run. A dataset
  // with any cannot be read.
  std::vector<std::string> unavailable_filters;
  // Elements are stored as standard little-endian integers or IEEE floats:
  // on x86-64 the bytes in the file are the value in memory.
  bool plain_little_endian = false;
  // The element type is, or contains, a reference to another object or
  // region of this file - meaningless once copied into another file.
  bool holds_references = false;
  // Byte offset of the raw data in the file. Set only for contiguous,
  // unfiltered datasets of fixed-size numeric elements held in the file
  // itself - the ones a worker thread can read straight from the file
  // without going through the (non thread-safe) HDF5 library.
  std::optional<std::uint64_t> file_offset;

  [[nodiscard]] std::uint64_t element_count() const noexcept;
};

DatasetInfo describe(const Dataset& dataset);

// "(60000, 32, 32, 3)", "(51,)": a shape the way numpy prints it.
std::string shape_text(const std::vector<hsize_t>& shape);
// "contiguous", "chunked (1, 32, 32, 3) +gzip +shuffle": layout and filters.
std::string layout_text(const DatasetInfo& info);

// ---- chunks decoded without the library ------------------------------------------
// The library runs a chunk's filters inside its one lock, so however many
// threads read a compressed dataset, one of them decompresses at a time.
// These are the filters mic undoes itself: no call into HDF5, so any thread
// may, without the lock.
enum class ChunkStage : std::uint8_t { shuffle, gzip, lzf };

// A dataset's filter pipeline as stages, in the order they were applied on
// writing. Nothing when the pipeline holds another filter (a checksum, a
// compressor mic has no decoder for), more than one compressor, a shuffle
// of bytes already compressed, or more stages than a chunk's mask has bits.
std::optional<std::vector<ChunkStage>> chunk_stages(const DatasetInfo& info);

// Where one chunk lies in the file.
struct ChunkPlace {
  std::uint64_t offset = 0;
  // As stored. 0: the chunk was never written, and reads as the fill value.
  std::uint32_t bytes = 0;
  std::uint32_t skipped = 0;  // bit i: stage i was not applied to this chunk
};

// The place of every chunk of a dataset whose chunks are single rows - a
// chunk shape of 1 by the rest of the dataset's shape - one entry per row.
std::vector<ChunkPlace> row_chunks(const Dataset& dataset, hsize_t rows);

// Turns a stored chunk back into its elements. `work` holds the chunk's
// `stored` bytes at its front; it and `spare` are scratch of at least
// out.size() bytes each. False when the bytes are not out.size() bytes of
// elements put through the stages - a damaged chunk, whose error the
// library words when asked for the same chunk.
bool decode_chunk(std::span<const ChunkStage> stages, std::uint32_t skipped,
                  std::size_t element_size, std::span<std::byte> work, std::size_t stored,
                  std::span<std::byte> spare, std::span<std::byte> out) noexcept;

// ---- reading ------------------------------------------------------------------

// Every element of a string dataset (variable- or fixed-length, any rank),
// flattened in row-major order.
std::vector<std::string> read_strings(const Dataset& dataset);

// Every element of an integer dataset of any width, flattened in row-major
// order. Enumerations are read as their stored values, so h5py's bool comes
// back as 0 and 1.
std::vector<std::int64_t> read_integers(const Dataset& dataset);

// Rows [first, first + count) along a dataset's first axis, converted to
// memory_type, into out. out must hold count rows.
void read_rows(const Dataset& dataset, hsize_t first, hsize_t count, hid_t memory_type,
               void* out);

// Every element of a dataset, converted to memory_type, into out, which must
// hold describe(dataset).element_count() elements of that type.
void read_all(const Dataset& dataset, hid_t memory_type, void* out);

// A string attribute of an object; nothing when the object has no attribute
// of that name. Throws when the attribute is not a string.
std::optional<std::string> read_string_attribute(hid_t object, const std::string& name);
// An integer attribute of any width; nothing when there is none of that name.
std::optional<std::int64_t> read_integer_attribute(hid_t object, const std::string& name);

// ---- writing ------------------------------------------------------------------

// A new file, replacing one already at path. path is UTF-8.
File create_file(const std::string& path);
// Writes everything buffered for the file to the operating system.
void flush(const File& file);

Group create_group(hid_t location, const std::string& name);
Group open_group(hid_t location, const std::string& name);

// A new contiguous dataset of `shape` elements stored as file_type, filled
// from data, which holds them as memory_type. A shape with a zero in it makes
// an empty dataset and reads nothing from data.
void write_dataset(hid_t location, const std::string& name, hid_t file_type, hid_t memory_type,
                   const std::vector<hsize_t>& shape, const void* data);

// A new one-dimensional dataset of variable-length UTF-8 strings - what h5py
// writes for a list of str.
void write_strings(hid_t location, const std::string& name,
                   const std::vector<std::string>& values);
// A new scalar dataset holding one variable-length UTF-8 string.
void write_string(hid_t location, const std::string& name, const std::string& value);

// Attributes on an object, replacing one of the same name.
void write_attribute(hid_t object, const std::string& name, const std::string& value);
void write_attribute(hid_t object, const std::string& name, std::int64_t value);

// ---- writing a dataset in pieces ------------------------------------------------

struct DatasetLayout {
  // Empty: contiguous. Otherwise the chunk shape, one extent per dimension.
  std::vector<hsize_t> chunk;
  // 0 to 9: the chunks are deflated (gzip) at that level. -1: not compressed.
  int gzip_level = -1;
};

// A new dataset of `shape` elements stored as file_type, with nothing written
// yet and (for fixed-size elements) no fill pass: write every row before
// reading any.
Dataset create_dataset(hid_t location, const std::string& name, hid_t file_type,
                       const std::vector<hsize_t>& shape, const DatasetLayout& layout = {});

// Rows [first, first + count) along a dataset's first axis, from data, which
// holds them as memory_type.
void write_rows(const Dataset& dataset, hsize_t first, hsize_t count, hid_t memory_type,
                const void* data);

// ---- copying between files --------------------------------------------------------

// The dataset's element type as a copy that belongs to no file, so it can
// create a dataset in another one. Reading or writing with it as the memory
// type moves the stored bytes as they are, whatever the type.
Datatype stored_type(const Dataset& dataset);

// A new contiguous dataset `name` under `location` whose row i is row
// order[i] of `source` (rows run along the first axis), with the element
// type and the remaining dimensions of `source`. Elements move as the bytes
// the file holds, so every type survives: strings of either kind,
// enumerations, compound types, either byte order. The source is held in
// memory whole. Throws when a row number is outside the source.
Dataset copy_rows(const Dataset& source, hid_t location, const std::string& name,
                  std::span<const std::int64_t> order);

// Whether an attribute's type is, or contains, a reference into its file.
bool attribute_holds_references(hid_t object, const std::string& name);

struct AttributeCopy {
  std::vector<std::string> copied;
  // Left out: attributes that hold references into the source file.
  std::vector<std::string> skipped;
};
// Every attribute of one object onto another, replacing those of the same
// name, with its type, shape and name encoding kept.
AttributeCopy copy_attributes(hid_t from, hid_t to);

// A whole object - a dataset as it is stored, or a group with everything in
// it - under the same name in another file, attributes included.
void copy_object(hid_t from, const std::string& name, hid_t to);

}  // namespace mic::h5
