#include "engine/torch_file.h"

#include "engine/resnet.h"
#include "engine/state.h"
#include "util/path.h"

#include <caffe2/serialize/inline_container.h>
#include <torch/torch.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace mic::engine {

namespace {

// A zip archive's first local file header.
constexpr std::array<unsigned char, 4> kZipMagic{0x50, 0x4b, 0x03, 0x04};
// What torch.save wrote before PyTorch 1.6: a pickle of its magic number,
// 0x1950a86a20f9469cfc6c, as protocol 2 writes a long integer.
constexpr std::array<unsigned char, 14> kLegacyMagic{0x80, 0x02, 0x8a, 0x0a, 0x6c, 0xfc, 0x9c,
                                                     0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19};

// Keys a state dict is commonly stored under when the file holds more.
constexpr std::array<std::string_view, 3> kNestedKeys{"state_dict", "model_state_dict", "model"};
constexpr std::string_view kParallelPrefix = "module.";

enum class Container { none, zip, legacy };

Container container_of(const std::string& path) {
  std::ifstream stream(util::to_path(path), std::ios::binary);
  std::array<char, kLegacyMagic.size()> head{};
  stream.read(head.data(), static_cast<std::streamsize>(head.size()));
  const auto got = static_cast<std::size_t>(stream.gcount());
  if (got >= kZipMagic.size() && std::memcmp(head.data(), kZipMagic.data(), kZipMagic.size()) == 0) {
    return Container::zip;
  }
  if (got >= kLegacyMagic.size() &&
      std::memcmp(head.data(), kLegacyMagic.data(), kLegacyMagic.size()) == 0) {
    return Container::legacy;
  }
  return Container::none;
}

// LibTorch's errors carry a stack trace and several lines; the first line
// says what went wrong.
std::string first_line(const std::string& text) {
  const std::size_t end = text.find('\n');
  return end == std::string::npos ? text : text.substr(0, end);
}

// ---- the pickle ---------------------------------------------------------------
//
// torch.save pickles the object it is given and keeps every tensor's data in
// a record of its own, which the pickle names through a persistent id.
// LibTorch has an unpickler, but it turns collections.OrderedDict into
// nothing - and an OrderedDict is what every state dict is. So the pickle is
// read here: a stack machine over the few dozen opcodes of protocols 2 to 5,
// which builds the values a state dict is made of and puts an opaque
// placeholder for every Python object it has no use for (an argparse
// namespace beside the weights, say).

struct Object;
using Ref = std::shared_ptr<Object>;

struct Global {
  std::string module;
  std::string name;
};
// A tensor's data: the record it is in, its element type and length.
struct Storage {
  std::string key;
  torch::ScalarType type = torch::kFloat32;
  std::int64_t elements = 0;
};
struct Sequence {  // a tuple or a list
  std::vector<Ref> items;
};
struct Mapping {  // a dict, in the order of the file
  std::vector<std::pair<Ref, Ref>> items;
};
struct Opaque {};  // a Python object this reader does not rebuild
struct Mark {};

// How deep the functions that rebuild a tensor may be nested: torch.save
// nests them twice at most (a tensor of a subclass, in a Parameter).
constexpr int kReduceDepth = 8;

struct Object {
  std::variant<std::monostate, bool, std::int64_t, double, std::string, Global, Storage,
               Sequence, Mapping, torch::Tensor, Opaque, Mark>
      value;
};

template <typename T>
Ref make(T value) {
  auto object = std::make_shared<Object>();
  object->value = std::move(value);
  return object;
}

template <typename T>
const T* as(const Ref& object) {
  return object ? std::get_if<T>(&object->value) : nullptr;
}

torch::ScalarType storage_type(const std::string& path, const Global& global) {
  static const std::map<std::string_view, torch::ScalarType> kTypes{
      {"FloatStorage", torch::kFloat32},     {"DoubleStorage", torch::kFloat64},
      {"HalfStorage", torch::kFloat16},      {"BFloat16Storage", torch::kBFloat16},
      {"LongStorage", torch::kInt64},        {"IntStorage", torch::kInt32},
      {"ShortStorage", torch::kInt16},       {"CharStorage", torch::kInt8},
      {"ByteStorage", torch::kUInt8},        {"BoolStorage", torch::kBool},
  };
  const auto found = kTypes.find(global.name);
  if (global.module != "torch" || found == kTypes.end()) {
    throw ckpt::FormatError(std::format("{}: a tensor is stored as {}.{}, which this program "
                                        "does not read", path, global.module, global.name));
  }
  return found->second;
}

class Unpickler {
 public:
  Unpickler(const std::string& path, std::span<const char> pickle,
            caffe2::serialize::PyTorchStreamReader& archive)
      : path_(path), pickle_(pickle), archive_(archive) {}
  Unpickler(const Unpickler&) = delete;
  Unpickler& operator=(const Unpickler&) = delete;
  ~Unpickler() { dismantle(); }

  // The value the pickle builds. It is this object's: it is taken apart when
  // the object goes (see dismantle), so use it while the object lives.
  Ref run();

 private:
  [[noreturn]] void fail(const std::string& what) const {
    throw ckpt::FormatError(std::format("{}: its pickle {}", path_, what));
  }

  // -- bytes --
  std::string_view take(std::size_t count) {
    if (count > pickle_.size() - at_) {
      fail("ends in the middle of a value");
    }
    const std::string_view bytes(pickle_.data() + at_, count);
    at_ += count;
    return bytes;
  }
  // An unsigned little-endian integer of `count` bytes.
  std::uint64_t unsigned_le(std::size_t count) {
    const std::string_view bytes = take(count);
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < count; ++i) {
      value |= static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[i])) << (8 * i);
    }
    return value;
  }
  std::string_view line() {
    const std::size_t left = pickle_.size() - at_;
    const void* const end = std::memchr(pickle_.data() + at_, '\n', left);
    if (end == nullptr) {
      fail("ends in the middle of a name");
    }
    const std::size_t length =
        static_cast<std::size_t>(static_cast<const char*>(end) - (pickle_.data() + at_));
    const std::string_view text(pickle_.data() + at_, length);
    at_ += length + 1;
    return text;
  }
  std::string text(std::size_t length_bytes) {
    const std::uint64_t length = unsigned_le(length_bytes);
    if (length > pickle_.size() - at_) {
      fail("ends in the middle of a string");
    }
    return std::string(take(static_cast<std::size_t>(length)));
  }

  // The values are taken apart with a list, not with the call stack. A
  // pickle nested tens of thousands deep - no writer makes one, a crafted
  // file can - would otherwise be freed one destructor inside the other until
  // the stack is gone; and a list that holds itself would never be freed.
  void dismantle() noexcept {
    try {
      std::vector<Ref> pending = std::move(stack_);
      pending.insert(pending.end(), std::make_move_iterator(taken_.begin()),
                     std::make_move_iterator(taken_.end()));
      taken_.clear();
      pending.push_back(std::move(root_));
      for (auto& entry : memo_) {
        pending.push_back(std::move(entry.second));
      }
      memo_.clear();
      while (!pending.empty()) {
        const Ref object = std::move(pending.back());
        pending.pop_back();
        if (!object) {
          continue;
        }
        if (auto* const sequence = std::get_if<Sequence>(&object->value)) {
          for (Ref& item : sequence->items) {
            pending.push_back(std::move(item));
          }
          sequence->items.clear();
        } else if (auto* const mapping = std::get_if<Mapping>(&object->value)) {
          for (auto& [key, value] : mapping->items) {
            pending.push_back(std::move(key));
            pending.push_back(std::move(value));
          }
          mapping->items.clear();
        }
      }
    } catch (...) {
      // Out of memory for the list: what is left is freed the ordinary way.
    }
  }

  // -- the stack --
  void push(Ref object) { stack_.push_back(std::move(object)); }
  Ref pop() {
    if (stack_.empty() || as<Mark>(stack_.back()) != nullptr) {
      fail("takes a value where there is none");
    }
    Ref object = std::move(stack_.back());
    stack_.pop_back();
    keep(object);
    return object;
  }
  // A list or dictionary taken off the stack is noted, so that it is among
  // what dismantle takes apart whoever holds it when the reading stops.
  void keep(const Ref& object) {
    if (as<Sequence>(object) != nullptr || as<Mapping>(object) != nullptr) {
      taken_.push_back(object);
    }
  }
  Ref& top() {
    if (stack_.empty() || as<Mark>(stack_.back()) != nullptr) {
      fail("uses a value where there is none");
    }
    return stack_.back();
  }
  // Everything above the last mark, in order; the mark goes too.
  std::vector<Ref> pop_to_mark() {
    for (std::size_t i = stack_.size(); i-- > 0;) {
      if (as<Mark>(stack_[i]) != nullptr) {
        std::vector<Ref> items(std::make_move_iterator(stack_.begin() + static_cast<std::ptrdiff_t>(i) + 1),
                               std::make_move_iterator(stack_.end()));
        stack_.resize(i);
        for (const Ref& item : items) {
          keep(item);
        }
        return items;
      }
    }
    fail("closes a group it never opened");
  }
  Ref tuple(std::size_t count) {
    Sequence sequence;
    sequence.items.resize(count);
    for (std::size_t i = count; i-- > 0;) {
      sequence.items[i] = pop();
    }
    return make(std::move(sequence));
  }

  void remember(std::uint64_t index) { memo_[index] = top(); }
  void recall(std::uint64_t index) {
    const auto found = memo_.find(index);
    if (found == memo_.end()) {
      fail("refers to a value it never stored");
    }
    push(found->second);
  }

  void set_items(const Ref& target, std::vector<Ref> items) {
    if (items.size() % 2 != 0) {
      fail("fills a dictionary with a key that has no value");
    }
    auto* const mapping = target ? std::get_if<Mapping>(&target->value) : nullptr;
    if (mapping == nullptr) {
      return;  // the items of an object this reader does not rebuild
    }
    for (std::size_t i = 0; i < items.size(); i += 2) {
      mapping->items.emplace_back(std::move(items[i]), std::move(items[i + 1]));
    }
  }
  void append_items(const Ref& target, std::vector<Ref> items) {
    auto* const sequence = target ? std::get_if<Sequence>(&target->value) : nullptr;
    if (sequence == nullptr) {
      return;
    }
    for (Ref& item : items) {
      sequence->items.push_back(std::move(item));
    }
  }

  // -- what the opcodes build --
  std::int64_t integer(const Ref& object, const char* what) const {
    if (const auto* const value = as<std::int64_t>(object)) {
      return *value;
    }
    if (const auto* const flag = as<bool>(object)) {
      return *flag ? 1 : 0;
    }
    fail(std::format("gives {} that is not a whole number", what));
  }
  std::vector<std::int64_t> integers(const Ref& object, const char* what) const {
    const auto* const sequence = as<Sequence>(object);
    if (sequence == nullptr) {
      fail(std::format("gives {} that is not a list of numbers", what));
    }
    std::vector<std::int64_t> values;
    values.reserve(sequence->items.size());
    for (const Ref& item : sequence->items) {
      values.push_back(integer(item, what));
    }
    return values;
  }

  // The whole of a storage as a one-dimensional tensor, read once.
  const torch::Tensor& storage_tensor(const Storage& storage) {
    const auto found = storages_.find(storage.key);
    if (found != storages_.end()) {
      return found->second;
    }
    const std::string record = "data/" + storage.key;
    const std::size_t item = torch::elementSize(storage.type);
    const std::size_t stored = archive_.getRecordSize(record);
    if (storage.elements < 0 || static_cast<std::uint64_t>(storage.elements) > stored / item) {
      fail(std::format("names {} elements for a tensor whose record holds {} bytes",
                       storage.elements, stored));
    }
    torch::Tensor flat = torch::empty({storage.elements}, torch::TensorOptions(storage.type));
    if (storage.elements > 0) {
      archive_.getRecord(record, flat.data_ptr(), static_cast<std::size_t>(storage.elements) * item);
    }
    return storages_.emplace(storage.key, std::move(flat)).first->second;
  }

  // torch._utils._rebuild_tensor_v2(storage, offset, size, stride, ...).
  Ref rebuild_tensor(const std::vector<Ref>& args) {
    const Storage* const storage = args.size() >= 4 ? as<Storage>(args[0]) : nullptr;
    if (storage == nullptr) {
      fail("rebuilds a tensor from something that is not a tensor's data");
    }
    const std::int64_t offset = integer(args[1], "a tensor's offset");
    const std::vector<std::int64_t> size = integers(args[2], "a tensor's shape");
    const std::vector<std::int64_t> stride = integers(args[3], "a tensor's strides");
    // A tensor is at most as long as its data. as_strided checks that the
    // view stays inside the storage, which a stride of 0 does at any length:
    // a few bytes would then stand for a tensor of any size, made in full
    // when it is copied out.
    std::int64_t elements = 1;
    for (const std::int64_t extent : size) {
      if (extent < 0 || (extent > 0 && elements > storage->elements / extent)) {
        fail(std::format("gives a tensor more elements than its data holds ({})",
                         storage->elements));
      }
      elements *= extent;
    }
    return make(storage_tensor(*storage).as_strided(size, stride, offset));
  }

  // `depth` counts the functions that rebuild what another function built.
  Ref reduce(const Ref& callable, const Ref& arguments, int depth = 0) {
    if (depth > kReduceDepth) {
      fail("rebuilds a tensor through more functions, one inside the other, than any file "
           "torch.save wrote");
    }
    const Global* const global = as<Global>(callable);
    const Sequence* const args = as<Sequence>(arguments);
    if (global == nullptr || args == nullptr) {
      return make(Opaque{});
    }
    if (global->module == "collections" && global->name == "OrderedDict") {
      Mapping mapping;
      // OrderedDict() or OrderedDict([(key, value), ...]).
      if (const Sequence* const pairs = args->items.empty() ? nullptr : as<Sequence>(args->items[0])) {
        for (const Ref& pair : pairs->items) {
          const Sequence* const two = as<Sequence>(pair);
          if (two != nullptr && two->items.size() == 2) {
            mapping.items.emplace_back(two->items[0], two->items[1]);
          }
        }
      }
      return make(std::move(mapping));
    }
    if (global->module == "torch._utils") {
      if (global->name == "_rebuild_tensor_v2" || global->name == "_rebuild_tensor") {
        return rebuild_tensor(args->items);
      }
      // A Parameter: (the tensor, requires_grad, hooks[, state]).
      if ((global->name == "_rebuild_parameter" ||
           global->name == "_rebuild_parameter_with_state") &&
          !args->items.empty() && as<torch::Tensor>(args->items[0]) != nullptr) {
        return args->items[0];
      }
    }
    // LibTorch's own pickler wraps every list and dictionary it writes:
    // (the value, its type as text). The value is what is meant.
    if (global->module == "torch.jit._pickle" && global->name == "restore_type_tag" &&
        !args->items.empty()) {
      return args->items[0];
    }
    // A tensor that carries Python attributes: (function, type, arguments,
    // attributes). The tensor is what the function builds.
    if (global->module == "torch._tensor" && global->name == "_rebuild_from_type_v2" &&
        args->items.size() >= 3) {
      return reduce(args->items[0], args->items[2], depth + 1);
    }
    return make(Opaque{});
  }

  // ("storage", torch.FloatStorage, "<record>", "<device>", elements).
  Ref persistent(const Ref& id) {
    const Sequence* const fields = as<Sequence>(id);
    const std::string* const kind =
        fields != nullptr && fields->items.size() >= 5 ? as<std::string>(fields->items[0]) : nullptr;
    const Global* const type = kind != nullptr ? as<Global>(fields->items[1]) : nullptr;
    const std::string* const key = kind != nullptr ? as<std::string>(fields->items[2]) : nullptr;
    if (kind == nullptr || *kind != "storage" || type == nullptr || key == nullptr) {
      fail("refers to something outside itself that is not a tensor's data");
    }
    return make(Storage{*key, storage_type(path_, *type),
                        integer(fields->items[4], "a tensor's length")});
  }

  const std::string& path_;
  std::span<const char> pickle_;
  caffe2::serialize::PyTorchStreamReader& archive_;
  std::size_t at_ = 0;
  std::vector<Ref> stack_;
  std::unordered_map<std::uint64_t, Ref> memo_;
  std::vector<Ref> taken_;
  Ref root_;
  std::map<std::string, torch::Tensor> storages_;
};

Ref Unpickler::run() {
  for (;;) {
    const auto opcode = static_cast<unsigned char>(take(1)[0]);
    switch (opcode) {
      case 0x80:  // PROTO
        if (const std::uint64_t version = unsigned_le(1); version > 5) {
          fail(std::format("is of protocol {}, newer than this program reads", version));
        }
        break;
      case 0x95:  // FRAME
        (void)unsigned_le(8);
        break;
      case '.':  // STOP
        root_ = pop();
        return root_;

      case 'N':
        push(make(std::monostate{}));
        break;
      case 0x88:
        push(make(true));
        break;
      case 0x89:
        push(make(false));
        break;
      case 'K':  // BININT1
        push(make(static_cast<std::int64_t>(unsigned_le(1))));
        break;
      case 'M':  // BININT2
        push(make(static_cast<std::int64_t>(unsigned_le(2))));
        break;
      case 'J':  // BININT, signed
        push(make(static_cast<std::int64_t>(static_cast<std::int32_t>(unsigned_le(4)))));
        break;
      case 0x8a: {  // LONG1: a length, then that many bytes of two's complement
        const std::size_t length = static_cast<std::size_t>(unsigned_le(1));
        if (length > 8) {
          fail("holds a whole number too large for a tensor's shape");
        }
        std::uint64_t value = unsigned_le(length);
        if (length > 0 && length < 8 && ((value >> (8 * length - 1)) & 1U) != 0) {
          value |= ~std::uint64_t{0} << (8 * length);  // the sign, carried up
        }
        push(make(static_cast<std::int64_t>(value)));
        break;
      }
      case 'G': {  // BINFLOAT: eight bytes, most significant first
        const std::string_view bytes = take(8);
        std::uint64_t bits = 0;
        for (const char byte : bytes) {
          bits = (bits << 8) | static_cast<unsigned char>(byte);
        }
        push(make(std::bit_cast<double>(bits)));
        break;
      }
      case 'X':  // BINUNICODE
      case 'T':  // BINSTRING
      case 'B':  // BINBYTES
        push(make(text(4)));
        break;
      case 0x8c:  // SHORT_BINUNICODE
      case 'U':   // SHORT_BINSTRING
      case 'C':   // SHORT_BINBYTES
        push(make(text(1)));
        break;
      case 0x8d:  // BINUNICODE8
      case 0x8e:  // BINBYTES8
        push(make(text(8)));
        break;

      case '(':
        push(make(Mark{}));
        break;
      case ')':
        push(make(Sequence{}));
        break;
      case 0x85:
        push(tuple(1));
        break;
      case 0x86:
        push(tuple(2));
        break;
      case 0x87:
        push(tuple(3));
        break;
      case 't':  // TUPLE
      case 'l':  // LIST
        push(make(Sequence{pop_to_mark()}));
        break;
      case ']':
        push(make(Sequence{}));
        break;
      case 'a': {  // APPEND
        std::vector<Ref> item{pop()};
        append_items(top(), std::move(item));
        break;
      }
      case 'e': {  // APPENDS
        std::vector<Ref> items = pop_to_mark();
        append_items(top(), std::move(items));
        break;
      }
      case '}':
        push(make(Mapping{}));
        break;
      case 'd': {  // DICT
        std::vector<Ref> items = pop_to_mark();
        push(make(Mapping{}));
        set_items(top(), std::move(items));
        break;
      }
      case 's': {  // SETITEM
        std::vector<Ref> items(2);
        items[1] = pop();
        items[0] = pop();
        set_items(top(), std::move(items));
        break;
      }
      case 'u': {  // SETITEMS
        std::vector<Ref> items = pop_to_mark();
        set_items(top(), std::move(items));
        break;
      }
      case 0x8f:  // EMPTY_SET
        push(make(Opaque{}));
        break;
      case 0x90:  // ADDITEMS
        (void)pop_to_mark();
        break;
      case 0x91:  // FROZENSET
        (void)pop_to_mark();
        push(make(Opaque{}));
        break;

      case 'q':  // BINPUT
        remember(unsigned_le(1));
        break;
      case 'r':  // LONG_BINPUT
        remember(unsigned_le(4));
        break;
      case 0x94:  // MEMOIZE
        remember(memo_.size());
        break;
      case 'h':  // BINGET
        recall(unsigned_le(1));
        break;
      case 'j':  // LONG_BINGET
        recall(unsigned_le(4));
        break;
      case '0':  // POP
        if (!stack_.empty()) {
          keep(stack_.back());
          stack_.pop_back();
        }
        break;
      case '1':  // POP_MARK
        (void)pop_to_mark();
        break;
      case '2':  // DUP
        push(Ref(top()));
        break;

      case 'c': {  // GLOBAL: module and name, a line each
        Global global;
        global.module = std::string(line());
        global.name = std::string(line());
        push(make(std::move(global)));
        break;
      }
      case 0x93: {  // STACK_GLOBAL
        const Ref name = pop();
        const Ref module = pop();
        const std::string* const name_text = as<std::string>(name);
        const std::string* const module_text = as<std::string>(module);
        if (name_text == nullptr || module_text == nullptr) {
          fail("names a Python object by something that is not text");
        }
        push(make(Global{*module_text, *name_text}));
        break;
      }
      case 'R': {  // REDUCE
        const Ref arguments = pop();
        const Ref callable = pop();
        push(reduce(callable, arguments));
        break;
      }
      case 0x81: {  // NEWOBJ
        (void)pop();
        (void)pop();
        push(make(Opaque{}));
        break;
      }
      case 0x92: {  // NEWOBJ_EX
        (void)pop();
        (void)pop();
        (void)pop();
        push(make(Opaque{}));
        break;
      }
      case 'b':  // BUILD: the state of the object below, which stays
        (void)pop();
        (void)top();
        break;
      case 'Q': {  // BINPERSID
        const Ref id = pop();
        push(persistent(id));
        break;
      }

      default:
        fail(std::format("uses an instruction this program does not know (0x{:02x})", opcode));
    }
  }
}

// ---- from the unpickled value to weights -----------------------------------------

const Mapping* dict_of_tensors(const Ref& object) {
  const Mapping* const mapping = as<Mapping>(object);
  if (mapping == nullptr || mapping->items.empty()) {
    return nullptr;
  }
  const bool all = std::all_of(mapping->items.begin(), mapping->items.end(), [](const auto& item) {
    return as<std::string>(item.first) != nullptr && as<torch::Tensor>(item.second) != nullptr;
  });
  return all ? mapping : nullptr;
}

// The dictionary of tensors in what the file unpickled to.
const Mapping& state_dict_of(const std::string& path, const Ref& root) {
  if (const Mapping* const whole = dict_of_tensors(root)) {
    return *whole;
  }
  const Mapping* const mapping = as<Mapping>(root);
  if (mapping == nullptr) {
    throw ckpt::FormatError(std::format(
        "{}: does not hold a state dict (a dictionary of tensors by name)", path));
  }
  for (const std::string_view key : kNestedKeys) {
    for (const auto& [name, value] : mapping->items) {
      const std::string* const text = as<std::string>(name);
      if (text != nullptr && *text == key) {
        if (const Mapping* const nested = dict_of_tensors(value)) {
          return *nested;
        }
      }
    }
  }
  std::string keys;
  std::size_t shown = 0;
  for (const auto& item : mapping->items) {
    if (shown == 6) {
      keys += ", ...";
      break;
    }
    const std::string* const text = as<std::string>(item.first);
    keys += (shown == 0 ? "" : ", ") + (text != nullptr ? *text : std::string("?"));
    ++shown;
  }
  throw ckpt::FormatError(std::format(
      "{}: holds a dictionary that is not a state dict - not every entry is a tensor, and "
      "there is none under state_dict, model_state_dict or model (its keys: {})",
      path, keys.empty() ? "none" : keys));
}

ckpt::Array to_array(const std::string& path, std::string name, const torch::Tensor& tensor) {
  ckpt::Array array;
  array.name = std::move(name);
  array.shape.assign(tensor.sizes().begin(), tensor.sizes().end());
  torch::ScalarType stored = torch::kFloat32;
  if (tensor.is_floating_point()) {
    array.type = ckpt::ElementType::float32;
  } else if (tensor.is_complex() || tensor.scalar_type() == torch::kBool) {
    throw ckpt::FormatError(std::format("{}: tensor '{}' is {}, which no ResNet weight is", path,
                                        array.name, torch::toString(tensor.scalar_type())));
  } else {
    array.type = ckpt::ElementType::int64;
    stored = torch::kInt64;
  }
  const torch::Tensor host = tensor.detach().to(torch::kCPU, stored).contiguous();
  array.data.resize(static_cast<std::size_t>(host.numel()) * ckpt::element_bytes(array.type));
  if (!array.data.empty()) {
    std::memcpy(array.data.data(), host.data_ptr(), array.data.size());
  }
  return array;
}

ckpt::Array zero_counter(std::string name) {
  ckpt::Array array;
  array.name = std::move(name);
  array.type = ckpt::ElementType::int64;
  array.data.assign(ckpt::element_bytes(array.type), std::byte{0});
  return array;
}

// The tensors of the state dict in the archive, under the names it gives them.
std::vector<ckpt::Array> read_state_dict(const std::string& path) {
  std::ifstream stream(util::to_path(path), std::ios::binary);
  if (!stream) {
    throw ckpt::FormatError(std::format("{}: cannot be opened", path));
  }
  caffe2::serialize::PyTorchStreamReader archive(&stream);
  if (archive.hasRecord("byteorder")) {
    const auto [order, length] = archive.getRecord("byteorder");
    const std::string_view text(static_cast<const char*>(order.get()), length);
    if (text != "little") {
      throw ckpt::FormatError(std::format(
          "{}: written on a big-endian machine, which this program does not read", path));
    }
  }
  if (!archive.hasRecord("data.pkl")) {
    throw ckpt::FormatError(std::format(
        "{}: a zip archive, but not one torch.save wrote (no data.pkl in it)", path));
  }
  const auto [pickle, pickle_size] = archive.getRecord("data.pkl");
  Unpickler unpickler(
      path, std::span<const char>(static_cast<const char*>(pickle.get()), pickle_size), archive);
  const Ref root = unpickler.run();
  const Mapping& dict = state_dict_of(path, root);

  const bool parallel = std::all_of(dict.items.begin(), dict.items.end(), [](const auto& item) {
    return as<std::string>(item.first)->starts_with(kParallelPrefix);
  });
  std::vector<ckpt::Array> arrays;
  arrays.reserve(dict.items.size());
  std::set<std::string> names;
  for (const auto& [key, value] : dict.items) {
    std::string name = *as<std::string>(key);
    if (parallel) {
      name.erase(0, kParallelPrefix.size());
    }
    if (!names.insert(name).second) {
      throw ckpt::FormatError(std::format("{}: holds '{}' twice", path, name));
    }
    arrays.push_back(to_array(path, std::move(name), *as<torch::Tensor>(value)));
  }
  return arrays;
}

}  // namespace

bool is_torch_file(const std::string& path) { return container_of(path) != Container::none; }

ckpt::Checkpoint read_torch_weights(const std::string& path) {
  switch (container_of(path)) {
    case Container::zip:
      break;
    case Container::legacy:
      throw ckpt::FormatError(std::format(
          "{}: saved by a PyTorch older than 1.6, in a format this program does not read. "
          "torchvision's current ResNet files are in the newer one",
          path));
    case Container::none:
      throw ckpt::FormatError(std::format("{}: not a file torch.save wrote", path));
  }

  ckpt::Checkpoint weights;
  weights.kind = ckpt::Kind::weights;
  try {
    weights.model = read_state_dict(path);
  } catch (const c10::Error& error) {
    throw ckpt::FormatError(std::format("{}: not a state dict torch.save wrote ({})", path,
                                        first_line(error.what_without_backtrace())));
  }

  std::set<std::string> names;
  for (const ckpt::Array& array : weights.model) {
    names.insert(array.name);
  }
  // torchvision's ResNet-18 and -34 files were written before BatchNorm
  // counted its steps; a network built today has the counters.
  constexpr std::string_view kRunningMean = ".running_mean";
  constexpr std::string_view kCounter = ".num_batches_tracked";
  std::vector<std::string> counters;
  for (const std::string& name : names) {
    if (name.ends_with(kRunningMean)) {
      std::string counter = name.substr(0, name.size() - kRunningMean.size());
      counter += kCounter;
      if (!names.contains(counter)) {
        counters.push_back(std::move(counter));
      }
    }
  }
  for (std::string& counter : counters) {
    names.insert(counter);
    weights.model.push_back(zero_counter(std::move(counter)));
  }

  const auto find = [&weights](std::string_view name) -> const ckpt::Array* {
    const auto found = std::find_if(weights.model.begin(), weights.model.end(),
                                    [name](const ckpt::Array& a) { return a.name == name; });
    return found == weights.model.end() ? nullptr : &*found;
  };
  const ckpt::Array* const first = find("conv1.weight");
  const ckpt::Array* const last = find("fc.weight");
  if (first == nullptr || last == nullptr || !names.contains("layer1.0.conv1.weight") ||
      first->shape.size() != 4 || last->shape.size() != 2) {
    std::string shown;
    std::size_t count = 0;
    for (const std::string& name : names) {
      if (count == 4) {
        shown += ", ...";
        break;
      }
      shown += (count == 0 ? "" : ", ") + name;
      ++count;
    }
    throw ckpt::FormatError(std::format(
        "{}: not the state dict of a ResNet - conv1.weight, layer1.0.conv1.weight and fc.weight "
        "are not all in it ({} tensors: {})",
        path, names.size(), shown));
  }
  // By the blocks of the first stage, and the stem's width for tiny (8; the
  // others have 64). A state dict that is none of these is taken for a
  // ResNet-18, and check_fit says what does not fit.
  const bool narrow = first->shape[0] == 8 && !names.contains("layer1.1.conv1.weight");
  const Arch arch = names.contains("layer1.0.conv3.weight")   ? Arch::resnet50
                    : names.contains("layer1.2.conv1.weight") ? Arch::resnet34
                    : narrow                                  ? Arch::tiny
                                                              : Arch::resnet18;
  weights.meta.arch = std::string(arch_name(arch));
  weights.meta.outputs = last->shape[0];
  weights.meta.in_channels = static_cast<int>(first->shape[1]);
  weights.meta.extra =
      nlohmann::json{{"source", util::to_utf8(util::to_path(path).filename())}}.dump();
  return weights;
}

ckpt::Checkpoint load_weights(const std::string& path) {
  return is_torch_file(path) ? read_torch_weights(path) : ckpt::load(path);
}

void check_fit(const ckpt::Checkpoint& weights) {
  (void)build_network(weights, torch::Device(torch::kCPU));
}

}  // namespace mic::engine
