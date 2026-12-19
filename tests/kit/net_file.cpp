#include "kit/net_file.h"

#include "kit/h5w.h"

#include <algorithm>
#include <array>
#include <functional>
#include <cmath>
#include <format>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace mic::kit {

std::int64_t Tensor::elements() const {
  return std::accumulate(shape.begin(), shape.end(), std::int64_t{1}, std::multiplies<>());
}

namespace {

using mic::h5::Attribute;
using mic::h5::Dataset;
using mic::h5::Dataspace;
using mic::h5::Datatype;
using mic::h5::File;
using mic::h5::Group;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what); }

std::string read_text_value(hid_t type, const std::function<herr_t(hid_t, void*)>& read) {
  if (H5Tis_variable_str(type) > 0) {
    const Datatype memory(H5Tcopy(H5T_C_S1));
    H5Tset_size(memory.get(), H5T_VARIABLE);
    H5Tset_cset(memory.get(), H5Tget_cset(type));
    char* text = nullptr;
    if (read(memory.get(), &text) < 0) {
      fail("cannot read a string");
    }
    std::string value = text != nullptr ? text : "";
    H5free_memory(text);
    return value;
  }
  const std::size_t size = H5Tget_size(type);
  std::string value(size, '\0');
  if (read(type, value.data()) < 0) {
    fail("cannot read a string");
  }
  value.erase(std::find(value.begin(), value.end(), '\0'), value.end());
  return value;
}

std::vector<std::int64_t> shape_of(hid_t dataset) {
  const Dataspace space(H5Dget_space(dataset));
  const int rank = H5Sget_simple_extent_ndims(space.get());
  std::vector<hsize_t> dims(static_cast<std::size_t>(std::max(rank, 0)));
  H5Sget_simple_extent_dims(space.get(), dims.data(), nullptr);
  std::vector<std::int64_t> shape;
  for (const hsize_t extent : dims) {
    shape.push_back(static_cast<std::int64_t>(extent));
  }
  return shape;
}

Tensor read_tensor(hid_t location, const std::string& name) {
  const Dataset dataset(H5Dopen2(location, name.c_str(), H5P_DEFAULT));
  if (!dataset) {
    fail("cannot open " + name);
  }
  Tensor tensor;
  tensor.shape = shape_of(dataset.get());
  const Datatype type(H5Dget_type(dataset.get()));
  tensor.integer = H5Tget_class(type.get()) == H5T_INTEGER;
  tensor.values.resize(static_cast<std::size_t>(tensor.elements()));
  if (!tensor.values.empty() &&
      H5Dread(dataset.get(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT,
              tensor.values.data()) < 0) {
    fail("cannot read " + name);
  }
  return tensor;
}

std::vector<std::string> names_in(hid_t group) {
  std::vector<std::string> names;
  H5Literate2(
      group, H5_INDEX_NAME, H5_ITER_INC, nullptr,
      [](hid_t, const char* name, const H5L_info2_t*, void* data) -> herr_t {
        static_cast<std::vector<std::string>*>(data)->emplace_back(name);
        return 0;
      },
      &names);
  return names;
}

void write_tensor(hid_t location, const std::string& name, const Tensor& tensor) {
  const std::vector<hsize_t> shape(tensor.shape.begin(), tensor.shape.end());
  if (tensor.integer) {
    std::vector<std::int64_t> values(tensor.values.size());
    std::transform(tensor.values.begin(), tensor.values.end(), values.begin(),
                   [](double v) { return static_cast<std::int64_t>(v); });
    h5w::dataset(location, name, H5T_STD_I64LE, H5T_NATIVE_INT64, shape, values.data());
  } else {
    std::vector<float> values(tensor.values.size());
    std::transform(tensor.values.begin(), tensor.values.end(), values.begin(),
                   [](double v) { return static_cast<float>(v); });
    h5w::dataset(location, name, H5T_IEEE_F32LE, H5T_NATIVE_FLOAT, shape, values.data());
  }
}

// ---- layers, on one image (C, H, W) -------------------------------------------------
struct Map {
  std::int64_t c = 0;
  std::int64_t h = 0;
  std::int64_t w = 0;
  std::vector<double> v;
  double& at(std::int64_t k, std::int64_t y, std::int64_t x) { return v[(k * h + y) * w + x]; }
  [[nodiscard]] double at(std::int64_t k, std::int64_t y, std::int64_t x) const {
    return v[(k * h + y) * w + x];
  }
};

const Tensor& weight(const NetFile& net, const std::string& name) {
  const auto found = net.model.find(name);
  if (found == net.model.end()) {
    fail("the network has no tensor " + name);
  }
  return found->second;
}

Map conv(const Map& in, const Tensor& kernel, std::int64_t stride, std::int64_t padding) {
  const std::int64_t out_c = kernel.shape[0];
  const std::int64_t k = kernel.shape[2];
  if (kernel.shape[1] != in.c) {
    fail("a convolution's input width does not match");
  }
  Map out{out_c, (in.h + 2 * padding - k) / stride + 1, (in.w + 2 * padding - k) / stride + 1, {}};
  out.v.assign(static_cast<std::size_t>(out.c * out.h * out.w), 0.0);
  for (std::int64_t o = 0; o < out_c; ++o) {
    for (std::int64_t y = 0; y < out.h; ++y) {
      for (std::int64_t x = 0; x < out.w; ++x) {
        double sum = 0.0;
        for (std::int64_t i = 0; i < in.c; ++i) {
          for (std::int64_t dy = 0; dy < k; ++dy) {
            const std::int64_t sy = y * stride - padding + dy;
            if (sy < 0 || sy >= in.h) {
              continue;
            }
            for (std::int64_t dx = 0; dx < k; ++dx) {
              const std::int64_t sx = x * stride - padding + dx;
              if (sx < 0 || sx >= in.w) {
                continue;
              }
              sum += in.at(i, sy, sx) * kernel.values[static_cast<std::size_t>(
                                            ((o * in.c + i) * k + dy) * k + dx)];
            }
          }
        }
        out.at(o, y, x) = sum;
      }
    }
  }
  return out;
}

void batch_norm(Map& map, const NetFile& net, const std::string& prefix, bool relu) {
  // The names in locals: GCC 13 takes a reference returned for a temporary
  // argument for one that dangles.
  const std::string names[] = {prefix + ".weight", prefix + ".bias", prefix + ".running_mean",
                               prefix + ".running_var"};
  const Tensor& gamma = weight(net, names[0]);
  const Tensor& beta = weight(net, names[1]);
  const Tensor& mean = weight(net, names[2]);
  const Tensor& var = weight(net, names[3]);
  for (std::int64_t k = 0; k < map.c; ++k) {
    const auto i = static_cast<std::size_t>(k);
    const double scale = gamma.values[i] / std::sqrt(var.values[i] + 1e-5);
    for (std::int64_t p = 0; p < map.h * map.w; ++p) {
      double& value = map.v[static_cast<std::size_t>(k * map.h * map.w + p)];
      value = (value - mean.values[i]) * scale + beta.values[i];
      if (relu) {
        value = std::max(value, 0.0);
      }
    }
  }
}

Map max_pool(const Map& in) {  // 3x3, stride 2, padding 1
  Map out{in.c, (in.h + 2 - 3) / 2 + 1, (in.w + 2 - 3) / 2 + 1, {}};
  out.v.resize(static_cast<std::size_t>(out.c * out.h * out.w));
  for (std::int64_t k = 0; k < in.c; ++k) {
    for (std::int64_t y = 0; y < out.h; ++y) {
      for (std::int64_t x = 0; x < out.w; ++x) {
        double best = -std::numeric_limits<double>::infinity();
        for (std::int64_t dy = 0; dy < 3; ++dy) {
          for (std::int64_t dx = 0; dx < 3; ++dx) {
            const std::int64_t sy = y * 2 - 1 + dy;
            const std::int64_t sx = x * 2 - 1 + dx;
            if (sy >= 0 && sy < in.h && sx >= 0 && sx < in.w) {
              best = std::max(best, in.at(k, sy, sx));
            }
          }
        }
        out.at(k, y, x) = best;
      }
    }
  }
  return out;
}

struct Shape {
  std::array<int, 4> depths;
  std::int64_t width;
  bool bottleneck;
};

Shape shape_of_arch(const std::string& arch) {
  if (arch == "resnet18") {
    return {{2, 2, 2, 2}, 64, false};
  }
  if (arch == "resnet34") {
    return {{3, 4, 6, 3}, 64, false};
  }
  if (arch == "resnet50") {
    return {{3, 4, 6, 3}, 64, true};
  }
  if (arch == "tiny") {
    return {{1, 1, 1, 1}, 8, false};
  }
  fail("no network named " + arch);
}

Map block(const Map& in, const NetFile& net, const std::string& prefix, std::int64_t stride,
          bool bottleneck) {
  Map out;
  if (bottleneck) {  // 1x1, 3x3 carrying the stride, 1x1
    out = conv(in, weight(net, prefix + ".conv1.weight"), 1, 0);
    batch_norm(out, net, prefix + ".bn1", true);
    out = conv(out, weight(net, prefix + ".conv2.weight"), stride, 1);
    batch_norm(out, net, prefix + ".bn2", true);
    out = conv(out, weight(net, prefix + ".conv3.weight"), 1, 0);
    batch_norm(out, net, prefix + ".bn3", false);
  } else {
    out = conv(in, weight(net, prefix + ".conv1.weight"), stride, 1);
    batch_norm(out, net, prefix + ".bn1", true);
    out = conv(out, weight(net, prefix + ".conv2.weight"), 1, 1);
    batch_norm(out, net, prefix + ".bn2", false);
  }
  Map shortcut = in;
  if (net.model.contains(prefix + ".downsample.0.weight")) {
    shortcut = conv(in, weight(net, prefix + ".downsample.0.weight"), stride, 0);
    batch_norm(shortcut, net, prefix + ".downsample.1", false);
  }
  for (std::size_t i = 0; i < out.v.size(); ++i) {
    out.v[i] = std::max(out.v[i] + shortcut.v[i], 0.0);
  }
  return out;
}

}  // namespace

NetFile read_net_file(const fs::path& path) {
  const File file(H5Fopen(to_utf8(path).c_str(), H5F_ACC_RDONLY, H5P_DEFAULT));
  if (!file) {
    fail("cannot open " + to_utf8(path));
  }
  NetFile net;
  {
    const Attribute attribute(H5Aopen(file.get(), "mic_format", H5P_DEFAULT));
    const Datatype type(H5Aget_type(attribute.get()));
    net.format = read_text_value(type.get(), [&](hid_t memory, void* out) {
      return H5Aread(attribute.get(), memory, out);
    });
  }
  {
    const Dataset meta(H5Dopen2(file.get(), "meta", H5P_DEFAULT));
    const Datatype type(H5Dget_type(meta.get()));
    net.meta = Json::parse(read_text_value(type.get(), [&](hid_t memory, void* out) {
      return H5Dread(meta.get(), memory, H5S_ALL, H5S_ALL, H5P_DEFAULT, out);
    }));
  }
  const Group model(H5Gopen2(file.get(), "model", H5P_DEFAULT));
  for (const std::string& name : names_in(model.get())) {
    net.model[name] = read_tensor(model.get(), name);
  }
  return net;
}

void write_weights_file(const fs::path& path, const Json& meta,
                        const std::vector<std::pair<std::string, Tensor>>& model,
                        const Tensor& selftest_input, const Tensor& selftest_logits) {
  {
    const File file = h5w::create(to_utf8(path));
    h5w::attr_text(file.get(), "mic_format", "weights");
    h5w::attr(file.get(), "mic_format_version", std::int64_t{1});
    h5w::text(file.get(), "meta", meta.dump());
    const Group group = h5w::group(file.get(), "model");
    for (const auto& [name, tensor] : model) {
      write_tensor(group.get(), name, tensor);
    }
  }
  write_selftest(path, selftest_input, selftest_logits);
}

void write_selftest(const fs::path& path, const Tensor& input, const Tensor& logits) {
  const File file = h5w::reopen(to_utf8(path));
  if (H5Lexists(file.get(), "selftest", H5P_DEFAULT) > 0) {
    h5w::remove(file.get(), "selftest");
  }
  const Group group = h5w::group(file.get(), "selftest");
  write_tensor(group.get(), "input", input);
  write_tensor(group.get(), "logits", logits);
}

Tensor forward(const NetFile& net, const Tensor& input) {
  const Shape shape = shape_of_arch(net.meta.at("arch").get<std::string>());
  const std::int64_t n = input.shape[0];
  const std::int64_t channels = input.shape[1];
  const std::int64_t height = input.shape[2];
  const std::int64_t width = input.shape[3];
  const std::string fc_names[] = {"fc.weight", "fc.bias"};  // see batch_norm
  const Tensor& fc_weight = weight(net, fc_names[0]);
  const Tensor& fc_bias = weight(net, fc_names[1]);
  const std::int64_t outputs = fc_weight.shape[0];
  Tensor logits{{n, outputs}, {}, false};
  for (std::int64_t image = 0; image < n; ++image) {
    Map x{channels, height, width, {}};
    const auto begin = input.values.begin() + image * channels * height * width;
    x.v.assign(begin, begin + channels * height * width);
    x = conv(x, weight(net, "conv1.weight"), 2, 3);
    batch_norm(x, net, "bn1", true);
    x = max_pool(x);
    for (int stage = 0; stage < 4; ++stage) {
      for (int b = 0; b < shape.depths[static_cast<std::size_t>(stage)]; ++b) {
        const std::int64_t stride = stage > 0 && b == 0 ? 2 : 1;
        x = block(x, net, std::format("layer{}.{}", stage + 1, b), stride, shape.bottleneck);
      }
    }
    std::vector<double> pooled(static_cast<std::size_t>(x.c), 0.0);
    for (std::int64_t k = 0; k < x.c; ++k) {
      double sum = 0.0;
      for (std::int64_t p = 0; p < x.h * x.w; ++p) {
        sum += x.v[static_cast<std::size_t>(k * x.h * x.w + p)];
      }
      pooled[static_cast<std::size_t>(k)] = sum / static_cast<double>(x.h * x.w);
    }
    for (std::int64_t o = 0; o < outputs; ++o) {
      double sum = fc_bias.values[static_cast<std::size_t>(o)];
      for (std::int64_t k = 0; k < x.c; ++k) {
        sum += fc_weight.values[static_cast<std::size_t>(o * x.c + k)] *
               pooled[static_cast<std::size_t>(k)];
      }
      logits.values.push_back(sum);
    }
  }
  return logits;
}

std::vector<std::pair<std::string, Tensor>> initial_resnet(const std::string& arch,
                                                           std::int64_t outputs,
                                                           std::int64_t in_channels,
                                                           bool counters, Random& rng) {
  const Shape shape = shape_of_arch(arch);
  std::vector<std::pair<std::string, Tensor>> state;
  const auto as_float = [](double v) { return static_cast<double>(static_cast<float>(v)); };
  const auto add_conv = [&](const std::string& name, std::int64_t out, std::int64_t in,
                            std::int64_t k) {
    Tensor t{{out, in, k, k}, {}, false};
    const double sigma = std::sqrt(2.0 / static_cast<double>(out * k * k));
    t.values.resize(static_cast<std::size_t>(t.elements()));
    for (double& v : t.values) {
      v = as_float(rng.normal(0.0, sigma));
    }
    state.emplace_back(name, std::move(t));
  };
  const auto add_bn = [&](const std::string& prefix, std::int64_t c) {
    const auto filled = [&](double value) {
      return Tensor{{c}, std::vector<double>(static_cast<std::size_t>(c), value), false};
    };
    state.emplace_back(prefix + ".weight", filled(1.0));
    state.emplace_back(prefix + ".bias", filled(0.0));
    state.emplace_back(prefix + ".running_mean", filled(0.0));
    state.emplace_back(prefix + ".running_var", filled(1.0));
    if (counters) {
      state.emplace_back(prefix + ".num_batches_tracked", Tensor{{}, {0.0}, true});
    }
  };
  add_conv("conv1.weight", shape.width, in_channels, 7);
  add_bn("bn1", shape.width);
  std::int64_t inplanes = shape.width;
  const std::int64_t expansion = shape.bottleneck ? 4 : 1;
  for (int stage = 0; stage < 4; ++stage) {
    const std::int64_t planes = shape.width << stage;
    for (int b = 0; b < shape.depths[static_cast<std::size_t>(stage)]; ++b) {
      const std::string prefix = std::format("layer{}.{}", stage + 1, b);
      const std::int64_t stride = stage > 0 && b == 0 ? 2 : 1;
      if (shape.bottleneck) {
        add_conv(prefix + ".conv1.weight", planes, inplanes, 1);
        add_bn(prefix + ".bn1", planes);
        add_conv(prefix + ".conv2.weight", planes, planes, 3);
        add_bn(prefix + ".bn2", planes);
        add_conv(prefix + ".conv3.weight", planes * expansion, planes, 1);
        add_bn(prefix + ".bn3", planes * expansion);
      } else {
        add_conv(prefix + ".conv1.weight", planes, inplanes, 3);
        add_bn(prefix + ".bn1", planes);
        add_conv(prefix + ".conv2.weight", planes, planes, 3);
        add_bn(prefix + ".bn2", planes);
      }
      if (b == 0 && (stride != 1 || inplanes != planes * expansion)) {
        add_conv(prefix + ".downsample.0.weight", planes * expansion, inplanes, 1);
        add_bn(prefix + ".downsample.1", planes * expansion);
      }
      inplanes = planes * expansion;
    }
  }
  const double bound = 1.0 / std::sqrt(static_cast<double>(inplanes));
  Tensor fc_weight{{outputs, inplanes}, {}, false};
  fc_weight.values.resize(static_cast<std::size_t>(fc_weight.elements()));
  for (double& v : fc_weight.values) {
    v = as_float(rng.uniform(-bound, bound));
  }
  Tensor fc_bias{{outputs}, {}, false};
  fc_bias.values.resize(static_cast<std::size_t>(outputs));
  for (double& v : fc_bias.values) {
    v = as_float(rng.uniform(-bound, bound));
  }
  state.emplace_back("fc.weight", std::move(fc_weight));
  state.emplace_back("fc.bias", std::move(fc_bias));
  return state;
}

}  // namespace mic::kit
