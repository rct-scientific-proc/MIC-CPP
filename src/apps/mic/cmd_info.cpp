// mic info, mic h5info: what the build runs on, and what an HDF5 file holds.
#include "apps/mic/commands.h"

#include "engine/bench.h"
#include "h5/h5.h"
#include "util/text.h"

#include <cstddef>
#include <format>
#include <iostream>
#include <string>
#include <vector>

#ifndef MIC_VERSION
#define MIC_VERSION "0.0.0"
#endif

namespace mic::app {

int run_info() {
  h5::quiet_errors();
  std::cout << "mic           " << MIC_VERSION << '\n'
            << engine::runtime_info() << "HDF5          " << h5::library_version()
            << " (C API, gzip "
            << (h5::filter_available(H5Z_FILTER_DEFLATE) ? "available" : "not available")
            << ")\n";
  return 0;
}

int run_h5info(const std::string& path) {
  h5::quiet_errors();
  const h5::File file = h5::open_file(path);
  std::cout << path << '\n';

  std::vector<std::string> classes;
  for (const auto& name : h5::link_names(file.get())) {
    if (!h5::is_dataset(file.get(), name)) {
      std::cout << std::format("  {}(group)\n", util::pad_right(name, 22));
      continue;
    }
    const h5::Dataset dataset = h5::open_dataset(file.get(), name);
    const h5::DatasetInfo info = h5::describe(dataset);
    std::string storage = h5::layout_text(info);
    if (info.file_offset.has_value()) {
      storage += std::format("  @ byte {}", *info.file_offset);
    }
    std::cout << std::format("  {}{:<9}{:<24}{}\n", util::pad_right(name, 22), info.dtype,
                             h5::shape_text(info.shape), storage);
    if (name == "classes" && (info.dtype == "str" || info.dtype.starts_with("bytes"))) {
      classes = h5::read_strings(dataset);
    }
  }

  const auto attributes = h5::attribute_names(file.get());
  if (!attributes.empty()) {
    std::cout << "  attributes:";
    for (const auto& name : attributes) {
      std::cout << ' ' << name;
    }
    std::cout << '\n';
  }

  if (!classes.empty()) {
    std::cout << std::format("  {} classes:", classes.size());
    const std::size_t head = classes.size() > 8 ? 6 : classes.size();
    for (std::size_t i = 0; i < head; ++i) {
      std::cout << ' ' << classes[i];
    }
    if (head < classes.size()) {
      std::cout << " ... " << classes.back();
    }
    std::cout << '\n';
  }
  return 0;
}

}  // namespace mic::app
