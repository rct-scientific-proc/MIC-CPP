// mic - the executable. Everything it does is in cli.cpp.
#include "apps/mic/cli.h"

#include <CLI/CLI.hpp>

#include <string>
#include <vector>

int main(int argc, char** argv) {
  // Windows hands main() its arguments in the system code page; this fetches
  // them again as UTF-8. Elsewhere it does nothing.
  CLI::App encoding;
  argv = encoding.ensure_utf8(argv);
  std::vector<std::string> arguments;
  for (int i = 1; i < argc; ++i) {
    arguments.emplace_back(argv[i]);
  }
  return mic::app::run_cli(arguments);
}
