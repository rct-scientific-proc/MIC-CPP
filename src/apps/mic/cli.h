// The mic command line: every subcommand's options and the dispatch to the
// commands of commands.h. main() hands its arguments over and returns the
// result; the tests call this in-process, so they exercise all of the
// executable but main()'s few lines.
#pragma once

#include <string>
#include <vector>

namespace mic::app {

// Runs `mic <arguments...>`. The arguments are UTF-8 and exclude the program
// name. Output goes to std::cout, messages to std::cerr. Returns the process
// exit code: 0 on success, 1 when a command failed (after printing
// "mic: error: ..."), CLI11's code for a command line it could not parse.
int run_cli(const std::vector<std::string>& arguments);

}  // namespace mic::app
