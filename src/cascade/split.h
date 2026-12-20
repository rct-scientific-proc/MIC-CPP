// Train, validate and test: the three sets an image of a project may be in
// (cascade.md, "Splits").
#pragma once

#include <cstdint>

namespace mic::cascade {

enum class Split : std::uint8_t { train = 0, validate = 1, test = 2 };
const char* split_name(Split split) noexcept;

}  // namespace mic::cascade
