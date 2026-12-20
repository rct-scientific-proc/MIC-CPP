// The cascade group's two halves (cascade_fixtures.cpp says what each file
// holds): the GeoLabeller projects with what mic must read from them, and
// the made-up cases of the cascade's arithmetic.
#pragma once

#include "kit/h5w.h"
#include "kit/kit.h"

#include <hdf5.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace mic::kit::cascade {

// Writes the projects under `fixtures`/cascade (learn/, edge/ and its two
// images folders, refuse/, sets/) and the stretch arrays into `h5`; returns
// the "projects", "refusals", "stretch" and "sets" members of
// cascade_cases.json.
Json write_projects(const fs::path& fixtures, hid_t h5, std::uint64_t seed);

// Works out the made-up cases, writing their arrays into `h5`; returns the
// "splits", "radius", "chips", "targets", "proposals" and "matching" members.
Json write_cases(hid_t h5, std::uint64_t seed);

// An array into the cases file, its size checked against its shape.
template <class T>
void put(hid_t location, const std::string& name, const std::vector<T>& values,
         const std::vector<hsize_t>& shape) {
  hsize_t count = 1;
  for (const hsize_t extent : shape) {
    count *= extent;
  }
  if (count != values.size()) {
    throw std::logic_error(name + ": the values do not fill the shape");
  }
  h5w::numbers(location, name, values, shape);
}

}  // namespace mic::kit::cascade
