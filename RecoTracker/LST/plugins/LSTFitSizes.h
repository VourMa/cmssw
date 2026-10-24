#ifndef RecoTracker_LST_plugins_LSTFitSizes_h
#define RecoTracker_LST_plugins_LSTFitSizes_h

#include <cstdint>
#include <string_view>
#include <vector>

#include "FWCore/Utilities/interface/EDMException.h"
#include "RecoTracker/LSTCore/interface/SeedStateFitTypes.h"

namespace lst {

  // The bits (lst::fitSizeBit) of a configured set of numbers of fitted hits, parameter `parameter` of module
  // `module`. One fit kernel is compiled per number from minSize to maxSize, so a number outside that range, an empty
  // set or a number given twice is a configuration error.
  inline uint32_t configuredFitSizes(std::vector<uint32_t> const& sizes,
                                     uint32_t minSize,
                                     uint32_t maxSize,
                                     std::string_view module,
                                     std::string_view parameter) {
    if (sizes.empty())
      throw edm::Exception(edm::errors::Configuration)
          << module << ": " << parameter << " is empty; it must hold at least one number of fitted hits from "
          << minSize << " to " << maxSize;
    uint32_t bits = 0;
    for (uint32_t size : sizes) {
      if (size < minSize || size > maxSize)
        throw edm::Exception(edm::errors::Configuration)
            << module << ": " << parameter << " holds " << size << ", outside the numbers of fitted hits from "
            << minSize << " to " << maxSize << " for which a fit kernel is compiled";
      if (bits & fitSizeBit(size))
        throw edm::Exception(edm::errors::Configuration)
            << module << ": " << parameter << " holds " << size << " more than once";
      bits |= fitSizeBit(size);
    }
    return bits;
  }

}  // namespace lst

#endif
