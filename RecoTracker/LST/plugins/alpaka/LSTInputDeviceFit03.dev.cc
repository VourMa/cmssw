#include "LSTInputDeviceFitKernel.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lstInputDevice {

  // the full fits of 3 hits, in a compilation unit of their own
  template void fitTracks<3>(Queue& queue,
                             uint32_t nTracks,
                             FitInput const* inputs,
                             float bField,
                             uint32_t list,
                             uint32_t const* lists,
                             Counters* counters,
                             FittedState* states);

  // the inner-tracker-only fits, of kITFitHits hits as the full fits of this compilation unit
  static_assert(::lstInputDevice::kITFitHits == 3);
  void fitInnerTrackerTracks(Queue& queue,
                             uint32_t nTracks,
                             FitInput const* inputs,
                             float bField,
                             uint32_t const* lists,
                             Counters* counters,
                             FittedState* itStates) {
    launchFits<::lstInputDevice::kITFitHits, true>(
        queue, nTracks, inputs, bField, ::lstInputDevice::kITFitList, lists, counters, itStates);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lstInputDevice
