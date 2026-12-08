#include "LSTInputDeviceFitKernel.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lstInputDevice {

  // the inner-tracker-only fits and the full fits of every size in one kernel, without the fit corrections, in a
  // compilation unit of their own
  template void fitTracksOfAllSizes<false>(Queue& queue,
                                           uint32_t nTracks,
                                           FitInput const* inputs,
                                           float bField,
                                           uint32_t const* lists,
                                           Counters* counters,
                                           FittedState* states,
                                           FittedState* itStates,
                                           ::lst::FitCorrectionMaps const& maps,
                                           double const* gapMoments,
                                           uint32_t maxFitHits);

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lstInputDevice
