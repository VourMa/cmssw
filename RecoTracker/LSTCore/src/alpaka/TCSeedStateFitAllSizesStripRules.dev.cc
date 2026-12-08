// Compiled only in CMSSW, as the fit (TCSeedStateFit.h).
#ifndef LST_STANDALONE

#include "TCSeedStateFitKernel.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst::tcSeedState {

  // the fits of every size in one kernel, with the fit corrections and the strip rules, in a compilation unit of
  // their own
  template void fitCandidatesOfAllSizes<true, true>(Queue& queue,
                                                    ::lst::HitsBaseConst hits,
                                                    uint32_t nTCs,
                                                    Scratch const& scratch,
                                                    ::lst::FitCorrectionMaps const& maps,
                                                    double const* gapMoments,
                                                    bool moveHits,
                                                    uint32_t maxFitHits);

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst::tcSeedState

#endif  // LST_STANDALONE
