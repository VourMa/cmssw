#include "BrokenLineFit.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {

  void launchBLFKernelN14(Queue& queue,
                          cms::alpakatools::WorkDiv<alpaka::Dim<Acc1D>> const& workDiv,
                          float bField,
                          TrackCandidatesBaseConst candsBase,
                          HitsBaseConst hitsBase,
#if LST_BLF_PIXEL_HITS
                          SeedHitsConst seedHits,
#endif
                          TrackCandidatesBLFFit fitResults,
                          TrackCandidatesBLFSeedState seedStates,
                          bool produceFit,
                          bool produceSeedState) {
#if LST_BLF_PIXEL_HITS
    alpaka::exec<Acc1D>(queue,
                        workDiv,
                        Kernel_LSTBLFit<14>{},
                        bField,
                        candsBase,
                        hitsBase,
                        seedHits,
                        fitResults,
                        seedStates,
                        produceFit,
                        produceSeedState);
#else
    alpaka::exec<Acc1D>(queue,
                        workDiv,
                        Kernel_LSTBLFit<14>{},
                        bField,
                        candsBase,
                        hitsBase,
                        fitResults,
                        seedStates,
                        produceFit,
                        produceSeedState);
#endif
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst
