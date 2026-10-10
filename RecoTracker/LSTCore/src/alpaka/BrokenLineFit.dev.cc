#include "BrokenLineFit.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {

  void launchBLFKernelN5(Queue&,
                         cms::alpakatools::WorkDiv<alpaka::Dim<Acc1D>> const&,
                         float,
                         TrackCandidatesBaseConst,
                         HitsBaseConst,
#if LST_BLF_PIXEL_HITS
                         SeedHitsConst,
#endif
                         TrackCandidatesBLFFit,
                         TrackCandidatesBLFSeedState,
                         bool,
                         bool);
  void launchBLFKernelN6(Queue&,
                         cms::alpakatools::WorkDiv<alpaka::Dim<Acc1D>> const&,
                         float,
                         TrackCandidatesBaseConst,
                         HitsBaseConst,
#if LST_BLF_PIXEL_HITS
                         SeedHitsConst,
#endif
                         TrackCandidatesBLFFit,
                         TrackCandidatesBLFSeedState,
                         bool,
                         bool);
  void launchBLFKernelN8(Queue&,
                         cms::alpakatools::WorkDiv<alpaka::Dim<Acc1D>> const&,
                         float,
                         TrackCandidatesBaseConst,
                         HitsBaseConst,
#if LST_BLF_PIXEL_HITS
                         SeedHitsConst,
#endif
                         TrackCandidatesBLFFit,
                         TrackCandidatesBLFSeedState,
                         bool,
                         bool);
  void launchBLFKernelN10(Queue&,
                          cms::alpakatools::WorkDiv<alpaka::Dim<Acc1D>> const&,
                          float,
                          TrackCandidatesBaseConst,
                          HitsBaseConst,
#if LST_BLF_PIXEL_HITS
                          SeedHitsConst,
#endif
                          TrackCandidatesBLFFit,
                          TrackCandidatesBLFSeedState,
                          bool,
                          bool);
  void launchBLFKernelN12(Queue&,
                          cms::alpakatools::WorkDiv<alpaka::Dim<Acc1D>> const&,
                          float,
                          TrackCandidatesBaseConst,
                          HitsBaseConst,
#if LST_BLF_PIXEL_HITS
                          SeedHitsConst,
#endif
                          TrackCandidatesBLFFit,
                          TrackCandidatesBLFSeedState,
                          bool,
                          bool);
  void launchBLFKernelN14(Queue&,
                          cms::alpakatools::WorkDiv<alpaka::Dim<Acc1D>> const&,
                          float,
                          TrackCandidatesBaseConst,
                          HitsBaseConst,
#if LST_BLF_PIXEL_HITS
                          SeedHitsConst,
#endif
                          TrackCandidatesBLFFit,
                          TrackCandidatesBLFSeedState,
                          bool,
                          bool);

  void launchLSTBrokenLineKernels(Queue& queue,
                                  float bField,
                                  TrackCandidatesBaseConst candsBase,
                                  HitsBaseConst hitsBase,
#if LST_BLF_PIXEL_HITS
                                  SeedHitsConst seedHits,
#endif
                                  TrackCandidatesBLFFit fitResults,
                                  TrackCandidatesBLFSeedState seedStates,
                                  bool produceFit,
                                  bool produceSeedState,
                                  unsigned int nTrackCandidates) {
    if (nTrackCandidates == 0)
      return;

    constexpr uint32_t kBlockSize = 64;
    auto const workDiv =
        cms::alpakatools::make_workdiv<Acc1D>(cms::alpakatools::divide_up_by(nTrackCandidates, kBlockSize), kBlockSize);

    alpaka::exec<Acc1D>(
        queue, workDiv, Kernel_InitBLFFit{}, fitResults, seedStates, produceFit, produceSeedState, nTrackCandidates);

#if LST_BLF_PIXEL_HITS
    launchBLFKernelN5(
        queue, workDiv, bField, candsBase, hitsBase, seedHits, fitResults, seedStates, produceFit, produceSeedState);
    launchBLFKernelN6(
        queue, workDiv, bField, candsBase, hitsBase, seedHits, fitResults, seedStates, produceFit, produceSeedState);
    launchBLFKernelN8(
        queue, workDiv, bField, candsBase, hitsBase, seedHits, fitResults, seedStates, produceFit, produceSeedState);
    launchBLFKernelN10(
        queue, workDiv, bField, candsBase, hitsBase, seedHits, fitResults, seedStates, produceFit, produceSeedState);
    launchBLFKernelN12(
        queue, workDiv, bField, candsBase, hitsBase, seedHits, fitResults, seedStates, produceFit, produceSeedState);
    launchBLFKernelN14(
        queue, workDiv, bField, candsBase, hitsBase, seedHits, fitResults, seedStates, produceFit, produceSeedState);
#else
    launchBLFKernelN5(
        queue, workDiv, bField, candsBase, hitsBase, fitResults, seedStates, produceFit, produceSeedState);
    launchBLFKernelN6(
        queue, workDiv, bField, candsBase, hitsBase, fitResults, seedStates, produceFit, produceSeedState);
    launchBLFKernelN8(
        queue, workDiv, bField, candsBase, hitsBase, fitResults, seedStates, produceFit, produceSeedState);
    launchBLFKernelN10(
        queue, workDiv, bField, candsBase, hitsBase, fitResults, seedStates, produceFit, produceSeedState);
    launchBLFKernelN12(
        queue, workDiv, bField, candsBase, hitsBase, fitResults, seedStates, produceFit, produceSeedState);
    launchBLFKernelN14(
        queue, workDiv, bField, candsBase, hitsBase, fitResults, seedStates, produceFit, produceSeedState);
#endif
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst
