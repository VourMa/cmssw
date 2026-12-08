#ifndef RecoTracker_LST_plugins_alpaka_LSTInputDeviceFitKernel_h
#define RecoTracker_LST_plugins_alpaka_LSTInputDeviceFitKernel_h

#include <Eigen/Core>  // before the SoA headers with Eigen columns

#include <cstdint>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/LSTCore/interface/SeedStateSoA.h"
#include "RecoTracker/LSTCore/interface/alpaka/SeedStateFit.h"

#include "LSTInputDeviceKernels.h"
#include "LSTInputDeviceTrackFit.h"

// The fit kernel of the device LST input for one number of fitted hits; each compilation unit that includes this
// header instantiates fitTracks for one fit size, or the inner-tracker-only fits, so that the fits of different sizes
// are compiled separately.
namespace ALPAKA_ACCELERATOR_NAMESPACE::lstInputDevice {

  // one thread per track of list `list` (its entries at `tracks`): the full fit of N hits, or with kITOnly the
  // inner-tracker-only fit, with the fit corrections and the maps of `maps` if kCorrections, and the count of its
  // rejections by reason. With the fit corrections and brokenline::kOuterPrecomputedWalk, the moments of the material
  // between the fit hits are read from gapMoments (kGapMomentsPerTrack doubles per track, the inner-tracker-only fit's
  // at kITGapMomentsOffset); not read otherwise. The fit's scratch is in block-shared memory, one
  // lane per thread of the block, interleaved (element e of lane l at e * kSlots + l, so that consecutive threads
  // access consecutive addresses; on the CPU backends a block is one thread, whose one lane is contiguous and is reused
  // for each of its tracks): it keeps the per-thread stack small, as the CUDA driver reserves the largest stack frame
  // of the launched kernels for every resident thread.
  template <uint32_t N, bool kITOnly, bool kCorrections>
  struct FitTracksKernel {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  FitInput const* inputs,
                                  float bField,
                                  uint32_t list,
                                  uint32_t const* tracks,
                                  Counters* counters,
                                  FittedState* states,
                                  ::lst::FitCorrectionMaps maps,
                                  double const* gapMoments) const {
      using ::ALPAKA_ACCELERATOR_NAMESPACE::lst::fitThreadsPerBlock;
      using ::ALPAKA_ACCELERATOR_NAMESPACE::lst::kFitSharedBytesCPU;
      using ::ALPAKA_ACCELERATOR_NAMESPACE::lst::kFitSharedBytesGPU;
      constexpr uint32_t kScratch = ::ALPAKA_ACCELERATOR_NAMESPACE::brokenline::kFitScratchDoubles<N>;
      constexpr uint32_t kSlots =
          cms::alpakatools::requires_single_thread_per_block_v<Acc1D> ? 1 : fitThreadsPerBlock<N>();
      static_assert(kSlots * kScratch * sizeof(double) <= kFitSharedBytesGPU &&
                        kSlots * kScratch * sizeof(double) <= kFitSharedBytesCPU,
                    "the fit scratches of a block must fit in its static shared memory on every backend (alpaka "
                    "checks the CPU capacity only with an assertion that a release build may compile out)");
      static_assert(!kCorrections || N <= uint32_t(::ALPAKA_ACCELERATOR_NAMESPACE::brokenline::kOuterPivotMaxNodes),
                    "the pivot test of the fits with the corrections is counted for kOuterPivotMaxNodes hits");
      ALPAKA_ASSERT_ACC((alpaka::getWorkDiv<alpaka::Block, alpaka::Threads>(acc)[0u] <= kSlots));
      auto& scratch = alpaka::declareSharedVar<double[kSlots * kScratch], __COUNTER__>(acc);
      const uint32_t lane = alpaka::getIdx<alpaka::Block, alpaka::Threads>(acc)[0u];
      const uint32_t size = counters->listSize[list];
      for (uint32_t i : cms::alpakatools::uniform_elements(acc, size)) {
        const uint32_t track = tracks[i];
        FittedState& state = states[track];
        ::lstInputDevice::FitHit const* hits = kITOnly ? &inputs[track].itHits[0] : &inputs[track].hits[0];
        double const* trackGapMoments = nullptr;
        if constexpr (kCorrections && ::ALPAKA_ACCELERATOR_NAMESPACE::brokenline::kOuterPrecomputedWalk)
          trackGapMoments = gapMoments + track * kGapMomentsPerTrack + (kITOnly ? kITGapMomentsOffset : 0);
        fitState<N, kSlots, kCorrections>(acc, hits, bField, state, scratch, lane, maps, trackGapMoments);
        uint32_t* counter = nullptr;
        switch (static_cast<::lst::SeedStateStatus>(state.status)) {
          case ::lst::SeedStateStatus::kNonFinite:
            counter = kITOnly ? &counters->nITNonFinite : &counters->nNonFinite;
            break;
          case ::lst::SeedStateStatus::kChargeMismatch:
            counter = kITOnly ? &counters->nITChargeMismatch : &counters->nChargeMismatch;
            break;
          case ::lst::SeedStateStatus::kNonPositiveVariance:
            counter = kITOnly ? &counters->nITNonPositiveVariance : &counters->nNonPositiveVariance;
            break;
          default:
            break;
        }
        if (counter != nullptr)
          alpaka::atomicAdd(acc, counter, 1u, alpaka::hierarchy::Blocks{});
      }
    }
  };

  // the fits of list `list` into states, with the fit corrections if fitCorrections, and the precomputed material walk
  // of gapMoments as FitTracksKernel
  template <uint32_t N, bool kITOnly>
  void launchFits(Queue& queue,
                  uint32_t nTracks,
                  FitInput const* inputs,
                  float bField,
                  uint32_t list,
                  uint32_t const* lists,
                  Counters* counters,
                  FittedState* states,
                  bool fitCorrections,
                  ::lst::FitCorrectionMaps const& maps,
                  double const* gapMoments) {
    if (nTracks == 0)
      return;
    // The list sizes are known on the device only: the grid covers every track, and the threads beyond the size of
    // the list return at once. One track per thread: the fit keeps its small matrices in registers and local memory,
    // and its scratch in block-shared memory, which sets the number of threads per block. The fits with and without
    // the corrections use the same scratch, hence the same number.
    constexpr uint32_t kThreads = ::ALPAKA_ACCELERATOR_NAMESPACE::lst::fitThreadsPerBlock<N>();
    const auto workDiv =
        cms::alpakatools::make_workdiv<Acc1D>(cms::alpakatools::divide_up_by(nTracks, kThreads), kThreads);
    if (fitCorrections)
      alpaka::exec<Acc1D>(queue,
                          workDiv,
                          FitTracksKernel<N, kITOnly, true>{},
                          inputs,
                          bField,
                          list,
                          lists + list * nTracks,
                          counters,
                          states,
                          maps,
                          gapMoments);
    else
      alpaka::exec<Acc1D>(queue,
                          workDiv,
                          FitTracksKernel<N, kITOnly, false>{},
                          inputs,
                          bField,
                          list,
                          lists + list * nTracks,
                          counters,
                          states,
                          maps,
                          gapMoments);
  }

  template <uint32_t N>
  void fitTracks(Queue& queue,
                 uint32_t nTracks,
                 FitInput const* inputs,
                 float bField,
                 uint32_t const* lists,
                 Counters* counters,
                 FittedState* states,
                 bool fitCorrections,
                 ::lst::FitCorrectionMaps const& maps,
                 double const* gapMoments) {
    static_assert(nFitHits(N) == N, "a fit size");
    launchFits<N, false>(queue,
                         nTracks,
                         inputs,
                         bField,
                         ::lstInputDevice::fitList(N),
                         lists,
                         counters,
                         states,
                         fitCorrections,
                         maps,
                         gapMoments);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lstInputDevice

#endif
