#ifndef RecoTracker_LST_plugins_alpaka_LSTInputDeviceFitKernel_h
#define RecoTracker_LST_plugins_alpaka_LSTInputDeviceFitKernel_h

#include <Eigen/Core>  // before the SoA headers with Eigen columns

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <utility>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/LSTCore/interface/SeedStateSoA.h"
#include "RecoTracker/LSTCore/interface/alpaka/SeedStateFit.h"

#include "LSTInputDeviceKernels.h"
#include "LSTInputDeviceTrackFit.h"

// The fit kernel of the device LST input for one number of fitted hits; each compilation unit that includes this
// header instantiates fitTracks for one fit size, or the inner-tracker-only fits, so that the fits of different sizes
// are compiled separately, or fitTracksOfAllSizes for one setting of the corrections.
namespace ALPAKA_ACCELERATOR_NAMESPACE::lstInputDevice {

  // The work of one thread of the fit kernels below for entry i of list `list` (its entries at `tracks`): the full fit
  // of N hits, or with kITOnly the inner-tracker-only fit, with the scratch of lane `lane` of `scratch` (element stride
  // kSlots), and the count of its rejection by reason.
  template <uint32_t N, bool kITOnly, bool kCorrections, uint32_t kSlots>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void fitListEntry(Acc1D const& acc,
                                                   FitInput const* inputs,
                                                   float bField,
                                                   uint32_t const* tracks,
                                                   uint32_t i,
                                                   Counters* counters,
                                                   FittedState* states,
                                                   ::lst::FitCorrectionMaps const& maps,
                                                   double const* gapMoments,
                                                   double* scratch,
                                                   uint32_t lane) {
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
      for (uint32_t i : cms::alpakatools::uniform_elements(acc, size))
        fitListEntry<N, kITOnly, kCorrections, kSlots>(
            acc, inputs, bField, tracks, i, counters, states, maps, gapMoments, scratch, lane);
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

  // The fits in the order of the per-size launches of fitAllTracks, for the kernel of every size below: the
  // inner-tracker-only fit (kITFitHits hits, below every size of the full fits), then the full fits, the smallest
  // first.
  using FitSizesInLaunchOrder = std::integer_sequence<uint32_t, ::lstInputDevice::kITFitHits, 4, 6, 8, 10, 12, 14>;

  // the lanes of the fit scratch of a block of the fits of N hits: one per thread on the GPUs, one on the CPU backends
  template <uint32_t N>
  constexpr uint32_t kFitSlots = cms::alpakatools::requires_single_thread_per_block_v<Acc1D>
                                     ? 1
                                     : ::ALPAKA_ACCELERATOR_NAMESPACE::lst::fitThreadsPerBlock<N>();

  // The blocks of the fits of N hits in the kernel of every size, the inner-tracker-only fits for N = kITFitHits: if
  // `block` is one of them (block < the number of blocks of the per-size launch, computed as launchFits computes it),
  // the work of that block of FitTracksKernel<N, N == kITFitHits, kCorrections>, with the same entries, threads and
  // lanes, and true; else `block` less the blocks of N hits, and false. scratch: at least kFitSlots<N> lanes of the
  // fit scratch of N hits.
  template <uint32_t N, bool kCorrections>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool fitBlockOfSize(Acc1D const& acc,
                                                     uint32_t& block,
                                                     uint32_t nTracks,
                                                     FitInput const* inputs,
                                                     float bField,
                                                     uint32_t const* lists,
                                                     Counters* counters,
                                                     FittedState* states,
                                                     FittedState* itStates,
                                                     ::lst::FitCorrectionMaps const& maps,
                                                     double const* gapMoments,
                                                     double* scratch) {
    constexpr bool kITOnly = N == ::lstInputDevice::kITFitHits;
    static_assert(kITOnly || nFitHits(N) == N, "a fit size");
    static_assert(!kCorrections || N <= uint32_t(::ALPAKA_ACCELERATOR_NAMESPACE::brokenline::kOuterPivotMaxNodes),
                  "the pivot test of the fits with the corrections is counted for kOuterPivotMaxNodes hits");
    constexpr uint32_t kList = kITOnly ? ::lstInputDevice::kITFitList : ::lstInputDevice::fitList(N);
    constexpr uint32_t kThreads = ::ALPAKA_ACCELERATOR_NAMESPACE::lst::fitThreadsPerBlock<N>();
    const uint32_t nBlocks = cms::alpakatools::divide_up_by(nTracks, kThreads);
    if (block >= nBlocks) {
      block -= nBlocks;
      return false;
    }
    // the entries of the block, as in the per-size kernel: one per thread on the GPUs, the threads beyond kThreads
    // idle; all of them in the block's one thread on the CPU backends
    const uint32_t size = counters->listSize[kList];
    const uint32_t first = block * kThreads;
    if (first >= size)
      return true;
    const uint32_t lane = alpaka::getIdx<alpaka::Block, alpaka::Threads>(acc)[0u];
    for (uint32_t local : cms::alpakatools::independent_group_elements(acc, std::min(kThreads, size - first)))
      fitListEntry<N, kITOnly, kCorrections, kFitSlots<N>>(acc,
                                                           inputs,
                                                           bField,
                                                           lists + kList * nTracks,
                                                           first + local,
                                                           counters,
                                                           kITOnly ? itStates : states,
                                                           maps,
                                                           gapMoments,
                                                           scratch,
                                                           lane);
    return true;
  }

  // The fits of every size kSizes in one kernel: the blocks of the per-size launches of launchFits laid end to end in
  // the order of kSizes, each block doing the work of its block of FitTracksKernel (fitBlockOfSize), so that the fits
  // of all sizes run at the same time instead of one launch after the other. The inner-tracker-only fits read the
  // inputs, lists and gap moments that the full fits read and write only their own states and counters, so they run
  // in the same kernel. The blocks have the threads of the largest size; a block of N hits uses its first
  // fitThreadsPerBlock<N>() threads, with one block-shared scratch of the largest of the sizes' block scratches. Same
  // fits, same lanes and same inputs per track as the per-size kernels, so the same states and counters.
  template <bool kCorrections, uint32_t... kSizes>
  struct FitTracksOfAllSizesKernel {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  uint32_t nTracks,
                                  FitInput const* inputs,
                                  float bField,
                                  uint32_t const* lists,
                                  Counters* counters,
                                  FittedState* states,
                                  FittedState* itStates,
                                  ::lst::FitCorrectionMaps maps,
                                  double const* gapMoments) const {
      using ::ALPAKA_ACCELERATOR_NAMESPACE::lst::kFitSharedBytesCPU;
      using ::ALPAKA_ACCELERATOR_NAMESPACE::lst::kFitSharedBytesGPU;
      constexpr uint32_t kScratch = std::max(
          {kFitSlots<kSizes> * uint32_t(::ALPAKA_ACCELERATOR_NAMESPACE::brokenline::kFitScratchDoubles<kSizes>)...});
      static_assert(kScratch * sizeof(double) <= kFitSharedBytesGPU && kScratch * sizeof(double) <= kFitSharedBytesCPU,
                    "the fit scratches of a block must fit in its static shared memory on every backend (alpaka "
                    "checks the CPU capacity only with an assertion that a release build may compile out)");
      auto& scratch = alpaka::declareSharedVar<double[kScratch], __COUNTER__>(acc);
      uint32_t block = alpaka::getIdx<alpaka::Grid, alpaka::Blocks>(acc)[0u];
      // the first size whose blocks hold this block, in the order of kSizes
      (void)(fitBlockOfSize<kSizes, kCorrections>(
                 acc, block, nTracks, inputs, bField, lists, counters, states, itStates, maps, gapMoments, scratch) ||
             ...);
    }
  };

  // The launch of FitTracksOfAllSizesKernel over the sizes kSizes, without the blocks of the sizes above maxFitHits:
  // kSizes increase, so those are the last blocks, and the other blocks keep their sizes.
  template <bool kCorrections, uint32_t... kSizes>
  void launchFitsOfAllSizes(Queue& queue,
                            uint32_t nTracks,
                            FitInput const* inputs,
                            float bField,
                            uint32_t const* lists,
                            Counters* counters,
                            FittedState* states,
                            FittedState* itStates,
                            ::lst::FitCorrectionMaps const& maps,
                            double const* gapMoments,
                            uint32_t maxFitHits,
                            std::integer_sequence<uint32_t, kSizes...>) {
    using ::ALPAKA_ACCELERATOR_NAMESPACE::lst::fitThreadsPerBlock;
    constexpr uint32_t kSizeList[] = {kSizes...};
    static_assert(std::is_sorted(std::begin(kSizeList), std::end(kSizeList)),
                  "the sizes above the cap are the last ones");
    const uint32_t nBlocks =
        ((kSizes > maxFitHits ? 0 : cms::alpakatools::divide_up_by(nTracks, fitThreadsPerBlock<kSizes>())) + ...);
    constexpr uint32_t kThreads = std::max({fitThreadsPerBlock<kSizes>()...});
    alpaka::exec<Acc1D>(queue,
                        cms::alpakatools::make_workdiv<Acc1D>(nBlocks, kThreads),
                        FitTracksOfAllSizesKernel<kCorrections, kSizes...>{},
                        nTracks,
                        inputs,
                        bField,
                        lists,
                        counters,
                        states,
                        itStates,
                        maps,
                        gapMoments);
  }

  template <bool kCorrections>
  void fitTracksOfAllSizes(Queue& queue,
                           uint32_t nTracks,
                           FitInput const* inputs,
                           float bField,
                           uint32_t const* lists,
                           Counters* counters,
                           FittedState* states,
                           FittedState* itStates,
                           ::lst::FitCorrectionMaps const& maps,
                           double const* gapMoments,
                           uint32_t maxFitHits) {
    static_assert(::lstInputDevice::kITFitHits == 3 && ::lstInputDevice::kNumFitSizes == 6 &&
                      ::lstInputDevice::kMinFitHits == 4 && ::lstInputDevice::kMaxFitHits == 14,
                  "FitSizesInLaunchOrder lists the inner-tracker-only fit and every fit size");
    if (nTracks == 0)
      return;
    launchFitsOfAllSizes<kCorrections>(queue,
                                       nTracks,
                                       inputs,
                                       bField,
                                       lists,
                                       counters,
                                       states,
                                       itStates,
                                       maps,
                                       gapMoments,
                                       maxFitHits,
                                       FitSizesInLaunchOrder{});
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lstInputDevice

#endif
