#ifndef RecoTracker_LSTCore_src_alpaka_TCSeedStateFitKernel_h
#define RecoTracker_LSTCore_src_alpaka_TCSeedStateFitKernel_h

// The fit kernel of the seed states of the track candidates for one number of fitted hits; each compilation unit that
// includes this header instantiates fitCandidates for one N, so that the fits of different sizes are compiled
// separately, or fitCandidatesOfAllSizes for one setting of the corrections and strip rules. Compiled only in CMSSW, as
// the fit (TCSeedStateFit.h).
#ifndef LST_STANDALONE

#include <Eigen/Core>  // before the SoA headers with Eigen columns

#include <algorithm>
#include <cstdint>
#include <utility>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/LSTCore/interface/LSTInputSoA.h"
#include "RecoTracker/LSTCore/interface/SeedStateFitTypes.h"
#include "RecoTracker/LSTCore/interface/SeedStateSoA.h"
#include "RecoTracker/LSTCore/interface/alpaka/SeedStateFit.h"
#include "RecoTracker/LSTCore/interface/alpaka/TCSeedStateFit.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst::tcSeedState {

  // The work of one thread of the fit kernels below for entry i of the list of N hits (`list`): the Broken Line Fit
  // of the candidate's prepared hits with the scratch of lane `lane` of `scratch` (element stride kSlots), its checks,
  // and the count of its rejection by reason. kStripRules: the fit with the strip rules, with the records of
  // stripRules and moveHits; neither is read otherwise.
  template <uint32_t N, uint32_t kSlots, bool kCorrections, bool kStripRules>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void fitListEntry(Acc1D const& acc,
                                                   float bField,
                                                   FitInput const* inputs,
                                                   uint32_t const* list,
                                                   uint32_t i,
                                                   Counters* counters,
                                                   ::lst::FittedState* states,
                                                   ::lst::FitCorrectionMaps const& maps,
                                                   double const* gapMoments,
                                                   StripRuleRecords* stripRules,
                                                   bool moveHits,
                                                   double* scratch,
                                                   uint32_t lane) {
    static_assert(!kStripRules || kCorrections, "the strip rules run only in the fit with the corrections");
    const uint32_t candidate = list[i];
    ::lst::FittedState& state = states[candidate];
    double const* candidateGapMoments = nullptr;
    if constexpr (kCorrections && brokenline::kOuterPrecomputedWalk)
      candidateGapMoments = gapMoments + candidate * kGapMomentsOfFit<kMaxFitHits>;
    if constexpr (kStripRules)
      fitState<N, kSlots, true, brokenline::kOuterPrecomputedWalk, true>(acc,
                                                                         inputs[candidate].hits,
                                                                         bField,
                                                                         state,
                                                                         scratch,
                                                                         lane,
                                                                         maps,
                                                                         candidateGapMoments,
                                                                         stripRules + candidate,
                                                                         moveHits);
    else
      fitState<N, kSlots, kCorrections>(
          acc, inputs[candidate].hits, bField, state, scratch, lane, maps, candidateGapMoments);
    uint32_t* counter = nullptr;
    switch (static_cast<::lst::SeedStateStatus>(state.status)) {
      case ::lst::SeedStateStatus::kNonFinite:
        counter = &counters->nNonFinite;
        break;
      case ::lst::SeedStateStatus::kChargeMismatch:
        counter = &counters->nChargeMismatch;
        break;
      case ::lst::SeedStateStatus::kNonPositiveVariance:
        counter = &counters->nNonPositiveVariance;
        break;
      default:
        break;
    }
    if (counter != nullptr)
      alpaka::atomicAdd(acc, counter, 1u, alpaka::hierarchy::Blocks{});
  }

  // One thread per track candidate of the list of N hits: the Broken Line Fit of its prepared hits, its checks, and
  // the count of its rejections by reason; with the fit corrections and the maps of `maps` if kCorrections. With the
  // fit corrections and brokenline::kOuterPrecomputedWalk, the moments of the material between the fit hits are read
  // from gapMoments (kGapMomentsOfFit<kMaxFitHits> doubles per candidate); not read otherwise. The hit selection ran
  // before, in the prepare kernel, so that this kernel
  // keeps only the fit's small matrices in registers and local memory, and the fit's scratch in block-shared memory,
  // one lane per thread of the block, interleaved (element e of lane l at e * kSlots + l, so that consecutive threads
  // access consecutive addresses; on the CPU backends a block is one thread, whose one lane is contiguous and is reused
  // for each of its candidates): it keeps the per-thread stack small, as the CUDA driver reserves the largest stack
  // frame of the launched kernels for every resident thread.
  // kStripRules: the fit with the outer-tracker strip rules (fitState with kStripRules), only with kCorrections, in
  // the specialization below; the kernels without them are this template.
  template <uint32_t N, bool kCorrections, bool kStripRules = false>
  struct FitCandidatesKernel {
    static_assert(!kStripRules, "the strip rules run only in the fit with the corrections");
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ::lst::HitsBaseConst hits,
                                  FitInput const* inputs,
                                  uint32_t const* list,
                                  Counters* counters,
                                  ::lst::FittedState* states,
                                  ::lst::FitCorrectionMaps maps,
                                  double const* gapMoments) const {
      constexpr uint32_t kScratch = brokenline::kFitScratchDoubles<N>;
      constexpr uint32_t kSlots =
          cms::alpakatools::requires_single_thread_per_block_v<Acc1D> ? 1 : fitThreadsPerBlock<N>();
      static_assert(kSlots * kScratch * sizeof(double) <= kFitSharedBytesGPU &&
                        kSlots * kScratch * sizeof(double) <= kFitSharedBytesCPU,
                    "the fit scratches of a block must fit in its static shared memory on every backend (alpaka "
                    "checks the CPU capacity only with an assertion that a release build may compile out)");
      static_assert(!kCorrections || N <= uint32_t(brokenline::kOuterPivotMaxNodes),
                    "the pivot test of the fits with the corrections is counted for kOuterPivotMaxNodes hits");
      ALPAKA_ASSERT_ACC((alpaka::getWorkDiv<alpaka::Block, alpaka::Threads>(acc)[0u] <= kSlots));
      auto& scratch = alpaka::declareSharedVar<double[kSlots * kScratch], __COUNTER__>(acc);
      const uint32_t lane = alpaka::getIdx<alpaka::Block, alpaka::Threads>(acc)[0u];
      const uint32_t size = counters->listSize[fitList(N)];
      const float bField = hits.B();
      for (uint32_t i : cms::alpakatools::uniform_elements(acc, size))
        fitListEntry<N, kSlots, kCorrections, false>(
            acc, bField, inputs, list, i, counters, states, maps, gapMoments, nullptr, false, scratch, lane);
    }
  };

  // The fit kernel with the corrections and the outer-tracker strip rules: as the kernel above, with the strip-rule
  // records of each candidate (stripRules, one StripRuleRecords per track candidate, filled by the prepare kernel)
  // and moveHits (StripRuleOptions::move). The records of a candidate are read and written by its thread only.
  template <uint32_t N>
  struct FitCandidatesKernel<N, true, true> {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ::lst::HitsBaseConst hits,
                                  FitInput const* inputs,
                                  uint32_t const* list,
                                  Counters* counters,
                                  ::lst::FittedState* states,
                                  ::lst::FitCorrectionMaps maps,
                                  double const* gapMoments,
                                  StripRuleRecords* stripRules,
                                  bool moveHits) const {
      constexpr uint32_t kScratch = brokenline::kFitScratchDoubles<N>;
      constexpr uint32_t kSlots =
          cms::alpakatools::requires_single_thread_per_block_v<Acc1D> ? 1 : fitThreadsPerBlock<N>();
      static_assert(kSlots * kScratch * sizeof(double) <= kFitSharedBytesGPU &&
                        kSlots * kScratch * sizeof(double) <= kFitSharedBytesCPU,
                    "the fit scratches of a block must fit in its static shared memory on every backend (alpaka "
                    "checks the CPU capacity only with an assertion that a release build may compile out)");
      static_assert(N <= uint32_t(brokenline::kOuterPivotMaxNodes),
                    "the pivot test of the fits with the corrections is counted for kOuterPivotMaxNodes hits");
      static_assert(N <= kMaxFitHits, "the strip-rule records hold kMaxFitHits hits");
      ALPAKA_ASSERT_ACC((alpaka::getWorkDiv<alpaka::Block, alpaka::Threads>(acc)[0u] <= kSlots));
      auto& scratch = alpaka::declareSharedVar<double[kSlots * kScratch], __COUNTER__>(acc);
      const uint32_t lane = alpaka::getIdx<alpaka::Block, alpaka::Threads>(acc)[0u];
      const uint32_t size = counters->listSize[fitList(N)];
      const float bField = hits.B();
      for (uint32_t i : cms::alpakatools::uniform_elements(acc, size))
        fitListEntry<N, kSlots, true, true>(
            acc, bField, inputs, list, i, counters, states, maps, gapMoments, stripRules, moveHits, scratch, lane);
    }
  };

  template <uint32_t N>
  void fitCandidates(Queue& queue,
                     ::lst::HitsBaseConst hits,
                     uint32_t nTCs,
                     Scratch const& scratch,
                     bool fitCorrections,
                     ::lst::FitCorrectionMaps const& maps,
                     double const* gapMoments,
                     StripRuleOptions const& stripRules) {
    static_assert(fitSize(N) == N, "a fit size");
    if (nTCs == 0)
      return;
    // The list sizes are known on the device only: the grid covers every track candidate, and the threads beyond the
    // size of the list return at once. One track candidate per thread: the fit keeps its small matrices in registers
    // and local memory, and its scratch in block-shared memory, which sets the number of threads per block. The fits
    // with and without the corrections use the same scratch, hence the same number.
    constexpr uint32_t kThreads = fitThreadsPerBlock<N>();
    const auto workDiv =
        cms::alpakatools::make_workdiv<Acc1D>(cms::alpakatools::divide_up_by(nTCs, kThreads), kThreads);
    if (fitCorrections && stripRules.any())
      alpaka::exec<Acc1D>(queue,
                          workDiv,
                          FitCandidatesKernel<N, true, true>{},
                          hits,
                          scratch.inputs,
                          scratch.lists + fitList(N) * nTCs,
                          scratch.counters,
                          scratch.states,
                          maps,
                          gapMoments,
                          scratch.stripRules,
                          stripRules.move);
    else if (fitCorrections)
      alpaka::exec<Acc1D>(queue,
                          workDiv,
                          FitCandidatesKernel<N, true>{},
                          hits,
                          scratch.inputs,
                          scratch.lists + fitList(N) * nTCs,
                          scratch.counters,
                          scratch.states,
                          maps,
                          gapMoments);
    else
      alpaka::exec<Acc1D>(queue,
                          workDiv,
                          FitCandidatesKernel<N, false>{},
                          hits,
                          scratch.inputs,
                          scratch.lists + fitList(N) * nTCs,
                          scratch.counters,
                          scratch.states,
                          maps,
                          gapMoments);
  }

  // The fit sizes in the order of the per-size launches of fitSeedStates, for the kernel of every size below.
  using FitSizesInLaunchOrder = std::integer_sequence<uint32_t, 14, 12, 10, 8, 6, 5>;

  // the lanes of the fit scratch of a block of the fits of N hits: one per thread on the GPUs, one on the CPU backends
  template <uint32_t N>
  constexpr uint32_t kFitSlots =
      cms::alpakatools::requires_single_thread_per_block_v<Acc1D> ? 1 : fitThreadsPerBlock<N>();

  // The blocks of the fits of N hits in the kernel of every size: if `block` is one of them (block < the number of
  // blocks of the launch of N hits, computed as fitCandidates<N> computes it), the work of that block of
  // FitCandidatesKernel<N, kCorrections, kStripRules>, with the same entries, threads and lanes, and true; else
  // `block` less the blocks of N hits, and false. scratch: at least kFitSlots<N> lanes of the fit scratch of N hits.
  // A size above the cap maxFitHits, whose list is empty, has no blocks.
  template <uint32_t N, bool kCorrections, bool kStripRules>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool fitBlockOfSize(Acc1D const& acc,
                                                     uint32_t& block,
                                                     uint32_t nTCs,
                                                     float bField,
                                                     FitInput const* inputs,
                                                     uint32_t const* lists,
                                                     Counters* counters,
                                                     ::lst::FittedState* states,
                                                     ::lst::FitCorrectionMaps const& maps,
                                                     double const* gapMoments,
                                                     StripRuleRecords* stripRules,
                                                     bool moveHits,
                                                     double* scratch,
                                                     uint32_t maxFitHits) {
    static_assert(fitSize(N) == N, "a fit size");
    static_assert(!kCorrections || N <= uint32_t(brokenline::kOuterPivotMaxNodes),
                  "the pivot test of the fits with the corrections is counted for kOuterPivotMaxNodes hits");
    static_assert(!kStripRules || N <= kMaxFitHits, "the strip-rule records hold kMaxFitHits hits");
    constexpr uint32_t kThreads = fitThreadsPerBlock<N>();
    const uint32_t nBlocks = N > maxFitHits ? 0 : cms::alpakatools::divide_up_by(nTCs, kThreads);
    if (block >= nBlocks) {
      block -= nBlocks;
      return false;
    }
    // the entries of the block, as in the per-size kernel: one per thread on the GPUs, the threads beyond kThreads
    // idle; all of them in the block's one thread on the CPU backends
    const uint32_t size = counters->listSize[fitList(N)];
    const uint32_t first = block * kThreads;
    if (first >= size)
      return true;
    const uint32_t lane = alpaka::getIdx<alpaka::Block, alpaka::Threads>(acc)[0u];
    for (uint32_t local : cms::alpakatools::independent_group_elements(acc, std::min(kThreads, size - first)))
      fitListEntry<N, kFitSlots<N>, kCorrections, kStripRules>(acc,
                                                               bField,
                                                               inputs,
                                                               lists + fitList(N) * nTCs,
                                                               first + local,
                                                               counters,
                                                               states,
                                                               maps,
                                                               gapMoments,
                                                               stripRules,
                                                               moveHits,
                                                               scratch,
                                                               lane);
    return true;
  }

  // The fits of every size kSizes in one kernel: the blocks of the per-size launches of fitCandidates<N> laid end to
  // end in the order of kSizes, each block doing the work of its block of FitCandidatesKernel<N, kCorrections,
  // kStripRules> (fitBlockOfSize), so that the fits of all sizes run at the same time instead of one launch after the
  // other. The blocks have the threads of the largest size; a block of N hits uses its first fitThreadsPerBlock<N>()
  // threads, with one block-shared scratch of the largest of the sizes' block scratches. Same fits, same lanes and same
  // inputs per candidate as the per-size kernels, so the same states and counters. The sizes above the cap maxFitHits
  // have no blocks.
  template <bool kCorrections, bool kStripRules, uint32_t... kSizes>
  struct FitCandidatesOfAllSizesKernel {
    static_assert(!kStripRules || kCorrections, "the strip rules run only in the fit with the corrections");
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ::lst::HitsBaseConst hits,
                                  uint32_t nTCs,
                                  FitInput const* inputs,
                                  uint32_t const* lists,
                                  Counters* counters,
                                  ::lst::FittedState* states,
                                  ::lst::FitCorrectionMaps maps,
                                  double const* gapMoments,
                                  StripRuleRecords* stripRules,
                                  bool moveHits,
                                  uint32_t maxFitHits) const {
      constexpr uint32_t kScratch = std::max({kFitSlots<kSizes> * uint32_t(brokenline::kFitScratchDoubles<kSizes>)...});
      static_assert(kScratch * sizeof(double) <= kFitSharedBytesGPU && kScratch * sizeof(double) <= kFitSharedBytesCPU,
                    "the fit scratches of a block must fit in its static shared memory on every backend (alpaka "
                    "checks the CPU capacity only with an assertion that a release build may compile out)");
      auto& scratch = alpaka::declareSharedVar<double[kScratch], __COUNTER__>(acc);
      const float bField = hits.B();
      uint32_t block = alpaka::getIdx<alpaka::Grid, alpaka::Blocks>(acc)[0u];
      // the first size whose blocks hold this block, in the order of kSizes
      (void)(fitBlockOfSize<kSizes, kCorrections, kStripRules>(acc,
                                                               block,
                                                               nTCs,
                                                               bField,
                                                               inputs,
                                                               lists,
                                                               counters,
                                                               states,
                                                               maps,
                                                               gapMoments,
                                                               stripRules,
                                                               moveHits,
                                                               scratch,
                                                               maxFitHits) ||
             ...);
    }
  };

  // the launch of FitCandidatesOfAllSizesKernel over the sizes kSizes, without blocks for the sizes above maxFitHits
  template <bool kCorrections, bool kStripRules, uint32_t... kSizes>
  void launchFitsOfAllSizes(Queue& queue,
                            ::lst::HitsBaseConst hits,
                            uint32_t nTCs,
                            Scratch const& scratch,
                            ::lst::FitCorrectionMaps const& maps,
                            double const* gapMoments,
                            bool moveHits,
                            uint32_t maxFitHits,
                            std::integer_sequence<uint32_t, kSizes...>) {
    const uint32_t nBlocks =
        ((kSizes > maxFitHits ? 0 : cms::alpakatools::divide_up_by(nTCs, fitThreadsPerBlock<kSizes>())) + ...);
    constexpr uint32_t kThreads = std::max({fitThreadsPerBlock<kSizes>()...});
    alpaka::exec<Acc1D>(queue,
                        cms::alpakatools::make_workdiv<Acc1D>(nBlocks, kThreads),
                        FitCandidatesOfAllSizesKernel<kCorrections, kStripRules, kSizes...>{},
                        hits,
                        nTCs,
                        scratch.inputs,
                        scratch.lists,
                        scratch.counters,
                        scratch.states,
                        maps,
                        gapMoments,
                        kStripRules ? scratch.stripRules : nullptr,
                        kStripRules && moveHits,
                        maxFitHits);
  }

  template <bool kCorrections, bool kStripRules>
  void fitCandidatesOfAllSizes(Queue& queue,
                               ::lst::HitsBaseConst hits,
                               uint32_t nTCs,
                               Scratch const& scratch,
                               ::lst::FitCorrectionMaps const& maps,
                               double const* gapMoments,
                               bool moveHits,
                               uint32_t maxFitHits) {
    static_assert(kNumFitSizes == 6 && kMaxFitHits == 14 && kMinFitHits == 5,
                  "FitSizesInLaunchOrder lists every fit size");
    if (nTCs == 0)
      return;
    launchFitsOfAllSizes<kCorrections, kStripRules>(
        queue, hits, nTCs, scratch, maps, gapMoments, moveHits, maxFitHits, FitSizesInLaunchOrder{});
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst::tcSeedState

#endif  // LST_STANDALONE

#endif
