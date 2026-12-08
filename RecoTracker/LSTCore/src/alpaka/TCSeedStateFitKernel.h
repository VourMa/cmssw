#ifndef RecoTracker_LSTCore_src_alpaka_TCSeedStateFitKernel_h
#define RecoTracker_LSTCore_src_alpaka_TCSeedStateFitKernel_h

// The fit kernel of the seed states of the track candidates for one number of fitted hits; each compilation unit that
// includes this header instantiates fitCandidates for one N, so that the fits of different sizes are compiled
// separately. Compiled only in CMSSW, as the fit (TCSeedStateFit.h).
#ifndef LST_STANDALONE

#include <Eigen/Core>  // before the SoA headers with Eigen columns

#include <cstdint>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/LSTCore/interface/LSTInputSoA.h"
#include "RecoTracker/LSTCore/interface/SeedStateFitTypes.h"
#include "RecoTracker/LSTCore/interface/SeedStateSoA.h"
#include "RecoTracker/LSTCore/interface/alpaka/SeedStateFit.h"
#include "RecoTracker/LSTCore/interface/alpaka/TCSeedStateFit.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst::tcSeedState {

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
      for (uint32_t i : cms::alpakatools::uniform_elements(acc, size)) {
        const uint32_t candidate = list[i];
        ::lst::FittedState& state = states[candidate];
        double const* candidateGapMoments = nullptr;
        if constexpr (kCorrections && brokenline::kOuterPrecomputedWalk)
          candidateGapMoments = gapMoments + candidate * kGapMomentsOfFit<kMaxFitHits>;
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
      for (uint32_t i : cms::alpakatools::uniform_elements(acc, size)) {
        const uint32_t candidate = list[i];
        ::lst::FittedState& state = states[candidate];
        double const* candidateGapMoments = nullptr;
        if constexpr (brokenline::kOuterPrecomputedWalk)
          candidateGapMoments = gapMoments + candidate * kGapMomentsOfFit<kMaxFitHits>;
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

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst::tcSeedState

#endif  // LST_STANDALONE

#endif
