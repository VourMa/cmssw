// Compiled only in CMSSW, as the fit (TCSeedStateFit.h).
#ifndef LST_STANDALONE

#include <Eigen/Core>  // before the SoA headers with Eigen columns

#include <algorithm>
#include <cstdint>
#include <optional>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/LSTCore/interface/SeedStateSoA.h"
#include "RecoTracker/LSTCore/interface/alpaka/SeedStateFit.h"
#include "RecoTracker/LSTCore/interface/alpaka/TCSeedStateFit.h"
#include "RecoTracker/LSTCore/interface/alpaka/TCSeedStateSelection.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst::tcSeedState {

  namespace {

    // one thread per track candidate: prepareCandidate, then its entry in the list of its fit size or the counter of
    // why it is not fitted; with a strip rule on (stripRules not null), also the candidate's strip-rule records, with
    // the partners of combineSensors; the fit sizes capped at maxFitHits, the hits above the fit size chosen with
    // preferMacroPixelHits
    struct PrepareFitsKernel {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::lst::LSTInputConstView input,
                                    ::lst::OTHitCovarianceInputs otHits,
                                    ::lst::TrackCandidatesBaseConst candidates,
                                    uint32_t nTCs,
                                    FitInput* inputs,
                                    ::lst::FittedState* states,
                                    uint32_t* lists,
                                    Counters* counters,
                                    bool fitBothHitsOfOTModules,
                                    bool combineSensors,
                                    StripRuleRecords* stripRules,
                                    uint32_t maxFitHits,
                                    bool preferMacroPixelHits) const {
        const InputHits inputHits{input.hits(), input.hitsIT(), input.pixelSeeds(), input.hits().nHitsOT(), otHits};
        for (uint32_t candidate : cms::alpakatools::uniform_elements(acc, nTCs)) {
          Collected collected;
          Selection selection;
          const Preparation preparation = prepareCandidate(inputHits,
                                                           candidates.hitIndices()[candidate],
                                                           candidates.trackCandidateType()[candidate],
                                                           fitBothHitsOfOTModules,
                                                           collected,
                                                           selection,
                                                           inputs[candidate],
                                                           states[candidate],
                                                           combineSensors,
                                                           stripRules != nullptr ? stripRules + candidate : nullptr,
                                                           maxFitHits,
                                                           preferMacroPixelHits);
          if (preparation == Preparation::kPLS) {
            alpaka::atomicAdd(acc, &counters->nNotFittedPLS, 1u, alpaka::hierarchy::Blocks{});
          } else if (preparation == Preparation::kTooFewHits) {
            alpaka::atomicAdd(acc, &counters->nTooFewHits, 1u, alpaka::hierarchy::Blocks{});
          } else {
            const uint32_t list = fitList(selection.nFit);
            lists[list * nTCs + alpaka::atomicAdd(acc, &counters->listSize[list], 1u, alpaka::hierarchy::Blocks{})] =
                candidate;
          }
        }
      }
    };

    // One thread per track candidate: its row at its index, so that the rows do not depend on the order of the
    // lists. The per-event scalars once per grid.
    struct FillSeedStatesKernel {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::lst::HitsBaseConst hits,
                                    ::lst::TrackCandidatesBaseConst candidates,
                                    uint32_t nTCs,
                                    ::lst::TCSeedStatesView seedStates,
                                    ::lst::FittedState const* states,
                                    Counters const* counters,
                                    bool fitCorrections) const {
        auto state = seedStates.state();
        auto extra = seedStates.extra();
        if (cms::alpakatools::once_per_grid(acc)) {
          state.B() = hits.B();
          state.fitCorrections() = fitCorrections ? 1 : 0;
          extra.nTCs() = nTCs;
          extra.nNotFittedPLS() = counters->nNotFittedPLS;
          extra.nTooFewHits() = counters->nTooFewHits;
          extra.nNonFinite() = counters->nNonFinite;
          extra.nChargeMismatch() = counters->nChargeMismatch;
          extra.nNonPositiveVariance() = counters->nNonPositiveVariance;
        }
        for (uint32_t candidate : cms::alpakatools::uniform_elements(acc, nTCs)) {
          ::lst::FittedState const& fitted = states[candidate];
          auto const& row = fitted.row;
          const ::lst::LSTObjType type = candidates.trackCandidateType()[candidate];
          auto out = state[candidate];
          out.type() = type;
          out.status() = fitted.status;
          out.x() = row.x;
          out.y() = row.y;
          out.z() = row.z;
          out.phi() = row.phi;
          out.cotTheta() = row.cotTheta;
          out.kappa() = row.kappa;
          for (int k = 0; k < 6; ++k)
            state.covCircle()[candidate][k] = row.covCircle[k];
          for (int k = 0; k < 3; ++k)
            state.covLine()[candidate][k] = row.covLine[k];
          for (int k = 0; k < 6; ++k)
            state.covCircleLine()[candidate][k] = fitted.covCircleLine[k];
          out.charge() = row.charge;
          out.nFit() = fitted.nFit;
          out.refFallback() = fitted.refFallback;
          out.pixelSeedIndex() = rowPixelSeedIndex(type, candidates.pixelSeedIndex()[candidate]);
          out.stateHit() = fitted.stateHit;
        }
      }
    };

    // The number of hits of the fits of list `list` (the inverse of fitList).
    ALPAKA_FN_HOST_ACC constexpr uint32_t fitHitsOfList(uint32_t list) {
      return list == kNumFitSizes - 1 ? kMinFitHits : kMaxFitHits - 2 * list;
    }

    // the gaps between consecutive fit hits of the fits of every list, per track candidate
    constexpr uint32_t gapsPerCandidateOfAllLists() {
      uint32_t gaps = 0;
      for (uint32_t list = 0; list < kNumFitSizes; ++list)
        gaps += fitHitsOfList(list) - 1;
      return gaps;
    }
    static_assert(fitHitsOfList(fitList(14)) == 14 && fitHitsOfList(fitList(12)) == 12 &&
                  fitHitsOfList(fitList(10)) == 10 && fitHitsOfList(fitList(8)) == 8 &&
                  fitHitsOfList(fitList(6)) == 6 && fitHitsOfList(fitList(5)) == 5);

    // One thread per gap between consecutive fit hits of every fit with the corrections, for the precomputed material
    // walk (brokenline::kOuterPrecomputedWalk): the moments of the gap's chord into gapMoments, at the slots of its
    // track candidate (kGapMomentsOfFit<kMaxFitHits> doubles per candidate). The threads run over the lists in order,
    // nTCs * (nFit - 1) threads per list of fits of nFit hits; the list sizes are known on the device only, so the
    // threads beyond the size of their list return at once. Each thread walks one chord, so many more threads read the
    // material map at once than the fit kernels, one thread per track candidate, have.
    struct FitGapMomentsKernel {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    FitInput const* inputs,
                                    uint32_t nTCs,
                                    uint32_t const* lists,
                                    Counters const* counters,
                                    ::lst::FitCorrectionMaps maps,
                                    double* gapMoments) const {
        constexpr uint32_t kGapsPerCandidate = gapsPerCandidateOfAllLists();
        for (uint32_t i : cms::alpakatools::uniform_elements(acc, nTCs * kGapsPerCandidate)) {
          uint32_t list = 0, gaps = fitHitsOfList(0) - 1, index = i;
          while (index >= nTCs * gaps) {
            index -= nTCs * gaps;
            ++list;
            gaps = fitHitsOfList(list) - 1;
          }
          const uint32_t entry = index / gaps, gap = index % gaps;
          if (entry >= counters->listSize[list])
            continue;
          const uint32_t candidate = lists[list * nTCs + entry];
          fitGapMoments(acc,
                        inputs[candidate].hits,
                        gap,
                        maps,
                        gapMoments + candidate * kGapMomentsOfFit<kMaxFitHits> + gap * brokenline::kGapMomentsDoubles);
        }
      }
    };

  }  // namespace

  void prepareFits(Queue& queue,
                   ::lst::LSTInputConstView input,
                   ::lst::OTHitCovarianceInputs const& otHits,
                   ::lst::TrackCandidatesBaseConst candidates,
                   uint32_t nTCs,
                   Scratch const& scratch,
                   bool fitBothHitsOfOTModules,
                   StripRuleOptions const& stripRules,
                   uint32_t maxFitHits,
                   bool preferMacroPixelHits) {
    if (nTCs == 0)
      return;
    // one track candidate per thread, with its collected hits in local memory
    constexpr uint32_t kThreads = 64;
    alpaka::exec<Acc1D>(queue,
                        cms::alpakatools::make_workdiv<Acc1D>(cms::alpakatools::divide_up_by(nTCs, kThreads), kThreads),
                        PrepareFitsKernel{},
                        input,
                        otHits,
                        candidates,
                        nTCs,
                        scratch.inputs,
                        scratch.states,
                        scratch.lists,
                        scratch.counters,
                        fitBothHitsOfOTModules,
                        stripRules.partners,
                        stripRules.any() ? scratch.stripRules : nullptr,
                        maxFitHits,
                        preferMacroPixelHits);
  }

  void fillSeedStates(Queue& queue,
                      ::lst::HitsBaseConst hits,
                      ::lst::TrackCandidatesBaseConst candidates,
                      uint32_t nTCs,
                      ::lst::TCSeedStatesView seedStates,
                      Scratch const& scratch,
                      bool fitCorrections) {
    constexpr uint32_t kThreads = 256;
    // at least one block, for the per-event scalars
    alpaka::exec<Acc1D>(
        queue,
        cms::alpakatools::make_workdiv<Acc1D>(std::max(1u, cms::alpakatools::divide_up_by(nTCs, kThreads)), kThreads),
        FillSeedStatesKernel{},
        hits,
        candidates,
        nTCs,
        seedStates,
        scratch.states,
        scratch.counters,
        fitCorrections);
  }

  void fitSeedStates(Queue& queue,
                     ::lst::LSTInputConstView input,
                     ::lst::OTHitCovarianceInputs const& otHits,
                     ::lst::TrackCandidatesBaseConst candidates,
                     uint32_t nTCs,
                     ::lst::TCSeedStatesView seedStates,
                     Scratch const& scratch,
                     bool fitCorrections,
                     ::lst::FitCorrectionMaps const& maps,
                     bool fitBothHitsOfOTModules,
                     StripRuleOptions const& stripRules,
                     bool fitAllSizesInOneLaunch,
                     uint32_t maxFitHits,
                     bool preferMacroPixelHits) {
    auto counters = cms::alpakatools::make_device_view(queue, *scratch.counters);
    alpaka::memset(queue, counters, 0);
    prepareFits(queue,
                input,
                otHits,
                candidates,
                nTCs,
                scratch,
                fitBothHitsOfOTModules,
                stripRules,
                maxFitHits,
                preferMacroPixelHits);
    // The precomputed material walk: the moments of every gap of every fit, in a buffer of the event that is freed in
    // queue order after the fits that read it. One thread per gap. The gap kernel is compiled with either setting of
    // brokenline::kOuterPrecomputedWalk and launched only with true.
    std::optional<cms::alpakatools::device_buffer<Device, double[]>> gapMoments;
    if (brokenline::kOuterPrecomputedWalk && fitCorrections && nTCs > 0) {
      gapMoments.emplace(cms::alpakatools::make_device_buffer<double[]>(queue, nTCs * kGapMomentsOfFit<kMaxFitHits>));
      constexpr uint32_t kThreads = 256;
      const uint32_t nThreads = nTCs * gapsPerCandidateOfAllLists();
      alpaka::exec<Acc1D>(
          queue,
          cms::alpakatools::make_workdiv<Acc1D>(cms::alpakatools::divide_up_by(nThreads, kThreads), kThreads),
          FitGapMomentsKernel{},
          scratch.inputs,
          nTCs,
          scratch.lists,
          scratch.counters,
          maps,
          gapMoments->data());
    }
    double const* gaps = gapMoments ? gapMoments->data() : nullptr;
    if (fitAllSizesInOneLaunch) {
      if (fitCorrections && stripRules.any())
        fitCandidatesOfAllSizes<true, true>(
            queue, input.hits(), nTCs, scratch, maps, gaps, stripRules.move, maxFitHits);
      else if (fitCorrections)
        fitCandidatesOfAllSizes<true, false>(queue, input.hits(), nTCs, scratch, maps, gaps, false, maxFitHits);
      else
        fitCandidatesOfAllSizes<false, false>(queue, input.hits(), nTCs, scratch, maps, gaps, false, maxFitHits);
    } else {
      // the lists of the sizes above the cap are empty: their launches are skipped
      if (maxFitHits >= 14)
        fitCandidates<14>(queue, input.hits(), nTCs, scratch, fitCorrections, maps, gaps, stripRules);
      if (maxFitHits >= 12)
        fitCandidates<12>(queue, input.hits(), nTCs, scratch, fitCorrections, maps, gaps, stripRules);
      if (maxFitHits >= 10)
        fitCandidates<10>(queue, input.hits(), nTCs, scratch, fitCorrections, maps, gaps, stripRules);
      if (maxFitHits >= 8)
        fitCandidates<8>(queue, input.hits(), nTCs, scratch, fitCorrections, maps, gaps, stripRules);
      fitCandidates<6>(queue, input.hits(), nTCs, scratch, fitCorrections, maps, gaps, stripRules);
      fitCandidates<5>(queue, input.hits(), nTCs, scratch, fitCorrections, maps, gaps, stripRules);
    }
    static_assert(kNumFitSizes == 6 && kMaxFitHits == 14 && kMinFitHits == 5 && kMinFitHitsCap == 6,
                  "one fitCandidates call and one compilation unit per fit size, those not above the smallest cap "
                  "always launched");
    fillSeedStates(queue, input.hits(), candidates, nTCs, seedStates, scratch, fitCorrections);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst::tcSeedState

#endif  // LST_STANDALONE
