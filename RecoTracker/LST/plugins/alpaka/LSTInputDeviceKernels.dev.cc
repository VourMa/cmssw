#include <Eigen/Core>  // before the SoA headers with Eigen columns

#include <algorithm>
#include <cstdint>
#include <optional>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/prefixScan.h"
#include "HeterogeneousCore/AlpakaInterface/interface/warpsize.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/LSTCore/interface/SeedStateSoA.h"

#include "LSTInputDeviceKernels.h"
#include "LSTInputDeviceTrackFit.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lstInputDevice {

  using namespace cms::alpakatools;
  using ::lstInputDevice::fitList;

  namespace {

    // the OT module of the CA whose hit indices contain caIndex (caModuleStart is increasing)
    ALPAKA_FN_ACC inline uint32_t caOTModule(uint32_t const* caModuleStart, uint32_t nModules, uint32_t caIndex) {
      uint32_t low = 0, high = nModules;
      while (high - low > 1) {
        const uint32_t middle = (low + high) / 2;
        if (caModuleStart[middle] <= caIndex)
          low = middle;
        else
          high = middle;
      }
      return low;
    }

    // The hits of one pixel track for prepareTrack, in the pixel-track order (inside out): pixel rechits with the beam
    // spot added, their global covariances from the frames of the pixel modules; or the OT rechits behind the CA's OT
    // hits, their DetIds and global covariances from the OT module table, as the fit of the track candidates computes
    // them.
    template <typename TrackHits>
    struct PixelTrackHits {
      TrackHits trackHits;
      uint32_t firstHit;
      ::reco::TrackingRecHitConstView pixelHits;
      uint32_t const* caModuleStart;
      uint32_t const* caRecHitStart;
      ::lst::OTHitCovarianceInputs otHits;
      ::lst::LSTSeedFitModulesConstView pixelModules;
      Settings const& settings;

      ALPAKA_FN_ACC bool isOT(uint32_t k) const { return trackHits[firstHit + k].id() >= settings.nPixelHits; }

      ALPAKA_FN_ACC TrackHit hit(uint32_t k) const {
        const uint32_t caIndex = trackHits[firstHit + k].id();
        TrackHit result;
        if (caIndex < settings.nPixelHits) {
          auto const hit = pixelHits[caIndex];
          result.fit.x = hit.xGlobal() + settings.beamSpotX;
          result.fit.y = hit.yGlobal() + settings.beamSpotY;
          result.fit.z = hit.zGlobal() + settings.beamSpotZ;
          hitCovariance(pixelModules[hit.detectorIndex()].frame(), hit.xerrLocal(), hit.yerrLocal(), result.fit.cov);
          result.index = caIndex;
          result.detId = ::lst::kPixelModuleId;
          result.clusterSize = 1;
        } else {
          const uint32_t caModule = caOTModule(caModuleStart, settings.nCAOTModules, caIndex);
          const uint32_t row = caRecHitStart[caModule] + (caIndex - caModuleStart[caModule]);
          auto const hit = otHits.otRecHits[row];
          result.fit.x = hit.xGlobal();
          result.fit.y = hit.yGlobal();
          result.fit.z = hit.zGlobal();
          otHits.covariance(row, result.fit.cov);
          result.index = row;
          result.detId = otHits.otModules[hit.moduleIndex()].detId();
          result.clusterSize = hit.clusterSize();
        }
        return result;
      }
    };

    struct PrepareTracksKernel {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::reco::TrackBlocksConstView tracks,
                                    uint32_t nTracks,
                                    int32_t const* edmIndex,
                                    ::reco::TrackingRecHitConstView pixelHits,
                                    uint32_t const* caModuleStart,
                                    uint32_t const* caRecHitStart,
                                    ::reco::Phase2OTRecHitsConstView otRecHits,
                                    Phase2OTModuleParamsSoA::ConstView otModules,
                                    ::lst::LSTSeedFitModulesConstView pixelModules,
                                    Settings settings,
                                    FitInput* inputs,
                                    PixelSegmentCandidate* candidates,
                                    FittedState* states,
                                    FittedState* itStates,
                                    uint32_t* lists,
                                    Counters* counters,
                                    uint32_t maxFitHits) const {
        auto const trackView = tracks.tracks();
        auto const trackHits = tracks.trackHits();
        for (uint32_t track : uniform_elements(acc, nTracks)) {
          PixelSegmentCandidate& candidate = candidates[track];
          const uint32_t firstHit = track == 0 ? 0 : trackView[track - 1].hitOffsets();
          const uint32_t nHits = trackView[track].hitOffsets() - firstHit;
          if (edmIndex[track] < 0 || !isFitted(nHits)) {
            candidate.pixelType = ::lst::PixelType::kInvalid;
            candidate.nHits = 0;
            candidate.nITHits = 0;
            candidate.nSlots = 0;
            setUnfit(states[track], ::lst::kInvalidU32Idx);
            setUnfit(itStates[track], ::lst::kInvalidU32Idx);
            alpaka::atomicAdd(acc, &counters->nNotFitted, 1u, alpaka::hierarchy::Blocks{});
            continue;
          }
          const PixelTrackHits<decltype(trackHits)> hits{trackHits,
                                                         firstHit,
                                                         pixelHits,
                                                         caModuleStart,
                                                         caRecHitStart,
                                                         ::lst::OTHitCovarianceInputs{otRecHits, otModules},
                                                         pixelModules,
                                                         settings};
          const TrackPreparation preparation = prepareTrack(hits,
                                                            nHits,
                                                            settings.maxITHitsToDropOTHits,
                                                            inputs[track],
                                                            candidate,
                                                            states[track],
                                                            itStates[track],
                                                            maxFitHits);
          const uint32_t list = fitList(preparation.nFit);
          lists[list * nTracks + alpaka::atomicAdd(acc, &counters->listSize[list], 1u, alpaka::hierarchy::Blocks{})] =
              track;
          if (preparation.itCandidate)
            alpaka::atomicAdd(acc, &counters->nITCandidates, 1u, alpaka::hierarchy::Blocks{});
          if (preparation.itFit) {
            const uint32_t itList = ::lstInputDevice::kITFitList;
            lists[itList * nTracks +
                  alpaka::atomicAdd(acc, &counters->listSize[itList], 1u, alpaka::hierarchy::Blocks{})] = track;
          } else if (preparation.itCandidate) {
            alpaka::atomicAdd(acc, &counters->nITTooFewHits, 1u, alpaka::hierarchy::Blocks{});
          }
        }
      }
    };

    struct MakePixelSegmentsKernel {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::reco::TrackBlocksConstView tracks,
                                    uint32_t nTracks,
                                    Settings settings,
                                    FittedState const* states,
                                    PixelSegmentCandidate* candidates,
                                    Counters* counters) const {
        auto const trackView = tracks.tracks();
        for (uint32_t track : uniform_elements(acc, nTracks)) {
          FittedState const& state = states[track];
          if (state.status != static_cast<uint8_t>(::lst::SeedStateStatus::kOk))
            continue;
          PixelSegmentCandidate& candidate = candidates[track];
          makePixelSegment(state, trackView, track, settings, candidate);
          if (candidate.pcaStatus == ::lst::PixelSegmentClosestApproach::kNotConverged)
            alpaka::atomicAdd(acc, &counters->nPCANotConverged, 1u, alpaka::hierarchy::Blocks{});
          else if (candidate.pcaStatus == ::lst::PixelSegmentClosestApproach::kNonFinite)
            alpaka::atomicAdd(acc, &counters->nPCANonFinite, 1u, alpaka::hierarchy::Blocks{});
        }
      }
    };

    ALPAKA_FN_ACC inline uint32_t isSeed(FittedState const& state) {
      return state.status == static_cast<uint8_t>(::lst::SeedStateStatus::kOk);
    }
    ALPAKA_FN_ACC inline uint32_t isSegment(PixelSegmentCandidate const& candidate) {
      return candidate.pixelType != ::lst::PixelType::kInvalid;
    }
    ALPAKA_FN_ACC inline uint32_t segmentHits(PixelSegmentCandidate const& candidate) {
      return isSegment(candidate) ? candidate.nSlots : 0;
    }

    // exclusive prefix sums over the tracks, in one block: seeds, pLS and pLS hits
    struct IndexPixelSegmentsKernel {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    FittedState const* states,
                                    PixelSegmentCandidate const* candidates,
                                    uint32_t nTracks,
                                    uint32_t* seedIndex,
                                    uint32_t* segmentIndex,
                                    uint32_t* hitOffset,
                                    Totals* totals) const {
        auto& workspace = alpaka::declareSharedVar<uint32_t[cms::alpakatools::warpSize], __COUNTER__>(acc);
        auto& carry = alpaka::declareSharedVar<uint32_t[3], __COUNTER__>(acc);
        uint32_t* const sums[3] = {seedIndex, segmentIndex, hitOffset};
        for (uint32_t track : independent_group_elements(acc, nTracks)) {
          seedIndex[track] = isSeed(states[track]);
          segmentIndex[track] = isSegment(candidates[track]);
          hitOffset[track] = segmentHits(candidates[track]);
        }
        if (cms::alpakatools::once_per_block(acc))
          carry[0] = carry[1] = carry[2] = 0;
        alpaka::syncBlockThreads(acc);
        // blockPrefixScan scans up to warpSize^2 elements at a time; with one thread per block, all at once
        const uint32_t chunk = requires_single_thread_per_block_v<Acc1D>
                                   ? nTracks
                                   : cms::alpakatools::warpSize * cms::alpakatools::warpSize;
        for (uint32_t first = 0; first < nTracks; first += chunk) {
          const uint32_t size = nTracks - first < chunk ? nTracks - first : chunk;
          for (int sum = 0; sum < 3; ++sum) {
            blockPrefixScan(acc, sums[sum] + first, static_cast<int32_t>(size), workspace);
            alpaka::syncBlockThreads(acc);
            for (uint32_t track : independent_group_elements(acc, size))
              sums[sum][first + track] += carry[sum];
            alpaka::syncBlockThreads(acc);
            if (cms::alpakatools::once_per_block(acc))
              carry[sum] = sums[sum][first + size - 1];
            alpaka::syncBlockThreads(acc);
          }
        }
        for (uint32_t track : independent_group_elements(acc, nTracks)) {
          seedIndex[track] -= isSeed(states[track]);
          segmentIndex[track] -= isSegment(candidates[track]);
          hitOffset[track] -= segmentHits(candidates[track]);
        }
        if (cms::alpakatools::once_per_block(acc))
          *totals = Totals{carry[0], carry[1], carry[2]};
      }
    };

    // the OT rows of the LST input: positions and cluster size from the OT rechits, the DetId from the OT module table,
    // row r from OT rechit r, so that a consumer can find in the OT rechits and the module table what these rows do
    // not carry (the local errors and the module frame)
    struct FillOTHitsKernel {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::lst::LSTInputView input,
                                    ::reco::Phase2OTRecHitsConstView otRecHits,
                                    Phase2OTModuleParamsSoA::ConstView otModules,
                                    uint32_t nOTHits,
                                    float bField) const {
        auto hits = input.hits();
        if (once_per_grid(acc)) {
          hits.nHitsOT() = nOTHits;
          hits.B() = bField;
        }
        for (uint32_t row : uniform_elements(acc, nOTHits)) {
          hits[row].xs() = otRecHits[row].xGlobal();
          hits[row].ys() = otRecHits[row].yGlobal();
          hits[row].zs() = otRecHits[row].zGlobal();
          hits[row].detid() = otModules[otRecHits[row].moduleIndex()].detId();
          hits[row].clustsize() = otRecHits[row].clusterSize();
        }
      }
    };

    // the pLS and their hits; the pLS-hit rows of the hits block carry packed kinematics,
    // and the hitsIT rows the slot hits with the values computed as for the fit.
    struct FillPixelSegmentsKernel {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::lst::LSTInputView input,
                                    uint32_t nOTHits,
                                    PixelSegmentCandidate const* candidates,
                                    uint32_t nTracks,
                                    uint32_t const* seedIndex,
                                    uint32_t const* segmentIndex,
                                    uint32_t const* hitOffset) const {
        auto hits = input.hits();
        auto hitsIT = input.hitsIT();
        auto segments = input.pixelSeeds();
        for (uint32_t track : uniform_elements(acc, nTracks)) {
          PixelSegmentCandidate const& candidate = candidates[track];
          if (candidate.pixelType == ::lst::PixelType::kInvalid)
            continue;
          const uint32_t firstHit = nOTHits + hitOffset[track];
          for (uint32_t slot = 0; slot < candidate.nSlots; ++slot) {
            float x, y, z;
            ::lst::pixelSegmentHitColumns(candidate.kinematics, slot, x, y, z);
            auto hit = hits[firstHit + slot];
            hit.xs() = x;
            hit.ys() = y;
            hit.zs() = z;
            hit.detid() = candidate.slotDetId[slot];
            hit.clustsize() = candidate.slotClusterSize[slot];
            const uint32_t itRow = hitOffset[track] + slot;
            ::lstInputDevice::FitHit const& fitHit = candidate.slotHits[slot];
            hitsIT[itRow].idxs() = candidate.slotHitIndex[slot];
            hitsIT[itRow].xs() = fitHit.x;
            hitsIT[itRow].ys() = fitHit.y;
            hitsIT[itRow].zs() = fitHit.z;
            for (int k = 0; k < 6; ++k)
              hitsIT.cov()[itRow][k] = fitHit.cov[k];
          }
          auto segment = segments[segmentIndex[track]];
          segment.firstHit() = firstHit;
          segment.nHits() = candidate.nHits;
          segment.hitDetBits() = candidate.hitDetBits;
          segment.deltaPhi() = candidate.deltaPhi;
          segment.seedIdx() = seedIndex[track];
          segment.charge() = candidate.charge;
          segment.superbin() = candidate.superbin;
          segment.pixelType() = static_cast<::lst::PixelType>(candidate.pixelType);
          segment.isQuad() = candidate.nHits > 3;
          segment.ptIn() = candidate.ptIn;
          segment.ptErr() = candidate.ptErr;
          segment.px() = candidate.px;
          segment.py() = candidate.py;
          segment.pz() = candidate.pz;
          segment.etaErr() = candidate.etaErr;
          segment.eta() = candidate.eta;
          segment.phi() = candidate.phi;
        }
      }
    };

    template <typename SeedStateView>
    ALPAKA_FN_ACC inline void fillSeedState(SeedStateView view,
                                            uint32_t row,
                                            FittedState const& state,
                                            uint32_t pixelSeedIndex) {
      auto const& fitted = state.row;
      auto out = view[row];
      out.type() = ::lst::LSTObjType::pLS;
      out.status() = state.status;
      out.x() = fitted.x;
      out.y() = fitted.y;
      out.z() = fitted.z;
      out.phi() = fitted.phi;
      out.cotTheta() = fitted.cotTheta;
      out.kappa() = fitted.kappa;
      for (int k = 0; k < 6; ++k)
        view.covCircle()[row][k] = fitted.covCircle[k];
      for (int k = 0; k < 3; ++k)
        view.covLine()[row][k] = fitted.covLine[k];
      for (int k = 0; k < 6; ++k)
        view.covCircleLine()[row][k] = state.covCircleLine[k];
      out.charge() = fitted.charge;
      out.nFit() = state.nFit;
      out.refFallback() = state.refFallback;
      out.pixelSeedIndex() = pixelSeedIndex;
      out.stateHit() = state.stateHit;
    }

    struct FillSeedStatesKernel {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::lst::PixelSeedStatesView seedStates,
                                    float bField,
                                    FittedState const* states,
                                    FittedState const* itStates,
                                    PixelSegmentCandidate const* candidates,
                                    uint32_t nTracks,
                                    uint32_t const* seedIndex,
                                    Counters const* counters,
                                    bool fitCorrections) const {
        auto state = seedStates.state();
        auto itState = seedStates.itState();
        auto extra = seedStates.extra();
        if (once_per_grid(acc)) {
          state.B() = bField;
          itState.B() = bField;
          state.fitCorrections() = fitCorrections ? 1 : 0;
          itState.fitCorrections() = fitCorrections ? 1 : 0;
          extra.nTracks() = nTracks;
          extra.nNotFitted() = counters->nNotFitted;
          extra.nNonFinite() = counters->nNonFinite;
          extra.nChargeMismatch() = counters->nChargeMismatch;
          extra.nNonPositiveVariance() = counters->nNonPositiveVariance;
          extra.nITCandidates() = counters->nITCandidates;
          extra.nITTooFewHits() = counters->nITTooFewHits;
          extra.nITNonFinite() = counters->nITNonFinite;
          extra.nITChargeMismatch() = counters->nITChargeMismatch;
          extra.nITNonPositiveVariance() = counters->nITNonPositiveVariance;
          extra.nPCANotConverged() = counters->nPCANotConverged;
          extra.nPCANonFinite() = counters->nPCANonFinite;
        }
        for (uint32_t track : uniform_elements(acc, nTracks)) {
          if (!isSeed(states[track]))
            continue;
          const uint32_t row = seedIndex[track];
          fillSeedState(state, row, states[track], row);
          fillSeedState(itState, row, itStates[track], row);
          extra[row].nITHits() = candidates[track].nITHits;
        }
      }
    };

    // The number of hits of the fits of list `list`: kITFitHits for the inner-tracker-only fits, then the fit sizes.
    ALPAKA_FN_HOST_ACC constexpr uint32_t fitHitsOfList(uint32_t list) {
      return list == ::lstInputDevice::kITFitList ? ::lstInputDevice::kITFitHits
                                                  : ::lstInputDevice::kMinFitHits + 2 * (list - 1);
    }

    // the gaps between consecutive fit hits of the fits of every list, per track
    constexpr uint32_t gapsPerTrackOfAllLists() {
      uint32_t gaps = 0;
      for (uint32_t list = 0; list < ::lstInputDevice::kNumFitLists; ++list)
        gaps += fitHitsOfList(list) - 1;
      return gaps;
    }
    static_assert(fitHitsOfList(::lstInputDevice::kNumFitLists - 1) == ::lstInputDevice::kMaxFitHits);

    // One thread per gap between consecutive fit hits of every fit with the corrections, for the precomputed material
    // walk (brokenline::kOuterPrecomputedWalk): the moments of the gap's chord into gapMoments, at the slots of its
    // track (kGapMomentsPerTrack doubles per track; the full fit's gaps first, then the inner-tracker-only fit's). The
    // threads run over the lists in order, nTracks * (nFit - 1) threads per list of fits of nFit hits; the list sizes
    // are known on the device only, so the threads beyond the size of their list return at once. Each thread walks one
    // chord, so many more threads read the material map at once than the fit kernels, one thread per track, have.
    struct FitGapMomentsKernel {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    FitInput const* inputs,
                                    uint32_t nTracks,
                                    uint32_t const* lists,
                                    Counters const* counters,
                                    ::lst::FitCorrectionMaps maps,
                                    double* gapMoments) const {
        constexpr uint32_t kGapsPerTrack = gapsPerTrackOfAllLists();
        for (uint32_t i : uniform_elements(acc, nTracks * kGapsPerTrack)) {
          uint32_t list = 0, gaps = fitHitsOfList(0) - 1, index = i;
          while (index >= nTracks * gaps) {
            index -= nTracks * gaps;
            ++list;
            gaps = fitHitsOfList(list) - 1;
          }
          const uint32_t entry = index / gaps, gap = index % gaps;
          if (entry >= counters->listSize[list])
            continue;
          const uint32_t track = lists[list * nTracks + entry];
          const bool itOnly = list == ::lstInputDevice::kITFitList;
          double* out = gapMoments + track * kGapMomentsPerTrack + (itOnly ? kITGapMomentsOffset : 0) +
                        gap * ::ALPAKA_ACCELERATOR_NAMESPACE::brokenline::kGapMomentsDoubles;
          ::ALPAKA_ACCELERATOR_NAMESPACE::lst::fitGapMoments(
              acc, itOnly ? inputs[track].itHits : inputs[track].hits, gap, maps, out);
        }
      }
    };

  }  // namespace

  void prepareTracks(Queue& queue,
                     ::reco::TrackBlocksConstView tracks,
                     uint32_t nTracks,
                     int32_t const* edmIndex,
                     ::reco::TrackingRecHitConstView pixelHits,
                     uint32_t const* caModuleStart,
                     uint32_t const* caRecHitStart,
                     ::reco::Phase2OTRecHitsConstView otRecHits,
                     Phase2OTModuleParamsSoA::ConstView otModules,
                     ::lst::LSTSeedFitModulesConstView pixelModules,
                     Settings const& settings,
                     FitInput* inputs,
                     PixelSegmentCandidate* candidates,
                     FittedState* states,
                     FittedState* itStates,
                     uint32_t* lists,
                     Counters* counters,
                     uint32_t maxFitHits) {
    if (nTracks == 0)
      return;
    constexpr uint32_t kThreads = 64;
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(divide_up_by(nTracks, kThreads), kThreads),
                        PrepareTracksKernel{},
                        tracks,
                        nTracks,
                        edmIndex,
                        pixelHits,
                        caModuleStart,
                        caRecHitStart,
                        otRecHits,
                        otModules,
                        pixelModules,
                        settings,
                        inputs,
                        candidates,
                        states,
                        itStates,
                        lists,
                        counters,
                        maxFitHits);
  }

  void fitAllTracks(Queue& queue,
                    uint32_t nTracks,
                    FitInput const* inputs,
                    float bField,
                    uint32_t const* lists,
                    Counters* counters,
                    FittedState* states,
                    FittedState* itStates,
                    bool fitCorrections,
                    ::lst::FitCorrectionMaps const& maps,
                    bool fitAllSizesInOneLaunch,
                    uint32_t maxFitHits) {
    // The precomputed material walk: the moments of every gap of every fit, in a buffer of the event that is freed in
    // queue order after the fits that read it. One thread per gap. The gap kernel is compiled with either setting of
    // brokenline::kOuterPrecomputedWalk and launched only with true.
    std::optional<device_buffer<Device, double[]>> gapMoments;
    if (::ALPAKA_ACCELERATOR_NAMESPACE::brokenline::kOuterPrecomputedWalk && fitCorrections && nTracks > 0) {
      gapMoments.emplace(make_device_buffer<double[]>(queue, nTracks * kGapMomentsPerTrack));
      constexpr uint32_t kThreads = 256;
      const uint32_t nThreads = nTracks * gapsPerTrackOfAllLists();
      alpaka::exec<Acc1D>(queue,
                          make_workdiv<Acc1D>(divide_up_by(nThreads, kThreads), kThreads),
                          FitGapMomentsKernel{},
                          inputs,
                          nTracks,
                          lists,
                          counters,
                          maps,
                          gapMoments->data());
    }
    double const* gaps = gapMoments ? gapMoments->data() : nullptr;
    if (fitAllSizesInOneLaunch) {
      if (fitCorrections)
        fitTracksOfAllSizes<true>(
            queue, nTracks, inputs, bField, lists, counters, states, itStates, maps, gaps, maxFitHits);
      else
        fitTracksOfAllSizes<false>(
            queue, nTracks, inputs, bField, lists, counters, states, itStates, maps, gaps, maxFitHits);
      return;
    }
    fitInnerTrackerTracks(queue, nTracks, inputs, bField, lists, counters, itStates, fitCorrections, maps, gaps);
    fitTracks<4>(queue, nTracks, inputs, bField, lists, counters, states, fitCorrections, maps, gaps);
    fitTracks<6>(queue, nTracks, inputs, bField, lists, counters, states, fitCorrections, maps, gaps);
    // the lists of the sizes above the cap are empty: their launches are skipped
    if (maxFitHits >= 8)
      fitTracks<8>(queue, nTracks, inputs, bField, lists, counters, states, fitCorrections, maps, gaps);
    if (maxFitHits >= 10)
      fitTracks<10>(queue, nTracks, inputs, bField, lists, counters, states, fitCorrections, maps, gaps);
    if (maxFitHits >= 12)
      fitTracks<12>(queue, nTracks, inputs, bField, lists, counters, states, fitCorrections, maps, gaps);
    if (maxFitHits >= 14)
      fitTracks<14>(queue, nTracks, inputs, bField, lists, counters, states, fitCorrections, maps, gaps);
    static_assert(::lstInputDevice::kNumFitSizes == 6 && ::lstInputDevice::kMinFitHits == 4 &&
                      ::lstInputDevice::kMaxFitHits == 14 && ::lstInputDevice::kMinFitHitsCap == 6,
                  "one fitTracks call and one compilation unit per fit size, those not above the smallest cap always "
                  "launched");
  }

  void makePixelSegments(Queue& queue,
                         ::reco::TrackBlocksConstView tracks,
                         uint32_t nTracks,
                         Settings const& settings,
                         FittedState const* states,
                         PixelSegmentCandidate* candidates,
                         Counters* counters) {
    if (nTracks == 0)
      return;
    // one track per thread
    constexpr uint32_t kThreads = 64;
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(divide_up_by(nTracks, kThreads), kThreads),
                        MakePixelSegmentsKernel{},
                        tracks,
                        nTracks,
                        settings,
                        states,
                        candidates,
                        counters);
  }

  void indexPixelSegments(Queue& queue,
                          FittedState const* states,
                          PixelSegmentCandidate const* candidates,
                          uint32_t nTracks,
                          uint32_t* seedIndex,
                          uint32_t* segmentIndex,
                          uint32_t* hitOffset,
                          Totals* totals) {
    const uint32_t threads = requires_single_thread_per_block_v<Acc1D> ? 1 : 1024;
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(1, threads),
                        IndexPixelSegmentsKernel{},
                        states,
                        candidates,
                        nTracks,
                        seedIndex,
                        segmentIndex,
                        hitOffset,
                        totals);
  }

  void fillLSTInput(Queue& queue,
                    ::lst::LSTInputView input,
                    ::reco::Phase2OTRecHitsConstView otRecHits,
                    Phase2OTModuleParamsSoA::ConstView otModules,
                    uint32_t nOTHits,
                    float bField,
                    PixelSegmentCandidate const* candidates,
                    uint32_t nTracks,
                    uint32_t const* seedIndex,
                    uint32_t const* segmentIndex,
                    uint32_t const* hitOffset) {
    constexpr uint32_t kThreads = 256;
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(std::max(1u, divide_up_by(nOTHits, kThreads)), kThreads),
                        FillOTHitsKernel{},
                        input,
                        otRecHits,
                        otModules,
                        nOTHits,
                        bField);
    if (nTracks > 0)
      alpaka::exec<Acc1D>(queue,
                          make_workdiv<Acc1D>(divide_up_by(nTracks, kThreads), kThreads),
                          FillPixelSegmentsKernel{},
                          input,
                          nOTHits,
                          candidates,
                          nTracks,
                          seedIndex,
                          segmentIndex,
                          hitOffset);
  }

  void fillSeedStates(Queue& queue,
                      ::lst::PixelSeedStatesView seedStates,
                      float bField,
                      FittedState const* states,
                      FittedState const* itStates,
                      PixelSegmentCandidate const* candidates,
                      uint32_t nTracks,
                      uint32_t const* seedIndex,
                      Counters const* counters,
                      bool fitCorrections) {
    constexpr uint32_t kThreads = 256;
    // at least one block, for the per-event scalars
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(std::max(1u, divide_up_by(nTracks, kThreads)), kThreads),
                        FillSeedStatesKernel{},
                        seedStates,
                        bField,
                        states,
                        itStates,
                        candidates,
                        nTracks,
                        seedIndex,
                        counters,
                        fitCorrections);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lstInputDevice
