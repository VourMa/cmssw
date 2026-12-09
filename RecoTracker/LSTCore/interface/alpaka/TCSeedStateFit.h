#ifndef RecoTracker_LSTCore_interface_alpaka_TCSeedStateFit_h
#define RecoTracker_LSTCore_interface_alpaka_TCSeedStateFit_h

// The Broken Line Fit seed state of every LST track candidate, on the device, after the track candidates are built.
// Compiled only in CMSSW: the fit uses Eigen, which the standalone build of LSTCore does not use, and the standalone
// does not run it.
#ifndef LST_STANDALONE

#include <cstdint>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/LSTCore/interface/LSTInputSoA.h"
#include "RecoTracker/LSTCore/interface/OTHitCovariance.h"
#include "RecoTracker/LSTCore/interface/SeedStateFitTypes.h"
#include "RecoTracker/LSTCore/interface/SeedStateSoA.h"
#include "RecoTracker/LSTCore/interface/TrackCandidatesSoA.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst::tcSeedState {

  // The numbers of hits the fit uses, one fit kernel each: 14, 12, 10, 8, 6 and 5. A track candidate whose hit
  // selection keeps nSelected hits is fitted with all of them when nSelected is one of these numbers, with one hit
  // less when nSelected - 1 is, and with kMaxFitHits hits taken by a stride above kMaxFitHits + 1; below kMinFitHits
  // it is not fitted. The even sizes are the hit counts of the candidates whose two hits per layer all survive (T4,
  // T5, pT3, pT5); dropping one hit of an odd count keeps the number of fit kernels small, and the size 5 lets a
  // candidate left with 5 hits be fitted.
  constexpr uint32_t kNumFitSizes = 6;
  constexpr uint32_t kMaxFitHits = 14;
  constexpr uint32_t kMinFitHits = 5;

  // the number of hits of the fit of nSelected selected hits: the largest fit size not above nSelected, 0 below the
  // smallest one
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE constexpr uint32_t fitSize(uint32_t nSelected) {
    if (nSelected >= 14)
      return 14;
    if (nSelected >= 12)
      return 12;
    if (nSelected >= 10)
      return 10;
    if (nSelected >= 8)
      return 8;
    if (nSelected >= 6)
      return 6;
    if (nSelected >= 5)
      return 5;
    return 0;
  }

  // the list of the fits of nFit hits, one per fit size: 0 for 14 hits, then 12, 10, 8, 6, and 5 for 5 hits
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE constexpr uint32_t fitList(uint32_t nFit) {
    return nFit == kMinFitHits ? kNumFitSizes - 1 : (kMaxFitHits - nFit) / 2;
  }

  static_assert(fitSize(kMaxFitHits) == kMaxFitHits && fitSize(kMinFitHits) == kMinFitHits &&
                fitSize(kMinFitHits - 1) == 0);

  // The fits of at most maxFitHits hits: maxFitHits lowers the largest fit size, so that a track candidate with more
  // selected hits is fitted with maxFitHits of them, taken by the rules above with maxFitHits in place of kMaxFitHits,
  // and the fit sizes above it have no fits (their launches are skipped); a candidate with at most maxFitHits hits is
  // fitted as without the cap. The caps are the even fit sizes from kMinFitHitsCap, which the pixel-track fit of the
  // LST input has too, so that one value caps both fits; kMaxFitHits is no cap.
  constexpr uint32_t kMinFitHitsCap = 6;
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE constexpr bool isFitHitsCap(uint32_t maxFitHits) {
    return maxFitHits >= kMinFitHitsCap && maxFitHits <= kMaxFitHits && maxFitHits % 2 == 0 &&
           fitSize(maxFitHits) == maxFitHits;
  }

  // the number of hits of the fit of nSelected selected hits with the cap maxFitHits (isFitHitsCap)
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE constexpr uint32_t fitSize(uint32_t nSelected, uint32_t maxFitHits) {
    return fitSize(nSelected < maxFitHits ? nSelected : maxFitHits);
  }

  static_assert(isFitHitsCap(kMaxFitHits) && isFitHitsCap(kMinFitHitsCap) && !isFitHitsCap(kMinFitHitsCap - 1) &&
                !isFitHitsCap(kMinFitHits) && !isFitHitsCap(kMaxFitHits + 2));
  static_assert(fitSize(15, 10) == 10 && fitSize(11, 10) == 10 && fitSize(10, 10) == 10 && fitSize(9, 10) == 8 &&
                fitSize(20, kMaxFitHits) == fitSize(20) && fitSize(4, 6) == 0);
  static_assert(fitList(14) == 0 && fitList(12) == 1 && fitList(10) == 2 && fitList(8) == 3 && fitList(6) == 4 &&
                fitList(5) == kNumFitSizes - 1);

  // The hits of the fit of one track candidate, inside out.
  struct FitInput {
    ::lst::FitHit hits[kMaxFitHits];
  };

  // The sizes of the fit lists and the per-event counters of the product, filled with atomics.
  struct Counters {
    uint32_t listSize[kNumFitSizes];
    uint32_t nNotFittedPLS, nTooFewHits, nNonFinite, nChargeMismatch, nNonPositiveVariance;
  };

  // The outer-tracker strip rules of the fit with the corrections, as in the Broken Line fit of the vector-hit CA
  // (cms-sw#52511):
  //   move      every OT hit whose strip has a transverse direction is moved along its strip to the crossing that the
  //             line fitted before the circle predicts, with the variance of that prediction along the strip, where it
  //             is smaller than the strip's: the circle then sees the track's crossing instead of the strip centre;
  //   partners  each double-sided OT module is one fitted node, the hit on its other sensor entering the circle fit as
  //             a measurement of its precise coordinate only (combineSensors in collectHits), so that the coarse
  //             coordinate the two sensors share is counted once.
  // Both off: the fit without the rules.
  struct StripRuleOptions {
    bool move = false;
    bool partners = false;
    ALPAKA_FN_HOST_ACC constexpr bool any() const { return move || partners; }
  };

  // the strip-rule records of the fit of one track candidate (::lst::StripRuleRecords)
  using StripRuleRecords = ::lst::StripRuleRecords<kMaxFitHits>;

  // The device buffers the fit works in, allocated by the caller for nTCs track candidates: inputs and states hold
  // nTCs entries, lists kNumFitSizes lists of nTCs entries, counters one entry; stripRules nTCs entries when a strip
  // rule is on (StripRuleOptions::any()), null otherwise.
  struct Scratch {
    FitInput* inputs;
    ::lst::FittedState* states;
    uint32_t* lists;
    Counters* counters;
    StripRuleRecords* stripRules = nullptr;
  };

  // The seed states of the first nTCs track candidates of `candidates` into `seedStates` (nTCs rows),
  // with the hits of `input` and the covariances of its OT hits computed from `otHits`; with the fit corrections and
  // the maps of `maps` if fitCorrections. With the fit corrections and the precomputed material walk
  // (brokenline::kOuterPrecomputedWalk), a kernel walks the material between consecutive fit hits of every fit first,
  // one thread per gap, into a buffer of the event that the fits read. fitBothHitsOfOTModules: fit both hits of every
  // double-sided OT module of a candidate, or only the inner one except in the outermost OT module (collectHits).
  // stripRules: the strip rules (StripRuleOptions), only with fitCorrections and, for partners, with
  // fitBothHitsOfOTModules; scratch.stripRules must then hold nTCs records.
  // fitAllSizesInOneLaunch: the fits of all sizes in one kernel launch (fitCandidatesOfAllSizes) instead of one launch
  // per size (fitCandidates), with the same states and counters. maxFitHits: the cap of the fit size (isFitHitsCap;
  // kMaxFitHits: none); the sizes above it are not launched, or get no blocks in the launch of all sizes.
  // preferMacroPixelHits: a candidate with more selected hits than its fit size keeps the macro-pixel hits of its PS
  // modules and drops their strip hits first, after the inner hit of an outermost 2S module (chooseFitHits); only
  // with fitBothHitsOfOTModules and without stripRules.partners.
  void fitSeedStates(Queue& queue,
                     ::lst::LSTInputConstView input,
                     ::lst::OTHitCovarianceInputs const& otHits,
                     ::lst::TrackCandidatesBaseConst candidates,
                     uint32_t nTCs,
                     ::lst::TCSeedStatesView seedStates,
                     Scratch const& scratch,
                     bool fitCorrections = false,
                     ::lst::FitCorrectionMaps const& maps = {},
                     bool fitBothHitsOfOTModules = true,
                     StripRuleOptions const& stripRules = {},
                     bool fitAllSizesInOneLaunch = false,
                     uint32_t maxFitHits = kMaxFitHits,
                     bool preferMacroPixelHits = false);

  // The steps of fitSeedStates.
  // Per track candidate: the hit selection, the hits of its fit and its entry in the list of its fit size, or for a
  // candidate that is not fitted an unfit state and its counter. The counters must be zero. With a strip rule on, also
  // the strip-rule records of the fit hits into scratch.stripRules, and with stripRules.partners the selection with one
  // node per double-sided OT module and its partner. The fit sizes capped at maxFitHits (isFitHitsCap), the hits of a
  // candidate above its fit size chosen with preferMacroPixelHits as in fitSeedStates.
  void prepareFits(Queue& queue,
                   ::lst::LSTInputConstView input,
                   ::lst::OTHitCovarianceInputs const& otHits,
                   ::lst::TrackCandidatesBaseConst candidates,
                   uint32_t nTCs,
                   Scratch const& scratch,
                   bool fitBothHitsOfOTModules,
                   StripRuleOptions const& stripRules = {},
                   uint32_t maxFitHits = kMaxFitHits,
                   bool preferMacroPixelHits = false);

  // The Broken Line Fit of the track candidates in the list of N hits, with the counters of its rejections; with the
  // fit corrections and the maps of `maps` if fitCorrections (the fit kernel of each setting is chosen at run time).
  // One instantiation per compilation unit. gapMoments, read only with the fit corrections and the precomputed
  // material walk (brokenline::kOuterPrecomputedWalk): the moments of the gaps between the fit hits of every track
  // candidate, kGapMomentsOfFit<kMaxFitHits> doubles per candidate (fitSeedStates); nullptr
  // otherwise. With fitCorrections and a strip rule on, the fit kernel with the strip rules, which reads the records of
  // scratch.stripRules (one more kernel instantiation per fit size).
  template <uint32_t N>
  void fitCandidates(Queue& queue,
                     ::lst::HitsBaseConst hits,
                     uint32_t nTCs,
                     Scratch const& scratch,
                     bool fitCorrections,
                     ::lst::FitCorrectionMaps const& maps,
                     double const* gapMoments,
                     StripRuleOptions const& stripRules);

  // The fits of every list, all sizes in one kernel launch: each block of the kernel does the work of one block of the
  // launch of fitCandidates<N> of its size, so that the states and counters are those of the per-size launches, while
  // the fits of the different sizes run at the same time instead of one launch after the other (each per-size launch
  // fills a small part of a GPU, and their latencies add). kCorrections: with the fit corrections and the maps of
  // `maps`, and gapMoments as fitCandidates; kStripRules (only with kCorrections): with the strip rules, the records of
  // scratch.stripRules and moveHits (StripRuleOptions::move). The sizes above maxFitHits get no blocks. One
  // instantiation per compilation unit.
  template <bool kCorrections, bool kStripRules>
  void fitCandidatesOfAllSizes(Queue& queue,
                               ::lst::HitsBaseConst hits,
                               uint32_t nTCs,
                               Scratch const& scratch,
                               ::lst::FitCorrectionMaps const& maps,
                               double const* gapMoments,
                               bool moveHits,
                               uint32_t maxFitHits);

  // The rows and the per-event scalars of the product; the scalar fitCorrections is 1 when the fits ran with the fit
  // corrections.
  void fillSeedStates(Queue& queue,
                      ::lst::HitsBaseConst hits,
                      ::lst::TrackCandidatesBaseConst candidates,
                      uint32_t nTCs,
                      ::lst::TCSeedStatesView seedStates,
                      Scratch const& scratch,
                      bool fitCorrections);

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst::tcSeedState

#endif  // LST_STANDALONE

#endif
