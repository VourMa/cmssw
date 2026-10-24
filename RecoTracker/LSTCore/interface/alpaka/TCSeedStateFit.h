#ifndef RecoTracker_LSTCore_interface_alpaka_TCSeedStateFit_h
#define RecoTracker_LSTCore_interface_alpaka_TCSeedStateFit_h

// The Broken Line Fit seed state of every LST track candidate, on the device, after the track candidates are built.
// Compiled only in CMSSW: the fit uses Eigen, which the standalone build of LSTCore does not use, and the standalone
// does not run it.
#ifndef LST_STANDALONE

#include <array>
#include <cstdint>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/LSTCore/interface/LSTInputSoA.h"
#include "RecoTracker/LSTCore/interface/SeedStateFitTypes.h"
#include "RecoTracker/LSTCore/interface/SeedStateSoA.h"
#include "RecoTracker/LSTCore/interface/TrackCandidatesSoA.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst::tcSeedState {

  // The numbers of hits the fit can use, kMinFitHits to kMaxFitHits, one fit kernel each. The configuration allows a
  // set of them (fit sizes, one bit per size: lst::fitSizeBit), and only the kernels of the allowed sizes run. A track
  // candidate whose hit selection keeps nSelected hits is fitted with the largest allowed size not above nSelected
  // (fitSize): with all of them when nSelected is allowed, without its surplus hits when nSelected is between two
  // allowed sizes or one above the largest, and with the largest allowed size taken by a stride further above; below
  // the smallest allowed size it is not fitted. The default sizes, 14, 12, 10, 8, 6 and 5: the even sizes are the hit
  // counts of the candidates whose two hits per layer all survive (T4, T5, pT3, pT5); dropping one hit of an odd
  // count keeps the number of fit kernels small, and the size 5 lets a candidate left with 5 hits be fitted.
  constexpr uint32_t kMinFitHits = 5;
  constexpr uint32_t kMaxFitHits = 14;
  constexpr uint32_t kNumFitSizes = kMaxFitHits - kMinFitHits + 1;
  constexpr std::array<uint32_t, 6> kDefaultFitSizes = {5, 6, 8, 10, 12, 14};
  constexpr uint32_t kDefaultFitSizeBits = ::lst::fitSizeBits(kDefaultFitSizes);

  // the number of hits of the fit of nSelected selected hits with the allowed sizes fitSizes: the largest allowed size
  // not above nSelected, 0 below the smallest one
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE constexpr uint32_t fitSize(uint32_t nSelected, uint32_t fitSizes) {
    return ::lst::largestFitSize(fitSizes, nSelected < kMaxFitHits ? nSelected : kMaxFitHits);
  }

  // One list of track candidates per allowed size, the largest size first: the list of the fits of nFit hits, and
  // the number of lists
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE constexpr uint32_t numFitLists(uint32_t fitSizes) {
    return ::lst::fitSizesBelow(fitSizes, kMaxFitHits + 1);
  }
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE constexpr uint32_t fitList(uint32_t nFit, uint32_t fitSizes) {
    return numFitLists(fitSizes) - 1 - ::lst::fitSizesBelow(fitSizes, nFit);
  }

  static_assert(fitSize(kMaxFitHits + 1, kDefaultFitSizeBits) == kMaxFitHits &&
                fitSize(kMinFitHits, kDefaultFitSizeBits) == kMinFitHits &&
                fitSize(kMinFitHits - 1, kDefaultFitSizeBits) == 0 && fitSize(13, kDefaultFitSizeBits) == 12);
  static_assert(numFitLists(kDefaultFitSizeBits) == 6 && fitList(14, kDefaultFitSizeBits) == 0 &&
                fitList(12, kDefaultFitSizeBits) == 1 && fitList(5, kDefaultFitSizeBits) == 5);

  // The hits of the fit of one track candidate, inside out.
  struct FitInput {
    ::lst::FitHit hits[kMaxFitHits];
  };

  // The sizes of the fit lists (numFitLists of them) and the per-event counters of the product, filled with atomics.
  struct Counters {
    uint32_t listSize[kNumFitSizes];
    uint32_t nNotFittedPLS, nTooFewHits, nNonFinite, nChargeMismatch, nNonPositiveVariance;
  };

  // The device buffers the fit works in, allocated by the caller for nTCs track candidates and the allowed sizes
  // fitSizes: inputs and states hold nTCs entries, lists numFitLists(fitSizes) lists of nTCs entries, counters one
  // entry.
  struct Scratch {
    FitInput* inputs;
    ::lst::FittedState* states;
    uint32_t* lists;
    Counters* counters;
  };

  // The seed states of the first nTCs track candidates of `candidates` into `seedStates` (nTCs rows),
  // with the hits of `input` and the allowed fit sizes fitSizes.
  void fitSeedStates(Queue& queue,
                     ::lst::LSTInputConstView input,
                     ::lst::TrackCandidatesBaseConst candidates,
                     uint32_t nTCs,
                     ::lst::TCSeedStatesView seedStates,
                     Scratch const& scratch,
                     uint32_t fitSizes);

  // The steps of fitSeedStates.
  // Per track candidate: the hit selection, the hits of its fit and its entry in the list of its fit size, or for a
  // candidate that is not fitted an unfit state and its counter. The counters must be zero.
  void prepareFits(Queue& queue,
                   ::lst::LSTInputConstView input,
                   ::lst::TrackCandidatesBaseConst candidates,
                   uint32_t nTCs,
                   Scratch const& scratch,
                   uint32_t fitSizes);

  // The Broken Line Fit of the track candidates in list `list`, the list of N hits, with the counters of its
  // rejections. One instantiation per compilation unit.
  template <uint32_t N>
  void fitCandidates(Queue& queue, ::lst::HitsBaseConst hits, uint32_t nTCs, uint32_t list, Scratch const& scratch);

  // The rows and the per-event scalars of the product.
  void fillSeedStates(Queue& queue,
                      ::lst::HitsBaseConst hits,
                      ::lst::TrackCandidatesBaseConst candidates,
                      uint32_t nTCs,
                      ::lst::TCSeedStatesView seedStates,
                      Scratch const& scratch);

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst::tcSeedState

#endif  // LST_STANDALONE

#endif
