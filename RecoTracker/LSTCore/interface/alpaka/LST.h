#ifndef RecoTracker_LSTCore_interface_alpaka_LST_h
#define RecoTracker_LSTCore_interface_alpaka_LST_h

#include "RecoTracker/LSTCore/interface/alpaka/Common.h"
#include "RecoTracker/LSTCore/interface/LSTESData.h"
#include "RecoTracker/LSTCore/interface/alpaka/LSTInputDeviceCollection.h"
#include "RecoTracker/LSTCore/interface/alpaka/TrackCandidatesDeviceCollection.h"
#ifndef LST_STANDALONE
#include "RecoTracker/LSTCore/interface/alpaka/TCSeedStatesDeviceCollection.h"
#endif

#include <cstdlib>
#include <numeric>
#include <alpaka/alpaka.hpp>

namespace lst {
  struct OTHitCovarianceInputs;
  struct FitCorrectionMaps;
}  // namespace lst

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {
  class LSTEvent;

  class LST {
  public:
    LST() = default;

    // tcSeedStateOTHits: if not null, also compute the Broken Line Fit seed state of every track candidate, with the
    // covariances of the OT hits computed from these OT rechits and the local variances and frames of their modules
    // (ignored in the standalone build, which does not compute the seed states). The OT rechits must be those the LST
    // input was built from: OT row r of the input is rechit r. It requires an LST input filled on the device: the fit
    // reads the field scalar B and the hitsIT positions and covariances, which lst::prepareInput leaves unfilled.
    // fitCorrectionMaps: if not null, the seed states are fitted with the fit corrections (material and field maps,
    // energy loss) and these maps; the device maps and the field to which the field map is normalized. Null: the
    // fit without the corrections.
    // tcSeedStateFitBothHitsOfOTModules: the seed-state fit of a track candidate fits both hits of every double-sided
    // OT module, or only the inner one of each module except the outermost one.
    // tcSeedStateMoveOTHitsAlongStrips, tcSeedStateCombineOTModuleSensors: the outer-tracker strip rules of the
    // seed-state fit with the fit corrections (tcSeedState::StripRuleOptions move and partners); off by default.
    // tcSeedStateFitAllSizesInOneLaunch: the seed-state fits of all sizes in one kernel launch instead of one launch
    // per size, with the same states; off by default.
    // tcSeedStateMaxFitHits: the largest number of hits of a seed-state fit, an even number from 6 to 14 (14, the
    // default, is the largest fit size, no cap): a track candidate with more selected hits is fitted with that many
    // (tcSeedState::isFitHitsCap).
    // tcSeedStatePreferMacroPixelHits: a track candidate with more selected hits than its fit size keeps the
    // macro-pixel hits of its PS modules and drops their strip hits first; needs tcSeedStateFitBothHitsOfOTModules
    // and not tcSeedStateCombineOTModuleSensors; off by default.
    void run(Queue& queue,
             bool verbose,
             const float ptCut,
             const uint16_t clustSizeCut,
             LSTESData<Device> const* deviceESData,
             LSTInputDeviceCollection const* lstInputDC,
             bool no_pls_dupclean,
             bool tc_pls_triplets,
             ::lst::OTHitCovarianceInputs const* tcSeedStateOTHits = nullptr,
             ::lst::FitCorrectionMaps const* fitCorrectionMaps = nullptr,
             bool tcSeedStateFitBothHitsOfOTModules = true,
             bool tcSeedStateMoveOTHitsAlongStrips = false,
             bool tcSeedStateCombineOTModuleSensors = false,
             bool tcSeedStateFitAllSizesInOneLaunch = false,
             uint32_t tcSeedStateMaxFitHits = 14,
             bool tcSeedStatePreferMacroPixelHits = false);
    std::unique_ptr<TrackCandidatesBaseDeviceCollection> getTrackCandidates() {
      return std::move(trackCandidatesBaseDC_);
    }
#ifndef LST_STANDALONE
    // the seed states of the track candidates, one row per track candidate; null unless run computed them
    std::unique_ptr<TCSeedStatesDeviceCollection> getTCSeedStates() { return std::move(tcSeedStatesDC_); }
#endif

  private:
    // Output collection
    std::unique_ptr<TrackCandidatesBaseDeviceCollection> trackCandidatesBaseDC_;
#ifndef LST_STANDALONE
    std::unique_ptr<TCSeedStatesDeviceCollection> tcSeedStatesDC_;
#endif
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst

#endif
