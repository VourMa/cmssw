// Checks, inside a job, that every hit reference carried by the LST input, the LST output and the seeds made from
// them resolves on the host to the intended TrackingRecHit. None of these products can be persisted, so the checks
// run next to the producers. Every product is read with getHandle. An event without the LST input or the LST output
// (rejected before tracking) is counted and skipped; an event with both but without another input of a check is an
// error (edm::errors::ProductNotFound), so that a misconfigured checker cannot pass by checking nothing.
//
// Outputs (TFileService): a TTree "counts" with one entry per event and one branch per counter, a TTree
// "mismatches" (capped per reason) with the event, the counter code and up to four indices, a TTree "reasons"
// mapping each counter code to its name and to the meaning of index0..index3, and an end-of-job summary.
//
// With tcSeedStates set (addLSTChecks sets it when the LST producer makes the seed states of its track candidates), the
// state's hit of every track-candidate row with the status kOk is also looked up in the hit list that the converter
// builds for that candidate (as rebuilt here, PR 297's LSTOutputConverter.cc:217-283): not found (must not happen),
// dropped by the T5/T4 subset, not last; and, where the fit dropped the other hit of a degenerate pair of the state's
// slot, where that hit sits in the list. That check is compiled only where the seed-state product exists.
//
// The rechits of the fitted pixel tracks, by seed index (the pLS seedIdx, the candidates' pixelSeedIndex), are taken
// from the LST input's pointer product (pixelTrackHits, lst::LSTPixelTrackHits) when that tag is set, else from the
// pixel seeds (the seeds that the references pixelSeedRefs point to, lst::LSTPixelSeedRefs, as the converter reads
// them), whose seed with index i was made from track i with its hits in track order. A menu whose LST input makes no
// seeds leaves pixelSeedRefs empty; with both set, the two are compared track by track (hit detId and
// cluster), counters pixelHitsVsSeeds*, which must be 0. The pLS seed's state check (pLSSeedStateNotOnLastHit) needs
// the seeds; without them it is skipped and counted (pLSSeedStateNotChecked).
//
// With seedsFromStates (the mode of the converter, LSTOutputConverter::produceSeedsFromStates) and
// checkSeedsFromStates, the candidate-seed match replays the converter: per candidate, in order, the seed it must make,
// from its own seed state (pT3, pT5, T5, T4: the converter's hit list as rebuilt here, sorted with std::stable_sort,
// the T5/T4 subset, the state's hit moved last; no seed for a T5/T4 whose state is not kOk, whose subset drops the
// state's hit or whose step fails, the pixel track's seed for such a pT3/pT5) or from the pixel track's state (pLS, the
// fallbacks; the inner-tracker-only state on the inner-tracker hits for a pLS rebuilt without its OT hits when that
// state is usable, else the full state on all hits). Each expected seed is made here with lst::blfSeedFromState, the
// function the converter calls, and compared with the converter's next seed: the hits (detId and cluster) and the
// persistent state bit for bit, and the last hit against the hit of the state's stateHit. The counters blf* say what
// happened; one row per converter seed in the tree <convertedSeeds>_hostSeeds (format of LSTDumpTree.h, a "columns"
// tree in the same directory). With convertedPLSSeeds set (the converter's pLS seeds, instance pLSTSsLST) and
// pixelSeedRefs (the LST input's seeds), each pLS seed of the converter is compared, bit for bit, with the LST input's
// seed of the same seed index: counters inputSeeds*, one row per pLS seed in the tree
// <convertedPLSSeeds>_inputVsConverter. A pLS rebuilt from its inner-tracker-only state differs by construction and is
// counted apart (its hits must be the first hits of the input seed's). These checks are compiled only where the
// products of the stored-state seeds exist.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "TTree.h"

#include "CommonTools/UtilAlgos/interface/TFileService.h"
#include "DataFormats/Common/interface/DetSetVectorNew.h"
#include "DataFormats/Common/interface/Handle.h"
#include "DataFormats/Phase2TrackerCluster/interface/Phase2TrackerCluster1D.h"
#include "DataFormats/SiPixelCluster/interface/SiPixelCluster.h"
#include "DataFormats/SiPixelDetId/interface/PixelSubdetector.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/TrackReco/interface/TrackFwd.h"
#include "DataFormats/TrackerCommon/interface/TrackerTopology.h"
#include "DataFormats/TrackerRecHit2D/interface/BaseTrackerRecHit.h"
#include "DataFormats/TrackerRecHit2D/interface/Phase2TrackerRecHit1D.h"
#include "DataFormats/TrackerRecHit2D/interface/SiPixelRecHit.h"
#include "DataFormats/TrackerRecHit2D/interface/SiPixelRecHitCollection.h"
#include "DataFormats/TrackingRecHitSoA/interface/TrackingRecHitsHost.h"
#include "DataFormats/TrajectorySeed/interface/TrajectorySeedCollection.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/one/EDAnalyzer.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/ServiceRegistry/interface/Service.h"
#include "FWCore/Utilities/interface/EDGetToken.h"
#include "FWCore/Utilities/interface/EDMException.h"
#include "FWCore/Utilities/interface/ESGetToken.h"
#include "FWCore/Utilities/interface/ESInputTag.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "Geometry/CommonTopologies/interface/GeomDet.h"
#include "Geometry/CommonTopologies/interface/GeomDetEnumerators.h"
#include "Geometry/Records/interface/TrackerDigiGeometryRecord.h"
#include "Geometry/Records/interface/TrackerTopologyRcd.h"
#include "Geometry/TrackerGeometryBuilder/interface/TrackerGeometry.h"
#include "RecoTracker/LSTCore/interface/Common.h"
#include "RecoTracker/LSTCore/interface/LSTInputHostCollection.h"
#include "RecoTracker/LSTCore/interface/LSTOTHits.h"
#include "RecoTracker/LSTCore/interface/LSTPixelSeedRefs.h"
#include "RecoTracker/LSTCore/interface/PixelSegmentParameters.h"
#include "RecoTracker/LSTCore/interface/TrackCandidatesHostCollection.h"
#include "RecoTracker/LST/test/LSTDumpTree.h"
#include "RecoTracker/MkFitCore/interface/Track.h"

// the seed states of the track candidates exist only on a branch with their product; elsewhere the check is not built
#if __has_include("RecoTracker/LSTCore/interface/TCSeedStatesHostCollection.h")
#include "RecoTracker/LSTCore/interface/TCSeedStatesHostCollection.h"
#define LSTHITINDEXCHECKER_TC_SEED_STATES
#endif

// the pixel tracks' rechit pointers, the pixel-track seed states and the shared seed function exist only on a branch
// with the seeds made from the stored states; elsewhere those checks are not built
#ifdef LSTHITINDEXCHECKER_TC_SEED_STATES
#if __has_include("RecoTracker/LSTCore/interface/LSTPixelTrackHits.h")
#if __has_include("RecoTracker/LST/interface/BLFSeedFromState.h")
#include "MagneticField/Engine/interface/MagneticField.h"
#include "MagneticField/Records/interface/IdealMagneticFieldRecord.h"
#include "RecoTracker/LST/interface/BLFSeedFromState.h"
#include "RecoTracker/LSTCore/interface/LSTPixelTrackHits.h"
#include "RecoTracker/LSTCore/interface/PixelSeedStatesHostCollection.h"
#include "TrackingTools/GeomPropagators/interface/Propagator.h"
#include "TrackingTools/Records/interface/TrackingComponentsRecord.h"
#define LSTHITINDEXCHECKER_SEEDS_FROM_STATES
#endif
#endif
#endif

namespace {

  // One counter per reason. A row of the "mismatches" tree carries the code of the counter it incremented; the
  // meaning of its index0..index3 is the "fields" text of that counter (empty for a counter that writes no rows).
  enum Counter : unsigned int {
    // products missing in an event without the LST input or the LST output (rejected before tracking)
    kMissingLSTInput,
    kMissingLSTOTHits,
    kMissingLSTOutput,
    kMissingPixelSeeds,
    kMissingConvertedSeeds,
    kMissingPixelTracks,
    kMissingPixelRecHits,
    kMissingPixelHitModuleStart,
    kMissingPixelRecHitsSoA,
    kMissingOTRecHits,
    kMissingPixelClusters,
    kMissingOTClusters,
    // events on which each check ran
    kRanPixelRowCheck,
    kRanOTRowCheck,
    kRanPLSCheck,
    kRanTCSlotCheck,
    kRanTCSeedCheck,
    kRanConvSeedCheck,
    kTCSeedCheckSkippedNoSeeds,
    // the OT rows of the LST input against LSTOTHits
    kOTRows,
    kOTRowsSizeMismatch,
    kOTRowNotPhase2Hit,
    kOTRowNotInOTRecHits,
    kOTRowClusterIndexMismatch,
    kOTRowDetIdMismatch,
    kOTRowClusterProductMismatch,
    kOTRowNonFinitePosition,
    // the pixel rechits and their row in the pixel rechit SoA
    kPixelRecHits,
    kPixelRecHitRowOutOfRange,
    kPixelRecHitRowCollision,
    kPixelRecHitRowNeqCluster,
    kPixelRecHitDetIndexMismatch,
    kPixelRecHitLocalPositionMismatch,
    kPixelRecHitLocalErrorMismatch,
    kPixelRecHitChargeMismatch,
    kPixelRecHitClusterProductMismatch,
    kPixelModuleStartMismatch,
    // the pLS of the LST input, their seeds and pixel tracks
    kPLS,
    kPLSHitRangeInvalid,
    kPLSSeedIdxOutOfRange,
    kPLSDuplicateSeedIdx,
    kPLSSeedNHitsMismatch,
    kPLSHitDetBitsMismatch,
    kPLSSeedMoreThan4Hits,
    kPLSSeedMoreThanMkFitMax,
    kPLSSeedStateNotOnLastHit,
    kPLSLastSlotNotSeedLastHit,
    kPLSDropOTHitsCandidate,
    kPLSNoPixelTrack,
    kPLSTrackNHitsMismatch,
    kPixelTrackHitInvalid,
    // pLS slots holding a pixel hit
    kPixelSlots,
    kPixelSlotUnresolved,
    kPixelSlotRowNeqCluster,
    kPixelSlotSeedHitNotPixel,
    kPixelSlotVsSeedMismatch,
    kPixelSlotVsTrackHitMismatch,
    kPixelSlotNotInTrack,
    kPixelSlotChargeMismatch,
    // pLS slots holding an OT hit (pixel tracks extended into the OT)
    kOTSlots,
    kOTSlotUnresolved,
    kOTSlotDetIdMismatch,
    kOTSlotSeedHitNotOT,
    kOTSlotVsSeedMismatch,
    kOTSlotVsTrackHitMismatch,
    kOTSlotNotInTrack,
    // track candidates and the seeds LSTOutputConverter made from them
    kTCCountExceedsCapacity,
    kTCT5,
    kTCT4,
    kTCpT3,
    kTCpT5,
    kTCpLS,
    kTCUnknownType,
    kTCSeedIndexOutOfRange,
    kTCNoPLSForSeed,
    kTCPixelSlotMismatch,
    kTCOTSlotOutOfRange,
    kTCOTHits,
    kTCNoOTHits,
    kTCHitsDroppedSharesInput,
    kTCHitsDroppedSubset,
    kTCPLSDropOTHits,
    kTCNoSeedExpected,
    kTCT5T4NoSeed,
    kTCNoSeed,
    kTCSeedHitMismatch,
    kTCSeedMisaligned,
    kTCSeedHitOrderDiffers,
    kTCpTxSeedFallback,
    kSeedsT5,
    kSeedsT4,
    kSeedspT3,
    kSeedspT5,
    kSeedspLS,
    kSeedsUnmatched,
    // the last seed hit against the outermost GPU hit: the anchor ([0]) or the outer ([1]) hit of the highest filled
    // OT slot, or neither
    kLastHitTopAnchorT5,
    kLastHitTopOuterT5,
    kLastHitNotTopT5,
    kLastHitTopAnchorT4,
    kLastHitTopOuterT4,
    kLastHitNotTopT4,
    kLastHitTopAnchorpT3,
    kLastHitTopOuterpT3,
    kLastHitNotToppT3,
    kLastHitTopAnchorpT5,
    kLastHitTopOuterpT5,
    kLastHitNotToppT5,
    kLastHitNotLastSlotpLS,
    kLastHitNotLastSlotpLSDropOT,
    // the converted seeds as MkFitSeedConverter reads them
    kConvSeeds,
    kConvSeedHits,
    kConvSeedHitNotTracker,
    kConvSeedHitOtherType,
    kConvSeedHitPixelIndexOutOfRange,
    kConvSeedHitPixelProductMismatch,
    kConvSeedHitOTIndexOutOfRange,
    kConvSeedHitOTProductMismatch,
    kConvSeedMoreThanMkFitMax,
    kConvSeedStateNotOnLastHit,
    // the seed states of the track candidates: the state's hit in the converter's hit list of its candidate
    kMissingTCSeedStates,
    kRanTCStateCheck,
    kTCStateRowsMismatch,
    kTCStateTypeMismatch,
    kTCStateOkT5,
    kTCStateOkT4,
    kTCStateOkpT3,
    kTCStateOkpT5,
    kTCStateHitUnresolvedT5,
    kTCStateHitUnresolvedT4,
    kTCStateHitUnresolvedpT3,
    kTCStateHitUnresolvedpT5,
    kTCStateHitNotInHitsT5,
    kTCStateHitNotInHitsT4,
    kTCStateHitNotInHitspT3,
    kTCStateHitNotInHitspT5,
    kTCStateHitDroppedBySubsetT5,
    kTCStateHitDroppedBySubsetT4,
    kTCStateHitDroppedBySubsetpT3,
    kTCStateHitDroppedBySubsetpT5,
    kTCStateHitNotLastT5,
    kTCStateHitNotLastT4,
    kTCStateHitNotLastpT3,
    kTCStateHitNotLastpT5,
    kTCStateDegenerateT5,
    kTCStateDegenerateT4,
    kTCStateDegeneratepT3,
    kTCStateDegeneratepT5,
    kTCStateDegenerateJustBeforeT5,
    kTCStateDegenerateJustBeforeT4,
    kTCStateDegenerateJustBeforepT3,
    kTCStateDegenerateJustBeforepT5,
    kTCStateDegenerateJustAfterT5,
    kTCStateDegenerateJustAfterT4,
    kTCStateDegenerateJustAfterpT3,
    kTCStateDegenerateJustAfterpT5,
    kTCStateDegenerateElsewhereT5,
    kTCStateDegenerateElsewhereT4,
    kTCStateDegenerateElsewherepT3,
    kTCStateDegenerateElsewherepT5,
    kTCStateDegenerateNotInListT5,
    kTCStateDegenerateNotInListT4,
    kTCStateDegenerateNotInListpT3,
    kTCStateDegenerateNotInListpT5,
    kTCStateDegenerateBeforeAfterMoveT5,
    kTCStateDegenerateBeforeAfterMoveT4,
    kTCStateDegenerateBeforeAfterMovepT3,
    kTCStateDegenerateBeforeAfterMovepT5,
    // the rechits of the fitted pixel tracks by seed index: the pointer product against the seeds
    kMissingPixelTrackHits,
    kPixelTrackHitsInconsistent,
    kRanPixelHitsVsSeedsCheck,
    kPixelHitsVsSeedsCountMismatch,
    kPixelHitsVsSeedsHitMismatch,
    kPLSSeedStateNotChecked,
    // the converter's seeds from the stored states, replayed (seedsFromStates)
    kMissingPixelSeedStates,
    kRanBLFSeedCheck,
    kTCSeedCheckSkippedSeedsFromStates,
    kBLFPixelStateRowsMismatch,
    kBLFStateNotOkT5,
    kBLFStateNotOkT4,
    kBLFStateNotOkpT3,
    kBLFStateNotOkpT5,
    kBLFStateHitUnresolvedT5,
    kBLFStateHitUnresolvedT4,
    kBLFStateHitUnresolvedpT3,
    kBLFStateHitUnresolvedpT5,
    kBLFStateHitNotInListT5,
    kBLFStateHitNotInListT4,
    kBLFStateHitNotInListpT3,
    kBLFStateHitNotInListpT5,
    kBLFStateHitDroppedBySubsetT5,
    kBLFStateHitDroppedBySubsetT4,
    kBLFStateHitDroppedBySubsetpT3,
    kBLFStateHitDroppedBySubsetpT5,
    kBLFStateHitMovedT5,
    kBLFStateHitMovedT4,
    kBLFStateHitMovedpT3,
    kBLFStateHitMovedpT5,
    kBLFStepFailedT5,
    kBLFStepFailedT4,
    kBLFStepFailedpT3,
    kBLFStepFailedpT5,
    kBLFRejectedT5,
    kBLFRejectedT4,
    kBLFRejectedpT3,
    kBLFRejectedpT5,
    kBLFFallbackpT3,
    kBLFFallbackpT5,
    kBLFPLSITOnly,
    kBLFPLSKeptFull,
    kBLFAttachedPLS,
    kBLFAttachedFallback,
    kBLFPixelSeedRejected,
    kBLFPixelStateHitUnresolved,
    kBLFSeeds,
    kBLFSeedMissing,
    kBLFSeedExtra,
    kBLFSeedHitsDiffer,
    kBLFSeedStateDiffers,
    kBLFLastHitNotStateHit,
    // the converter's pLS seeds against the LST input's seeds of the same seed index
    kMissingConvertedPLSSeeds,
    kRanInputSeedsCheck,
    kInputSeedsCountMismatch,
    kInputSeedsCompared,
    kInputSeedsIdentical,
    kInputSeedsStateDiffers,
    kInputSeedsHitsDiffer,
    kInputSeedsITOnly,
    kInputSeedsITOnlyPrefix,
    kInputSeedsITOnlyNotPrefix,
    kNCounters
  };

  struct CounterInfo {
    Counter counter;
    std::string_view name;
    std::string_view fields;  // the meaning of index0..index3 of its mismatch rows
  };

  constexpr std::array<CounterInfo, kNCounters> kCounters{{
      {kMissingLSTInput, "missingLSTInput", ""},
      {kMissingLSTOTHits, "missingLSTOTHits", ""},
      {kMissingLSTOutput, "missingLSTOutput", ""},
      {kMissingPixelSeeds, "missingPixelSeeds", ""},
      {kMissingConvertedSeeds, "missingConvertedSeeds", ""},
      {kMissingPixelTracks, "missingPixelTracks", ""},
      {kMissingPixelRecHits, "missingPixelRecHits", ""},
      {kMissingPixelHitModuleStart, "missingPixelHitModuleStart", ""},
      {kMissingPixelRecHitsSoA, "missingPixelRecHitsSoA", ""},
      {kMissingOTRecHits, "missingOTRecHits", ""},
      {kMissingPixelClusters, "missingPixelClusters", ""},
      {kMissingOTClusters, "missingOTClusters", ""},
      {kRanPixelRowCheck, "ranPixelRowCheck", ""},
      {kRanOTRowCheck, "ranOTRowCheck", ""},
      {kRanPLSCheck, "ranPLSCheck", ""},
      {kRanTCSlotCheck, "ranTCSlotCheck", ""},
      {kRanTCSeedCheck, "ranTCSeedCheck", ""},
      {kRanConvSeedCheck, "ranConvSeedCheck", ""},
      {kTCSeedCheckSkippedNoSeeds, "tcSeedCheckSkippedNoSeeds", ""},
      {kOTRows, "otRows", ""},
      {kOTRowsSizeMismatch, "otRowsSizeMismatch", "nHitsOT, LSTOTHits size, OT rechits size, LST hit rows"},
      {kOTRowNotPhase2Hit, "otRowNotPhase2Hit", "OT row"},
      {kOTRowNotInOTRecHits, "otRowNotInOTRecHits", "OT row"},
      {kOTRowClusterIndexMismatch, "otRowClusterIndexMismatch", "OT row, cluster index"},
      {kOTRowDetIdMismatch, "otRowDetIdMismatch", "OT row, host detId, LST input detId"},
      {kOTRowClusterProductMismatch, "otRowClusterProductMismatch", "OT row, cluster index"},
      {kOTRowNonFinitePosition, "otRowNonFinitePosition", "OT row"},
      {kPixelRecHits, "pixelRecHits", ""},
      {kPixelRecHitRowOutOfRange, "pixelRecHitRowOutOfRange", "cluster index, module index, SoA row or -1"},
      {kPixelRecHitRowCollision, "pixelRecHitRowCollision", "SoA row, cluster index"},
      {kPixelRecHitRowNeqCluster, "pixelRecHitRowNeqCluster", ""},
      {kPixelRecHitDetIndexMismatch, "pixelRecHitDetIndexMismatch", "SoA row, host module index, SoA module index"},
      {kPixelRecHitLocalPositionMismatch, "pixelRecHitLocalPositionMismatch", "SoA row, cluster index"},
      {kPixelRecHitLocalErrorMismatch, "pixelRecHitLocalErrorMismatch", "SoA row, cluster index"},
      {kPixelRecHitChargeMismatch, "pixelRecHitChargeMismatch", "SoA row, SoA charge, cluster charge"},
      {kPixelRecHitClusterProductMismatch, "pixelRecHitClusterProductMismatch", "cluster index"},
      {kPixelModuleStartMismatch, "pixelModuleStartMismatch", "module, SoA module start, host module start"},
      {kPLS, "pLS", ""},
      {kPLSHitRangeInvalid, "pLSHitRangeInvalid", "pLS, firstHit, nHits, nHitsOT"},
      {kPLSSeedIdxOutOfRange, "pLSSeedIdxOutOfRange", "pLS, seedIdx, number of pixel seeds"},
      {kPLSDuplicateSeedIdx, "pLSDuplicateSeedIdx", "pLS, seedIdx, earlier pLS with this seedIdx"},
      {kPLSSeedNHitsMismatch, "pLSSeedNHitsMismatch", "pLS, seedIdx, pLS nHits, seed hits"},
      {kPLSHitDetBitsMismatch, "pLSHitDetBitsMismatch", "pLS, bit, seed hit, hitDetBits"},
      {kPLSSeedMoreThan4Hits, "pLSSeedMoreThan4Hits", ""},
      {kPLSSeedMoreThanMkFitMax, "pLSSeedMoreThanMkFitMax", "pLS, seedIdx, seed hits"},
      {kPLSSeedStateNotOnLastHit, "pLSSeedStateNotOnLastHit", "pLS, seedIdx, state detId, last hit detId"},
      {kPLSLastSlotNotSeedLastHit, "pLSLastSlotNotSeedLastHit", "pLS, seedIdx, hitsIT value, last hit cluster"},
      {kPLSDropOTHitsCandidate, "pLSDropOTHitsCandidate", ""},
      {kPLSNoPixelTrack, "pLSNoPixelTrack", "pLS, seedIdx"},
      {kPLSTrackNHitsMismatch, "pLSTrackNHitsMismatch", "pLS, pixel track, pLS nHits, track hits"},
      {kPixelTrackHitInvalid, "pixelTrackHitInvalid", "pixel track, hit"},
      {kPixelSlots, "pixelSlots", ""},
      {kPixelSlotUnresolved, "pixelSlotUnresolved", "pLS, slot, hitsIT value"},
      {kPixelSlotRowNeqCluster, "pixelSlotRowNeqCluster", ""},
      {kPixelSlotSeedHitNotPixel, "pixelSlotSeedHitNotPixel", "pLS, slot, seed hit, hitsIT value"},
      {kPixelSlotVsSeedMismatch, "pixelSlotVsSeedMismatch", "pLS, slot, hitsIT value, seed hit cluster"},
      {kPixelSlotVsTrackHitMismatch, "pixelSlotVsTrackHitMismatch", "pLS, slot, hitsIT value, track hit cluster or -1"},
      {kPixelSlotNotInTrack, "pixelSlotNotInTrack", "pLS, slot, hitsIT value"},
      {kPixelSlotChargeMismatch, "pixelSlotChargeMismatch", "SoA row, SoA charge, cluster charge, pLS"},
      {kOTSlots, "otSlots", ""},
      {kOTSlotUnresolved, "otSlotUnresolved", "pLS, slot, hitsIT value"},
      {kOTSlotDetIdMismatch, "otSlotDetIdMismatch", "pLS, slot, hitsIT value, LST input detId"},
      {kOTSlotSeedHitNotOT, "otSlotSeedHitNotOT", "pLS, slot, seed hit, hitsIT value"},
      {kOTSlotVsSeedMismatch, "otSlotVsSeedMismatch", "pLS, slot, hitsIT value, seed hit cluster"},
      {kOTSlotVsTrackHitMismatch, "otSlotVsTrackHitMismatch", "pLS, slot, hitsIT value, track hit cluster or -1"},
      {kOTSlotNotInTrack, "otSlotNotInTrack", "pLS, slot, hitsIT value"},
      {kTCCountExceedsCapacity, "tcCountExceedsCapacity", "nTrackCandidates, capacity"},
      {kTCT5, "tcT5", ""},
      {kTCT4, "tcT4", ""},
      {kTCpT3, "tcpT3", ""},
      {kTCpT5, "tcpT5", ""},
      {kTCpLS, "tcpLS", ""},
      {kTCUnknownType, "tcUnknownType", "candidate, type"},
      {kTCSeedIndexOutOfRange, "tcSeedIndexOutOfRange", "candidate, pixelSeedIndex, number of pixel seeds"},
      {kTCNoPLSForSeed, "tcNoPLSForSeed", "candidate, pixelSeedIndex"},
      {kTCPixelSlotMismatch, "tcPixelSlotMismatch", "candidate, 2 * layer slot + hit slot, value, expected"},
      {kTCOTSlotOutOfRange, "tcOTSlotOutOfRange", "candidate, layer slot, hit slot, value"},
      {kTCOTHits, "tcOTHits", ""},
      {kTCNoOTHits, "tcNoOTHits", ""},
      {kTCHitsDroppedSharesInput, "tcHitsDroppedSharesInput", ""},
      {kTCHitsDroppedSubset, "tcHitsDroppedSubset", ""},
      {kTCPLSDropOTHits, "tcPLSDropOTHits", ""},
      {kTCNoSeedExpected, "tcNoSeedExpected", ""},
      {kTCT5T4NoSeed, "tcT5T4NoSeed", "candidate, type index, next converted seed"},
      {kTCNoSeed, "tcNoSeed", "candidate, type index, next converted seed"},
      {kTCSeedHitMismatch, "tcSeedHitMismatch", "candidate, converted seed, expected hits, seed hits"},
      {kTCSeedMisaligned,
       "tcSeedMisaligned",
       "candidate, next converted seed, converted seed matched after resync or -1, type index"},
      {kTCSeedHitOrderDiffers, "tcSeedHitOrderDiffers", "candidate, converted seed, type index"},
      {kTCpTxSeedFallback, "tcpTxSeedFallback", ""},
      {kSeedsT5, "seedsT5", ""},
      {kSeedsT4, "seedsT4", ""},
      {kSeedspT3, "seedspT3", ""},
      {kSeedspT5, "seedspT5", ""},
      {kSeedspLS, "seedspLS", ""},
      {kSeedsUnmatched, "seedsUnmatched", ""},
      {kLastHitTopAnchorT5, "lastHitTopAnchorT5", ""},
      {kLastHitTopOuterT5, "lastHitTopOuterT5", ""},
      {kLastHitNotTopT5, "lastHitNotTopT5", "candidate, converted seed, top layer slot, last hit cluster"},
      {kLastHitTopAnchorT4, "lastHitTopAnchorT4", ""},
      {kLastHitTopOuterT4, "lastHitTopOuterT4", ""},
      {kLastHitNotTopT4, "lastHitNotTopT4", "candidate, converted seed, top layer slot, last hit cluster"},
      {kLastHitTopAnchorpT3, "lastHitTopAnchorpT3", ""},
      {kLastHitTopOuterpT3, "lastHitTopOuterpT3", ""},
      {kLastHitNotToppT3, "lastHitNotToppT3", "candidate, converted seed, top layer slot, last hit cluster"},
      {kLastHitTopAnchorpT5, "lastHitTopAnchorpT5", ""},
      {kLastHitTopOuterpT5, "lastHitTopOuterpT5", ""},
      {kLastHitNotToppT5, "lastHitNotToppT5", "candidate, converted seed, top layer slot, last hit cluster"},
      {kLastHitNotLastSlotpLS,
       "lastHitNotLastSlotpLS",
       "candidate, converted seed, last hit cluster, last pLS slot cluster"},
      {kLastHitNotLastSlotpLSDropOT,
       "lastHitNotLastSlotpLSDropOT",
       "candidate, converted seed, last hit cluster, last pLS slot cluster"},
      {kConvSeeds, "convSeeds", ""},
      {kConvSeedHits, "convSeedHits", ""},
      {kConvSeedHitNotTracker, "convSeedHitNotTracker", "converted seed, hit"},
      {kConvSeedHitOtherType, "convSeedHitOtherType", "converted seed, hit, cluster index"},
      {kConvSeedHitPixelIndexOutOfRange,
       "convSeedHitPixelIndexOutOfRange",
       "converted seed, hit, cluster index, cluster count"},
      {kConvSeedHitPixelProductMismatch, "convSeedHitPixelProductMismatch", "converted seed, hit, cluster index"},
      {kConvSeedHitOTIndexOutOfRange,
       "convSeedHitOTIndexOutOfRange",
       "converted seed, hit, cluster index, cluster count"},
      {kConvSeedHitOTProductMismatch, "convSeedHitOTProductMismatch", "converted seed, hit, cluster index"},
      {kConvSeedMoreThanMkFitMax, "convSeedMoreThanMkFitMax", "converted seed, hits"},
      {kConvSeedStateNotOnLastHit, "convSeedStateNotOnLastHit", "converted seed, state detId, last hit detId"},
      {kMissingTCSeedStates, "missingTCSeedStates", ""},
      {kRanTCStateCheck, "ranTCStateCheck", ""},
      {kTCStateRowsMismatch, "tcStateRowsMismatch", "nTrackCandidates, state rows"},
      {kTCStateTypeMismatch, "tcStateTypeMismatch", "candidate, row type, candidate type"},
      {kTCStateOkT5, "tcStateOkT5", ""},
      {kTCStateOkT4, "tcStateOkT4", ""},
      {kTCStateOkpT3, "tcStateOkpT3", ""},
      {kTCStateOkpT5, "tcStateOkpT5", ""},
      {kTCStateHitUnresolvedT5, "tcStateHitUnresolvedT5", "candidate, stateHit"},
      {kTCStateHitUnresolvedT4, "tcStateHitUnresolvedT4", "candidate, stateHit"},
      {kTCStateHitUnresolvedpT3, "tcStateHitUnresolvedpT3", "candidate, stateHit"},
      {kTCStateHitUnresolvedpT5, "tcStateHitUnresolvedpT5", "candidate, stateHit"},
      {kTCStateHitNotInHitsT5, "tcStateHitNotInHitsT5", "candidate, stateHit, state hit cluster"},
      {kTCStateHitNotInHitsT4, "tcStateHitNotInHitsT4", "candidate, stateHit, state hit cluster"},
      {kTCStateHitNotInHitspT3, "tcStateHitNotInHitspT3", "candidate, stateHit, state hit cluster"},
      {kTCStateHitNotInHitspT5, "tcStateHitNotInHitspT5", "candidate, stateHit, state hit cluster"},
      {kTCStateHitDroppedBySubsetT5, "tcStateHitDroppedBySubsetT5", "candidate, stateHit"},
      {kTCStateHitDroppedBySubsetT4, "tcStateHitDroppedBySubsetT4", "candidate, stateHit"},
      {kTCStateHitDroppedBySubsetpT3, "tcStateHitDroppedBySubsetpT3", "candidate, stateHit"},
      {kTCStateHitDroppedBySubsetpT5, "tcStateHitDroppedBySubsetpT5", "candidate, stateHit"},
      {kTCStateHitNotLastT5,
       "tcStateHitNotLastT5",
       "candidate, position of the state's hit, hits in the list, stateHit"},
      {kTCStateHitNotLastT4,
       "tcStateHitNotLastT4",
       "candidate, position of the state's hit, hits in the list, stateHit"},
      {kTCStateHitNotLastpT3,
       "tcStateHitNotLastpT3",
       "candidate, position of the state's hit, hits in the list, stateHit"},
      {kTCStateHitNotLastpT5,
       "tcStateHitNotLastpT5",
       "candidate, position of the state's hit, hits in the list, stateHit"},
      {kTCStateDegenerateT5, "tcStateDegenerateT5", ""},
      {kTCStateDegenerateT4, "tcStateDegenerateT4", ""},
      {kTCStateDegeneratepT3, "tcStateDegeneratepT3", ""},
      {kTCStateDegeneratepT5, "tcStateDegeneratepT5", ""},
      {kTCStateDegenerateJustBeforeT5, "tcStateDegenerateJustBeforeT5", ""},
      {kTCStateDegenerateJustBeforeT4, "tcStateDegenerateJustBeforeT4", ""},
      {kTCStateDegenerateJustBeforepT3, "tcStateDegenerateJustBeforepT3", ""},
      {kTCStateDegenerateJustBeforepT5, "tcStateDegenerateJustBeforepT5", ""},
      {kTCStateDegenerateJustAfterT5,
       "tcStateDegenerateJustAfterT5",
       "candidate, position of the state's hit, position of the other hit, its OT index"},
      {kTCStateDegenerateJustAfterT4,
       "tcStateDegenerateJustAfterT4",
       "candidate, position of the state's hit, position of the other hit, its OT index"},
      {kTCStateDegenerateJustAfterpT3,
       "tcStateDegenerateJustAfterpT3",
       "candidate, position of the state's hit, position of the other hit, its OT index"},
      {kTCStateDegenerateJustAfterpT5,
       "tcStateDegenerateJustAfterpT5",
       "candidate, position of the state's hit, position of the other hit, its OT index"},
      {kTCStateDegenerateElsewhereT5,
       "tcStateDegenerateElsewhereT5",
       "candidate, position of the state's hit, position of the other hit, its OT index"},
      {kTCStateDegenerateElsewhereT4,
       "tcStateDegenerateElsewhereT4",
       "candidate, position of the state's hit, position of the other hit, its OT index"},
      {kTCStateDegenerateElsewherepT3,
       "tcStateDegenerateElsewherepT3",
       "candidate, position of the state's hit, position of the other hit, its OT index"},
      {kTCStateDegenerateElsewherepT5,
       "tcStateDegenerateElsewherepT5",
       "candidate, position of the state's hit, position of the other hit, its OT index"},
      {kTCStateDegenerateNotInListT5, "tcStateDegenerateNotInListT5", "candidate, stateHit, OT index of the other hit"},
      {kTCStateDegenerateNotInListT4, "tcStateDegenerateNotInListT4", "candidate, stateHit, OT index of the other hit"},
      {kTCStateDegenerateNotInListpT3,
       "tcStateDegenerateNotInListpT3",
       "candidate, stateHit, OT index of the other hit"},
      {kTCStateDegenerateNotInListpT5,
       "tcStateDegenerateNotInListpT5",
       "candidate, stateHit, OT index of the other hit"},
      {kTCStateDegenerateBeforeAfterMoveT5, "tcStateDegenerateBeforeAfterMoveT5", ""},
      {kTCStateDegenerateBeforeAfterMoveT4, "tcStateDegenerateBeforeAfterMoveT4", ""},
      {kTCStateDegenerateBeforeAfterMovepT3, "tcStateDegenerateBeforeAfterMovepT3", ""},
      {kTCStateDegenerateBeforeAfterMovepT5, "tcStateDegenerateBeforeAfterMovepT5", ""},
      {kMissingPixelTrackHits, "missingPixelTrackHits", ""},
      {kPixelTrackHitsInconsistent, "pixelTrackHitsInconsistent", "offsets entries, first offset, last offset, hits"},
      {kRanPixelHitsVsSeedsCheck, "ranPixelHitsVsSeedsCheck", ""},
      {kPixelHitsVsSeedsCountMismatch, "pixelHitsVsSeedsCountMismatch", "pixel tracks, pixel seeds"},
      {kPixelHitsVsSeedsHitMismatch, "pixelHitsVsSeedsHitMismatch", "seed index, track hits, seed hits"},
      {kPLSSeedStateNotChecked, "pLSSeedStateNotChecked", ""},
      {kMissingPixelSeedStates, "missingPixelSeedStates", ""},
      {kRanBLFSeedCheck, "ranBLFSeedCheck", ""},
      {kTCSeedCheckSkippedSeedsFromStates, "tcSeedCheckSkippedSeedsFromStates", ""},
      {kBLFPixelStateRowsMismatch, "blfPixelStateRowsMismatch", "state rows, itState rows, extra rows, pixel tracks"},
      {kBLFStateNotOkT5, "blfStateNotOkT5", ""},
      {kBLFStateNotOkT4, "blfStateNotOkT4", ""},
      {kBLFStateNotOkpT3, "blfStateNotOkpT3", ""},
      {kBLFStateNotOkpT5, "blfStateNotOkpT5", ""},
      {kBLFStateHitUnresolvedT5, "blfStateHitUnresolvedT5", "candidate, stateHit"},
      {kBLFStateHitUnresolvedT4, "blfStateHitUnresolvedT4", "candidate, stateHit"},
      {kBLFStateHitUnresolvedpT3, "blfStateHitUnresolvedpT3", "candidate, stateHit"},
      {kBLFStateHitUnresolvedpT5, "blfStateHitUnresolvedpT5", "candidate, stateHit"},
      {kBLFStateHitNotInListT5, "blfStateHitNotInListT5", "candidate, stateHit, state hit cluster"},
      {kBLFStateHitNotInListT4, "blfStateHitNotInListT4", "candidate, stateHit, state hit cluster"},
      {kBLFStateHitNotInListpT3, "blfStateHitNotInListpT3", "candidate, stateHit, state hit cluster"},
      {kBLFStateHitNotInListpT5, "blfStateHitNotInListpT5", "candidate, stateHit, state hit cluster"},
      {kBLFStateHitDroppedBySubsetT5, "blfStateHitDroppedBySubsetT5", ""},
      {kBLFStateHitDroppedBySubsetT4, "blfStateHitDroppedBySubsetT4", ""},
      {kBLFStateHitDroppedBySubsetpT3, "blfStateHitDroppedBySubsetpT3", ""},
      {kBLFStateHitDroppedBySubsetpT5, "blfStateHitDroppedBySubsetpT5", ""},
      {kBLFStateHitMovedT5, "blfStateHitMovedT5", ""},
      {kBLFStateHitMovedT4, "blfStateHitMovedT4", ""},
      {kBLFStateHitMovedpT3, "blfStateHitMovedpT3", ""},
      {kBLFStateHitMovedpT5, "blfStateHitMovedpT5", ""},
      {kBLFStepFailedT5, "blfStepFailedT5", ""},
      {kBLFStepFailedT4, "blfStepFailedT4", ""},
      {kBLFStepFailedpT3, "blfStepFailedpT3", ""},
      {kBLFStepFailedpT5, "blfStepFailedpT5", ""},
      {kBLFRejectedT5, "blfRejectedT5", "candidate, status of the seed function"},
      {kBLFRejectedT4, "blfRejectedT4", "candidate, status of the seed function"},
      {kBLFRejectedpT3, "blfRejectedpT3", "candidate, status of the seed function"},
      {kBLFRejectedpT5, "blfRejectedpT5", "candidate, status of the seed function"},
      {kBLFFallbackpT3, "blfFallbackpT3", ""},
      {kBLFFallbackpT5, "blfFallbackpT5", ""},
      {kBLFPLSITOnly, "blfPLSITOnly", ""},
      {kBLFPLSKeptFull, "blfPLSKeptFull", ""},
      {kBLFAttachedPLS, "blfAttachedPLS", ""},
      {kBLFAttachedFallback, "blfAttachedFallback", ""},
      {kBLFPixelSeedRejected,
       "blfPixelSeedRejected",
       "candidate, seed index, status of the seed function, inner-tracker-only state"},
      {kBLFPixelStateHitUnresolved,
       "blfPixelStateHitUnresolved",
       "candidate, seed index, stateHit, inner-tracker-only state"},
      {kBLFSeeds, "blfSeeds", ""},
      {kBLFSeedMissing, "blfSeedMissing", "candidate, type index, next converted seed"},
      {kBLFSeedExtra, "blfSeedExtra", ""},
      {kBLFSeedHitsDiffer, "blfSeedHitsDiffer", "candidate, converted seed, expected hits, seed hits"},
      {kBLFSeedStateDiffers, "blfSeedStateDiffers", "candidate, converted seed, type index, source"},
      {kBLFLastHitNotStateHit, "blfLastHitNotStateHit", "candidate, converted seed, stateHit, last hit cluster"},
      {kMissingConvertedPLSSeeds, "missingConvertedPLSSeeds", ""},
      {kRanInputSeedsCheck, "ranInputSeedsCheck", ""},
      {kInputSeedsCountMismatch, "inputSeedsCountMismatch", "converter pLS seeds, pLS candidates"},
      {kInputSeedsCompared, "inputSeedsCompared", ""},
      {kInputSeedsIdentical, "inputSeedsIdentical", ""},
      {kInputSeedsStateDiffers, "inputSeedsStateDiffers", "candidate, converter pLS seed, seed index"},
      {kInputSeedsHitsDiffer, "inputSeedsHitsDiffer", "candidate, converter pLS seed, seed index"},
      {kInputSeedsITOnly, "inputSeedsITOnly", ""},
      {kInputSeedsITOnlyPrefix, "inputSeedsITOnlyPrefix", ""},
      {kInputSeedsITOnlyNotPrefix, "inputSeedsITOnlyNotPrefix", "candidate, converter pLS seed, seed index"},
  }};

  constexpr bool countersInOrder() {
    for (unsigned int i = 0; i < kNCounters; ++i)
      if (kCounters[i].counter != i || kCounters[i].name.empty())
        return false;
    return true;
  }
  static_assert(countersInOrder(), "kCounters must list every Counter once, in enum order");

  // per-type counters, indexed by typeIndex(): T5, T4, pT3, pT5, pLS
  constexpr int kNTypes = 5;
  constexpr int kTypeT5 = 0, kTypeT4 = 1, kTypepT3 = 2, kTypepT5 = 3, kTypepLS = 4;
  constexpr std::array<Counter, kNTypes> kTCByType{{kTCT5, kTCT4, kTCpT3, kTCpT5, kTCpLS}};
  constexpr std::array<Counter, kNTypes> kSeedsByType{{kSeedsT5, kSeedsT4, kSeedspT3, kSeedspT5, kSeedspLS}};
  constexpr std::array<Counter, 4> kLastHitTopAnchor{
      {kLastHitTopAnchorT5, kLastHitTopAnchorT4, kLastHitTopAnchorpT3, kLastHitTopAnchorpT5}};
  constexpr std::array<Counter, 4> kLastHitTopOuter{
      {kLastHitTopOuterT5, kLastHitTopOuterT4, kLastHitTopOuterpT3, kLastHitTopOuterpT5}};
  constexpr std::array<Counter, 4> kLastHitNotTop{
      {kLastHitNotTopT5, kLastHitNotTopT4, kLastHitNotToppT3, kLastHitNotToppT5}};
  constexpr std::array<Counter, 4> kTCStateOk{{kTCStateOkT5, kTCStateOkT4, kTCStateOkpT3, kTCStateOkpT5}};
  constexpr std::array<Counter, 4> kTCStateHitUnresolved{
      {kTCStateHitUnresolvedT5, kTCStateHitUnresolvedT4, kTCStateHitUnresolvedpT3, kTCStateHitUnresolvedpT5}};
  constexpr std::array<Counter, 4> kTCStateHitNotInHits{
      {kTCStateHitNotInHitsT5, kTCStateHitNotInHitsT4, kTCStateHitNotInHitspT3, kTCStateHitNotInHitspT5}};
  constexpr std::array<Counter, 4> kTCStateHitDroppedBySubset{{kTCStateHitDroppedBySubsetT5,
                                                               kTCStateHitDroppedBySubsetT4,
                                                               kTCStateHitDroppedBySubsetpT3,
                                                               kTCStateHitDroppedBySubsetpT5}};
  constexpr std::array<Counter, 4> kTCStateHitNotLast{
      {kTCStateHitNotLastT5, kTCStateHitNotLastT4, kTCStateHitNotLastpT3, kTCStateHitNotLastpT5}};
  constexpr std::array<Counter, 4> kTCStateDegenerate{
      {kTCStateDegenerateT5, kTCStateDegenerateT4, kTCStateDegeneratepT3, kTCStateDegeneratepT5}};
  constexpr std::array<Counter, 4> kTCStateDegenerateJustBefore{{kTCStateDegenerateJustBeforeT5,
                                                                 kTCStateDegenerateJustBeforeT4,
                                                                 kTCStateDegenerateJustBeforepT3,
                                                                 kTCStateDegenerateJustBeforepT5}};
  constexpr std::array<Counter, 4> kTCStateDegenerateJustAfter{{kTCStateDegenerateJustAfterT5,
                                                                kTCStateDegenerateJustAfterT4,
                                                                kTCStateDegenerateJustAfterpT3,
                                                                kTCStateDegenerateJustAfterpT5}};
  constexpr std::array<Counter, 4> kTCStateDegenerateElsewhere{{kTCStateDegenerateElsewhereT5,
                                                                kTCStateDegenerateElsewhereT4,
                                                                kTCStateDegenerateElsewherepT3,
                                                                kTCStateDegenerateElsewherepT5}};
  constexpr std::array<Counter, 4> kTCStateDegenerateNotInList{{kTCStateDegenerateNotInListT5,
                                                                kTCStateDegenerateNotInListT4,
                                                                kTCStateDegenerateNotInListpT3,
                                                                kTCStateDegenerateNotInListpT5}};
  constexpr std::array<Counter, 4> kTCStateDegenerateBeforeAfterMove{{kTCStateDegenerateBeforeAfterMoveT5,
                                                                      kTCStateDegenerateBeforeAfterMoveT4,
                                                                      kTCStateDegenerateBeforeAfterMovepT3,
                                                                      kTCStateDegenerateBeforeAfterMovepT5}};
  constexpr std::array<Counter, 4> kBLFStateNotOk{
      {kBLFStateNotOkT5, kBLFStateNotOkT4, kBLFStateNotOkpT3, kBLFStateNotOkpT5}};
  constexpr std::array<Counter, 4> kBLFStateHitUnresolved{
      {kBLFStateHitUnresolvedT5, kBLFStateHitUnresolvedT4, kBLFStateHitUnresolvedpT3, kBLFStateHitUnresolvedpT5}};
  constexpr std::array<Counter, 4> kBLFStateHitNotInList{
      {kBLFStateHitNotInListT5, kBLFStateHitNotInListT4, kBLFStateHitNotInListpT3, kBLFStateHitNotInListpT5}};
  constexpr std::array<Counter, 4> kBLFStateHitDroppedBySubset{{kBLFStateHitDroppedBySubsetT5,
                                                                kBLFStateHitDroppedBySubsetT4,
                                                                kBLFStateHitDroppedBySubsetpT3,
                                                                kBLFStateHitDroppedBySubsetpT5}};
  constexpr std::array<Counter, 4> kBLFStateHitMoved{
      {kBLFStateHitMovedT5, kBLFStateHitMovedT4, kBLFStateHitMovedpT3, kBLFStateHitMovedpT5}};
  constexpr std::array<Counter, 4> kBLFStepFailed{
      {kBLFStepFailedT5, kBLFStepFailedT4, kBLFStepFailedpT3, kBLFStepFailedpT5}};
  constexpr std::array<Counter, 4> kBLFRejected{{kBLFRejectedT5, kBLFRejectedT4, kBLFRejectedpT3, kBLFRejectedpT5}};

  int typeIndex(lst::LSTObjType type) {
    switch (type) {
      case lst::LSTObjType::T5:
        return kTypeT5;
      case lst::LSTObjType::T4:
        return kTypeT4;
      case lst::LSTObjType::pT3:
        return kTypepT3;
      case lst::LSTObjType::pT5:
        return kTypepT5;
      case lst::LSTObjType::pLS:
        return kTypepLS;
    }
    return -1;
  }

  // A hit is identified by its cluster: the kind of cluster (pixel, OT, other) and the cluster index, as
  // MkFitSeedConverter identifies seed hits (RecoTracker/MkFit/plugins/MkFitSeedConverter.cc:143-149).
  constexpr uint64_t kNoKey = ~uint64_t(0);
  constexpr uint64_t kKindPixel = 1, kKindOT = 2, kKindOther = 3;
  constexpr uint32_t kNoRow = ~uint32_t(0);

  constexpr uint64_t makeKey(uint64_t kind, uint32_t index) { return kind << 32 | index; }
  constexpr uint64_t keyKind(uint64_t key) { return key == kNoKey ? 0 : key >> 32; }
  constexpr int64_t keyIndex(uint64_t key) { return key == kNoKey ? -1 : int64_t(key & 0xFFFFFFFF); }

  uint64_t hitKey(TrackingRecHit const& hit) {
    auto const* trackerHit = dynamic_cast<BaseTrackerRecHit const*>(&hit);
    if (trackerHit == nullptr || !hit.isValid())
      return kNoKey;
    auto const& ref = trackerHit->firstClusterRef();
    return makeKey(ref.isPhase2() ? kKindOT : (ref.isPixel() ? kKindPixel : kKindOther), ref.index());
  }

  template <typename Hits>
  void appendKeys(Hits const& hits, std::vector<uint64_t>& keys) {
    keys.clear();
    for (auto const* hit : hits)
      keys.push_back(hitKey(*hit));
  }

  bool sameBits(float a, float b) {
    uint32_t bitsA, bitsB;
    std::memcpy(&bitsA, &a, sizeof(bitsA));
    std::memcpy(&bitsB, &b, sizeof(bitsB));
    return bitsA == bitsB;
  }

  // the hit order of LSTOutputConverter (PR 297's RecoTracker/LST/plugins/LSTOutputConverter.cc:236-254)
  bool converterHitOrder(TrackingRecHit const* a, TrackingRecHit const* b) {
    const auto asub = a->det()->subDetector();
    const auto bsub = b->det()->subDetector();
    if (GeomDetEnumerators::isInnerTracker(asub) && GeomDetEnumerators::isOuterTracker(bsub))
      return true;
    if (GeomDetEnumerators::isOuterTracker(asub) && GeomDetEnumerators::isInnerTracker(bsub))
      return false;
    if (asub != bsub)
      return asub < bsub;
    const auto& apos = a->surface();
    const auto& bpos = b->surface();
    if (GeomDetEnumerators::isBarrel(asub))
      return apos->rSpan().first < bpos->rSpan().first;
    return std::abs(apos->zSpan().first) < std::abs(bpos->zSpan().first);
  }

  // what a track candidate leads the converter to emit
  struct SeedExpectation {
    int typeSlot = -1;
    bool seedExpected = false;
    bool mayHaveNoSeed = false;  // a T5/T4, whose makeSeed may fail (PR 297's LSTOutputConverter.cc:288-293)
    bool dropOT = false;
    int pls = -1;
    int topLayerSlot = -1;
    std::vector<uint64_t> keys;      // the hits of the seed, in order
    std::vector<uint64_t> fallback;  // a pT3/pT5: the hits of its pixel seed (PR 297's LSTOutputConverter.cc:299)
  };

  enum class SeedMatch { kNone, kExact, kOrder, kFallback };

  // The hits LSTOutputConverter gives a pT3, pT5, T5 or T4 (PR 297's LSTOutputConverter.cc:217-283): sorted holds the
  // pixel seed's hits (pT3, pT5) and the candidate's OT slot hits without the sharesInput duplicates, in the
  // converter's order; forSeed the hits it passes to makeSeed (for a T5 or a T4 sorted minus its subset, else sorted).
  struct ConverterHits {
    std::vector<TrackingRecHit const*> sorted;
    std::vector<TrackingRecHit const*> forSeed;
    unsigned int nDroppedSharesInput = 0;
    unsigned int nDroppedSubset = 0;
  };

  // Two hits of one slot closer than this in the transverse plane (squared, cm^2) are a degenerate pair, of which the
  // seed-state fit of the track candidates drops the one farther from the origin. The value of
  // kMaxDegenerateSeparation2 in RecoTracker/LSTCore/interface/alpaka/TCSeedStateSelection.h, which this host-only
  // library does not include.
  constexpr float kMaxDegenerateSeparation2 = 1e-4f * 1e-4f;

  // the position of the hit with this key in a hit list, -1 if it is not there
  int64_t positionOf(std::vector<TrackingRecHit const*> const& hits, uint64_t key) {
    for (size_t i = 0; i < hits.size(); ++i)
      if (hitKey(*hits[i]) == key)
        return int64_t(i);
    return -1;
  }

  SeedMatch matchSeed(SeedExpectation const& expected, std::vector<uint64_t> const& converted) {
    if (converted == expected.keys)
      return SeedMatch::kExact;
    if (converted.size() == expected.keys.size() &&
        std::is_permutation(converted.begin(), converted.end(), expected.keys.begin()))
      return SeedMatch::kOrder;
    if (!expected.fallback.empty() && converted == expected.fallback)
      return SeedMatch::kFallback;
    return SeedMatch::kNone;
  }

  bool sameBits(double a, double b) {
    uint64_t bitsA, bitsB;
    std::memcpy(&bitsA, &a, sizeof(bitsA));
    std::memcpy(&bitsB, &b, sizeof(bitsB));
    return bitsA == bitsB;
  }

  // two persistent states bit for bit: detId, surface side, pt, the five local parameters, the pz sign, the charge,
  // and the 15 stored local errors
  bool samePersistentState(PTrajectoryStateOnDet const& a, PTrajectoryStateOnDet const& b) {
    if (a.detId() != b.detId() || a.surfaceSide() != b.surfaceSide() || !sameBits(a.pt(), b.pt()) ||
        a.parameters().charge() != b.parameters().charge() ||
        !sameBits(a.parameters().pzSign(), b.parameters().pzSign()))
      return false;
    auto const va = a.parameters().vector();
    auto const vb = b.parameters().vector();
    for (int k = 0; k < 5; ++k)
      if (!sameBits(va[k], vb[k]))
        return false;
    for (int k = 0; k < 15; ++k)
      if (!sameBits(a.error(k), b.error(k)))
        return false;
    return true;
  }

  // the hits of a seed, as pointers
  void seedHitPointers(TrajectorySeed const& seed, std::vector<TrackingRecHit const*>& hits) {
    hits.clear();
    for (auto const& hit : seed.recHits())
      hits.push_back(&hit);
  }

  // where the state of an expected seed comes from (the source column of the hostSeeds tree)
  constexpr uint8_t kSourceNone = 0;       // no expected seed (a converter seed beyond the expected ones)
  constexpr uint8_t kSourceTC = 1;         // the candidate's own seed state
  constexpr uint8_t kSourcePixelFull = 2;  // the pixel track's full state (pLS, or the fallback of a pT3/pT5)
  constexpr uint8_t kSourcePixelIT = 3;    // the pixel track's inner-tracker-only state (a pLS rebuilt without OT)
  constexpr uint8_t kNoStatus = 0xFF;      // no seed function call

  // The seed expected from one candidate, and what is recorded of it and of the converter's seed in the hostSeeds
  // tree.
  struct HostSeedRow {
    uint32_t tcIndex = kNoRow;
    int8_t type = 0;
    uint32_t pixelSeedIndex = kNoRow;
    uint8_t source = kSourceNone;
    bool fallback = false;
    uint32_t stateHit = kNoRow;
    bool stateHitMoved = false;
    uint8_t status = kNoStatus;
    double pathLength = 0.;
    bool hitsAsExpected = false;
    bool stateAsExpected = false;
    bool lastHitIsStateHit = false;
    bool lastHitBarrel = false;
    bool lastHitEndcap = false;
  };

  // the persistent state of a seed, every stored element in its C++ type; localError_k in the stored order of
  // PTrajectoryStateOnDet::error(k) (the lower triangle of the local error, row by row)
  void persistentStateColumns(DumpTree& t, std::string const& prefix, PTrajectoryStateOnDet const* s) {
    t.column(prefix + "detId", [&] { return s->detId(); });
    t.column(prefix + "surfaceSide", [&]() -> int { return s->surfaceSide(); });
    t.column(prefix + "pt", [&] { return s->pt(); });
    t.column(prefix + "pzSign", [&] { return s->parameters().pzSign(); });
    for (int k = 0; k < 5; ++k)
      t.column(prefix + "localParameters_" + std::to_string(k),
               [&]() -> double { return s->parameters().vector()[k]; });
    for (int k = 0; k < 15; ++k)
      t.column(prefix + "localError_" + std::to_string(k), [&]() -> float { return s->error(k); });
  }

  // the hits of a seed: their number, the hit hash (LSTDumpTree.h) and the last hit (detId, cluster index)
  void seedHitColumns(DumpTree& t, std::string const& prefix, TrajectorySeed const* seed) {
    t.column(prefix + "nHits", [&] { return seed->nHits(); });
    t.column(prefix + "hitHash", [&]() -> uint64_t { return seedHitHash(*seed); });
    t.column(prefix + "lastHitDetId", [&]() -> uint32_t {
      return seed->nHits() == 0 ? 0 : std::prev(seed->recHits().end())->geographicalId().rawId();
    });
    t.column(prefix + "lastHitCluster", [&]() -> uint32_t {
      return seed->nHits() == 0 ? kNoCluster : uint32_t(hitIdentity(*std::prev(seed->recHits().end())) & 0xFFFFFFFF);
    });
  }

  // a row of the hostSeeds tree: the converter's seed and what was expected of it
  void hostSeedColumns(DumpTree& t, TrajectorySeed const* seed, HostSeedRow const* r) {
    t.column("tcIndex", [&] { return r->tcIndex; });
    t.column("type", [&] { return r->type; });
    t.column("pixelSeedIndex", [&] { return r->pixelSeedIndex; });
    t.column("source", [&] { return r->source; });
    t.column("fallback", [&] { return r->fallback; });
    t.column("stateHit", [&] { return r->stateHit; });
    t.column("stateHitMoved", [&] { return r->stateHitMoved; });
    t.column("status", [&] { return r->status; });
    t.column("pathLength", [&] { return r->pathLength; });
    t.column("hitsAsExpected", [&] { return r->hitsAsExpected; });
    t.column("stateAsExpected", [&] { return r->stateAsExpected; });
    t.column("lastHitIsStateHit", [&] { return r->lastHitIsStateHit; });
    t.column("lastHitBarrel", [&] { return r->lastHitBarrel; });
    t.column("lastHitEndcap", [&] { return r->lastHitEndcap; });
    seedHitColumns(t, "", seed);
    persistentStateColumns(t, "", seed == nullptr ? nullptr : &seed->startingState());
  }

  // what the comparison of a converter pLS seed with the LST input's seed of the same seed index found
  struct InputVsConverterRow {
    uint32_t tcIndex = kNoRow;
    uint32_t pixelSeedIndex = kNoRow;
    bool itOnly = false;
    bool hitsEqual = false;
    bool stateEqual = false;
    bool itOnlyPrefix = false;
  };

  // a row of the inputVsConverter tree: the comparison, then the LST input's seed (in_) and the converter's (conv_)
  void inputVsConverterColumns(DumpTree& t,
                               TrajectorySeed const* input,
                               TrajectorySeed const* converted,
                               InputVsConverterRow const* r) {
    t.column("tcIndex", [&] { return r->tcIndex; });
    t.column("pixelSeedIndex", [&] { return r->pixelSeedIndex; });
    t.column("itOnly", [&] { return r->itOnly; });
    t.column("hitsEqual", [&] { return r->hitsEqual; });
    t.column("stateEqual", [&] { return r->stateEqual; });
    t.column("itOnlyPrefix", [&] { return r->itOnlyPrefix; });
    seedHitColumns(t, "in_", input);
    persistentStateColumns(t, "in_", input == nullptr ? nullptr : &input->startingState());
    seedHitColumns(t, "conv_", converted);
    persistentStateColumns(t, "conv_", converted == nullptr ? nullptr : &converted->startingState());
  }

#ifdef LSTHITINDEXCHECKER_SEEDS_FROM_STATES
  // a stored state as the seed function takes it, as LSTOutputConverter reads it
  lst::BLFStateRow stateRow(lst::SeedStateConst const& states, uint32_t i) {
    lst::BLFStateRow row{};
    row.x = states.x()[i];
    row.y = states.y()[i];
    row.z = states.z()[i];
    row.phi = states.phi()[i];
    row.cotTheta = states.cotTheta()[i];
    row.kappa = states.kappa()[i];
    for (int k = 0; k < 6; ++k)
      row.covCircle[k] = states.covCircle()[i][k];
    for (int k = 0; k < 3; ++k)
      row.covLine[k] = states.covLine()[i][k];
    row.charge = states.charge()[i];
    return row;
  }

  // the seed expected from one candidate: its hits, the rechit of its state's hit, the seed function's result
  struct HostSeed {
    HostSeedRow row;
    std::vector<TrackingRecHit const*> hits;
    TrackingRecHit const* stateRecHit = nullptr;
    lst::BLFSeed result{lst::BLFSeedStatus::kNotFitted, 0., std::nullopt};
  };

  // what a candidate's own seed state gives
  enum class TCSeedOutcome { kSeed, kNoSeed, kSkip };
#endif

}  // namespace

class LSTHitIndexChecker : public edm::one::EDAnalyzer<edm::one::SharedResources> {
public:
  explicit LSTHitIndexChecker(edm::ParameterSet const& iConfig);
  ~LSTHitIndexChecker() override = default;

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

private:
  void beginJob() override;
  void analyze(edm::Event const& iEvent, edm::EventSetup const& iSetup) override;
  void endJob() override;

  using OTHits = std::vector<TrackingRecHit const*>;

  void count(Counter counter, unsigned int n = 1) { eventCounts_[counter] += n; }
  void flag(Counter counter, int64_t index0 = -1, int64_t index1 = -1, int64_t index2 = -1, int64_t index3 = -1);

  void buildPixelMaps(SiPixelRecHitCollection const& recHits,
                      std::vector<uint32_t> const& moduleStart,
                      reco::TrackingRecHitHost const& recHitsSoA,
                      SiPixelClusterCollectionNew const& clusters,
                      edm::ProductID const& clustersID);
  void checkOTRows(lst::LSTInputHostCollection const& input,
                   OTHits const& otHits,
                   Phase2TrackerRecHit1DCollectionNew const& otRecHits,
                   edm::ProductID const& otClustersID,
                   TrackerGeometry const& tracker);
  void buildTrackMap(reco::TrackCollection const& tracks);
  // the pixel tracks' rechits by seed index (pixelTrackHits_): from the pointer product (offsets and hits, null when it
  // is not read) or else from the seeds; with both, compared
  void buildPixelTrackHits(std::vector<uint32_t> const* offsets,
                           std::vector<TrackingRecHit const*> const* hits,
                           std::vector<TrajectorySeed const*> const& seeds);
  void checkPixelSegments(lst::LSTInputHostCollection const& input,
                          OTHits const& otHits,
                          std::vector<TrajectorySeed const*> const& seeds);
  void checkTrackCandidates(lst::TrackCandidatesBaseHostCollection const& output,
                            lst::LSTInputHostCollection const& input,
                            OTHits const& otHits,
                            TrajectorySeedCollection const& convertedSeeds,
                            TrackerGeometry const& tracker,
                            TrackerTopology const& topology,
                            bool haveTCStates);
  // stableSort: std::stable_sort, the order of the converter's seeds from the stored states, instead of std::sort
  void converterHits(int typeSlot,
                     std::span<TrackingRecHit const* const> pixelHits,
                     lst::Params_TC::ArrayUxHits const& tcHits,
                     OTHits const& otHits,
                     TrackerGeometry const& tracker,
                     TrackerTopology const& topology,
                     ConverterHits& list,
                     bool stableSort = false) const;
  void checkTCSeedState(uint32_t itc,
                        int typeSlot,
                        lst::LSTObjType type,
                        std::span<TrackingRecHit const* const> pixelHits,
                        lst::Params_TC::ArrayUxHits const& tcHits,
                        lst::HitsBaseConst const& hits,
                        OTHits const& otHits,
                        ConverterHits const& list);
  void alignSeeds(lst::TrackCandidatesBaseHostCollection const& output,
                  OTHits const& otHits,
                  TrajectorySeedCollection const& convertedSeeds);
  // the last-hit counters of a candidate's seed (the converter's seed seedOfCandidate) against the outermost GPU hit
  void classifyLastHit(lst::TrackCandidatesBaseHostCollection const& output,
                       OTHits const& otHits,
                       uint32_t itc,
                       uint32_t seedOfCandidate,
                       uint64_t lastKey,
                       bool fallback);
#ifdef LSTHITINDEXCHECKER_SEEDS_FROM_STATES
  void checkSeedsFromStates(edm::EventID const& id,
                            lst::TrackCandidatesBaseHostCollection const& output,
                            OTHits const& otHits,
                            TrajectorySeedCollection const& convertedSeeds,
                            lst::SeedStateConst const& tcState,
                            lst::PixelSeedStatesConstView const& pixelStates,
                            TrackerGeometry const& tracker,
                            TrackerTopology const& topology,
                            MagneticField const& field,
                            Propagator const& propagator);
  // the seed of a pT3, pT5, T5 or T4 from its own state
  TCSeedOutcome tcHostSeed(uint32_t itc,
                           int typeSlot,
                           lst::LSTObjType type,
                           uint32_t seedIndex,
                           lst::SeedStateConst const& tcState,
                           lst::Params_TC::ArrayUxHits const& tcHits,
                           OTHits const& otHits,
                           TrackerGeometry const& tracker,
                           TrackerTopology const& topology,
                           MagneticField const& field,
                           Propagator const& propagator,
                           HostSeed& host);
  // the seed of pixel track seedIndex (a pLS, or the fallback of a pT3/pT5); false if the converter would make none
  bool pixelHostSeed(uint32_t itc,
                     uint32_t seedIndex,
                     bool isPLS,
                     lst::PixelSeedStatesConstView const& pixelStates,
                     MagneticField const& field,
                     Propagator const& propagator,
                     HostSeed& host);
  void checkInputSeeds(edm::EventID const& id,
                       lst::TrackCandidatesBaseHostCollection const& output,
                       std::vector<TrajectorySeed const*> const& inputSeeds,
                       TrajectorySeedCollection const& convertedPLSSeeds);
#endif
  void checkConvertedSeeds(TrajectorySeedCollection const& convertedSeeds,
                           SiPixelClusterCollectionNew const& pixelClusters,
                           edm::ProductID const& pixelClustersID,
                           Phase2TrackerCluster1DCollectionNew const& otClusters,
                           edm::ProductID const& otClustersID);

  // the host rechit behind a pLS slot: its hitsIT value is a pixel rechit SoA row or a pixel cluster index for a
  // pixel hit (pixelIndexIsSoARow_), and the LST OT row for an OT hit
  TrackingRecHit const* resolveSlot(bool isPixel, uint32_t value, OTHits const& otHits) const;
  // the condition of LSTOutputConverter for rebuilding a pLS seed without its OT hits (PR 297's
  // LSTOutputConverter.cc:199-204)
  bool dropsOTHits(std::span<TrackingRecHit const* const> hits) const;

  const edm::EDGetTokenT<lst::LSTInputHostCollection> lstInputToken_;
  const edm::EDGetTokenT<lst::LSTOTHits> lstOTHitsToken_;
  const edm::EDGetTokenT<lst::TrackCandidatesBaseHostCollection> lstOutputToken_;
  const edm::InputTag pixelSeedRefsTag_;
  const edm::EDGetTokenT<lst::LSTPixelSeedRefs> pixelSeedRefsToken_;
  const edm::InputTag pixelTrackHitsTag_;
  const edm::InputTag convertedSeedsTag_;
  const edm::EDGetTokenT<TrajectorySeedCollection> convertedSeedsToken_;
  const edm::EDGetTokenT<reco::TrackCollection> pixelTracksToken_;
  const edm::EDGetTokenT<SiPixelRecHitCollection> pixelRecHitsToken_;
  const edm::EDGetTokenT<std::vector<uint32_t>> pixelHitModuleStartToken_;
  const edm::EDGetTokenT<reco::TrackingRecHitHost> pixelRecHitsSoAToken_;
  const edm::EDGetTokenT<Phase2TrackerRecHit1DCollectionNew> otRecHitsToken_;
  const edm::EDGetTokenT<SiPixelClusterCollectionNew> pixelClustersToken_;
  const edm::EDGetTokenT<Phase2TrackerCluster1DCollectionNew> otClustersToken_;
  const edm::ESGetToken<TrackerGeometry, TrackerDigiGeometryRecord> geometryToken_;
  const edm::ESGetToken<TrackerTopology, TrackerTopologyRcd> topologyToken_;
  const edm::InputTag tcSeedStatesTag_;
  const edm::InputTag pixelSeedStatesTag_;
  const edm::InputTag convertedPLSSeedsTag_;
#ifdef LSTHITINDEXCHECKER_TC_SEED_STATES
  const edm::EDGetTokenT<lst::TCSeedStatesHostCollection> tcSeedStatesToken_;
#endif
#ifdef LSTHITINDEXCHECKER_SEEDS_FROM_STATES
  const edm::EDGetTokenT<lst::LSTPixelTrackHits> pixelTrackHitsToken_;
  const edm::EDGetTokenT<lst::PixelSeedStatesHostCollection> pixelSeedStatesToken_;
  const edm::EDGetTokenT<TrajectorySeedCollection> convertedPLSSeedsToken_;
  const edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> fieldToken_;
  const edm::ESGetToken<Propagator, TrackingComponentsRecord> propagatorToken_;
#endif
  const bool pixelIndexIsSoARow_;
  const bool produceSeeds_;
  const bool includeNonpLSTSs_;
  const bool dropOTHitsPurePLS_;
  const int maxITHitsToDropOTHitsPurePLS_;
  const bool seedsFromStates_;
  const bool checkSeedsFromStates_;
  const unsigned int maxMismatchesPerReason_;

  // output trees and their branch buffers; the module is an edm::one module, so these are touched serially
  TTree* countsTree_ = nullptr;
  TTree* mismatchesTree_ = nullptr;
  unsigned int run_ = 0;
  unsigned int lumi_ = 0;
  unsigned long long event_ = 0;
  std::array<unsigned int, kNCounters> eventCounts_{};
  std::array<float, 3> eventMaxDelta_{};
  unsigned int mismatchReason_ = 0;
  std::array<int64_t, 4> mismatchIndex_{};
  std::array<unsigned int, kNCounters> mismatchesWritten_{};

  // job totals for the summary
  std::array<unsigned long long, kNCounters> totals_{};
  std::array<float, 3> maxDelta_{};
  unsigned long long nEvents_ = 0;

  // per-event work buffers
  std::vector<TrackingRecHit const*> pixelByRow_;
  std::vector<TrackingRecHit const*> pixelByCluster_;
  std::vector<uint32_t> pixelRowOfCluster_;
  std::vector<uint32_t> pixelSoACharge_;
  std::vector<TrackingRecHit const*> otRecHitsFlat_;
  std::map<std::vector<uint64_t>, unsigned int> trackByKeys_;
  std::vector<std::vector<uint64_t>> trackKeys_;
  std::vector<int> pLSOfSeed_;
  std::vector<uint64_t> pLSLastSlotKey_;
  std::vector<SeedExpectation> expectations_;
  std::vector<std::vector<uint64_t>> convertedKeys_;
  ConverterHits converterHits_;
  // the TC seed-state rows of the event, decoded: status kOk, type, the raw stateHit, its pixel flag and index
  std::vector<char> tcStateOk_;
  std::vector<lst::LSTObjType> tcStateType_;
  std::vector<uint32_t> tcStateHit_;
  std::vector<char> tcStateHitIsPixel_;
  std::vector<uint32_t> tcStateHitIndex_;
  // the rechits of the fitted pixel tracks by seed index, and the seeds' hits for the comparison
  HitLists pixelTrackHits_;
  HitLists seedHitLists_;
  // the replay of the seeds from the stored states: the stable-sorted hit lists, the converter seed's hits, the
  // source of each candidate's expected seed (for the comparison with the LST input's seeds)
  ConverterHits stableHits_;
  std::vector<TrackingRecHit const*> convertedHits_;
  std::vector<uint8_t> hostSeedSource_;
  // the per-seed trees (LSTDumpTree.h), in BLF mode and with convertedPLSSeeds
  std::unique_ptr<DumpTree> hostSeedsTree_;
  std::unique_ptr<DumpTree> inputVsConverterTree_;
};

LSTHitIndexChecker::LSTHitIndexChecker(edm::ParameterSet const& iConfig)
    : lstInputToken_(consumes(iConfig.getParameter<edm::InputTag>("lstInput"))),
      lstOTHitsToken_(consumes(iConfig.getParameter<edm::InputTag>("lstInput"))),
      lstOutputToken_(consumes(iConfig.getParameter<edm::InputTag>("lstOutput"))),
      pixelSeedRefsTag_(iConfig.getParameter<edm::InputTag>("pixelSeedRefs")),
      pixelSeedRefsToken_(pixelSeedRefsTag_.label().empty() ? edm::EDGetTokenT<lst::LSTPixelSeedRefs>()
                                                            : consumes<lst::LSTPixelSeedRefs>(pixelSeedRefsTag_)),
      pixelTrackHitsTag_(iConfig.getParameter<edm::InputTag>("pixelTrackHits")),
      convertedSeedsTag_(iConfig.getParameter<edm::InputTag>("convertedSeeds")),
      convertedSeedsToken_(consumes(convertedSeedsTag_)),
      pixelTracksToken_(consumes(iConfig.getParameter<edm::InputTag>("pixelTracks"))),
      pixelRecHitsToken_(consumes(iConfig.getParameter<edm::InputTag>("pixelRecHits"))),
      pixelHitModuleStartToken_(consumes(iConfig.getParameter<edm::InputTag>("pixelRecHits"))),
      pixelRecHitsSoAToken_(consumes(iConfig.getParameter<edm::InputTag>("pixelRecHitsSoA"))),
      otRecHitsToken_(consumes(iConfig.getParameter<edm::InputTag>("otRecHits"))),
      pixelClustersToken_(consumes(iConfig.getParameter<edm::InputTag>("pixelClusters"))),
      otClustersToken_(consumes(iConfig.getParameter<edm::InputTag>("otClusters"))),
      geometryToken_(esConsumes()),
      topologyToken_(esConsumes()),
      tcSeedStatesTag_(iConfig.getParameter<edm::InputTag>("tcSeedStates")),
      pixelSeedStatesTag_(iConfig.getParameter<edm::InputTag>("pixelSeedStates")),
      convertedPLSSeedsTag_(iConfig.getParameter<edm::InputTag>("convertedPLSSeeds")),
#ifdef LSTHITINDEXCHECKER_TC_SEED_STATES
      tcSeedStatesToken_(tcSeedStatesTag_.label().empty()
                             ? edm::EDGetTokenT<lst::TCSeedStatesHostCollection>()
                             : consumes<lst::TCSeedStatesHostCollection>(tcSeedStatesTag_)),
#endif
#ifdef LSTHITINDEXCHECKER_SEEDS_FROM_STATES
      pixelTrackHitsToken_(pixelTrackHitsTag_.label().empty() ? edm::EDGetTokenT<lst::LSTPixelTrackHits>()
                                                              : consumes<lst::LSTPixelTrackHits>(pixelTrackHitsTag_)),
      pixelSeedStatesToken_(pixelSeedStatesTag_.label().empty()
                                ? edm::EDGetTokenT<lst::PixelSeedStatesHostCollection>()
                                : consumes<lst::PixelSeedStatesHostCollection>(pixelSeedStatesTag_)),
      convertedPLSSeedsToken_(convertedPLSSeedsTag_.label().empty()
                                  ? edm::EDGetTokenT<TrajectorySeedCollection>()
                                  : consumes<TrajectorySeedCollection>(convertedPLSSeedsTag_)),
      fieldToken_(iConfig.getParameter<bool>("seedsFromStates") && iConfig.getParameter<bool>("checkSeedsFromStates")
                      ? esConsumes<MagneticField, IdealMagneticFieldRecord>()
                      : edm::ESGetToken<MagneticField, IdealMagneticFieldRecord>()),
      propagatorToken_(
          iConfig.getParameter<bool>("seedsFromStates") && iConfig.getParameter<bool>("checkSeedsFromStates")
              ? esConsumes<Propagator, TrackingComponentsRecord>(iConfig.getParameter<edm::ESInputTag>("propagator"))
              : edm::ESGetToken<Propagator, TrackingComponentsRecord>()),
#endif
      pixelIndexIsSoARow_(iConfig.getParameter<bool>("pixelIndexIsSoARow")),
      produceSeeds_(iConfig.getParameter<bool>("produceSeeds")),
      includeNonpLSTSs_(iConfig.getParameter<bool>("includeNonpLSTSs")),
      dropOTHitsPurePLS_(iConfig.getParameter<bool>("dropOTHitsPurePLS")),
      maxITHitsToDropOTHitsPurePLS_(iConfig.getParameter<int>("maxITHitsToDropOTHitsPurePLS")),
      seedsFromStates_(iConfig.getParameter<bool>("seedsFromStates")),
      checkSeedsFromStates_(iConfig.getParameter<bool>("checkSeedsFromStates")),
      maxMismatchesPerReason_(iConfig.getParameter<unsigned int>("maxMismatchesPerReason")) {
  usesResource(TFileService::kSharedResource);
  if (pixelSeedRefsTag_.label().empty() && pixelTrackHitsTag_.label().empty())
    throw edm::Exception(edm::errors::Configuration, "LSTHitIndexChecker")
        << "pixelSeedRefs and pixelTrackHits are both empty: the rechits of the pixel tracks have no source";
#ifndef LSTHITINDEXCHECKER_TC_SEED_STATES
  if (!tcSeedStatesTag_.label().empty())
    throw edm::Exception(edm::errors::Configuration, "LSTHitIndexChecker")
        << "tcSeedStates is set (" << tcSeedStatesTag_.encode()
        << "), but this build has no seed-state product of the track candidates; leave it empty";
#endif
#ifdef LSTHITINDEXCHECKER_SEEDS_FROM_STATES
  if (seedsFromStates_ && checkSeedsFromStates_ &&
      (tcSeedStatesTag_.label().empty() || pixelSeedStatesTag_.label().empty() || pixelTrackHitsTag_.label().empty()))
    throw edm::Exception(edm::errors::Configuration, "LSTHitIndexChecker")
        << "seedsFromStates with checkSeedsFromStates needs tcSeedStates, pixelSeedStates and pixelTrackHits (the "
           "converter's inputs); addLSTChecks copies them from the converter";
  if (!convertedPLSSeedsTag_.label().empty() &&
      (!seedsFromStates_ || !checkSeedsFromStates_ || pixelSeedRefsTag_.label().empty()))
    throw edm::Exception(edm::errors::Configuration, "LSTHitIndexChecker")
        << "convertedPLSSeeds (" << convertedPLSSeedsTag_.encode()
        << ") is compared with the LST input's seeds: it needs seedsFromStates, checkSeedsFromStates and pixelSeedRefs";
#else
  if (!pixelTrackHitsTag_.label().empty() || !pixelSeedStatesTag_.label().empty() ||
      !convertedPLSSeedsTag_.label().empty() || seedsFromStates_)
    throw edm::Exception(edm::errors::Configuration, "LSTHitIndexChecker")
        << "pixelTrackHits, pixelSeedStates, convertedPLSSeeds or seedsFromStates is set, but this build has no "
           "products of the seeds made from the stored states; leave them empty and seedsFromStates false";
#endif
}

void LSTHitIndexChecker::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("lstInput", edm::InputTag("hltInputLST"))
      ->setComment("the LST input (its host copy on a GPU backend) and the LSTOTHits");
  desc.add<edm::InputTag>("lstOutput", edm::InputTag("hltLST"))->setComment("the LST track candidates");
  desc.add<edm::InputTag>("pixelSeedRefs", edm::InputTag("hltInputLST"))
      ->setComment(
          "the references to the pixel seeds the pLS seedIdx runs over (lst::LSTPixelSeedRefs of the LST input, as "
          "the converter reads them), in the same order; empty for a menu whose LST input makes no seeds (then "
          "pixelTrackHits must be set)");
  desc.add<edm::InputTag>("pixelTrackHits", edm::InputTag(""))
      ->setComment(
          "the rechits of the fitted pixel tracks by seed index (lst::LSTPixelTrackHits of the LST input); when set, "
          "they are the pixel tracks' hits of every check, compared with the pixel seeds' when those are set too; "
          "empty: the pixel seeds' hits");
  desc.add<edm::InputTag>("convertedSeeds", edm::InputTag("hltInitialStepTrajectorySeedsLST"))
      ->setComment("the seeds LSTOutputConverter made from the track candidates (its unnamed instance)");
  desc.add<edm::InputTag>("pixelTracks", edm::InputTag("hltPhase2PixelTracks"));
  desc.add<edm::InputTag>("pixelRecHits", edm::InputTag("hltSiPixelRecHits"))
      ->setComment("the pixel rechits and their per-module start rows in the pixel rechit SoA");
  desc.add<edm::InputTag>("pixelRecHitsSoA", edm::InputTag("hltPhase2SiPixelRecHitsSoA"));
  desc.add<edm::InputTag>("otRecHits", edm::InputTag("hltSiPhase2RecHits"));
  desc.add<edm::InputTag>("pixelClusters", edm::InputTag("hltSiPixelClusters"));
  desc.add<edm::InputTag>("otClusters", edm::InputTag("hltSiPhase2Clusters"));
  desc.add<bool>("pixelIndexIsSoARow", true)
      ->setComment(
          "true: hitsIT.idxs of a pixel hit is its row in the pixel rechit SoA (LST input built on the device); "
          "false: it is the pixel cluster index (LST input built on the host from seeds)");
  desc.add<bool>("produceSeeds", true)
      ->setComment("as configured in the converter of convertedSeeds; if false the candidate-seed match is skipped");
  desc.add<bool>("includeNonpLSTSs", true)->setComment("as configured in the converter of convertedSeeds");
  desc.add<bool>("dropOTHitsPurePLS", true)->setComment("as configured in the converter of convertedSeeds");
  desc.add<int>("maxITHitsToDropOTHitsPurePLS", 3)->setComment("as configured in the converter of convertedSeeds");
  desc.add<unsigned int>("maxMismatchesPerReason", 200)->setComment("rows of the mismatches tree per reason and job");
  desc.add<edm::InputTag>("tcSeedStates", edm::InputTag(""))
      ->setComment(
          "the seed-state product of the track candidates, whose state's hit is looked up in the converter's hit list; "
          "empty: no such check (addLSTChecks sets it when the LST producer makes the product)");
  desc.add<bool>("seedsFromStates", false)
      ->setComment(
          "as configured in the converter of convertedSeeds: its seeds are made from the stored states, and the "
          "candidate-seed match replays that (with checkSeedsFromStates) instead of the makeSeed lists");
  desc.add<bool>("checkSeedsFromStates", true)
      ->setComment(
          "with seedsFromStates: replay and check the converter's seeds; false: skip the candidate-seed match");
  desc.add<edm::InputTag>("pixelSeedStates", edm::InputTag(""))
      ->setComment("with seedsFromStates: the converter's pixelSeedStates");
  desc.add<edm::ESInputTag>("propagator", edm::ESInputTag("", "AnyDirectionAnalyticalPropagator"))
      ->setComment("with seedsFromStates: the converter's propagator");
  desc.add<edm::InputTag>("convertedPLSSeeds", edm::InputTag(""))
      ->setComment(
          "the converter's pLS seeds (instance pLSTSsLST), compared seed by seed with the LST input's seeds of "
          "pixelSeedRefs; needs seedsFromStates and pixelSeedRefs; empty: no such comparison");
  descriptions.addWithDefaultLabel(desc);
}

void LSTHitIndexChecker::beginJob() {
  edm::Service<TFileService> fs;
  countsTree_ = fs->make<TTree>("counts", "per-event counters");
  countsTree_->Branch("run", &run_, "run/i");
  countsTree_->Branch("lumi", &lumi_, "lumi/i");
  countsTree_->Branch("event", &event_, "event/l");
  for (auto const& info : kCounters) {
    std::string const branch(info.name);
    countsTree_->Branch(branch.c_str(), &eventCounts_[info.counter], (branch + "/i").c_str());
  }
  countsTree_->Branch("otMaxAbsDeltaX", &eventMaxDelta_[0], "otMaxAbsDeltaX/F");
  countsTree_->Branch("otMaxAbsDeltaY", &eventMaxDelta_[1], "otMaxAbsDeltaY/F");
  countsTree_->Branch("otMaxAbsDeltaZ", &eventMaxDelta_[2], "otMaxAbsDeltaZ/F");

  mismatchesTree_ = fs->make<TTree>("mismatches", "mismatch records: event, counter code and indices");
  mismatchesTree_->Branch("run", &run_, "run/i");
  mismatchesTree_->Branch("lumi", &lumi_, "lumi/i");
  mismatchesTree_->Branch("event", &event_, "event/l");
  mismatchesTree_->Branch("reason", &mismatchReason_, "reason/i");
  mismatchesTree_->Branch("index0", &mismatchIndex_[0], "index0/L");
  mismatchesTree_->Branch("index1", &mismatchIndex_[1], "index1/L");
  mismatchesTree_->Branch("index2", &mismatchIndex_[2], "index2/L");
  mismatchesTree_->Branch("index3", &mismatchIndex_[3], "index3/L");

  auto* reasons = fs->make<TTree>("reasons", "counter code, name and the meaning of index0..index3");
  unsigned int code = 0;
  std::string name, fields;
  reasons->Branch("code", &code, "code/i");
  reasons->Branch("name", &name);
  reasons->Branch("fields", &fields);
  for (auto const& info : kCounters) {
    code = info.counter;
    name = info.name;
    fields = info.fields;
    reasons->Fill();
  }
  // code, name and fields are locals: detach the tree from them
  reasons->ResetBranchAddresses();

  // the per-seed trees, with their "columns" tree as in the dump analyzers
  std::vector<DumpTree const*> trees;
  if (seedsFromStates_ && checkSeedsFromStates_ && produceSeeds_) {
    hostSeedsTree_ = std::make_unique<DumpTree>(
        *fs, treeName(convertedSeedsTag_) + "_hostSeeds", [](DumpTree& t) { hostSeedColumns(t, nullptr, nullptr); });
    trees.push_back(hostSeedsTree_.get());
  }
  if (!convertedPLSSeedsTag_.label().empty()) {
    inputVsConverterTree_ =
        std::make_unique<DumpTree>(*fs, treeName(convertedPLSSeedsTag_) + "_inputVsConverter", [](DumpTree& t) {
          inputVsConverterColumns(t, nullptr, nullptr, nullptr);
        });
    trees.push_back(inputVsConverterTree_.get());
  }
  if (!trees.empty()) {
    auto* columns = fs->make<TTree>("columns", "tree, column and C++ type of every dumped column");
    std::string treeColumn, column, ctype;
    columns->Branch("tree", &treeColumn);
    columns->Branch("column", &column);
    columns->Branch("ctype", &ctype);
    for (auto const* tree : trees)
      for (size_t icolumn = 0; icolumn < tree->columnNames().size(); ++icolumn) {
        treeColumn = tree->name();
        column = tree->columnNames()[icolumn];
        ctype = tree->columnTypes()[icolumn];
        columns->Fill();
      }
    // the branch buffers are locals: detach the tree from them
    columns->ResetBranchAddresses();
  }
}

void LSTHitIndexChecker::flag(Counter counter, int64_t index0, int64_t index1, int64_t index2, int64_t index3) {
  count(counter);
  if (mismatchesWritten_[counter] >= maxMismatchesPerReason_)
    return;
  ++mismatchesWritten_[counter];
  mismatchReason_ = counter;
  mismatchIndex_ = {{index0, index1, index2, index3}};
  mismatchesTree_->Fill();
}

TrackingRecHit const* LSTHitIndexChecker::resolveSlot(bool isPixel, uint32_t value, OTHits const& otHits) const {
  if (!isPixel)
    return value < otHits.size() ? otHits[value] : nullptr;
  auto const& byIndex = pixelIndexIsSoARow_ ? pixelByRow_ : pixelByCluster_;
  return value < byIndex.size() ? byIndex[value] : nullptr;
}

bool LSTHitIndexChecker::dropsOTHits(std::span<TrackingRecHit const* const> hits) const {
  if (!dropOTHitsPurePLS_ || hits.empty())
    return false;
  int nIT = 0;
  for (auto const* hit : hits)
    if (hit->geographicalId().subdetId() <= PixelSubdetector::PixelEndcap)
      ++nIT;
  return hits.back()->geographicalId().subdetId() > PixelSubdetector::PixelEndcap &&
         nIT <= maxITHitsToDropOTHitsPurePLS_;
}

void LSTHitIndexChecker::analyze(edm::Event const& iEvent, edm::EventSetup const& iSetup) {
  eventCounts_.fill(0);
  eventMaxDelta_.fill(0.f);
  run_ = iEvent.id().run();
  lumi_ = iEvent.id().luminosityBlock();
  event_ = iEvent.id().event();
  ++nEvents_;

  auto const lstInput = iEvent.getHandle(lstInputToken_);
  auto const lstOTHits = iEvent.getHandle(lstOTHitsToken_);
  auto const lstOutput = iEvent.getHandle(lstOutputToken_);
  auto const convertedSeeds = iEvent.getHandle(convertedSeedsToken_);
  auto const pixelTracks = iEvent.getHandle(pixelTracksToken_);
  auto const pixelRecHits = iEvent.getHandle(pixelRecHitsToken_);
  auto const pixelHitModuleStart = iEvent.getHandle(pixelHitModuleStartToken_);
  auto const pixelRecHitsSoA = iEvent.getHandle(pixelRecHitsSoAToken_);
  auto const otRecHits = iEvent.getHandle(otRecHitsToken_);
  auto const pixelClusters = iEvent.getHandle(pixelClustersToken_);
  auto const otClusters = iEvent.getHandle(otClustersToken_);

  // the pixel seeds in the order the pLS seedIdx runs over them: the references of the LST input, dereferenced as
  // LSTOutputConverter does
  std::vector<TrajectorySeed const*> pixelSeeds;
  std::vector<std::string> missingSeeds;
  if (!pixelSeedRefsToken_.isUninitialized()) {
    auto const seedRefs = iEvent.getHandle(pixelSeedRefsToken_);
    if (seedRefs.isValid()) {
      pixelSeeds.reserve(seedRefs->seeds.size());
      for (auto const& seed : seedRefs->seeds)
        pixelSeeds.push_back(&*seed);
    } else {
      missingSeeds.push_back(pixelSeedRefsTag_.encode());
    }
  }

  // the products of the checks of the seeds made from the stored states, when configured
  std::vector<uint32_t> const* pointerOffsets = nullptr;
  std::vector<TrackingRecHit const*> const* pointerHits = nullptr;
  bool pointersPresent = true, pixelStatesPresent = true, convertedPLSPresent = true;
#ifdef LSTHITINDEXCHECKER_SEEDS_FROM_STATES
  edm::Handle<lst::LSTPixelTrackHits> pixelTrackHits;
  edm::Handle<lst::PixelSeedStatesHostCollection> pixelSeedStates;
  edm::Handle<TrajectorySeedCollection> convertedPLSSeeds;
  if (!pixelTrackHitsToken_.isUninitialized()) {
    pixelTrackHits = iEvent.getHandle(pixelTrackHitsToken_);
    pointersPresent = pixelTrackHits.isValid();
    if (pointersPresent) {
      pointerOffsets = &pixelTrackHits->offsets;
      pointerHits = &pixelTrackHits->hits;
    }
  }
  const bool replaySeeds = seedsFromStates_ && checkSeedsFromStates_;
  if (replaySeeds) {
    pixelSeedStates = iEvent.getHandle(pixelSeedStatesToken_);
    pixelStatesPresent = pixelSeedStates.isValid();
  }
  if (!convertedPLSSeedsToken_.isUninitialized()) {
    convertedPLSSeeds = iEvent.getHandle(convertedPLSSeedsToken_);
    convertedPLSPresent = convertedPLSSeeds.isValid();
  }
#endif

  std::vector<std::pair<Counter, bool>> required{{{kMissingLSTOTHits, lstOTHits.isValid()},
                                                  {kMissingPixelSeeds, missingSeeds.empty()},
                                                  {kMissingConvertedSeeds, convertedSeeds.isValid()},
                                                  {kMissingPixelTracks, pixelTracks.isValid()},
                                                  {kMissingPixelRecHits, pixelRecHits.isValid()},
                                                  {kMissingPixelHitModuleStart, pixelHitModuleStart.isValid()},
                                                  {kMissingPixelRecHitsSoA, pixelRecHitsSoA.isValid()},
                                                  {kMissingOTRecHits, otRecHits.isValid()},
                                                  {kMissingPixelClusters, pixelClusters.isValid()},
                                                  {kMissingOTClusters, otClusters.isValid()},
                                                  {kMissingLSTOutput, lstOutput.isValid()},
                                                  {kMissingPixelTrackHits, pointersPresent},
                                                  {kMissingPixelSeedStates, pixelStatesPresent},
                                                  {kMissingConvertedPLSSeeds, convertedPLSPresent}}};
  if (!lstInput.isValid() || !lstOutput.isValid()) {
    // the event did not reach tracking: count what is missing, check nothing
    if (!lstInput.isValid())
      count(kMissingLSTInput);
    for (auto const& [counter, present] : required)
      if (!present)
        count(counter);
  } else {
    std::ostringstream missing;
    for (auto const& [counter, present] : required)
      if (!present)
        missing << " " << kCounters[counter].name;
    for (auto const& tag : missingSeeds)
      missing << " (pixel seeds " << tag << ")";
    if (!missing.str().empty())
      throw edm::Exception(edm::errors::ProductNotFound, "LSTHitIndexChecker")
          << "the LST input and output are in the event, but inputs the checks need are not:" << missing.str()
          << ". Configure the checker with the labels of this menu (addLSTChecks copies them from the converter).";

    auto const& tracker = iSetup.getData(geometryToken_);
    auto const& topology = iSetup.getData(topologyToken_);

    // the seed states of the track candidates, decoded into plain columns; a missing product is counted, and is an
    // error when the converter's seeds are replayed from them
    bool haveTCStates = false;
#ifdef LSTHITINDEXCHECKER_TC_SEED_STATES
    edm::Handle<lst::TCSeedStatesHostCollection> tcSeedStates;
    if (!tcSeedStatesToken_.isUninitialized()) {
      tcSeedStates = iEvent.getHandle(tcSeedStatesToken_);
      if (tcSeedStates.isValid()) {
        haveTCStates = true;
        auto const state = tcSeedStates->const_view().state();
        const uint32_t nRows = state.metadata().size();
        tcStateOk_.resize(nRows);
        tcStateType_.resize(nRows);
        tcStateHit_.resize(nRows);
        tcStateHitIsPixel_.resize(nRows);
        tcStateHitIndex_.resize(nRows);
        for (uint32_t row = 0; row < nRows; ++row) {
          tcStateOk_[row] = state.status()[row] == static_cast<uint8_t>(lst::SeedStateStatus::kOk);
          tcStateType_[row] = state.type()[row];
          tcStateHit_[row] = state.stateHit()[row];
          tcStateHitIsPixel_[row] = lst::stateHitIsPixel(tcStateHit_[row]);
          tcStateHitIndex_[row] = lst::stateHitIndex(tcStateHit_[row]);
        }
      } else {
        count(kMissingTCSeedStates);
        if (seedsFromStates_ && checkSeedsFromStates_)
          throw edm::Exception(edm::errors::ProductNotFound, "LSTHitIndexChecker")
              << "the seed states of the track candidates (" << tcSeedStatesTag_.encode()
              << ") are missing, and the converter makes its seeds from them";
      }
    }
#endif

    buildPixelMaps(*pixelRecHits, *pixelHitModuleStart, *pixelRecHitsSoA, *pixelClusters, pixelClusters.id());
    checkOTRows(*lstInput, lstOTHits->hits, *otRecHits, otClusters.id(), tracker);
    buildTrackMap(*pixelTracks);
    buildPixelTrackHits(pointerOffsets, pointerHits, pixelSeeds);
    checkPixelSegments(*lstInput, lstOTHits->hits, pixelSeeds);
    checkTrackCandidates(*lstOutput, *lstInput, lstOTHits->hits, *convertedSeeds, tracker, topology, haveTCStates);
#ifdef LSTHITINDEXCHECKER_SEEDS_FROM_STATES
    if (replaySeeds && produceSeeds_) {
      checkSeedsFromStates(iEvent.id(),
                           *lstOutput,
                           lstOTHits->hits,
                           *convertedSeeds,
                           tcSeedStates->const_view().state(),
                           pixelSeedStates->const_view(),
                           tracker,
                           topology,
                           iSetup.getData(fieldToken_),
                           iSetup.getData(propagatorToken_));
      if (convertedPLSSeeds.isValid())
        checkInputSeeds(iEvent.id(), *lstOutput, pixelSeeds, *convertedPLSSeeds);
    }
#endif
    checkConvertedSeeds(*convertedSeeds, *pixelClusters, pixelClusters.id(), *otClusters, otClusters.id());
  }

  for (unsigned int counter = 0; counter < kNCounters; ++counter)
    totals_[counter] += eventCounts_[counter];
  for (unsigned int coordinate = 0; coordinate < 3; ++coordinate)
    maxDelta_[coordinate] = std::max(maxDelta_[coordinate], eventMaxDelta_[coordinate]);
  countsTree_->Fill();
}

// The row of each pixel rechit in the pixel rechit SoA, as PixelTrackProducerFromSoAAlpaka.cc:247-258 computes it:
// the module's first row plus the cluster's index in the module before the legacy clusters were re-sorted. That
// formula is also the one SiPixelRecHitFromSoAAlpaka.cc:114,144-146 uses to build each legacy rechit, so what is
// compared here falls in two groups.
//  - Not independent of the formula, zero by construction: the local position and error (the legacy rechit copies
//    them from the SoA row the formula selects, as floats) and the product's module starts. They show that the
//    checker reads the same SoA as the converter and that nothing corrupted the product, not that the row is right.
//  - Independent of the formula: the detector index (the host geometry index of the cluster's detector against the
//    module the GPU stored in that row) establishes that the row lies in the right module, and the charge
//    (the 24-bit sum of the digi ADCs of the row, PixelRecHits.h:159,188, against the sum of the ADCs of the cluster
//    the legacy rechit points to, SiPixelCluster.h:148-154) establishes that the row within the module holds that
//    cluster's digis. The charge check cannot tell apart two clusters of one module with the same charge, so it
//    detects a wrong row statistically and does not prove a row right.
// The charges are expected to be exactly equal: both sides sum the same uint16 digi ADCs (digis[i].adc() in the rechit
// kernel, digisView[i].adc() in SiPixelDigisClustersFromSoAAlpaka.cc:251), the kernel accumulates them in an int32
// before the pixmx cap, which is applied only to the edge-pixel sums (PixelRecHits.h:159-168), and the legacy cluster
// stores them unclamped. The only departures are a cluster of more than 256 digis, whose surplus the legacy
// accumulator drops (PixelClusterizerBase.h:24,49-51, the return value is ignored at
// SiPixelDigisClustersFromSoAAlpaka.cc:251), and a charge of 2^24 or more, which the 24-bit field wraps
// (SiPixelHitStatus.h); either would be flagged and is worth knowing about.
// The cluster sizes are not compared: clusterSizeX and clusterSizeY of the SoA hold the CPE's internal size (eight
// times the span plus edge terms, clipped, negated for a cluster at a module edge, pixelCPEforDevice.h:200-227,
// PixelRecHits.h:197-198), not the pixel span of the legacy cluster.
void LSTHitIndexChecker::buildPixelMaps(SiPixelRecHitCollection const& recHits,
                                        std::vector<uint32_t> const& hitModuleStart,
                                        reco::TrackingRecHitHost const& recHitsSoA,
                                        SiPixelClusterCollectionNew const& clusters,
                                        edm::ProductID const& clustersID) {
  count(kRanPixelRowCheck);
  pixelByRow_.assign(recHitsSoA.nHits(), nullptr);
  pixelByCluster_.assign(clusters.dataSize(), nullptr);
  pixelRowOfCluster_.assign(clusters.dataSize(), kNoRow);
  pixelSoACharge_.assign(recHitsSoA.nHits(), 0);

  // SiPixelRecHitFromSoAAlpaka copies the SoA's module starts into its product (one entry more, read past the end
  // of the SoA column, SiPixelRecHitFromSoAAlpaka.cc:79-91, so only the common entries are compared); an empty
  // product means no hits
  auto const modules = recHitsSoA.const_view().hitModules();
  auto const soaHits = recHitsSoA.const_view().trackingHits();
  for (uint32_t row = 0; row < pixelSoACharge_.size(); ++row)
    pixelSoACharge_[row] = soaHits[row].chargeAndStatus().charge;
  const uint32_t nCompared = std::min<uint32_t>(modules.metadata().size(), hitModuleStart.size());
  for (uint32_t module = 0; module < nCompared; ++module)
    if (modules[module].moduleStart() != hitModuleStart[module])
      flag(kPixelModuleStartMismatch, module, modules[module].moduleStart(), hitModuleStart[module]);

  for (auto const& detSet : recHits) {
    for (auto const& hit : detSet) {
      count(kPixelRecHits);
      auto const& ref = hit.firstClusterRef();
      const uint32_t clusterIndex = ref.index();
      if (ref.id() != clustersID)
        flag(kPixelRecHitClusterProductMismatch, clusterIndex);
      const int detIndex = hit.det()->index();
      uint32_t row = kNoRow;
      if (detIndex >= 0 && static_cast<uint32_t>(detIndex) < hitModuleStart.size())
        row = hitModuleStart[detIndex] + ref.pixelCluster().originalId();
      if (row >= pixelByRow_.size()) {
        flag(kPixelRecHitRowOutOfRange, clusterIndex, detIndex, row == kNoRow ? -1 : int64_t(row));
      } else {
        if (pixelByRow_[row] != nullptr)
          flag(kPixelRecHitRowCollision, row, clusterIndex);
        else
          pixelByRow_[row] = &hit;
        if (row != clusterIndex)
          count(kPixelRecHitRowNeqCluster);
        auto const soaHit = soaHits[row];
        const int soaDetIndex = soaHit.detectorIndex();
        if (soaDetIndex != detIndex)
          flag(kPixelRecHitDetIndexMismatch, row, detIndex, soaDetIndex);
        if (!sameBits(hit.localPosition().x(), soaHit.xLocal()) || !sameBits(hit.localPosition().y(), soaHit.yLocal()))
          flag(kPixelRecHitLocalPositionMismatch, row, clusterIndex);
        auto const error = hit.localPositionError();
        if (!sameBits(error.xx(), soaHit.xerrLocal()) || !sameBits(error.xy(), 0.f) ||
            !sameBits(error.yy(), soaHit.yerrLocal()))
          flag(kPixelRecHitLocalErrorMismatch, row, clusterIndex);
        const int clusterCharge = hit.cluster()->charge();
        if (int64_t(pixelSoACharge_[row]) != int64_t(clusterCharge))
          flag(kPixelRecHitChargeMismatch, row, pixelSoACharge_[row], clusterCharge);
      }
      if (clusterIndex >= pixelByCluster_.size()) {
        pixelByCluster_.resize(clusterIndex + 1, nullptr);
        pixelRowOfCluster_.resize(clusterIndex + 1, kNoRow);
      }
      pixelByCluster_[clusterIndex] = &hit;
      pixelRowOfCluster_[clusterIndex] = row;
    }
  }
}

// OT row ih of the LST input is LSTOTHits[ih], the ih-th OT rechit, whose cluster index is ih
// (device-built input: LSTInputDeviceProducer.cc:181-191, LSTInputDeviceKernels.dev.cc:343-359)
void LSTHitIndexChecker::checkOTRows(lst::LSTInputHostCollection const& input,
                                     OTHits const& otHits,
                                     Phase2TrackerRecHit1DCollectionNew const& otRecHits,
                                     edm::ProductID const& otClustersID,
                                     TrackerGeometry const& tracker) {
  count(kRanOTRowCheck);
  auto const hits = input.const_view().hits();
  const uint32_t nHitsOT = hits.nHitsOT();
  otRecHitsFlat_.clear();
  otRecHitsFlat_.reserve(otRecHits.dataSize());
  for (auto const& detSet : otRecHits)
    for (auto const& hit : detSet)
      otRecHitsFlat_.push_back(&hit);
  if (otHits.size() != nHitsOT || otRecHitsFlat_.size() != nHitsOT || nHitsOT > uint32_t(hits.metadata().size()))
    flag(kOTRowsSizeMismatch, nHitsOT, otHits.size(), otRecHitsFlat_.size(), hits.metadata().size());
  count(kOTRows, nHitsOT);

  const uint32_t nChecked = std::min<uint32_t>({nHitsOT, uint32_t(otHits.size()), uint32_t(hits.metadata().size())});
  for (uint32_t ih = 0; ih < nChecked; ++ih) {
    auto const* hit = dynamic_cast<Phase2TrackerRecHit1D const*>(otHits[ih]);
    if (hit == nullptr || !hit->firstClusterRef().isPhase2()) {
      flag(kOTRowNotPhase2Hit, ih);
      continue;
    }
    if (ih >= otRecHitsFlat_.size() || otRecHitsFlat_[ih] != otHits[ih])
      flag(kOTRowNotInOTRecHits, ih);
    auto const& ref = hit->firstClusterRef();
    if (ref.index() != ih)
      flag(kOTRowClusterIndexMismatch, ih, ref.index());
    const uint32_t detId = hit->geographicalId().rawId();
    if (detId != hits.detid()[ih])
      flag(kOTRowDetIdMismatch, ih, detId, hits.detid()[ih]);
    if (ref.id() != otClustersID)
      flag(kOTRowClusterProductMismatch, ih, ref.index());
    auto const* det = tracker.idToDet(hit->geographicalId());
    if (det == nullptr)
      continue;
    auto const global = det->surface().toGlobal(hit->localPosition());
    const std::array<float, 3> soa{{hits.xs()[ih], hits.ys()[ih], hits.zs()[ih]}};
    const std::array<float, 3> host{{global.x(), global.y(), global.z()}};
    bool finite = true;
    for (int coordinate = 0; coordinate < 3; ++coordinate)
      finite &= std::isfinite(soa[coordinate]) && std::isfinite(host[coordinate]);
    if (!finite) {
      flag(kOTRowNonFinitePosition, ih);
      continue;
    }
    for (int coordinate = 0; coordinate < 3; ++coordinate)
      eventMaxDelta_[coordinate] = std::max(eventMaxDelta_[coordinate], std::abs(soa[coordinate] - host[coordinate]));
  }
}

// the pixel tracks by the set of their hits, to find the track of a pixel seed whatever the seed's hit order
void LSTHitIndexChecker::buildTrackMap(reco::TrackCollection const& tracks) {
  trackByKeys_.clear();
  trackKeys_.resize(tracks.size());
  std::vector<uint64_t> sorted;
  for (unsigned int itrack = 0; itrack < tracks.size(); ++itrack) {
    auto const& track = tracks[itrack];
    auto& keys = trackKeys_[itrack];
    keys.clear();
    for (unsigned int ihit = 0; ihit < track.recHitsSize(); ++ihit) {
      auto const& ref = track.recHit(ihit);
      if (ref.isNull() || !ref.isAvailable() || !ref->isValid()) {
        flag(kPixelTrackHitInvalid, itrack, ihit);
        keys.push_back(kNoKey);
      } else {
        keys.push_back(hitKey(*ref));
      }
    }
    sorted = keys;
    std::sort(sorted.begin(), sorted.end());
    trackByKeys_.emplace(sorted, itrack);
  }
}

// The rechits of the fitted pixel tracks by seed index: the pointer product when it is read, else the pixel seeds'
// hits. With both, the two must be the same tracks with the same hits (detId and cluster) in the same order. Offsets
// that are not consistent are flagged and the seeds' hits used if there are seeds (else there are no tracks).
void LSTHitIndexChecker::buildPixelTrackHits(std::vector<uint32_t> const* offsets,
                                             std::vector<TrackingRecHit const*> const* hits,
                                             std::vector<TrajectorySeed const*> const& seeds) {
  seedHitLists_.clear();
  for (auto const* seed : seeds)
    seedHitLists_.appendSeed(*seed);
  if (offsets == nullptr) {
    pixelTrackHits_ = seedHitLists_;
    return;
  }
  if (!pixelTrackHits_.fromOffsets(*offsets, *hits)) {
    flag(kPixelTrackHitsInconsistent,
         offsets->size(),
         offsets->empty() ? -1 : int64_t(offsets->front()),
         offsets->empty() ? -1 : int64_t(offsets->back()),
         hits->size());
    pixelTrackHits_ = seedHitLists_;
    return;
  }
  if (pixelSeedRefsToken_.isUninitialized())
    return;
  count(kRanPixelHitsVsSeedsCheck);
  if (pixelTrackHits_.size() != seedHitLists_.size())
    flag(kPixelHitsVsSeedsCountMismatch, pixelTrackHits_.size(), seedHitLists_.size());
  for (uint32_t i = 0; i < std::min(pixelTrackHits_.size(), seedHitLists_.size()); ++i)
    if (!sameHitList(pixelTrackHits_[i], seedHitLists_[i]))
      flag(kPixelHitsVsSeedsHitMismatch, i, pixelTrackHits_[i].size(), seedHitLists_[i].size());
}

// pLS p: its pixel track's rechits (seedIdx), its seed when the pixel seeds are read, its pixel track, and its hit
// slots. Slot s holds hit pixelSegmentHitOfSlot(s, nSlots, nHits) of the track (PixelSegmentParameters.h:87-92,
// LSTInputDeviceKernels.dev.cc:277-283).
void LSTHitIndexChecker::checkPixelSegments(lst::LSTInputHostCollection const& input,
                                            OTHits const& otHits,
                                            std::vector<TrajectorySeed const*> const& seeds) {
  count(kRanPLSCheck);
  if (seeds.empty() && pixelSeedRefsToken_.isUninitialized())
    count(kPLSSeedStateNotChecked);
  const uint32_t nTracks = pixelTrackHits_.size();
  auto const view = input.const_view();
  auto const hits = view.hits();
  auto const hitsIT = view.hitsIT();
  auto const segments = view.pixelSeeds();
  const uint32_t nHitsOT = hits.nHitsOT();
  const uint32_t nRows = hits.metadata().size();
  const uint32_t nITRows = hitsIT.metadata().size();
  const uint32_t nPLS = segments.metadata().size();
  pLSOfSeed_.assign(nTracks, -1);
  pLSLastSlotKey_.assign(nPLS, kNoKey);
  count(kPLS, nPLS);

  std::span<TrackingRecHit const* const> seedHits;
  std::vector<uint64_t> sortedKeys;
  for (uint32_t pls = 0; pls < nPLS; ++pls) {
    const uint32_t firstHit = segments.firstHit()[pls];
    const uint32_t nHits = segments.nHits()[pls];
    const uint32_t seedIdx = segments.seedIdx()[pls];
    const uint32_t hitDetBits = segments.hitDetBits()[pls];
    const uint32_t nSlots = std::min(nHits, lst::kMaxPLSHitsInHitsSoA);
    if (nHits < 3 || firstHit < nHitsOT || firstHit + nSlots > nRows || firstHit - nHitsOT + nSlots > nITRows) {
      flag(kPLSHitRangeInvalid, pls, firstHit, nHits, nHitsOT);
      continue;
    }

    bool haveTrack = false;
    if (seedIdx < nTracks) {
      haveTrack = true;
      if (pLSOfSeed_[seedIdx] >= 0)
        flag(kPLSDuplicateSeedIdx, pls, seedIdx, pLSOfSeed_[seedIdx]);
      else
        pLSOfSeed_[seedIdx] = pls;
    } else {
      flag(kPLSSeedIdxOutOfRange, pls, seedIdx, nTracks);
    }
    seedHits = haveTrack ? pixelTrackHits_[seedIdx] : std::span<TrackingRecHit const* const>();
    TrajectorySeed const* seed = seedIdx < seeds.size() ? seeds[seedIdx] : nullptr;
    std::vector<uint64_t> const* trackKeys = nullptr;
    if (haveTrack) {
      if (seedHits.size() != nHits)
        flag(kPLSSeedNHitsMismatch, pls, seedIdx, nHits, seedHits.size());
      if (seedHits.size() > lst::kMaxPLSHitsInHitsSoA)
        count(kPLSSeedMoreThan4Hits);
      if (seedHits.size() > static_cast<size_t>(mkfit::TrackBase::Status::kMaxSeedHits))
        flag(kPLSSeedMoreThanMkFitMax, pls, seedIdx, seedHits.size());
      if (seed != nullptr && !seedHits.empty() &&
          seed->startingState().detId() != seedHits.back()->geographicalId().rawId())
        flag(kPLSSeedStateNotOnLastHit,
             pls,
             seedIdx,
             seed->startingState().detId(),
             seedHits.back()->geographicalId().rawId());
      if (dropsOTHits(seedHits))
        count(kPLSDropOTHitsCandidate);
      // hitDetBits: bit b flags as OT the seed hit pixelSegmentHitOfSlot(b, min(nHits, 8), nHits)
      const uint32_t nBits = std::min(nHits, lst::kMaxPLSHitBitsInHitsSoA);
      for (uint32_t bit = 0; bit < nBits; ++bit) {
        const uint32_t ihit = lst::pixelSegmentHitOfSlot(bit, nBits, nHits);
        if (ihit >= seedHits.size())
          continue;
        const bool isOT = keyKind(hitKey(*seedHits[ihit])) == kKindOT;
        if (((hitDetBits >> bit) & 1) != uint32_t(isOT))
          flag(kPLSHitDetBitsMismatch, pls, bit, ihit, hitDetBits);
      }
      sortedKeys.clear();
      for (auto const* hit : seedHits)
        sortedKeys.push_back(hitKey(*hit));
      std::sort(sortedKeys.begin(), sortedKeys.end());
      auto const track = trackByKeys_.find(sortedKeys);
      if (track == trackByKeys_.end()) {
        flag(kPLSNoPixelTrack, pls, seedIdx);
      } else {
        trackKeys = &trackKeys_[track->second];
        if (trackKeys->size() != nHits)
          flag(kPLSTrackNHitsMismatch, pls, track->second, nHits, trackKeys->size());
      }
    }

    for (uint32_t slot = 0; slot < nSlots; ++slot) {
      const uint32_t row = firstHit + slot;
      const uint32_t value = hitsIT.idxs()[row - nHitsOT];
      const uint32_t ihit = lst::pixelSegmentHitOfSlot(slot, nSlots, nHits);
      const bool isPixel = hits.detid()[row] == lst::kPixelModuleId;
      count(isPixel ? kPixelSlots : kOTSlots);
      auto const* hit = resolveSlot(isPixel, value, otHits);
      const uint64_t key = hit == nullptr ? kNoKey : hitKey(*hit);
      if (key == kNoKey) {
        flag(isPixel ? kPixelSlotUnresolved : kOTSlotUnresolved, pls, slot, value);
        continue;
      }
      const uint32_t detId = hit->geographicalId().rawId();
      if (isPixel) {
        const int64_t clusterIndex = keyIndex(key);
        if (clusterIndex < int64_t(pixelRowOfCluster_.size()) && pixelRowOfCluster_[clusterIndex] != clusterIndex)
          count(kPixelSlotRowNeqCluster);
        // the SoA row of the slot's hit against its legacy cluster, as for the pixel rechits in buildPixelMaps
        uint32_t soaRow = value;
        if (!pixelIndexIsSoARow_)
          soaRow = clusterIndex < int64_t(pixelRowOfCluster_.size()) ? pixelRowOfCluster_[clusterIndex] : kNoRow;
        auto const* pixelHit = dynamic_cast<SiPixelRecHit const*>(hit);
        if (pixelHit != nullptr && soaRow < pixelSoACharge_.size()) {
          const int clusterCharge = pixelHit->cluster()->charge();
          if (int64_t(pixelSoACharge_[soaRow]) != int64_t(clusterCharge))
            flag(kPixelSlotChargeMismatch, soaRow, pixelSoACharge_[soaRow], clusterCharge, pls);
        }
      } else if (detId != hits.detid()[row]) {
        flag(kOTSlotDetIdMismatch, pls, slot, value, hits.detid()[row]);
      }
      if (slot + 1 == nSlots)
        pLSLastSlotKey_[pls] = key;

      if (ihit < seedHits.size()) {
        const uint64_t seedKey = hitKey(*seedHits[ihit]);
        if (keyKind(seedKey) != keyKind(key))
          flag(isPixel ? kPixelSlotSeedHitNotPixel : kOTSlotSeedHitNotOT, pls, slot, ihit, value);
        else if (seedKey != key || seedHits[ihit]->geographicalId().rawId() != detId)
          flag(isPixel ? kPixelSlotVsSeedMismatch : kOTSlotVsSeedMismatch, pls, slot, value, keyIndex(seedKey));
      }
      if (trackKeys != nullptr) {
        if (ihit >= trackKeys->size() || (*trackKeys)[ihit] != key)
          flag(isPixel ? kPixelSlotVsTrackHitMismatch : kOTSlotVsTrackHitMismatch,
               pls,
               slot,
               value,
               ihit < trackKeys->size() ? keyIndex((*trackKeys)[ihit]) : -1);
        if (std::find(trackKeys->begin(), trackKeys->end(), key) == trackKeys->end())
          flag(isPixel ? kPixelSlotNotInTrack : kOTSlotNotInTrack, pls, slot, value);
      }
      if (slot + 1 == nSlots && !seedHits.empty()) {
        auto const* last = seedHits.back();
        if (hitKey(*last) != key || last->geographicalId().rawId() != detId)
          flag(kPLSLastSlotNotSeedLastHit, pls, seedIdx, value, keyIndex(hitKey(*last)));
      }
    }
  }
}

// Track candidates: their hit slots, and what LSTOutputConverter::produce (PR 297's LSTOutputConverter.cc:193-328)
// emits for each, replayed in its loop order. The converter emits one seed per pLS, one per pT3/pT5 when
// includeNonpLSTSs (the pixel seed itself if makeSeed fails, :299 of that file), and one per T5/T4 unless makeSeed
// fails (:288-293 of that file); with
// produceSeeds = false it emits the T5/T4 seeds only, and the match is skipped. A converter that makes its seeds from
// the stored states (seedsFromStates) is matched by checkSeedsFromStates instead (or skipped, counted, without
// checkSeedsFromStates); the expectations built here still give the counts of the hit lists.
void LSTHitIndexChecker::checkTrackCandidates(lst::TrackCandidatesBaseHostCollection const& output,
                                              lst::LSTInputHostCollection const& input,
                                              OTHits const& otHits,
                                              TrajectorySeedCollection const& convertedSeeds,
                                              TrackerGeometry const& tracker,
                                              TrackerTopology const& topology,
                                              bool haveTCStates) {
  count(kRanTCSlotCheck);
  auto const candidates = output.const_view();
  auto const inputView = input.const_view();
  auto const hits = inputView.hits();
  auto const hitsIT = inputView.hitsIT();
  auto const segments = inputView.pixelSeeds();
  const uint32_t nHitsOT = hits.nHitsOT();
  uint32_t nCandidates = candidates.nTrackCandidates();
  if (nCandidates > uint32_t(candidates.metadata().size())) {
    flag(kTCCountExceedsCapacity, nCandidates, candidates.metadata().size());
    nCandidates = candidates.metadata().size();
  }

  if (haveTCStates) {
    count(kRanTCStateCheck);
    if (tcStateOk_.size() != nCandidates)
      flag(kTCStateRowsMismatch, nCandidates, tcStateOk_.size());
  }

  constexpr int kOTFirstLayerSlot = lst::Params_TC::kPixelLayerSlots;
  constexpr uint32_t kOTBit = 1u << 31;  // the OT flag of a packed pLS hit index (RecoTracker/LSTCore/src/alpaka/Hit.h)
  expectations_.assign(nCandidates, SeedExpectation{});
  std::vector<TrackingRecHit const*> recHits;
  for (uint32_t itc = 0; itc < nCandidates; ++itc) {
    auto& expected = expectations_[itc];
    const auto type = candidates.trackCandidateType()[itc];
    const int typeSlot = typeIndex(type);
    if (typeSlot < 0) {
      flag(kTCUnknownType, itc, int(type));
      continue;
    }
    expected.typeSlot = typeSlot;
    count(kTCByType[typeSlot]);
    const bool isT5orT4 = typeSlot == kTypeT5 || typeSlot == kTypeT4;
    const bool isPLS = typeSlot == kTypepLS;
    auto const& tcHits = candidates.hitIndices()[itc];

    // the OT slots: raw LST OT rows, the highest filled slot is the outermost GPU layer
    for (int layerSlot = kOTFirstLayerSlot; layerSlot < lst::Params_TC::kLayers; ++layerSlot)
      for (int hitSlot = 0; hitSlot < lst::Params_TC::kHitsPerLayer; ++hitSlot) {
        const uint32_t value = tcHits[layerSlot][hitSlot];
        if (value == lst::kTCEmptyHitIdx)
          continue;
        count(kTCOTHits);
        if (value >= nHitsOT || value >= otHits.size())
          flag(kTCOTSlotOutOfRange, itc, layerSlot, hitSlot, value);
        else if (hitSlot == 0)
          expected.topLayerSlot = layerSlot;
      }
    if (!isPLS && expected.topLayerSlot < 0)
      count(kTCNoOTHits);

    // the pixel slots: the pLS hits of the candidate's pixel seed, packed for a pLS, raw LST rows for a pT3/pT5
    // (TrackCandidate.h:52-55 and the pLS mini-doublets of Segment.h:1255-1325); empty for a T5/T4
    const uint32_t seedIndex = candidates.pixelSeedIndex()[itc];
    std::span<TrackingRecHit const* const> pixelHits;
    if (isT5orT4) {
      for (int layerSlot = 0; layerSlot < kOTFirstLayerSlot; ++layerSlot)
        for (int hitSlot = 0; hitSlot < lst::Params_TC::kHitsPerLayer; ++hitSlot)
          if (tcHits[layerSlot][hitSlot] != lst::kTCEmptyHitIdx)
            flag(kTCPixelSlotMismatch,
                 itc,
                 layerSlot * lst::Params_TC::kHitsPerLayer + hitSlot,
                 tcHits[layerSlot][hitSlot],
                 lst::kTCEmptyHitIdx);
    } else {
      if (seedIndex >= pixelTrackHits_.size()) {
        // the converter would dereference an invalid seed here; nothing to compare
        flag(kTCSeedIndexOutOfRange, itc, seedIndex, pixelTrackHits_.size());
        continue;
      }
      pixelHits = pixelTrackHits_[seedIndex];
      expected.pls = pLSOfSeed_[seedIndex];
      if (expected.pls < 0) {
        flag(kTCNoPLSForSeed, itc, seedIndex);
      } else {
        const uint32_t firstHit = segments.firstHit()[expected.pls];
        const uint32_t nHits = segments.nHits()[expected.pls];
        const uint32_t fourthHit = nHits < 4 ? firstHit + 2 : firstHit + 3;
        const std::array<std::array<uint32_t, 2>, 2> rows{{{{firstHit, firstHit + 1}}, {{firstHit + 2, fourthHit}}}};
        for (int layerSlot = 0; layerSlot < kOTFirstLayerSlot; ++layerSlot)
          for (int hitSlot = 0; hitSlot < lst::Params_TC::kHitsPerLayer; ++hitSlot) {
            const uint32_t row = rows[layerSlot][hitSlot];
            uint32_t value = row;
            if (isPLS)
              value = lst::hitOrigIdx(hits, hitsIT, row) | (hits.detid()[row] == lst::kPixelModuleId ? 0 : kOTBit);
            if (tcHits[layerSlot][hitSlot] != value)
              flag(kTCPixelSlotMismatch,
                   itc,
                   layerSlot * lst::Params_TC::kHitsPerLayer + hitSlot,
                   tcHits[layerSlot][hitSlot],
                   value);
          }
      }
    }
    // the converter's hit list of a pT3, pT5, T5 or T4, built once for the seed-state check and the seed match
    bool listBuilt = false;
    if (haveTCStates && !isPLS && itc < tcStateOk_.size()) {
      converterHits(typeSlot, pixelHits, tcHits, otHits, tracker, topology, converterHits_);
      listBuilt = true;
      checkTCSeedState(itc, typeSlot, type, pixelHits, tcHits, hits, otHits, converterHits_);
    }

    if (!produceSeeds_)
      continue;

    // the hits of the converter's seed
    expected.dropOT = isPLS && dropsOTHits(pixelHits);
    expected.mayHaveNoSeed = isT5orT4;
    recHits.clear();
    if (isPLS && !expected.dropOT)
      recHits.assign(pixelHits.begin(), pixelHits.end());
    if (!isPLS) {
      if (!listBuilt)
        converterHits(typeSlot, pixelHits, tcHits, otHits, tracker, topology, converterHits_);
      count(kTCHitsDroppedSharesInput, converterHits_.nDroppedSharesInput);
      if (!isT5orT4 && !includeNonpLSTSs_) {
        count(kTCNoSeedExpected);
        continue;
      }
      count(kTCHitsDroppedSubset, converterHits_.nDroppedSubset);
      appendKeys(converterHits_.forSeed, expected.keys);
      if (!isT5orT4)
        for (auto const* hit : pixelHits)
          expected.fallback.push_back(hitKey(*hit));
    } else if (expected.dropOT) {
      // the pixel seed refitted on its IT hits (PR 297's LSTOutputConverter.cc:306-324)
      count(kTCPLSDropOTHits);
      for (auto const* hit : pixelHits)
        if (hit->geographicalId().subdetId() <= PixelSubdetector::PixelEndcap)
          expected.keys.push_back(hitKey(*hit));
    } else {
      appendKeys(recHits, expected.keys);
    }
    expected.seedExpected = true;
  }

  if (!produceSeeds_)
    count(kTCSeedCheckSkippedNoSeeds);
  else if (!seedsFromStates_)
    alignSeeds(output, otHits, convertedSeeds);
  else if (!checkSeedsFromStates_)
    count(kTCSeedCheckSkippedSeedsFromStates);
}

// The converter's hits of a pT3, pT5, T5 or T4, as PR 297's LSTOutputConverter.cc:217-283 builds them: the pixel
// track's hits (pT3, pT5) and the OT slot hits in slot order, an OT hit that sharesInput with a hit already taken
// skipped; sorted with the converter's order (std::sort; std::stable_sort with stableSort, as the seeds from the stored
// states order them); then the hits given to makeSeed (a T5 skips leading hits until two are on PS P-sensors, a T4
// drops PS strip-side hits on the layer of its first kept hit).
void LSTHitIndexChecker::converterHits(int typeSlot,
                                       std::span<TrackingRecHit const* const> pixelHits,
                                       lst::Params_TC::ArrayUxHits const& tcHits,
                                       OTHits const& otHits,
                                       TrackerGeometry const& tracker,
                                       TrackerTopology const& topology,
                                       ConverterHits& list,
                                       bool stableSort) const {
  const bool isT5orT4 = typeSlot == kTypeT5 || typeSlot == kTypeT4;
  list.sorted.clear();
  list.forSeed.clear();
  list.nDroppedSharesInput = 0;
  list.nDroppedSubset = 0;
  if (!isT5orT4)
    list.sorted.assign(pixelHits.begin(), pixelHits.end());
  for (int layerSlot = lst::Params_TC::kPixelLayerSlots; layerSlot < lst::Params_TC::kLayers; ++layerSlot)
    for (int hitSlot = 0; hitSlot < lst::Params_TC::kHitsPerLayer; ++hitSlot) {
      const uint32_t value = tcHits[layerSlot][hitSlot];
      if (value == lst::kTCEmptyHitIdx || value >= otHits.size())
        continue;
      auto const* otHit = otHits[value];
      const bool shared = std::any_of(list.sorted.begin(), list.sorted.end(), [otHit](TrackingRecHit const* hit) {
        return hit->sharesInput(otHit, TrackingRecHit::all);
      });
      if (shared)
        ++list.nDroppedSharesInput;
      else
        list.sorted.push_back(otHit);
    }
  if (stableSort)
    std::stable_sort(list.sorted.begin(), list.sorted.end(), converterHitOrder);
  else
    std::sort(list.sorted.begin(), list.sorted.end(), converterHitOrder);
  int nKept = 0;
  unsigned int firstLayer = 0;
  for (auto const* hit : list.sorted) {
    if (typeSlot == kTypeT5 && tracker.getDetectorType(hit->geographicalId()) != TrackerGeometry::ModuleType::Ph2PSP &&
        nKept < 2) {
      ++list.nDroppedSubset;
      continue;
    }
    if (typeSlot == kTypeT4) {
      const unsigned int hitLayer = topology.layer(hit->geographicalId());
      if (nKept == 0)
        firstLayer = hitLayer;
      else if (tracker.getDetectorType(hit->geographicalId()) == TrackerGeometry::ModuleType::Ph2PSS &&
               hitLayer == firstLayer) {
        ++list.nDroppedSubset;
        continue;
      }
    }
    list.forSeed.push_back(hit);
    ++nKept;
  }
}

// The seed state of track candidate itc, if its status is kOk: its hit (stateHit: an LSTOTHits index, or position k
// in the pixel track's hits) looked up by cluster in the converter's hit list. It must be there; it should be last
// (mkFit takes the seed state on the last hit), and a seed builder that keeps the converter's list moves it there when
// it is not. Where the state's hit has, in its OT slot, the other hit of a degenerate pair (closer than
// kMaxDegenerateSeparation2 in the transverse plane, from the LST input positions the fit reads), the fit dropped
// that other hit: where it sits relative to the state's hit, in the list and once the state's hit is moved last.
// The positions are those of the makeSeed list; for a state's hit dropped by the T5/T4 subset, of the sorted list.
void LSTHitIndexChecker::checkTCSeedState(uint32_t itc,
                                          int typeSlot,
                                          lst::LSTObjType type,
                                          std::span<TrackingRecHit const* const> pixelHits,
                                          lst::Params_TC::ArrayUxHits const& tcHits,
                                          lst::HitsBaseConst const& hits,
                                          OTHits const& otHits,
                                          ConverterHits const& list) {
  if (!tcStateOk_[itc])
    return;
  if (tcStateType_[itc] != type) {
    flag(kTCStateTypeMismatch, itc, int(tcStateType_[itc]), int(type));
    return;
  }
  count(kTCStateOk[typeSlot]);
  const uint32_t stateHit = tcStateHit_[itc];
  const uint32_t index = tcStateHitIndex_[itc];
  const bool isPixel = tcStateHitIsPixel_[itc];
  TrackingRecHit const* hit = nullptr;
  if (!isPixel) {
    if (index < otHits.size())
      hit = otHits[index];
  } else if (index < pixelHits.size()) {
    hit = pixelHits[index];
  }
  const uint64_t key = hit == nullptr ? kNoKey : hitKey(*hit);
  if (key == kNoKey) {
    flag(kTCStateHitUnresolved[typeSlot], itc, stateHit);
    return;
  }

  auto const* used = &list.forSeed;
  int64_t position = positionOf(list.forSeed, key);
  if (position < 0) {
    position = positionOf(list.sorted, key);
    if (position < 0) {
      flag(kTCStateHitNotInHits[typeSlot], itc, stateHit, keyIndex(key));
      return;
    }
    flag(kTCStateHitDroppedBySubset[typeSlot], itc, stateHit);
    used = &list.sorted;
  }
  const int64_t size = used->size();
  if (position + 1 != size)
    flag(kTCStateHitNotLast[typeSlot], itc, position, size, stateHit);

  // the other hit of a degenerate pair in the state's OT slot
  if (isPixel || index >= hits.nHitsOT())
    return;
  uint32_t partner = kNoRow;
  for (int layerSlot = lst::Params_TC::kPixelLayerSlots; layerSlot < lst::Params_TC::kLayers && partner == kNoRow;
       ++layerSlot) {
    const uint32_t h0 = tcHits[layerSlot][0], h1 = tcHits[layerSlot][1];
    if (h0 == lst::kTCEmptyHitIdx || h1 == lst::kTCEmptyHitIdx || h0 == h1 || (h0 != index && h1 != index))
      continue;
    const uint32_t other = h0 == index ? h1 : h0;
    if (other >= hits.nHitsOT() || other >= otHits.size())
      continue;
    const float dx = hits.xs()[other] - hits.xs()[index], dy = hits.ys()[other] - hits.ys()[index];
    if (dx * dx + dy * dy < kMaxDegenerateSeparation2)
      partner = other;
  }
  if (partner == kNoRow)
    return;
  count(kTCStateDegenerate[typeSlot]);
  const int64_t partnerPosition = positionOf(*used, hitKey(*otHits[partner]));
  if (partnerPosition < 0) {
    flag(kTCStateDegenerateNotInList[typeSlot], itc, stateHit, partner);
    return;
  }
  if (partnerPosition + 1 == position)
    count(kTCStateDegenerateJustBefore[typeSlot]);
  else if (partnerPosition == position + 1)
    flag(kTCStateDegenerateJustAfter[typeSlot], itc, position, partnerPosition, partner);
  else
    flag(kTCStateDegenerateElsewhere[typeSlot], itc, position, partnerPosition, partner);
  // once the state's hit is moved last, the hit before it is the last of the others
  const int64_t lastOther = position + 1 == size ? size - 2 : size - 1;
  if (partnerPosition == lastOther)
    count(kTCStateDegenerateBeforeAfterMove[typeSlot]);
}

// The converted seeds against the candidates, in order. A candidate whose seed is not the next converted seed:
//  - a T5/T4 (makeSeed may fail) or a pLS/pT3/pT5 has no seed if the next converted seed belongs to a later
//    candidate: the first later candidate that it matches, looking past T5/T4 that it does not match and stopping
//    at the first pLS/pT3/pT5 (which must get a seed);
//  - otherwise the sequence is misaligned: the candidate's seed is searched forward and, if found, the alignment
//    resumes there; if not, a T5/T4 gets no seed and a pLS/pT3/pT5 takes the next seed as a seed with other hits.
void LSTHitIndexChecker::alignSeeds(lst::TrackCandidatesBaseHostCollection const& output,
                                    OTHits const& otHits,
                                    TrajectorySeedCollection const& convertedSeeds) {
  count(kRanTCSeedCheck);
  const uint32_t nCandidates = expectations_.size();
  const uint32_t nSeeds = convertedSeeds.size();
  convertedKeys_.resize(nSeeds);
  for (uint32_t iseed = 0; iseed < nSeeds; ++iseed) {
    convertedKeys_[iseed].clear();
    for (auto const& hit : convertedSeeds[iseed].recHits())
      convertedKeys_[iseed].push_back(hitKey(hit));
  }
  auto belongsToLaterCandidate = [&](uint32_t itc, uint32_t iseed) {
    for (uint32_t next = itc + 1; next < nCandidates; ++next) {
      auto const& later = expectations_[next];
      if (!later.seedExpected)
        continue;
      if (matchSeed(later, convertedKeys_[iseed]) != SeedMatch::kNone)
        return true;
      if (!later.mayHaveNoSeed)
        return false;
    }
    return false;
  };

  uint32_t nextSeed = 0;
  uint32_t nMatched = 0;
  for (uint32_t itc = 0; itc < nCandidates; ++itc) {
    auto const& expected = expectations_[itc];
    if (!expected.seedExpected)
      continue;
    const Counter noSeed = expected.mayHaveNoSeed ? kTCT5T4NoSeed : kTCNoSeed;
    if (nextSeed >= nSeeds) {
      flag(noSeed, itc, expected.typeSlot, nextSeed);
      continue;
    }
    uint32_t seedOfCandidate = nextSeed;
    SeedMatch match = matchSeed(expected, convertedKeys_[nextSeed]);
    if (match == SeedMatch::kNone) {
      if (belongsToLaterCandidate(itc, nextSeed)) {
        flag(noSeed, itc, expected.typeSlot, nextSeed);
        continue;
      }
      uint32_t found = nextSeed + 1;
      while (found < nSeeds && (match = matchSeed(expected, convertedKeys_[found])) == SeedMatch::kNone)
        ++found;
      if (found < nSeeds) {
        flag(kTCSeedMisaligned, itc, nextSeed, found, expected.typeSlot);
        seedOfCandidate = found;
      } else if (expected.mayHaveNoSeed) {
        flag(kTCSeedMisaligned, itc, nextSeed, -1, expected.typeSlot);
        flag(kTCT5T4NoSeed, itc, expected.typeSlot, nextSeed);
        continue;
      } else {
        flag(kTCSeedHitMismatch, itc, nextSeed, expected.keys.size(), convertedKeys_[nextSeed].size());
        ++nextSeed;
        continue;
      }
    }
    nextSeed = seedOfCandidate + 1;
    if (match == SeedMatch::kOrder)
      flag(kTCSeedHitOrderDiffers, itc, seedOfCandidate, expected.typeSlot);
    if (match == SeedMatch::kFallback)
      count(kTCpTxSeedFallback);
    count(kSeedsByType[expected.typeSlot]);
    ++nMatched;

    // the converter's last seed hit, where mkFit takes the seed state, against the outermost GPU hit
    auto const& converted = convertedKeys_[seedOfCandidate];
    classifyLastHit(output,
                    otHits,
                    itc,
                    seedOfCandidate,
                    converted.empty() ? kNoKey : converted.back(),
                    match == SeedMatch::kFallback);
  }
  count(kSeedsUnmatched, nSeeds - nMatched);
}

// The last hit of candidate itc's seed (the converter's seed seedOfCandidate), where mkFit takes the seed state: for a
// pLS against the hit of its last pLS slot; for the others, unless the seed is the pixel track's (fallback), against
// the anchor ([0]) and the outer ([1]) hit of the highest filled OT slot.
void LSTHitIndexChecker::classifyLastHit(lst::TrackCandidatesBaseHostCollection const& output,
                                         OTHits const& otHits,
                                         uint32_t itc,
                                         uint32_t seedOfCandidate,
                                         uint64_t lastKey,
                                         bool fallback) {
  auto const& expected = expectations_[itc];
  if (expected.typeSlot == kTypepLS) {
    if (expected.pls >= 0 && lastKey != pLSLastSlotKey_[expected.pls])
      flag(expected.dropOT ? kLastHitNotLastSlotpLSDropOT : kLastHitNotLastSlotpLS,
           itc,
           seedOfCandidate,
           keyIndex(lastKey),
           keyIndex(pLSLastSlotKey_[expected.pls]));
  } else if (!fallback && expected.topLayerSlot >= 0) {
    auto const& tcHits = output.const_view().hitIndices()[itc];
    const uint32_t anchor = tcHits[expected.topLayerSlot][0];
    const uint32_t outer = tcHits[expected.topLayerSlot][1];
    const uint64_t anchorKey = hitKey(*otHits[anchor]);
    const uint64_t outerKey =
        (outer == lst::kTCEmptyHitIdx || outer >= otHits.size()) ? kNoKey : hitKey(*otHits[outer]);
    if (lastKey == anchorKey)
      count(kLastHitTopAnchor[expected.typeSlot]);
    else if (lastKey != kNoKey && lastKey == outerKey)
      count(kLastHitTopOuter[expected.typeSlot]);
    else
      flag(kLastHitNotTop[expected.typeSlot], itc, seedOfCandidate, expected.topLayerSlot, keyIndex(lastKey));
  }
}

#ifdef LSTHITINDEXCHECKER_SEEDS_FROM_STATES
// The converter's seeds from the stored states (LSTOutputConverter::produceSeedsFromStates), replayed candidate by
// candidate in its loop order: a pLS from its pixel track's state; a pT3 or pT5 from its own state, or else from its
// pixel track's (a fallback); a T5 or T4 from its own state, or no seed. Each expected seed is made with
// lst::blfSeedFromState from the same row and the hit list rebuilt here, and compared with the converter's next seed:
// its hits (detId and cluster, in order), its persistent state bit for bit, and its last hit against the hit of its
// state's stateHit. Without includeNonpLSTSs the converter makes no pT3/pT5 seed. The seeds are matched in order, so a
// missing or extra seed shifts the ones after it: blfSeedMissing and blfSeedExtra must be 0 for the other counts to be
// meaningful.
void LSTHitIndexChecker::checkSeedsFromStates(edm::EventID const& id,
                                              lst::TrackCandidatesBaseHostCollection const& output,
                                              OTHits const& otHits,
                                              TrajectorySeedCollection const& convertedSeeds,
                                              lst::SeedStateConst const& tcState,
                                              lst::PixelSeedStatesConstView const& pixelStates,
                                              TrackerGeometry const& tracker,
                                              TrackerTopology const& topology,
                                              MagneticField const& field,
                                              Propagator const& propagator) {
  count(kRanTCSeedCheck);
  count(kRanBLFSeedCheck);
  auto const candidates = output.const_view();
  const uint32_t nCandidates = expectations_.size();
  const uint32_t nSeeds = convertedSeeds.size();
  const uint32_t nTracks = pixelTrackHits_.size();
  hostSeedSource_.assign(nCandidates, kSourceNone);
  if (uint32_t(pixelStates.state().metadata().size()) != nTracks ||
      uint32_t(pixelStates.itState().metadata().size()) != nTracks ||
      uint32_t(pixelStates.extra().metadata().size()) != nTracks) {
    flag(kBLFPixelStateRowsMismatch,
         pixelStates.state().metadata().size(),
         pixelStates.itState().metadata().size(),
         pixelStates.extra().metadata().size(),
         nTracks);
    return;
  }
  // fewer state rows than candidates is flagged as tcStateRowsMismatch; nothing to replay
  if (uint32_t(tcState.metadata().size()) < nCandidates)
    return;

  HostSeed host;
  uint32_t nextSeed = 0;
  for (uint32_t itc = 0; itc < nCandidates; ++itc) {
    const int typeSlot = expectations_[itc].typeSlot;
    if (typeSlot < 0)
      continue;
    const lst::LSTObjType type = candidates.trackCandidateType()[itc];
    const bool isT5orT4 = typeSlot == kTypeT5 || typeSlot == kTypeT4;
    const bool isPLS = typeSlot == kTypepLS;
    if (!isT5orT4 && !isPLS && !includeNonpLSTSs_)
      continue;
    const uint32_t seedIndex = candidates.pixelSeedIndex()[itc];
    // flagged as tcSeedIndexOutOfRange; the converter stops with a LogicError
    if (!isT5orT4 && seedIndex >= nTracks)
      continue;

    host.row = HostSeedRow{};
    host.row.tcIndex = itc;
    host.row.type = static_cast<int8_t>(type);
    host.row.pixelSeedIndex = isT5orT4 ? kNoRow : seedIndex;
    if (!isPLS) {
      const TCSeedOutcome outcome = tcHostSeed(itc,
                                               typeSlot,
                                               type,
                                               seedIndex,
                                               tcState,
                                               candidates.hitIndices()[itc],
                                               otHits,
                                               tracker,
                                               topology,
                                               field,
                                               propagator,
                                               host);
      if (outcome == TCSeedOutcome::kSkip)
        continue;
      if (outcome == TCSeedOutcome::kNoSeed && isT5orT4) {
        count(kTCT5T4NoSeed);
        continue;
      }
      if (outcome == TCSeedOutcome::kNoSeed) {
        count(kTCpTxSeedFallback);
        count(typeSlot == kTypepT3 ? kBLFFallbackpT3 : kBLFFallbackpT5);
        host.row = HostSeedRow{};
        host.row.tcIndex = itc;
        host.row.type = static_cast<int8_t>(type);
        host.row.pixelSeedIndex = seedIndex;
        host.row.fallback = true;
      }
    }
    if ((isPLS || host.row.fallback) && !pixelHostSeed(itc, seedIndex, isPLS, pixelStates, field, propagator, host))
      continue;
    hostSeedSource_[itc] = host.row.source;

    if (nextSeed >= nSeeds) {
      flag(kBLFSeedMissing, itc, typeSlot, nextSeed);
      continue;
    }
    auto const& seed = convertedSeeds[nextSeed];
    seedHitPointers(seed, convertedHits_);
    host.row.status = static_cast<uint8_t>(host.result.status);
    host.row.pathLength = host.result.pathLength;
    host.row.hitsAsExpected = sameHitList(host.hits, convertedHits_);
    host.row.stateAsExpected = samePersistentState(host.result.seed->startingState(), seed.startingState());
    host.row.lastHitIsStateHit =
        !convertedHits_.empty() && hitIdentity(*convertedHits_.back()) == hitIdentity(*host.stateRecHit);
    if (!convertedHits_.empty() && convertedHits_.back()->det() != nullptr) {
      const auto subdet = convertedHits_.back()->det()->subDetector();
      host.row.lastHitBarrel = GeomDetEnumerators::isBarrel(subdet);
      host.row.lastHitEndcap = GeomDetEnumerators::isEndcap(subdet);
    }
    if (!host.row.hitsAsExpected)
      flag(kBLFSeedHitsDiffer, itc, nextSeed, host.hits.size(), convertedHits_.size());
    if (!host.row.stateAsExpected)
      flag(kBLFSeedStateDiffers, itc, nextSeed, typeSlot, host.row.source);
    if (!host.row.lastHitIsStateHit)
      flag(kBLFLastHitNotStateHit,
           itc,
           nextSeed,
           host.row.stateHit,
           convertedHits_.empty() ? -1 : keyIndex(hitKey(*convertedHits_.back())));
    count(kBLFSeeds);
    count(kSeedsByType[typeSlot]);
    classifyLastHit(output,
                    otHits,
                    itc,
                    nextSeed,
                    convertedHits_.empty() ? kNoKey : hitKey(*convertedHits_.back()),
                    host.row.fallback);
    hostSeedsTree_->fill(id, nextSeed, [&](DumpTree& t) { hostSeedColumns(t, &seed, &host.row); });
    ++nextSeed;
  }
  // converter seeds beyond the expected ones: dumped with no candidate
  if (nextSeed < nSeeds) {
    count(kBLFSeedExtra, nSeeds - nextSeed);
    const HostSeedRow none;
    for (uint32_t iseed = nextSeed; iseed < nSeeds; ++iseed)
      hostSeedsTree_->fill(id, iseed, [&](DumpTree& t) { hostSeedColumns(t, &convertedSeeds[iseed], &none); });
  }
  count(kSeedsUnmatched, nSeeds - nextSeed);
}

// The seed of a pT3, pT5, T5 or T4 from its own state, as the converter makes it: none if the state's status is not
// kOk; the converter's hit list (stable-sorted, the T5/T4 subset) with the state's hit, found by cluster, moved last;
// none if the subset drops the state's hit (a T5/T4) or if the step onto the last hit's surface fails. kSkip where the
// converter stops with a LogicError (the state's hit unresolved or not among the candidate's hits), flagged.
TCSeedOutcome LSTHitIndexChecker::tcHostSeed(uint32_t itc,
                                             int typeSlot,
                                             lst::LSTObjType type,
                                             uint32_t seedIndex,
                                             lst::SeedStateConst const& tcState,
                                             lst::Params_TC::ArrayUxHits const& tcHits,
                                             OTHits const& otHits,
                                             TrackerGeometry const& tracker,
                                             TrackerTopology const& topology,
                                             MagneticField const& field,
                                             Propagator const& propagator,
                                             HostSeed& host) {
  if (tcState.status()[itc] != static_cast<uint8_t>(lst::SeedStateStatus::kOk)) {
    count(kBLFStateNotOk[typeSlot]);
    return TCSeedOutcome::kNoSeed;
  }
  // a row of another type is flagged as tcStateTypeMismatch; the converter stops with a LogicError
  if (tcState.type()[itc] != type)
    return TCSeedOutcome::kSkip;
  const bool isT5orT4 = typeSlot == kTypeT5 || typeSlot == kTypeT4;
  auto const pixelHits = isT5orT4 ? std::span<TrackingRecHit const* const>() : pixelTrackHits_[seedIndex];
  converterHits(typeSlot, pixelHits, tcHits, otHits, tracker, topology, stableHits_, /*stableSort=*/true);

  const uint32_t stateHit = tcState.stateHit()[itc];
  host.row.source = kSourceTC;
  host.row.stateHit = stateHit;
  TrackingRecHit const* hit = nullptr;
  if (stateHit != lst::kInvalidU32Idx) {
    const uint32_t index = lst::stateHitIndex(stateHit);
    if (!lst::stateHitIsPixel(stateHit)) {
      if (index < otHits.size())
        hit = otHits[index];
    } else if (index < pixelHits.size()) {
      hit = pixelHits[index];
    }
  }
  if (hit == nullptr) {
    flag(kBLFStateHitUnresolved[typeSlot], itc, stateHit);
    return TCSeedOutcome::kSkip;
  }
  const uint64_t key = hitKey(*hit);
  const int64_t position = positionOf(stableHits_.forSeed, key);
  if (position < 0) {
    if (positionOf(stableHits_.sorted, key) < 0) {
      flag(kBLFStateHitNotInList[typeSlot], itc, stateHit, keyIndex(key));
      return TCSeedOutcome::kSkip;
    }
    count(kBLFStateHitDroppedBySubset[typeSlot]);
    return TCSeedOutcome::kNoSeed;
  }
  host.hits = stableHits_.forSeed;
  host.row.stateHitMoved = position + 1 != int64_t(host.hits.size());
  if (host.row.stateHitMoved)
    count(kBLFStateHitMoved[typeSlot]);
  std::rotate(host.hits.begin() + position, host.hits.begin() + position + 1, host.hits.end());
  host.stateRecHit = hit;
  host.result = lst::blfSeedFromState(stateRow(tcState, itc),
                                      tcState.nFit()[itc],
                                      tcState.B(),
                                      host.hits,
                                      field,
                                      propagator,
                                      /*attachIfStepFails=*/false);
  if (host.result.status == lst::BLFSeedStatus::kOk)
    return TCSeedOutcome::kSeed;
  if (host.result.status == lst::BLFSeedStatus::kStepFailed)
    count(kBLFStepFailed[typeSlot]);
  else
    flag(kBLFRejected[typeSlot], itc, static_cast<int>(host.result.status));
  return TCSeedOutcome::kNoSeed;
}

// The seed of pixel track seedIndex, as the converter makes it: its full state on all its hits, whose stateHit must be
// the last hit; for a pLS that the makeSeed mode would rebuild without its OT hits (dropOTHitsPurePLS), the
// inner-tracker-only state on the first nITHits hits when that state has the status kOk, the track's inner-tracker
// hits are exactly its first nITHits hits and the state sits on the last of them; else the full state (counted).
// The step onto the last hit's surface attaches the state if it fails (counted). false where the converter stops
// with a LogicError (flagged).
bool LSTHitIndexChecker::pixelHostSeed(uint32_t itc,
                                       uint32_t seedIndex,
                                       bool isPLS,
                                       lst::PixelSeedStatesConstView const& pixelStates,
                                       MagneticField const& field,
                                       Propagator const& propagator,
                                       HostSeed& host) {
  auto const trackHits = pixelTrackHits_[seedIndex];
  const uint32_t nTrackHits = trackHits.size();
  const lst::SeedStateConst full = pixelStates.state();
  const lst::SeedStateConst itOnly = pixelStates.itState();
  auto const isPixelHit = [](TrackingRecHit const* hit) {
    return hit->geographicalId().subdetId() <= PixelSubdetector::PixelEndcap;
  };
  auto const onPixelHit = [](uint32_t stateHit, uint32_t position) {
    return stateHit != lst::kInvalidU32Idx && lst::stateHitIsPixel(stateHit) &&
           lst::stateHitIndex(stateHit) == position;
  };
  if (nTrackHits == 0 || !onPixelHit(full.stateHit()[seedIndex], nTrackHits - 1)) {
    flag(kBLFPixelStateHitUnresolved, itc, seedIndex, full.stateHit()[seedIndex], 0);
    return false;
  }
  bool useIT = false;
  uint32_t nHits = nTrackHits;
  if (isPLS && dropsOTHits(trackHits)) {
    const uint32_t nIT = pixelStates.extra().nITHits()[seedIndex];
    bool prefix = nIT > 0 && nIT <= nTrackHits;
    for (uint32_t k = 0; prefix && k < nTrackHits; ++k)
      prefix = isPixelHit(trackHits[k]) == (k < nIT);
    useIT = prefix && itOnly.status()[seedIndex] == static_cast<uint8_t>(lst::SeedStateStatus::kOk) &&
            onPixelHit(itOnly.stateHit()[seedIndex], nIT - 1);
    count(useIT ? kBLFPLSITOnly : kBLFPLSKeptFull);
    if (useIT)
      nHits = nIT;
  }
  lst::SeedStateConst const& states = useIT ? itOnly : full;
  host.row.source = useIT ? kSourcePixelIT : kSourcePixelFull;
  host.row.stateHit = states.stateHit()[seedIndex];
  host.hits.assign(trackHits.begin(), trackHits.begin() + nHits);
  // the state's rec hit as the state names it (pixel position of the track's hits, checked above to be in range), not
  // as the last of the list, so that the comparison with the seed's last hit is not tautological
  host.stateRecHit = trackHits[lst::stateHitIndex(host.row.stateHit)];
  host.row.stateHitMoved = false;
  host.result = lst::blfSeedFromState(stateRow(states, seedIndex),
                                      states.nFit()[seedIndex],
                                      states.B(),
                                      host.hits,
                                      field,
                                      propagator,
                                      /*attachIfStepFails=*/true);
  if (host.result.status == lst::BLFSeedStatus::kAttachedAfterFailedStep) {
    count(isPLS ? kBLFAttachedPLS : kBLFAttachedFallback);
  } else if (host.result.status != lst::BLFSeedStatus::kOk) {
    flag(kBLFPixelSeedRejected, itc, seedIndex, static_cast<int>(host.result.status), useIT ? 1 : 0);
    return false;
  }
  return true;
}

// The converter's pLS seeds (convertedPLSSeeds, one per pLS candidate in candidate order) against the LST input's
// seeds of the same seed index, bit for bit (the persistent state; the hits by detId and cluster). A pLS whose seed
// the replay made from the inner-tracker-only state differs by construction: its hits must be the first hits of the
// input seed's (counted apart).
void LSTHitIndexChecker::checkInputSeeds(edm::EventID const& id,
                                         lst::TrackCandidatesBaseHostCollection const& output,
                                         std::vector<TrajectorySeed const*> const& inputSeeds,
                                         TrajectorySeedCollection const& convertedPLSSeeds) {
  count(kRanInputSeedsCheck);
  std::vector<uint32_t> plsCandidates;
  for (uint32_t itc = 0; itc < expectations_.size(); ++itc)
    if (expectations_[itc].typeSlot == kTypepLS)
      plsCandidates.push_back(itc);
  if (plsCandidates.size() != convertedPLSSeeds.size())
    flag(kInputSeedsCountMismatch, convertedPLSSeeds.size(), plsCandidates.size());
  std::vector<TrackingRecHit const*> inputHits;
  const size_t n = std::min(plsCandidates.size(), convertedPLSSeeds.size());
  for (size_t k = 0; k < n; ++k) {
    const uint32_t itc = plsCandidates[k];
    const uint32_t seedIndex = output.const_view().pixelSeedIndex()[itc];
    // an index out of range is flagged as tcSeedIndexOutOfRange
    if (seedIndex >= inputSeeds.size())
      continue;
    auto const& input = *inputSeeds[seedIndex];
    auto const& converted = convertedPLSSeeds[k];
    seedHitPointers(input, inputHits);
    seedHitPointers(converted, convertedHits_);
    InputVsConverterRow row;
    row.tcIndex = itc;
    row.pixelSeedIndex = seedIndex;
    row.itOnly = itc < hostSeedSource_.size() && hostSeedSource_[itc] == kSourcePixelIT;
    row.hitsEqual = sameHitList(inputHits, convertedHits_);
    row.stateEqual = samePersistentState(input.startingState(), converted.startingState());
    count(kInputSeedsCompared);
    if (row.itOnly) {
      count(kInputSeedsITOnly);
      row.itOnlyPrefix =
          convertedHits_.size() < inputHits.size() &&
          sameHitList(std::span<TrackingRecHit const* const>(inputHits).first(convertedHits_.size()), convertedHits_);
      if (row.itOnlyPrefix)
        count(kInputSeedsITOnlyPrefix);
      else
        flag(kInputSeedsITOnlyNotPrefix, itc, k, seedIndex);
    } else {
      if (row.hitsEqual && row.stateEqual)
        count(kInputSeedsIdentical);
      if (!row.stateEqual)
        flag(kInputSeedsStateDiffers, itc, k, seedIndex);
      if (!row.hitsEqual)
        flag(kInputSeedsHitsDiffer, itc, k, seedIndex);
    }
    inputVsConverterTree_->fill(
        id, static_cast<uint32_t>(k), [&](DumpTree& t) { inputVsConverterColumns(t, &input, &converted, &row); });
  }
}
#endif

// what MkFitSeedConverter (MkFitSeedConverter.cc:113-164) and mkFit's seed hit count rely on
void LSTHitIndexChecker::checkConvertedSeeds(TrajectorySeedCollection const& convertedSeeds,
                                             SiPixelClusterCollectionNew const& pixelClusters,
                                             edm::ProductID const& pixelClustersID,
                                             Phase2TrackerCluster1DCollectionNew const& otClusters,
                                             edm::ProductID const& otClustersID) {
  count(kRanConvSeedCheck);
  count(kConvSeeds, convertedSeeds.size());
  for (unsigned int iseed = 0; iseed < convertedSeeds.size(); ++iseed) {
    auto const& seed = convertedSeeds[iseed];
    if (seed.nHits() > static_cast<unsigned int>(mkfit::TrackBase::Status::kMaxSeedHits))
      flag(kConvSeedMoreThanMkFitMax, iseed, seed.nHits());
    if (seed.nHits() > 0 && seed.startingState().detId() != std::prev(seed.recHits().end())->geographicalId().rawId())
      flag(kConvSeedStateNotOnLastHit,
           iseed,
           seed.startingState().detId(),
           std::prev(seed.recHits().end())->geographicalId().rawId());
    unsigned int ihit = 0;
    for (auto const& hit : seed.recHits()) {
      count(kConvSeedHits);
      auto const* trackerHit = dynamic_cast<BaseTrackerRecHit const*>(&hit);
      if (trackerHit == nullptr) {
        flag(kConvSeedHitNotTracker, iseed, ihit++);
        continue;
      }
      auto const& ref = trackerHit->firstClusterRef();
      if (ref.isPixel()) {
        if (ref.index() >= pixelClusters.dataSize())
          flag(kConvSeedHitPixelIndexOutOfRange, iseed, ihit, ref.index(), pixelClusters.dataSize());
        if (ref.id() != pixelClustersID)
          flag(kConvSeedHitPixelProductMismatch, iseed, ihit, ref.index());
      } else if (ref.isPhase2()) {
        if (ref.index() >= otClusters.dataSize())
          flag(kConvSeedHitOTIndexOutOfRange, iseed, ihit, ref.index(), otClusters.dataSize());
        if (ref.id() != otClustersID)
          flag(kConvSeedHitOTProductMismatch, iseed, ihit, ref.index());
      } else {
        flag(kConvSeedHitOtherType, iseed, ihit, ref.index());
      }
      ++ihit;
    }
  }
}

void LSTHitIndexChecker::endJob() {
  auto fraction = [this](Counter numerator, Counter denominator) {
    return totals_[denominator] == 0 ? 0. : double(totals_[numerator]) / double(totals_[denominator]);
  };
  std::ostringstream summary;
  summary << "LSTHitIndexChecker summary over " << nEvents_ << " events\n";
  summary << "  events on which each check ran: pixel rows " << totals_[kRanPixelRowCheck] << ", OT rows "
          << totals_[kRanOTRowCheck] << ", pLS " << totals_[kRanPLSCheck] << ", candidate slots "
          << totals_[kRanTCSlotCheck] << ", candidate seeds " << totals_[kRanTCSeedCheck]
          << " (skipped, no seeds: " << totals_[kTCSeedCheckSkippedNoSeeds] << "), converted seeds "
          << totals_[kRanConvSeedCheck] << "\n";
  for (auto const& info : kCounters)
    summary << "  " << info.name << " " << totals_[info.counter] << "\n";
  summary << "  max |SoA - host| of OT hit positions (cm): x " << maxDelta_[0] << " y " << maxDelta_[1] << " z "
          << maxDelta_[2] << "\n";
  summary << "  fraction of pixel rechits whose SoA row is not their cluster index: "
          << fraction(kPixelRecHitRowNeqCluster, kPixelRecHits) << "\n";
  summary << "  fraction of pLS pixel slots whose SoA row is not their cluster index: "
          << fraction(kPixelSlotRowNeqCluster, kPixelSlots) << "\n";
  constexpr std::array<std::string_view, 4> kTypeNames{{"T5", "T4", "pT3", "pT5"}};
  for (int type = 0; type < 4; ++type)
    summary << "  " << kTypeNames[type] << " seeds: last hit = anchor of the top OT slot "
            << fraction(kLastHitTopAnchor[type], kSeedsByType[type]) << ", = outer hit of the top OT slot "
            << fraction(kLastHitTopOuter[type], kSeedsByType[type]) << ", neither "
            << fraction(kLastHitNotTop[type], kSeedsByType[type]) << " (of " << totals_[kSeedsByType[type]] << ")\n";
  summary << "  pLS seeds: last hit not the last pLS slot " << fraction(kLastHitNotLastSlotpLS, kSeedspLS)
          << " (of all pLS seeds), and for seeds rebuilt without OT hits "
          << fraction(kLastHitNotLastSlotpLSDropOT, kTCPLSDropOTHits) << " (of " << totals_[kTCPLSDropOTHits] << ")\n";
  summary << "  TC seed states (rows with status kOk), checked in " << totals_[kRanTCStateCheck]
          << " events, product missing in " << totals_[kMissingTCSeedStates] << ", rows-count mismatches "
          << totals_[kTCStateRowsMismatch] << ", type mismatches " << totals_[kTCStateTypeMismatch]
          << "; the state's hit in the converter's hit list of the candidate (after the T5/T4 subset):\n";
  for (int type = 0; type < 4; ++type)
    summary << "    " << kTypeNames[type] << ": " << totals_[kTCStateOk[type]] << " states; hit unresolved "
            << totals_[kTCStateHitUnresolved[type]] << ", not among the candidate's hits "
            << totals_[kTCStateHitNotInHits[type]] << " (must be 0), dropped by the T5/T4 subset "
            << totals_[kTCStateHitDroppedBySubset[type]] << ", not last " << totals_[kTCStateHitNotLast[type]] << " ("
            << fraction(kTCStateHitNotLast[type], kTCStateOk[type])
            << "); with the other hit of a degenerate pair dropped by the fit " << totals_[kTCStateDegenerate[type]]
            << ": that hit just before the state's hit " << totals_[kTCStateDegenerateJustBefore[type]]
            << ", just after " << totals_[kTCStateDegenerateJustAfter[type]] << ", elsewhere "
            << totals_[kTCStateDegenerateElsewhere[type]] << ", not in the list "
            << totals_[kTCStateDegenerateNotInList[type]] << "; just before it once the state's hit is moved last "
            << totals_[kTCStateDegenerateBeforeAfterMove[type]] << "\n";
  summary << "  pixel tracks' rechits (pointer product) against the pixel seeds' hits, compared in "
          << totals_[kRanPixelHitsVsSeedsCheck] << " events: track-count mismatches "
          << totals_[kPixelHitsVsSeedsCountMismatch] << ", tracks with other hits "
          << totals_[kPixelHitsVsSeedsHitMismatch] << ", inconsistent offsets " << totals_[kPixelTrackHitsInconsistent]
          << " (all must be 0); events without the pixel seeds, whose pLS seed-state check is skipped "
          << totals_[kPLSSeedStateNotChecked] << "\n";
  if (seedsFromStates_) {
    summary << "  seeds from the stored states (the converter replayed), checked in " << totals_[kRanBLFSeedCheck]
            << " events (skipped: " << totals_[kTCSeedCheckSkippedSeedsFromStates] << "): " << totals_[kBLFSeeds]
            << " seeds compared; missing " << totals_[kBLFSeedMissing] << ", extra " << totals_[kBLFSeedExtra]
            << ", other hits " << totals_[kBLFSeedHitsDiffer] << ", other persistent state "
            << totals_[kBLFSeedStateDiffers] << ", last hit not the state's hit " << totals_[kBLFLastHitNotStateHit]
            << ", pixel-state rows mismatched " << totals_[kBLFPixelStateRowsMismatch] << " (all must be 0)\n";
    for (int type = 0; type < 4; ++type)
      summary << "    " << kTypeNames[type] << ": seeds " << totals_[kSeedsByType[type]] << "; state not kOk "
              << totals_[kBLFStateNotOk[type]] << ", state's hit moved last " << totals_[kBLFStateHitMoved[type]]
              << ", dropped by the T5/T4 subset (no seed) " << totals_[kBLFStateHitDroppedBySubset[type]]
              << ", step failed " << totals_[kBLFStepFailed[type]] << "; unresolved "
              << totals_[kBLFStateHitUnresolved[type]] << ", not among the hits "
              << totals_[kBLFStateHitNotInList[type]] << ", rejected by the seed function "
              << totals_[kBLFRejected[type]] << " (these three must be 0)\n";
    summary << "    pLS: seeds " << totals_[kSeedspLS] << "; rebuilt without OT from the inner-tracker-only state "
            << totals_[kBLFPLSITOnly] << ", kept with the full state " << totals_[kBLFPLSKeptFull]
            << "; pT3/pT5 seeds from the pixel track " << totals_[kBLFFallbackpT3] << "/" << totals_[kBLFFallbackpT5]
            << "; T5/T4 without seed " << totals_[kTCT5T4NoSeed] << "; pixel-track seeds attached after a failed step: "
            << "pLS " << totals_[kBLFAttachedPLS] << ", fallbacks " << totals_[kBLFAttachedFallback]
            << "; pixel-track seeds rejected " << totals_[kBLFPixelSeedRejected] << ", pixel state's hit not last "
            << totals_[kBLFPixelStateHitUnresolved] << " (both must be 0)\n";
  }
  if (!convertedPLSSeedsTag_.label().empty())
    summary << "  the converter's pLS seeds against the LST input's seeds, compared in " << totals_[kRanInputSeedsCheck]
            << " events: " << totals_[kInputSeedsCompared] << " seeds, identical " << totals_[kInputSeedsIdentical]
            << "; other persistent state " << totals_[kInputSeedsStateDiffers] << ", other hits "
            << totals_[kInputSeedsHitsDiffer] << ", seed-count mismatches " << totals_[kInputSeedsCountMismatch]
            << " (all must be 0); rebuilt from the inner-tracker-only state " << totals_[kInputSeedsITOnly]
            << " (hits the first hits of the input seed's " << totals_[kInputSeedsITOnlyPrefix] << ", not "
            << totals_[kInputSeedsITOnlyNotPrefix] << ", must be 0)\n";
  if (totals_[kSeedsUnmatched] != 0 || totals_[kTCSeedMisaligned] != 0)
    summary << "  UNRELIABLE: " << totals_[kSeedsUnmatched] << " converted seeds unmatched and "
            << totals_[kTCSeedMisaligned]
            << " misalignments; the per-type seed counts and last-hit fractions above are not reliable\n";
  edm::LogWarning("LSTHitIndexChecker") << summary.str();
  // a checker that checked nothing must not look like a clean run
  if (nEvents_ > 0 && totals_[kRanPLSCheck] == 0)
    throw edm::Exception(edm::errors::Configuration, "LSTHitIndexChecker")
        << "no event reached the checks in " << nEvents_
        << " processed events: the LST input or the LST output was missing in every event. Check the lstInput and "
           "lstOutput labels, and that the path that produces them runs.";
}

DEFINE_FWK_MODULE(LSTHitIndexChecker);
