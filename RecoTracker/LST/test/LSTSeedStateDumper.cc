// Dumps, bit for bit, the Broken Line Fit states that the LST input producer (hltInputLST) makes, the columns that its
// LST input has beyond the reference's, and the fitted state stepped onto the surface of its seed's last hit, so that
// the states can be compared with the Kalman seed states of the reference stack on a common surface. Meant for the CPU
// (serial) backend: on a GPU backend the products would be host copies.
//
// File format: as described in LSTDumpTree.h (TFileService, inside the module's directory; one TTree per part of a
// product with run, lumi, event, row and one ULong64_t raw-bits branch per column; a TTree "columns" listing tree,
// column and C++ type). The trees, named from the input tag of their product with ':' replaced by '_':
//  - <states>_state, <states>_itState: every column of the block of the full and of the inner-tracker-only state of
//    the pixel-track seed-state product, row = seed index, plus hitHash, the hit hash of the fitted pixel track with
//    that seed index (0 if there is none); an array column becomes name_0, name_1, ...;
//  - <states>_extra: the per-row column nITHits; <states>_scalars: the field B of both blocks, every counter and the
//    size of each block, row 0;
//  - <states>_onSurface: one row per seed-state row with the status kOk of the full state, row = seed index. The
//    state is turned into a free state as the producer does for its seed (point (x, y, z), momentum
//    B / |kappa| (cos phi, sin phi, cot), the charge, the curvilinear error of the stored covariance) and stepped onto
//    the surface of the last hit's detector with the analytical propagator (any direction). Columns: propagated (the
//    step gave a valid state), pathLength, lastHitDetId, the state on the surface (global position and momentum,
//    charge, five local parameters, the 15 local errors in the stored order of PTrajectoryStateOnDet, the curvilinear
//    error as upper triangle row by row), all as in the seeds tree of LSTInputDumper, so that the two can be
//    compared, and preStepCurvilinearPosDef (the curvilinear error before the step is positive-definite). Where the
//    step failed, there is no track's rechits or the last hit's detector is not in the geometry, the state columns
//    are zero;
//  - <lstInput>_hitsIT: every column of the hitsIT block; <lstInput>_newScalars: the field B.
// The rechits of a fitted pixel track (its hit hash, its last hit) are taken from the LST input's pointer product
// (pixelTrackHits, lst::LSTPixelTrackHits) when that tag is set, else from the trajectory seed with its seed index
// (seeds; a menu whose LST input makes no seeds leaves that tag empty). With both set, the two must agree for every
// seed index (the same number of tracks, the same hits in the same order), else the job ends with a LogicError.
//
// The second module of this file, LSTTCSeedStateDumper, dumps the seed states of the track candidates (TCs) that the
// LST producer (hltLST) makes, one row per TC in TC order, checks them, and dumps the TC rows themselves. Trees, in the
// same format, named from the input tag of their product:
//  - <tcSeedStates>_tcState: every column of the state block, row = TC index;
//  - <tcSeedStates>_tcScalars: B, the six counters of the extra block (nTCs, nNotFittedPLS, nTooFewHits, nNonFinite,
//    nChargeMismatch, nNonPositiveVariance), nStateRows (the size of the state block) and nTrackCandidates of the TC
//    product of the event (0xFFFFFFFF if it is missing), row 0;
//  - <tcSeedStates>_tcOnSurface: one row per state row with the status kOk, row = TC index. The state's hit (stateHit:
//    an LSTOTHits index, or position k in the pixel track of pixelSeedIndex, read as hit k of that pixel track's
//    rechits: those of the pointer product pixelTrackHits when set, else those of its trajectory seed (the seeds that
//    the references pixelSeedRefs point to, in order), the two compared where both are set, check
//    bad_okPixelHitPointerVsSeed) is looked up, the state is turned into a free state as for the pixel-track rows
//    above and stepped onto the surface of that hit's detector with the analytical propagator (any direction).
//    Columns: type,
//    nFit, stateHit, stateHitIsPixel, stateHitResolved, detId, subdet (GeomDetEnumerators::SubDetector), barrel,
//    endcap, preStepCurvilinearPosDef, propagated, pathLength (signed), the global position on the surface, the local
//    position and position errors (xx, xy, yy) on the surface, the hit's local position and errors, and the residual
//    state - hit in local x and y. Columns that cannot be filled (no hit, failed step) are zero;
//  - <tcSeedStates>_tcChecks: written at the end of the job, one row (run, lumi, event 0) with one u64 column per
//    check, the job totals. A column whose name starts with bad_ counts failures and must be 0; n_ columns are counts
//    for reference. The same numbers are in the end-of-job summary;
//  - <trackCandidates>_tcRows: per TC, row = TC index: trackCandidateType, pixelSeedIndex, every hitIndices slot as
//    hitIndices_<layer>_<hit>, and nTrackCandidates of the event; it does not need the seed states, so a run with the
//    seed-state fit off dumps it as well;
//  - <trackCandidates>_tcEvents: one row per event: present (the TC product is in the event) and nTrackCandidates,
//    the event list of the TC rows.
// A missing product is counted, never an error: a run without the seed states (fit off) must work.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "TTree.h"

#include "CommonTools/UtilAlgos/interface/TFileService.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/TrackReco/interface/TrackFwd.h"
#include "DataFormats/TrajectorySeed/interface/TrajectorySeed.h"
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
#include "Geometry/TrackerGeometryBuilder/interface/TrackerGeometry.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "MagneticField/Records/interface/IdealMagneticFieldRecord.h"
#include "RecoTracker/LST/interface/BLFCurvilinearJacobian.h"
#include "RecoTracker/LST/test/LSTDumpTree.h"
#include "RecoTracker/LSTCore/interface/LSTInputHostCollection.h"
#include "RecoTracker/LSTCore/interface/LSTOTHits.h"
#include "RecoTracker/LSTCore/interface/LSTPixelSeedRefs.h"
#include "RecoTracker/LSTCore/interface/LSTPixelTrackHits.h"
#include "RecoTracker/LSTCore/interface/PixelSeedStatesHostCollection.h"
#include "RecoTracker/LSTCore/interface/TCSeedStatesHostCollection.h"
#include "RecoTracker/LSTCore/interface/TrackCandidatesHostCollection.h"
#include "TrackingTools/GeomPropagators/interface/Propagator.h"
#include "TrackingTools/Records/interface/TrackingComponentsRecord.h"
#include "TrackingTools/TrajectoryParametrization/interface/CurvilinearTrajectoryError.h"
#include "TrackingTools/TrajectoryParametrization/interface/GlobalTrajectoryParameters.h"
#include "TrackingTools/TrajectoryState/interface/FreeTrajectoryState.h"
#include "TrackingTools/TrajectoryState/interface/TrajectoryStateOnSurface.h"

namespace {

  // The curvilinear covariance of a seed-state row, as the producer builds the error of its seed.
  struct CurvilinearCovariance {
    double matrix[5][5];

    // the diagonal is positive
    bool positiveDiagonal() const {
      for (int i = 0; i < 5; ++i)
        if (!(matrix[i][i] > 0.))
          return false;
      return true;
    }

    // positive-definite: the Cholesky factorisation of the symmetric matrix exists with positive pivots
    bool positiveDefinite() const {
      double l[5][5] = {};
      for (int i = 0; i < 5; ++i)
        for (int j = 0; j <= i; ++j) {
          double sum = matrix[i][j];
          for (int k = 0; k < j; ++k)
            sum -= l[i][k] * l[j][k];
          if (i == j) {
            if (!(sum > 0.))
              return false;
            l[i][i] = std::sqrt(sum);
          } else {
            l[i][j] = sum / l[j][j];
          }
        }
      return true;
    }
  };

  // A seed-state row: its fit state and what is done with it.
  struct StateCheck {
    bool finite;
    bool positiveNativeDiagonal;
  };

  // the checks of a row of a seed-state block: all stored values finite; the native diagonals (pp, xx, kk of the
  // circle block, cc and zz of the line block) positive
  StateCheck checkState(lst::SeedStateConst const& v, uint32_t i) {
    bool finite = std::isfinite(v.x()[i]) && std::isfinite(v.y()[i]) && std::isfinite(v.z()[i]) &&
                  std::isfinite(v.phi()[i]) && std::isfinite(v.cotTheta()[i]) && std::isfinite(v.kappa()[i]);
    for (int k = 0; k < 6; ++k)
      finite = finite && std::isfinite(v.covCircle()[i][k]);
    for (int k = 0; k < 3; ++k)
      finite = finite && std::isfinite(v.covLine()[i][k]);
    const bool positive = v.covCircle()[i][0] > 0.f && v.covCircle()[i][2] > 0.f && v.covCircle()[i][5] > 0.f &&
                          v.covLine()[i][0] > 0.f && v.covLine()[i][2] > 0.f;
    return {finite, positive};
  }

  CurvilinearCovariance curvilinearCovariance(lst::SeedStateConst const& v, uint32_t i, float bField) {
    CurvilinearCovariance result;
    lst::blfToCurvilinearCovariance(
        v.kappa()[i], v.cotTheta()[i], bField, v.covCircle()[i], v.covLine()[i], result.matrix);
    return result;
  }

  // The state of a row stepped onto the surface of the seed's last hit. tsos is invalid if the step failed or could
  // not be made.
  struct OnSurface {
    bool propagated = false;
    double pathLength = 0.;
    uint32_t lastHitDetId = 0;
    bool curvilinearPositiveDefinite = false;
    TrajectoryStateOnSurface tsos;
  };

  // The column functions: called with null pointers to declare the columns, with the data to fill them.

  // every column of a seed-state block
  void stateBlockColumns(DumpTree& t, lst::SeedStateConst const* v, uint32_t i) {
    t.column("type", [&] { return v->type()[i]; });
    t.column("status", [&] { return v->status()[i]; });
    t.column("x", [&] { return v->x()[i]; });
    t.column("y", [&] { return v->y()[i]; });
    t.column("z", [&] { return v->z()[i]; });
    t.column("phi", [&] { return v->phi()[i]; });
    t.column("cotTheta", [&] { return v->cotTheta()[i]; });
    t.column("kappa", [&] { return v->kappa()[i]; });
    for (int k = 0; k < 6; ++k)
      t.column("covCircle_" + std::to_string(k), [&]() -> float { return v->covCircle()[i][k]; });
    for (int k = 0; k < 3; ++k)
      t.column("covLine_" + std::to_string(k), [&]() -> float { return v->covLine()[i][k]; });
    t.column("charge", [&] { return v->charge()[i]; });
    t.column("nFit", [&] { return v->nFit()[i]; });
    t.column("refFallback", [&] { return v->refFallback()[i]; });
    t.column("pixelSeedIndex", [&] { return v->pixelSeedIndex()[i]; });
    t.column("stateHit", [&] { return v->stateHit()[i]; });
  }

  // every column of a seed-state block, plus the hit hash of the seed the row addresses
  void stateColumns(DumpTree& t, lst::SeedStateConst const* v, uint32_t i, uint64_t hitHash) {
    stateBlockColumns(t, v, i);
    t.column("hitHash", [&]() -> uint64_t { return hitHash; });
  }

  void extraColumns(DumpTree& t, lst::PixelSeedStateExtraConst const* v, uint32_t i) {
    t.column("nITHits", [&] { return v->nITHits()[i]; });
  }

  void stateScalarColumns(DumpTree& t, lst::PixelSeedStatesConstView const* v) {
    t.column("B", [&]() -> float { return v->state().B(); });
    t.column("itB", [&]() -> float { return v->itState().B(); });
    t.column("nTracks", [&]() -> uint32_t { return v->extra().nTracks(); });
    t.column("nNotFitted", [&]() -> uint32_t { return v->extra().nNotFitted(); });
    t.column("nNonFinite", [&]() -> uint32_t { return v->extra().nNonFinite(); });
    t.column("nChargeMismatch", [&]() -> uint32_t { return v->extra().nChargeMismatch(); });
    t.column("nNonPositiveVariance", [&]() -> uint32_t { return v->extra().nNonPositiveVariance(); });
    t.column("nITCandidates", [&]() -> uint32_t { return v->extra().nITCandidates(); });
    t.column("nITTooFewHits", [&]() -> uint32_t { return v->extra().nITTooFewHits(); });
    t.column("nITNonFinite", [&]() -> uint32_t { return v->extra().nITNonFinite(); });
    t.column("nITChargeMismatch", [&]() -> uint32_t { return v->extra().nITChargeMismatch(); });
    t.column("nITNonPositiveVariance", [&]() -> uint32_t { return v->extra().nITNonPositiveVariance(); });
    t.column("nPCANotConverged", [&]() -> uint32_t { return v->extra().nPCANotConverged(); });
    t.column("nPCANonFinite", [&]() -> uint32_t { return v->extra().nPCANonFinite(); });
    t.column("nStateRows", [&]() -> uint32_t { return v->state().metadata().size(); });
    t.column("nITStateRows", [&]() -> uint32_t { return v->itState().metadata().size(); });
    t.column("nExtraRows", [&]() -> uint32_t { return v->extra().metadata().size(); });
  }

  // The state on the surface, in the columns of the seeds tree of LSTInputDumper (zero where there is no state).
  // localError_k is the stored order of PTrajectoryStateOnDet::error(k), the lower triangle of the symmetric 5x5 local
  // error matrix, row by row: (0,0), (1,0), (1,1), (2,0), ..., (4,4) as k = 14, in float as stored. curvilinearError_k
  // is the upper triangle row by row: k = 0..4 the first row (0,0), ..., (0,4), k = 5..8 the second row from the
  // diagonal, and so on up to (4,4) as k = 14.
  void onSurfaceColumns(DumpTree& t, OnSurface const* s) {
    auto const valid = [&] { return s->tsos.isValid(); };
    t.column("propagated", [&]() -> bool { return s->propagated; });
    t.column("pathLength", [&]() -> double { return s->propagated ? s->pathLength : 0.; });
    t.column("lastHitDetId", [&]() -> uint32_t { return s->lastHitDetId; });
    t.column("preStepCurvilinearPosDef", [&]() -> bool { return s->curvilinearPositiveDefinite; });
    t.column("globalX", [&]() -> float { return valid() ? s->tsos.globalPosition().x() : 0.f; });
    t.column("globalY", [&]() -> float { return valid() ? s->tsos.globalPosition().y() : 0.f; });
    t.column("globalZ", [&]() -> float { return valid() ? s->tsos.globalPosition().z() : 0.f; });
    t.column("globalPx", [&]() -> float { return valid() ? s->tsos.globalMomentum().x() : 0.f; });
    t.column("globalPy", [&]() -> float { return valid() ? s->tsos.globalMomentum().y() : 0.f; });
    t.column("globalPz", [&]() -> float { return valid() ? s->tsos.globalMomentum().z() : 0.f; });
    t.column("charge", [&]() -> int { return valid() ? s->tsos.charge() : 0; });
    for (int k = 0; k < 5; ++k)
      t.column("localParameters_" + std::to_string(k),
               [&]() -> double { return valid() ? s->tsos.localParameters().vector()[k] : 0.; });
    for (int row = 0, k = 0; row < 5; ++row)
      for (int col = 0; col <= row; ++col, ++k)
        t.column("localError_" + std::to_string(k), [&]() -> float {
          return valid() && s->tsos.hasError() ? static_cast<float>(s->tsos.localError().matrix()(row, col)) : 0.f;
        });
    for (int row = 0, k = 0; row < 5; ++row)
      for (int col = row; col < 5; ++col, ++k)
        t.column("curvilinearError_" + std::to_string(k), [&]() -> double {
          return valid() && s->tsos.hasError() ? s->tsos.curvilinearError().matrix()(row, col) : 0.;
        });
  }

  void hitsITColumns(DumpTree& t, lst::HitsITConst const* v, uint32_t i) {
    t.column("idxs", [&] { return v->idxs()[i]; });
    t.column("xs", [&] { return v->xs()[i]; });
    t.column("ys", [&] { return v->ys()[i]; });
    t.column("zs", [&] { return v->zs()[i]; });
    for (int k = 0; k < 6; ++k)
      t.column("cov_" + std::to_string(k), [&]() -> float { return v->cov()[i][k]; });
  }

  void newScalarColumns(DumpTree& t, lst::HitsBaseConst const* v) {
    t.column("B", [&]() -> float { return v->B(); });
  }

}  // namespace

class LSTSeedStateDumper : public edm::one::EDAnalyzer<edm::one::SharedResources> {
public:
  explicit LSTSeedStateDumper(edm::ParameterSet const& iConfig);
  ~LSTSeedStateDumper() override = default;

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

private:
  void beginJob() override;
  void analyze(edm::Event const& iEvent, edm::EventSetup const& iSetup) override;
  void endJob() override;

  // a token for a non-empty input tag; an empty label disables the product
  template <typename T>
  edm::EDGetTokenT<T> optionalConsumes(edm::InputTag const& tag) {
    return tag.label().empty() ? edm::EDGetTokenT<T>() : consumes<T>(tag);
  }
  // the product, or nullptr when it is missing or disabled; a missing one is flagged in missingNow
  template <typename T>
  T const* product(edm::Event const& iEvent, edm::EDGetTokenT<T> const& token, bool& missingNow);
  // the state of a row stepped onto the surface of the last hit of its pixel track (trackHits: the tracks' rechits
  // by seed index, null if there are none)
  OnSurface stepOntoLastHit(lst::SeedStateConst const& state,
                            uint32_t row,
                            float bField,
                            HitLists const* trackHits,
                            TrackerGeometry const& tracker,
                            MagneticField const& field,
                            Propagator const& propagator);
  void countMissing(DumpTree const* tree);
  void addTree(std::unique_ptr<DumpTree>& tree, edm::Service<TFileService>& fs, std::string name, auto&& columns);

  const edm::InputTag statesTag_;
  const edm::InputTag lstInputTag_;
  const edm::InputTag seedsTag_;
  const edm::InputTag pixelTracksTag_;
  const edm::InputTag pixelTrackHitsTag_;

  const edm::EDGetTokenT<lst::PixelSeedStatesHostCollection> statesToken_;
  const edm::EDGetTokenT<lst::LSTInputHostCollection> lstInputToken_;
  const edm::EDGetTokenT<TrajectorySeedCollection> seedsToken_;
  const edm::EDGetTokenT<reco::TrackCollection> pixelTracksToken_;
  const edm::EDGetTokenT<lst::LSTPixelTrackHits> pixelTrackHitsToken_;
  const edm::ESGetToken<TrackerGeometry, TrackerDigiGeometryRecord> geometryToken_;
  const edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> fieldToken_;
  const edm::ESGetToken<Propagator, TrackingComponentsRecord> propagatorToken_;

  // the trees, created in beginJob; the module is an edm::one module, so they are filled serially
  std::unique_ptr<DumpTree> stateTree_, itStateTree_, extraTree_, scalarsTree_, onSurfaceTree_;
  std::unique_ptr<DumpTree> hitsITTree_, newScalarsTree_;
  std::vector<DumpTree const*> trees_;

  // events in which an input of each tree was missing, by tree name; the name of the pixel-track hash check and of
  // the comparison of the pointer product with the seeds are not trees
  std::vector<std::pair<std::string, unsigned long long>> missing_;
  unsigned long long nEvents_ = 0;
  static constexpr char kHashCheckName[] = "pixel-track hash check";
  static constexpr char kHitsVsSeedsName[] = "pixel-track rechits against the seeds";

  // counts summed over the events, reported at the end of the job
  struct BlockCounts {
    unsigned long long nRows = 0;
    unsigned long long nOk = 0;
    unsigned long long nOkNonFinite = 0;
    unsigned long long nOkNonPositiveNativeDiagonal = 0;
  };
  BlockCounts stateCounts_, itStateCounts_;
  unsigned long long nCurvilinearNonPositiveDiagonal_ = 0;
  unsigned long long nCurvilinearNotPositiveDefinite_ = 0;
  unsigned long long nOnSurfaceRows_ = 0;
  unsigned long long nPropagationFailed_ = 0;
  unsigned long long nOnSurfaceNoSeed_ = 0;
  unsigned long long nOnSurfaceNoSurface_ = 0;
  unsigned long long nOnSurfaceNotFinite_ = 0;
  unsigned long long nHitHashUnresolved_ = 0;
  unsigned long long nSeedsNotInPixelTracks_ = 0;
  unsigned long long nEventsStateBlocksInconsistent_ = 0;
  unsigned long long nEventsInputBlocksInconsistent_ = 0;
  // the pointer product against the seeds, where both are read: events compared, events where the number of tracks
  // differs, seed indices whose hits differ; events whose pointer product has inconsistent offsets (not read)
  unsigned long long nEventsHitsVsSeeds_ = 0;
  unsigned long long nEventsHitsVsSeedsCountMismatch_ = 0;
  unsigned long long nHitsVsSeedsMismatch_ = 0;
  unsigned long long nEventsPixelTrackHitsInconsistent_ = 0;
};

LSTSeedStateDumper::LSTSeedStateDumper(edm::ParameterSet const& iConfig)
    : statesTag_(iConfig.getParameter<edm::InputTag>("seedStates")),
      lstInputTag_(iConfig.getParameter<edm::InputTag>("lstInput")),
      seedsTag_(iConfig.getParameter<edm::InputTag>("seeds")),
      pixelTracksTag_(iConfig.getParameter<edm::InputTag>("pixelTracks")),
      pixelTrackHitsTag_(iConfig.getParameter<edm::InputTag>("pixelTrackHits")),
      statesToken_(optionalConsumes<lst::PixelSeedStatesHostCollection>(statesTag_)),
      lstInputToken_(optionalConsumes<lst::LSTInputHostCollection>(lstInputTag_)),
      seedsToken_(optionalConsumes<TrajectorySeedCollection>(seedsTag_)),
      pixelTracksToken_(optionalConsumes<reco::TrackCollection>(pixelTracksTag_)),
      pixelTrackHitsToken_(optionalConsumes<lst::LSTPixelTrackHits>(pixelTrackHitsTag_)),
      geometryToken_(esConsumes()),
      fieldToken_(esConsumes()),
      propagatorToken_(esConsumes(iConfig.getParameter<edm::ESInputTag>("propagator"))) {
  usesResource(TFileService::kSharedResource);
}

void LSTSeedStateDumper::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("seedStates", edm::InputTag("hltInputLST"))
      ->setComment("the seed-state product of the pixel tracks; an empty label skips a product");
  desc.add<edm::InputTag>("lstInput", edm::InputTag("hltInputLST"))
      ->setComment("the LST input (its columns beyond those that LSTInputDumper dumps)");
  desc.add<edm::InputTag>("seeds", edm::InputTag("hltInputLST"))
      ->setComment(
          "the trajectory seeds, one per row of the seed-state product; empty for a menu whose LST input makes none "
          "(addLSTChecks sets it)");
  desc.add<edm::InputTag>("pixelTracks", edm::InputTag("hltPhase2PixelTracks"))
      ->setComment("the pixel tracks, to check that every row's hit hash is one of theirs");
  desc.add<edm::InputTag>("pixelTrackHits", edm::InputTag(""))
      ->setComment(
          "the rechits of the fitted pixel tracks by seed index (lst::LSTPixelTrackHits); empty: the seeds' hits "
          "(addLSTChecks sets it)");
  desc.add<edm::ESInputTag>("propagator", edm::ESInputTag("", "AnyDirectionAnalyticalPropagator"))
      ->setComment("the propagator that steps the state onto the surface of the last hit");
  descriptions.addWithDefaultLabel(desc);
}

void LSTSeedStateDumper::addTree(std::unique_ptr<DumpTree>& tree,
                                 edm::Service<TFileService>& fs,
                                 std::string name,
                                 auto&& columns) {
  tree = std::make_unique<DumpTree>(*fs, std::move(name), columns);
  trees_.push_back(tree.get());
}

void LSTSeedStateDumper::beginJob() {
  edm::Service<TFileService> fs;

  const bool haveTrackHits = !seedsToken_.isUninitialized() || !pixelTrackHitsToken_.isUninitialized();
  if (!haveTrackHits)
    edm::LogWarning("LSTSeedStateDumper")
        << "the seeds and pixelTrackHits input tags are empty: the hitHash column, the step onto the last hit's "
           "surface (the _onSurface tree) and the curvilinear checks are disabled";

  if (!statesToken_.isUninitialized()) {
    auto const name = treeName(statesTag_);
    addTree(stateTree_, fs, name + "_state", [](DumpTree& t) { stateColumns(t, nullptr, 0, 0); });
    addTree(itStateTree_, fs, name + "_itState", [](DumpTree& t) { stateColumns(t, nullptr, 0, 0); });
    addTree(extraTree_, fs, name + "_extra", [](DumpTree& t) { extraColumns(t, nullptr, 0); });
    addTree(scalarsTree_, fs, name + "_scalars", [](DumpTree& t) { stateScalarColumns(t, nullptr); });
    if (haveTrackHits)
      addTree(onSurfaceTree_, fs, name + "_onSurface", [](DumpTree& t) { onSurfaceColumns(t, nullptr); });
  }
  if (!lstInputToken_.isUninitialized()) {
    auto const name = treeName(lstInputTag_);
    addTree(hitsITTree_, fs, name + "_hitsIT", [](DumpTree& t) { hitsITColumns(t, nullptr, 0); });
    addTree(newScalarsTree_, fs, name + "_newScalars", [](DumpTree& t) { newScalarColumns(t, nullptr); });
  }

  for (auto const* tree : trees_)
    missing_.emplace_back(tree->name(), 0);
  if (haveTrackHits && !pixelTracksToken_.isUninitialized())
    missing_.emplace_back(kHashCheckName, 0);
  if (!seedsToken_.isUninitialized() && !pixelTrackHitsToken_.isUninitialized())
    missing_.emplace_back(kHitsVsSeedsName, 0);

  auto* columns = fs->make<TTree>("columns", "tree, column and C++ type of every dumped column");
  std::string treeColumn, column, ctype;
  columns->Branch("tree", &treeColumn);
  columns->Branch("column", &column);
  columns->Branch("ctype", &ctype);
  for (auto const* tree : trees_)
    for (size_t icolumn = 0; icolumn < tree->columnNames().size(); ++icolumn) {
      treeColumn = tree->name();
      column = tree->columnNames()[icolumn];
      ctype = tree->columnTypes()[icolumn];
      columns->Fill();
    }
  // the branch buffers are locals: detach the tree from them
  columns->ResetBranchAddresses();
}

void LSTSeedStateDumper::countMissing(DumpTree const* tree) {
  if (tree == nullptr)
    return;
  for (auto& [name, count] : missing_)
    if (name == tree->name())
      ++count;
}

template <typename T>
T const* LSTSeedStateDumper::product(edm::Event const& iEvent, edm::EDGetTokenT<T> const& token, bool& missingNow) {
  if (token.isUninitialized())
    return nullptr;
  auto const handle = iEvent.getHandle(token);
  if (handle.isValid())
    return handle.product();
  missingNow = true;
  return nullptr;
}

OnSurface LSTSeedStateDumper::stepOntoLastHit(lst::SeedStateConst const& state,
                                              uint32_t row,
                                              float bField,
                                              HitLists const* trackHits,
                                              TrackerGeometry const& tracker,
                                              MagneticField const& field,
                                              Propagator const& propagator) {
  OnSurface result;
  auto const covariance = curvilinearCovariance(state, row, bField);
  const bool positiveDiagonal = covariance.positiveDiagonal();
  result.curvilinearPositiveDefinite = positiveDiagonal && covariance.positiveDefinite();
  if (!positiveDiagonal)
    ++nCurvilinearNonPositiveDiagonal_;
  if (!result.curvilinearPositiveDefinite)
    ++nCurvilinearNotPositiveDefinite_;

  if (trackHits == nullptr || row >= trackHits->size() || (*trackHits)[row].empty()) {
    ++nOnSurfaceNoSeed_;
    return result;
  }
  auto const& lastHit = *(*trackHits)[row].back();
  result.lastHitDetId = lastHit.geographicalId().rawId();
  auto const* det = tracker.idToDet(DetId(result.lastHitDetId));
  if (det == nullptr) {
    ++nOnSurfaceNoSurface_;
    return result;
  }
  // a row with a non-finite value or kappa = 0 has no free state; it is a failed step, counted as such
  const StateCheck check = checkState(state, row);
  if (!check.finite || state.kappa()[row] == 0.f) {
    ++nOnSurfaceNotFinite_;
    ++nPropagationFailed_;
    return result;
  }

  // the free state exactly as the producer builds it for its seed: float momentum, the charge of the row, the
  // curvilinear error of the stored covariance
  AlgebraicSymMatrix55 curvilinear;
  for (int i = 0; i < 5; ++i)
    for (int j = i; j < 5; ++j)
      curvilinear(i, j) = covariance.matrix[i][j];
  const float pt = bField / std::abs(state.kappa()[row]);
  const float phi = state.phi()[row];
  const FreeTrajectoryState freeState(
      GlobalTrajectoryParameters(GlobalPoint(state.x()[row], state.y()[row], state.z()[row]),
                                 GlobalVector(pt * std::cos(phi), pt * std::sin(phi), pt * state.cotTheta()[row]),
                                 state.charge()[row],
                                 &field),
      CurvilinearTrajectoryError(curvilinear));
  auto const stepped = propagator.propagateWithPath(freeState, det->surface());
  if (stepped.first.isValid()) {
    result.propagated = true;
    result.pathLength = stepped.second;
    result.tsos = stepped.first;
  } else {
    ++nPropagationFailed_;
  }
  return result;
}

void LSTSeedStateDumper::analyze(edm::Event const& iEvent, edm::EventSetup const& iSetup) {
  ++nEvents_;
  auto const id = iEvent.id();

  bool statesMissing = false, lstInputMissing = false, seedsMissing = false, pixelTracksMissing = false,
       pointerMissing = false;
  auto const* states = product(iEvent, statesToken_, statesMissing);
  auto const* input = product(iEvent, lstInputToken_, lstInputMissing);
  auto const* seeds = product(iEvent, seedsToken_, seedsMissing);
  auto const* tracks = product(iEvent, pixelTracksToken_, pixelTracksMissing);
  auto const* pointers = product(iEvent, pixelTrackHitsToken_, pointerMissing);

  // the rechits of the fitted pixel tracks by seed index: from the pointer product when it is configured, else from
  // the seeds; with both, they must agree
  HitLists seedHits, pointerHits;
  if (seeds != nullptr)
    seedHits.fromSeeds(*seeds);
  HitLists const* trackHits = nullptr;
  bool trackHitsMissing = false;
  if (!pixelTrackHitsToken_.isUninitialized()) {
    trackHitsMissing = pointerMissing;
    if (pointers != nullptr) {
      if (pointerHits.fromOffsets(pointers->offsets, pointers->hits)) {
        trackHits = &pointerHits;
      } else {
        ++nEventsPixelTrackHitsInconsistent_;
        trackHitsMissing = true;
      }
    }
    if (trackHits != nullptr && seeds != nullptr) {
      ++nEventsHitsVsSeeds_;
      if (pointerHits.size() != seedHits.size())
        ++nEventsHitsVsSeedsCountMismatch_;
      for (uint32_t i = 0; i < std::min(pointerHits.size(), seedHits.size()); ++i)
        if (!sameHitList(pointerHits[i], seedHits[i]))
          ++nHitsVsSeedsMismatch_;
    }
  } else if (!seedsToken_.isUninitialized()) {
    trackHitsMissing = seedsMissing;
    if (seeds != nullptr)
      trackHits = &seedHits;
  }

  // the hit hash of every fitted pixel track: the one of the row that addresses it
  std::vector<uint64_t> seedHashes;
  if (trackHits != nullptr) {
    seedHashes.reserve(trackHits->size());
    for (uint32_t i = 0; i < trackHits->size(); ++i)
      seedHashes.push_back(hitListHash((*trackHits)[i]));
  }

  if (states != nullptr) {
    const lst::PixelSeedStatesConstView view = states->const_view();
    const lst::SeedStateConst full = view.state();
    const lst::SeedStateConst itOnly = view.itState();
    const lst::PixelSeedStateExtraConst extra = view.extra();
    const uint32_t nRows = full.metadata().size();
    // the blocks of one product have the same size; if not, every block is clamped to the smallest
    const uint32_t nItRows = std::min<uint32_t>(itOnly.metadata().size(), nRows);
    const uint32_t nExtraRows = std::min<uint32_t>(extra.metadata().size(), nRows);
    if (nItRows != nRows || nExtraRows != nRows)
      ++nEventsStateBlocksInconsistent_;
    auto const hashOf = [&](uint32_t row) -> uint64_t { return row < seedHashes.size() ? seedHashes[row] : 0; };

    for (uint32_t row = 0; row < nRows; ++row) {
      if (trackHits != nullptr && row >= seedHashes.size())
        ++nHitHashUnresolved_;
      stateTree_->fill(id, row, [&](DumpTree& t) { stateColumns(t, &full, row, hashOf(row)); });
      ++stateCounts_.nRows;
      if (full.status()[row] == static_cast<uint8_t>(lst::SeedStateStatus::kOk)) {
        ++stateCounts_.nOk;
        auto const check = checkState(full, row);
        if (!check.finite)
          ++stateCounts_.nOkNonFinite;
        if (!check.positiveNativeDiagonal)
          ++stateCounts_.nOkNonPositiveNativeDiagonal;
      }
    }
    for (uint32_t row = 0; row < nItRows; ++row) {
      itStateTree_->fill(id, row, [&](DumpTree& t) { stateColumns(t, &itOnly, row, hashOf(row)); });
      ++itStateCounts_.nRows;
      if (itOnly.status()[row] == static_cast<uint8_t>(lst::SeedStateStatus::kOk)) {
        ++itStateCounts_.nOk;
        auto const check = checkState(itOnly, row);
        if (!check.finite)
          ++itStateCounts_.nOkNonFinite;
        if (!check.positiveNativeDiagonal)
          ++itStateCounts_.nOkNonPositiveNativeDiagonal;
      }
    }
    for (uint32_t row = 0; row < nExtraRows; ++row)
      extraTree_->fill(id, row, [&](DumpTree& t) { extraColumns(t, &extra, row); });
    scalarsTree_->fill(id, 0, [&](DumpTree& t) { stateScalarColumns(t, &view); });

    if (onSurfaceTree_ && trackHits != nullptr) {
      auto const& tracker = iSetup.getData(geometryToken_);
      auto const& field = iSetup.getData(fieldToken_);
      auto const& propagator = iSetup.getData(propagatorToken_);
      const float bField = full.B();
      for (uint32_t row = 0; row < nRows; ++row) {
        if (full.status()[row] != static_cast<uint8_t>(lst::SeedStateStatus::kOk))
          continue;
        ++nOnSurfaceRows_;
        auto const onSurface = stepOntoLastHit(full, row, bField, trackHits, tracker, field, propagator);
        onSurfaceTree_->fill(id, row, [&](DumpTree& t) { onSurfaceColumns(t, &onSurface); });
      }
    }
  }

  if (input != nullptr) {
    const lst::LSTInputConstView view = input->const_view();
    const lst::HitsBaseConst hits = view.hits();
    const lst::HitsITConst hitsIT = view.hitsIT();
    const uint32_t nHits = hits.metadata().size();
    const uint32_t nHitsOT = hits.nHitsOT();
    // the hits block holds the OT rows, then the pLS rows, as many as the hitsIT rows
    const uint32_t nOT = std::min(nHitsOT, nHits);
    if (nOT != nHitsOT || nHits - nOT != static_cast<uint32_t>(hitsIT.metadata().size()))
      ++nEventsInputBlocksInconsistent_;
    for (uint32_t i = 0; i < static_cast<uint32_t>(hitsIT.metadata().size()); ++i)
      hitsITTree_->fill(id, i, [&](DumpTree& t) { hitsITColumns(t, &hitsIT, i); });
    newScalarsTree_->fill(id, 0, [&](DumpTree& t) { newScalarColumns(t, &hits); });
  }

  // every fitted track's hit hash must be the hit hash of a pixel track
  if (trackHits != nullptr && tracks != nullptr) {
    std::unordered_set<uint64_t> trackHashes;
    for (auto const& track : *tracks)
      if (track.recHitsOk())
        trackHashes.insert(trackHitHash(track));
    for (uint64_t hash : seedHashes)
      if (!trackHashes.contains(hash))
        ++nSeedsNotInPixelTracks_;
  }

  // a tree is missing in an event if any product it is made from is: once per tree and event
  auto const flag = [&](bool missing, DumpTree const* tree) {
    if (missing)
      countMissing(tree);
  };
  flag(statesMissing || trackHitsMissing, stateTree_.get());
  flag(statesMissing || trackHitsMissing, itStateTree_.get());
  flag(statesMissing, extraTree_.get());
  flag(statesMissing, scalarsTree_.get());
  flag(statesMissing || trackHitsMissing, onSurfaceTree_.get());
  flag(lstInputMissing, hitsITTree_.get());
  flag(lstInputMissing, newScalarsTree_.get());
  if (trackHitsMissing || pixelTracksMissing)
    for (auto& [name, count] : missing_)
      if (name == kHashCheckName)
        ++count;
  if (seedsMissing || pointerMissing)
    for (auto& [name, count] : missing_)
      if (name == kHitsVsSeedsName)
        ++count;
}

void LSTSeedStateDumper::endJob() {
  std::ostringstream summary;
  summary << "LSTSeedStateDumper: " << nEvents_
          << " events; events with an input product missing, by tree (the hash check needs the pixel tracks' rechits "
             "and the pixel tracks, the comparison both the pointer product and the seeds):\n";
  for (auto const& [name, count] : missing_)
    summary << "  " << name << " " << count << "\n";
  auto const block = [&](char const* name, BlockCounts const& counts) {
    summary << name << ": " << counts.nRows << " rows, " << counts.nOk << " with status kOk; of those "
            << counts.nOkNonFinite << " with a non-finite element, " << counts.nOkNonPositiveNativeDiagonal
            << " with a non-positive native diagonal\n";
  };
  block("state", stateCounts_);
  block("itState", itStateCounts_);
  summary << "onSurface: " << nOnSurfaceRows_ << " rows (kOk full states); curvilinear error before the step with a "
          << "non-positive diagonal: " << nCurvilinearNonPositiveDiagonal_
          << ", not positive-definite (diagonal included): " << nCurvilinearNotPositiveDefinite_
          << "; failed propagations: " << nPropagationFailed_ << " (of which non-finite or kappa = 0 rows "
          << nOnSurfaceNotFinite_ << "); rows without the track's rechits: " << nOnSurfaceNoSeed_
          << ", with a last-hit detector not in the geometry: " << nOnSurfaceNoSurface_ << "\n"
          << "state rows whose seed index has no fitted track's rechits (hitHash 0): " << nHitHashUnresolved_ << "\n"
          << "fitted tracks whose hit hash is not that of a pixel track: " << nSeedsNotInPixelTracks_ << "\n"
          << "the pixel-track rechits against the seeds' hits: " << nEventsHitsVsSeeds_
          << " events compared, events with a different number of tracks " << nEventsHitsVsSeedsCountMismatch_
          << ", seed indices with different hits " << nHitsVsSeedsMismatch_
          << " (both must be 0); events whose pixel-track rechit offsets are not consistent (not read) "
          << nEventsPixelTrackHitsInconsistent_ << "\n"
          << "events whose seed-state blocks differ in size (clamped): " << nEventsStateBlocksInconsistent_ << "\n"
          << "events whose LST input blocks are not consistent with nHitsOT: " << nEventsInputBlocksInconsistent_
          << "\n";
  edm::LogWarning("LSTSeedStateDumper") << summary.str();
  // a product that never arrived leaves an empty tree: a dump that looks fine for that reason alone must not pass
  if (nEvents_ > 0) {
    std::ostringstream absent;
    for (auto const& [name, count] : missing_)
      if (count == nEvents_)
        absent << " " << name;
    if (!absent.str().empty())
      throw edm::Exception(edm::errors::ProductNotFound, "LSTSeedStateDumper")
          << "an input product was missing in every one of the " << nEvents_
          << " processed events, for the following trees:" << absent.str()
          << ". Check the input tags (an empty label skips a product).";
  }
  // the pointer product and the seeds are the same tracks in the same order: any difference is an error
  if (nEventsHitsVsSeedsCountMismatch_ != 0 || nHitsVsSeedsMismatch_ != 0 || nEventsPixelTrackHitsInconsistent_ != 0)
    throw edm::Exception(edm::errors::LogicError, "LSTSeedStateDumper")
        << "the pixel-track rechits (pixelTrackHits) and the seeds' hits disagree: " << nEventsHitsVsSeedsCountMismatch_
        << " events with a different number of tracks, " << nHitsVsSeedsMismatch_
        << " seed indices with different hits, " << nEventsPixelTrackHitsInconsistent_
        << " events with inconsistent offsets";
}

DEFINE_FWK_MODULE(LSTSeedStateDumper);

// ---------------------------------------------------------------------------------------------------------------------
// The seed states of the track candidates and the track-candidate rows (see the header of this file).

namespace {

  constexpr uint32_t kNoValue = std::numeric_limits<uint32_t>::max();

  // The checks of the track-candidate seed states, summed over the job. A name starting with bad_ counts failures.
  enum TCCheck : unsigned int {
    kEvents,
    kEventsNoCandidates,
    kEventsNoStates,
    kEventsNoOTHits,
    kEventsNoPixelSeeds,
    kEventsNoPixelTrackHits,
    kRows,
    kRowsOk,
    kRowsNotFittedPLS,
    kRowsTooFewHits,
    kRowsNonFinite,
    kRowsChargeMismatch,
    kRowsNonPositiveVariance,
    kOkOnPixelHit,
    kOkPixelHitBothSources,
    kOkStepped,
    kBadEventsStatesMissingWithCandidates,
    kBadEventsStatesWithoutCandidates,
    kBadEventsNTCsNotRows,
    kBadEventsNTCsNotCandidates,
    kBadEventsPartition,
    kBadEventsCounterMismatch,
    kBadRowsUnknownStatus,
    kBadRowsTypeMismatch,
    kBadRowsPixelSeedIndexMismatch,
    kBadRowsPLSFitted,
    kBadOkNonFinite,
    kBadOkNonPositiveNativeVariance,
    kBadOkCurvilinearNonPositiveDiagonal,
    kBadOkCurvilinearNotPositiveDefinite,
    kBadOkChargeNotSignKappa,
    kBadOkStateHitUnresolved,
    kBadOkStepFailed,
    kBadOkPixelHitPointerVsSeed,
    kBadEventsPixelTrackHitsInconsistent,
    kNTCChecks
  };

  constexpr std::array<std::string_view, kNTCChecks> kTCCheckNames{{
      "n_events",
      "n_eventsNoCandidates",
      "n_eventsNoStates",
      "n_eventsNoOTHits",
      "n_eventsNoPixelSeeds",
      "n_eventsNoPixelTrackHits",
      "n_rows",
      "n_rowsOk",
      "n_rowsNotFittedPLS",
      "n_rowsTooFewHits",
      "n_rowsNonFinite",
      "n_rowsChargeMismatch",
      "n_rowsNonPositiveVariance",
      "n_okOnPixelHit",
      "n_okPixelHitBothSources",
      "n_okStepped",
      "bad_eventsStatesMissingWithCandidates",
      "bad_eventsStatesWithoutCandidates",
      "bad_eventsNTCsNotRows",
      "bad_eventsNTCsNotCandidates",
      "bad_eventsPartition",
      "bad_eventsCounterMismatch",
      "bad_rowsUnknownStatus",
      "bad_rowsTypeMismatch",
      "bad_rowsPixelSeedIndexMismatch",
      "bad_rowsPLSFitted",
      "bad_okNonFinite",
      "bad_okNonPositiveNativeVariance",
      "bad_okCurvilinearNonPositiveDiagonal",
      "bad_okCurvilinearNotPositiveDefinite",
      "bad_okChargeNotSignKappa",
      "bad_okStateHitUnresolved",
      "bad_okStepFailed",
      "bad_okPixelHitPointerVsSeed",
      "bad_eventsPixelTrackHitsInconsistent",
  }};

  // the meaning of each check, for the end-of-job summary
  constexpr std::array<std::string_view, kNTCChecks> kTCCheckMeanings{{
      "events",
      "events without the track candidates",
      "events without the seed states",
      "events with the seed states but without the LSTOTHits",
      "events with the seed states but without the pixel-track seeds (when read)",
      "events with the seed states but without the pixel tracks' rechits (when read)",
      "seed-state rows",
      "rows with status kOk",
      "pLS rows (not fitted: their seed state is the pixel track's)",
      "rows of other types with status kNotFitted (too few hits)",
      "rows with status kNonFinite",
      "rows with status kChargeMismatch",
      "rows with status kNonPositiveVariance",
      "kOk rows whose state sits on a pixel hit",
      "of those, rows whose pixel hit was resolved through both the pointer product and the seeds",
      "kOk rows stepped onto their hit's detector",
      "events with the track candidates but without the seed states",
      "events with the seed states but without the track candidates",
      "events where nTCs differs from the number of state rows",
      "events where nTCs differs from the number of track candidates",
      "events where the kOk rows and the five reject counters do not add up to nTCs",
      "events where a reject counter differs from the number of rows of its reason",
      "rows with an unknown status",
      "rows whose type differs from the track candidate's",
      "rows whose pixelSeedIndex differs from the track candidate's (for T5 and T4: is not invalid)",
      "pLS rows whose status is not kNotFitted",
      "kOk rows with a non-finite value",
      "kOk rows with a non-positive native variance (pp, xx, kk of the circle block, cc, zz of the line block)",
      "kOk rows whose curvilinear error has a non-positive diagonal",
      "kOk rows whose curvilinear error is not positive-definite (diagonal included)",
      "kOk rows whose charge is not the sign of kappa",
      "kOk rows whose stateHit does not resolve to a rechit on a detector of the geometry",
      "kOk rows whose step onto the hit's detector failed (unresolved and non-finite rows included)",
      "kOk rows on a pixel hit whose hit differs (detId, cluster) between the pointer product and the seeds",
      "events whose pointer product of the pixel tracks' rechits has inconsistent offsets (not read)",
  }};

  constexpr bool tcCheckNamesValid() {
    for (unsigned int i = 0; i < kNTCChecks; ++i)
      if (kTCCheckNames[i].empty() || kTCCheckMeanings[i].empty() ||
          (i >= kBadEventsStatesMissingWithCandidates) != kTCCheckNames[i].starts_with("bad_"))
        return false;
    return true;
  }
  static_assert(tcCheckNamesValid(), "kTCCheckNames and kTCCheckMeanings must list every TCCheck, the bad_ ones last");

  // The state of a track-candidate row stepped onto the surface of the detector of its state's hit.
  struct TCOnSurface {
    bool isPixel = false;
    bool resolved = false;
    bool curvilinearPositiveDefinite = false;
    bool propagated = false;
    double pathLength = 0.;
    uint32_t detId = 0;
    int32_t subdet = -1;
    bool barrel = false;
    bool endcap = false;
    LocalPoint hitPosition;
    LocalError hitError;
    TrajectoryStateOnSurface tsos;
  };

  void tcScalarColumns(DumpTree& t, lst::TCSeedStatesConstView const* v, uint32_t nTrackCandidates) {
    t.column("B", [&]() -> float { return v->state().B(); });
    t.column("nTCs", [&]() -> uint32_t { return v->extra().nTCs(); });
    t.column("nNotFittedPLS", [&]() -> uint32_t { return v->extra().nNotFittedPLS(); });
    t.column("nTooFewHits", [&]() -> uint32_t { return v->extra().nTooFewHits(); });
    t.column("nNonFinite", [&]() -> uint32_t { return v->extra().nNonFinite(); });
    t.column("nChargeMismatch", [&]() -> uint32_t { return v->extra().nChargeMismatch(); });
    t.column("nNonPositiveVariance", [&]() -> uint32_t { return v->extra().nNonPositiveVariance(); });
    t.column("nStateRows", [&]() -> uint32_t { return v->state().metadata().size(); });
    t.column("nTrackCandidates", [&]() -> uint32_t { return nTrackCandidates; });
  }

  void tcOnSurfaceColumns(DumpTree& t, lst::SeedStateConst const* v, uint32_t i, TCOnSurface const* s) {
    auto const valid = [&] { return s->tsos.isValid(); };
    auto const withError = [&] { return s->tsos.isValid() && s->tsos.hasError(); };
    auto const residual = [&] { return s->tsos.isValid() && s->resolved; };
    t.column("type", [&] { return v->type()[i]; });
    t.column("nFit", [&] { return v->nFit()[i]; });
    t.column("stateHit", [&] { return v->stateHit()[i]; });
    t.column("stateHitIsPixel", [&]() -> bool { return s->isPixel; });
    t.column("stateHitResolved", [&]() -> bool { return s->resolved; });
    t.column("detId", [&]() -> uint32_t { return s->detId; });
    t.column("subdet", [&]() -> int32_t { return s->subdet; });
    t.column("barrel", [&]() -> bool { return s->barrel; });
    t.column("endcap", [&]() -> bool { return s->endcap; });
    t.column("preStepCurvilinearPosDef", [&]() -> bool { return s->curvilinearPositiveDefinite; });
    t.column("propagated", [&]() -> bool { return s->propagated; });
    t.column("pathLength", [&]() -> double { return s->propagated ? s->pathLength : 0.; });
    t.column("globalX", [&]() -> float { return valid() ? s->tsos.globalPosition().x() : 0.f; });
    t.column("globalY", [&]() -> float { return valid() ? s->tsos.globalPosition().y() : 0.f; });
    t.column("globalZ", [&]() -> float { return valid() ? s->tsos.globalPosition().z() : 0.f; });
    t.column("localX", [&]() -> float { return valid() ? s->tsos.localPosition().x() : 0.f; });
    t.column("localY", [&]() -> float { return valid() ? s->tsos.localPosition().y() : 0.f; });
    t.column("localErrXX", [&]() -> float { return withError() ? s->tsos.localError().positionError().xx() : 0.f; });
    t.column("localErrXY", [&]() -> float { return withError() ? s->tsos.localError().positionError().xy() : 0.f; });
    t.column("localErrYY", [&]() -> float { return withError() ? s->tsos.localError().positionError().yy() : 0.f; });
    t.column("hitLocalX", [&]() -> float { return s->resolved ? s->hitPosition.x() : 0.f; });
    t.column("hitLocalY", [&]() -> float { return s->resolved ? s->hitPosition.y() : 0.f; });
    t.column("hitLocalErrXX", [&]() -> float { return s->resolved ? s->hitError.xx() : 0.f; });
    t.column("hitLocalErrXY", [&]() -> float { return s->resolved ? s->hitError.xy() : 0.f; });
    t.column("hitLocalErrYY", [&]() -> float { return s->resolved ? s->hitError.yy() : 0.f; });
    t.column("residualX",
             [&]() -> float { return residual() ? s->tsos.localPosition().x() - s->hitPosition.x() : 0.f; });
    t.column("residualY",
             [&]() -> float { return residual() ? s->tsos.localPosition().y() - s->hitPosition.y() : 0.f; });
  }

  void tcRowColumns(DumpTree& t, lst::TrackCandidatesBaseConst const* v, uint32_t i, uint32_t nTrackCandidates) {
    t.column("trackCandidateType", [&] { return v->trackCandidateType()[i]; });
    t.column("pixelSeedIndex", [&] { return v->pixelSeedIndex()[i]; });
    for (int layer = 0; layer < lst::Params_TC::kLayers; ++layer)
      for (int hit = 0; hit < lst::Params_TC::kHitsPerLayer; ++hit)
        t.column("hitIndices_" + std::to_string(layer) + "_" + std::to_string(hit),
                 [&]() -> uint32_t { return v->hitIndices()[i][layer][hit]; });
    t.column("nTrackCandidates", [&]() -> uint32_t { return nTrackCandidates; });
  }

  void tcEventColumns(DumpTree& t, bool present, uint32_t nTrackCandidates) {
    t.column("present", [&]() -> bool { return present; });
    t.column("nTrackCandidates", [&]() -> uint32_t { return nTrackCandidates; });
  }

  void tcCheckColumns(DumpTree& t, std::array<unsigned long long, kNTCChecks> const* totals) {
    for (unsigned int i = 0; i < kNTCChecks; ++i)
      t.column(std::string(kTCCheckNames[i]), [&]() -> uint64_t { return (*totals)[i]; });
  }

}  // namespace

class LSTTCSeedStateDumper : public edm::one::EDAnalyzer<edm::one::SharedResources> {
public:
  explicit LSTTCSeedStateDumper(edm::ParameterSet const& iConfig);
  ~LSTTCSeedStateDumper() override = default;

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

private:
  void beginJob() override;
  void analyze(edm::Event const& iEvent, edm::EventSetup const& iSetup) override;
  void endJob() override;

  // a token for a non-empty input tag; an empty label disables the product
  template <typename T>
  edm::EDGetTokenT<T> optionalConsumes(edm::InputTag const& tag) {
    return tag.label().empty() ? edm::EDGetTokenT<T>() : consumes<T>(tag);
  }
  // the product, or nullptr when it is disabled or missing; a missing one is counted in missingCheck
  template <typename T>
  T const* product(edm::Event const& iEvent, edm::EDGetTokenT<T> const& token, TCCheck missingCheck);
  // the state of a kOk row stepped onto the surface of the detector of its state's hit
  // trackHits: the pixel tracks' rechits by seed index (the pointer product, else the seeds; null if neither);
  // seedHits: the seeds' hits when the pointer product is used too, for the comparison of the two (else null)
  TCOnSurface stepOntoStateHit(lst::SeedStateConst const& state,
                               uint32_t row,
                               lst::LSTOTHits const* otHits,
                               HitLists const* trackHits,
                               HitLists const* seedHits,
                               TrackerGeometry const& tracker,
                               MagneticField const& field,
                               Propagator const& propagator);
  void addTree(std::unique_ptr<DumpTree>& tree, edm::Service<TFileService>& fs, std::string name, auto&& columns);
  void count(TCCheck check) { ++totals_[check]; }

  const edm::InputTag statesTag_;
  const edm::InputTag candidatesTag_;

  const edm::EDGetTokenT<lst::TCSeedStatesHostCollection> statesToken_;
  const edm::EDGetTokenT<lst::TrackCandidatesBaseHostCollection> candidatesToken_;
  const edm::EDGetTokenT<lst::LSTOTHits> otHitsToken_;
  const edm::EDGetTokenT<lst::LSTPixelSeedRefs> pixelSeedRefsToken_;
  const edm::EDGetTokenT<lst::LSTPixelTrackHits> pixelTrackHitsToken_;
  const edm::ESGetToken<TrackerGeometry, TrackerDigiGeometryRecord> geometryToken_;
  const edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> fieldToken_;
  const edm::ESGetToken<Propagator, TrackingComponentsRecord> propagatorToken_;

  // the trees, created in beginJob; the module is an edm::one module, so they are filled serially
  std::unique_ptr<DumpTree> stateTree_, scalarsTree_, onSurfaceTree_, checksTree_, rowsTree_, eventsTree_;
  std::vector<DumpTree const*> trees_;

  // the job totals of the checks
  std::array<unsigned long long, kNTCChecks> totals_{};
};

LSTTCSeedStateDumper::LSTTCSeedStateDumper(edm::ParameterSet const& iConfig)
    : statesTag_(iConfig.getParameter<edm::InputTag>("tcSeedStates")),
      candidatesTag_(iConfig.getParameter<edm::InputTag>("trackCandidates")),
      statesToken_(optionalConsumes<lst::TCSeedStatesHostCollection>(statesTag_)),
      candidatesToken_(optionalConsumes<lst::TrackCandidatesBaseHostCollection>(candidatesTag_)),
      // the hits of the states are needed only with the states
      otHitsToken_(optionalConsumes<lst::LSTOTHits>(
          statesTag_.label().empty() ? edm::InputTag() : iConfig.getParameter<edm::InputTag>("lstOTHits"))),
      pixelSeedRefsToken_(optionalConsumes<lst::LSTPixelSeedRefs>(
          statesTag_.label().empty() ? edm::InputTag() : iConfig.getParameter<edm::InputTag>("pixelSeedRefs"))),
      pixelTrackHitsToken_(optionalConsumes<lst::LSTPixelTrackHits>(
          statesTag_.label().empty() ? edm::InputTag() : iConfig.getParameter<edm::InputTag>("pixelTrackHits"))),
      geometryToken_(esConsumes()),
      fieldToken_(esConsumes()),
      propagatorToken_(esConsumes(iConfig.getParameter<edm::ESInputTag>("propagator"))) {
  usesResource(TFileService::kSharedResource);
}

void LSTTCSeedStateDumper::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("tcSeedStates", edm::InputTag("hltLST"))
      ->setComment(
          "the seed-state product of the track candidates; an empty label skips it, its trees and its checks (the "
          "track-candidate rows are still dumped)");
  desc.add<edm::InputTag>("trackCandidates", edm::InputTag("hltLST"))
      ->setComment(
          "the track candidates (TrackCandidatesBase): their rows are dumped and the seed-state rows are checked "
          "against them; an empty label skips them");
  desc.add<edm::InputTag>("lstOTHits", edm::InputTag("hltInputLST"))
      ->setComment("the OT rechits in LST OT row order: the rechit of an OT stateHit is the one at its index");
  desc.add<edm::InputTag>("pixelSeedRefs", edm::InputTag("hltInputLST"))
      ->setComment(
          "the references to the trajectory seeds of the pixel tracks (lst::LSTPixelSeedRefs of the LST input), by "
          "seed index, the seeds' hits in pixel-track order: without pixelTrackHits, the rechit of a pixel stateHit k "
          "is hit k of the seed at the row's pixelSeedIndex; empty for a menu whose LST input makes no seeds "
          "(addLSTChecks sets it)");
  desc.add<edm::InputTag>("pixelTrackHits", edm::InputTag(""))
      ->setComment(
          "the rechits of the fitted pixel tracks by seed index (lst::LSTPixelTrackHits): when set, the rechit of a "
          "pixel stateHit k is hit k of the track at the row's pixelSeedIndex, compared with the seed's where both are "
          "set; empty: the seeds' hits (addLSTChecks sets it)");
  desc.add<edm::ESInputTag>("propagator", edm::ESInputTag("", "AnyDirectionAnalyticalPropagator"))
      ->setComment("the propagator that steps the state onto the surface of its hit's detector");
  descriptions.addWithDefaultLabel(desc);
}

void LSTTCSeedStateDumper::addTree(std::unique_ptr<DumpTree>& tree,
                                   edm::Service<TFileService>& fs,
                                   std::string name,
                                   auto&& columns) {
  tree = std::make_unique<DumpTree>(*fs, std::move(name), columns);
  trees_.push_back(tree.get());
}

void LSTTCSeedStateDumper::beginJob() {
  edm::Service<TFileService> fs;

  if (!statesToken_.isUninitialized()) {
    auto const name = treeName(statesTag_);
    addTree(stateTree_, fs, name + "_tcState", [](DumpTree& t) { stateBlockColumns(t, nullptr, 0); });
    addTree(scalarsTree_, fs, name + "_tcScalars", [](DumpTree& t) { tcScalarColumns(t, nullptr, 0); });
    addTree(onSurfaceTree_, fs, name + "_tcOnSurface", [](DumpTree& t) { tcOnSurfaceColumns(t, nullptr, 0, nullptr); });
    addTree(checksTree_, fs, name + "_tcChecks", [](DumpTree& t) { tcCheckColumns(t, nullptr); });
    if (candidatesToken_.isUninitialized())
      edm::LogWarning("LSTTCSeedStateDumper")
          << "the trackCandidates input tag is empty: the seed-state rows are not checked against the track candidates";
  }
  if (!candidatesToken_.isUninitialized()) {
    auto const name = treeName(candidatesTag_);
    addTree(rowsTree_, fs, name + "_tcRows", [](DumpTree& t) { tcRowColumns(t, nullptr, 0, 0); });
    addTree(eventsTree_, fs, name + "_tcEvents", [](DumpTree& t) { tcEventColumns(t, false, 0); });
  }
  if (trees_.empty())
    edm::LogWarning("LSTTCSeedStateDumper") << "both input tags are empty: nothing is dumped";

  auto* columns = fs->make<TTree>("columns", "tree, column and C++ type of every dumped column");
  std::string treeColumn, column, ctype;
  columns->Branch("tree", &treeColumn);
  columns->Branch("column", &column);
  columns->Branch("ctype", &ctype);
  for (auto const* tree : trees_)
    for (size_t icolumn = 0; icolumn < tree->columnNames().size(); ++icolumn) {
      treeColumn = tree->name();
      column = tree->columnNames()[icolumn];
      ctype = tree->columnTypes()[icolumn];
      columns->Fill();
    }
  // the branch buffers are locals: detach the tree from them
  columns->ResetBranchAddresses();
}

template <typename T>
T const* LSTTCSeedStateDumper::product(edm::Event const& iEvent,
                                       edm::EDGetTokenT<T> const& token,
                                       TCCheck missingCheck) {
  if (token.isUninitialized())
    return nullptr;
  auto const handle = iEvent.getHandle(token);
  if (handle.isValid())
    return handle.product();
  count(missingCheck);
  return nullptr;
}

TCOnSurface LSTTCSeedStateDumper::stepOntoStateHit(lst::SeedStateConst const& state,
                                                   uint32_t row,
                                                   lst::LSTOTHits const* otHits,
                                                   HitLists const* trackHits,
                                                   HitLists const* seedHits,
                                                   TrackerGeometry const& tracker,
                                                   MagneticField const& field,
                                                   Propagator const& propagator) {
  TCOnSurface result;
  auto const covariance = curvilinearCovariance(state, row, state.B());
  const bool positiveDiagonal = covariance.positiveDiagonal();
  result.curvilinearPositiveDefinite = positiveDiagonal && covariance.positiveDefinite();
  if (!positiveDiagonal)
    count(kBadOkCurvilinearNonPositiveDiagonal);
  if (!result.curvilinearPositiveDefinite)
    count(kBadOkCurvilinearNotPositiveDefinite);

  // the rechit of the state's hit
  const uint32_t stateHit = state.stateHit()[row];
  const uint32_t index = lst::stateHitIndex(stateHit);
  result.isPixel = lst::stateHitIsPixel(stateHit);
  TrackingRecHit const* hit = nullptr;
  if (!result.isPixel) {
    if (otHits != nullptr && index < otHits->hits.size())
      hit = otHits->hits[index];
  } else {
    count(kOkOnPixelHit);
    const uint32_t seedIndex = state.pixelSeedIndex()[row];
    if (trackHits != nullptr && seedIndex < trackHits->size() && index < (*trackHits)[seedIndex].size())
      hit = (*trackHits)[seedIndex][index];
    // the same hit through the seeds, where both are read
    if (hit != nullptr && seedHits != nullptr) {
      count(kOkPixelHitBothSources);
      if (seedIndex >= seedHits->size() || index >= (*seedHits)[seedIndex].size() ||
          hitIdentity(*(*seedHits)[seedIndex][index]) != hitIdentity(*hit))
        count(kBadOkPixelHitPointerVsSeed);
    }
  }
  GeomDet const* det = hit == nullptr ? nullptr : tracker.idToDet(hit->geographicalId());
  if (det == nullptr) {
    count(kBadOkStateHitUnresolved);
    count(kBadOkStepFailed);
    return result;
  }
  result.resolved = true;
  result.detId = hit->geographicalId().rawId();
  const auto subdet = det->subDetector();
  result.subdet = static_cast<int32_t>(subdet);
  result.barrel = GeomDetEnumerators::isBarrel(subdet);
  result.endcap = GeomDetEnumerators::isEndcap(subdet);
  result.hitPosition = hit->localPosition();
  result.hitError = hit->localPositionError();

  // a row with a non-finite value or kappa = 0 has no free state; it is a failed step, counted as such
  const StateCheck check = checkState(state, row);
  if (!check.finite || state.kappa()[row] == 0.f) {
    count(kBadOkStepFailed);
    return result;
  }
  // the free state as for the pixel-track rows: float momentum, the charge of the row, the curvilinear error of the
  // stored covariance
  AlgebraicSymMatrix55 curvilinear;
  for (int i = 0; i < 5; ++i)
    for (int j = i; j < 5; ++j)
      curvilinear(i, j) = covariance.matrix[i][j];
  const float pt = state.B() / std::abs(state.kappa()[row]);
  const float phi = state.phi()[row];
  const FreeTrajectoryState freeState(
      GlobalTrajectoryParameters(GlobalPoint(state.x()[row], state.y()[row], state.z()[row]),
                                 GlobalVector(pt * std::cos(phi), pt * std::sin(phi), pt * state.cotTheta()[row]),
                                 state.charge()[row],
                                 &field),
      CurvilinearTrajectoryError(curvilinear));
  auto const stepped = propagator.propagateWithPath(freeState, det->surface());
  if (stepped.first.isValid()) {
    result.propagated = true;
    result.pathLength = stepped.second;
    result.tsos = stepped.first;
    count(kOkStepped);
  } else {
    count(kBadOkStepFailed);
  }
  return result;
}

void LSTTCSeedStateDumper::analyze(edm::Event const& iEvent, edm::EventSetup const& iSetup) {
  count(kEvents);
  auto const id = iEvent.id();

  auto const* candidates = product(iEvent, candidatesToken_, kEventsNoCandidates);
  auto const* states = product(iEvent, statesToken_, kEventsNoStates);
  auto const* otHits = states != nullptr ? product(iEvent, otHitsToken_, kEventsNoOTHits) : nullptr;
  auto const* pixelSeeds = states != nullptr ? product(iEvent, pixelSeedRefsToken_, kEventsNoPixelSeeds) : nullptr;
  auto const* pointers = states != nullptr ? product(iEvent, pixelTrackHitsToken_, kEventsNoPixelTrackHits) : nullptr;
  // the pixel tracks' rechits by seed index: the pointer product when it is configured, else the seeds
  HitLists seedHits, pointerHits;
  if (pixelSeeds != nullptr)
    for (auto const& seed : pixelSeeds->seeds)
      seedHits.appendSeed(*seed);
  HitLists const* trackHits = pixelSeedRefsToken_.isUninitialized() || pixelSeeds == nullptr ? nullptr : &seedHits;
  HitLists const* comparedSeedHits = nullptr;
  if (!pixelTrackHitsToken_.isUninitialized()) {
    trackHits = nullptr;
    if (pointers != nullptr) {
      if (pointerHits.fromOffsets(pointers->offsets, pointers->hits)) {
        trackHits = &pointerHits;
        if (pixelSeeds != nullptr)
          comparedSeedHits = &seedHits;
      } else {
        count(kBadEventsPixelTrackHitsInconsistent);
      }
    }
  }

  // the track candidates: rows [0, nTrackCandidates), clamped to the size of the product
  uint32_t nCandidates = 0;
  uint32_t nTrackCandidates = kNoValue;
  std::optional<lst::TrackCandidatesBaseConst> tcs;
  if (candidates != nullptr) {
    tcs = candidates->const_view();
    nTrackCandidates = tcs->nTrackCandidates();
    nCandidates = std::min<uint32_t>(nTrackCandidates, tcs->metadata().size());
  }
  if (eventsTree_) {
    const bool present = candidates != nullptr;
    const uint32_t n = present ? nTrackCandidates : 0;
    eventsTree_->fill(id, 0, [&](DumpTree& t) { tcEventColumns(t, present, n); });
    for (uint32_t i = 0; i < nCandidates; ++i)
      rowsTree_->fill(id, i, [&](DumpTree& t) { tcRowColumns(t, &*tcs, i, nTrackCandidates); });
  }

  if (statesToken_.isUninitialized())
    return;
  if (states == nullptr) {
    if (candidates != nullptr)
      count(kBadEventsStatesMissingWithCandidates);
    return;
  }
  if (candidates == nullptr && !candidatesToken_.isUninitialized())
    count(kBadEventsStatesWithoutCandidates);

  const lst::TCSeedStatesConstView view = states->const_view();
  const lst::SeedStateConst state = view.state();
  const lst::TCSeedStateExtraConst extra = view.extra();
  const uint32_t nRows = state.metadata().size();
  scalarsTree_->fill(id, 0, [&](DumpTree& t) { tcScalarColumns(t, &view, nTrackCandidates); });
  if (extra.nTCs() != nRows)
    count(kBadEventsNTCsNotRows);
  if (candidates != nullptr && extra.nTCs() != nTrackCandidates)
    count(kBadEventsNTCsNotCandidates);

  auto const& tracker = iSetup.getData(geometryToken_);
  auto const& field = iSetup.getData(fieldToken_);
  auto const& propagator = iSetup.getData(propagatorToken_);
  // the rows of each reject reason, in the order of the counters (pLS not fitted, too few hits, non-finite, charge
  // mismatch, non-positive variance), and the kOk rows
  std::array<uint32_t, 5> byReason{};
  uint32_t nOk = 0;
  for (uint32_t row = 0; row < nRows; ++row) {
    stateTree_->fill(id, row, [&](DumpTree& t) { stateBlockColumns(t, &state, row); });
    count(kRows);
    const auto type = state.type()[row];
    const auto status = static_cast<lst::SeedStateStatus>(state.status()[row]);
    const bool isPLS = type == lst::LSTObjType::pLS;
    if (isPLS && status != lst::SeedStateStatus::kNotFitted)
      count(kBadRowsPLSFitted);

    // the row against its track candidate
    if (row < nCandidates) {
      const auto candidateType = tcs->trackCandidateType()[row];
      if (type != candidateType)
        count(kBadRowsTypeMismatch);
      const bool hasPixelSeed = candidateType == lst::LSTObjType::pT3 || candidateType == lst::LSTObjType::pT5 ||
                                candidateType == lst::LSTObjType::pLS;
      const uint32_t expected = hasPixelSeed ? tcs->pixelSeedIndex()[row] : lst::kInvalidU32Idx;
      if (state.pixelSeedIndex()[row] != expected)
        count(kBadRowsPixelSeedIndexMismatch);
    }

    switch (status) {
      case lst::SeedStateStatus::kNotFitted:
        ++byReason[isPLS ? 0 : 1];
        count(isPLS ? kRowsNotFittedPLS : kRowsTooFewHits);
        continue;
      case lst::SeedStateStatus::kNonFinite:
        ++byReason[2];
        count(kRowsNonFinite);
        continue;
      case lst::SeedStateStatus::kChargeMismatch:
        ++byReason[3];
        count(kRowsChargeMismatch);
        continue;
      case lst::SeedStateStatus::kNonPositiveVariance:
        ++byReason[4];
        count(kRowsNonPositiveVariance);
        continue;
      case lst::SeedStateStatus::kOk:
        break;
      default:
        count(kBadRowsUnknownStatus);
        continue;
    }

    // a kOk row: its checks and its step onto its hit's detector
    ++nOk;
    count(kRowsOk);
    const StateCheck check = checkState(state, row);
    if (!check.finite)
      count(kBadOkNonFinite);
    if (!check.positiveNativeDiagonal)
      count(kBadOkNonPositiveNativeVariance);
    const float kappa = state.kappa()[row];
    const int8_t charge = state.charge()[row];
    if (!((kappa > 0.f && charge == 1) || (kappa < 0.f && charge == -1)))
      count(kBadOkChargeNotSignKappa);
    auto const onSurface =
        stepOntoStateHit(state, row, otHits, trackHits, comparedSeedHits, tracker, field, propagator);
    onSurfaceTree_->fill(id, row, [&](DumpTree& t) { tcOnSurfaceColumns(t, &state, row, &onSurface); });
  }

  // the counters partition the rows: each equals the number of rows of its reason, and with the kOk rows they add up
  // to nTCs
  const std::array<uint32_t, 5> counters{{extra.nNotFittedPLS(),
                                          extra.nTooFewHits(),
                                          extra.nNonFinite(),
                                          extra.nChargeMismatch(),
                                          extra.nNonPositiveVariance()}};
  if (counters != byReason)
    count(kBadEventsCounterMismatch);
  unsigned long long sum = nOk;
  for (uint32_t counter : counters)
    sum += counter;
  if (sum != extra.nTCs())
    count(kBadEventsPartition);
}

void LSTTCSeedStateDumper::endJob() {
  std::ostringstream summary;
  summary << "LSTTCSeedStateDumper: " << totals_[kEvents] << " events, " << totals_[kEventsNoCandidates]
          << " without the track candidates";
  if (statesToken_.isUninitialized()) {
    summary << "; the seed states are not read (empty tcSeedStates tag)";
    edm::LogWarning("LSTTCSeedStateDumper") << summary.str();
    return;
  }
  summary << "; the checks of the track-candidate seed states, totals over the job (a bad_ count must be 0):\n";
  unsigned int nFailed = 0;
  for (unsigned int i = 0; i < kNTCChecks; ++i) {
    summary << "  " << kTCCheckNames[i] << " " << totals_[i] << "  (" << kTCCheckMeanings[i] << ")\n";
    if (i >= kBadEventsStatesMissingWithCandidates && totals_[i] != 0)
      ++nFailed;
  }
  if (totals_[kRows] == 0)
    summary << "NOTHING CHECKED: no seed-state row in " << totals_[kEvents] << " events\n";
  else if (nFailed == 0)
    summary << "all checks pass\n";
  else
    summary << "FAILED: " << nFailed << " checks with a non-zero bad_ count\n";
  edm::LogWarning("LSTTCSeedStateDumper") << summary.str();
  checksTree_->fill(edm::EventID(0, 0, 0), 0, [&](DumpTree& t) { tcCheckColumns(t, &totals_); });
}

DEFINE_FWK_MODULE(LSTTCSeedStateDumper);
