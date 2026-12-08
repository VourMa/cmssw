// The per-seed comparison of the track state of a trajectory seed at its last hit with simulation truth: a plain
// record, and the functions that fill it, from release classes only, for any collection of TrajectorySeeds. The DQM
// module TrajectorySeedStateValidator calls these functions and fills histograms; a per-seed tree of the same records
// can be written by another analyzer that calls the same functions, so that the two agree by construction.
//
// The record of a seed holds, as stored: the hits (DetId, pixel or not, cluster key), the state of the seed
// (PTrajectoryStateOnDet: its DetId, the local parameters q/p, dx/dz, dy/dz, x, y and the 5x5 local error, the 15
// independent entries in the stored order, row by row of the lower triangle; the state on its module's surface, global
// position and momentum, and the curvilinear error); from the truth: the best matched TrackingParticle (by hits) and,
// for a signal match, the PSimHit of that particle on the module of the state: local position, local direction,
// momentum. The module is found in the geometry by the DetId of the state, never through the rechit's det(), which is
// not stored, so the seeds may be read from a file. Residual = state - truth, pull = residual / sqrt(variance of the
// state's own local error) for the parameters x, y, dx/dz, dy/dz, q/p, where the truth is the simhit's local position
// and direction and charge / pabs. Two collections of seeds are paired seed by seed by pairingKey: the hits as (DetId,
// cluster key), sorted, so that the order of the hits does not matter.

#ifndef RecoTracker_LST_test_TrajectorySeedStateTruth_h
#define RecoTracker_LST_test_TrajectorySeedStateTruth_h

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "DataFormats/Common/interface/RefToBase.h"
#include "DataFormats/Common/interface/View.h"
#include "DataFormats/GeometrySurface/interface/Plane.h"
#include "DataFormats/SiPixelDetId/interface/PixelSubdetector.h"
#include "DataFormats/TrackerRecHit2D/interface/BaseTrackerRecHit.h"
#include "DataFormats/TrackerRecHit2D/interface/OmniClusterRef.h"
#include "DataFormats/TrackingRecHit/interface/TrackingRecHit.h"
#include "DataFormats/TrajectorySeed/interface/TrajectorySeed.h"
#include "DataFormats/TrajectoryState/interface/PTrajectoryStateOnDet.h"
#include "Geometry/CommonTopologies/interface/GeomDet.h"
#include "Geometry/TrackerGeometryBuilder/interface/TrackerGeometry.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "SimDataFormats/Associations/interface/TrackAssociation.h"
#include "SimDataFormats/TrackingAnalysis/interface/TrackingParticle.h"
#include "SimDataFormats/TrackingAnalysis/interface/TrackingParticleFwd.h"
#include "SimDataFormats/TrackingHit/interface/PSimHit.h"
#include "SimDataFormats/TrackingHit/interface/PSimHitContainer.h"
#include "SimGeneral/TrackingAnalysis/interface/SimHitTPAssociationProducer.h"
#include "TrackingTools/TrajectoryParametrization/interface/CurvilinearTrajectoryError.h"
#include "TrackingTools/TrajectoryState/interface/TrajectoryStateOnSurface.h"
#include "TrackingTools/TrajectoryState/interface/TrajectoryStateTransform.h"

namespace seedstatetruth {

  constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  constexpr int kNLocalErrors = 15;  // the independent entries of the 5x5 local error, as stored
  constexpr int kNCurvilinearErrors = 15;

  // How the simhit of a record was chosen among the simhits of the matched particle on the module of the state.
  enum SimHitSelection : int {
    kNoSimHit = 0,
    kSamePdgId = 1,    // among the hits of the particle type of the TrackingParticle
    kNonElectron = 2,  // none of that type: among the hits that are not of an electron
    kAnyParticle = 3   // none of those: among all the hits of the particle on the module
  };

  struct SeedRecord {
    // hits
    int nHits = 0;
    int nPixelHits = 0;
    int nOuterHits = 0;  // the hits that are not pixel hits (strip or outer tracker)
    std::vector<unsigned int> hitDetId;
    std::vector<unsigned char> hitIsPixel;
    std::vector<unsigned int> hitKey;  // OmniClusterRef::rawIndex() of the hit's first cluster

    // the state as stored
    unsigned int stateDetId = 0;
    bool stateDetIdIsLastHit = false;
    bool stateOk = false;  // the module is in the geometry and the state is valid on its surface
    bool stateHasError = false;
    float stateQoverP = kNaN, stateDxDz = kNaN, stateDyDz = kNaN, stateX = kNaN, stateY = kNaN;
    float localError[kNLocalErrors];
    float curvilinearError[kNCurvilinearErrors];  // upper triangle, row by row
    float globalX = kNaN, globalY = kNaN, globalZ = kNaN;
    float globalPx = kNaN, globalPy = kNaN, globalPz = kNaN;

    // truth: the best matched TrackingParticle
    bool hasMatch = false;
    int nMatches = 0;
    int tpKey = -1;
    float tpShared = kNaN;  // the quality of the association: the shared fraction of the seed's hits
    int tpPdgId = 0;
    int tpCharge = 0;
    bool tpIsSignal = false;
    float tpPt = kNaN, tpEta = kNaN, tpPhi = kNaN, tpVertexR = kNaN, tpVertexZ = kNaN;

    // truth: the simhit of a signal match on the state's module
    bool hasSimHit = false;
    int nSimHitCandidates = 0;
    int simHitSelection = kNoSimHit;
    int simHitPdgId = 0;
    float simQoverP = kNaN, simDxDz = kNaN, simDyDz = kNaN, simX = kNaN, simY = kNaN, simPabs = kNaN;

    SeedRecord() {
      std::fill(std::begin(localError), std::end(localError), kNaN);
      std::fill(std::begin(curvilinearError), std::end(curvilinearError), kNaN);
    }
  };

  inline bool isPixelDetId(unsigned int rawId) {
    DetId const id(rawId);
    return id.det() == DetId::Tracker && id.subdetId() <= PixelSubdetector::PixelEndcap;
  }

  // The hits of a seed: DetId, pixel or not, cluster key (zero for a hit that is not a tracker hit).
  inline void fillHits(TrajectorySeed const& seed, SeedRecord& record) {
    record.hitDetId.clear();
    record.hitIsPixel.clear();
    record.hitKey.clear();
    for (auto const& hit : seed.recHits()) {
      unsigned int const rawId = hit.geographicalId().rawId();
      bool const pixel = isPixelDetId(rawId);
      auto const* trackerHit = dynamic_cast<BaseTrackerRecHit const*>(&hit);
      record.hitDetId.push_back(rawId);
      record.hitIsPixel.push_back(pixel ? 1 : 0);
      record.hitKey.push_back(trackerHit != nullptr ? trackerHit->firstClusterRef().rawIndex() : 0u);
      pixel ? ++record.nPixelHits : ++record.nOuterHits;
    }
    record.nHits = static_cast<int>(record.hitDetId.size());
  }

  // The best match of a seed: the TrackingParticle with the highest quality of the reco-to-sim association.
  struct TruthMatch {
    TrackingParticleRef tp;
    double quality = 0.;
    int nMatches = 0;
    bool anySignal = false;  // one of the associated TrackingParticles is of the signal (MultiTrackValidator's pileup)
    bool valid() const { return tp.isNonnull(); }
  };

  inline TruthMatch bestMatch(reco::RecoToSimCollectionSeed const& association,
                              edm::RefToBase<TrajectorySeed> const& seedRef) {
    TruthMatch match;
    auto const found = association.find(seedRef);
    if (found == association.end())
      return match;
    for (auto const& [tp, quality] : found->val) {
      ++match.nMatches;
      match.anySignal |= tp->eventId().event() == 0 && tp->eventId().bunchCrossing() == 0;
      if (!match.valid() || quality > match.quality) {
        match.tp = tp;
        match.quality = quality;
      }
    }
    return match;
  }

  using SimHitList = SimHitTPAssociationProducer::SimHitTPAssociationList;

  // The simhit to compare a state on module detId with: among the simhits of tp on that module (the list is sorted by
  // the key of the TrackingParticle, descending, as SimHitTPAssociationProducer writes it), those of the particle
  // type of tp; if none, those not of an electron; if none, all; of those the one closest to the state in local x.
  // nCandidates is the number of simhits of tp on the module.
  inline PSimHit const* selectSimHit(TrackingParticleRef const& tp,
                                     unsigned int detId,
                                     float stateX,
                                     SimHitList const& list,
                                     int& selection,
                                     int& nCandidates) {
    selection = kNoSimHit;
    nCandidates = 0;
    auto const range = std::equal_range(
        list.begin(),
        list.end(),
        std::make_pair(tp, TrackPSimHitRef()),
        [](SimHitList::value_type const& a, SimHitList::value_type const& b) { return a.first.key() > b.first.key(); });
    PSimHit const* best[3] = {nullptr, nullptr, nullptr};  // by selection kSamePdgId, kNonElectron, kAnyParticle
    float bestDistance[3] = {
        std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
    int const tpPdgId = tp->pdgId();
    for (auto it = range.first; it != range.second; ++it) {
      PSimHit const& hit = *(it->second);
      if (hit.detUnitId() != detId)
        continue;
      ++nCandidates;
      float const distance = std::abs(hit.localPosition().x() - stateX);
      // the pools nest: the hits of the particle's type, the hits not of an electron, all the hits
      bool const inPool[3] = {hit.particleType() == tpPdgId, std::abs(hit.particleType()) != 11, true};
      for (int k = 0; k < 3; ++k)
        if (inPool[k] && distance < bestDistance[k]) {
          bestDistance[k] = distance;
          best[k] = &hit;
        }
    }
    for (int k = 0; k < 3; ++k)
      if (best[k] != nullptr) {
        selection = k + 1;
        return best[k];
      }
    return nullptr;
  }

  // Fills the state and the truth of a record whose hits are filled: the state of the seed on the surface of its
  // module (geometry by the state's DetId, never through the hit's det()), the matched TrackingParticle and its simhit.
  inline void fillState(TrajectorySeed const& seed,
                        TrackerGeometry const& geometry,
                        MagneticField const& field,
                        SeedRecord& record) {
    PTrajectoryStateOnDet const& state = seed.startingState();
    record.stateDetId = state.detId();
    record.stateDetIdIsLastHit = !record.hitDetId.empty() && record.hitDetId.back() == state.detId();
    record.stateHasError = state.hasError();
    LocalTrajectoryParameters const& parameters = state.parameters();
    record.stateQoverP = parameters.qbp();
    record.stateDxDz = parameters.dxdz();
    record.stateDyDz = parameters.dydz();
    record.stateX = parameters.position().x();
    record.stateY = parameters.position().y();
    if (record.stateHasError)
      for (int i = 0; i < kNLocalErrors; ++i)
        record.localError[i] = state.error(i);
    GeomDet const* det = geometry.idToDet(DetId(state.detId()));
    if (det == nullptr)
      return;
    TrajectoryStateOnSurface const tsos = trajectoryStateTransform::transientState(state, &det->surface(), &field);
    if (!tsos.isValid())
      return;
    record.stateOk = true;
    GlobalPoint const position = tsos.globalPosition();
    GlobalVector const momentum = tsos.globalMomentum();
    record.globalX = position.x();
    record.globalY = position.y();
    record.globalZ = position.z();
    record.globalPx = momentum.x();
    record.globalPy = momentum.y();
    record.globalPz = momentum.z();
    if (tsos.hasError()) {
      CurvilinearTrajectoryError const& curvilinear = tsos.curvilinearError();
      int k = 0;
      for (int i = 0; i < 5; ++i)
        for (int j = i; j < 5; ++j)
          record.curvilinearError[k++] = curvilinear.matrix()(i, j);
    }
  }

  inline void fillTruth(TruthMatch const& match, SimHitList const& simHits, SeedRecord& record) {
    if (!match.valid())
      return;
    TrackingParticle const& tp = *match.tp;
    record.hasMatch = true;
    record.nMatches = match.nMatches;
    record.tpKey = static_cast<int>(match.tp.key());
    record.tpShared = static_cast<float>(match.quality);
    record.tpPdgId = tp.pdgId();
    record.tpCharge = tp.charge() > 0 ? 1 : (tp.charge() < 0 ? -1 : 0);
    record.tpIsSignal = tp.eventId().event() == 0 && tp.eventId().bunchCrossing() == 0;
    record.tpPt = tp.pt();
    record.tpEta = tp.eta();
    record.tpPhi = tp.phi();
    record.tpVertexR = std::hypot(tp.vx(), tp.vy());
    record.tpVertexZ = tp.vz();
    // the simhit of a signal match: a pileup particle has none in these samples
    if (!record.tpIsSignal || !record.stateOk)
      return;
    int selection = kNoSimHit;
    PSimHit const* hit =
        selectSimHit(match.tp, record.stateDetId, record.stateX, simHits, selection, record.nSimHitCandidates);
    if (hit == nullptr)
      return;
    record.hasSimHit = true;
    record.simHitSelection = selection;
    record.simHitPdgId = hit->particleType();
    LocalPoint const position = hit->localPosition();
    LocalVector const direction = hit->localDirection();
    record.simX = position.x();
    record.simY = position.y();
    record.simDxDz = direction.z() != 0.f ? direction.x() / direction.z() : kNaN;
    record.simDyDz = direction.z() != 0.f ? direction.y() / direction.z() : kNaN;
    record.simPabs = hit->pabs();
    record.simQoverP = hit->pabs() > 0.f ? static_cast<float>(tp.charge()) / hit->pabs() : kNaN;
  }

  // The whole record of a seed.
  inline SeedRecord makeRecord(TrajectorySeed const& seed,
                               TrackerGeometry const& geometry,
                               MagneticField const& field,
                               TruthMatch const& match,
                               SimHitList const& simHits) {
    SeedRecord record;
    fillHits(seed, record);
    fillState(seed, geometry, field, record);
    fillTruth(match, simHits, record);
    return record;
  }

  // The five local parameters of the state, in the order of the stored local error: q/p, dx/dz, dy/dz, x, y.
  constexpr int kNParameters = 5;
  enum Parameter : int { kQoverP = 0, kDxDz = 1, kDyDz = 2, kX = 3, kY = 4 };
  // the index of the variance of each parameter among the stored entries of the local error (lower triangle, row by
  // row: the diagonal is at 0, 2, 5, 9, 14)
  constexpr int kLocalVarianceIndex[kNParameters] = {0, 2, 5, 9, 14};

  inline float stateParameter(SeedRecord const& record, int parameter) {
    float const values[kNParameters] = {
        record.stateQoverP, record.stateDxDz, record.stateDyDz, record.stateX, record.stateY};
    return values[parameter];
  }

  inline float simParameter(SeedRecord const& record, int parameter) {
    float const values[kNParameters] = {record.simQoverP, record.simDxDz, record.simDyDz, record.simX, record.simY};
    return values[parameter];
  }

  // Residual = state - truth (NaN without a simhit).
  inline float residual(SeedRecord const& record, int parameter) {
    return record.hasSimHit ? stateParameter(record, parameter) - simParameter(record, parameter) : kNaN;
  }

  // Pull = residual / the state's own sigma of the parameter (NaN without a simhit or a positive variance).
  inline float pull(SeedRecord const& record, int parameter) {
    float const variance = record.localError[kLocalVarianceIndex[parameter]];
    return record.hasSimHit && variance > 0.f ? residual(record, parameter) / std::sqrt(variance) : kNaN;
  }

  // The momentum of the simhit as a fraction of the momentum of the matched particle at production (NaN without a
  // simhit): a fragment, or a particle that has nearly stopped, has a small fraction.
  inline float simHitMomentumFraction(SeedRecord const& record) {
    if (!record.hasSimHit || !(record.tpPt > 0.f))
      return kNaN;
    return record.simPabs / (record.tpPt * std::cosh(record.tpEta));
  }

  // The key that pairs a seed with the same seed of another collection: its hits as (DetId, cluster key), sorted, so
  // that the order of the hits does not matter.
  inline std::vector<uint64_t> pairingKey(SeedRecord const& record) {
    std::vector<uint64_t> key(record.hitDetId.size());
    for (size_t i = 0; i < key.size(); ++i)
      key[i] = (static_cast<uint64_t>(record.hitDetId[i]) << 32) | record.hitKey[i];
    std::sort(key.begin(), key.end());
    return key;
  }

}  // namespace seedstatetruth

#endif
