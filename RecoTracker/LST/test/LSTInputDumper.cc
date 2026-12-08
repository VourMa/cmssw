// Dumps, bit for bit, what the LST input producer (hltInputLST) makes, so that two builds can be compared offline:
// either bit for bit (the hit trees, the scalars) or matched by pixel track through the hit hash (the seed trees, the
// pixel tracks' hash tree). Meant for the CPU (serial) backend: on a GPU backend the products would be host copies and
// the dump would compare device results instead.
//
// File format: as described in LSTDumpTree.h (TFileService, inside the module's directory; one TTree per part of a
// product with run, lumi, event, row and one ULong64_t raw-bits branch per column; a TTree "columns" listing
// tree, column and C++ type). The trees, named from the input tag of their product with ':' replaced by '_':
//  - <lstInput>_otHits: rows [0, nHitsOT) of the hits block of the LST input, every column of the block;
//  - <lstInput>_plsHits: rows [nHitsOT, nHits) of the hits block, every column, plus hitsIT.idxs (the original index
//    of the hit); row = position in the block minus nHitsOT;
//  - <lstInput>_scalars: nHitsOT and the size of each block, row 0;
//  - <lstInput>_pixelSeeds: every column of the pixelSeeds block, plus seedHitHash, the hit hash of the fitted pixel
//    track that the pixel seed's seedIdx points at (0 if there is none): its rechits from the pointer product
//    pixelTrackHits (lst::LSTPixelTrackHits) when that tag is set, else the hits of its trajectory seed (seeds). With
//    both set, the two must agree for every seed index (same number of tracks and the same hits in the same order),
//    else the job ends with a LogicError; a menu whose LST input makes no seeds leaves seeds empty;
//  - <seeds>_seeds: per trajectory seed, row = its index: the number of hits, the hit hash, the detId of the last hit,
//    the persistent starting state (detId, local parameters, local errors, surface side) and the state made transient
//    on the surface of its detector (global position and momentum, charge, curvilinear error);
//  - <pixelTracks>_hitHash: per pixel track, row = its index: the number of hits and the hit hash.
//
// The hit hash identifies a hit sequence independently of where the hits are stored, so a seed and the pixel track it
// was made from have the same hash, and two builds can match their seeds by pixel track. See addHit() in LSTDumpTree.h.
// The pointer product exists only on a branch with it; elsewhere a non-empty pixelTrackHits is a configuration error.

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "TTree.h"

#include "CommonTools/UtilAlgos/interface/TFileService.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/TrackReco/interface/TrackFwd.h"
#include "DataFormats/TrackerRecHit2D/interface/BaseTrackerRecHit.h"
#include "DataFormats/TrackerRecHit2D/interface/OmniClusterRef.h"
#include "DataFormats/TrackingRecHit/interface/TrackingRecHit.h"
#include "DataFormats/TrajectorySeed/interface/TrajectorySeed.h"
#include "DataFormats/TrajectorySeed/interface/TrajectorySeedCollection.h"
#include "DataFormats/TrajectoryState/interface/PTrajectoryStateOnDet.h"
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
#include "FWCore/Utilities/interface/InputTag.h"
#include "Geometry/CommonTopologies/interface/GeomDet.h"
#include "Geometry/Records/interface/TrackerDigiGeometryRecord.h"
#include "Geometry/TrackerGeometryBuilder/interface/TrackerGeometry.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "MagneticField/Records/interface/IdealMagneticFieldRecord.h"
#include "RecoTracker/LST/test/LSTDumpTree.h"
#include "RecoTracker/LSTCore/interface/LSTInputHostCollection.h"
#include "TrackingTools/TrajectoryState/interface/TrajectoryStateOnSurface.h"
#include "TrackingTools/TrajectoryState/interface/TrajectoryStateTransform.h"

// the rechits of the fitted pixel tracks by seed index exist only on a branch with their product
#if __has_include("RecoTracker/LSTCore/interface/LSTPixelTrackHits.h")
#include "RecoTracker/LSTCore/interface/LSTPixelTrackHits.h"
#define LSTINPUTDUMPER_PIXEL_TRACK_HITS
#endif

namespace {

  // The starting state of a seed, persistent and made transient on the surface of its detector. The transient state
  // is invalid if the detector is not in the geometry.
  struct SeedState {
    PTrajectoryStateOnDet const* persistent;
    TrajectoryStateOnSurface transient;
  };

  // The column functions: called with null pointers to declare the columns, with the data to fill them.

  void hitsColumns(DumpTree& t, lst::HitsBaseConst const* v, uint32_t i) {
    t.column("xs", [&] { return v->xs()[i]; });
    t.column("ys", [&] { return v->ys()[i]; });
    t.column("zs", [&] { return v->zs()[i]; });
    t.column("detid", [&] { return v->detid()[i]; });
    t.column("clustsize", [&] { return v->clustsize()[i]; });
  }

  // a pLS hit: hits row i, i >= nHitsOT; its hitsIT row is i - nHitsOT
  void plsHitsColumns(
      DumpTree& t, lst::HitsBaseConst const* v, lst::HitsITConst const* hitsIT, uint32_t nHitsOT, uint32_t i) {
    hitsColumns(t, v, i);
    t.column("idxs", [&] { return hitsIT->idxs()[i - nHitsOT]; });
  }

  void inputScalarColumns(DumpTree& t, lst::LSTInputConstView const* v) {
    t.column("nHitsOT", [&]() -> uint32_t { return v->hits().nHitsOT(); });
    t.column("nHitsRows", [&]() -> uint32_t { return v->hits().metadata().size(); });
    t.column("nPixelSeedsRows", [&]() -> uint32_t { return v->pixelSeeds().metadata().size(); });
    t.column("nHitsITRows", [&]() -> uint32_t { return v->hitsIT().metadata().size(); });
  }

  void pixelSeedsColumns(DumpTree& t, lst::PixelSeedsConst const* v, uint32_t i, uint64_t hitHash) {
    t.column("firstHit", [&] { return v->firstHit()[i]; });
    t.column("nHits", [&] { return v->nHits()[i]; });
    t.column("hitDetBits", [&] { return v->hitDetBits()[i]; });
    t.column("deltaPhi", [&] { return v->deltaPhi()[i]; });
    t.column("seedIdx", [&] { return v->seedIdx()[i]; });
    t.column("charge", [&] { return v->charge()[i]; });
    t.column("superbin", [&] { return v->superbin()[i]; });
    t.column("pixelType", [&] { return v->pixelType()[i]; });
    t.column("isQuad", [&] { return v->isQuad()[i]; });
    t.column("ptIn", [&] { return v->ptIn()[i]; });
    t.column("ptErr", [&] { return v->ptErr()[i]; });
    t.column("px", [&] { return v->px()[i]; });
    t.column("py", [&] { return v->py()[i]; });
    t.column("pz", [&] { return v->pz()[i]; });
    t.column("etaErr", [&] { return v->etaErr()[i]; });
    t.column("eta", [&] { return v->eta()[i]; });
    t.column("phi", [&] { return v->phi()[i]; });
    t.column("seedHitHash", [&]() -> uint64_t { return hitHash; });
  }

  // The columns of a trajectory seed, each in the C++ type it has. The transient state is dumped as zeros where it is
  // invalid, and its curvilinear error where it has none; both cases are counted by the analyzer.
  // curvilinearError_k is the upper triangle of the symmetric 5x5 matrix, row by row: k = 0..4 is the first row
  // (0,0), (0,1), ..., (0,4), k = 5..8 the second row from the diagonal, (1,1), ..., (1,4), and so on up to (4,4) as
  // k = 14.
  void seedColumns(DumpTree& t, TrajectorySeed const* seed, SeedState const* state) {
    t.column("nHits", [&] { return seed->nHits(); });
    t.column("hitHash", [&]() -> uint64_t { return seedHitHash(*seed); });
    t.column("lastHitDetId", [&]() -> uint32_t {
      return seed->nHits() == 0 ? 0 : std::prev(seed->recHits().end())->geographicalId().rawId();
    });
    t.column("detId", [&] { return state->persistent->detId(); });
    for (int k = 0; k < 5; ++k)
      t.column("localParameters_" + std::to_string(k),
               [&]() -> double { return state->persistent->parameters().vector()[k]; });
    // localError_k is the stored order of PTrajectoryStateOnDet::error(k), the lower triangle of the symmetric 5x5
    // local error matrix, row by row: (0,0), (1,0), (1,1), (2,0), (2,1), (2,2), ..., (4,4) as k = 14 (the loop of
    // trajectoryStateTransform::transientState fills it this way)
    for (int k = 0; k < 15; ++k)
      t.column("localError_" + std::to_string(k), [&]() -> float { return state->persistent->error(k); });
    t.column("surfaceSide", [&]() -> int { return state->persistent->surfaceSide(); });

    t.column("globalX",
             [&]() -> float { return state->transient.isValid() ? state->transient.globalPosition().x() : 0.f; });
    t.column("globalY",
             [&]() -> float { return state->transient.isValid() ? state->transient.globalPosition().y() : 0.f; });
    t.column("globalZ",
             [&]() -> float { return state->transient.isValid() ? state->transient.globalPosition().z() : 0.f; });
    t.column("globalPx",
             [&]() -> float { return state->transient.isValid() ? state->transient.globalMomentum().x() : 0.f; });
    t.column("globalPy",
             [&]() -> float { return state->transient.isValid() ? state->transient.globalMomentum().y() : 0.f; });
    t.column("globalPz",
             [&]() -> float { return state->transient.isValid() ? state->transient.globalMomentum().z() : 0.f; });
    t.column("charge", [&]() -> int { return state->transient.isValid() ? state->transient.charge() : 0; });
    for (int row = 0, k = 0; row < 5; ++row)
      for (int col = row; col < 5; ++col, ++k)
        t.column("curvilinearError_" + std::to_string(k), [&]() -> double {
          return state->transient.isValid() && state->transient.hasError()
                     ? state->transient.curvilinearError().matrix()(row, col)
                     : 0.;
        });
  }

  // a pixel track's hits as the hit hash; a track without its hits has none and counts as 0 hits
  void trackHitHashColumns(DumpTree& t, reco::Track const* track, bool hasHits) {
    t.column("nHits", [&]() -> uint32_t { return hasHits ? track->recHitsSize() : 0; });
    t.column("hitHash", [&]() -> uint64_t { return hasHits ? trackHitHash(*track) : ContentHash().value(); });
  }

}  // namespace

class LSTInputDumper : public edm::one::EDAnalyzer<edm::one::SharedResources> {
public:
  explicit LSTInputDumper(edm::ParameterSet const& iConfig);
  ~LSTInputDumper() override = default;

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
  // the product, or nullptr when it is missing, which is counted in each of the given trees
  template <typename T, typename... Trees>
  T const* product(edm::Event const& iEvent, edm::EDGetTokenT<T> const& token, Trees const&... trees);
  void countMissing(std::unique_ptr<DumpTree> const& tree);

  const edm::InputTag lstInputTag_;
  const edm::InputTag seedsTag_;
  const edm::InputTag pixelTracksTag_;
  const edm::InputTag pixelTrackHitsTag_;

  const edm::EDGetTokenT<lst::LSTInputHostCollection> lstInputToken_;
  const edm::EDGetTokenT<TrajectorySeedCollection> seedsToken_;
  const edm::EDGetTokenT<reco::TrackCollection> pixelTracksToken_;
#ifdef LSTINPUTDUMPER_PIXEL_TRACK_HITS
  const edm::EDGetTokenT<lst::LSTPixelTrackHits> pixelTrackHitsToken_;
#endif
  const edm::ESGetToken<TrackerGeometry, TrackerDigiGeometryRecord> geometryToken_;
  const edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> fieldToken_;

  // the trees, created in beginJob; the module is an edm::one module, so they are filled serially
  std::unique_ptr<DumpTree> otHitsTree_, plsHitsTree_, scalarsTree_, pixelSeedsTree_;
  std::unique_ptr<DumpTree> seedsTree_;
  std::unique_ptr<DumpTree> pixelTracksTree_;

  // events in which each product was missing, by tree name
  std::vector<std::pair<std::string, unsigned long long>> missing_;
  unsigned long long nEvents_ = 0;

  // rows that are dumped as a default value or that had to be clamped, reported at the end of the job
  unsigned long long nSeedHitHashUnresolved_ = 0;
  unsigned long long nSeedsWithoutSurface_ = 0;
  unsigned long long nSeedsWithoutError_ = 0;
  unsigned long long nTracksWithoutHits_ = 0;
  unsigned long long nEventsBlocksInconsistent_ = 0;
  // the pointer product against the seeds, where both are read: events compared, events where the number of tracks
  // differs, seed indices whose hits differ, events where the pointer product's offsets are not consistent
  unsigned long long nEventsHitsVsSeeds_ = 0;
  unsigned long long nEventsHitsVsSeedsCountMismatch_ = 0;
  unsigned long long nHitsVsSeedsMismatch_ = 0;
  unsigned long long nEventsPixelTrackHitsInconsistent_ = 0;
  static constexpr char kPixelTrackHitsName[] = "pixel-track rechits (pixelTrackHits)";
};

LSTInputDumper::LSTInputDumper(edm::ParameterSet const& iConfig)
    : lstInputTag_(iConfig.getParameter<edm::InputTag>("lstInput")),
      seedsTag_(iConfig.getParameter<edm::InputTag>("seeds")),
      pixelTracksTag_(iConfig.getParameter<edm::InputTag>("pixelTracks")),
      pixelTrackHitsTag_(iConfig.getParameter<edm::InputTag>("pixelTrackHits")),
      lstInputToken_(optionalConsumes<lst::LSTInputHostCollection>(lstInputTag_)),
      seedsToken_(optionalConsumes<TrajectorySeedCollection>(seedsTag_)),
      pixelTracksToken_(optionalConsumes<reco::TrackCollection>(pixelTracksTag_)),
#ifdef LSTINPUTDUMPER_PIXEL_TRACK_HITS
      pixelTrackHitsToken_(optionalConsumes<lst::LSTPixelTrackHits>(pixelTrackHitsTag_)),
#endif
      geometryToken_(esConsumes()),
      fieldToken_(esConsumes()) {
  usesResource(TFileService::kSharedResource);
#ifndef LSTINPUTDUMPER_PIXEL_TRACK_HITS
  if (!pixelTrackHitsTag_.label().empty())
    throw edm::Exception(edm::errors::Configuration, "LSTInputDumper")
        << "pixelTrackHits is set (" << pixelTrackHitsTag_.encode()
        << "), but this build has no pixel-track rechit product; leave it empty";
#endif
}

void LSTInputDumper::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("lstInput", edm::InputTag("hltInputLST"))
      ->setComment("the LST input (hits, pixel seeds); an empty label skips a product");
  desc.add<edm::InputTag>("seeds", edm::InputTag("hltInputLST"))
      ->setComment(
          "the trajectory seeds, one per fitted pixel track; empty for a menu whose LST input makes none (addLSTChecks "
          "sets it)");
  desc.add<edm::InputTag>("pixelTracks", edm::InputTag("hltPhase2PixelTracks"));
  desc.add<edm::InputTag>("pixelTrackHits", edm::InputTag(""))
      ->setComment(
          "the rechits of the fitted pixel tracks by seed index (lst::LSTPixelTrackHits), for the seedHitHash column; "
          "empty: the seeds' hits (addLSTChecks sets it on a branch with the product)");
  descriptions.addWithDefaultLabel(desc);
}

void LSTInputDumper::beginJob() {
  edm::Service<TFileService> fs;
  std::vector<DumpTree const*> trees;
  auto make = [&](std::unique_ptr<DumpTree>& tree, std::string name, auto&& columns) {
    tree = std::make_unique<DumpTree>(*fs, std::move(name), columns);
    trees.push_back(tree.get());
  };

  if (!lstInputToken_.isUninitialized()) {
    auto const name = treeName(lstInputTag_);
    make(otHitsTree_, name + "_otHits", [](DumpTree& t) { hitsColumns(t, nullptr, 0); });
    make(plsHitsTree_, name + "_plsHits", [](DumpTree& t) { plsHitsColumns(t, nullptr, nullptr, 0, 0); });
    make(scalarsTree_, name + "_scalars", [](DumpTree& t) { inputScalarColumns(t, nullptr); });
    make(pixelSeedsTree_, name + "_pixelSeeds", [](DumpTree& t) { pixelSeedsColumns(t, nullptr, 0, 0); });
  }
  if (!seedsToken_.isUninitialized())
    make(seedsTree_, treeName(seedsTag_) + "_seeds", [](DumpTree& t) { seedColumns(t, nullptr, nullptr); });
  if (!pixelTracksToken_.isUninitialized())
    make(pixelTracksTree_, treeName(pixelTracksTag_) + "_hitHash", [](DumpTree& t) {
      trackHitHashColumns(t, nullptr, false);
    });

  for (auto const* tree : trees)
    missing_.emplace_back(tree->name(), 0);
  if (!pixelTrackHitsTag_.label().empty())
    missing_.emplace_back(kPixelTrackHitsName, 0);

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

void LSTInputDumper::countMissing(std::unique_ptr<DumpTree> const& tree) {
  for (auto& [productName, count] : missing_)
    if (productName == tree->name())
      ++count;
}

template <typename T, typename... Trees>
T const* LSTInputDumper::product(edm::Event const& iEvent, edm::EDGetTokenT<T> const& token, Trees const&... trees) {
  if (token.isUninitialized())
    return nullptr;
  auto const handle = iEvent.getHandle(token);
  if (handle.isValid())
    return handle.product();
  (countMissing(trees), ...);
  return nullptr;
}

void LSTInputDumper::analyze(edm::Event const& iEvent, edm::EventSetup const& iSetup) {
  ++nEvents_;
  auto const id = iEvent.id();

  // the hit hash of every fitted pixel track by seed index, for the pixel seeds that point at them: from the pointer
  // product when it is read, else from the trajectory seeds; with both, they must agree
  auto const* seeds = product(iEvent, seedsToken_, seedsTree_);
  HitLists seedHits;
  if (seeds != nullptr)
    seedHits.fromSeeds(*seeds);
  HitLists const* trackHits = pixelTrackHitsTag_.label().empty() && seeds != nullptr ? &seedHits : nullptr;
#ifdef LSTINPUTDUMPER_PIXEL_TRACK_HITS
  HitLists pointerHits;
  if (!pixelTrackHitsToken_.isUninitialized()) {
    auto const handle = iEvent.getHandle(pixelTrackHitsToken_);
    if (!handle.isValid()) {
      for (auto& [name, count] : missing_)
        if (name == kPixelTrackHitsName)
          ++count;
    } else if (!pointerHits.fromOffsets(handle->offsets, handle->hits)) {
      ++nEventsPixelTrackHitsInconsistent_;
    } else {
      trackHits = &pointerHits;
      if (seeds != nullptr) {
        ++nEventsHitsVsSeeds_;
        if (pointerHits.size() != seedHits.size())
          ++nEventsHitsVsSeedsCountMismatch_;
        for (uint32_t i = 0; i < std::min(pointerHits.size(), seedHits.size()); ++i)
          if (!sameHitList(pointerHits[i], seedHits[i]))
            ++nHitsVsSeedsMismatch_;
      }
    }
  }
#endif
  std::vector<uint64_t> seedHashes;
  if (trackHits != nullptr) {
    seedHashes.reserve(trackHits->size());
    for (uint32_t i = 0; i < trackHits->size(); ++i)
      seedHashes.push_back(hitListHash((*trackHits)[i]));
  }

  if (auto const* input = product(iEvent, lstInputToken_, otHitsTree_, plsHitsTree_, scalarsTree_, pixelSeedsTree_)) {
    const lst::LSTInputConstView view = input->const_view();
    const lst::HitsBaseConst hits = view.hits();
    const lst::PixelSeedsConst pixelSeeds = view.pixelSeeds();
    const lst::HitsITConst hitsIT = view.hitsIT();
    const uint32_t nHits = hits.metadata().size();
    const uint32_t nHitsOT = hits.nHitsOT();
    // the OT rows, then the pLS rows; a block that is not consistent with nHitsOT is clamped so that no row is read
    // outside a block, and the sizes in the scalars tree show it
    const uint32_t nOT = std::min(nHitsOT, nHits);
    const uint32_t nPLS = std::min<uint32_t>(nHits - nOT, hitsIT.metadata().size());
    if (nOT != nHitsOT || nOT + nPLS != nHits)
      ++nEventsBlocksInconsistent_;
    for (uint32_t i = 0; i < nOT; ++i)
      otHitsTree_->fill(id, i, [&](DumpTree& t) { hitsColumns(t, &hits, i); });
    for (uint32_t i = nOT; i < nOT + nPLS; ++i)
      plsHitsTree_->fill(id, i - nOT, [&](DumpTree& t) { plsHitsColumns(t, &hits, &hitsIT, nOT, i); });
    scalarsTree_->fill(id, 0, [&](DumpTree& t) { inputScalarColumns(t, &view); });
    for (int32_t i = 0; i < pixelSeeds.metadata().size(); ++i) {
      uint64_t hitHash = 0;
      const unsigned int seedIdx = pixelSeeds.seedIdx()[i];
      if (seedIdx < seedHashes.size())
        hitHash = seedHashes[seedIdx];
      else
        ++nSeedHitHashUnresolved_;
      pixelSeedsTree_->fill(id, i, [&](DumpTree& t) { pixelSeedsColumns(t, &pixelSeeds, i, hitHash); });
    }
  }

  if (seeds != nullptr) {
    auto const& tracker = iSetup.getData(geometryToken_);
    auto const& field = iSetup.getData(fieldToken_);
    uint32_t row = 0;
    for (auto const& seed : *seeds) {
      SeedState state{&seed.startingState(), TrajectoryStateOnSurface()};
      auto const* det = tracker.idToDet(DetId(state.persistent->detId()));
      if (det == nullptr)
        ++nSeedsWithoutSurface_;
      else
        state.transient = trajectoryStateTransform::transientState(*state.persistent, &det->surface(), &field);
      if (!state.persistent->hasError())
        ++nSeedsWithoutError_;
      seedsTree_->fill(id, row++, [&](DumpTree& t) { seedColumns(t, &seed, &state); });
    }
  }

  if (auto const* tracks = product(iEvent, pixelTracksToken_, pixelTracksTree_)) {
    uint32_t row = 0;
    for (auto const& track : *tracks) {
      const bool hasHits = track.recHitsOk();
      if (!hasHits)
        ++nTracksWithoutHits_;
      pixelTracksTree_->fill(id, row++, [&](DumpTree& t) { trackHitHashColumns(t, &track, hasHits); });
    }
  }
}

void LSTInputDumper::endJob() {
  std::ostringstream summary;
  summary << "LSTInputDumper: " << nEvents_ << " events; events with the product missing, by tree:\n";
  for (auto const& [name, count] : missing_)
    summary << "  " << name << " " << count << "\n";
  summary << "pixel seeds whose seedIdx has no fitted pixel track (seedHitHash 0): " << nSeedHitHashUnresolved_ << "\n"
          << "the pixel-track rechits against the seeds' hits: " << nEventsHitsVsSeeds_
          << " events compared, events with a different number of tracks " << nEventsHitsVsSeedsCountMismatch_
          << ", seed indices with different hits " << nHitsVsSeedsMismatch_
          << " (both must be 0); events whose pixel-track rechit offsets are not consistent (not read) "
          << nEventsPixelTrackHitsInconsistent_ << "\n"
          << "trajectory seeds whose detector is not in the geometry (transient state 0): " << nSeedsWithoutSurface_
          << "\n"
          << "trajectory seeds without a local error (curvilinear error 0): " << nSeedsWithoutError_ << "\n"
          << "pixel tracks without their hits (0 hits): " << nTracksWithoutHits_ << "\n"
          << "events whose LST input blocks are not consistent with nHitsOT (rows clamped): "
          << nEventsBlocksInconsistent_ << "\n";
  edm::LogWarning("LSTInputDumper") << summary.str();
  // a product that never arrived leaves an empty tree: a dump that compares equal to another one for that reason
  // alone must not look like a good dump
  if (nEvents_ > 0) {
    std::ostringstream absent;
    for (auto const& [name, count] : missing_)
      if (count == nEvents_)
        absent << " " << name;
    if (!absent.str().empty())
      throw edm::Exception(edm::errors::ProductNotFound, "LSTInputDumper")
          << "the following products were missing in every one of the " << nEvents_
          << " processed events:" << absent.str() << ". Check the input tags (an empty label skips a product).";
  }
  // the pointer product and the seeds are the same tracks in the same order: any difference is an error
  if (nEventsHitsVsSeedsCountMismatch_ != 0 || nHitsVsSeedsMismatch_ != 0 || nEventsPixelTrackHitsInconsistent_ != 0)
    throw edm::Exception(edm::errors::LogicError, "LSTInputDumper")
        << "the pixel-track rechits (pixelTrackHits) and the seeds' hits disagree: " << nEventsHitsVsSeedsCountMismatch_
        << " events with a different number of tracks, " << nHitsVsSeedsMismatch_
        << " seed indices with different hits, " << nEventsPixelTrackHitsInconsistent_
        << " events with inconsistent offsets";
}

DEFINE_FWK_MODULE(LSTInputDumper);
