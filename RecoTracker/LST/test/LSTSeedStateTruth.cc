// Compares the track state of the trajectory seeds at their last hit with simulation truth, one row per seed in a
// TTree per seed collection (TFileService, inside the module's directory), for the validation of the seeds that LST
// gives to mkFit: the Broken Line Fit seeds and the legacy ones are run through the same job or the same analyzer in
// two jobs, and the per-seed rows are paired offline by event and hit list.
//
// The truth is the best match by hits of the seed to a TrackingParticle (the reco-to-sim association of a
// TrackToTrackingParticleAssociator on the seeds, the same association of hits that the HLT track validation uses) and
// for a signal match the simhit of that particle on the module of the state (SimHitTPAssociationProducer list). The
// release TrackingNtuple is not used: it throws for a hit matched to a pileup particle without a simhit, which is what
// samples with the simhits of the signal only have, and for an event without the seed product. A pileup match, no
// match, no simhit on the module and a missing product are recorded or counted, never an error.
//
// Trees, per seed collection with input tag <label>[:<instance>]:
//  - <label>_seeds: one row per seed, the branches of seedstatetruth::SeedRecord (TrajectorySeedStateTruth.h), the
//    LST seed type (seedType, seedTypeExact; LSTSeedStateTruth.h), run, lumi, event, seedIndex (in the collection) and
//    nSeedsEvent;
//  - <label>_events: one row per event: run, lumi, event, present (the seed collection is in the event), nSeeds, the
//    availability of the pixel-line collection, the association products, and the pixel-line seeds not found in the
//    collection.
// The seed type: pLS exactly, when the seed collection has a collection of the pixel-line seeds next to it (the
// converter's instance pLSTSsLST, parameter plsInstance); the others by hit counts, see classifySeedTypes. The track
// candidates of the converter carry a reference to their seed only for some of the seeds, and in the default menu
// there are no track candidates, so they are not used.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "TTree.h"

#include "CommonTools/UtilAlgos/interface/TFileService.h"
#include "DataFormats/Common/interface/Handle.h"
#include "DataFormats/Common/interface/View.h"
#include "DataFormats/TrajectorySeed/interface/TrajectorySeed.h"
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
#include "Geometry/Records/interface/TrackerDigiGeometryRecord.h"
#include "Geometry/TrackerGeometryBuilder/interface/TrackerGeometry.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "MagneticField/Records/interface/IdealMagneticFieldRecord.h"
#include "SimDataFormats/Associations/interface/TrackToTrackingParticleAssociator.h"
#include "SimDataFormats/TrackingAnalysis/interface/TrackingParticleFwd.h"

#include "RecoTracker/LST/test/LSTSeedStateTruth.h"

namespace {

  // The tree of one seed collection: the branches point into the row, which stays at its address.
  struct SeedTree {
    edm::InputTag tag;
    edm::InputTag plsTag;
    edm::EDGetTokenT<edm::View<TrajectorySeed>> seedsToken;
    edm::EDGetTokenT<edm::View<TrajectorySeed>> plsToken;
    TTree* seeds = nullptr;
    TTree* events = nullptr;

    // the seed rows
    seedstatetruth::SeedRecord row;
    int seedType = lstseedtruth::kUnknown;
    bool seedTypeExact = false;  // true for a pLS found in the pixel-line collection
    std::vector<unsigned int>* hitDetIdPtr = &row.hitDetId;
    std::vector<unsigned char>* hitIsPixelPtr = &row.hitIsPixel;
    std::vector<unsigned int>* hitKeyPtr = &row.hitKey;
    unsigned int run = 0, lumi = 0;
    unsigned long long event = 0;
    int seedIndex = 0;
    int nSeedsEvent = 0;

    // the event rows
    bool present = false;
    bool plsPresent = false;
    bool truthPresent = false;
    int nSeeds = 0;
    unsigned int nUnmatchedPLS = 0;

    // job totals
    unsigned long long nEvents = 0, nMissing = 0, nSeedsTotal = 0, nMatched = 0, nSignalMatched = 0, nSimHit = 0;
  };

}  // namespace

class LSTSeedStateTruth : public edm::one::EDAnalyzer<edm::one::SharedResources> {
public:
  explicit LSTSeedStateTruth(edm::ParameterSet const&);

  static void fillDescriptions(edm::ConfigurationDescriptions&);

private:
  void beginJob() override;
  void analyze(edm::Event const&, edm::EventSetup const&) override;
  void endJob() override;

  void bookBranches(SeedTree&) const;

  std::vector<std::unique_ptr<SeedTree>> trees_;
  edm::EDGetTokenT<TrackingParticleCollection> tpToken_;
  edm::EDGetTokenT<reco::TrackToTrackingParticleAssociator> associatorToken_;
  edm::EDGetTokenT<seedstatetruth::SimHitList> simHitToken_;
  edm::ESGetToken<TrackerGeometry, TrackerDigiGeometryRecord> geometryToken_;
  edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> fieldToken_;
  lstseedtruth::TypeCuts cuts_;
  unsigned long long nNoTruthProducts_ = 0;
};

LSTSeedStateTruth::LSTSeedStateTruth(edm::ParameterSet const& config)
    : tpToken_(consumes(config.getParameter<edm::InputTag>("trackingParticles"))),
      associatorToken_(consumes(config.getParameter<edm::InputTag>("associator"))),
      simHitToken_(consumes(config.getParameter<edm::InputTag>("simHitAssociation"))),
      geometryToken_(esConsumes()),
      fieldToken_(esConsumes()) {
  usesResource(TFileService::kSharedResource);
  cuts_.maxOTHitsPT3 = config.getParameter<unsigned int>("maxOTHitsPT3");
  cuts_.maxHitsT4 = config.getParameter<unsigned int>("maxHitsT4");
  std::string const plsInstance = config.getParameter<std::string>("plsInstance");
  for (auto const& tag : config.getParameter<std::vector<edm::InputTag>>("seeds")) {
    auto tree = std::make_unique<SeedTree>();
    tree->tag = tag;
    tree->seedsToken = consumes<edm::View<TrajectorySeed>>(tag);
    if (!plsInstance.empty()) {
      tree->plsTag = edm::InputTag(tag.label(), plsInstance, tag.process());
      tree->plsToken = consumes<edm::View<TrajectorySeed>>(tree->plsTag);
    }
    trees_.push_back(std::move(tree));
  }
}

void LSTSeedStateTruth::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<std::vector<edm::InputTag>>("seeds", {edm::InputTag("hltInitialStepTrajectorySeedsLST")})
      ->setComment("the seed collections to validate, one tree each");
  desc.add<std::string>("plsInstance", "pLSTSsLST")
      ->setComment(
          "the instance of the pixel-line seeds next to each seed collection, which makes the pLS type exact; empty: "
          "none");
  desc.add<edm::InputTag>("trackingParticles", edm::InputTag("mix", "MergedTrackTruth"));
  desc.add<edm::InputTag>("associator", edm::InputTag("hltTrackAssociatorByHits"))
      ->setComment("the track to TrackingParticle associator by hits, with the cluster to TrackingParticle map");
  desc.add<edm::InputTag>("simHitAssociation", edm::InputTag("simHitTPAssocProducer"))
      ->setComment("the list of (TrackingParticle, simhit) pairs");
  desc.add<unsigned int>("maxOTHitsPT3", 6)
      ->setComment("seed typing by hit counts: a seed with pixel hits has at most this many outer-tracker hits as pT3");
  desc.add<unsigned int>("maxHitsT4", 8)
      ->setComment("seed typing by hit counts: a seed with no pixel hit has at most this many hits as T4");
  descriptions.addWithDefaultLabel(desc);
}

void LSTSeedStateTruth::bookBranches(SeedTree& t) const {
  auto& r = t.row;
  TTree* s = t.seeds;
  s->Branch("run", &t.run, "run/i");
  s->Branch("lumi", &t.lumi, "lumi/i");
  s->Branch("event", &t.event, "event/l");
  s->Branch("seedIndex", &t.seedIndex, "seedIndex/I");
  s->Branch("nSeedsEvent", &t.nSeedsEvent, "nSeedsEvent/I");
  s->Branch("seedType", &t.seedType, "seedType/I");
  s->Branch("seedTypeExact", &t.seedTypeExact, "seedTypeExact/O");
  s->Branch("nHits", &r.nHits, "nHits/I");
  s->Branch("nPixelHits", &r.nPixelHits, "nPixelHits/I");
  s->Branch("nOTHits", &r.nOuterHits, "nOTHits/I");
  s->Branch("hitDetId", &t.hitDetIdPtr);
  s->Branch("hitIsPixel", &t.hitIsPixelPtr);
  s->Branch("hitKey", &t.hitKeyPtr);
  s->Branch("stateDetId", &r.stateDetId, "stateDetId/i");
  s->Branch("stateDetIdIsLastHit", &r.stateDetIdIsLastHit, "stateDetIdIsLastHit/O");
  s->Branch("stateOk", &r.stateOk, "stateOk/O");
  s->Branch("stateHasError", &r.stateHasError, "stateHasError/O");
  s->Branch("stateQoverP", &r.stateQoverP, "stateQoverP/F");
  s->Branch("stateDxDz", &r.stateDxDz, "stateDxDz/F");
  s->Branch("stateDyDz", &r.stateDyDz, "stateDyDz/F");
  s->Branch("stateX", &r.stateX, "stateX/F");
  s->Branch("stateY", &r.stateY, "stateY/F");
  s->Branch("localError", r.localError, "localError[15]/F");
  s->Branch("curvilinearError", r.curvilinearError, "curvilinearError[15]/F");
  s->Branch("globalX", &r.globalX, "globalX/F");
  s->Branch("globalY", &r.globalY, "globalY/F");
  s->Branch("globalZ", &r.globalZ, "globalZ/F");
  s->Branch("globalPx", &r.globalPx, "globalPx/F");
  s->Branch("globalPy", &r.globalPy, "globalPy/F");
  s->Branch("globalPz", &r.globalPz, "globalPz/F");
  s->Branch("hasMatch", &r.hasMatch, "hasMatch/O");
  s->Branch("nMatches", &r.nMatches, "nMatches/I");
  s->Branch("tpKey", &r.tpKey, "tpKey/I");
  s->Branch("tpShared", &r.tpShared, "tpShared/F");
  s->Branch("tpPdgId", &r.tpPdgId, "tpPdgId/I");
  s->Branch("tpCharge", &r.tpCharge, "tpCharge/I");
  s->Branch("tpIsSignal", &r.tpIsSignal, "tpIsSignal/O");
  s->Branch("tpPt", &r.tpPt, "tpPt/F");
  s->Branch("tpEta", &r.tpEta, "tpEta/F");
  s->Branch("tpPhi", &r.tpPhi, "tpPhi/F");
  s->Branch("tpVertexR", &r.tpVertexR, "tpVertexR/F");
  s->Branch("tpVertexZ", &r.tpVertexZ, "tpVertexZ/F");
  s->Branch("hasSimHit", &r.hasSimHit, "hasSimHit/O");
  s->Branch("nSimHitCandidates", &r.nSimHitCandidates, "nSimHitCandidates/I");
  s->Branch("simHitSelection", &r.simHitSelection, "simHitSelection/I");
  s->Branch("simHitPdgId", &r.simHitPdgId, "simHitPdgId/I");
  s->Branch("simQoverP", &r.simQoverP, "simQoverP/F");
  s->Branch("simDxDz", &r.simDxDz, "simDxDz/F");
  s->Branch("simDyDz", &r.simDyDz, "simDyDz/F");
  s->Branch("simX", &r.simX, "simX/F");
  s->Branch("simY", &r.simY, "simY/F");
  s->Branch("simPabs", &r.simPabs, "simPabs/F");

  TTree* e = t.events;
  e->Branch("run", &t.run, "run/i");
  e->Branch("lumi", &t.lumi, "lumi/i");
  e->Branch("event", &t.event, "event/l");
  e->Branch("present", &t.present, "present/O");
  e->Branch("plsPresent", &t.plsPresent, "plsPresent/O");
  e->Branch("truthPresent", &t.truthPresent, "truthPresent/O");
  e->Branch("nSeeds", &t.nSeeds, "nSeeds/I");
  e->Branch("nUnmatchedPLS", &t.nUnmatchedPLS, "nUnmatchedPLS/i");
}

void LSTSeedStateTruth::beginJob() {
  edm::Service<TFileService> fs;
  if (!fs.isAvailable())
    throw edm::Exception(edm::errors::Configuration) << "LSTSeedStateTruth needs the TFileService";
  for (auto& tree : trees_) {
    std::string name = tree->tag.encode();
    for (auto& c : name)
      if (c == ':')
        c = '_';
    tree->seeds = fs->make<TTree>((name + "_seeds").c_str(), "one row per seed: state at the last hit and truth");
    tree->events = fs->make<TTree>((name + "_events").c_str(), "one row per event");
    bookBranches(*tree);
  }
}

void LSTSeedStateTruth::analyze(edm::Event const& event, edm::EventSetup const& setup) {
  auto const& geometry = setup.getData(geometryToken_);
  auto const& field = setup.getData(fieldToken_);

  edm::Handle<TrackingParticleCollection> tpHandle = event.getHandle(tpToken_);
  edm::Handle<seedstatetruth::SimHitList> simHitHandle = event.getHandle(simHitToken_);
  bool const truthAvailable = tpHandle.isValid() && simHitHandle.isValid();
  if (!truthAvailable) {
    ++nNoTruthProducts_;
    edm::LogWarning("LSTSeedStateTruth") << "the TrackingParticles or the simhit association are missing in event "
                                         << event.id() << ": its seeds are recorded without truth";
  }
  seedstatetruth::SimHitList const noSimHits;

  for (auto& treePtr : trees_) {
    SeedTree& t = *treePtr;
    t.run = event.id().run();
    t.lumi = event.id().luminosityBlock();
    t.event = event.id().event();
    ++t.nEvents;
    t.present = false;
    t.plsPresent = false;
    t.truthPresent = truthAvailable;
    t.nSeeds = 0;
    t.nUnmatchedPLS = 0;

    edm::Handle<edm::View<TrajectorySeed>> seedHandle = event.getHandle(t.seedsToken);
    if (!seedHandle.isValid()) {
      ++t.nMissing;
      edm::LogWarning("LSTSeedStateTruth")
          << "no seed collection " << t.tag.encode() << " in event " << event.id() << ": the event is skipped";
      t.events->Fill();
      continue;
    }
    t.present = true;
    edm::View<TrajectorySeed> const& seeds = *seedHandle;
    t.nSeeds = static_cast<int>(seeds.size());

    edm::Handle<edm::View<TrajectorySeed>> plsHandle;
    if (!t.plsTag.label().empty())
      plsHandle = event.getHandle(t.plsToken);
    t.plsPresent = plsHandle.isValid();

    std::vector<bool> typeExact;
    std::vector<int> const types = lstseedtruth::classifySeedTypes(
        seeds, plsHandle.isValid() ? &*plsHandle : nullptr, cuts_, typeExact, t.nUnmatchedPLS);

    // the association of the seeds by hits to the TrackingParticles, once per collection
    reco::RecoToSimCollectionSeed association;
    if (truthAvailable && !seeds.empty()) {
      edm::Handle<reco::TrackToTrackingParticleAssociator> associatorHandle = event.getHandle(associatorToken_);
      if (associatorHandle.isValid())
        association = associatorHandle->associateRecoToSim(seedHandle, tpHandle);
      else {
        t.truthPresent = false;
        edm::LogWarning("LSTSeedStateTruth") << "no track associator in event " << event.id() << ": no truth";
      }
    }

    t.nSeedsEvent = t.nSeeds;
    for (size_t i = 0; i < seeds.size(); ++i) {
      seedstatetruth::TruthMatch match;
      if (t.truthPresent)
        match = seedstatetruth::bestMatch(association, seeds.refAt(i));
      t.row = seedstatetruth::makeRecord(seeds[i], geometry, field, match, t.truthPresent ? *simHitHandle : noSimHits);
      t.seedType = types[i];
      t.seedTypeExact = typeExact[i];
      t.seedIndex = static_cast<int>(i);
      ++t.nSeedsTotal;
      t.nMatched += t.row.hasMatch;
      t.nSignalMatched += t.row.hasMatch && t.row.tpIsSignal;
      t.nSimHit += t.row.hasSimHit;
      t.seeds->Fill();
    }
    t.events->Fill();
  }
}

void LSTSeedStateTruth::endJob() {
  for (auto const& t : trees_)
    edm::LogInfo("LSTSeedStateTruth") << t->tag.encode() << ": " << t->nEvents << " events, " << t->nMissing
                                      << " without the seed collection, " << t->nSeedsTotal << " seeds, " << t->nMatched
                                      << " with a match, " << t->nSignalMatched << " with a signal match, "
                                      << t->nSimHit << " with a simhit on the module of the state";
  if (nNoTruthProducts_ != 0)
    edm::LogInfo("LSTSeedStateTruth") << nNoTruthProducts_
                                      << " events without the TrackingParticles or the simhit list";
}

DEFINE_FWK_MODULE(LSTSeedStateTruth);
