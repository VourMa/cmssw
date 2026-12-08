// DQM validation of the track state that a trajectory seed carries at its last hit, against simulation truth, in the
// conventions of the MultiTrackValidator (Validation/RecoTrack/plugins/MultiTrackValidator.cc), for any collections of
// TrajectorySeeds: the state that the track building starts from.
//
// Truth and selection, as the MultiTrackValidator does them for tracks:
//  - a seed is associated (recoToSim) when the track to TrackingParticle associator by hits associates it to a
//    TrackingParticle of the whole collection; the best one (highest quality) is its match. It is pileup when none of
//    its associated TrackingParticles is of the signal, a duplicate when its match is associated (simToReco) to more
//    than one seed of the same folder;
//  - the match enters the comparison with truth when it passes the TrackingParticle selection for efficiency
//    (tpSelection, the TrackingParticleSelector settings of the validator) and has a simhit on the module of the
//    state: the simhit of the matched particle on that module (the particle's own type first, see
//    seedstatetruth::selectSimHit; for a signal match only, the samples keep the simhits of the signal only). No
//    particle type is treated apart. Further truth cuts (minSimHitMomentumFraction, simHitSamePdgIdOnly) are off by
//    default.
// The per-seed record, the match and the simhit come from the functions of TrajectorySeedStateTruth.h. Every seed is
// compared, not one per TrackingParticle as in the resolution plots of the MultiTrackValidator, since every seed is
// handed to the track building.
//
// Parameters compared: the local q/p, dx/dz, dy/dz, x, y of the state on the surface of its module (residual = state -
// simhit, pull = residual / the state's own sigma).
//
// Folders: one per seed collection and seed category, <dirName><label><instance>StateAtLastHit<category>_<associator
// without "Track">, i.e. <collection>_<associator> as the folders of the MultiTrackValidator, so that the plotting of
// the HLT track validation takes each as one collection (no "_" in the label, the instance or the category name). The
// categories (parameter categories) select the seeds by their numbers of pixel hits and of other tracker hits (strip
// or outer tracker), as the pixel / pixel-less selections of the HLT track validation do for tracks. Per folder:
//  - seedStateEvents: events, without the seed collection (counted and skipped: the path may stop before seeding),
//    without truth products, without the compared collection;
//  - seedStateCounts: seeds, with a valid state, state on the module of the last hit, associated, associated to a
//    selected TrackingParticle, of which signal, with a simhit, passing the truth cuts (= in the residual plots);
//  - simHitSelection: the pool the simhit came from (the particle's type, not an electron, any);
//  - num_reco_X, num_assoc(recoToSim)_X, num_duplicate_X, num_pileup_X for X = pT, eta, phi of the state: the names
//    of the MultiTrackValidator, whose post-processing makes the fake, duplicate and pileup rates from them;
//    num_truth_pT, num_truth_eta: the seeds in the residual plots;
//  - per parameter p (qoverp, dxdz, dydz, x, y): <p>res and <p>pull (1D; not named as the MultiTrackValidator's
//    pulls, which are at the point of closest approach to the beam line, a different quantity),
//    <p>res_vs_eta, <p>res_vs_pt, <p>pull_vs_eta, <p>pull_vs_pt (2D against the eta and pT of the TrackingParticle,
//    for the fitSlicesY of the post-processing: <p>res_vs_eta_Sigma, h_<p>pulleta_Sigma, ... as for the tracks).
// With an entry of compareTo for the collection (off by default), the seeds of that collection are paired with these
// by identical hit lists (DetId and cluster key, in any order), and the folder also has: seedStatePairCounts,
// num_paired_pT, num_paired_eta (the pairing fraction against num_reco), per parameter <p>diff (this - other, for
// pairs with the state on the same module), <p>_vs_other, <p>res_vs_other and <p>pull_vs_other (for pairs where both
// have a truth).
// Missing products are counted, never an error.

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <string>
#include <vector>

#include "TAxis.h"
#include "TH1.h"

#include "DQMServices/Core/interface/DQMGlobalEDAnalyzer.h"
#include "DQMServices/Core/interface/DQMStore.h"
#include "DataFormats/Common/interface/Handle.h"
#include "DataFormats/Common/interface/View.h"
#include "DataFormats/TrajectorySeed/interface/TrajectorySeed.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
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
#include "SimTracker/Common/interface/TrackingParticleSelector.h"

#include "RecoTracker/LST/test/TrajectorySeedStateTruth.h"

namespace {

  using MonitorElement = dqm::reco::MonitorElement;
  constexpr int kNParameters = seedstatetruth::kNParameters;

  struct ParameterNames {
    char const* name;   // in histogram names
    char const* title;  // in titles
    char const* unit;   // of the residual
    char const* range;  // the name of the parameter of its residual range in a category
  };
  constexpr ParameterNames kParameterNames[kNParameters] = {{"qoverp", "q/p", " [1/GeV]", "maxResQoverP"},
                                                            {"dxdz", "dx/dz", "", "maxResDxDz"},
                                                            {"dydz", "dy/dz", "", "maxResDyDz"},
                                                            {"x", "x", " [cm]", "maxResX"},
                                                            {"y", "y", " [cm]", "maxResY"}};

  // the bins of seedStateCounts
  enum CountBin : int {
    kCountSeeds = 0,
    kCountValidState,
    kCountStateOnLastHit,
    kCountAssociated,
    kCountSelected,
    kCountSignal,
    kCountSimHit,
    kCountTruth,
    kNCountBins
  };
  constexpr char const* kCountLabels[kNCountBins] = {"seeds",
                                                     "valid state",
                                                     "state on last-hit module",
                                                     "associated (recoToSim)",
                                                     "associated, TP selected",
                                                     "TP selected, signal",
                                                     "simhit on the state's module",
                                                     "truth cuts passed"};

  // the bins of seedStateEvents
  enum EventBin : int { kEventAll = 0, kEventNoSeeds, kEventNoTruth, kEventNoOtherSeeds, kNEventBins };
  constexpr char const* kEventLabels[kNEventBins] = {
      "events", "no seed collection", "no truth products", "no compared seed collection"};

  // the bins of seedStatePairCounts
  enum PairBin : int { kPairSeeds = 0, kPairPaired, kPairSameModule, kPairBothTruth, kNPairBins };
  constexpr char const* kPairLabels[kNPairBins] = {
      "seeds (valid state)", "paired", "paired, same state module", "paired, both with truth"};

  // the axes of the counts against the state's kinematics
  enum Axis : int { kPt = 0, kEta, kPhi, kNAxes };
  constexpr char const* kAxisNames[kNAxes] = {"pT", "eta", "phi"};
  constexpr char const* kAxisTitles[kNAxes] = {"p_{T} of the state [GeV]", "#eta of the state", "#phi of the state"};

  // A seed category: the seeds with numbers of pixel hits and of other tracker hits in the given ranges (a negative
  // maximum is no maximum), with residual ranges of their own.
  struct Category {
    std::string name;
    int minPixelHits, maxPixelHits, minOuterHits, maxOuterHits;
    std::array<double, kNParameters> maxRes;

    bool contains(seedstatetruth::SeedRecord const& record) const {
      return record.nPixelHits >= minPixelHits && (maxPixelHits < 0 || record.nPixelHits <= maxPixelHits) &&
             record.nOuterHits >= minOuterHits && (maxOuterHits < 0 || record.nOuterHits <= maxOuterHits);
    }
  };

  // The histograms of one folder: one seed collection and one category.
  struct FolderHistograms {
    MonitorElement* events = nullptr;
    MonitorElement* counts = nullptr;
    MonitorElement* simHitSelection = nullptr;
    std::array<MonitorElement*, kNAxes> numReco{};
    std::array<MonitorElement*, kNAxes> numAssoc{};
    std::array<MonitorElement*, kNAxes> numDuplicate{};
    std::array<MonitorElement*, kNAxes> numPileup{};
    std::array<MonitorElement*, 2> numTruth{};  // pT, eta
    std::array<MonitorElement*, kNParameters> res{};
    std::array<MonitorElement*, kNParameters> pull{};
    std::array<MonitorElement*, kNParameters> resVsEta{};
    std::array<MonitorElement*, kNParameters> resVsPt{};
    std::array<MonitorElement*, kNParameters> pullVsEta{};
    std::array<MonitorElement*, kNParameters> pullVsPt{};
    // the comparison with a second collection, booked only with one
    MonitorElement* pairCounts = nullptr;
    std::array<MonitorElement*, 2> numPaired{};  // pT, eta
    std::array<MonitorElement*, kNParameters> diff{};
    std::array<MonitorElement*, kNParameters> value{};
    std::array<MonitorElement*, kNParameters> resPair{};
    std::array<MonitorElement*, kNParameters> pullPair{};
  };

  // The seeds of one collection in one event, with their records and matches.
  struct EventSeeds {
    edm::Handle<edm::View<TrajectorySeed>> handle;
    std::vector<seedstatetruth::SeedRecord> records;
    std::vector<seedstatetruth::TruthMatch> matches;
    reco::SimToRecoCollectionSeed simToReco;
  };

  // The edges of n bins between min and max, equal in log10 (the MultiTrackValidator's log pT axis).
  std::vector<double> logEdges(int n, double min, double max) {
    std::vector<double> edges(n + 1);
    double const step = (std::log10(max) - std::log10(min)) / n;
    for (int i = 0; i <= n; ++i)
      edges[i] = std::pow(10., std::log10(min) + i * step);
    return edges;
  }

  std::array<float, kNAxes> stateKinematics(seedstatetruth::SeedRecord const& record) {
    float const pt = std::hypot(record.globalPx, record.globalPy);
    float const eta = pt > 0.f ? std::asinh(record.globalPz / pt) : 0.f;
    return {{pt, eta, std::atan2(record.globalPy, record.globalPx)}};
  }

}  // namespace

struct TrajectorySeedStateHistograms {
  std::vector<std::vector<FolderHistograms>> folders;  // [collection][category]
};

class TrajectorySeedStateValidator : public DQMGlobalEDAnalyzer<TrajectorySeedStateHistograms> {
public:
  explicit TrajectorySeedStateValidator(edm::ParameterSet const&);

  static void fillDescriptions(edm::ConfigurationDescriptions&);

private:
  struct Collection {
    edm::InputTag tag;
    edm::EDGetTokenT<edm::View<TrajectorySeed>> token;
    edm::InputTag otherTag;  // the compared collection; empty label: none
    edm::EDGetTokenT<edm::View<TrajectorySeed>> otherToken;
    std::vector<std::string> folders;  // per category
  };

  void bookHistograms(DQMStore::IBooker&,
                      edm::Run const&,
                      edm::EventSetup const&,
                      TrajectorySeedStateHistograms&) const override;
  void dqmAnalyze(edm::Event const&, edm::EventSetup const&, TrajectorySeedStateHistograms const&) const override;

  void bookFolder(DQMStore::IBooker&, FolderHistograms&, Category const&, edm::InputTag const& other) const;
  MonitorElement* bookVsPt(DQMStore::IBooker&, std::string const& name, std::string const& title) const;
  MonitorElement* bookVsPt2D(
      DQMStore::IBooker&, std::string const& name, std::string const& title, int nY, double minY, double maxY) const;
  MonitorElement* bookVsAxis(DQMStore::IBooker&, int axis, std::string const& name, std::string const& title) const;

  // Reads one collection and fills its records; false if the collection is not in the event.
  bool readSeeds(edm::Event const&,
                 edm::EDGetTokenT<edm::View<TrajectorySeed>> const&,
                 TrackerGeometry const&,
                 MagneticField const&,
                 edm::Handle<TrackingParticleCollection> const&,
                 reco::TrackToTrackingParticleAssociator const*,
                 seedstatetruth::SimHitList const&,
                 EventSeeds&) const;
  bool selected(seedstatetruth::TruthMatch const& match) const;
  bool hasTruth(seedstatetruth::SeedRecord const& record, seedstatetruth::TruthMatch const& match) const;
  void fillSeed(FolderHistograms const&,
                seedstatetruth::SeedRecord const&,
                seedstatetruth::TruthMatch const&,
                bool duplicate) const;
  void fillPair(FolderHistograms const&,
                seedstatetruth::SeedRecord const& a,
                bool truthA,
                seedstatetruth::SeedRecord const* b,
                bool truthB) const;

  std::vector<Collection> collections_;
  std::vector<Category> categories_;
  edm::EDGetTokenT<TrackingParticleCollection> tpToken_;
  edm::EDGetTokenT<reco::TrackToTrackingParticleAssociator> associatorToken_;
  edm::EDGetTokenT<seedstatetruth::SimHitList> simHitToken_;
  edm::ESGetToken<TrackerGeometry, TrackerDigiGeometryRecord> geometryToken_;
  edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> fieldToken_;
  TrackingParticleSelector tpSelector_;
  double minSimHitMomentumFraction_;
  bool simHitSamePdgIdOnly_;
  double minPt_, maxPt_;
  int nintPt_;
  bool useLogPt_;
  double minEta_, maxEta_;
  int nintEta_;
  double minPhi_, maxPhi_;
  int nintPhi_;
  std::array<double, kNParameters> maxValue_;
  int nintRes_, nintRes2D_, nintPull_, nintPull2D_, nintValue_;
  double maxPull_;
};

TrajectorySeedStateValidator::TrajectorySeedStateValidator(edm::ParameterSet const& config)
    : tpToken_(consumes(config.getParameter<edm::InputTag>("trackingParticles"))),
      associatorToken_(consumes(config.getParameter<edm::InputTag>("associator"))),
      simHitToken_(consumes(config.getParameter<edm::InputTag>("simHitAssociation"))),
      geometryToken_(esConsumes()),
      fieldToken_(esConsumes()),
      minSimHitMomentumFraction_(config.getParameter<double>("minSimHitMomentumFraction")),
      simHitSamePdgIdOnly_(config.getParameter<bool>("simHitSamePdgIdOnly")),
      minPt_(config.getParameter<double>("minPt")),
      maxPt_(config.getParameter<double>("maxPt")),
      nintPt_(config.getParameter<int>("nintPt")),
      useLogPt_(config.getParameter<bool>("useLogPt")),
      minEta_(config.getParameter<double>("minEta")),
      maxEta_(config.getParameter<double>("maxEta")),
      nintEta_(config.getParameter<int>("nintEta")),
      minPhi_(config.getParameter<double>("minPhi")),
      maxPhi_(config.getParameter<double>("maxPhi")),
      nintPhi_(config.getParameter<int>("nintPhi")),
      maxValue_{{config.getParameter<double>("maxValueQoverP"),
                 config.getParameter<double>("maxValueDxDz"),
                 config.getParameter<double>("maxValueDyDz"),
                 config.getParameter<double>("maxValueX"),
                 config.getParameter<double>("maxValueY")}},
      nintRes_(config.getParameter<int>("nintRes")),
      nintRes2D_(config.getParameter<int>("nintRes2D")),
      nintPull_(config.getParameter<int>("nintPull")),
      nintPull2D_(config.getParameter<int>("nintPull2D")),
      nintValue_(config.getParameter<int>("nintValue")),
      maxPull_(config.getParameter<double>("maxPull")) {
  for (auto const& pset : config.getParameter<std::vector<edm::ParameterSet>>("categories")) {
    Category category;
    category.name = pset.getParameter<std::string>("name");
    if (category.name.find('_') != std::string::npos)
      throw edm::Exception(edm::errors::Configuration)
          << "seed category name '" << category.name << "' has a '_', which the folder names use as a separator";
    category.minPixelHits = pset.getParameter<int>("minPixelHits");
    category.maxPixelHits = pset.getParameter<int>("maxPixelHits");
    category.minOuterHits = pset.getParameter<int>("minOuterHits");
    category.maxOuterHits = pset.getParameter<int>("maxOuterHits");
    for (int p = 0; p < kNParameters; ++p)
      category.maxRes[p] = pset.getParameter<double>(kParameterNames[p].range);
    categories_.push_back(category);
  }

  std::string associator = config.getParameter<edm::InputTag>("associator").label();
  if (auto const at = associator.find("Track"); at != std::string::npos)
    associator.erase(at, 5);
  std::string const dirName = config.getParameter<std::string>("dirName");
  auto const tags = config.getParameter<std::vector<edm::InputTag>>("seeds");
  auto const others = config.getParameter<std::vector<edm::InputTag>>("compareTo");
  if (!others.empty() && others.size() != tags.size())
    throw edm::Exception(edm::errors::Configuration)
        << "compareTo has " << others.size() << " entries for " << tags.size()
        << " seed collections: give none, or one per seed collection (an empty one for no comparison)";
  for (size_t i = 0; i < tags.size(); ++i) {
    Collection collection;
    collection.tag = tags[i];
    collection.token = consumes<edm::View<TrajectorySeed>>(tags[i]);
    if (!others.empty() && !others[i].label().empty()) {
      collection.otherTag = others[i];
      collection.otherToken = consumes<edm::View<TrajectorySeed>>(others[i]);
    }
    std::string const stem = tags[i].label() + tags[i].instance();
    if (stem.find('_') != std::string::npos)
      edm::LogWarning("TrajectorySeedStateValidator")
          << "seed collection " << tags[i].encode()
          << " has a '_' in its label or instance: the folders of its collection will not parse as "
             "<collection>_<associator>";
    for (auto const& category : categories_)
      collection.folders.push_back(dirName + stem + "StateAtLastHit" + category.name + "_" + associator);
    collections_.push_back(collection);
  }

  edm::ParameterSet const tp = config.getParameter<edm::ParameterSet>("tpSelection");
  tpSelector_ = TrackingParticleSelector(tp.getParameter<double>("ptMin"),
                                         tp.getParameter<double>("ptMax"),
                                         tp.getParameter<double>("minRapidity"),
                                         tp.getParameter<double>("maxRapidity"),
                                         tp.getParameter<double>("tip"),
                                         tp.getParameter<double>("lip"),
                                         tp.getParameter<int>("minHit"),
                                         tp.getParameter<bool>("signalOnly"),
                                         tp.getParameter<bool>("intimeOnly"),
                                         tp.getParameter<bool>("chargedOnly"),
                                         tp.getParameter<bool>("stableOnly"),
                                         tp.getParameter<std::vector<int>>("pdgId"),
                                         tp.getParameter<bool>("invertRapidityCut"),
                                         tp.getParameter<double>("minPhi"),
                                         tp.getParameter<double>("maxPhi"));
}

void TrajectorySeedStateValidator::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<std::vector<edm::InputTag>>("seeds", {})->setComment("the seed collections to validate");
  desc.add<std::vector<edm::InputTag>>("compareTo", {})
      ->setComment(
          "per seed collection, a second seed collection whose seeds are paired with these by hit list (an empty "
          "label: none); empty: no comparison");

  // the categories by hit composition, as the pixel / pixel-less track selections of the HLT track validation;
  // "other" hits are the tracker hits that are not pixel hits (strip or outer tracker). The residual ranges (-max..max)
  // are of order 15-20 times the core width (half the central 68% interval) of the Phase-2 HLT initial-step seeds of
  // each category in PU200 ttbar, so that the core is resolved and the tails show in the overflow
  edm::ParameterSetDescription category;
  category.add<std::string>("name", "")->setComment("appended to the collection part of the folder name; no '_'");
  category.add<int>("minPixelHits", 0);
  category.add<int>("maxPixelHits", -1)->setComment("negative: no maximum");
  category.add<int>("minOuterHits", 0);
  category.add<int>("maxOuterHits", -1)->setComment("negative: no maximum");
  category.add<double>("maxResQoverP", 0.08)->setComment("[1/GeV]");
  category.add<double>("maxResDxDz", 0.02);
  category.add<double>("maxResDyDz", 0.03);
  category.add<double>("maxResX", 0.08)->setComment("[cm]");
  category.add<double>("maxResY", 1.5)->setComment("[cm]");
  auto makeCategory = [](std::string const& name,
                         int minPixel,
                         int maxPixel,
                         int minOuter,
                         int maxOuter,
                         std::array<double, kNParameters> const& maxRes) {
    edm::ParameterSet pset;
    pset.addParameter<std::string>("name", name);
    pset.addParameter<int>("minPixelHits", minPixel);
    pset.addParameter<int>("maxPixelHits", maxPixel);
    pset.addParameter<int>("minOuterHits", minOuter);
    pset.addParameter<int>("maxOuterHits", maxOuter);
    for (int p = 0; p < kNParameters; ++p)
      pset.addParameter<double>(kParameterNames[p].range, maxRes[p]);
    return pset;
  };
  std::vector<edm::ParameterSet> categories = {
      makeCategory("", 0, -1, 0, -1, {{0.08, 0.02, 0.03, 0.08, 1.5}}),
      makeCategory("WithPixel", 1, -1, 0, -1, {{0.08, 0.02, 0.035, 0.2, 2.}}),
      makeCategory("PixelLess", 0, 0, 0, -1, {{0.2, 0.05, 0.15, 0.8, 6.}}),
      makeCategory("PixelOnly", 1, -1, 0, 0, {{0.08, 0.003, 0.003, 0.015, 0.05}}),
      makeCategory("PixelAndOther", 1, -1, 1, -1, {{0.1, 0.02, 0.035, 0.2, 2.}})};
  desc.addVPSet("categories", category, categories)
      ->setComment("the seed categories, one folder each per seed collection; the empty name is all seeds");

  desc.add<edm::InputTag>("trackingParticles", edm::InputTag("mix", "MergedTrackTruth"))
      ->setComment("the TrackingParticles of the association (the validator's label_tp_fake)");
  desc.add<edm::InputTag>("associator", edm::InputTag("hltTrackAssociatorByHits"))
      ->setComment("the track to TrackingParticle associator by hits");
  desc.add<edm::InputTag>("simHitAssociation", edm::InputTag("simHitTPAssocProducer"))
      ->setComment("the list of (TrackingParticle, simhit) pairs");

  // the TrackingParticle selection for efficiency of the Phase-2 HLT track validation (hltTrackValidator)
  edm::ParameterSetDescription tp;
  tp.add<double>("ptMin", 0.4);
  tp.add<double>("ptMax", 1e100);
  tp.add<double>("minRapidity", -4.5);
  tp.add<double>("maxRapidity", 4.5);
  tp.add<double>("tip", 60.);
  tp.add<double>("lip", 30.);
  tp.add<int>("minHit", 0);
  tp.add<bool>("signalOnly", false);
  tp.add<bool>("intimeOnly", true);
  tp.add<bool>("chargedOnly", true);
  tp.add<bool>("stableOnly", false);
  tp.add<std::vector<int>>("pdgId", {});
  tp.add<bool>("invertRapidityCut", false);
  tp.add<double>("minPhi", -3.2);
  tp.add<double>("maxPhi", 3.2);
  desc.add<edm::ParameterSetDescription>("tpSelection", tp)
      ->setComment("the selection of the matched TrackingParticle for the comparison with truth");

  desc.add<double>("minSimHitMomentumFraction", 0.)
      ->setComment(
          "truth cut: the simhit has at least this fraction of the particle's momentum at production; 0: no cut");
  desc.add<bool>("simHitSamePdgIdOnly", false)
      ->setComment("truth cut: the simhit is of the particle's own type (no fallback to the other simhit pools)");

  desc.add<std::string>("dirName", "HLT/Tracking/ValidationWRTtp/");
  desc.add<double>("minPt", 0.1);
  desc.add<double>("maxPt", 1000.);
  desc.add<int>("nintPt", 40);
  desc.add<bool>("useLogPt", true);
  desc.add<double>("minEta", -4.5);
  desc.add<double>("maxEta", 4.5);
  desc.add<int>("nintEta", 90);
  desc.add<double>("minPhi", -3.1416);
  desc.add<double>("maxPhi", 3.1416);
  desc.add<int>("nintPhi", 36);
  desc.add<int>("nintRes", 1000)->setComment("bins of the 1D residuals and differences");
  desc.add<int>("nintRes2D", 200)->setComment("residual bins of the 2D residuals against pT and eta");
  desc.add<double>("maxPull", 10.);
  desc.add<int>("nintPull", 200)->setComment("bins of the 1D pulls");
  desc.add<int>("nintPull2D", 100)->setComment("pull bins of the 2D pulls against pT and eta");
  // ranges of the parameters themselves, for the comparison of two collections
  desc.add<double>("maxValueQoverP", 2.5);
  desc.add<double>("maxValueDxDz", 4.);
  desc.add<double>("maxValueDyDz", 4.);
  desc.add<double>("maxValueX", 6.);
  desc.add<double>("maxValueY", 6.);
  desc.add<int>("nintValue", 200);
  descriptions.addWithDefaultLabel(desc);
}

MonitorElement* TrajectorySeedStateValidator::bookVsPt(DQMStore::IBooker& ibook,
                                                       std::string const& name,
                                                       std::string const& title) const {
  if (!useLogPt_)
    return ibook.book1D(name, title, nintPt_, minPt_, maxPt_);
  std::vector<double> const edges = logEdges(nintPt_, minPt_, maxPt_);
  return ibook.book1D(name, title, nintPt_, minPt_, maxPt_, [&](TH1* h) { h->GetXaxis()->Set(nintPt_, edges.data()); });
}

MonitorElement* TrajectorySeedStateValidator::bookVsPt2D(DQMStore::IBooker& ibook,
                                                         std::string const& name,
                                                         std::string const& title,
                                                         int nY,
                                                         double minY,
                                                         double maxY) const {
  if (!useLogPt_)
    return ibook.book2D(name, title, nintPt_, minPt_, maxPt_, nY, minY, maxY);
  std::vector<double> const edges = logEdges(nintPt_, minPt_, maxPt_);
  return ibook.book2D(
      name, title, nintPt_, minPt_, maxPt_, nY, minY, maxY, [&](TH1* h) { h->GetXaxis()->Set(nintPt_, edges.data()); });
}

MonitorElement* TrajectorySeedStateValidator::bookVsAxis(DQMStore::IBooker& ibook,
                                                         int axis,
                                                         std::string const& name,
                                                         std::string const& title) const {
  std::string const fullTitle = title + ";" + kAxisTitles[axis];
  if (axis == kPt)
    return bookVsPt(ibook, name, fullTitle);
  if (axis == kEta)
    return ibook.book1D(name, fullTitle, nintEta_, minEta_, maxEta_);
  return ibook.book1D(name, fullTitle, nintPhi_, minPhi_, maxPhi_);
}

void TrajectorySeedStateValidator::bookFolder(DQMStore::IBooker& ibook,
                                              FolderHistograms& h,
                                              Category const& category,
                                              edm::InputTag const& other) const {
  h.events = ibook.book1D("seedStateEvents", "events", kNEventBins, 0., kNEventBins);
  for (int i = 0; i < kNEventBins; ++i)
    h.events->setBinLabel(i + 1, kEventLabels[i]);
  h.counts = ibook.book1D("seedStateCounts", "seeds by stage of the truth matching", kNCountBins, 0., kNCountBins);
  for (int i = 0; i < kNCountBins; ++i)
    h.counts->setBinLabel(i + 1, kCountLabels[i]);
  h.simHitSelection = ibook.book1D("simHitSelection", "pool of the simhit;;seeds with a simhit", 3, 0.5, 3.5);
  h.simHitSelection->setBinLabel(1, "particle's type");
  h.simHitSelection->setBinLabel(2, "not an electron");
  h.simHitSelection->setBinLabel(3, "any");

  for (int a = 0; a < kNAxes; ++a) {
    std::string const axis = kAxisNames[a];
    h.numReco[a] = bookVsAxis(ibook, a, "num_reco_" + axis, "seeds with a valid state vs " + axis);
    h.numAssoc[a] = bookVsAxis(ibook, a, "num_assoc(recoToSim)_" + axis, "associated (recoToSim) seeds vs " + axis);
    h.numDuplicate[a] =
        bookVsAxis(ibook, a, "num_duplicate_" + axis, "associated (recoToSim) duplicate seeds vs " + axis);
    h.numPileup[a] = bookVsAxis(ibook, a, "num_pileup_" + axis, "associated (recoToSim) pileup seeds vs " + axis);
    if (a < 2)
      h.numTruth[a] = bookVsAxis(ibook, a, "num_truth_" + axis, "seeds compared with truth vs " + axis);
  }

  for (int p = 0; p < kNParameters; ++p) {
    auto const& n = kParameterNames[p];
    std::string const name = n.name;
    std::string const title = n.title;
    std::string const resTitle = title + " residual (state - simhit)" + n.unit;
    double const maxRes = category.maxRes[p];
    h.res[p] = ibook.book1D(name + "res", resTitle + ";" + resTitle, nintRes_, -maxRes, maxRes);
    h.pull[p] = ibook.book1D(name + "pull", "pull of " + title + ";pull of " + title, nintPull_, -maxPull_, maxPull_);
    h.resVsEta[p] = ibook.book2D(name + "res_vs_eta",
                                 resTitle + " vs #eta;#eta of the TrackingParticle;" + resTitle,
                                 nintEta_,
                                 minEta_,
                                 maxEta_,
                                 nintRes2D_,
                                 -maxRes,
                                 maxRes);
    h.resVsPt[p] = bookVsPt2D(ibook,
                              name + "res_vs_pt",
                              resTitle + " vs p_{T};p_{T} of the TrackingParticle [GeV];" + resTitle,
                              nintRes2D_,
                              -maxRes,
                              maxRes);
    h.pullVsEta[p] = ibook.book2D(name + "pull_vs_eta",
                                  "pull of " + title + " vs #eta;#eta of the TrackingParticle;pull of " + title,
                                  nintEta_,
                                  minEta_,
                                  maxEta_,
                                  nintPull2D_,
                                  -maxPull_,
                                  maxPull_);
    h.pullVsPt[p] = bookVsPt2D(ibook,
                               name + "pull_vs_pt",
                               "pull of " + title + " vs p_{T};p_{T} of the TrackingParticle [GeV];pull of " + title,
                               nintPull2D_,
                               -maxPull_,
                               maxPull_);
  }

  if (other.label().empty())
    return;
  std::string const otherName = other.encode();
  h.pairCounts = ibook.book1D(
      "seedStatePairCounts", "seeds paired with " + otherName + " by hit list", kNPairBins, 0., kNPairBins);
  for (int i = 0; i < kNPairBins; ++i)
    h.pairCounts->setBinLabel(i + 1, kPairLabels[i]);
  for (int a = 0; a < 2; ++a)
    h.numPaired[a] = bookVsAxis(ibook, a, std::string("num_paired_") + kAxisNames[a], "paired seeds");
  for (int p = 0; p < kNParameters; ++p) {
    auto const& n = kParameterNames[p];
    std::string const name = n.name;
    std::string const title = n.title;
    double const maxRes = category.maxRes[p];
    h.diff[p] = ibook.book1D(
        name + "diff",
        title + " difference (this - " + otherName + "), state on the same module;#Delta " + title + n.unit,
        nintRes_,
        -maxRes,
        maxRes);
    h.value[p] =
        ibook.book2D(name + "_vs_other",
                     title + ": this vs " + otherName + ";" + title + " (" + otherName + ");" + title + " (this)",
                     nintValue_,
                     -maxValue_[p],
                     maxValue_[p],
                     nintValue_,
                     -maxValue_[p],
                     maxValue_[p]);
    h.resPair[p] =
        ibook.book2D(name + "res_vs_other",
                     title + " residual: this vs " + otherName + ";residual (" + otherName + ");residual (this)",
                     nintRes2D_ / 2,
                     -maxRes,
                     maxRes,
                     nintRes2D_ / 2,
                     -maxRes,
                     maxRes);
    h.pullPair[p] = ibook.book2D(name + "pull_vs_other",
                                 title + " pull: this vs " + otherName + ";pull (" + otherName + ");pull (this)",
                                 nintPull2D_,
                                 -maxPull_,
                                 maxPull_,
                                 nintPull2D_,
                                 -maxPull_,
                                 maxPull_);
  }
}

void TrajectorySeedStateValidator::bookHistograms(DQMStore::IBooker& ibook,
                                                  edm::Run const&,
                                                  edm::EventSetup const&,
                                                  TrajectorySeedStateHistograms& histograms) const {
  histograms.folders.resize(collections_.size());
  for (size_t c = 0; c < collections_.size(); ++c) {
    histograms.folders[c].resize(categories_.size());
    for (size_t k = 0; k < categories_.size(); ++k) {
      ibook.cd();
      ibook.setCurrentFolder(collections_[c].folders[k]);
      bookFolder(ibook, histograms.folders[c][k], categories_[k], collections_[c].otherTag);
    }
  }
}

bool TrajectorySeedStateValidator::readSeeds(edm::Event const& event,
                                             edm::EDGetTokenT<edm::View<TrajectorySeed>> const& token,
                                             TrackerGeometry const& geometry,
                                             MagneticField const& field,
                                             edm::Handle<TrackingParticleCollection> const& tpHandle,
                                             reco::TrackToTrackingParticleAssociator const* associator,
                                             seedstatetruth::SimHitList const& simHits,
                                             EventSeeds& out) const {
  out.handle = event.getHandle(token);
  if (!out.handle.isValid())
    return false;
  edm::View<TrajectorySeed> const& seeds = *out.handle;

  // the associations by hits, both ways as the MultiTrackValidator makes them (simToReco for the duplicates)
  reco::RecoToSimCollectionSeed recoToSim;
  if (associator != nullptr && !seeds.empty()) {
    recoToSim = associator->associateRecoToSim(out.handle, tpHandle);
    out.simToReco = associator->associateSimToReco(out.handle, tpHandle);
  }
  out.records.clear();
  out.matches.clear();
  out.records.reserve(seeds.size());
  out.matches.reserve(seeds.size());
  for (size_t i = 0; i < seeds.size(); ++i) {
    seedstatetruth::TruthMatch const match =
        associator != nullptr ? seedstatetruth::bestMatch(recoToSim, seeds.refAt(i)) : seedstatetruth::TruthMatch();
    out.records.push_back(seedstatetruth::makeRecord(seeds[i], geometry, field, match, simHits));
    out.matches.push_back(match);
  }
  return true;
}

bool TrajectorySeedStateValidator::selected(seedstatetruth::TruthMatch const& match) const {
  return match.valid() && tpSelector_(*match.tp);
}

bool TrajectorySeedStateValidator::hasTruth(seedstatetruth::SeedRecord const& record,
                                            seedstatetruth::TruthMatch const& match) const {
  if (!record.stateOk || !record.hasSimHit || !selected(match))
    return false;
  if (simHitSamePdgIdOnly_ && record.simHitSelection != seedstatetruth::kSamePdgId)
    return false;
  if (minSimHitMomentumFraction_ > 0. &&
      !(seedstatetruth::simHitMomentumFraction(record) >= minSimHitMomentumFraction_))
    return false;
  return true;
}

void TrajectorySeedStateValidator::fillSeed(FolderHistograms const& h,
                                            seedstatetruth::SeedRecord const& record,
                                            seedstatetruth::TruthMatch const& match,
                                            bool duplicate) const {
  h.counts->Fill(kCountSeeds);
  if (!record.stateOk)
    return;
  auto const kinematics = stateKinematics(record);
  h.counts->Fill(kCountValidState);
  for (int a = 0; a < kNAxes; ++a)
    h.numReco[a]->Fill(kinematics[a]);
  if (record.stateDetIdIsLastHit)
    h.counts->Fill(kCountStateOnLastHit);
  if (!record.hasMatch)
    return;
  h.counts->Fill(kCountAssociated);
  for (int a = 0; a < kNAxes; ++a) {
    h.numAssoc[a]->Fill(kinematics[a]);
    if (duplicate)
      h.numDuplicate[a]->Fill(kinematics[a]);
    if (!match.anySignal)
      h.numPileup[a]->Fill(kinematics[a]);
  }
  if (!selected(match))
    return;
  h.counts->Fill(kCountSelected);
  if (record.tpIsSignal)
    h.counts->Fill(kCountSignal);
  if (!record.hasSimHit)
    return;
  h.counts->Fill(kCountSimHit);
  h.simHitSelection->Fill(record.simHitSelection);
  if (!hasTruth(record, match))
    return;
  h.counts->Fill(kCountTruth);
  h.numTruth[kPt]->Fill(kinematics[kPt]);
  h.numTruth[kEta]->Fill(kinematics[kEta]);
  for (int p = 0; p < kNParameters; ++p) {
    float const residual = seedstatetruth::residual(record, p);
    if (std::isfinite(residual)) {
      h.res[p]->Fill(residual);
      h.resVsEta[p]->Fill(record.tpEta, residual);
      h.resVsPt[p]->Fill(record.tpPt, residual);
    }
    float const pull = seedstatetruth::pull(record, p);
    if (std::isfinite(pull)) {
      h.pull[p]->Fill(pull);
      h.pullVsEta[p]->Fill(record.tpEta, pull);
      h.pullVsPt[p]->Fill(record.tpPt, pull);
    }
  }
}

void TrajectorySeedStateValidator::fillPair(FolderHistograms const& h,
                                            seedstatetruth::SeedRecord const& a,
                                            bool truthA,
                                            seedstatetruth::SeedRecord const* b,
                                            bool truthB) const {
  h.pairCounts->Fill(kPairSeeds);
  if (b == nullptr)
    return;
  auto const kinematics = stateKinematics(a);
  h.pairCounts->Fill(kPairPaired);
  h.numPaired[kPt]->Fill(kinematics[kPt]);
  h.numPaired[kEta]->Fill(kinematics[kEta]);
  // local parameters compare only on the same surface
  if (!b->stateOk || a.stateDetId != b->stateDetId)
    return;
  h.pairCounts->Fill(kPairSameModule);
  for (int p = 0; p < kNParameters; ++p) {
    float const va = seedstatetruth::stateParameter(a, p);
    float const vb = seedstatetruth::stateParameter(*b, p);
    h.diff[p]->Fill(va - vb);
    h.value[p]->Fill(vb, va);
  }
  if (!truthA || !truthB)
    return;
  h.pairCounts->Fill(kPairBothTruth);
  for (int p = 0; p < kNParameters; ++p) {
    float const ra = seedstatetruth::residual(a, p);
    float const rb = seedstatetruth::residual(*b, p);
    if (std::isfinite(ra) && std::isfinite(rb))
      h.resPair[p]->Fill(rb, ra);
    float const pa = seedstatetruth::pull(a, p);
    float const pb = seedstatetruth::pull(*b, p);
    if (std::isfinite(pa) && std::isfinite(pb))
      h.pullPair[p]->Fill(pb, pa);
  }
}

void TrajectorySeedStateValidator::dqmAnalyze(edm::Event const& event,
                                              edm::EventSetup const& setup,
                                              TrajectorySeedStateHistograms const& histograms) const {
  auto const& geometry = setup.getData(geometryToken_);
  auto const& field = setup.getData(fieldToken_);

  // the truth products; without them the seeds are counted without truth
  edm::Handle<TrackingParticleCollection> const tpHandle = event.getHandle(tpToken_);
  edm::Handle<seedstatetruth::SimHitList> const simHitHandle = event.getHandle(simHitToken_);
  edm::Handle<reco::TrackToTrackingParticleAssociator> const associatorHandle = event.getHandle(associatorToken_);
  bool const truthAvailable = tpHandle.isValid() && simHitHandle.isValid() && associatorHandle.isValid();
  seedstatetruth::SimHitList const noSimHits;
  reco::TrackToTrackingParticleAssociator const* associator = truthAvailable ? &*associatorHandle : nullptr;
  seedstatetruth::SimHitList const& simHits = truthAvailable ? *simHitHandle : noSimHits;

  for (size_t c = 0; c < collections_.size(); ++c) {
    Collection const& collection = collections_[c];
    auto const& folders = histograms.folders[c];
    for (auto const& h : folders) {
      h.events->Fill(kEventAll);
      if (!truthAvailable)
        h.events->Fill(kEventNoTruth);
    }
    EventSeeds seeds;
    if (!readSeeds(event, collection.token, geometry, field, tpHandle, associator, simHits, seeds)) {
      for (auto const& h : folders)
        h.events->Fill(kEventNoSeeds);
      continue;
    }

    // the categories of each seed, its truth, and the seeds of each category associated to each TrackingParticle
    size_t const nSeeds = seeds.records.size();
    std::vector<std::vector<bool>> inCategory(categories_.size(), std::vector<bool>(nSeeds));
    for (size_t k = 0; k < categories_.size(); ++k)
      for (size_t i = 0; i < nSeeds; ++i)
        inCategory[k][i] = categories_[k].contains(seeds.records[i]);
    std::vector<bool> truth(nSeeds);
    for (size_t i = 0; i < nSeeds; ++i)
      truth[i] = hasTruth(seeds.records[i], seeds.matches[i]);

    for (size_t k = 0; k < categories_.size(); ++k) {
      for (size_t i = 0; i < nSeeds; ++i) {
        if (!inCategory[k][i])
          continue;
        // a duplicate: the match is associated (simToReco) to more than one seed of the category
        bool duplicate = false;
        if (auto const& match = seeds.matches[i]; match.valid()) {
          if (auto const found = seeds.simToReco.find(match.tp); found != seeds.simToReco.end()) {
            int nAssociated = 0;
            for (auto const& [seed, quality] : found->val)
              nAssociated += inCategory[k][seed.key()] ? 1 : 0;
            duplicate = nAssociated > 1;
          }
        }
        fillSeed(folders[k], seeds.records[i], seeds.matches[i], duplicate);
      }
    }

    if (collection.otherTag.label().empty())
      continue;
    EventSeeds others;
    if (!readSeeds(event, collection.otherToken, geometry, field, tpHandle, associator, simHits, others)) {
      for (auto const& h : folders)
        h.events->Fill(kEventNoOtherSeeds);
      continue;
    }
    // the seeds of the other collection by hit list; a seed pairs with the first of its hit list not yet paired
    std::map<std::vector<uint64_t>, std::vector<size_t>> byHits;
    for (size_t j = 0; j < others.records.size(); ++j)
      byHits[seedstatetruth::pairingKey(others.records[j])].push_back(j);
    std::vector<bool> used(others.records.size(), false);
    for (size_t i = 0; i < nSeeds; ++i) {
      auto const& record = seeds.records[i];
      if (!record.stateOk)
        continue;
      seedstatetruth::SeedRecord const* partner = nullptr;
      bool partnerTruth = false;
      if (auto const found = byHits.find(seedstatetruth::pairingKey(record)); found != byHits.end())
        for (size_t const j : found->second)
          if (!used[j]) {
            used[j] = true;
            partner = &others.records[j];
            partnerTruth = hasTruth(*partner, others.matches[j]);
            break;
          }
      for (size_t k = 0; k < categories_.size(); ++k)
        if (inCategory[k][i])
          fillPair(folders[k], record, truth[i], partner, partnerTruth);
    }
  }
}

DEFINE_FWK_MODULE(TrajectorySeedStateValidator);
