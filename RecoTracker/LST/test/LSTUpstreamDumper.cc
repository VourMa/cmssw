// Dumps, bit for bit, the products computed upstream of the LST input, so that two builds can be compared offline.
// Meant for the CPU (serial) backend: on a GPU backend the SoA products would be host copies and the dump would
// compare device results instead.
//
// The dump machinery (DumpTree, columnType, rawBits, treeName, ContentHash) is in LSTDumpTree.h, shared with
// LSTInputDumper.
//
// File format (TFileService, inside the module's directory):
//  - one TTree per product, named by its input tag with ':' replaced by '_', with the branches run (UInt_t),
//    lumi (UInt_t), event (ULong64_t), row (UInt_t) and one ULong64_t branch per column holding the raw bits:
//    a float its 32-bit pattern zero-extended, a double its 64-bit pattern, a signed integer sign-extended then
//    reinterpreted, an unsigned integer or a bool zero-extended; a fixed-size array column becomes name_0, name_1, ...
//  - the SoA scalars of a product in the tree <name>_scalars, with row = 0;
//  - the second block of a two-block SoA in the tree <name>_<block>; the module-start vector of the CA's OT hits,
//    which shares their input tag, in the tree <name>_moduleStart; the vector of the first OT rechit per module, which
//    shares the input tag of the OT rechit SoA, in the tree <name>_recHitStart;
//  - a TTree "columns" with one entry per column: tree, column, ctype (f32, f64, i8, i16, i32, i64, u8, u16, u32,
//    u64 or bool).
// Columns that a producer does not write for some rows hold whatever the allocator left there; they are written as 0
// for those rows, by a rule stated where the column is defined (the pixel tracks' fit columns). Bits that a producer
// never writes are not dumped (the status bits of the pixel rechit SoA's chargeAndStatus, see trackingHitsColumns).

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "TTree.h"

#include "CommonTools/UtilAlgos/interface/TFileService.h"
#include "DataFormats/BeamSpot/interface/BeamSpot.h"
#include "DataFormats/Common/interface/DetSetVectorNew.h"
#include "DataFormats/Phase2TrackerCluster/interface/Phase2TrackerCluster1D.h"
#include "DataFormats/SiPixelCluster/interface/SiPixelCluster.h"
#include "DataFormats/TrackSoA/interface/TracksHost.h"
#include "DataFormats/TrackerRecHit2D/interface/Phase2TrackerRecHit1D.h"
#include "DataFormats/TrackerRecHit2D/interface/SiPixelRecHitCollection.h"
#include "DataFormats/TrackingRecHitSoA/interface/Phase2OTRecHitsHost.h"
#include "DataFormats/TrackingRecHitSoA/interface/TrackingRecHitsHost.h"
#include "Geometry/CommonTopologies/interface/SimplePixelTopology.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/one/EDAnalyzer.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/ServiceRegistry/interface/Service.h"
#include "FWCore/Utilities/interface/EDGetToken.h"
#include "FWCore/Utilities/interface/ESGetToken.h"
#include "FWCore/Utilities/interface/ESInputTag.h"
#include "FWCore/Utilities/interface/EDMException.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "RecoLocalTracker/Phase2TrackerRecHits/interface/Phase2OTModuleParamsHost.h"
#include "RecoLocalTracker/Records/interface/TkPhase2OTCPERecord.h"
#include "RecoTracker/LST/test/LSTDumpTree.h"

namespace {

  // the pixels of a cluster in stored order, each as the words (row, column, adc)
  uint64_t pixelContentHash(SiPixelCluster const& cluster) {
    ContentHash hash;
    for (int ipixel = 0; ipixel < cluster.size(); ++ipixel) {
      auto const pixel = cluster.pixel(ipixel);
      hash.add(pixel.x);
      hash.add(pixel.y);
      hash.add(pixel.adc);
    }
    return hash.value();
  }

  // the content of an OT cluster as the words (first digi channel, first digi over-threshold bit, size, threshold)
  uint64_t otContentHash(Phase2TrackerCluster1D const& cluster) {
    ContentHash hash;
    hash.add(cluster.firstDigi().channel());
    hash.add(cluster.firstDigi().overThreshold());
    hash.add(cluster.size());
    hash.add(cluster.threshold());
    return hash.value();
  }

  // The column functions: called with null pointers to declare the columns, with the data to fill them.

  void pixelClusterColumns(DumpTree& t, SiPixelCluster const* cluster, uint32_t const* detId) {
    t.column("detId", [&] { return *detId; });
    t.column("minPixelRow", [&] { return cluster->minPixelRow(); });
    t.column("minPixelCol", [&] { return cluster->minPixelCol(); });
    t.column("sizeX", [&] { return cluster->sizeX(); });
    t.column("sizeY", [&] { return cluster->sizeY(); });
    t.column("size", [&] { return cluster->size(); });
    t.column("charge", [&] { return cluster->charge(); });
    t.column("originalId", [&] { return cluster->originalId(); });
    t.column("x", [&]() -> float { return cluster->x(); });
    t.column("y", [&]() -> float { return cluster->y(); });
    t.column("pixelHash", [&]() -> uint64_t { return pixelContentHash(*cluster); });
  }

  void pixelRecHitColumns(DumpTree& t, SiPixelRecHit const* hit) {
    t.column("detId", [&] { return hit->geographicalId().rawId(); });
    t.column("clusterIndex", [&] { return hit->firstClusterRef().index(); });
    t.column("localX", [&] { return hit->localPosition().x(); });
    t.column("localY", [&] { return hit->localPosition().y(); });
    t.column("localErrorXX", [&] { return hit->localPositionError().xx(); });
    t.column("localErrorXY", [&] { return hit->localPositionError().xy(); });
    t.column("localErrorYY", [&] { return hit->localPositionError().yy(); });
    t.column("qualityWord", [&] { return hit->rawQualityWord(); });
  }

  void otClusterColumns(DumpTree& t, Phase2TrackerCluster1D const* cluster, uint32_t const* detId) {
    t.column("detId", [&] { return *detId; });
    t.column("firstStrip", [&] { return cluster->firstStrip(); });
    t.column("firstRow", [&] { return cluster->firstRow(); });
    t.column("column", [&] { return cluster->column(); });
    t.column("edge", [&] { return cluster->edge(); });
    t.column("size", [&] { return cluster->size(); });
    t.column("threshold", [&] { return cluster->threshold(); });
    t.column("overThreshold", [&]() -> bool { return cluster->firstDigi().overThreshold(); });
    t.column("contentHash", [&]() -> uint64_t { return otContentHash(*cluster); });
  }

  void otRecHitColumns(DumpTree& t, Phase2TrackerRecHit1D const* hit) {
    t.column("detId", [&] { return hit->geographicalId().rawId(); });
    t.column("clusterIndex", [&] { return hit->firstClusterRef().index(); });
    t.column("localX", [&] { return hit->localPosition().x(); });
    t.column("localY", [&] { return hit->localPosition().y(); });
    t.column("localErrorXX", [&] { return hit->localPositionError().xx(); });
    t.column("localErrorXY", [&] { return hit->localPositionError().xy(); });
    t.column("localErrorYY", [&] { return hit->localPositionError().yy(); });
  }

  // reco::TrackingRecHitHost: the pixel rechit SoA and the CA's OT hits
  // pixelStatusWritten: whether the producer writes the status bits of chargeAndStatus. The Phase-2 pixel rechit SoA
  // does not: its status is copied from block-shared memory (PixelRecHits.h:94, :189) that only the generic
  // pixelCPEforDevice::errorFromDB writes (pixelCPEforDevice.h:363-367), while the Phase-2 specialisation calls
  // errorFromSize only (pixelCPEforDevice.h:395-399), so the bits differ between identical jobs. The pixel rechit SoA
  // therefore has a charge column only; the CA's OT hits, which set the whole word (Phase2OTCAHitsKernels.dev.cc:52),
  // keep chargeAndStatus.
  void trackingHitsColumns(DumpTree& t, reco::TrackingRecHitConstView const* v, uint32_t i, bool pixelStatusWritten) {
    t.column("xLocal", [&]() -> float { return (*v)[i].xLocal(); });
    t.column("yLocal", [&]() -> float { return (*v)[i].yLocal(); });
    t.column("xerrLocal", [&]() -> float { return (*v)[i].xerrLocal(); });
    t.column("yerrLocal", [&]() -> float { return (*v)[i].yerrLocal(); });
    t.column("xGlobal", [&]() -> float { return (*v)[i].xGlobal(); });
    t.column("yGlobal", [&]() -> float { return (*v)[i].yGlobal(); });
    t.column("zGlobal", [&]() -> float { return (*v)[i].zGlobal(); });
    t.column("rGlobal", [&]() -> float { return (*v)[i].rGlobal(); });
    t.column("iphi", [&]() -> int16_t { return (*v)[i].iphi(); });
    if (pixelStatusWritten) {
      // a bit-field struct: its fields packed as status bits 0-6 (isBigX, isOneX, isBigY, isOneY, qBin) and the
      // charge in bits 8-31, so that unused bits cannot differ between builds
      t.column("chargeAndStatus", [&]() -> uint32_t {
        const SiPixelHitStatusAndCharge word = (*v)[i].chargeAndStatus();
        return uint32_t(word.status.isBigX) | uint32_t(word.status.isOneX) << 1 | uint32_t(word.status.isBigY) << 2 |
               uint32_t(word.status.isOneY) << 3 | uint32_t(word.status.qBin) << 4 | uint32_t(word.charge) << 8;
      });
    } else {
      // the 24-bit charge
      t.column("charge", [&]() -> uint32_t { return (*v)[i].chargeAndStatus().charge; });
    }
    t.column("clusterSizeX", [&]() -> int16_t { return (*v)[i].clusterSizeX(); });
    t.column("clusterSizeY", [&]() -> int16_t { return (*v)[i].clusterSizeY(); });
    t.column("detectorIndex", [&]() -> uint16_t { return (*v)[i].detectorIndex(); });
  }

  void trackingHitsScalarColumns(DumpTree& t, reco::TrackingRecHitConstView const* v) {
    t.column("offsetBPIX2", [&]() -> int32_t { return v->offsetBPIX2(); });
  }

  void hitModulesColumns(DumpTree& t, reco::HitModuleSoAConstView const* v, uint32_t i) {
    t.column("moduleStart", [&]() -> uint32_t { return (*v)[i].moduleStart(); });
  }

  // The Phase-2 OT rechit SoA: global position, module row and cluster size. The DetId and the local position errors
  // are not columns of the SoA; they are the module's row of the module table of the EventSetup, looked up by the
  // rechit's moduleIndex, and are dumped here so that the dump carries them per rechit.
  void otRecHitsSoAColumns(DumpTree& t,
                           reco::Phase2OTRecHitsConstView const* v,
                           Phase2OTModuleParamsSoA::ConstView const* modules,
                           uint32_t i) {
    t.column("moduleIndex", [&]() -> uint16_t { return (*v)[i].moduleIndex(); });
    t.column("detId", [&]() -> uint32_t { return (*modules)[(*v)[i].moduleIndex()].detId(); });
    t.column("clusterSize", [&]() -> uint16_t { return (*v)[i].clusterSize(); });
    t.column("xerrLocal", [&]() -> float { return (*modules)[(*v)[i].moduleIndex()].xerrLocal(); });
    t.column("yerrLocal", [&]() -> float { return (*modules)[(*v)[i].moduleIndex()].yerrLocal(); });
    t.column("xGlobal", [&]() -> float { return (*v)[i].xGlobal(); });
    t.column("yGlobal", [&]() -> float { return (*v)[i].yGlobal(); });
    t.column("zGlobal", [&]() -> float { return (*v)[i].zGlobal(); });
  }

  void vectorColumns(DumpTree& t, std::vector<uint32_t> const* v, uint32_t i) {
    t.column("value", [&]() -> uint32_t { return (*v)[i]; });
  }

  // Whether the CA's fit wrote the fit columns (chi2, eta, pt, state, covariance) of pixel track i. Only tracks in
  // the hit-multiplicity histogram are fitted, and Kernel_countMultiplicity / Kernel_fillMultiplicity leave out
  // tracks with fewer than 3 hits and early duplicates, quality edup (CAHitNtupletGeneratorKernelsImpl.h:836-839,
  // :859-862; Kernel_classifyTracks skips edup too, :883-885). The broken-line fit then covers the multiplicity bins
  // 3 to maxHitsOnTrack - 1 (BrokenLineFit.h:281-413, the last call fitting bins maxHitsOnTrackForFullFit to
  // maxHitsOnTrack - 1), and writes the fit columns at BrokenLineFit.h:224-227. The menu's CA runs with the Phase2OT
  // traits (CAHitNtupletAlpakaPhase2OT). A track selected by PixelTrackTorchHighPuritySelector is a copy of a CA
  // track of quality tight or better, so the same rule applies to it.
  // The rule relies on the menu's configuration: the broken-line fit is the one that runs, which holds with fitNas4 =
  // False and useRiemannFit = False (HLTrigger/Configuration/python/HLT_75e33/modules/hltPhase2PixelTracksSoA_cfi.py:
  // 181-182; with either set the fit chooses other bins and writes other columns), and maxHitsOnTrack is 21 for the
  // Phase2OT traits (Geometry/CommonTopologies/interface/SimplePixelTopology.h:522, inherited from Phase2 by
  // Phase2OT at :641). With another configuration the rule has to be re-derived before the fit columns are trusted.
  bool fitColumnsWritten(reco::TrackSoAConstView const& v, uint32_t i) {
    const uint32_t nHits = v[i].hitOffsets() - (i == 0 ? 0 : v[i - 1].hitOffsets());
    return v[i].quality() != pixelTrack::Quality::edup && nHits >= 3 &&
           nHits <= pixelTopology::Phase2OT::maxHitsOnTrack - 1;
  }

  // reco::TracksHost: the pixel tracks; the fit columns are 0 where the fit did not write them (fitColumnsWritten)
  void tracksColumns(DumpTree& t, reco::TrackSoAConstView const* v, uint32_t i) {
    const bool fitted = v != nullptr && fitColumnsWritten(*v, i);
    t.column("quality", [&]() -> pixelTrack::Quality { return (*v)[i].quality(); });
    t.column("fitColumnsWritten", [&]() -> bool { return fitted; });
    t.column("chi2", [&]() -> float { return fitted ? (*v)[i].chi2() : 0.f; });
    t.column("nLayers", [&]() -> int8_t { return (*v)[i].nLayers(); });
    t.column("eta", [&]() -> float { return fitted ? (*v)[i].eta() : 0.f; });
    t.column("pt", [&]() -> float { return fitted ? (*v)[i].pt() : 0.f; });
    for (int k = 0; k < 5; ++k)
      t.column("state_" + std::to_string(k), [&]() -> float { return fitted ? (*v)[i].state()(k) : 0.f; });
    for (int k = 0; k < 15; ++k)
      t.column("covariance_" + std::to_string(k), [&]() -> float { return fitted ? (*v)[i].covariance()(k) : 0.f; });
    t.column("hitOffsets", [&]() -> uint32_t { return (*v)[i].hitOffsets(); });
  }

  void tracksScalarColumns(DumpTree& t, reco::TrackSoAConstView const* v) {
    t.column("nTracks", [&]() -> int { return v->nTracks(); });
  }

  void trackHitsColumns(DumpTree& t, reco::TrackHitSoAConstView const* v, uint32_t i) {
    t.column("id", [&]() -> uint32_t { return (*v)[i].id(); });
    t.column("detId", [&]() -> uint32_t { return (*v)[i].detId(); });
  }

  void beamSpotColumns(DumpTree& t, reco::BeamSpot const* beamSpot) {
    t.column("x0", [&] { return beamSpot->x0(); });
    t.column("y0", [&] { return beamSpot->y0(); });
    t.column("z0", [&] { return beamSpot->z0(); });
    t.column("sigmaZ", [&] { return beamSpot->sigmaZ(); });
    t.column("dxdz", [&] { return beamSpot->dxdz(); });
    t.column("dydz", [&] { return beamSpot->dydz(); });
    t.column("BeamWidthX", [&] { return beamSpot->BeamWidthX(); });
    t.column("BeamWidthY", [&] { return beamSpot->BeamWidthY(); });
    t.column("emittanceX", [&] { return beamSpot->emittanceX(); });
    t.column("emittanceY", [&] { return beamSpot->emittanceY(); });
    t.column("betaStar", [&] { return beamSpot->betaStar(); });
    t.column("type", [&]() -> int32_t { return beamSpot->type(); });
    // the upper triangle of the 7x7 covariance, row by row
    for (int row = 0, k = 0; row < reco::BeamSpot::dimension; ++row)
      for (int col = row; col < reco::BeamSpot::dimension; ++col, ++k)
        t.column("covariance_" + std::to_string(k), [&] { return beamSpot->covariance(row, col); });
  }

}  // namespace

class LSTUpstreamDumper : public edm::one::EDAnalyzer<edm::one::SharedResources> {
public:
  explicit LSTUpstreamDumper(edm::ParameterSet const& iConfig);
  ~LSTUpstreamDumper() override = default;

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
  // the product, or nullptr (counted) when it is missing
  template <typename T>
  T const* product(edm::Event const& iEvent, edm::EDGetTokenT<T> const& token, std::string const& name);

  void dumpTrackingRecHits(edm::EventID const& id,
                           reco::TrackingRecHitHost const& hits,
                           DumpTree& hitsTree,
                           DumpTree& scalarsTree,
                           DumpTree& modulesTree,
                           bool pixelStatusWritten);

  const edm::InputTag pixelClustersTag_;
  const edm::InputTag pixelRecHitsSoATag_;
  const edm::InputTag pixelRecHitsTag_;
  const edm::InputTag otClustersTag_;
  const edm::InputTag otRecHitsSoATag_;
  const edm::InputTag otRecHitsTag_;
  const edm::InputTag caOTHitsTag_;
  const edm::InputTag otRecHitStartTag_;
  const std::vector<edm::InputTag> pixelTracksSoATags_;
  const edm::InputTag beamSpotTag_;

  const edm::EDGetTokenT<SiPixelClusterCollectionNew> pixelClustersToken_;
  const edm::EDGetTokenT<reco::TrackingRecHitHost> pixelRecHitsSoAToken_;
  const edm::EDGetTokenT<SiPixelRecHitCollection> pixelRecHitsToken_;
  const edm::EDGetTokenT<Phase2TrackerCluster1DCollectionNew> otClustersToken_;
  const edm::EDGetTokenT<reco::Phase2OTRecHitsHost> otRecHitsSoAToken_;
  const edm::EDGetTokenT<Phase2TrackerRecHit1DCollectionNew> otRecHitsToken_;
  const edm::EDGetTokenT<std::vector<uint32_t>> otRecHitStartToken_;
  const edm::ESGetToken<Phase2OTModuleParamsHost, TkPhase2OTCPERecord> otModuleParamsToken_;
  const edm::EDGetTokenT<reco::TrackingRecHitHost> caOTHitsToken_;
  const edm::EDGetTokenT<std::vector<uint32_t>> caOTHitsModuleStartToken_;
  const std::vector<edm::EDGetTokenT<reco::TracksHost>> pixelTracksSoATokens_;
  const edm::EDGetTokenT<reco::BeamSpot> beamSpotToken_;

  // the trees, created in beginJob; the module is an edm::one module, so they are filled serially
  std::unique_ptr<DumpTree> pixelClustersTree_;
  std::unique_ptr<DumpTree> pixelRecHitsSoATree_, pixelRecHitsSoAScalarsTree_, pixelRecHitsSoAModulesTree_;
  std::unique_ptr<DumpTree> pixelRecHitsTree_;
  std::unique_ptr<DumpTree> otClustersTree_;
  std::unique_ptr<DumpTree> otRecHitsSoATree_, otRecHitStartTree_;
  std::unique_ptr<DumpTree> otRecHitsTree_;
  std::unique_ptr<DumpTree> caOTHitsTree_, caOTHitsScalarsTree_, caOTHitsModulesTree_;
  std::unique_ptr<DumpTree> caOTHitsModuleStartTree_;
  std::vector<std::unique_ptr<DumpTree>> pixelTracksTrees_, pixelTracksScalarsTrees_, pixelTrackHitsTrees_;
  std::unique_ptr<DumpTree> beamSpotTree_;

  // events in which each product was missing, by tree name
  std::vector<std::pair<std::string, unsigned long long>> missing_;
  unsigned long long nEvents_ = 0;
};

LSTUpstreamDumper::LSTUpstreamDumper(edm::ParameterSet const& iConfig)
    : pixelClustersTag_(iConfig.getParameter<edm::InputTag>("pixelClusters")),
      pixelRecHitsSoATag_(iConfig.getParameter<edm::InputTag>("pixelRecHitsSoA")),
      pixelRecHitsTag_(iConfig.getParameter<edm::InputTag>("pixelRecHits")),
      otClustersTag_(iConfig.getParameter<edm::InputTag>("otClusters")),
      otRecHitsSoATag_(iConfig.getParameter<edm::InputTag>("otRecHitsSoA")),
      otRecHitsTag_(iConfig.getParameter<edm::InputTag>("otRecHits")),
      caOTHitsTag_(iConfig.getParameter<edm::InputTag>("caOTHits")),
      otRecHitStartTag_(otRecHitsSoATag_),
      pixelTracksSoATags_(iConfig.getParameter<std::vector<edm::InputTag>>("pixelTracksSoA")),
      beamSpotTag_(iConfig.getParameter<edm::InputTag>("beamSpot")),
      pixelClustersToken_(optionalConsumes<SiPixelClusterCollectionNew>(pixelClustersTag_)),
      pixelRecHitsSoAToken_(optionalConsumes<reco::TrackingRecHitHost>(pixelRecHitsSoATag_)),
      pixelRecHitsToken_(optionalConsumes<SiPixelRecHitCollection>(pixelRecHitsTag_)),
      otClustersToken_(optionalConsumes<Phase2TrackerCluster1DCollectionNew>(otClustersTag_)),
      otRecHitsSoAToken_(optionalConsumes<reco::Phase2OTRecHitsHost>(otRecHitsSoATag_)),
      otRecHitsToken_(optionalConsumes<Phase2TrackerRecHit1DCollectionNew>(otRecHitsTag_)),
      otRecHitStartToken_(optionalConsumes<std::vector<uint32_t>>(otRecHitStartTag_)),
      otModuleParamsToken_(esConsumes(iConfig.getParameter<edm::ESInputTag>("otModuleParams"))),
      caOTHitsToken_(optionalConsumes<reco::TrackingRecHitHost>(caOTHitsTag_)),
      caOTHitsModuleStartToken_(optionalConsumes<std::vector<uint32_t>>(caOTHitsTag_)),
      pixelTracksSoATokens_([this]() {
        std::vector<edm::EDGetTokenT<reco::TracksHost>> tokens;
        for (auto const& tag : pixelTracksSoATags_)
          tokens.push_back(optionalConsumes<reco::TracksHost>(tag));
        return tokens;
      }()),
      beamSpotToken_(optionalConsumes<reco::BeamSpot>(beamSpotTag_)) {
  usesResource(TFileService::kSharedResource);
}

void LSTUpstreamDumper::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("pixelClusters", edm::InputTag("hltSiPixelClusters"))
      ->setComment("an empty label skips a product");
  desc.add<edm::InputTag>("pixelRecHitsSoA", edm::InputTag("hltPhase2SiPixelRecHitsSoA"));
  desc.add<edm::InputTag>("pixelRecHits", edm::InputTag("hltSiPixelRecHits"));
  desc.add<edm::InputTag>("otClusters", edm::InputTag("hltSiPhase2Clusters"));
  desc.add<edm::InputTag>("otRecHitsSoA", edm::InputTag("hltPhase2OtRecHitsSoA"))
      ->setComment("the device OT rechits SoA and (same label) the vector of the first rechit per module");
  desc.add<edm::ESInputTag>("otModuleParams", edm::ESInputTag("", "HLT"))
      ->setComment("the OT module table that holds the DetId and the local position errors of the rechits' modules");
  desc.add<edm::InputTag>("otRecHits", edm::InputTag("hltSiPhase2RecHits"));
  desc.add<edm::InputTag>("caOTHits", edm::InputTag("hltPhase2OtCAHitsSoA"))
      ->setComment("the CA's OT hits SoA and its module starts");
  desc.add<std::vector<edm::InputTag>>(
          "pixelTracksSoA",
          {edm::InputTag("hltPhase2PixelTrackTorchHighPuritySelector"), edm::InputTag("hltPhase2PixelTracksSoA")})
      ->setComment("pixel track SoAs; the first is the one the device-built LST input reads");
  desc.add<edm::InputTag>("beamSpot", edm::InputTag("hltOnlineBeamSpot"));
  descriptions.addWithDefaultLabel(desc);
}

void LSTUpstreamDumper::beginJob() {
  edm::Service<TFileService> fs;
  std::vector<DumpTree const*> trees;
  auto make = [&](std::unique_ptr<DumpTree>& tree, std::string name, auto&& columns) {
    tree = std::make_unique<DumpTree>(*fs, std::move(name), columns);
    trees.push_back(tree.get());
  };

  if (!pixelClustersToken_.isUninitialized())
    make(
        pixelClustersTree_, treeName(pixelClustersTag_), [](DumpTree& t) { pixelClusterColumns(t, nullptr, nullptr); });
  if (!pixelRecHitsSoAToken_.isUninitialized()) {
    auto const name = treeName(pixelRecHitsSoATag_);
    make(pixelRecHitsSoATree_, name, [](DumpTree& t) { trackingHitsColumns(t, nullptr, 0, false); });
    make(pixelRecHitsSoAScalarsTree_, name + "_scalars", [](DumpTree& t) { trackingHitsScalarColumns(t, nullptr); });
    make(pixelRecHitsSoAModulesTree_, name + "_hitModules", [](DumpTree& t) { hitModulesColumns(t, nullptr, 0); });
  }
  if (!pixelRecHitsToken_.isUninitialized())
    make(pixelRecHitsTree_, treeName(pixelRecHitsTag_), [](DumpTree& t) { pixelRecHitColumns(t, nullptr); });
  if (!otClustersToken_.isUninitialized())
    make(otClustersTree_, treeName(otClustersTag_), [](DumpTree& t) { otClusterColumns(t, nullptr, nullptr); });
  if (!otRecHitsSoAToken_.isUninitialized()) {
    make(otRecHitsSoATree_, treeName(otRecHitsSoATag_), [](DumpTree& t) {
      otRecHitsSoAColumns(t, nullptr, nullptr, 0);
    });
    make(otRecHitStartTree_, treeName(otRecHitStartTag_) + "_recHitStart", [](DumpTree& t) {
      vectorColumns(t, nullptr, 0);
    });
  }
  if (!otRecHitsToken_.isUninitialized())
    make(otRecHitsTree_, treeName(otRecHitsTag_), [](DumpTree& t) { otRecHitColumns(t, nullptr); });
  if (!caOTHitsToken_.isUninitialized()) {
    auto const name = treeName(caOTHitsTag_);
    make(caOTHitsTree_, name, [](DumpTree& t) { trackingHitsColumns(t, nullptr, 0, true); });
    make(caOTHitsScalarsTree_, name + "_scalars", [](DumpTree& t) { trackingHitsScalarColumns(t, nullptr); });
    make(caOTHitsModulesTree_, name + "_hitModules", [](DumpTree& t) { hitModulesColumns(t, nullptr, 0); });
    make(caOTHitsModuleStartTree_, name + "_moduleStart", [](DumpTree& t) { vectorColumns(t, nullptr, 0); });
  }
  pixelTracksTrees_.resize(pixelTracksSoATags_.size());
  pixelTracksScalarsTrees_.resize(pixelTracksSoATags_.size());
  pixelTrackHitsTrees_.resize(pixelTracksSoATags_.size());
  for (size_t itag = 0; itag < pixelTracksSoATags_.size(); ++itag) {
    if (pixelTracksSoATokens_[itag].isUninitialized())
      continue;
    auto const name = treeName(pixelTracksSoATags_[itag]);
    make(pixelTracksTrees_[itag], name, [](DumpTree& t) { tracksColumns(t, nullptr, 0); });
    make(pixelTracksScalarsTrees_[itag], name + "_scalars", [](DumpTree& t) { tracksScalarColumns(t, nullptr); });
    make(pixelTrackHitsTrees_[itag], name + "_trackHits", [](DumpTree& t) { trackHitsColumns(t, nullptr, 0); });
  }
  if (!beamSpotToken_.isUninitialized())
    make(beamSpotTree_, treeName(beamSpotTag_), [](DumpTree& t) { beamSpotColumns(t, nullptr); });

  for (auto const* tree : trees)
    missing_.emplace_back(tree->name(), 0);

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

template <typename T>
T const* LSTUpstreamDumper::product(edm::Event const& iEvent,
                                    edm::EDGetTokenT<T> const& token,
                                    std::string const& name) {
  if (token.isUninitialized())
    return nullptr;
  auto const handle = iEvent.getHandle(token);
  if (handle.isValid())
    return handle.product();
  for (auto& [productName, count] : missing_)
    if (productName == name)
      ++count;
  return nullptr;
}

void LSTUpstreamDumper::dumpTrackingRecHits(edm::EventID const& id,
                                            reco::TrackingRecHitHost const& hits,
                                            DumpTree& hitsTree,
                                            DumpTree& scalarsTree,
                                            DumpTree& modulesTree,
                                            bool pixelStatusWritten) {
  auto const view = hits.const_view();
  const reco::TrackingRecHitConstView hitsView = view.trackingHits();
  const reco::HitModuleSoAConstView modulesView = view.hitModules();
  for (int32_t i = 0; i < hitsView.metadata().size(); ++i)
    hitsTree.fill(id, i, [&](DumpTree& t) { trackingHitsColumns(t, &hitsView, i, pixelStatusWritten); });
  scalarsTree.fill(id, 0, [&](DumpTree& t) { trackingHitsScalarColumns(t, &hitsView); });
  for (int32_t i = 0; i < modulesView.metadata().size(); ++i)
    modulesTree.fill(id, i, [&](DumpTree& t) { hitModulesColumns(t, &modulesView, i); });
}

void LSTUpstreamDumper::analyze(edm::Event const& iEvent, edm::EventSetup const& iSetup) {
  ++nEvents_;
  auto const id = iEvent.id();

  if (auto const* clusters =
          product(iEvent, pixelClustersToken_, pixelClustersTree_ ? pixelClustersTree_->name() : "")) {
    uint32_t row = 0;
    for (auto const& detSet : *clusters) {
      const uint32_t detId = detSet.detId();
      for (auto const& cluster : detSet)
        pixelClustersTree_->fill(id, row++, [&](DumpTree& t) { pixelClusterColumns(t, &cluster, &detId); });
    }
  }
  if (auto const* hits =
          product(iEvent, pixelRecHitsSoAToken_, pixelRecHitsSoATree_ ? pixelRecHitsSoATree_->name() : ""))
    dumpTrackingRecHits(
        id, *hits, *pixelRecHitsSoATree_, *pixelRecHitsSoAScalarsTree_, *pixelRecHitsSoAModulesTree_, false);
  if (auto const* hits = product(iEvent, pixelRecHitsToken_, pixelRecHitsTree_ ? pixelRecHitsTree_->name() : "")) {
    uint32_t row = 0;
    for (auto const& detSet : *hits)
      for (auto const& hit : detSet)
        pixelRecHitsTree_->fill(id, row++, [&](DumpTree& t) { pixelRecHitColumns(t, &hit); });
  }
  if (auto const* clusters = product(iEvent, otClustersToken_, otClustersTree_ ? otClustersTree_->name() : "")) {
    uint32_t row = 0;
    for (auto const& detSet : *clusters) {
      const uint32_t detId = detSet.detId();
      for (auto const& cluster : detSet)
        otClustersTree_->fill(id, row++, [&](DumpTree& t) { otClusterColumns(t, &cluster, &detId); });
    }
  }
  if (auto const* hits = product(iEvent, otRecHitsSoAToken_, otRecHitsSoATree_ ? otRecHitsSoATree_->name() : "")) {
    const reco::Phase2OTRecHitsConstView view = hits->const_view();
    const Phase2OTModuleParamsSoA::ConstView modules = iSetup.getData(otModuleParamsToken_).const_view();
    for (int32_t i = 0; i < view.metadata().size(); ++i) {
      if (view[i].moduleIndex() >= modules.metadata().size())
        throw edm::Exception(edm::errors::LogicError)
            << "LSTUpstreamDumper: the OT rechit " << i << " has the module index " << view[i].moduleIndex()
            << ", past the " << modules.metadata().size() << " rows of the module table";
      otRecHitsSoATree_->fill(id, i, [&](DumpTree& t) { otRecHitsSoAColumns(t, &view, &modules, i); });
    }
    if (auto const* starts = product(iEvent, otRecHitStartToken_, otRecHitStartTree_->name()))
      for (uint32_t i = 0; i < starts->size(); ++i)
        otRecHitStartTree_->fill(id, i, [&](DumpTree& t) { vectorColumns(t, starts, i); });
  }
  if (auto const* hits = product(iEvent, otRecHitsToken_, otRecHitsTree_ ? otRecHitsTree_->name() : "")) {
    uint32_t row = 0;
    for (auto const& detSet : *hits)
      for (auto const& hit : detSet)
        otRecHitsTree_->fill(id, row++, [&](DumpTree& t) { otRecHitColumns(t, &hit); });
  }
  if (caOTHitsTree_) {
    if (auto const* hits = product(iEvent, caOTHitsToken_, caOTHitsTree_->name()))
      dumpTrackingRecHits(id, *hits, *caOTHitsTree_, *caOTHitsScalarsTree_, *caOTHitsModulesTree_, true);
    if (auto const* starts = product(iEvent, caOTHitsModuleStartToken_, caOTHitsModuleStartTree_->name()))
      for (uint32_t i = 0; i < starts->size(); ++i)
        caOTHitsModuleStartTree_->fill(id, i, [&](DumpTree& t) { vectorColumns(t, starts, i); });
  }
  for (size_t itag = 0; itag < pixelTracksSoATokens_.size(); ++itag) {
    if (!pixelTracksTrees_[itag])
      continue;
    auto const* tracks = product(iEvent, pixelTracksSoATokens_[itag], pixelTracksTrees_[itag]->name());
    if (tracks == nullptr)
      continue;
    // only the filled rows: the rows past nTracks, and the hits past the last track's offset, are not written by the
    // producers and would differ between any two jobs
    auto const view = tracks->const_view();
    const reco::TrackSoAConstView tracksView = view.tracks();
    const reco::TrackHitSoAConstView hitsView = view.trackHits();
    const int32_t nTracks = std::clamp<int32_t>(tracksView.nTracks(), 0, tracksView.metadata().size());
    for (int32_t i = 0; i < nTracks; ++i)
      pixelTracksTrees_[itag]->fill(id, i, [&](DumpTree& t) { tracksColumns(t, &tracksView, i); });
    pixelTracksScalarsTrees_[itag]->fill(id, 0, [&](DumpTree& t) { tracksScalarColumns(t, &tracksView); });
    const int32_t nHits =
        nTracks == 0 ? 0 : std::clamp<int32_t>(tracksView[nTracks - 1].hitOffsets(), 0, hitsView.metadata().size());
    for (int32_t i = 0; i < nHits; ++i)
      pixelTrackHitsTrees_[itag]->fill(id, i, [&](DumpTree& t) { trackHitsColumns(t, &hitsView, i); });
  }
  if (auto const* beamSpot = product(iEvent, beamSpotToken_, beamSpotTree_ ? beamSpotTree_->name() : ""))
    beamSpotTree_->fill(id, 0, [&](DumpTree& t) { beamSpotColumns(t, beamSpot); });
}

void LSTUpstreamDumper::endJob() {
  std::ostringstream summary;
  summary << "LSTUpstreamDumper: " << nEvents_ << " events; events with the product missing, by tree:\n";
  for (auto const& [name, count] : missing_)
    summary << "  " << name << " " << count << "\n";
  edm::LogWarning("LSTUpstreamDumper") << summary.str();
  // a product that never arrived leaves an empty tree: a dump that compares equal to another one for that reason
  // alone must not look like a good dump
  if (nEvents_ > 0) {
    std::ostringstream absent;
    for (auto const& [name, count] : missing_)
      if (count == nEvents_)
        absent << " " << name;
    if (!absent.str().empty())
      throw edm::Exception(edm::errors::ProductNotFound, "LSTUpstreamDumper")
          << "the following products were missing in every one of the " << nEvents_
          << " processed events:" << absent.str() << ". Check the input tags (an empty label skips a product).";
  }
}

DEFINE_FWK_MODULE(LSTUpstreamDumper);
