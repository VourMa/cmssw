#include <optional>

#include <alpaka/alpaka.hpp>

#include "RecoTracker/LSTCore/interface/alpaka/LST.h"
#include "RecoTracker/LSTGeometry/interface/Common.h"

#include "DataFormats/TrackingRecHitSoA/interface/alpaka/Phase2OTRecHitsSoACollection.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/EDMException.h"
#include "FWCore/Utilities/interface/ESInputTag.h"
#include "FWCore/Utilities/interface/InputTag.h"

#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDPutToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ESGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/Event.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EventSetup.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/global/EDProducer.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"

#include "MagneticField/Engine/interface/MagneticField.h"
#include "MagneticField/Records/interface/IdealMagneticFieldRecord.h"
#include "RecoLocalTracker/Phase2TrackerRecHits/interface/alpaka/Phase2OTModuleParamsCollection.h"
#include "RecoLocalTracker/Records/interface/TkPhase2OTCPERecord.h"
#include "RecoTracker/LSTCore/interface/OTHitCovariance.h"
#include "RecoTracker/LSTCore/interface/SeedStateFitTypes.h"
#include "RecoTracker/LSTCore/interface/alpaka/TCSeedStatesDeviceCollection.h"
#include "RecoTracker/LSTCore/interface/alpaka/TrackCandidatesDeviceCollection.h"

#include "RecoTracker/PixelTrackFitting/interface/alpaka/BLBFieldMapDevice.h"
#include "RecoTracker/PixelTrackFitting/interface/alpaka/BLMaterialMapDevice.h"
#include "RecoTracker/Record/interface/BLBFieldMapRecord.h"
#include "RecoTracker/Record/interface/BLMaterialMapRecord.h"
#include "RecoTracker/Record/interface/TrackerRecoGeometryRecord.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  class LSTProducer : public global::EDProducer<> {
  public:
    LSTProducer(edm::ParameterSet const& config)
        : EDProducer(config),
          verbose_(config.getParameter<bool>("verbose")),
          ptCut_(config.getParameter<double>("ptCut")),
          ptCutStr_(lst::floatToStr(ptCut_, 1)),
          clustSizeCut_(static_cast<uint16_t>(config.getParameter<uint32_t>("clustSizeCut"))),
          nopLSDupClean_(config.getParameter<bool>("nopLSDupClean")),
          tcpLSTriplets_(config.getParameter<bool>("tcpLSTriplets")),
          produceTCSeedStates_(config.getParameter<bool>("produceTCSeedStates")),
          useFitCorrections_(produceTCSeedStates_ && config.getParameter<bool>("useFitCorrections")),
          fitAllSizesInOneLaunch_(produceTCSeedStates_ && config.getParameter<bool>("fitAllSizesInOneLaunch")),
          lstInputToken_{consumes(config.getParameter<edm::InputTag>("lstInput"))},
          otRecHitsSoAToken_(produceTCSeedStates_ ? device::EDGetToken<reco::Phase2OTRecHitsSoACollection>{consumes(
                                                        config.getParameter<edm::InputTag>("otRecHitsSoA"))}
                                                  : device::EDGetToken<reco::Phase2OTRecHitsSoACollection>{}),
          lstESToken_{esConsumes(edm::ESInputTag("", ptCutStr_))},
          otModulesToken_(produceTCSeedStates_
                              ? OTModulesToken{esConsumes(config.getParameter<edm::ESInputTag>("otModuleParams"))}
                              : OTModulesToken{}),
          magneticFieldToken_(useFitCorrections_
                                  ? edm::ESGetToken<MagneticField, IdealMagneticFieldRecord>{esConsumes()}
                                  : edm::ESGetToken<MagneticField, IdealMagneticFieldRecord>{}),
          materialMapToken_(useFitCorrections_ ? MaterialMapToken{esConsumes()} : MaterialMapToken{}),
          bFieldMapToken_(useFitCorrections_ ? BFieldMapToken{esConsumes()} : BFieldMapToken{}),
          lstOutputToken_{produces()},
          tcSeedStatesToken_(produceTCSeedStates_ ? device::EDPutToken<lst::TCSeedStatesDeviceCollection>{produces()}
                                                  : device::EDPutToken<lst::TCSeedStatesDeviceCollection>{}) {}

    void produce(edm::StreamID sid, device::Event& iEvent, const device::EventSetup& iSetup) const override {
      lst::LST lst;
      // Inputs
      auto const& lstInputDC = iEvent.get(lstInputToken_);
      auto const& lstESDeviceData = iSetup.getData(lstESToken_);

      // The seed-state fit of the track candidates computes the global covariance of an OT hit, which the LST input
      // does not carry, from the OT rechit of the same row and the local variances and frame of its module.
      std::optional<::lst::OTHitCovarianceInputs> tcSeedStateOTHits;
      if (produceTCSeedStates_) {
        auto const otRecHits = iEvent.get(otRecHitsSoAToken_).const_view();
        auto const input = lstInputDC.const_view();
        const auto nOTRows = input.hits().metadata().size() - input.hitsIT().metadata().size();
        if (otRecHits.metadata().size() != nOTRows)
          throw edm::Exception(edm::errors::LogicError)
              << "LSTProducer: the LST input has " << nOTRows << " OT rows, but there are "
              << otRecHits.metadata().size() << " OT rechits; the seed-state fit of the track candidates needs the "
              << "OT rechits from which the LST input was made";
        tcSeedStateOTHits.emplace(
            ::lst::OTHitCovarianceInputs{otRecHits, iSetup.getData(otModulesToken_).const_view()});
      }

      // The device copies of the two maps, const ES products. bFieldOrigin is the field to which the field map is
      // normalized: the field of the fit, which the LST input carries and which hltInputLST takes from the same
      // magnetic field as here.
      std::optional<::lst::FitCorrectionMaps> fitCorrectionMaps;
      if (useFitCorrections_) {
        const auto bField = static_cast<float>(1. / iSetup.getData(magneticFieldToken_).inverseBzAtOriginInGeV());
        fitCorrectionMaps.emplace(::lst::FitCorrectionMaps{iSetup.getData(materialMapToken_).data(),
                                                           iSetup.getData(bFieldMapToken_).data(),
                                                           static_cast<double>(bField)});
      }

      lst.run(iEvent.queue(),
              verbose_,
              ptCut_,
              clustSizeCut_,
              &lstESDeviceData,
              &lstInputDC,
              nopLSDupClean_,
              tcpLSTriplets_,
              tcSeedStateOTHits ? &*tcSeedStateOTHits : nullptr,
              fitCorrectionMaps ? &*fitCorrectionMaps : nullptr,
              fitAllSizesInOneLaunch_);

      // Output
      auto lstTrackCandidates = lst.getTrackCandidates();
      iEvent.emplace(lstOutputToken_, std::move(*lstTrackCandidates.release()));
      if (produceTCSeedStates_) {
        auto tcSeedStates = lst.getTCSeedStates();
        if (!tcSeedStates) {
          throw edm::Exception(edm::errors::LogicError)
              << "LST did not return the track candidate seed states although they were "
                 "requested (produceTCSeedStates is true)";
        }
        iEvent.emplace(tcSeedStatesToken_, std::move(*tcSeedStates));
      }
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.add<edm::InputTag>("lstInput", edm::InputTag{"lstInputProducer"});
      desc.add<bool>("verbose", false);
      desc.add<double>("ptCut", 0.8);
      desc.add<uint32_t>("clustSizeCut", 16);
      desc.add<bool>("nopLSDupClean", false);
      desc.add<bool>("tcpLSTriplets", false);
      // Also produce the Broken Line Fit seed state of every track candidate (lst::TCSeedStatesDeviceCollection).
      // Needs the LST input filled on the device (hltInputLST), not the host lstInputProducer.
      desc.add<bool>("produceTCSeedStates", false);
      desc.add<edm::InputTag>("otRecHitsSoA", edm::InputTag("hltPhase2OtRecHitsSoA"))
          ->setComment(
              "the OT rechits on the device (Phase2OTRecHitsAlpaka) from which lstInput was made (its OT row r is OT "
              "rechit r); with produceTCSeedStates, the global covariances of the OT hits are computed from them and "
              "otModuleParams; not read otherwise");
      desc.add<edm::ESInputTag>("otModuleParams", edm::ESInputTag())
          ->setComment(
              "the OT module table of Phase2OTModuleParamsESProducerAlpaka, the one otRecHitsSoA was made with: the "
              "local variances and frame of each OT module, by the rechits' moduleIndex; read only with "
              "produceTCSeedStates");
      desc.add<bool>("useFitCorrections", false)
          ->setComment(
              "fit the seed states of the track candidates with the corrections of the BrokenLine fit of the "
              "pixel-track CA (material map, (Bz, Br) field map, energy loss), which needs the two map ES products; "
              "must equal the setting of the producer of lstInput; read only with produceTCSeedStates");
      desc.add<bool>("fitAllSizesInOneLaunch", false)
          ->setComment(
              "fit the seed states of the track candidates of all fit sizes in one kernel launch instead of one launch "
              "per size: each per-size launch fills only a small part of a GPU and the launches run one after the "
              "other, so their latencies add; the states are the same; read only with produceTCSeedStates");
      descriptions.addWithDefaultLabel(desc);
    }

  private:
    using OTModulesToken = device::ESGetToken<Phase2OTModuleParamsCollection, TkPhase2OTCPERecord>;
    using MaterialMapToken = device::ESGetToken<BLMaterialMapDevice, BLMaterialMapRecord>;
    using BFieldMapToken = device::ESGetToken<BLBFieldMapDevice, BLBFieldMapRecord>;

    const bool verbose_;
    const double ptCut_;
    const std::string ptCutStr_;
    const uint16_t clustSizeCut_;
    const bool nopLSDupClean_;
    const bool tcpLSTriplets_;
    const bool produceTCSeedStates_;
    const bool useFitCorrections_;
    const bool fitAllSizesInOneLaunch_;
    const device::EDGetToken<lst::LSTInputDeviceCollection> lstInputToken_;
    const device::EDGetToken<reco::Phase2OTRecHitsSoACollection> otRecHitsSoAToken_;
    const device::ESGetToken<lst::LSTESData<Device>, TrackerRecoGeometryRecord> lstESToken_;
    const OTModulesToken otModulesToken_;
    const edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> magneticFieldToken_;
    const MaterialMapToken materialMapToken_;
    const BFieldMapToken bFieldMapToken_;
    const device::EDPutToken<lst::TrackCandidatesBaseDeviceCollection> lstOutputToken_;
    const device::EDPutToken<lst::TCSeedStatesDeviceCollection> tcSeedStatesToken_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
DEFINE_FWK_ALPAKA_MODULE(LSTProducer);
