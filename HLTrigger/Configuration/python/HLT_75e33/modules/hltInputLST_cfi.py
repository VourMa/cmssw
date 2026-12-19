import FWCore.ParameterSet.Config as cms

hltInputLST = cms.EDProducer('LSTInputDeviceProducer@alpaka',
    ptCut = cms.double(0.8),
    maxITHitsToDropOTHitsPurePLS = cms.int32(3),
    pixelTracksSoA = cms.InputTag('hltPhase2PixelTrackTorchHighPuritySelector'),
    pixelTracks = cms.InputTag('hltPhase2PixelTracks'),
    pixelRecHitsSoA = cms.InputTag('hltPhase2SiPixelRecHitsSoA'),
    caOTHits = cms.InputTag('hltPhase2OtCAHitsSoA'),
    otRecHitsSoA = cms.InputTag('hltPhase2OtRecHitsSoA'),
    otModuleParams = cms.ESInputTag('', 'HLT'),
    otRecHits = cms.InputTag('hltSiPhase2RecHits'),
    beamSpot = cms.InputTag('hltOnlineBeamSpot'),
    produceSeeds = cms.bool(False),
    propagator = cms.ESInputTag('', 'AnyDirectionAnalyticalPropagator'),
    useFitCorrections = cms.bool(False),
    fitAllSizesInOneLaunch = cms.bool(False),
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    )
)

# With trackingLST, the converters in makeSeed mode read the pixel seeds of hltInputLST.
from Configuration.ProcessModifiers.trackingLST_cff import trackingLST
trackingLST.toModify(hltInputLST, produceSeeds = True)

# Host LST input, built from the pixel seeds made of the pixel tracks and the legacy OT rechits. It replaces
# hltInputLST where the device input cannot run: under phase2CAVectorHits and under ngtScouting the pixel tracks come
# from the vector-hit CA, which does not produce the CA OT hits the device input reads, and whose OT hits are vector
# hits. The replacement is made in the initial-step sequence, after the serial clone of the device input is defined.
_hltInputLSTHost = cms.EDProducer('LSTInputProducer@alpaka',
    ptCut = cms.double(0.8),
    phase2OTRecHits = cms.InputTag('hltSiPhase2RecHits'),
    beamSpot = cms.InputTag('hltOnlineBeamSpot'),
    pixelSeeds = cms.VInputTag('hltInitialStepSeeds'),
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    )
)
