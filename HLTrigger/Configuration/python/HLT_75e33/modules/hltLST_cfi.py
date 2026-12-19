import FWCore.ParameterSet.Config as cms

hltLST = cms.EDProducer('LSTProducer@alpaka',
    lstInput = cms.InputTag('hltInputLST'),
    verbose = cms.bool(False),
    ptCut = cms.double(0.8),
    nopLSDupClean = cms.bool(True),
    tcpLSTriplets = cms.bool(True),
    produceTCSeedStates = cms.bool(True),
    otRecHitsSoA = cms.InputTag('hltPhase2OtRecHitsSoA'),
    otModuleParams = cms.ESInputTag('', 'HLT'),
    useFitCorrections = cms.bool(False),
    fitAllSizesInOneLaunch = cms.bool(False),
    mightGet = cms.optional.untracked.vstring,
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    )
)


from Configuration.ProcessModifiers.trackingLST_cff import trackingLST
trackingLST.toModify(hltLST, nopLSDupClean = False,
                             tcpLSTriplets = False)

# Under these menus the converters build their seeds themselves (makeSeed), so nothing reads the seed states: with
# trackingLST the track-candidate converter does, and under phase2CAVectorHits and ngtScouting the LST input is the
# host one, which does not fill what the seed-state fit reads.
from Configuration.ProcessModifiers.ngtScouting_cff import ngtScouting
from Configuration.ProcessModifiers.phase2CAVectorHits_cff import phase2CAVectorHits
(trackingLST | ngtScouting | phase2CAVectorHits).toModify(hltLST, produceTCSeedStates = False)
