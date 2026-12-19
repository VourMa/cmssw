import FWCore.ParameterSet.Config as cms
from HeterogeneousCore.AlpakaCore.functions import makeSerialClone

from ..modules.hltInputLST_cfi import *
from ..modules.hltInitialStepMkFitSeeds_cfi import *
from ..modules.hltInitialStepSeeds_cfi import *
from ..modules.hltInitialStepTrackCandidates_cfi import *
from ..modules.hltInitialStepTrackCandidatesMkFit_cfi import *
from ..modules.hltInitialStepTracks_cfi import *
from ..modules.hltInitialStepTrajectorySeedsLST_cfi import *
from ..modules.hltInitialStepTrajectorySeedsLSTTracks_cfi import *
from ..modules.hltLST_cfi import *
from ..modules.hltPhase2OtRecHitsSoA_cfi import *
from ..sequences.HLTMkFitInputSequence_cfi import *
from .HLTInitialStepHPSelectionSequence_cfi import *

HLTInitialStepSequence = cms.Sequence(
     hltPhase2OtRecHitsSoA
    +hltInputLST
    +hltLST
    +hltInitialStepTrajectorySeedsLST
    +HLTMkFitInputSequence
    +hltInitialStepMkFitSeeds
    +hltInitialStepTrackCandidatesMkFit
    +hltInitialStepTrackCandidates
    +hltInitialStepTracks
    +HLTInitialStepHPSelectionSequence
)


# Empty sequence as a placeholder to be filled when alpakaValidationHLT is active
HLTInitialStepSequenceSerialSync = cms.Sequence()

# The serial clones read the OT rechits and the CA OT hits made on the serial backend
hltPhase2OtRecHitsSoASerialSync = makeSerialClone(hltPhase2OtRecHitsSoA)
hltInputLSTSerialSync = makeSerialClone(hltInputLST,
    pixelTracksSoA = "hltPhase2PixelTrackTorchHighPuritySelectorSerialSync",
    pixelTracks = "hltPhase2PixelTracksSerialSync",
    caOTHits = "hltPhase2OtCAHitsSoASerialSync",
    otRecHitsSoA = "hltPhase2OtRecHitsSoASerialSync"
)
hltLSTSerialSync = makeSerialClone(hltLST,
    lstInput = "hltInputLSTSerialSync",
    otRecHitsSoA = "hltPhase2OtRecHitsSoASerialSync"
)
hltInitialStepTrajectorySeedsLSTSerialSync = hltInitialStepTrajectorySeedsLST.clone(
    lstOutput = "hltLSTSerialSync",
    lstInput = "hltInputLSTSerialSync",
    pixelSeedStates = "hltInputLSTSerialSync",
    tcSeedStates = "hltLSTSerialSync",
    pixelTrackHits = "hltInputLSTSerialSync"
)
hltInitialStepTrajectorySeedsLSTTracksSerialSync = hltInitialStepTrajectorySeedsLSTTracks.clone(
    src = "hltInitialStepTrajectorySeedsLSTSerialSync"
)
# Sequence for CPU vs. GPU validation, to be kept in sync with nominal one:
# A copy of the nominal sequence, dropping modules not used
# and adding a module needed for CPU vs. GPU comparisons
from Configuration.ProcessModifiers.alpakaValidationHLT_cff import alpakaValidationHLT
alpakaValidationHLT.toReplaceWith(HLTInitialStepSequenceSerialSync, cms.Sequence(
     hltPhase2OtRecHitsSoASerialSync
    +hltInputLSTSerialSync
    +hltLSTSerialSync
    +hltInitialStepTrajectorySeedsLSTSerialSync
    +hltInitialStepTrajectorySeedsLSTTracksSerialSync
))

# A copy the nominal sequence, adding a module needed for CPU vs. GPU comparisons
_HLTHeterogeneousInitialStepSequence = HLTInitialStepSequence.copy()
_HLTHeterogeneousInitialStepSequence += hltInitialStepTrajectorySeedsLSTTracks
alpakaValidationHLT.toReplaceWith(HLTInitialStepSequence, _HLTHeterogeneousInitialStepSequence)


from Configuration.ProcessModifiers.hltPhase2LegacyTracking_cff import hltPhase2LegacyTracking
hltPhase2LegacyTracking.toReplaceWith(HLTInitialStepSequence, cms.Sequence(
    hltInitialStepSeeds
    +hltInitialStepTrackCandidates
    +hltInitialStepTracks
    +HLTInitialStepHPSelectionSequence
))


_HLTInitialStepSequenceLST = cms.Sequence(
    hltPhase2OtRecHitsSoA
    +hltInputLST
    +hltLST
    +hltInitialStepTrackCandidates
    +hltInitialStepTracks
    +HLTInitialStepHPSelectionSequence
)

from Configuration.ProcessModifiers.trackingLST_cff import trackingLST
trackingLST.toReplaceWith(HLTInitialStepSequence, _HLTInitialStepSequenceLST)


from ..modules.hltInitialStepTracksT4T5TCLST_cfi import *
_HLTInitialStepSequenceNGTScouting = cms.Sequence(
    hltPhase2OtRecHitsSoA
    +hltInputLST
    +hltLST
    +hltInitialStepTrackCandidates
    +hltInitialStepTracksT4T5TCLST
)

from Configuration.ProcessModifiers.ngtScouting_cff import ngtScouting
ngtScouting.toReplaceWith(HLTInitialStepSequence,_HLTInitialStepSequenceNGTScouting)


from ..modules.hltInitialStepTrackCandidatesMkFitFit_cfi import *
_HLTInitialStepSequenceMkFitFit = cms.Sequence(
    hltPhase2OtRecHitsSoA
    +hltInputLST
    +hltLST
    +hltInitialStepTrajectorySeedsLST
    +HLTMkFitInputSequence
    +hltInitialStepMkFitSeeds
    +hltInitialStepTrackCandidatesMkFit
    +hltInitialStepTrackCandidatesMkFitFit
    +hltInitialStepTracks
    +HLTInitialStepHPSelectionSequence
)

from Configuration.ProcessModifiers.trackingMkFitFit_cff import trackingMkFitFit
trackingMkFitFit.toReplaceWith(HLTInitialStepSequence, _HLTInitialStepSequenceMkFitFit)


# Under phase2CAVectorHits and under ngtScouting the pixel tracks come from the vector-hit CA, which does not produce
# the CA OT hits the device LST input reads, and whose OT hits are vector hits: LST takes its input from the host
# producer, which reads the pixel seeds made of the pixel tracks (hltInitialStepSeeds) and no OT rechit SoA. Nothing
# reads the device-only products of the LST input there: hltLST makes no seed states, and the converters build their
# seeds themselves (makeSeed) from the OT hit and pixel seed references, which the host producer also makes. The
# modules are replaced here, after the serial clones above have set the parameters of the device input, and the
# sequences are changed after every other modifier has chosen their content.
from Configuration.ProcessModifiers.phase2CAVectorHits_cff import phase2CAVectorHits
from ..modules.hltInputLST_cfi import _hltInputLSTHost
hltInitialStepSeedsSerialSync = hltInitialStepSeeds.clone(
    InputCollection = "hltPhase2PixelTracksSerialSync"
)
(phase2CAVectorHits | ngtScouting).toReplaceWith(hltInputLST, _hltInputLSTHost)
(phase2CAVectorHits | ngtScouting).toReplaceWith(hltInputLSTSerialSync, makeSerialClone(_hltInputLSTHost))
(phase2CAVectorHits | ngtScouting).toModify(HLTInitialStepSequence,
    lambda s: s.replace(hltPhase2OtRecHitsSoA, hltInitialStepSeeds))
(phase2CAVectorHits | ngtScouting).toModify(HLTInitialStepSequenceSerialSync,
    lambda s: s.replace(hltPhase2OtRecHitsSoASerialSync, hltInitialStepSeedsSerialSync))
