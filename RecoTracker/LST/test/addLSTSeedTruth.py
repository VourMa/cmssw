# Adds the check of the track state of the seeds at their last hit against simulation truth (LSTSeedStateTruth) to a
# process, with the producers of the truth association, on an EndPath appended to the schedule. The analyzer produces
# nothing, so no product or ProductID changes; the producers of the association run only because the analyzer consumes
# them (they are in a Task). Usable from cmsDriver, as a single line of --customise_commands (split here):
#   import os; exec(open(os.path.expandvars("$CMSSW_BASE/src/RecoTracker/LST/test/addLSTSeedTruth.py")).read());
#   process = addLSTSeedTruth(process, seeds="hltInitialStepTrajectorySeedsLST", fileName="lstSeedTruth.root")
# seeds is one seed collection label (or a list of labels or InputTags); each gets its own tree in the file. The
# TrackingParticles are those of the input (mix:MergedTrackTruth), its simhits those of g4SimHits.
# The truth association is configured as the Phase-2 HLT track validation does (Validation/RecoTrack associators_cff:
# the clusters of the HLT process, hltSiPixelClusters and hltSiPhase2Clusters, mapped to TrackingParticles by
# tpClusterProducer, and the quick track associator by hits, three-hit tracks not special, with the same thresholds);
# the modules are cloned here with their parameters set explicitly rather than imported from Validation/RecoTrack, so
# that the result does not depend on the era modifiers having been applied when that module is first imported.
# cmsDriver runs that line with exec() inside a method, so names defined at the top level of this file are not
# visible inside the function: every import is made inside it.


def addLSTSeedTruth(process, seeds="hltInitialStepTrajectorySeedsLST", fileName="lstSeedTruth.root",
                    trackingParticles="mix:MergedTrackTruth", pixelClusters="hltSiPixelClusters",
                    otClusters="hltSiPhase2Clusters", plsInstance="pLSTSsLST", prefix="lstSeedTruth",
                    simHitParts=("PixelBarrel", "PixelEndcap")):
    import os

    import FWCore.ParameterSet.Config as cms
    from SimTracker.TrackAssociatorProducers.quickTrackAssociatorByHits_cfi import quickTrackAssociatorByHits
    from SimTracker.TrackerHitAssociation.tpClusterProducer_cfi import tpClusterProducer

    if isinstance(seeds, (str, cms.InputTag)):
        seeds = [seeds]
    seedTags = [cms.InputTag(s) if isinstance(s, str) else s for s in seeds]

    # TrackingParticle to cluster map: pixel and Phase-2 outer-tracker clusters of this process; the digi-simlinks as in
    # the input (the same as the Phase-2 era's)
    tpClusters = tpClusterProducer.clone(
        trackingParticleSrc = trackingParticles,
        pixelClusterSrc = pixelClusters,
        phase2OTClusterSrc = otClusters,
        stripClusterSrc = "hltSiStripRawToClustersFacility",
        pixelSimLinkSrc = cms.InputTag("simSiPixelDigis", "Pixel"),
        phase2OTSimLinkSrc = cms.InputTag("simSiPixelDigis", "Tracker")
    )
    associator = quickTrackAssociatorByHits.clone(
        cluster2TPSrc = cms.InputTag(prefix + "TPClusters"),
        ThreeHitTracksAreSpecial = False,
        UseGrouped = cms.bool(False),
        UseSplitting = cms.bool(False)
    )

    # TrackingParticle to simhit pairs: the tracker simhits of the input. Phase 2 writes them all under the pixel
    # collections (TIB, TID, TOB and TEC are not in the events: asking for a product that is not there is an error);
    # a sample that has others lists them in simHitParts
    simHitSources = [cms.InputTag("g4SimHits", "TrackerHits%s%sTof" % (part, tof))
                     for part in simHitParts for tof in ("Low", "High")]
    from SimGeneral.TrackingAnalysis.simHitTPAssociation_cfi import simHitTPAssocProducer
    simHits = simHitTPAssocProducer.clone(
        simHitSrc = cms.VInputTag(*simHitSources),
        trackingParticleSrc = trackingParticles
    )

    setattr(process, prefix + "TPClusters", tpClusters)
    setattr(process, prefix + "Associator", associator)
    setattr(process, prefix + "SimHits", simHits)
    task = cms.Task(tpClusters, associator, simHits)
    setattr(process, prefix + "Task", task)

    analyzer = cms.EDAnalyzer("LSTSeedStateTruth",
        seeds = cms.VInputTag(*seedTags),
        plsInstance = cms.string(plsInstance),
        trackingParticles = cms.InputTag(trackingParticles),
        associator = cms.InputTag(prefix + "Associator"),
        simHitAssociation = cms.InputTag(prefix + "SimHits")
    )
    setattr(process, prefix + "Analyzer", analyzer)

    if not hasattr(process, "TFileService"):
        process.TFileService = cms.Service("TFileService",
            fileName = cms.string(os.path.expandvars(fileName))
        )

    endPath = cms.EndPath(analyzer, task)
    setattr(process, prefix + "EndPath", endPath)
    if process.schedule is not None:
        process.schedule.append(endPath)
    return process
