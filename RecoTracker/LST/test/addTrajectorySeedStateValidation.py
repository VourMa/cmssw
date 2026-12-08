# The DQM validation of the track state of trajectory seeds at their last hit against simulation truth
# (TrajectorySeedStateValidator), in the three steps of the HLT track validation: HLT (keep the seeds), DQM (run the
# validator next to the HLT MultiTrackValidator, with its associator, TrackingParticle selection and binning) and
# HARVEST (the widths and means of the residuals and pulls against pT and eta, and the rates, with the
# post-processing of the MultiTrackValidator). Each function is usable from cmsDriver as a single line of
# --customise_commands of its step, split here after each ";":
#   import os;
#   exec(open(os.path.expandvars('$CMSSW_BASE/src/RecoTracker/LST/test/addTrajectorySeedStateValidation.py')).read());
#   and then, in the HLT step:     process = keepSeedCollections(process, seeds=["<seed label>", ...])
#             in the DQM step:     process = addTrajectorySeedStateValidation(process, seeds=["<seed label>", ...])
#                                  (compareTo=["<other seed label>", ...] pairs each collection with another)
#             in the HARVEST step: process = addTrajectorySeedStateHarvesting(process)
#
# Why the DQM step: the validator reads the state of a seed on the surface of its module from the geometry by the
# state's DetId (never through the rechit's det(), which is not stored), and the association by hits uses the cluster
# references of the rechits, so the seeds read from the event file of the HLT step serve. The event file of the HLT
# step (FEVTDEBUGHLT) has the clusters, the digi-simlinks, the TrackingParticles and the tracker simhits; the seeds are
# not kept by default, so keepSeedCollections adds them.
#
# cmsDriver runs these lines with exec() inside a method, so names defined at the top level of this file are not
# visible inside the functions: every import is made inside them.


def keepSeedCollections(process, seeds):
    """HLT step: keep the seed collections (every instance of each module label) in the PoolOutputModules."""
    if isinstance(seeds, str):
        seeds = [seeds]
    pools = [(name, out) for name, out in process.outputModules_().items() if out.type_() == "PoolOutputModule"]
    if not pools:
        raise RuntimeError("keepSeedCollections: process %s has no PoolOutputModule to keep the seeds in"
                           % process.name_())
    commands = ["keep *_%s_*_*" % label for label in seeds]
    for name, out in pools:
        for command in commands:
            if command not in out.outputCommands.value():
                out.outputCommands.append(command)
        print("keepSeedCollections: %s: %s" % (name, "; ".join(commands)))
    return process


def addTrajectorySeedStateValidation(process, seeds, compareTo=(), validator="hltTrackValidator",
                                     label="trajectorySeedStateValidator", simHitParts=("PixelBarrel", "PixelEndcap"),
                                     **parameters):
    """DQM step: the validator of the seeds, configured from the HLT MultiTrackValidator of the process.

    seeds       the seed collections (labels or InputTags)
    compareTo   per seed collection, a second collection to pair it with by hit list ("" = none); empty: none
    validator   the HLT MultiTrackValidator whose associator, TrackingParticles, TrackingParticle selection for
                efficiency, directory and pT, eta and phi binning are copied
    simHitParts the tracker simhit collections of g4SimHits (Phase 2 writes all its tracker simhits under the pixel
                names; a Phase-1 sample adds "TIB", "TID", "TOB", "TEC")
    parameters  any other parameter of TrajectorySeedStateValidator (e.g. minSimHitMomentumFraction = 0.5, categories)
    """
    import FWCore.ParameterSet.Config as cms
    from SimGeneral.TrackingAnalysis.simHitTPAssociation_cfi import simHitTPAssocProducer

    if not hasattr(process, validator):
        raise RuntimeError("addTrajectorySeedStateValidation: process %s has no HLT track validator %s"
                           % (process.name_(), validator))
    mtv = getattr(process, validator)
    if mtv.type_() != "MultiTrackValidator":
        raise RuntimeError("addTrajectorySeedStateValidation: %s is a %s, not a MultiTrackValidator"
                           % (validator, mtv.type_()))
    if process.schedule_() is None:
        raise RuntimeError("addTrajectorySeedStateValidation: process %s has no schedule" % process.name_())
    if hasattr(process, label):
        raise RuntimeError("addTrajectorySeedStateValidation: process %s already has a module %s"
                           % (process.name_(), label))
    if isinstance(seeds, (str, cms.InputTag)):
        seeds = [seeds]
    if isinstance(compareTo, (str, cms.InputTag)):
        compareTo = [compareTo]

    trackingParticles = mtv.label_tp_fake
    simHitLabel = label + "SimHitTPAssoc"
    if not hasattr(process, simHitLabel):
        setattr(process, simHitLabel, simHitTPAssocProducer.clone(
            simHitSrc=cms.VInputTag(*[cms.InputTag("g4SimHits", "TrackerHits%s%sTof" % (part, tof))
                                      for part in simHitParts for tof in ("Low", "High")]),
            trackingParticleSrc=trackingParticles))

    # the TrackingParticle selection for efficiency of the validator (its tpSelector)
    tpSelection = cms.PSet(
        ptMin=mtv.ptMinTP, ptMax=mtv.ptMaxTP, minRapidity=mtv.minRapidityTP, maxRapidity=mtv.maxRapidityTP,
        tip=mtv.tipTP, lip=mtv.lipTP, minHit=mtv.minHitTP, signalOnly=mtv.signalOnlyTP, intimeOnly=mtv.intimeOnlyTP,
        chargedOnly=mtv.chargedOnlyTP, stableOnly=mtv.stableOnlyTP, pdgId=mtv.pdgIdTP,
        invertRapidityCut=mtv.invertRapidityCutTP, minPhi=mtv.minPhi, maxPhi=mtv.maxPhi)
    block = mtv.histoProducerAlgoBlock
    module = cms.EDProducer("TrajectorySeedStateValidator",
        seeds=cms.VInputTag(*seeds),
        compareTo=cms.VInputTag(*compareTo),
        trackingParticles=trackingParticles,
        associator=cms.InputTag(mtv.associators[0].value() if hasattr(mtv.associators[0], "value")
                                else str(mtv.associators[0])),
        simHitAssociation=cms.InputTag(simHitLabel),
        tpSelection=tpSelection,
        dirName=mtv.dirName,
        minPt=block.minPt, maxPt=block.maxPt, nintPt=block.nintPt,
        useLogPt=cms.bool(block.useLogPt.value()),
        minEta=block.minEta, maxEta=block.maxEta, nintEta=block.nintEta,
        minPhi=block.minPhi, maxPhi=block.maxPhi, nintPhi=block.nintPhi)
    for name, value in parameters.items():
        setattr(module, name, value)
    setattr(process, label, module)

    # the Task of the HLT validation (the cluster to TrackingParticle map and the associator) and the simhit list
    tasks = [cms.Task(getattr(process, simHitLabel))]
    if hasattr(process, "hltMultiTrackValidationTask"):
        tasks.append(process.hltMultiTrackValidationTask)
    stepName = label + "_step"
    setattr(process, stepName, cms.EndPath(module, *tasks))
    names = [path.label_() for path in process.schedule]
    before = "DQMoutput_step" if "DQMoutput_step" in names else None
    process.schedule.insert(names.index(before) if before else len(names), getattr(process, stepName))
    print("addTrajectorySeedStateValidation: process %s; %s on %s%s, associator %s, TrackingParticles %s, folder %s"
          % (process.name_(), label, [s for s in module.seeds.value()],
             " vs %s" % [s for s in module.compareTo.value()] if len(module.compareTo) else "",
             module.associator.value(), module.trackingParticles.value(), module.dirName.value()))
    return process


def addTrajectorySeedStateHarvesting(process, dirName="HLT/Tracking/ValidationWRTtp/",
                                     label="postProcessorTrajectorySeedState"):
    """HARVEST step: the widths and means of the residuals and pulls against eta and pT (fitSlicesY, as the
    MultiTrackValidator's post-processing), and the rates, in every folder of the validator under dirName. The
    MultiTrackValidator's own post-processing makes the fake, duplicate and pileup rates there too when dirName is
    in its subDirs; they are made here as well so that this does not depend on it."""
    import FWCore.ParameterSet.Config as cms
    from DQMServices.Core.DQMEDHarvester import DQMEDHarvester

    parameters = [("qoverp", "q/p"), ("dxdz", "dx/dz"), ("dydz", "dy/dz"), ("x", "x"), ("y", "y")]
    resolution = []
    for name, title in parameters:
        resolution += [
            "%sres_vs_eta '#sigma(%s) vs #eta' %sres_vs_eta" % (name, title, name),
            "%sres_vs_pt '#sigma(%s) vs p_{T}' %sres_vs_pt" % (name, title, name),
            "h_%spulleta '%s pull vs #eta' %spull_vs_eta" % (name, title, name),
            "h_%spullpt '%s pull vs p_{T}' %spull_vs_pt" % (name, title, name),
        ]
    # the rates of the MultiTrackValidator's post-processing (Validation/RecoTrack/python/PostProcessorTracker_cfi.py)
    # and those of the seed states
    efficiency = [
        "fakerate 'Fake rate vs #eta' num_assoc(recoToSim)_eta num_reco_eta fake",
        "fakeratePt 'Fake rate vs p_{T}' num_assoc(recoToSim)_pT num_reco_pT fake",
        "fakerate_vs_phi 'Fake rate vs phi' num_assoc(recoToSim)_phi num_reco_phi fake",
        "duplicatesRate 'Duplicates Rate vs #eta' num_duplicate_eta num_reco_eta",
        "duplicatesRate_Pt 'Duplicates Rate vs p_{T}' num_duplicate_pT num_reco_pT",
        "duplicatesRate_phi 'Duplicates Rate vs #phi' num_duplicate_phi num_reco_phi",
        "pileuprate 'Pileup Rate vs #eta' num_pileup_eta num_reco_eta",
        "pileuprate_Pt 'Pileup rate vs p_{T}' num_pileup_pT num_reco_pT",
        "pileuprate_phi 'Pileup rate vs #phi' num_pileup_phi num_reco_phi",
        "truthrate 'Fraction compared with truth vs #eta' num_truth_eta num_reco_eta",
        "truthratePt 'Fraction compared with truth vs p_{T}' num_truth_pT num_reco_pT",
        "pairedrate 'Fraction paired vs #eta' num_paired_eta num_reco_eta",
        "pairedratePt 'Fraction paired vs p_{T}' num_paired_pT num_reco_pT",
    ]
    harvester = DQMEDHarvester("DQMGenericClient",
        subDirs=cms.untracked.vstring(dirName.rstrip("/") + "/*StateAtLastHit*"),
        efficiency=cms.vstring(*efficiency),
        resolution=cms.vstring(*resolution),
        noFlowDists=cms.untracked.vstring(),
        outputFileName=cms.untracked.string(""),
        verbose=cms.untracked.uint32(0))
    setattr(process, label, harvester)
    stepName = label + "_step"
    setattr(process, stepName, cms.Path(harvester))
    if process.schedule_() is not None:
        names = [path.label_() for path in process.schedule]
        before = "dqmsave_step" if "dqmsave_step" in names else None
        process.schedule.insert(names.index(before) if before else len(names), getattr(process, stepName))
    print("addTrajectorySeedStateHarvesting: process %s; %s on %s"
          % (process.name_(), label, harvester.subDirs.value()))
    return process
