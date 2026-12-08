# Adds the LST hit-index checks (LSTHitIndexChecker), the upstream dump (LSTUpstreamDumper), the dump of the LST
# input (LSTInputDumper, keyword inputDumper) and/or the dump of its seed states (LSTSeedStateDumper, keyword
# seedStateDumper; only a branch with the seed-state product has it) to a process, on an EndPath appended to the
# schedule. The analyzers produce nothing, so no product or ProductID changes. Usable from
# cmsDriver, as a single line of --customise_commands (split here):
#   import os; exec(open(os.path.expandvars("$CMSSW_BASE/src/RecoTracker/LST/test/addLSTChecks.py")).read());
#   process = addLSTChecks(process, dumper=True, inputDumper=True, seedStateDumper=True)
# The track candidates of the LST producer (hltLST) and their seed states: keyword tcSeedStateDumper adds
# LSTTCSeedStateDumper (module lstTCSeedStateDumper) with both, the seed-state trees and checks and the TC rows;
# keyword tcRowsDumper alone adds the same module with the seed states off (empty tcSeedStates), the TC rows only, for
# a run with the seed-state fit off (hltLST.produceTCSeedStates = False, to be set before this call). The two use the
# same module label, so the TC rows of the two runs sit in the same directory. Both need a branch with the seed-state
# product.
# The checker also looks up the state's hit of every TC seed state in the converter's hit list when the LST producer
# of its lstOutput makes them (produceTCSeedStates true at the time of this call).
# cmsDriver runs that line with exec() inside a method, so names defined at the top level of this file are not
# visible inside the function: every import is made inside it.
# The checker takes its labels and settings from the LSTOutputConverter of the process: the scheduled
# hltInitialStepTrajectorySeedsLST if any, else a scheduled LSTOutputConverter, else any LSTOutputConverter.
# seedsLabel, if given, overrides the LST input whose pixel seeds the checker reads.
# The dumpers are meant for the CPU (serial) backend and write into the same TFileService file.
#
# The rechits of the fitted pixel tracks. On a branch whose LST input producer has the parameter produceSeeds, the
# producer always makes the pointer product of those rechits (lst::LSTPixelTrackHits, same label), and makes the
# pixel-track seeds only with produceSeeds true (trackingLST, ngtScouting; off in the default menu). Every tool then
# reads the pointer product, and the seeds too where they are made, in which case it checks that the two agree; where
# they are not made, the seed tags of the tools are left empty. The checker and the TC seed-state dumper read the
# pixel seeds through the references that the LST input producer emits with them (lst::LSTPixelSeedRefs, the product
# the converter reads), from the converter's lstInput; the dumpers of the input and of the pixel seed states read the
# seed collection itself. On a branch without produceSeeds (PR 297's), the seeds are always made and there is no
# pointer product: the tools read the seeds only, as before.
# The converter's seeds made from the stored states (its seedsFromStates, on in the default menu): keyword
# converterSeeds (default True) makes the checker replay the converter, candidate by candidate, with the shared seed
# function, compare every seed with it (hits, persistent state bit for bit, last hit = the state's hit) and dump one
# row per converter seed (tree <converter>_hostSeeds in the checker's directory); False skips the candidate-seed match
# for such a converter (counted). It has no effect on a converter in the makeSeed mode.
# Keyword forceInputSeeds (default False; the converter must make its seeds from the stored states) sets produceSeeds
# = True on the converter's LST input producer, so that its seeds are made next to the converter's, and makes the
# checker compare the converter's pLS seeds (instance pLSTSsLST) with them seed by seed, bit for bit (tree
# <converter>_pLSTSsLST_inputVsConverter): the in-job bit identity of the pLS seeds of the two paths. It changes the
# job (one more product), so it is for that check only.


def addLSTChecks(process, checker=True, dumper=False, fileName="lstChecks.root", seedsLabel=None,
                  inputDumper=False, seedStateDumper=False, tcSeedStateDumper=False, tcRowsDumper=False,
                  converterSeeds=True, forceInputSeeds=False):
    import os

    import FWCore.ParameterSet.Config as cms

    analyzers = []

    # the OutputConverter of the process: the checker and the TC seed-state dumper take their input and output
    # labels from it, so that clones of the LST modules (e.g. a serial-sync copy) are read consistently
    converterParameters = {}
    converterLabel = None
    if checker or tcSeedStateDumper or tcRowsDumper or forceInputSeeds:
        scheduled = set()
        if process.schedule is not None:
            sequences = list(process.schedule)
        else:
            sequences = list(process.paths_().values()) + list(process.endPaths_().values())
        for sequence in sequences:
            scheduled.update(sequence.moduleNames())

        converters = sorted(label for label, module in process.producers_().items()
                            if module.type_() == "LSTOutputConverter")
        preferred = "hltInitialStepTrajectorySeedsLST"
        if preferred in converters and preferred in scheduled:
            converterLabel = preferred
        elif any(label in scheduled for label in converters):
            converterLabel = next(label for label in converters if label in scheduled)
        elif preferred in converters:
            converterLabel = preferred
        elif converters:
            converterLabel = converters[0]
        if converterLabel is not None:
            converterParameters = getattr(process, converterLabel).parameters_()
    # the LST output (track candidates) and input of the converter; the module defaults if it sets none
    lstOutputTag = cms.InputTag("hltLST")
    lstInputTag = cms.InputTag("hltInputLST")
    if "lstOutput" in converterParameters:
        tag = converterParameters["lstOutput"]
        lstOutputTag = cms.InputTag(tag.getModuleLabel(), tag.getProductInstanceLabel(), tag.getProcessName())
    if "lstInput" in converterParameters:
        tag = converterParameters["lstInput"]
        lstInputTag = cms.InputTag(tag.getModuleLabel(), tag.getProductInstanceLabel(), tag.getProcessName())
    # the converter's mode: seeds from the stored states (its fillDescriptions default is the makeSeed mode)
    seedsFromStates = "seedsFromStates" in converterParameters and converterParameters["seedsFromStates"].value()

    def tagOf(name, default):
        """A converter InputTag parameter as a new InputTag, or the default."""
        if name not in converterParameters:
            return default
        tag = converterParameters[name]
        return cms.InputTag(tag.getModuleLabel(), tag.getProductInstanceLabel(), tag.getProcessName())

    def isLSTInputProducer(label):
        return hasattr(process, label) and getattr(process, label).type_().startswith("LSTInput")

    def hasPointerProduct(label):
        """The LST input producer label makes the pointer product of the pixel tracks' rechits (a branch whose
        producer has produceSeeds)."""
        return isLSTInputProducer(label) and "produceSeeds" in getattr(process, label).parameters_()

    def makesSeeds(label):
        """The module label makes trajectory seeds: an LST input producer with produceSeeds true or without that
        parameter (PR 297's, which always makes them); any other module is taken to make them."""
        if not isLSTInputProducer(label):
            return True
        parameters = getattr(process, label).parameters_()
        return "produceSeeds" not in parameters or parameters["produceSeeds"].value()

    # item 3 first: the LST input producer of the converter makes its seeds, so every tool below sees them
    if forceInputSeeds:
        if converterLabel is None or not seedsFromStates:
            raise ValueError("addLSTChecks: forceInputSeeds needs an LSTOutputConverter that makes its seeds from the "
                             "stored states (seedsFromStates); converter: %s" % converterLabel)
        if not checker:
            raise ValueError("addLSTChecks: forceInputSeeds compares the seeds in the checker; keep checker=True")
        if not converterSeeds:
            raise ValueError("addLSTChecks: forceInputSeeds needs the converter's seeds replayed in the checker; "
                             "keep converterSeeds=True (it is the check that reads the converter's seeds)")
        inputLabel = lstInputTag.getModuleLabel()
        if not hasPointerProduct(inputLabel):
            raise ValueError("addLSTChecks: forceInputSeeds: %s is not an LST input producer with produceSeeds" %
                             inputLabel)
        getattr(process, inputLabel).produceSeeds = cms.bool(True)

    # the pointer product of the pixel tracks' rechits and the seeds of an LST input producer, as the tools read them
    def pointerTag(label):
        return cms.InputTag(label) if hasPointerProduct(label) else cms.InputTag("")

    def seedsTag(label):
        return cms.InputTag(label) if makesSeeds(label) else cms.InputTag("")

    def seedRefsTag(tag):
        """The references to the pixel seeds (lst::LSTPixelSeedRefs) are emitted with the seeds under the tag of the
        LST input; empty when that producer makes no seeds."""
        if not makesSeeds(tag.getModuleLabel()):
            return cms.InputTag("")
        return cms.InputTag(tag.getModuleLabel(), tag.getProductInstanceLabel(), tag.getProcessName())

    if checker:
        process.lstHitIndexChecker = cms.EDAnalyzer("LSTHitIndexChecker")
        lstChecker = process.lstHitIndexChecker

        if converterLabel is not None:
            parameters = converterParameters
            lstChecker.convertedSeeds = cms.InputTag(converterLabel)
            for name in ("lstInput", "lstOutput"):
                if name in parameters:
                    setattr(lstChecker, name, parameters[name])
            # the converter's own defaults (LSTOutputConverter::fillDescriptions) for settings it does not set
            defaults = {"produceSeeds": cms.bool(True),
                        "includeNonpLSTSs": cms.bool(False),
                        "dropOTHitsPurePLS": cms.bool(False),
                        "maxITHitsToDropOTHitsPurePLS": cms.int32(3)}
            for name, default in defaults.items():
                setattr(lstChecker, name, parameters[name] if name in parameters else default)

        # the references to the pixel seeds of the converter's LST input only when that module makes them (an explicit
        # seedsLabel is kept as given); the pointer product of the LST input when it has one
        inputLabel = lstChecker.lstInput.getModuleLabel() if hasattr(lstChecker, "lstInput") else "hltInputLST"
        lstChecker.pixelSeedRefs = seedRefsTag(lstInputTag)
        if seedsLabel is not None:
            lstChecker.pixelSeedRefs = cms.InputTag(seedsLabel)
        if seedsFromStates and "pixelTrackHits" in converterParameters:
            lstChecker.pixelTrackHits = tagOf("pixelTrackHits", cms.InputTag(""))
        else:
            lstChecker.pixelTrackHits = pointerTag(inputLabel)

        # a device-built LST input stores the pixel rechit SoA row of a pixel hit, a host-built one its cluster index
        if hasattr(process, inputLabel):
            lstChecker.pixelIndexIsSoARow = cms.bool(
                getattr(process, inputLabel).type_().startswith("LSTInputDeviceProducer"))
        # the seed states of the track candidates, when the LST producer makes them (same label as its candidates)
        outputLabel = lstChecker.lstOutput.getModuleLabel() if hasattr(lstChecker, "lstOutput") else "hltLST"
        if hasattr(process, outputLabel):
            producer = getattr(process, outputLabel)
            if "produceTCSeedStates" in producer.parameters_() and producer.produceTCSeedStates.value():
                lstChecker.tcSeedStates = cms.InputTag(outputLabel)
        # the converter's seeds from the stored states: replayed with the converter's own inputs and propagator
        if seedsFromStates:
            lstChecker.seedsFromStates = cms.bool(True)
            lstChecker.checkSeedsFromStates = cms.bool(converterSeeds)
            if converterSeeds:
                lstChecker.tcSeedStates = tagOf("tcSeedStates", cms.InputTag(outputLabel))
                lstChecker.pixelSeedStates = tagOf("pixelSeedStates", cms.InputTag(inputLabel))
                if "propagator" in converterParameters:
                    lstChecker.propagator = converterParameters["propagator"]
        if forceInputSeeds:
            lstChecker.convertedPLSSeeds = cms.InputTag(converterLabel, "pLSTSsLST")
            if lstChecker.pixelSeedRefs.getModuleLabel() == "":
                lstChecker.pixelSeedRefs = cms.InputTag(lstInputTag.getModuleLabel())
        analyzers.append(lstChecker)

    if dumper:
        process.lstUpstreamDumper = cms.EDAnalyzer("LSTUpstreamDumper")
        analyzers.append(process.lstUpstreamDumper)

    # the input and seed-state dumpers read the module defaults (hltInputLST)
    if inputDumper:
        process.lstInputDumper = cms.EDAnalyzer("LSTInputDumper",
            seeds = seedsTag("hltInputLST"),
            pixelTrackHits = pointerTag("hltInputLST")
        )
        analyzers.append(process.lstInputDumper)

    if seedStateDumper:
        process.lstSeedStateDumper = cms.EDAnalyzer("LSTSeedStateDumper",
            seeds = seedsTag("hltInputLST"),
            pixelTrackHits = pointerTag("hltInputLST")
        )
        analyzers.append(process.lstSeedStateDumper)

    if tcSeedStateDumper or tcRowsDumper:
        # the same modules as the checker reads: the seed states and the track candidates are products of the LST
        # producer (label of the converter's lstOutput), the OT hits, the pixel seeds and the pixel tracks' rechits of
        # its lstInput (for a converter in the seedsFromStates mode, its own tcSeedStates and pixelTrackHits)
        inputLabel = lstInputTag.getModuleLabel()
        statesTag = cms.InputTag(lstOutputTag.getModuleLabel())
        pixelHitsTag = pointerTag(inputLabel)
        if seedsFromStates:
            statesTag = tagOf("tcSeedStates", statesTag)
            pixelHitsTag = tagOf("pixelTrackHits", pixelHitsTag)
        process.lstTCSeedStateDumper = cms.EDAnalyzer("LSTTCSeedStateDumper",
            tcSeedStates = statesTag if tcSeedStateDumper else cms.InputTag(""),
            trackCandidates = lstOutputTag,
            lstOTHits = lstInputTag,
            pixelSeedRefs = seedRefsTag(lstInputTag),
            pixelTrackHits = pixelHitsTag
        )
        analyzers.append(process.lstTCSeedStateDumper)

    if not analyzers:
        return process

    if not hasattr(process, "TFileService"):
        process.TFileService = cms.Service("TFileService",
            fileName = cms.string(os.path.expandvars(fileName))
        )

    modules = analyzers[0]
    for analyzer in analyzers[1:]:
        modules = modules + analyzer
    process.lstChecksEndPath = cms.EndPath(modules)
    if process.schedule is not None:
        process.schedule.append(process.lstChecksEndPath)
    return process
