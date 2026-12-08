"""Plot groups of the validation of the track state of trajectory seeds at their last hit (TrajectorySeedStateValidator)
for the HLT page of makeTrackValidationPlots.py.

The validator writes one folder per seed collection and category, <collection>_<associator> under
HLT/Tracking/ValidationWRTtp/, which the HLT plot folder of Validation/RecoTrack/python/plotting/trackingPlots.py takes
as one collection each: one column of plots_hlt.html. Its histograms that have a row in the MultiTrackValidator's pages
carry the MultiTrackValidator's names (num_reco_*, num_assoc(recoToSim)_*, num_duplicate_*, num_pileup_*, and so the
rows of fake, duplicate and pileup rates). The groups below are the rows of the state-at-last-hit quantities; their
pulls are not named as the MultiTrackValidator's (pullQoverp, ...), which are at the point of closest approach to the
beam line, so that neither row shows the other's quantity. appendSeedStatePlots() adds the groups to the HLT
plotters at run time; the block between the markers uses only names that trackingPlots.py defines, so it can be pasted
there unchanged, with the groups then added to the TrackingPlotFolder of plotterHLT and plotterHLTExt.
"""
from Validation.RecoTrack.plotting.plotting import Plot, PlotGroup
from Validation.RecoTrack.plotting.trackingPlots import _maxFake, _minMaxResol

# --- definitions for trackingPlots.py: begin ---
_seedStateParameters = [
    # histogram name, title, unit of the residual
    ("qoverp", "q/p", " (1/GeV)"),
    ("dxdz", "dx/dz", ""),
    ("dydz", "dy/dz", ""),
    ("x", "x", " (cm)"),
    ("y", "y", " (cm)"),
]
_seedStateEtaCommon = dict(title="", xtitle="TP #eta")
_seedStatePtCommon = dict(title="", xtitle="TP p_{T} (GeV)", xlog=True, xmin=0.1, xmax=1000)
_seedStateDistCommon = {"stat": True, "normalizeToUnitArea": True, "drawStyle": "hist", "drawCommand": "",
                        "ylog": True, "ymin": 5e-5, "ymax": [0.01, 0.05, 0.1, 0.2, 0.5, 0.8, 1.025],
                        "ratioUncertainty": False}
_seedStateCounts = PlotGroup("seedStateCounts", [
    Plot("seedStateCounts", title="", ytitle="seeds", drawStyle="hist", xbinlabelsize=10, xbinlabeloption="d",
         ylog=True, ymin=0.5),
    Plot("simHitSelection", title="", ytitle="seeds with a simhit", drawStyle="hist", xbinlabelsize=12, ylog=True,
         ymin=0.5),
    Plot("truthratePt", xtitle="seed state p_{T} (GeV)", ytitle="fraction compared with truth vs p_{T}", xlog=True,
         ymax=_maxFake),
    Plot("truthrate", xtitle="seed state #eta", ytitle="fraction compared with truth vs #eta", title="",
         ymax=_maxFake),
])
_seedStateResiduals = PlotGroup("seedStateResiduals", [
    Plot("%sres" % name, title="", xtitle="%s residual at the last hit (state - simhit)%s" % (title, unit),
         **_seedStateDistCommon)
    for name, title, unit in _seedStateParameters
])
_seedStatePulls = PlotGroup("seedStatePulls", [
    Plot("%spull" % name, title="", xtitle="pull of %s at the last hit" % title, xmin=-10, xmax=10, fit=True,
         **_seedStateDistCommon)
    for name, title, unit in _seedStateParameters
])
_seedStateResolutionsEta = PlotGroup("seedStateResolutionsEta", [
    Plot("%sres_vs_eta_Sigma" % name, ytitle="#sigma(#delta %s)%s" % (title, unit), ylog=True, ymin=_minMaxResol,
         ymax=_minMaxResol, **_seedStateEtaCommon)
    for name, title, unit in _seedStateParameters
])
_seedStateResolutionsPt = PlotGroup("seedStateResolutionsPt", [
    Plot("%sres_vs_pt_Sigma" % name, ytitle="#sigma(#delta %s)%s" % (title, unit), ylog=True, ymin=_minMaxResol,
         ymax=_minMaxResol, **_seedStatePtCommon)
    for name, title, unit in _seedStateParameters
])
_seedStatePullWidthsEta = PlotGroup("seedStatePullWidthsEta", [
    Plot("h_%spulleta_Sigma" % name, ytitle="#sigma(pull of %s)" % title, ymin=0, ymax=[1.5, 2, 3, 5],
         **_seedStateEtaCommon)
    for name, title, unit in _seedStateParameters
])
_seedStatePullWidthsPt = PlotGroup("seedStatePullWidthsPt", [
    Plot("h_%spullpt_Sigma" % name, ytitle="#sigma(pull of %s)" % title, ymin=0, ymax=[1.5, 2, 3, 5],
         **_seedStatePtCommon)
    for name, title, unit in _seedStateParameters
])
_seedStatePullMeansEta = PlotGroup("seedStatePullMeansEta", [
    Plot("h_%spulleta_Mean" % name, ytitle="< pull of %s >" % title, ymin=[-1, -2], ymax=[1, 2],
         **_seedStateEtaCommon)
    for name, title, unit in _seedStateParameters
])
_seedStatePullMeansPt = PlotGroup("seedStatePullMeansPt", [
    Plot("h_%spullpt_Mean" % name, ytitle="< pull of %s >" % title, ymin=[-1, -2], ymax=[1, 2],
         **_seedStatePtCommon)
    for name, title, unit in _seedStateParameters
])
_seedStatePlots = [
    _seedStateCounts,
    _seedStateResiduals,
    _seedStatePulls,
    _seedStateResolutionsEta,
    _seedStateResolutionsPt,
    _seedStatePullWidthsEta,
    _seedStatePullWidthsPt,
    _seedStatePullMeansEta,
    _seedStatePullMeansPt,
]
# the extended set: the means of the residuals, and the comparison with a second seed collection (if configured)
_seedStateResidualMeansEta = PlotGroup("seedStateResidualMeansEta", [
    Plot("%sres_vs_eta_Mean" % name, ytitle="< #delta %s >%s" % (title, unit), **_seedStateEtaCommon)
    for name, title, unit in _seedStateParameters
])
_seedStateResidualMeansPt = PlotGroup("seedStateResidualMeansPt", [
    Plot("%sres_vs_pt_Mean" % name, ytitle="< #delta %s >%s" % (title, unit), **_seedStatePtCommon)
    for name, title, unit in _seedStateParameters
])
_seedStatePairing = PlotGroup("seedStatePairing", [
    Plot("seedStatePairCounts", title="", ytitle="seeds", drawStyle="hist", xbinlabelsize=10, xbinlabeloption="d"),
    Plot("pairedratePt", xtitle="seed state p_{T} (GeV)", ytitle="fraction paired vs p_{T}", xlog=True,
         ymax=_maxFake),
    Plot("pairedrate", xtitle="seed state #eta", ytitle="fraction paired vs #eta", title="", ymax=_maxFake),
])
_seedStatePairDifferences = PlotGroup("seedStatePairDifferences", [
    Plot("%sdiff" % name, title="", xtitle="#Delta %s (this - other)%s" % (title, unit), **_seedStateDistCommon)
    for name, title, unit in _seedStateParameters
])
_seedStatePairStates = PlotGroup("seedStatePairStates", [
    Plot("%s_vs_other" % name, title="", xtitle="%s (other)" % title, ytitle="%s (this)" % title, drawStyle="COLZ",
         ymin=None, ymax=None)
    for name, title, unit in _seedStateParameters
], legend=False)
_seedStatePairResiduals = PlotGroup("seedStatePairResiduals", [
    Plot("%sres_vs_other" % name, title="", xtitle="%s residual (other)" % title,
         ytitle="%s residual (this)" % title, drawStyle="COLZ", ymin=None, ymax=None)
    for name, title, unit in _seedStateParameters
], legend=False)
_seedStatePairPulls = PlotGroup("seedStatePairPulls", [
    Plot("%spull_vs_other" % name, title="", xtitle="%s pull (other)" % title, ytitle="%s pull (this)" % title,
         drawStyle="COLZ", ymin=None, ymax=None)
    for name, title, unit in _seedStateParameters
], legend=False)
_seedStateExtendedPlots = [
    _seedStateResidualMeansEta,
    _seedStateResidualMeansPt,
    _seedStatePairing,
    _seedStatePairDifferences,
    _seedStatePairStates,
    _seedStatePairResiduals,
    _seedStatePairPulls,
]
# --- definitions for trackingPlots.py: end ---


def appendSeedStatePlots(trackingPlots):
    """Adds the groups to the HLT plot folders of a loaded trackingPlots module (plotterHLT: the main set,
    plotterHLTExt: the extended set), once."""
    for plotter, groups in [(trackingPlots.plotterHLT, _seedStatePlots),
                            (trackingPlots.plotterHLTExt, _seedStateExtendedPlots)]:
        folder = plotter.getPlotFolder("hlt")
        # the folder also holds tables, which have no name
        present = {group.getName() for group in folder.getPlotGroups() if hasattr(group, "getName")}
        for group in groups:
            if group.getName() not in present:
                folder.append(group)


# the entry point for a plotting wrapper that loads plot modules before running makeTrackValidationPlots.py
appendPlots = appendSeedStatePlots
