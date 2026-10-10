#ifndef RecoTracker_LSTCore_interface_TrackCandidatesSoA_h
#define RecoTracker_LSTCore_interface_TrackCandidatesSoA_h

#include <alpaka/alpaka.hpp>
#include "DataFormats/Common/interface/StdArray.h"
#include "DataFormats/SoATemplate/interface/SoALayout.h"

#include "RecoTracker/LSTCore/interface/Common.h"

namespace lst {
  // Minimal data content needed for running tracking downstream
  GENERATE_SOA_LAYOUT(TrackCandidatesBaseSoALayout,
                      SOA_COLUMN(Params_TC::ArrayUxHits, hitIndices),
                      SOA_COLUMN(unsigned int, pixelSeedIndex),
                      SOA_COLUMN(LSTObjType, trackCandidateType),
                      SOA_SCALAR(unsigned int, nTrackCandidates))

  GENERATE_SOA_LAYOUT(TrackCandidatesExtendedSoALayout,
                      SOA_COLUMN(ArrayUx2, objectIndices),            // tracklet and  triplet indices
                      SOA_COLUMN(unsigned int, directObjectIndices),  // direct indices to each type containers
                      SOA_COLUMN(Params_TC::ArrayU8xLayers, logicalLayers),
                      SOA_COLUMN(Params_TC::ArrayU16xLayers, lowerModuleIndices),
#ifdef CUT_VALUE_DEBUG
                      SOA_COLUMN(FPX, centerX),
                      SOA_COLUMN(FPX, centerY),
                      SOA_COLUMN(FPX, radius),
#endif
                      SOA_SCALAR(unsigned int, nTrackCandidatespT3),
                      SOA_SCALAR(unsigned int, nTrackCandidatespT5),
                      SOA_SCALAR(unsigned int, nTrackCandidatespLS),
                      SOA_SCALAR(unsigned int, nTrackCandidatesT5),
                      SOA_SCALAR(unsigned int, nTrackCandidatesT4))

  GENERATE_SOA_LAYOUT(TrackCandidatesBLFFitSoALayout,
                      SOA_COLUMN(float, pt),
                      SOA_COLUMN(float, eta),
                      SOA_COLUMN(float, phi),
                      SOA_COLUMN(float, tip),
                      SOA_COLUMN(float, zip),
                      SOA_COLUMN(int8_t, charge),
                      SOA_COLUMN(float, chi2),
                      SOA_COLUMN(lst::ArrayFx6, covCircle),
                      SOA_COLUMN(lst::ArrayFx3, covLine),
                      // Number of hits the Broken Line Fit actually used. One of the instantiated
                      // hit counts (5, 6, 8, 10, 12, 14) for a fitted candidate, 0 for an unfit one.
                      SOA_COLUMN(uint8_t, nFit),
                      // Number of mini-doublets whose two sensors reported the same global (x, y)
                      // and whose outer hit was therefore dropped before the fit.
                      SOA_COLUMN(uint8_t, nDegen))

  // Broken Line Fit state at the outermost fitted node, for seeding (one row per track candidate).
  // An unfit row has nFit = 0 and a NaN kappa, so that a consumer testing only std::isfinite also
  // rejects it. Every other column of an unfit row is 0.
  GENERATE_SOA_LAYOUT(TrackCandidatesBLFSeedStateSoALayout,
                      // Corrected outermost fitted node: (x, y) is the point eB of the circle fit, z the
                      // fitted z_e of the line fit at the same node (cm).
                      SOA_COLUMN(float, x),
                      SOA_COLUMN(float, y),
                      SOA_COLUMN(float, z),
                      // Momentum azimuth phi_e at the outermost fitted node.
                      SOA_COLUMN(float, phi),
                      // cotan(theta) of the outermost line segment.
                      SOA_COLUMN(float, cotTheta),
                      // Signed curvature kappa = q * (1/R + u_n), in cm^-1. Stored instead of q/pT because the
                      // covariances below are expressed in kappa; the consumer applies the magnetic field.
                      SOA_COLUMN(float, kappa),
                      // Circle covariance upper triangle of (phi_e, x_T, kappa):
                      // (phi-phi, phi-xT, xT-xT, phi-k, xT-k, k-k), x_T being transverse to the momentum.
                      SOA_COLUMN(lst::ArrayFx6, covCircle),
                      // Line covariance upper triangle of (cotTheta, z_e): (cot-cot, cot-z, z-z).
                      SOA_COLUMN(lst::ArrayFx3, covLine),
                      SOA_COLUMN(int8_t, charge),
                      // 1 when no earlier node was more than 2 cm away transversely from the last hit and the
                      // first fitted node was used as the reference node, 0 otherwise.
                      SOA_COLUMN(uint8_t, refFallback),
                      // Number of hits the Broken Line Fit actually used, as in TrackCandidatesBLFFitSoALayout:
                      // one of the instantiated hit counts for a fitted candidate, 0 for an unfit one.
                      SOA_COLUMN(uint8_t, nFit))

  using TrackCandidatesBaseSoA = TrackCandidatesBaseSoALayout<>;
  using TrackCandidatesExtendedSoA = TrackCandidatesExtendedSoALayout<>;
  using TrackCandidatesBLFFitSoA = TrackCandidatesBLFFitSoALayout<>;
  using TrackCandidatesBLFSeedStateSoA = TrackCandidatesBLFSeedStateSoALayout<>;

  using TrackCandidatesBase = TrackCandidatesBaseSoA::View;
  using TrackCandidatesBaseConst = TrackCandidatesBaseSoA::ConstView;
  using TrackCandidatesExtended = TrackCandidatesExtendedSoA::View;
  using TrackCandidatesExtendedConst = TrackCandidatesExtendedSoA::ConstView;
  using TrackCandidatesBLFFit = TrackCandidatesBLFFitSoA::View;
  using TrackCandidatesBLFFitConst = TrackCandidatesBLFFitSoA::ConstView;
  using TrackCandidatesBLFSeedState = TrackCandidatesBLFSeedStateSoA::View;
  using TrackCandidatesBLFSeedStateConst = TrackCandidatesBLFSeedStateSoA::ConstView;
}  // namespace lst
#endif
