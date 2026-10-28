#ifndef RecoTracker_LST_interface_PixelSegmentClosestApproachFromPixelTrack_h
#define RecoTracker_LST_interface_PixelSegmentClosestApproachFromPixelTrack_h

#include <cmath>
#include <cstdint>

#include <alpaka/alpaka.hpp>

#include "RecoTracker/LST/interface/PixelSegmentClosestApproachResult.h"
#include "RecoTracker/LSTCore/interface/PixelSegmentParameters.h"

namespace lst {

  // The pLS quantities at the closest approach to the beam spot of pixel track `track`, from its state in the
  // pixel-track SoA (a reco::TrackSoAConstView, DataFormats/TrackSoA/interface/TracksSoA.h), without propagation.
  // The pixel-track fit takes its hits relative to the beam-spot point and stores its state at the transverse closest
  // approach to it: state = (phi, tip, q/pT, cot(theta), zip), q/pT the circle curvature times 1 / B
  // (reco::copyFromCircle); covariance the upper triangle row by row, element 9 = var(q/pT), 10 = cov(q/pT,
  // cot(theta)) (set to 0 by copyFromCircle), 12 = var(cot(theta)). PixelTrackProducerFromSoAAlpaka makes the
  // reco::Track from it with charge the sign of q/pT, momentum pT (cos phi, sin phi, cot(theta)) and position
  // (x0 + tip sin(phi), y0 - tip cos(phi), z0 + zip). Hence:
  //  - the momentum pT (cos phi, sin phi, cot(theta)) with pT = 1 / |q/pT|;
  //  - dxy = -tip and dz = zip, the impact parameters of pixelSegmentImpactParameters relative to the beam-spot point
  //    (x0, y0, z0); the tilt of the beam line is ignored, as in the pixel-track fit;
  //  - ptErr and etaErr from pixelSegmentMomentumErrors with the perigee errors of the transverse curvature
  //    rho = -B q/pT and theta: var(rho) = B^2 var(q/pT), cov(rho, theta) = B sin^2(theta) cov(q/pT, cot(theta)),
  //    var(theta) = sin^4(theta) var(cot(theta)), where bField is B in GeV/cm, 1 / inverseBzAtOriginInGeV().
  // The charge of the result is `charge`, the charge of the pLS seed state, so that the pLS and its seed agree; the
  // sign of q/pT enters only the errors. Only the five state elements and the three covariance elements above are
  // read. Status: kNonFinite for q/pT = 0 or a non-finite output (from a non-finite input); kNotConverged for
  // charge = 0, which is not a helix. On a failure the outputs are zero, as for lst::closestApproach.
  template <typename TrackView>
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE PixelSegmentClosestApproach
  closestApproachFromPixelTrack(TrackView const& tracks, int32_t track, float bField, int8_t charge) {
    PixelSegmentClosestApproach result{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0, PixelSegmentClosestApproach::kValid};
    const float phi = tracks[track].state()(0);
    const float tip = tracks[track].state()(1);
    const float qOverPt = tracks[track].state()(2);
    const float cotTheta = tracks[track].state()(3);
    const float zip = tracks[track].state()(4);
    const float varQOverPt = tracks[track].covariance()(9);
    const float covQOverPtCot = tracks[track].covariance()(10);
    const float varCot = tracks[track].covariance()(12);
    if (qOverPt == 0.f) {
      result.status = PixelSegmentClosestApproach::kNonFinite;
      return result;
    }

    const float pt = 1.f / std::abs(qOverPt);
    const float px = pt * std::cos(phi), py = pt * std::sin(phi), pz = pt * cotTheta;
    const float dxy = -tip, dz = zip;
    const double sinTheta2 = 1. / (1. + double(cotTheta) * cotTheta);
    const double b = bField;
    float ptErr = 0.f, etaErr = 0.f;
    pixelSegmentMomentumErrors(pt,
                               std::sqrt(double(pt) * pt + double(pz) * pz),
                               pz,
                               qOverPt > 0.f ? 1. : -1.,
                               b * b * varQOverPt,
                               b * sinTheta2 * covQOverPtCot,
                               sinTheta2 * sinTheta2 * varCot,
                               ptErr,
                               etaErr);

    if (!(std::isfinite(px) && std::isfinite(py) && std::isfinite(pz) && std::isfinite(dxy) && std::isfinite(dz) &&
          std::isfinite(ptErr) && std::isfinite(etaErr))) {
      result.status = PixelSegmentClosestApproach::kNonFinite;
      return result;
    }
    if (charge == 0) {
      result.status = PixelSegmentClosestApproach::kNotConverged;
      return result;
    }
    result.px = px;
    result.py = py;
    result.pz = pz;
    result.dxy = dxy;
    result.dz = dz;
    result.ptErr = ptErr;
    result.etaErr = etaErr;
    result.charge = charge;
    return result;
  }

}  // namespace lst

#endif  // RecoTracker_LST_interface_PixelSegmentClosestApproachFromPixelTrack_h
