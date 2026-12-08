// Compares lst::closestApproachFromPixelTrack with the reco::Track that PixelTrackProducerFromSoAAlpaka makes from the
// same row of the pixel-track SoA, for a beam spot away from the origin. The reco::Track is made with the release's
// own code, in the order of PixelTrackProducerFromSoAAlpaka::produce (RecoTracker/PixelTrackFitting/plugins): the row
// to a dense state and covariance (reco::copyToDense), riemannFit::transformToPerigeePlane, the local parameters on the
// plane through the beam spot with the rotation (sin(phi), -cos(phi), 0, 0, 0, -1, cos(phi), sin(phi), 0)
// (Plane), GlobalTrajectoryParameters for the global position, momentum and charge, and the curvilinear
// covariance of JacobianLocalToCurvilinear. Compared: the momentum vector, the transverse and longitudinal impact
// parameters relative to the beam-spot point (reco::TrackBase::dxy and dz of a point) and the charge. The charge input
// of the function is, in this test, the sign of q/pT (the charge of the state that the track is made from), not that
// of a Broken Line Fit state. ptErr and etaErr are not compared: the track's covariance goes through the curvilinear
// Jacobian, and the function takes the perigee errors of the transverse curvature and theta directly.
//
// Tolerances, from the float roundings of the two sides, for the same float row read by both (u = 2^-24, the unit
// roundoff of float; GlobalPoint, GlobalVector, Plane, LocalTrajectoryParameters and their products are float, the
// reco::Track and the reference's other arithmetic double):
// - the track's momentum: local q/p = sin(theta) q/pT and dy/dz = -cot(theta) are rounded to float (1 u each),
//   p_z local = 1 / (|q/p| sqrt(1 + dy/dz^2)) takes at most 5 more roundings, p_y local = p_z dy/dz one more, and the
//   global components one product with the float sin(phi) or cos(phi) (2 more): at most 9 u of pT for the transverse
//   components and 8 u of |p_z| for the longitudinal one; the function's own is at most 4 u of pT and 2 u of |p_z|
//   (the tolerances of its device test): the difference is asserted at 16 u of pT and of |p_z|, relative to the
//   track's values;
// - dxy and dz: the function returns -tip and zip, exact. The track's dxy is (-(x - x0) p_y + (y - y0) p_x) / pT with
//   x = x0 + tip sin(phi) and y = y0 - tip cos(phi) rounded to float (u (|x0| + |tip|) in x and the same in y, and
//   u |tip| in each product) and the momentum components with relative roundings that cancel to 1 u in the direction:
//   at most 4 u (|tip| + |x0| + |y0|); asserted at 8 u of that sum. Its dz is z - z0 with z = z0 + zip rounded to
//   float (u (|z0| + |zip|)) minus ((x - x0) p_x + (y - y0) p_y) p_z / pT^2, whose first factor is a cancellation of
//   the roundings above: at most |cot(theta)| 4 u (|tip| + |x0| + |y0|); asserted at
//   8 u (|zip| + |z0| + (1 + |cot(theta)|) (|tip| + |x0| + |y0|)).
// The same comparison made with the opposite sign of tip and of zip must fail for the rows where that value is beyond
// its tolerance (a check that the comparison can fail); the charge of the track, which comes from the sign of the
// transformed q/p, is compared with the sign of q/pT.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

#include "DataFormats/GeometrySurface/interface/Plane.h"
#include "DataFormats/GeometryVector/interface/GlobalPoint.h"
#include "DataFormats/Math/interface/AlgebraicROOTObjects.h"
#include "DataFormats/Portable/interface/PortableHostCollection.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/TrackSoA/interface/TracksSoA.h"
#include "DataFormats/TrajectoryState/interface/LocalTrajectoryParameters.h"
#include "HeterogeneousCore/AlpakaInterface/interface/host.h"
#include "MagneticField/UniformEngine/interface/UniformMagneticField.h"
#include "RecoTracker/LST/interface/PixelSegmentClosestApproachFromPixelTrack.h"
#include "RecoTracker/PixelTrackFitting/interface/FitUtils.h"
#include "TrackingTools/AnalyticalJacobians/interface/JacobianLocalToCurvilinear.h"
#include "TrackingTools/TrajectoryParametrization/interface/CurvilinearTrajectoryError.h"
#include "TrackingTools/TrajectoryParametrization/interface/GlobalTrajectoryParameters.h"

namespace {

  // the unit roundoff of float
  constexpr double kRoundoff = 0x1p-24;
  constexpr double kMomentumTolerance = 16. * kRoundoff;
  constexpr double kPositionCoefficient = 8. * kRoundoff;

  // the rows of the SoA, and the beam spot of each
  struct Row {
    float state[5];  // phi, tip, q/pT, cot(theta), zip
    float beamSpot[3];
  };

  // random rows: pT log-uniform in 0.5-100 GeV, |eta| < 4, both signs of q/pT, |tip| < 2 cm, |zip| < 20 cm; the beam
  // spot in |x0|, |y0| < 1.5 cm and |z0| < 10 cm, so away from the origin
  std::vector<Row> makeRows(int nRows, uint32_t seed) {
    std::mt19937 engine(seed);
    std::uniform_real_distribution<double> uniform(0., 1.);
    std::vector<Row> rows(nRows);
    for (Row& row : rows) {
      const double pt = 0.5 * std::exp(std::log(200.) * uniform(engine));
      const double sign = uniform(engine) < 0.5 ? -1. : 1.;
      row.state[0] = 2. * M_PI * uniform(engine) - M_PI;
      row.state[1] = 4. * uniform(engine) - 2.;
      row.state[2] = sign / pt;
      row.state[3] = std::sinh(8. * uniform(engine) - 4.);
      row.state[4] = 40. * uniform(engine) - 20.;
      row.beamSpot[0] = 3. * uniform(engine) - 1.5;
      row.beamSpot[1] = 3. * uniform(engine) - 1.5;
      row.beamSpot[2] = 20. * uniform(engine) - 10.;
    }
    return rows;
  }

  // the reco::Track of row i, as PixelTrackProducerFromSoAAlpaka makes it
  reco::Track makeRecoTrack(reco::TrackSoAConstView tracks,
                            int32_t i,
                            GlobalPoint const& bs,
                            MagneticField const& field) {
    float phi = reco::phi(tracks, i);

    riemannFit::Vector5d ipar, opar;
    riemannFit::Matrix5d icov, ocov;
    reco::copyToDense<riemannFit::Vector5d, riemannFit::Matrix5d>(tracks, ipar, icov, i);
    riemannFit::transformToPerigeePlane(ipar, icov, field.inInverseGeV(bs).z(), opar, ocov);

    LocalTrajectoryParameters lpar(opar(0), opar(1), opar(2), opar(3), opar(4), 1.);
    AlgebraicSymMatrix55 m;
    for (int j = 0; j < 5; ++j)
      for (int k = j; k < 5; ++k)
        m(j, k) = ocov(j, k);

    float sp = std::sin(phi);
    float cp = std::cos(phi);
    Surface::RotationType rot(sp, -cp, 0, 0, 0, -1.f, cp, sp, 0);

    Plane impPointPlane(bs, rot);
    GlobalTrajectoryParameters gp(
        impPointPlane.toGlobal(lpar.position()), impPointPlane.toGlobal(lpar.momentum()), lpar.charge(), &field);
    JacobianLocalToCurvilinear jl2c(impPointPlane, lpar, field);

    AlgebraicSymMatrix55 mo = ROOT::Math::Similarity(jl2c.jacobian(), m);

    GlobalPoint vv = gp.position();
    math::XYZPoint pos(vv.x(), vv.y(), vv.z());
    GlobalVector pp = gp.momentum();
    math::XYZVector mom(pp.x(), pp.y(), pp.z());
    return reco::Track(1., 1., pos, mom, gp.charge(), CurvilinearTrajectoryError(mo));
  }

  struct MaxRatio {
    double ratio = 0;  // the largest difference in units of its tolerance
    int index = -1;
    void update(double difference, double tolerance, int i) {
      const double r = difference / tolerance;
      if (std::isnan(ratio))  // a NaN is kept
        return;
      if (!(r <= ratio)) {  // NaN counts as a failure
        ratio = r;
        index = i;
      }
    }
  };

}  // namespace

int main() {
  const UniformMagneticField field(3.8f);
  const float bField = 1.f / field.inverseBzAtOriginInGeV();

  const int nRows = 100000;
  const std::vector<Row> rows = makeRows(nRows, 20261028);
  PortableHostCollection<reco::TrackSoA> tracksHost(cms::alpakatools::host(), nRows);
  {
    auto view = tracksHost.view();
    view.nTracks() = nRows;
    for (int i = 0; i < nRows; ++i) {
      for (int k = 0; k < 5; ++k)
        view[i].state()(k) = rows[i].state[k];
      // positive diagonal errors, no correlation, as the fit's copy of the circle errors
      for (int k = 0; k < 15; ++k)
        view[i].covariance()(k) = 0.f;
      for (int k : {0, 5, 9, 12, 14})
        view[i].covariance()(k) = 1.e-4f;
    }
  }
  auto const tracks = tracksHost.const_view();

  MaxRatio transverse, longitudinal, dxyRatio, dzRatio;
  int nNotValid = 0, nWrongCharge = 0, nOppositeSignNotDetected = 0, nOppositeSign = 0;
  for (int i = 0; i < nRows; ++i) {
    Row const& row = rows[i];
    const GlobalPoint bs(row.beamSpot[0], row.beamSpot[1], row.beamSpot[2]);
    const reco::Track track = makeRecoTrack(tracks, i, bs, field);
    const int8_t sign = row.state[2] > 0.f ? 1 : -1;
    const lst::PixelSegmentClosestApproach result = lst::closestApproachFromPixelTrack(tracks, i, bField, sign);
    if (result.status != lst::PixelSegmentClosestApproach::kValid) {
      ++nNotValid;
      continue;
    }
    nWrongCharge += result.charge == track.charge() && result.charge == sign ? 0 : 1;

    const math::XYZVector p = track.momentum();
    const double pt = track.pt();
    transverse.update(std::max(std::abs(result.px - p.x()), std::abs(result.py - p.y())), kMomentumTolerance * pt, i);
    longitudinal.update(std::abs(result.pz - p.z()), kMomentumTolerance * std::abs(p.z()), i);

    const math::XYZPoint beamSpot(bs.x(), bs.y(), bs.z());
    const double dxy = track.dxy(beamSpot), dz = track.dz(beamSpot);
    const double position = std::abs(row.state[1]) + std::abs(row.beamSpot[0]) + std::abs(row.beamSpot[1]);
    const double dxyTolerance = kPositionCoefficient * position;
    const double dzTolerance = kPositionCoefficient * (std::abs(row.state[4]) + std::abs(row.beamSpot[2]) +
                                                       (1. + std::abs(row.state[3])) * position);
    dxyRatio.update(std::abs(result.dxy - dxy), dxyTolerance, i);
    dzRatio.update(std::abs(result.dz - dz), dzTolerance, i);

    // the same comparison with the opposite sign of tip, of zip: a difference beyond the tolerance, unless the value
    // is within the tolerance of zero
    if (std::abs(row.state[1]) > dxyTolerance) {
      ++nOppositeSign;
      nOppositeSignNotDetected += std::abs(-result.dxy - dxy) > dxyTolerance ? 0 : 1;
    }
    if (std::abs(row.state[4]) > dzTolerance) {
      ++nOppositeSign;
      nOppositeSignNotDetected += std::abs(-result.dz - dz) > dzTolerance ? 0 : 1;
    }
  }

  std::cout << nRows << " rows, beam spot within 1.5 cm in x and y and 10 cm in z of the origin; " << nNotValid
            << " not valid, " << nWrongCharge << " with a charge other than the track's or the sign of q/pT\n"
            << "  max difference in units of its tolerance (row): px, py " << transverse.ratio << " ("
            << transverse.index << "), pz " << longitudinal.ratio << " (" << longitudinal.index << "), dxy "
            << dxyRatio.ratio << " (" << dxyRatio.index << "), dz " << dzRatio.ratio << " (" << dzRatio.index
            << "); tolerances: momentum " << kMomentumTolerance << " of pT and of |pz|, positions "
            << kPositionCoefficient << " of the sums of the derivation\n"
            << "  comparisons with the opposite sign that did not fail: " << nOppositeSignNotDetected << " of "
            << nOppositeSign << "\n";
  const bool failed = nNotValid != 0 || nWrongCharge != 0 || !(transverse.ratio < 1.) || !(longitudinal.ratio < 1.) ||
                      !(dxyRatio.ratio < 1.) || !(dzRatio.ratio < 1.) || nOppositeSignNotDetected != 0;
  std::cout << (failed ? "FAILED" : "passed") << "\n";
  return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
