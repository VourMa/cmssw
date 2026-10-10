#ifndef RecoTracker_LST_interface_BLFSeedStateConversion_h
#define RecoTracker_LST_interface_BLFSeedStateConversion_h

// Host-side conversion of the Broken Line Fit state at the outermost fitted hit (one row of
// lst::TrackCandidatesBLFSeedStateSoA) into a GlobalTrajectoryParameters plus CurvilinearTrajectoryError.
// Used by LSTOutputConverter with seedsFromBLF = true and by its unit test.

#include <array>
#include <cmath>

#include "DataFormats/GeometryVector/interface/GlobalPoint.h"
#include "DataFormats/GeometryVector/interface/GlobalVector.h"
#include "DataFormats/Math/interface/AlgebraicROOTObjects.h"
#include "TrackingTools/TrajectoryParametrization/interface/CurvilinearTrajectoryError.h"
#include "TrackingTools/TrajectoryParametrization/interface/GlobalTrajectoryParameters.h"

class MagneticField;

namespace lst {

  // The columns of one TrackCandidatesBLFSeedStateSoA row, copied out of the SoA so that the conversion does not
  // depend on the SoA layout.
  struct BLFSeedStateRow {
    float x;         // outermost fitted point eB (cm)
    float y;         // outermost fitted point eB (cm)
    float z;         // fitted z_e at the same node (cm)
    float phi;       // momentum azimuth phi_e
    float cotTheta;  // cot_out
    float kappa;     // signed curvature q * (1/R + u_n) (1/cm)
    // Upper triangle of the covariance of (phi_e, x_T, kappa): (phi-phi, phi-xT, xT-xT, phi-k, xT-k, k-k).
    std::array<float, 6> covCircle;
    // Upper triangle of the covariance of (cot_out, z_e): (cot-cot, cot-z, z-z).
    std::array<float, 3> covLine;
    int charge;
    unsigned int nFit;  // 0 for an unfit row
  };

  enum class BLFSeedStateStatus {
    kOk,
    kUnfit,                // nFit == 0
    kNonFinite,            // an input element, the momentum or a curvilinear covariance element is not finite
    kChargeMismatch,       // sign(kappa) != charge (kappa == 0 included)
    kNonPositiveVariance,  // a curvilinear diagonal variance is <= 0
  };

  // Jacobian d(q/p, lambda, phi, x_T, y_T) / d(phi_e, x_T, kappa, cot_out, z_e), in the
  // CMSSW curvilinear frame at the device point: x_T along U = (-sin phi, cos phi, 0), y_T along V = T x U.
  // bField = static_cast<float>(1. / MagneticField::inverseBzAtOriginInGeV()), the expression of the BLF track output
  // in LSTOutputConverter, so that pT = bField / |kappa| and both outputs use a bit-identical B.
  inline AlgebraicMatrix55 blfSeedStateJacobian(double kappa, double cotTheta, float bField) {
    const double cl = 1. / std::sqrt(1. + cotTheta * cotTheta);  // cos(lambda)
    const double sl = cotTheta * cl;                             // sin(lambda)
    AlgebraicMatrix55 jac;                                       // zero-initialised
    jac(0, 2) = cl / bField;
    jac(0, 3) = -kappa * cotTheta * cl * cl * cl / bField;
    jac(1, 3) = cl * cl;
    jac(2, 0) = 1.;
    // A shift dz of the device point is a slide of -dz * sin(lambda) along the helix back to the curvilinear plane,
    // which turns the azimuth by -kappa * cos(lambda) per unit path.
    jac(2, 4) = kappa * sl * cl;
    jac(3, 1) = 1.;  // sx = +1: the stored transverse offset is x_T itself
    jac(4, 4) = cl;
    return jac;
  }

  // Covariance of (phi_e, x_T, kappa, cot_out, z_e): block diagonal, with no circle-line correlation.
  inline AlgebraicSymMatrix55 blfSeedStateInputCovariance(const BLFSeedStateRow& row) {
    AlgebraicSymMatrix55 cov;  // zero-initialised
    cov(0, 0) = row.covCircle[0];
    cov(0, 1) = row.covCircle[1];
    cov(1, 1) = row.covCircle[2];
    cov(0, 2) = row.covCircle[3];
    cov(1, 2) = row.covCircle[4];
    cov(2, 2) = row.covCircle[5];
    cov(3, 3) = row.covLine[0];
    cov(3, 4) = row.covLine[1];
    cov(4, 4) = row.covLine[2];
    return cov;
  }

  // Builds the global parameters at (x, y, z) and the curvilinear error J * C * J^T. On any status other than kOk,
  // parameters and error are left untouched.
  inline BLFSeedStateStatus blfSeedStateToCurvilinear(const BLFSeedStateRow& row,
                                                      float bField,
                                                      const MagneticField* field,
                                                      GlobalTrajectoryParameters& parameters,
                                                      CurvilinearTrajectoryError& error) {
    if (row.nFit == 0)
      return BLFSeedStateStatus::kUnfit;

    bool finite = std::isfinite(row.x) && std::isfinite(row.y) && std::isfinite(row.z) && std::isfinite(row.phi) &&
                  std::isfinite(row.cotTheta) && std::isfinite(row.kappa) && std::isfinite(bField);
    for (float c : row.covCircle)
      finite = finite && std::isfinite(c);
    for (float c : row.covLine)
      finite = finite && std::isfinite(c);
    if (!finite)
      return BLFSeedStateStatus::kNonFinite;

    const int kappaSign = row.kappa > 0.f ? 1 : (row.kappa < 0.f ? -1 : 0);
    if (kappaSign != row.charge)
      return BLFSeedStateStatus::kChargeMismatch;

    const double pt = bField / std::abs(static_cast<double>(row.kappa));
    const double phi = row.phi;
    const double px = pt * std::cos(phi);
    const double py = pt * std::sin(phi);
    const double pz = pt * row.cotTheta;
    if (!(std::isfinite(px) && std::isfinite(py) && std::isfinite(pz)))
      return BLFSeedStateStatus::kNonFinite;

    const AlgebraicMatrix55 jac = blfSeedStateJacobian(row.kappa, row.cotTheta, bField);
    const AlgebraicSymMatrix55 curvilinear = ROOT::Math::Similarity(jac, blfSeedStateInputCovariance(row));
    for (int i = 0; i < 5; ++i)
      for (int j = i; j < 5; ++j)
        if (!std::isfinite(curvilinear(i, j)))
          return BLFSeedStateStatus::kNonFinite;
    for (int i = 0; i < 5; ++i)
      if (curvilinear(i, i) <= 0.)
        return BLFSeedStateStatus::kNonPositiveVariance;

    parameters = GlobalTrajectoryParameters(
        GlobalPoint(row.x, row.y, row.z), GlobalVector(px, py, pz), static_cast<TrackCharge>(row.charge), field);
    error = CurvilinearTrajectoryError(curvilinear);
    return BLFSeedStateStatus::kOk;
  }

}  // namespace lst

#endif
