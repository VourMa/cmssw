#ifndef RecoTracker_LST_interface_BLFSeedFromState_h
#define RecoTracker_LST_interface_BLFSeedFromState_h

#include <cstdint>
#include <optional>
#include <span>

#include "DataFormats/TrackingRecHit/interface/TrackingRecHit.h"
#include "DataFormats/TrajectorySeed/interface/TrajectorySeed.h"
#include "RecoTracker/LSTCore/interface/SeedStateFitTypes.h"
#include "TrackingTools/TrajectoryState/interface/TrajectoryStateOnSurface.h"

class MagneticField;
class Plane;
class Propagator;

// A TrajectorySeed from a Broken Line Fit state stored by LST, with no refit: the state is checked, turned into a free
// state with its curvilinear error, and stepped along its helix onto the surface of the seed's last hit. Every module
// that builds seeds from these states calls these functions, compiled once in this package's library, so that the
// same row gives bit-identical seeds in all of them.
namespace lst {

  enum class BLFSeedStatus : uint8_t {
    kOk = 0,
    // nFit = 0
    kNotFitted,
    // the three rejections of lst::checkState
    kNonFinite,
    kChargeMismatch,
    kNonPositiveVariance,
    // a diagonal element of the curvilinear error is not positive or not finite; for a row that passes
    // lst::checkState this needs a field value bField that is zero or not finite
    kCurvilinearErrorNotPositive,
    // the helix step onto the surface failed; no state
    kStepFailed,
    // the helix step failed and the free state was attached to the surface without propagation
    kAttachedAfterFailedStep,
  };

  struct BLFStateOnPlane {
    BLFSeedStatus status;
    double pathLength;               // signed path length of the step, cm; 0 when attached or rejected
    TrajectoryStateOnSurface state;  // valid for kOk and kAttachedAfterFailedStep only
  };

  struct BLFSeed {
    BLFSeedStatus status;
    double pathLength;                   // as BLFStateOnPlane::pathLength
    std::optional<TrajectorySeed> seed;  // for kOk and kAttachedAfterFailedStep only
    bool updatedWithLastHit = false;     // the seed's state was updated by updateWithPreciseCoordinate
  };

  // The smallest ratio of the state's variance of local x to the hit's variance of local x for which
  // updateWithPreciseCoordinate updates a state. The fit that made the state has already used the hit, so the update
  // counts the hit's precise coordinate a second time. With C the state's variance of local x, V the hit's and 1/C0 the
  // information on local x without the hit (1/C0 <= 1/C), the correct posterior information is 1/C0 + 1/V and the
  // update gives 1/C + 1/V: the excess is (1/C - 1/C0) / (1/C0 + 1/V) <= V / C < 1 / kMinStateToHitVarianceRatio, so
  // the updated variance of local x is at most 1% too small. Where the hit dominates the state's local x (C < 100 V)
  // the double use could halve the variance, and the state is left as it is.
  constexpr double kMinStateToHitVarianceRatio = 100.;

  struct BLFUpdatedState {
    bool updated;                    // false: the gate failed, state is the input state
    TrajectoryStateOnSurface state;  // on the input state's surface
  };

  // The state updated with the precise local coordinate x of a hit on the state's surface (a one-dimensional Kalman
  // update, H = (0, 0, 0, 1, 0) on the local parameters (q/p, dx/dz, dy/dz, x, y), in double), for a strip hit whose
  // coarse coordinate along the strip the fit could only use as a point at the strip centre: the state then misses
  // the hit's precise coordinate by the strip length projected by the angle between the track and the strip. Gate:
  // V = hit.localPositionError().xx() > 0, the state's local x variance and the hit's local y variance both larger than
  // kMinStateToHitVarianceRatio V (a hit precise in x only, which does not dominate the state's x). Otherwise, or for a
  // state without errors, the input state is returned unchanged. The hit's local frame must be the state's surface
  // frame (the hit on the surface's detector).
  BLFUpdatedState updateWithPreciseCoordinate(TrajectoryStateOnSurface const& state, TrackingRecHit const& hit);

  // The stored state (row, nFit, the field value bField of the seed-state product, GeV/cm) on a plane:
  //  1. rejected if nFit = 0 or if lst::checkState fails;
  //  2. the curvilinear error from lst::blfToCurvilinearCovariance, or from
  //     lst::blfToCurvilinearCovarianceWithCircleLine if covCircleLine is not null, rejected if a diagonal element is
  //     not positive;
  //  3. the free state at (x, y, z) with the float momentum bField / |kappa| (cos phi, sin phi, cotTheta) and the
  //     row's charge;
  //  4. propagated onto the plane with propagator (the caller's any-direction analytical propagator); if that fails,
  //     rejected, or with attachIfStepFails the free state attached to the plane as it is.
  // bField is the value LST stores, positive; a negative value reverses the momentum, and a zero or non-finite one
  // gives kCurvilinearErrorNotPositive. propagator must have propagationDirection() == anyDirection, else a LogicError:
  // the state's point can lie on either side of the plane. plane must be reference counted (a GeomDet surface or a
  // Plane::build result): the returned TrajectoryStateOnSurface keeps a pointer to it.
  // covCircleLine: the six stored covariances of the circle parameters with the line parameters of the row, to be
  // given if the fit that wrote the row ran with the fit corrections (the product's fitCorrections is 1) and null
  // otherwise: the error of the fits without the corrections has no cross block, and is made by the same code as
  // before.
  BLFStateOnPlane blfStateOnPlane(BLFStateRow const& row,
                                  uint8_t nFit,
                                  float bField,
                                  Plane const& plane,
                                  MagneticField const& magneticField,
                                  Propagator const& propagator,
                                  bool attachIfStepFails,
                                  float const* covCircleLine = nullptr);

  // The seed of the stored state: blfStateOnPlane on the surface of the last hit's detector, then the persistent state
  // on that detector, clones of the hits in their order, and alongMomentum. hits: inside out, the hit the state sits
  // on last; an empty list, a null hit or a last hit without a detector is a LogicError. bField and propagator as for
  // blfStateOnPlane. updateWithLastHit: the state on the last hit's surface is passed through
  // updateWithPreciseCoordinate with the last hit before the persistent state is made (updatedWithLastHit tells
  // whether the gate passed); false: the state as stepped.
  BLFSeed blfSeedFromState(BLFStateRow const& row,
                           uint8_t nFit,
                           float bField,
                           std::span<TrackingRecHit const* const> hits,
                           MagneticField const& magneticField,
                           Propagator const& propagator,
                           bool attachIfStepFails,
                           float const* covCircleLine = nullptr,
                           bool updateWithLastHit = false);

}  // namespace lst

#endif  // RecoTracker_LST_interface_BLFSeedFromState_h
