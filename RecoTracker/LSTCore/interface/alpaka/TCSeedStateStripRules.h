#ifndef RecoTracker_LSTCore_interface_alpaka_TCSeedStateStripRules_h
#define RecoTracker_LSTCore_interface_alpaka_TCSeedStateStripRules_h

#include <Eigen/Core>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/LSTCore/interface/SeedStateFitTypes.h"
#include "RecoTracker/PixelTrackFitting/interface/alpaka/BrokenLine.h"

// The views of the strip-rule records of one fit (::lst::StripRuleRecords) that the outer-tracker strip rules of the
// Broken Line fit read and write (brokenline::fitOuterWithCorrectionsAndStripRules): the interface of the records of
// the vector-hit fit of the pixel-track CA (cms-sw#52511, RecoTracker/PixelSeeding/plugins/alpaka/
// BrokenLineFitKernels.h, HitSensorRecords and PartnerRecords), over one record of fit hits in a row.
namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {

  // the sensors of the N fit hits, read only: row i holds M (3), E (3), sigma_m^2, sigma_s^2 of hit i
  template <int N>
  struct StripSensors {
    float (*values)[::lst::kStripSensorValues];
    ALPAKA_FN_ACC brokenline::HitSensor sensor(int i) const {
      float const* v = values[i];
      return brokenline::HitSensor{v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]};
    }
  };

  // the partners of the N fit hits and their circle measurements, in float as the records of the vector-hit fit
  template <int N>
  struct StripPartners {
    static constexpr int kN = N;
    enum Row : int { kX, kY, kZ, kSig2m, kOffset, kWeight, kRows };
    float (*values)[::lst::kStripPartnerValues];
    ALPAKA_FN_ACC brokenline::PartnerSensor partner(int i) const {
      float const* v = values[i];
      return brokenline::PartnerSensor{v[kX], v[kY], v[kZ], v[kSig2m]};
    }
    ALPAKA_FN_ACC void setPartner(int i, brokenline::PartnerSensor const& q) const {
      values[i][kX] = float(q.x);
      values[i][kY] = float(q.y);
      values[i][kZ] = float(q.z);
      values[i][kSig2m] = float(q.sig2m);
    }
    ALPAKA_FN_ACC brokenline::PartnerMeasurement measurement(int i) const {
      return brokenline::PartnerMeasurement{values[i][kOffset], values[i][kWeight]};
    }
    ALPAKA_FN_ACC void setMeasurement(int i, brokenline::PartnerMeasurement const& m) const {
      values[i][kOffset] = float(m.offset);
      values[i][kWeight] = float(m.weight);
    }
  };
  static_assert(StripPartners<1>::kRows == ::lst::kStripPartnerValues);

  // the moved flags of the N fit hits, as the 1 x N row the rules index with (0, i)
  template <int N>
  using StripMoved = Eigen::Map<Eigen::Matrix<float, 1, N>>;

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst

#endif  // RecoTracker_LSTCore_interface_alpaka_TCSeedStateStripRules_h
