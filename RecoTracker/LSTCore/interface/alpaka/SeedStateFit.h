#ifndef RecoTracker_LSTCore_interface_alpaka_SeedStateFit_h
#define RecoTracker_LSTCore_interface_alpaka_SeedStateFit_h

#include <Eigen/Core>  // Eigen::Matrix; before any SoA header

#include <cmath>
#include <cstdint>
#include <limits>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaMath/interface/deltaPhi.h"
#include "RecoTracker/LSTCore/interface/SeedStateFitTypes.h"
#include "RecoTracker/LSTCore/interface/SeedStateSoA.h"
#include "RecoTracker/LSTCore/interface/alpaka/TCSeedStateStripRules.h"
#include "RecoTracker/PixelTrackFitting/interface/alpaka/BrokenLine.h"

// The Broken Line Fit of a hit list, with its state at the last hit as the seed-state product stores it, and the
// checks of that state.
namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {

  // An unfit state: NaN parameters and covariance, so that a consumer testing only std::isfinite rejects it.
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void setUnfit(::lst::FittedState& state, uint32_t stateHit) {
    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
    auto& row = state.row;
    row.x = row.y = row.z = row.phi = row.cotTheta = row.kappa = kNaN;
    for (int i = 0; i < 6; ++i)
      row.covCircle[i] = kNaN;
    for (int i = 0; i < 3; ++i)
      row.covLine[i] = kNaN;
    row.charge = 0;
    for (int i = 0; i < 6; ++i)
      state.covCircleLine[i] = 0.f;
    state.stateHit = stateHit;
    state.status = static_cast<uint8_t>(::lst::SeedStateStatus::kNotFitted);
    state.nFit = 0;
    state.refFallback = 0;
  }

  // the checks of a stored state, shared with the host (RecoTracker/LSTCore/interface/SeedStateFitTypes.h)
  using ::lst::checkState;

  // Static shared memory per block: 48 KiB on the GPUs (every CUDA architecture CMSSW builds for; HIP allows 64 KiB),
  // and alpaka's block-shared capacity on the CPU backends (47 KiB by default). alpaka checks the CPU capacity only
  // with an assertion that a release build may compile out, so the fit kernels check their arrays against both
  // limits at compile time.
  constexpr uint32_t kFitSharedBytesGPU = 48u << 10;
  constexpr uint32_t kFitSharedBytesCPU = alpaka::BlockSharedDynMemberAllocKiB << 10;

  // The smaller of the two limits: the block sizes below fit the scratches in both, because the kernels' size check
  // tests the scratch of a block against both limits (the CPU one only by an assertion in alpaka that a release build
  // may compile out).
  constexpr uint32_t kFitSharedBytes =
      kFitSharedBytesGPU < kFitSharedBytesCPU ? kFitSharedBytesGPU : kFitSharedBytesCPU;

  // Threads per block of the fit kernels of N hits on the GPUs, where each thread has the scratch of its fit,
  // brokenline::kFitScratchDoubles<N> doubles, in block-shared memory: the largest multiple of 8, at most 64, whose
  // scratches fit in kFitSharedBytes. The kernels and their launches use the same number.
  template <uint32_t N>
  constexpr uint32_t fitThreadsPerBlock() {
    uint32_t threads = 64;
    while (threads > 8 && threads * brokenline::kFitScratchDoubles<N> * sizeof(double) > kFitSharedBytes)
      threads -= 8;
    return threads;
  }

  // The Broken Line Fit of N hits, inside out, in the global frame, double precision with float hit errors,
  // the state at the last hit.
  // Without the fit corrections (kCorrections false, the default): fastFit, prepareBrokenLineData, lineFitOuter,
  // circleFitOuter, in this order, with the fit corrections (material and field maps, energy loss) off.
  // circleFitOuter modifies the prepared data that lineFitOuter reads, so the line fit runs first; neither circleFit
  // nor lineFit is run; covCircleLine is zero.
  // With the fit corrections (kCorrections true): fastFit, then brokenline::fitOuterWithCorrections with the maps of
  // `maps`: the state at the last hit under the corrected model, with the joint covariance of the circle and the line
  // (covCircleLine) and the stored curvature kappa = bField q/pT at the last hit. A fit that fails, or whose covariance
  // is not positive definite in float, gives an unfit state with status kFitFailed.
  // scratch, lane: the scratch of the fit, brokenline::kFitScratchDoubles<N> doubles of the lane `lane` in a buffer of
  // element stride S (element e of the lane at scratch[e * S + lane]; S = 1 is contiguous); its content on entry is not
  // used. Both settings use the same scratch.
  // kPrecomputedWalk (default brokenline::kOuterPrecomputedWalk), read only with kCorrections: the moments of the
  // material between consecutive hits are read from gapMoments, N - 1 gaps of brokenline::kGapMomentsDoubles doubles
  // computed by fitGapMoments() on the same hits (gap g at gapMoments + g brokenline::kGapMomentsDoubles), instead of
  // being walked here.
  // kStripRules (default false), only with kCorrections: brokenline::fitOuterWithCorrectionsAndStripRules instead of
  // brokenline::fitOuterWithCorrections, with the strip-rule records of the fit hits in rules (an
  // ::lst::StripRuleRecords of at least N hits, whose sensor and partner rows the caller filled; the fit writes the
  // partners' projections and measurements and the moved flags) and move: the outer-tracker hits are moved along
  // their strips to the crossings the line predicts, or only the partners are used. rules is not read otherwise.
  template <int N,
            uint32_t S,
            bool kCorrections = false,
            bool kPrecomputedWalk = brokenline::kOuterPrecomputedWalk,
            bool kStripRules = false,
            typename TAcc,
            typename TRules = ::lst::StripRuleRecords<N>>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void fitState(TAcc const& acc,
                                               ::lst::FitHit const* fitHits,
                                               float bField,
                                               ::lst::FittedState& state,
                                               double* scratch,
                                               uint32_t lane,
                                               ::lst::FitCorrectionMaps const& maps = {},
                                               double const* gapMoments = nullptr,
                                               TRules* rules = nullptr,
                                               bool move = false) {
    static_assert(!kStripRules || kCorrections, "the strip rules run only in the fit with the corrections");
    ::riemannFit::Matrix3xNd<N> hits;
    Eigen::Matrix<float, 6, N> hitsCov;
    for (int i = 0; i < N; ++i) {
      hits(0, i) = fitHits[i].x;
      hits(1, i) = fitHits[i].y;
      hits(2, i) = fitHits[i].z;
      for (int k = 0; k < 6; ++k)
        hitsCov(k, i) = fitHits[i].cov[k];
    }
    const double field = bField;
    ::riemannFit::Vector4d fastFit;
    brokenline::fastFit(acc, hits, fastFit);
    brokenline::LaneScratch<N, S> laneScratch(scratch, lane);
    auto& data = laneScratch.prepared;
    auto& fitWs = laneScratch.workspace;
    auto& row = state.row;
    if constexpr (kCorrections) {
      static_assert(N <= brokenline::kOuterPivotMaxNodes,
                    "the pivot test of the fits with the corrections is counted for kOuterPivotMaxNodes hits");
      const brokenline::FitContext ctx{true, maps.rhoMap, maps.bMap, maps.bFieldOrigin};
      brokenline::OuterStateWithCorrections outer;
      if constexpr (kStripRules) {
        const StripSensors<N> sensors{rules->sensor};
        StripPartners<N> partners{rules->partner};
        StripMoved<N> moved(rules->moved);
        brokenline::fitOuterWithCorrectionsAndStripRules<brokenline::kOuterWalkFloat, kPrecomputedWalk>(
            acc, hits, hitsCov, fastFit, field, data, fitWs, ctx, sensors, partners, moved, move, outer, gapMoments);
      } else {
        brokenline::fitOuterWithCorrections<brokenline::kOuterWalkFloat, kPrecomputedWalk>(
            acc, hits, hitsCov, fastFit, field, data, fitWs, ctx, outer, gapMoments);
      }
      // the state as it is stored
      const Eigen::Matrix<float, 5, 1> parStored = outer.par.template cast<float>();
      const Eigen::Matrix<float, 5, 5> covStored = outer.cov.template cast<float>();
      if (outer.failed || !brokenline::publishable(parStored, covStored)) {
        setUnfit(state, state.stateHit);
        state.status = static_cast<uint8_t>(::lst::SeedStateStatus::kFitFailed);
        return;
      }
      row.x = outer.point(0);
      row.y = outer.point(1);
      row.z = outer.par(4);
      // reduced to [-pi, pi] in double, then rounded to float
      row.phi = static_cast<float>(cms::alpakatools::reducePhiRange(acc, outer.par(0)));
      row.cotTheta = outer.par(3);
      row.kappa = outer.par(2);
      // upper triangles: (phi, x_T, kappa) and (cot(theta), z); the circle-line block (pc, pz, xc, xz, kc, kz)
      row.covCircle[0] = outer.cov(0, 0);
      row.covCircle[1] = outer.cov(0, 1);
      row.covCircle[2] = outer.cov(1, 1);
      row.covCircle[3] = outer.cov(0, 2);
      row.covCircle[4] = outer.cov(1, 2);
      row.covCircle[5] = outer.cov(2, 2);
      row.covLine[0] = outer.cov(3, 3);
      row.covLine[1] = outer.cov(3, 4);
      row.covLine[2] = outer.cov(4, 4);
      state.covCircleLine[0] = outer.cov(0, 3);
      state.covCircleLine[1] = outer.cov(0, 4);
      state.covCircleLine[2] = outer.cov(1, 3);
      state.covCircleLine[3] = outer.cov(1, 4);
      state.covCircleLine[4] = outer.cov(2, 3);
      state.covCircleLine[5] = outer.cov(2, 4);
      row.charge = outer.qCharge;
      state.nFit = N;
      state.refFallback = 0;
      state.status = static_cast<uint8_t>(checkState(row));
      return;
    }
    const brokenline::FitContext ctx{false, nullptr, nullptr, 0.};
    brokenline::prepareBrokenLineData(acc, hits, hitsCov, fastFit, field, data, fitWs, ctx);
    brokenline::OuterLineState line;
    brokenline::lineFitOuter(acc, hits, hitsCov, fastFit, field, data, fitWs, line);
    brokenline::OuterCircleState circle;
    brokenline::circleFitOuter(acc, hits, hitsCov, fastFit, field, data, fitWs, circle);

    row.x = circle.point(0);
    row.y = circle.point(1);
    row.z = line.par(1);
    // reduced to [-pi, pi] in double, then rounded to float
    row.phi = static_cast<float>(cms::alpakatools::reducePhiRange(acc, circle.par(0)));
    row.cotTheta = line.par(0);
    row.kappa = circle.par(2);
    // upper triangles: (phi, x_T, kappa) and (cot(theta), z)
    row.covCircle[0] = circle.cov(0, 0);
    row.covCircle[1] = circle.cov(0, 1);
    row.covCircle[2] = circle.cov(1, 1);
    row.covCircle[3] = circle.cov(0, 2);
    row.covCircle[4] = circle.cov(1, 2);
    row.covCircle[5] = circle.cov(2, 2);
    row.covLine[0] = line.cov(0, 0);
    row.covLine[1] = line.cov(0, 1);
    row.covLine[2] = line.cov(1, 1);
    row.charge = circle.qCharge;
    for (int i = 0; i < 6; ++i)
      state.covCircleLine[i] = 0.f;
    state.nFit = N;
    state.refFallback = circle.refFallback;
    state.status = static_cast<uint8_t>(checkState(row));
  }

  // The doubles of the precomputed material walk of a fit of at most kMaxHits hits: the moments of its kMaxHits - 1
  // gaps (fitGapMoments()).
  template <uint32_t kMaxHits>
  constexpr uint32_t kGapMomentsOfFit = (kMaxHits - 1) * brokenline::kGapMomentsDoubles;

  // The precomputed material walk of the fit of the hits fitHits with the corrections (brokenline::outerGapMoments()):
  // the moments of gap g, between the hits g and g+1, from the hit positions converted to double as fitState converts
  // them, into brokenline::kGapMomentsDoubles doubles at out.
  template <typename TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void fitGapMoments(
      TAcc const& acc, ::lst::FitHit const* fitHits, uint32_t g, ::lst::FitCorrectionMaps const& maps, double* out) {
    const double x0 = fitHits[g].x, y0 = fitHits[g].y, z0 = fitHits[g].z;
    const double x1 = fitHits[g + 1].x, y1 = fitHits[g + 1].y, z1 = fitHits[g + 1].z;
    brokenline::outerGapMoments(acc, maps.rhoMap, x0, y0, z0, x1, y1, z1, out);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst

#endif
