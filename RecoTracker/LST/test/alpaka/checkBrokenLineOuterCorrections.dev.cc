// The outer-node Broken Line fit with the fit corrections (brokenline::fitOuterWithCorrections, lst::fitState with
// kCorrections) against a dense double-precision reference built here from the same normal matrices. Workspace tool,
// not part of the PR.
//
// Built for the serial backend only: the kernel body builds the maps and the helices with std:: containers and random
// engines, so it runs as host code; the fits are templates on TAcc. It prints tables and exits with 0, or with 1 when a
// check fails its tolerance or an identity that must hold bit for bit does not.
//
// Maps (host objects, read directly by the serial backend): "uniform" (one density and dE/dx everywhere, Bz = 1,
// Br = 0) and "step+radial" (the density and dE/dx four times larger outside r = 30 cm; Bz falling with r and z, a
// radial component growing with r z). bFieldOrigin is the fit kernels' field.
// Tracks: helices of N = 3 (the inner-tracker-only fit), 5, 8 and 14 hits (8 and 14 ending in close pairs, as the
// mini-doublets of the outer tracker), both charges, three pT, three directions, noiseless and smeared.
//
// Per case:
//   - the sequence of fitOuterWithCorrections replayed here from its public stages, keeping the intermediate
//     quantities; its state and covariance against fitOuterWithCorrections (bitwise), and lst::fitState's stored
//     floats against that state rounded to float (bitwise);
//   - cov(u_m, u_b, Delta-kappa) of estimateCovarianceAt against A^-1 (W + R^T D^-1 K D^-1 R) A^-1 with the dense
//     bordered matrix A of the circle and the true kink covariance K from the moments of a new walk of the material
//     map (independent of the D, c, alpha form the code uses);
//   - the joint 5x5 at b against the dense linear propagation of all errors (the measurement errors of both fits with
//     their shared covariance, the true kinks of both projections with the arrival share at b), through the Jacobians
//     of the code (circle extraction, line extraction, circle-to-line) and the dense inverses of both normal matrices;
//   - prepareBrokenLineDataOuter against prepareBrokenLineData with the same context: every prepared quantity and
//     workspace slot it writes, bitwise;
//   - the off path: lst::fitState without the corrections against a copy of its code before the corrections were
//     added (the stored row, status, nFit, refFallback bitwise), and covCircleLine zero; the same with non-null maps;
//   - the material walk in single precision (segmentWalkFloat) against the walk in double precision (segmentWalk) on
//     the gaps and the beam-line segment of the case, and the full corrected state with the one walk against the other;
//   - the precomputed material walk (lst::fitGapMoments, as the gap kernels compute it, then rescaled in the fit by
//     rescaledGapMoments) against the walk inside the fit: each gap's moments, and the corrected state of
//     fitOuterWithCorrections and lst::fitState with the one against the other (bitwise; otherwise the largest
//     difference in standard deviations and relative for the covariance).
// The walk the fit uses is chosen at compile time by brokenline::kOuterWalkFloat; the replay and the dense reference
// use the same walk as the fit, and the identity of prepareBrokenLineDataOuter is checked with the double-precision
// walk, the one prepareBrokenLineData has. With brokenline::kOuterPrecomputedWalk the fit (fitOuterWithCorrections and
// lst::fitState with their defaults) takes the precomputed moments while the replay and the dense reference walk the
// gaps themselves, so that the bitwise identity of the replay also checks the precomputed walk.
//
// The walks are also compared on chords across the lattice: random chords anywhere in and around the map's box,
// chords of the length of the outer-tracker gaps inside it, beam-line segments, chords along cell boundaries and
// through cell corners, chords of zero length and chords with a non-finite end (these two bitwise). Next to the
// difference of the walks, the change of the double-precision walk when the chord's ends move to the neighbouring
// float (the hit positions are floats) shows the scale below which a difference has no meaning. If the release's
// material map for the T35 tracker is found under CMSSW_SEARCH_PATH, the chords and the states are also compared on
// it (a uniform field), where the density changes at many cell boundaries.
//
// The outer-tracker strip rules (brokenline::outerStripRules, fitOuterWithCorrectionsAndStripRules, lst::fitState with
// kStripRules), on helices crossing endcap-like modules of 2S strips (radial strips of sigma_s = 1.44 cm, sigma_m = 26
// um, the two sensors 0.18 cm apart), with both sensors as nodes or one node per module and the other sensor as its
// partner, on the uniform and step+radial maps:
//   (a) with every record inactive, the fit with the rules (move on and off) bitwise equal to fitOuterWithCorrections,
//       and lst::fitState with the rules bitwise equal to it without;
//   (b) outerStripRules bitwise equal to a replay, from the public functions of BrokenLine.h, of the sequence the
//       vector-hit fit runs (moveCoarseCoordinates of RecoTracker/PixelSeeding/plugins/alpaka/BrokenLineFitKernels.h):
//       every scratch element, hit, covariance, pre-fit and record;
//   (c) noiseless hits in the uniform map: every hit within 1e-6 cm of its crossing after the coarse-coordinate rule;
//       the state with the rules against the state without (reported); then the last hit alone displaced along its
//       strip and the other nodes given short strips, so that the line through them is exact: the state with the move,
//       reported at the point of the moved hit, on the true helix at that point (transverse distance and z), and the
//       state without the rules (reported);
//   (d) smeared toys on a thin map (no scattering or energy loss simulated): the empirical variance of the state at b
//       over the fit's mean variance per parameter, reported, not a pass criterion (the rules treat the moved hits as
//       independent).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <alpaka/alpaka.hpp>

#include "FWCore/Utilities/interface/stringize.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/devices.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "HeterogeneousCore/AlpakaMath/interface/deltaPhi.h"
#include "RecoTracker/PixelTrackFitting/interface/alpaka/BrokenLine.h"
#include "RecoTracker/LSTCore/interface/alpaka/SeedStateFit.h"

using namespace ALPAKA_ACCELERATOR_NAMESPACE;
namespace bl = ALPAKA_ACCELERATOR_NAMESPACE::brokenline;

namespace {

  constexpr float kBFieldF = 0.0113921f;  // GeV/cm/c, 3.8 T; the fit kernels take the field as float
  constexpr int kSmearings = 3;           // smeared hit sets per (q, pT, direction)
  constexpr double kTolDense = 1e-9;      // the O(n) forms against the dense reference, max |diff| / max |ref|
  constexpr double kTolWalk = 1e-5;       // the single-precision walk's moments, relative to the double-precision ones
  constexpr double kTolState = 1e-3;      // the state with the one walk against the other, in standard deviations

  using MatX = Eigen::MatrixXd;
  using VecX = Eigen::VectorXd;

  double relMax(const MatX& a, const MatX& ref) {
    const double scale = ref.cwiseAbs().maxCoeff();
    const double diff = (a - ref).cwiseAbs().maxCoeff();
    return scale > 0. ? diff / scale : diff;
  }

  bool sameBits(double a, double b) { return !std::memcmp(&a, &b, sizeof(double)); }
  bool sameBits(float a, float b) { return !std::memcmp(&a, &b, sizeof(float)); }

  // ---- maps

  struct Maps {
    std::string name;
    std::unique_ptr<blMaterialMap::Map> rho;
    std::unique_ptr<blBFieldMap::Map> field;
  };

  // material: X0 density [1/cm] and the dE/dx triple of a silicon-like medium of that density
  void setCell(blMaterialMap::Map& m, int c, float x0Density) {
    constexpr float kSiliconX0 = 9.37f;             // cm
    constexpr float kSiliconRhoE = 1.1614f;         // mol/cm^3 (2.329 g/cm^3 x 0.49868)
    constexpr float kSiliconLnI = 5.1533f;          // ln(173 eV)
    const float fraction = x0Density * kSiliconX0;  // the silicon-equivalent fraction of the cell
    m.rho[c] = x0Density;
    m.dedx[c] = blMaterialMap::DeDx{fraction * kSiliconRhoE, kSiliconLnI, std::log(fraction * kSiliconRhoE)};
  }

  Maps makeUniform() {
    Maps maps{"uniform", std::make_unique<blMaterialMap::Map>(), std::make_unique<blBFieldMap::Map>()};
    for (int c = 0; c < blMaterialMap::kSize; ++c)
      setCell(*maps.rho, c, 0.004f);
    for (int i = 0; i < blBFieldMap::kNNodes; ++i) {
      maps.field->bz[i] = 1.f;
      maps.field->br[i] = 0.f;
    }
    return maps;
  }

  Maps makeStepRadial() {
    Maps maps{"step+radial", std::make_unique<blMaterialMap::Map>(), std::make_unique<blBFieldMap::Map>()};
    for (int ir = 0; ir < blMaterialMap::kNR; ++ir) {
      const float r = (ir + 0.5f) * blMaterialMap::kDR;
      for (int iz = 0; iz < blMaterialMap::kNZ; ++iz)
        setCell(*maps.rho, ir * blMaterialMap::kNZ + iz, r < 30.f ? 0.002f : 0.008f);
    }
    for (int ir = 0; ir < blBFieldMap::kNR; ++ir)
      for (int iz = 0; iz < blBFieldMap::kNZ; ++iz) {
        const double r = blBFieldMap::nodeR(ir) / blBFieldMap::kRMax, z = blBFieldMap::nodeZ(iz) / blBFieldMap::kZMax;
        const int i = blBFieldMap::nodeIndex(ir, iz);
        maps.field->bz[i] = float(1. - 0.10 * z * z - 0.05 * r * r);
        maps.field->br[i] = float(0.08 * z * r);
      }
    return maps;
  }

  // The release's material map of the T35 tracker with a uniform field (Bz = 1, Br = 0), if the file is found under
  // CMSSW_SEARCH_PATH: an 84-byte header (the magic at byte 0, the lattice at bytes 12-31, the length of the
  // provenance text at byte 80), the provenance, then the Map as one blob.
  bool makeReal(Maps& maps) {
    const char* searchPath = std::getenv("CMSSW_SEARCH_PATH");
    if (searchPath == nullptr)
      return false;
    const std::string relative = "RecoTracker/PixelSeeding/data/BLMaterialMap/BLMaterialMap_T35_BP2030v3_v1.bin";
    const std::string paths(searchPath);
    for (size_t start = 0; start < paths.size();) {
      const size_t end = std::min(paths.find(':', start), paths.size());
      const std::string path = paths.substr(start, end - start) + "/" + relative;
      start = end + 1;
      std::FILE* file = std::fopen(path.c_str(), "rb");
      if (file == nullptr)
        continue;
      char header[84];
      bool ok = std::fread(header, 1, sizeof(header), file) == sizeof(header) && !std::memcmp(header, "BLMM0001", 8);
      if (ok) {
        int32_t nR, nZ;
        float dR, dZ, zMax;
        uint32_t provenanceLength;
        std::memcpy(&nR, header + 12, 4);
        std::memcpy(&nZ, header + 16, 4);
        std::memcpy(&dR, header + 20, 4);
        std::memcpy(&dZ, header + 24, 4);
        std::memcpy(&zMax, header + 28, 4);
        std::memcpy(&provenanceLength, header + 80, 4);
        ok = nR == blMaterialMap::kNR && nZ == blMaterialMap::kNZ && dR == blMaterialMap::kDR &&
             dZ == blMaterialMap::kDZ && zMax == blMaterialMap::kZMAX &&
             std::fseek(file, long(provenanceLength), SEEK_CUR) == 0 &&
             std::fread(maps.rho.get(), sizeof(blMaterialMap::Map), 1, file) == 1;
      }
      std::fclose(file);
      if (ok) {
        for (int i = 0; i < blBFieldMap::kNNodes; ++i) {
          maps.field->bz[i] = 1.f;
          maps.field->br[i] = 0.f;
        }
        std::printf("material map of the T35 tracker: %s\n", path.c_str());
        return true;
      }
    }
    return false;
  }

  // ---- hits

  // helix at transverse arc length s; q > 0 bends clockwise for Bz > 0
  void helixAt(double s, double radius, int q, double phi0, double cot, double& x, double& y, double& z) {
    const double d0 = 0.01, z0 = 0.5;
    const double x0 = -d0 * std::sin(phi0), y0 = d0 * std::cos(phi0);
    const double phi = phi0 - q * s / radius;
    x = x0 + (radius / q) * (std::sin(phi0) - std::sin(phi));
    y = y0 + (radius / q) * (std::cos(phi) - std::cos(phi0));
    z = z0 + cot * s;
  }

  void makeHits(const std::vector<double>& radii,
                double pt,
                int q,
                double phi0,
                double cot,
                bool noiseless,
                std::mt19937& rng,
                std::vector<::lst::FitHit>& fitHits) {
    const double radius = pt / double(kBFieldF);
    std::normal_distribution<double> gaus(0., 1.);
    double sPrev = 0;
    fitHits.resize(radii.size());
    for (size_t i = 0; i < radii.size(); ++i) {
      double lo = sPrev, hi = M_PI * radius, x, y, z;
      for (int it = 0; it < 200; ++it) {
        const double mid = 0.5 * (lo + hi);
        helixAt(mid, radius, q, phi0, cot, x, y, z);
        (std::hypot(x, y) < radii[i] ? lo : hi) = mid;
      }
      helixAt(lo, radius, q, phi0, cot, x, y, z);
      sPrev = lo;
      const double r = std::hypot(x, y);
      const double sigRPhi = r < 20 ? 0.001 : 0.005, sigR = 1e-4, sigZ = r < 20 ? 0.002 : 0.1;
      const double tx = -y / r, ty = x / r, rx = x / r, ry = y / r;
      if (!noiseless) {
        const double a = sigRPhi * gaus(rng), b = sigR * gaus(rng);
        x += a * tx + b * rx;
        y += a * ty + b * ry;
        z += sigZ * gaus(rng);
      }
      ::lst::FitHit& h = fitHits[i];
      h.x = x;
      h.y = y;
      h.z = z;
      h.cov[0] = sigRPhi * sigRPhi * tx * tx + sigR * sigR * rx * rx;
      h.cov[1] = sigRPhi * sigRPhi * tx * ty + sigR * sigR * rx * ry;
      h.cov[2] = sigRPhi * sigRPhi * ty * ty + sigR * sigR * ry * ry;
      h.cov[3] = 0;
      h.cov[4] = 0;
      h.cov[5] = sigZ * sigZ;
    }
  }

  // ---- the off path of lst::fitState as it was before the fit corrections were added (copy)

  template <int N, uint32_t S, typename TAcc>
  void fitStateBefore(TAcc const& acc,
                      ::lst::FitHit const* fitHits,
                      float bField,
                      ::lst::FittedState& state,
                      double* scratch,
                      uint32_t lane) {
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
    bl::fastFit(acc, hits, fastFit);
    bl::LaneScratch<N, S> laneScratch(scratch, lane);
    auto& data = laneScratch.prepared;
    auto& fitWs = laneScratch.workspace;
    const bl::FitContext ctx{false, nullptr, nullptr, 0.};
    bl::prepareBrokenLineData(acc, hits, hitsCov, fastFit, field, data, fitWs, ctx);
    bl::OuterLineState line;
    bl::lineFitOuter(acc, hits, hitsCov, fastFit, field, data, fitWs, line);
    bl::OuterCircleState circle;
    bl::circleFitOuter(acc, hits, hitsCov, fastFit, field, data, fitWs, circle);

    auto& row = state.row;
    row.x = circle.point(0);
    row.y = circle.point(1);
    row.z = line.par(1);
    row.phi = static_cast<float>(cms::alpakatools::reducePhiRange(acc, circle.par(0)));
    row.cotTheta = line.par(0);
    row.kappa = circle.par(2);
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
    state.nFit = N;
    state.refFallback = circle.refFallback;
    state.status = static_cast<uint8_t>(::lst::checkState(row));
  }

  std::array<float, 15> rowFloats(const ::lst::BLFStateRow& r) {
    return {r.x,
            r.y,
            r.z,
            r.phi,
            r.cotTheta,
            r.kappa,
            r.covCircle[0],
            r.covCircle[1],
            r.covCircle[2],
            r.covCircle[3],
            r.covCircle[4],
            r.covCircle[5],
            r.covLine[0],
            r.covLine[1],
            r.covLine[2]};
  }

  bool sameState(const ::lst::FittedState& a, const ::lst::FittedState& b) {
    const auto fa = rowFloats(a.row), fb = rowFloats(b.row);
    return !std::memcmp(fa.data(), fb.data(), sizeof(float) * fa.size()) && a.row.charge == b.row.charge &&
           a.status == b.status && a.nFit == b.nFit && a.refFallback == b.refFallback;
  }

  // ---- the replay of fitOuterWithCorrections, with its intermediate quantities

  template <int N>
  struct Replay {
    bl::OuterStateWithCorrections result;
    int m;
    // the circle at circleFit's output
    double q, rad, slope, projection, cDip, schur, arrival;
    VecX circleWeights, gapCos, gapSin, varBeta;
    MatX nvec;  // 2 x N unit radius vectors
    // the material walk's inputs, after prepareBrokenLineDataOuter
    VecX sTotalPreFit;
    double sTransverse0, innerXX0, momentumFactor, bEff;
    // the estimate and the Jacobians
    Eigen::Matrix3d sigmaC, circleJacobian;
    double gPhi;
    Eigen::Matrix2d lineJacobian;
    double lineCancellation;
    Eigen::Matrix<double, 2, 3> jac;
    // the line at lineFit's output
    VecX lineWeights, s;
    // the shared covariance of the radial and z' errors of each hit
    VecX shared;
  };

  template <int N>
  void replay(const Acc1D& acc,
              const ::riemannFit::Matrix3xNd<N>& hits,
              const Eigen::Matrix<float, 6, N>& hitsCov,
              const ::riemannFit::Vector4d& fastFit,
              double bField,
              const bl::FitContext& ctx,
              Replay<N>& rp) {
    constexpr int n = N;
    constexpr int b = n - 1;
    constexpr int m = bl::kOuterCorrectedReferenceNode<n>;
    std::vector<double> buf(bl::kFitScratchDoubles<N>, std::numeric_limits<double>::quiet_NaN());
    bl::LaneScratch<N, 1> ls(buf.data(), 0);
    auto& data = ls.prepared;
    auto& fitWs = ls.workspace;
    auto& result = rp.result;
    rp.m = m;

    const double bEff = bl::outerEffectiveBField(acc, hits, n, fastFit, ctx.bFieldOrigin, ctx.bMap);
    rp.bEff = bEff;
    bl::OuterTrackEnd trackEnd;
    bl::prepareBrokenLineDataOuter<bl::kOuterWalkFloat, false>(
        acc, hits, hitsCov, fastFit, bEff, data, fitWs, ctx, trackEnd);
    rp.sTotalPreFit = data.sTotal;
    rp.sTransverse0 = data.sTransverse(0);
    rp.innerXX0 = data.innerXX0;
    rp.momentumFactor = data.momentumFactor;
    rp.arrival = trackEnd.arrival;
    const double elossLastGap = fitWs.gapEloss()(n - 2), elossCumulative = fitWs.gapEloss()(n - 1);
    if (!data.failed) {
      bl::lineOnPreFitArcs(acc, hitsCov, fastFit, data, fitWs);
    }
    bl::lineDipSteps(data, fitWs);
    bl::karimaki_circle_fit circleNode0;
    bl::CircleEstimate estimate{};
    bl::circleFit(acc, hits, hitsCov, fastFit, bEff, data, circleNode0, estimate, fitWs, ctx);

    const double q = double(data.qCharge);
    const double rad = fastFit(2);
    const double slope = -data.qCharge / fastFit(3);
    const double projection = bl::kinkProjection(slope);
    const double schur = estimate.schur;
    rp.q = q;
    rp.rad = rad;
    rp.slope = slope;
    rp.projection = projection;
    rp.schur = schur;
    rp.circleWeights = fitWs.circleWeights;
    rp.gapCos = data.gapCos();
    rp.gapSin = VecX(n);
    for (int g = 0; g < n; ++g)
      rp.gapSin(g) = fitWs.gapSin()(g);
    rp.varBeta = data.varBeta;
    rp.nvec = MatX(2, n);
    for (int i = 0; i < n; ++i)
      bl::unitRadius(data.radii, i, rp.nvec(0, i), rp.nvec(1, i));
    if (!bl::outerCirclePivotsSignificant(data, fitWs, rad, projection, schur)) {
      data.failed = true;
    }
    const bl::OuterChordEstimate chord = bl::estimateCovarianceAt(data, fitWs, m, rad, projection, schur, rp.arrival);
    rp.sigmaC = chord.sigma;
    const bl::OuterCircleEnd circleEnd =
        bl::outerCircleEnd(acc, hits, fastFit, bEff, bField, ctx, elossLastGap, elossCumulative, data, fitWs);
    bl::OuterCircleState circle;
    ::riemannFit::Matrix3d circleJacobian;
    double gPhi = 0., kappaLocal = 0.;
    bl::outerCircleExtractionWithCorrections(
        acc, hits, data, fitWs, m, rad, circleEnd, circle, circleJacobian, gPhi, kappaLocal);
    rp.circleJacobian = circleJacobian;
    rp.gPhi = gPhi;
    const ::riemannFit::Matrix3d circleCov = bl::outerChordCovariance(circleJacobian, gPhi, chord);

    ::riemannFit::Matrix3d toPerigee;
    const bl::FittedCircle fitted = bl::outerStateCircle(acc, circle, kappaLocal, circleEnd.bScale, toPerigee);
    const double cDip = 1. / std::sqrt(projection);
    rp.cDip = cDip;
    bl::abscissaeOnFittedCircle(acc, hits, fitted, cDip, slope, data, fitWs);
    const double sArcB = data.sTotal(b) / cDip - slope * hits(2, b);
    ::riemannFit::LineFit lineNode0;
    bl::lineFit(acc, hitsCov, fastFit, bEff, data, lineNode0, fitWs, ctx);
    if (!bl::outerLinePivotsSignificant(data, fitWs)) {
      data.failed = true;
    }
    rp.lineWeights = fitWs.lineWeights;
    rp.s = data.sTotal;
    const double ds = data.sTotal(b) - data.sTotal(m);
    const double t = (fitWs.lineU(b) - fitWs.lineU(m)) / ds;
    const bl::OuterLineChordEstimate lineChord = bl::lineEstimateAt(data, fitWs, m, rp.arrival);
    // the cancellation in var(t) = (S_mm - 2 S_mb + S_bb)/ds^2 of the line's chord
    rp.lineCancellation =
        (std::abs(lineChord.sigma(0, 0)) + 2. * std::abs(lineChord.sigma(0, 1)) + std::abs(lineChord.sigma(1, 1))) /
        (lineChord.sigma(0, 0) - 2. * lineChord.sigma(0, 1) + lineChord.sigma(1, 1));
    ::riemannFit::Vector2d linePar;
    ::riemannFit::Matrix2d lineJacobian;
    bl::outerLineExtractionWithJacobian(
        t, fitWs.lineU(b), data.sTotal(b), sArcB, bl::rotationMatrix(acc, slope), linePar, lineJacobian);
    rp.lineJacobian = lineJacobian;
    ::riemannFit::Matrix2d lineCov;
    bl::similarity(lineJacobian, bl::outerLineChordCovariance(lineChord, ds), lineCov);
    Eigen::Matrix<double, 2, 3> jac;
    Eigen::Matrix<double, 3, 2> cross;
    bl::propagateOuterCircleIntoLine(hitsCov,
                                     m,
                                     q,
                                     slope,
                                     cDip,
                                     t,
                                     ds,
                                     linePar(0),
                                     schur,
                                     lineJacobian,
                                     toPerigee,
                                     circleJacobian,
                                     data,
                                     fitWs,
                                     jac,
                                     cross);
    rp.jac = jac;
    bl::outerJointCovariance(circleCov, lineCov, jac, cross, result.cov);
    result.par << circle.par(0), 0., circle.par(2), linePar(0) + projection * trackEnd.dLambda,
        linePar(1) + trackEnd.dz;
    result.point = circle.point;
    result.qCharge = circle.qCharge;
    result.mRef = m;
    result.failed = data.failed;
    // the covariance of each hit's radial and z' errors, as the code's shared term
    rp.shared = VecX(n);
    for (int i = 0; i < n; ++i) {
      const double nx = rp.nvec(0, i), ny = rp.nvec(1, i);
      const double gx = -cDip * slope * q * ny, gy = cDip * slope * q * nx, gz = cDip;
      const double cxx = hitsCov(0, i), cxy = hitsCov(1, i), cyy = hitsCov(2, i), cxz = hitsCov(3, i),
                   cyz = hitsCov(4, i);
      rp.shared(i) = nx * (cxx * gx + cxy * gy + cxz * gz) + ny * (cxy * gx + cyy * gy + cyz * gz);
    }
  }

  // ---- the dense reference

  // The true kink covariance of the nodes 1 .. n-1 (3-D angles; node n-1 the arrival share at b), from the moments of
  // each gap's material, walked again with the walk the fit uses: var(departure) = rate S2/L^2, var(arrival) = rate
  // (W - 2 S1/L + S2/L^2), cov = rate (S1/L - S2/L^2), every one times momentumFactor.
  template <int N>
  MatX trueKinks(const Acc1D& acc,
                 const blMaterialMap::Map* map,
                 const ::riemannFit::Matrix3xNd<N>& hits,
                 const ::riemannFit::Vector4d& fastFit,
                 const Replay<N>& rp) {
    constexpr int n = N;
    auto rOf = [&](int j) { return std::sqrt(hits(0, j) * hits(0, j) + hits(1, j) * hits(1, j)); };
    const double pTot = bl::totalMomentum(acc, rp.bEff, fastFit(2), rp.slope);
    const double p2 = pTot * pTot;
    std::vector<double> varDep(n - 1, 0.), varArr(n - 1, 0.), cov(n - 1, 0.);
    double depth = rp.innerXX0;
    for (int g = 0; g < n - 1; ++g) {
      const double path = std::abs(rp.sTotalPreFit(g + 1) - rp.sTotalPreFit(g));
      const auto mom =
          bl::outerSegmentWalk<bl::kOuterWalkFloat>(acc, map, rOf(g), hits(2, g), rOf(g + 1), hits(2, g + 1), path);
      const double rate =
          (mom.W > 0.) ? (bl::highlandCombined(acc, depth + mom.W, p2) - bl::highlandCombined(acc, depth, p2)) / mom.W
                       : 0.;
      depth += mom.W;
      if (mom.L > 0.) {
        const double l = mom.L;
        varDep[g] = rate * mom.S2 / (l * l) * rp.momentumFactor;
        varArr[g] = rate * (mom.W - 2. * mom.S1 / l + mom.S2 / (l * l)) * rp.momentumFactor;
        cov[g] = rate * (mom.S1 / l - mom.S2 / (l * l)) * rp.momentumFactor;
      }
    }
    MatX k = MatX::Zero(n - 1, n - 1);  // index j-1 for node j
    for (int j = 1; j < n; ++j) {
      k(j - 1, j - 1) = varArr[j - 1] + (j < n - 1 ? varDep[j] : 0.);
      if (j < n - 1)
        k(j - 1, j) = k(j, j - 1) = cov[j];
    }
    return k;
  }

  struct DenseResult {
    double sigmaC;
    double cov5;
    double cov5Normalized;
    int worstI = 0, worstJ = 0;
  };

  // T = double: the dense reference in double precision; T = long double: the same in extended precision, which
  // tells whether a difference comes from the code or from the conditioning of the dense double reference.
  template <typename T, int N>
  DenseResult denseCheck(const Acc1D& acc,
                         const blMaterialMap::Map* map,
                         const ::riemannFit::Matrix3xNd<N>& hits,
                         const ::riemannFit::Vector4d& fastFit,
                         const Replay<N>& rp) {
    using MatT = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
    using VecT = Eigen::Matrix<T, Eigen::Dynamic, 1>;
    constexpr int n = N;
    const int m = rp.m, b = n - 1;
    const T P = rp.projection;
    const MatT kExt = trueKinks<N>(acc, map, hits, fastFit, rp).template cast<T>();

    // the circle: A = diag(w, 0) + R^T D^-1 R, the curvilinear kink rows R of the interior nodes, D = varBeta P
    MatT rows = MatT::Zero(n - 2, n + 1);
    for (int i = 1; i + 1 < n; ++i) {
      const bl::CurvilinearKinkRow row =
          bl::curvilinearKinkRow(rp.rad, rp.gapCos(i - 1), rp.gapSin(i - 1), rp.gapCos(i), rp.gapSin(i));
      rows(i - 1, i - 1) = row.before;
      rows(i - 1, i) = row.at;
      rows(i - 1, i + 1) = row.after;
      rows(i - 1, n) = row.dKappa;
    }
    VecT dInv(n - 2);
    for (int i = 1; i + 1 < n; ++i)
      dInv(i - 1) = T(1) / (T(rp.varBeta(i)) * P);
    MatT wTilde = MatT::Zero(n + 1, n + 1);
    for (int i = 0; i < n; ++i)
      wTilde(i, i) = rp.circleWeights(i);
    const MatT a = wTilde + rows.transpose() * dInv.asDiagonal() * rows;
    const MatT aInv = a.inverse();
    const MatT kFit = P * kExt.topLeftCorner(n - 2, n - 2);
    const MatT covX = aInv * (wTilde + rows.transpose() * dInv.asDiagonal() * kFit * dInv.asDiagonal() * rows) * aInv;
    const int sel[3] = {m, b, n};
    MatX sigmaRef(3, 3), sigmaCode(3, 3);
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) {
        sigmaRef(r, c) = double(covX(sel[r], sel[c]));
        sigmaCode(r, c) = rp.sigmaC(r, c);
      }
    DenseResult out;
    out.sigmaC = relMax(sigmaCode, sigmaRef);

    // the lever weights of the true kinks of nodes 1 .. n-1 for the direction at b
    auto cross2 = [](T ax, T ay, T bx, T by) { return ax * by - ay * bx; };
    const T sinChord = T(rp.q) * cross2(rp.nvec(0, b), rp.nvec(1, b), rp.nvec(0, m), rp.nvec(1, m));
    VecT omega = VecT::Zero(n - 1), omegaLine = VecT::Zero(n - 1);
    const T ds = T(rp.s(b)) - T(rp.s(m));
    for (int j = m + 1; j < n; ++j) {
      omega(j - 1) = T(rp.q) * cross2(rp.nvec(0, j), rp.nvec(1, j), rp.nvec(0, m), rp.nvec(1, m)) / sinChord;
      omegaLine(j - 1) = (T(rp.s(j)) - T(rp.s(m))) / ds;
    }

    // the line: M_l = diag(w_l) + R_l^T D_l^-1 R_l, straight rows at the fitted abscissae, D_l = varBeta
    MatT rowsL = MatT::Zero(n - 2, n);
    for (int i = 1; i + 1 < n; ++i) {
      const T aa = T(rp.s(i)) - T(rp.s(i - 1)), bb = T(rp.s(i + 1)) - T(rp.s(i));
      rowsL(i - 1, i - 1) = T(1) / aa;
      rowsL(i - 1, i) = -(aa + bb) / (aa * bb);
      rowsL(i - 1, i + 1) = T(1) / bb;
    }
    VecT dInvL(n - 2);
    for (int i = 1; i + 1 < n; ++i)
      dInvL(i - 1) = T(1) / T(rp.varBeta(i));
    const VecT lineWeights = rp.lineWeights.template cast<T>();
    const MatT mL = MatT(lineWeights.asDiagonal()) + rowsL.transpose() * dInvL.asDiagonal() * rowsL;
    const MatT mLInv = mL.inverse();

    // the errors: (eps_c, eps_l, theta_c, theta_l), theta of the nodes 1 .. n-1
    const int nv = 2 * n + 2 * (n - 1);
    MatT noise = MatT::Zero(nv, nv);
    for (int i = 0; i < n; ++i) {
      noise(i, i) = T(1) / T(rp.circleWeights(i));
      noise(n + i, n + i) = T(1) / lineWeights(i);
      noise(i, n + i) = noise(n + i, i) = rp.shared(i);
    }
    noise.block(2 * n, 2 * n, n - 1, n - 1) = P * kExt;
    noise.block(3 * n - 1, 3 * n - 1, n - 1, n - 1) = kExt;
    // the circle state's error: J (x^ - x)_{m,b,n} - g (omega . theta_c), x^ - x = A^-1 W eps_c - A^-1 R^T D^-1 theta
    MatT selC = MatT::Zero(3, n + 1);
    for (int r = 0; r < 3; ++r)
      selC(r, sel[r]) = 1;
    const MatT jc = rp.circleJacobian.template cast<T>();
    MatT ec = MatT::Zero(3, nv);
    ec.block(0, 0, 3, n) = jc * selC * aInv * wTilde.leftCols(n);
    ec.block(0, 2 * n, 3, n - 2) = -jc * selC * aInv * rows.transpose() * dInv.asDiagonal();
    VecT g = VecT::Zero(3);
    g(0) = rp.gPhi;
    ec.block(0, 2 * n, 3, n - 1) -= g * omega.transpose();
    // the line state's own error: G H (u^ - u)_{m,b} - G e1 (omega_l . theta_l)
    MatT selL = MatT::Zero(2, n);
    selL(0, m) = 1;
    selL(1, b) = 1;
    MatT h(2, 2);
    h << -T(1) / ds, T(1) / ds, T(0), T(1);
    const MatT gLine = rp.lineJacobian.template cast<T>();
    const MatT gh = gLine * h;
    MatT el = MatT::Zero(2, nv);
    el.block(0, n, 2, n) = gh * selL * mLInv * MatT(lineWeights.asDiagonal());
    el.block(0, 3 * n - 1, 2, n - 2) = -gh * selL * mLInv * rowsL.transpose() * dInvL.asDiagonal();
    el.block(0, 3 * n - 1, 2, n - 1) -= gLine.col(0) * omegaLine.transpose();
    MatT lmap(5, nv);
    lmap.topRows(3) = ec;
    lmap.bottomRows(2) = el + rp.jac.template cast<T>() * ec;
    const MatT cov5Ref = lmap * noise * lmap.transpose();
    const MatX ref5 = cov5Ref.template cast<double>();
    out.cov5 = relMax(MatX(rp.result.cov), ref5);
    // the same in units of the reference's standard deviations: max |diff_ij| / sqrt(ref_ii ref_jj), and its element
    out.cov5Normalized = 0.;
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j < 5; ++j) {
        const double d = std::abs(rp.result.cov(i, j) - ref5(i, j)) / std::sqrt(ref5(i, i) * ref5(j, j));
        if (d > out.cov5Normalized) {
          out.cov5Normalized = d;
          out.worstI = i;
          out.worstJ = j;
        }
      }
    return out;
  }

  // ---- prepareBrokenLineDataOuter against prepareBrokenLineData, both with the double-precision walk

  // whether the two prepared lanes are bitwise equal; maxRel: the largest relative difference of a scratch element or
  // scalar, at the element firstDiff of the lane layout (-1: a scalar; -2: none)
  struct PreparedComparison {
    bool same;
    double maxRel;
    int firstDiff;
  };

  template <int N>
  PreparedComparison preparedIdentical(const Acc1D& acc,
                                       const ::riemannFit::Matrix3xNd<N>& hits,
                                       const Eigen::Matrix<float, 6, N>& hitsCov,
                                       const ::riemannFit::Vector4d& fastFit,
                                       double bEff,
                                       const bl::FitContext& ctx) {
    std::vector<double> bufA(bl::kFitScratchDoubles<N>, 0.), bufB(bl::kFitScratchDoubles<N>, 0.);
    bl::LaneScratch<N, 1> la(bufA.data(), 0), lb(bufB.data(), 0);
    for (auto* p : {&la.prepared, &lb.prepared}) {
      p->innerXX0 = p->innerD1 = p->innerW1 = p->momentumFactor = p->innerVariance = p->node0True = p->node0Cov = 0.;
    }
    bl::prepareBrokenLineData(acc, hits, hitsCov, fastFit, bEff, la.prepared, la.workspace, ctx);
    bl::OuterTrackEnd end;
    bl::prepareBrokenLineDataOuter<false, false>(
        acc, hits, hitsCov, fastFit, bEff, lb.prepared, lb.workspace, ctx, end);
    PreparedComparison out{true, 0., -2};
    auto compare = [&](double a, double b, int index) {
      if (sameBits(a, b))
        return;
      out.same = false;
      const double rel = std::abs(a - b) / std::max(std::abs(a), std::abs(b));
      if (out.firstDiff == -2 || rel > out.maxRel) {
        out.maxRel = std::max(out.maxRel, rel);
        out.firstDiff = index;
      }
    };
    for (size_t e = 0; e < bufA.size(); ++e)
      compare(bufA[e], bufB[e], int(e));
    const auto& pa = la.prepared;
    const auto& pb = lb.prepared;
    compare(pa.innerXX0, pb.innerXX0, -1);
    compare(pa.innerD1, pb.innerD1, -1);
    compare(pa.innerW1, pb.innerW1, -1);
    compare(pa.momentumFactor, pb.momentumFactor, -1);
    compare(pa.innerVariance, pb.innerVariance, -1);
    compare(pa.node0True, pb.node0True, -1);
    compare(pa.node0Cov, pb.node0Cov, -1);
    out.same = out.same && pa.qCharge == pb.qCharge && pa.failed == pb.failed;
    return out;
  }

  // ---- the single-precision material walk against the double-precision one

  constexpr int kMoments = 6;  // W, S1, S2 and the column sums e, eLnI, eLnRho

  std::array<double, kMoments> momentValues(const bl::SegmentMoments& m) {
    return {m.W, m.S1, m.S2, m.col.e, m.col.eLnI, m.col.eLnRho};
  }

  bool sameMoments(const bl::SegmentMoments& a, const bl::SegmentMoments& b) {
    const auto va = momentValues(a), vb = momentValues(b);
    bool same = sameBits(a.L, b.L);
    for (int k = 0; k < kMoments; ++k)
      same = same && sameBits(va[k], vb[k]);
    return same;
  }

  // |a - ref| / |ref|; 1 for a nonzero a against a zero ref; 0 for the same bits (a NaN of both walks)
  double relDiff(double a, double ref) {
    if (a == ref || sameBits(a, ref))
      return 0.;
    return ref != 0. ? std::abs(a - ref) / std::abs(ref) : 1.;
  }

  // The difference of a moment of the walk against the double-precision walk: relative for W, S1, S2 and e; for the
  // column's logarithmic sums, |difference| / e, the difference of the mean ln(I) and ln(rho_e) that the loss law reads
  // (ln(rho_e) changes sign within the tracker, so that its sum can cancel and a relative difference has no scale).
  double momentDiff(int k, const std::array<double, kMoments>& v, const std::array<double, kMoments>& ref) {
    if (k < 4 || v[k] == ref[k] || sameBits(v[k], ref[k]))
      return relDiff(v[k], ref[k]);
    return ref[3] > 0. ? std::abs(v[k] - ref[k]) / ref[3] : 1.;
  }

  struct WalkStats {
    int chords = 0;
    int lengthEqual = 0;          // the returned L bitwise equal
    int identical = 0;            // every returned value bitwise equal
    int above = 0, aboveUlp = 0;  // chords with a moment that differs by more than kTolWalk
    int aboveOwnUlp = 0;  // chords where the two walks differ by more than kTolWalk and more than the ulp change
    std::array<double, kMoments> worst{}, worstUlp{};
    std::array<double, 2> worstRelLog{};  // the relative difference of eLnI and eLnRho
    double worstAll = 0.;
    std::array<double, 4> worstChord{};  // (r0, z0, r1, z1) of the largest difference of the two walks
  };

  // the neighbouring float of x, away from the other end of the chord
  double outward(double x, double other) {
    const float f = float(x);
    return std::nextafter(
        f, x >= other ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity());
  }

  // The two walks on the chord; and the double-precision walk with the four ends moved outward to their neighbouring
  // floats, which shows how much the moments change with the float resolution of the hit positions.
  void compareWalks(const Acc1D& acc,
                    const blMaterialMap::Map* map,
                    double r0,
                    double z0,
                    double r1,
                    double z1,
                    double path3D,
                    WalkStats& st) {
    const bl::SegmentMoments ref = bl::segmentWalk(acc, map, r0, z0, r1, z1, path3D);
    const bl::SegmentMoments flt = bl::segmentWalkFloat(acc, map, r0, z0, r1, z1, path3D);
    const bl::SegmentMoments ulp =
        bl::segmentWalk(acc, map, outward(r0, r1), outward(z0, z1), outward(r1, r0), outward(z1, z0), path3D);
    ++st.chords;
    st.lengthEqual += sameBits(ref.L, flt.L) ? 1 : 0;
    st.identical += sameMoments(ref, flt) ? 1 : 0;
    const auto vr = momentValues(ref), vf = momentValues(flt), vu = momentValues(ulp);
    double worstHere = 0., worstUlpHere = 0.;
    for (int k = 4; k < kMoments; ++k)
      st.worstRelLog[k - 4] = std::max(st.worstRelLog[k - 4], relDiff(vf[k], vr[k]));
    for (int k = 0; k < kMoments; ++k) {
      const double d = momentDiff(k, vf, vr), du = momentDiff(k, vu, vr);
      st.worst[k] = std::max(st.worst[k], d);
      st.worstUlp[k] = std::max(st.worstUlp[k], du);
      worstHere = std::max(worstHere, d);
      worstUlpHere = std::max(worstUlpHere, du);
    }
    st.above += worstHere > kTolWalk ? 1 : 0;
    st.aboveUlp += worstUlpHere > kTolWalk ? 1 : 0;
    st.aboveOwnUlp += (worstHere > kTolWalk && worstHere > worstUlpHere) ? 1 : 0;
    if (worstHere > st.worstAll) {
      st.worstAll = worstHere;
      st.worstChord = {r0, z0, r1, z1};
    }
  }

  // the full corrected state with the single-precision walk against the state with the double-precision walk
  struct StateStats {
    int cases = 0, compared = 0, failedDiffer = 0;
    std::array<double, 5> worstPar{};  // |difference| / sigma, sigma of the state with the double-precision walk
    double worstPoint = 0.;            // |difference of the point| / sigma(x_T)
    double worstCovDiag = 0.;          // max |dC_ii| / C_ii
    double worstCovRel = 0.;           // max |dC_ij| / |C_ij|
    double worstCovNorm = 0.;          // max |dC_ij| / sqrt(C_ii C_jj)
  };

  using WalkTable = std::map<std::pair<std::string, std::string>, WalkStats>;
  using StateTable = std::map<std::pair<std::string, int>, StateStats>;

  // The case's gaps and beam-line segment with both walks, as materialWithCorrectionsOuter walks them, and the state
  // of fitOuterWithCorrections with each walk.
  template <int N>
  void walkAndStateChecks(const Acc1D& acc,
                          const Maps& maps,
                          const ::riemannFit::Matrix3xNd<N>& hits,
                          const Eigen::Matrix<float, 6, N>& hitsCov,
                          const ::riemannFit::Vector4d& fastFit,
                          double field,
                          const bl::FitContext& ctx,
                          WalkTable& walks,
                          StateStats& states) {
    constexpr int n = N;
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    const blMaterialMap::Map* map = maps.rho.get();
    // the pre-fit arcs of the prepared data, which do not depend on the walk
    std::vector<double> buf(bl::kFitScratchDoubles<N>, kNaN);
    bl::LaneScratch<N, 1> ls(buf.data(), 0);
    const double bEff = bl::outerEffectiveBField(acc, hits, n, fastFit, ctx.bFieldOrigin, ctx.bMap);
    bl::OuterTrackEnd end;
    bl::prepareBrokenLineDataOuter<false, false>(
        acc, hits, hitsCov, fastFit, bEff, ls.prepared, ls.workspace, ctx, end);
    auto rOf = [&](int j) { return std::sqrt(hits(0, j) * hits(0, j) + hits(1, j) * hits(1, j)); };
    WalkStats& gaps = walks[{maps.name, "track gaps"}];
    for (int g = 0; g < n - 1; ++g) {
      const double path = std::abs(ls.prepared.sTotal(g + 1) - ls.prepared.sTotal(g));
      compareWalks(acc, map, rOf(g), hits(2, g), rOf(g + 1), hits(2, g + 1), path, gaps);
    }
    const double slope = -ls.prepared.qCharge / fastFit(3);
    double zPca = 0., path0 = 0.;
    bl::beamlineSegment(acc, hits(2, 0), slope, ls.prepared.sTransverse(0), zPca, path0);
    compareWalks(acc, map, 0., zPca, rOf(0), hits(2, 0), path0, walks[{maps.name, "track beam-line segments"}]);

    std::vector<double> bufD(bl::kFitScratchDoubles<N>, kNaN), bufF(bl::kFitScratchDoubles<N>, kNaN);
    bl::LaneScratch<N, 1> ld(bufD.data(), 0), lf(bufF.data(), 0);
    bl::OuterStateWithCorrections sd, sf;
    bl::fitOuterWithCorrections<false, false>(acc, hits, hitsCov, fastFit, field, ld.prepared, ld.workspace, ctx, sd);
    bl::fitOuterWithCorrections<true, false>(acc, hits, hitsCov, fastFit, field, lf.prepared, lf.workspace, ctx, sf);
    ++states.cases;
    if (sd.failed != sf.failed) {
      ++states.failedDiffer;
      return;
    }
    if (sd.failed)
      return;
    ++states.compared;
    for (int i = 0; i < 5; ++i)
      states.worstPar[i] = std::max(states.worstPar[i], std::abs(sf.par(i) - sd.par(i)) / std::sqrt(sd.cov(i, i)));
    states.worstPoint = std::max(
        states.worstPoint, std::hypot(sf.point(0) - sd.point(0), sf.point(1) - sd.point(1)) / std::sqrt(sd.cov(1, 1)));
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j < 5; ++j) {
        const double d = std::abs(sf.cov(i, j) - sd.cov(i, j));
        states.worstCovRel = std::max(states.worstCovRel, relDiff(sf.cov(i, j), sd.cov(i, j)));
        states.worstCovNorm = std::max(states.worstCovNorm, d / std::sqrt(sd.cov(i, i) * sd.cov(j, j)));
        if (i == j)
          states.worstCovDiag = std::max(states.worstCovDiag, d / sd.cov(i, i));
      }
  }

  // Chords across the lattice, by class.
  void latticeChords(const Acc1D& acc, const Maps& maps, std::mt19937& rng, WalkTable& walks) {
    const blMaterialMap::Map* map = maps.rho.get();
    constexpr double kRMax = blMaterialMap::kNR * double(blMaterialMap::kDR), kZMax = blMaterialMap::kZMAX;
    constexpr double kInf = std::numeric_limits<double>::infinity(), kNaN = std::numeric_limits<double>::quiet_NaN();
    std::uniform_real_distribution<double> uni(0., 1.);
    auto rIn = [&] { return kRMax * uni(rng); };
    auto zIn = [&] { return kZMax * (2. * uni(rng) - 1.); };
    // the 3-D path: none for half of the chords, the chord's length times a factor in [1, 3] for the others
    auto path3D = [&](double r0, double z0, double r1, double z1) {
      return uni(rng) < 0.5 ? 0. : std::hypot(r1 - r0, z1 - z0) * (1. + 2. * uni(rng));
    };
    auto walk = [&](const char* cls, double r0, double z0, double r1, double z1) {
      compareWalks(acc, map, r0, z0, r1, z1, path3D(r0, z0, r1, z1), walks[{maps.name, cls}]);
    };
    auto inBox = [&](double r, double z) { return r >= 0. && r < kRMax && std::abs(z) <= kZMax; };
    for (int i = 0; i < 20000; ++i)
      walk("random, ends inside", rIn(), zIn(), rIn(), zIn());
    for (int i = 0; i < 20000;) {
      const double r0 = rIn(), z0 = zIn(), len = 40. * uni(rng), a = 2. * M_PI * uni(rng);
      const double r1 = r0 + len * std::cos(a), z1 = z0 + len * std::sin(a);
      if (!inBox(r1, z1))
        continue;
      walk("up to 40 cm, inside", r0, z0, r1, z1);
      ++i;
    }
    for (int i = 0; i < 5000;) {
      const double z0 = 30. * uni(rng) - 15., r1 = 2. + 118. * uni(rng), z1 = z0 + r1 * (8. * uni(rng) - 4.);
      if (!inBox(r1, z1))
        continue;
      walk("from the beam line", 0., z0, r1, z1);
      ++i;
    }
    for (int i = 0; i < 5000; ++i) {
      const double r0 = rIn(), z0 = zIn(), r1 = 200. * uni(rng), z1 = 400. * (2. * uni(rng) - 1.);
      walk("leaving the box", r0, z0, r1, z1);
    }
    std::uniform_int_distribution<int> ir(0, blMaterialMap::kNR), iz(0, blMaterialMap::kNZ), step(1, 60);
    for (int i = 0; i < 2000; ++i) {
      const double r = ir(rng) * double(blMaterialMap::kDR), z = iz(rng) * double(blMaterialMap::kDZ) - kZMax;
      walk("along cell boundaries", r, zIn(), r, zIn());
      walk("along cell boundaries", rIn(), z, rIn(), z);
      // a diagonal of the cells from a corner, inside the box
      const int m = step(rng), sign = uni(rng) < 0.5 ? 1 : -1;
      const int i0 = ir(rng) % (blMaterialMap::kNR - m), j0 = m + iz(rng) % (blMaterialMap::kNZ - 2 * m);
      walk("through cell corners",
           i0 * double(blMaterialMap::kDR),
           j0 * double(blMaterialMap::kDZ) - kZMax,
           (i0 + m) * double(blMaterialMap::kDR),
           (j0 + sign * m) * double(blMaterialMap::kDZ) - kZMax);
    }
    for (int i = 0; i < 1000; ++i) {
      const double r = rIn(), z = zIn();
      walk("zero length", r, z, r, z);
    }
    const double specials[3] = {kNaN, kInf, -kInf};
    for (int i = 0; i < 1000; ++i) {
      double ends[4] = {rIn(), zIn(), rIn(), zIn()};
      ends[i % 4] = specials[(i / 4) % 3];
      if (i % 3 == 0)
        ends[(i + 1) % 4] = specials[(i / 12) % 3];
      walk("a non-finite end", ends[0], ends[1], ends[2], ends[3]);
    }
  }

  // ---- the precomputed material walk against the walk inside the fit

  struct PrecomputedStats {
    int gaps = 0, gapsEqual = 0, gapsRawEqual = 0;  // rescaled / unscaled moments bitwise equal to the walk's
    double worstGap = 0.;                           // the largest relative difference of a gap's moment
    int chords = 0, chordsEqual = 0;                // chords across the lattice, rescaled moments bitwise equal
    double worstChord = 0.;
    int cases = 0, failedDiffer = 0, statesEqual = 0, storedEqual = 0;
    std::array<double, 5> worstPar{};  // |difference| / sigma of the state with the walk inside the fit
    double worstPoint = 0.;            // |difference of the point| / sigma(x_T)
    double worstCovRel = 0.;           // max |dC_ij| / |C_ij|
  };
  using PrecomputedTable = std::map<std::pair<std::string, int>, PrecomputedStats>;

  // The moments of every gap of the fit of fitHits as the gap kernels compute them (lst::fitGapMoments).
  template <int N>
  std::vector<double> precomputedGaps(const Acc1D& acc,
                                      const std::vector<::lst::FitHit>& fitHits,
                                      const ::lst::FitCorrectionMaps& fitMaps) {
    std::vector<double> gaps(bl::kGapMomentsDoubles * (N - 1), std::numeric_limits<double>::quiet_NaN());
    for (uint32_t g = 0; g + 1 < uint32_t(N); ++g)
      ALPAKA_ACCELERATOR_NAMESPACE::lst::fitGapMoments(
          acc, fitHits.data(), g, fitMaps, gaps.data() + bl::kGapMomentsDoubles * g);
    return gaps;
  }

  // the largest relative difference of the moments, 0 for the same bits
  double worstMomentDiff(const bl::SegmentMoments& a, const bl::SegmentMoments& b) {
    double worst = relDiff(a.L, b.L);
    const auto va = momentValues(a), vb = momentValues(b);
    for (int k = 0; k < kMoments; ++k)
      worst = std::max(worst, relDiff(va[k], vb[k]));
    return worst;
  }

  // The case's gaps from the precomputed moments against the double-precision walk of materialWithCorrectionsOuter
  // (the same chords and 3-D paths), and the state of fitOuterWithCorrections and of lst::fitState with the
  // precomputed moments against the state with the walk inside the fit.
  template <int N>
  void precomputedChecks(const Acc1D& acc,
                         const Maps& maps,
                         const std::vector<::lst::FitHit>& fitHits,
                         const ::riemannFit::Matrix3xNd<N>& hits,
                         const Eigen::Matrix<float, 6, N>& hitsCov,
                         const ::riemannFit::Vector4d& fastFit,
                         double field,
                         const ::lst::FitCorrectionMaps& fitMaps,
                         PrecomputedStats& st) {
    constexpr int n = N;
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    const blMaterialMap::Map* map = maps.rho.get();
    const bl::FitContext ctx{true, fitMaps.rhoMap, fitMaps.bMap, fitMaps.bFieldOrigin};
    const std::vector<double> gaps = precomputedGaps<N>(acc, fitHits, fitMaps);
    // the gaps, with the 3-D paths of the prepared data
    std::vector<double> buf(bl::kFitScratchDoubles<N>, kNaN);
    bl::LaneScratch<N, 1> ls(buf.data(), 0);
    const double bEff = bl::outerEffectiveBField(acc, hits, n, fastFit, ctx.bFieldOrigin, ctx.bMap);
    bl::OuterTrackEnd end;
    bl::prepareBrokenLineDataOuter<false, false>(
        acc, hits, hitsCov, fastFit, bEff, ls.prepared, ls.workspace, ctx, end);
    auto rOf = [&](int j) { return std::sqrt(hits(0, j) * hits(0, j) + hits(1, j) * hits(1, j)); };
    for (int g = 0; g < n - 1; ++g) {
      const double path = std::abs(ls.prepared.sTotal(g + 1) - ls.prepared.sTotal(g));
      const bl::SegmentMoments walked = bl::segmentWalk(acc, map, rOf(g), hits(2, g), rOf(g + 1), hits(2, g + 1), path);
      const bl::SegmentMoments raw = bl::segmentWalk(acc, map, rOf(g), hits(2, g), rOf(g + 1), hits(2, g + 1), 0.);
      const bl::SegmentMoments stored = bl::rescaledGapMoments(gaps.data() + bl::kGapMomentsDoubles * g, path);
      const bl::SegmentMoments storedRaw = bl::rescaledGapMoments(gaps.data() + bl::kGapMomentsDoubles * g, 0.);
      ++st.gaps;
      st.gapsEqual += sameMoments(stored, walked) ? 1 : 0;
      st.gapsRawEqual += sameMoments(storedRaw, raw) ? 1 : 0;
      st.worstGap = std::max({st.worstGap, worstMomentDiff(stored, walked), worstMomentDiff(storedRaw, raw)});
    }
    // the state
    std::vector<double> bufI(bl::kFitScratchDoubles<N>, kNaN), bufP(bl::kFitScratchDoubles<N>, kNaN);
    bl::LaneScratch<N, 1> li(bufI.data(), 0), lp(bufP.data(), 0);
    bl::OuterStateWithCorrections si, sp;
    bl::fitOuterWithCorrections<false, false>(acc, hits, hitsCov, fastFit, field, li.prepared, li.workspace, ctx, si);
    bl::fitOuterWithCorrections<false, true>(
        acc, hits, hitsCov, fastFit, field, lp.prepared, lp.workspace, ctx, sp, gaps.data());
    ++st.cases;
    bool equal = si.failed == sp.failed && si.mRef == sp.mRef && si.qCharge == sp.qCharge &&
                 sameBits(si.point(0), sp.point(0)) && sameBits(si.point(1), sp.point(1));
    for (int i = 0; i < 5; ++i) {
      equal = equal && sameBits(si.par(i), sp.par(i));
      for (int j = 0; j < 5; ++j)
        equal = equal && sameBits(si.cov(i, j), sp.cov(i, j));
    }
    st.statesEqual += equal ? 1 : 0;
    if (si.failed != sp.failed) {
      ++st.failedDiffer;
    } else if (!si.failed) {
      for (int i = 0; i < 5; ++i)
        st.worstPar[i] = std::max(st.worstPar[i], std::abs(sp.par(i) - si.par(i)) / std::sqrt(si.cov(i, i)));
      st.worstPoint = std::max(
          st.worstPoint, std::hypot(sp.point(0) - si.point(0), sp.point(1) - si.point(1)) / std::sqrt(si.cov(1, 1)));
      for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j)
          st.worstCovRel = std::max(st.worstCovRel, relDiff(sp.cov(i, j), si.cov(i, j)));
    }
    ::lst::FittedState storedI{}, storedP{};
    std::vector<double> b1(bl::kFitScratchDoubles<N>, kNaN), b2(bl::kFitScratchDoubles<N>, kNaN);
    ALPAKA_ACCELERATOR_NAMESPACE::lst::fitState<N, 1, true, false>(
        acc, fitHits.data(), kBFieldF, storedI, b1.data(), 0, fitMaps);
    ALPAKA_ACCELERATOR_NAMESPACE::lst::fitState<N, 1, true, true>(
        acc, fitHits.data(), kBFieldF, storedP, b2.data(), 0, fitMaps, gaps.data());
    bool storedEqual = sameState(storedI, storedP);
    for (int k = 0; k < 6; ++k)
      storedEqual = storedEqual && sameBits(storedI.covCircleLine[k], storedP.covCircleLine[k]);
    st.storedEqual += storedEqual ? 1 : 0;
  }

  // Chords across the lattice: the moments of outerGapMoments rescaled by rescaledGapMoments against segmentWalk with
  // the same 3-D path, on hits placed at the chords' radii (random azimuths), including 3-D paths of zero, chords of
  // zero length and chords with a non-finite end.
  void precomputedChords(const Acc1D& acc, const Maps& maps, std::mt19937& rng, PrecomputedStats& st) {
    const blMaterialMap::Map* map = maps.rho.get();
    constexpr double kRMax = blMaterialMap::kNR * double(blMaterialMap::kDR), kZMax = blMaterialMap::kZMAX;
    constexpr double kInf = std::numeric_limits<double>::infinity(), kNaN = std::numeric_limits<double>::quiet_NaN();
    std::uniform_real_distribution<double> uni(0., 1.);
    auto chord = [&](double x0, double y0, double z0, double x1, double y1, double z1) {
      const double r0 = std::sqrt(x0 * x0 + y0 * y0), r1 = std::sqrt(x1 * x1 + y1 * y1);
      const double path3D = uni(rng) < 0.25 ? 0. : std::hypot(r1 - r0, z1 - z0) * (1. + 2. * uni(rng));
      double stored[bl::kGapMomentsDoubles];
      bl::outerGapMoments(acc, map, x0, y0, z0, x1, y1, z1, stored);
      const bl::SegmentMoments a = bl::rescaledGapMoments(stored, path3D);
      const bl::SegmentMoments b = bl::segmentWalk(acc, map, r0, z0, r1, z1, path3D);
      ++st.chords;
      st.chordsEqual += sameMoments(a, b) ? 1 : 0;
      st.worstChord = std::max(st.worstChord, worstMomentDiff(a, b));
    };
    auto hit = [&](double r, double& x, double& y) {
      const double phi = 2. * M_PI * uni(rng);
      x = r * std::cos(phi);
      y = r * std::sin(phi);
    };
    for (int i = 0; i < 20000; ++i) {
      double x0, y0, x1, y1;
      hit(kRMax * uni(rng), x0, y0);
      hit(kRMax * uni(rng), x1, y1);
      chord(x0, y0, kZMax * (2. * uni(rng) - 1.), x1, y1, kZMax * (2. * uni(rng) - 1.));
    }
    for (int i = 0; i < 1000; ++i) {
      double x0, y0;
      hit(kRMax * uni(rng), x0, y0);
      const double z0 = kZMax * (2. * uni(rng) - 1.);
      chord(x0, y0, z0, x0, y0, z0);
    }
    const double specials[3] = {kNaN, kInf, -kInf};
    for (int i = 0; i < 600; ++i) {
      double ends[6];
      hit(kRMax * uni(rng), ends[0], ends[1]);
      hit(kRMax * uni(rng), ends[3], ends[4]);
      ends[2] = kZMax * (2. * uni(rng) - 1.);
      ends[5] = kZMax * (2. * uni(rng) - 1.);
      ends[i % 6] = specials[(i / 6) % 3];
      chord(ends[0], ends[1], ends[2], ends[3], ends[4], ends[5]);
    }
  }

  // ---- statistics

  struct Group {
    int cases = 0;
    int ok = 0, failed = 0, otherStatus = 0;
    int refNodeOk = 0;
    int replayEqual = 0;
    int storedEqual = 0;
    int preparedEqual = 0;
    int offEqual = 0, offEqualWithMaps = 0, offZeroCircleLine = 0;
    double preparedMaxRel = 0.;
    int preparedWorstElement = -2;
    int denseCases = 0;
    double worstSigmaC = 0., worstCov5 = 0.;
    double worstSigmaCExt = 0., worstCov5Ext = 0.;
    double worstCov5Normalized = 0.;
    double worstCancellation = 0.;
    int worstElement = 0;
    double worstReplay = 0.;
    double cornerCaseCircleLine = 0.;  // the largest |correlation| circle-line in the stored states
  };

  template <int N>
  void runCase(const Acc1D& acc,
               const Maps& maps,
               const std::vector<double>& radii,
               double pt,
               int q,
               double phi0,
               double cot,
               bool noiseless,
               std::mt19937& rng,
               Group& group,
               WalkTable& walks,
               StateStats& states,
               PrecomputedStats& precomputed) {
    std::vector<::lst::FitHit> fitHits;
    makeHits(radii, pt, q, phi0, cot, noiseless, rng, fitHits);
    ::riemannFit::Matrix3xNd<N> hits;
    Eigen::Matrix<float, 6, N> hitsCov;
    for (int i = 0; i < N; ++i) {
      hits(0, i) = fitHits[i].x;
      hits(1, i) = fitHits[i].y;
      hits(2, i) = fitHits[i].z;
      for (int k = 0; k < 6; ++k)
        hitsCov(k, i) = fitHits[i].cov[k];
    }
    const double field = kBFieldF;
    ::riemannFit::Vector4d fastFit;
    bl::fastFit(acc, hits, fastFit);
    const ::lst::FitCorrectionMaps fitMaps{maps.rho.get(), maps.field.get(), field};
    const bl::FitContext ctx{true, fitMaps.rhoMap, fitMaps.bMap, fitMaps.bFieldOrigin};
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    ++group.cases;

    // the corrected fit: fitOuterWithCorrections directly, its replay, and lst::fitState; the moments of the gaps as
    // the gap kernels precompute them, read by the fits only with brokenline::kOuterPrecomputedWalk
    const std::vector<double> gaps = precomputedGaps<N>(acc, fitHits, fitMaps);
    std::vector<double> buf(bl::kFitScratchDoubles<N>, kNaN);
    bl::LaneScratch<N, 1> ls(buf.data(), 0);
    bl::OuterStateWithCorrections direct;
    bl::fitOuterWithCorrections(
        acc, hits, hitsCov, fastFit, field, ls.prepared, ls.workspace, ctx, direct, gaps.data());
    Replay<N> rp;
    replay<N>(acc, hits, hitsCov, fastFit, field, ctx, rp);
    bool replayEqual = direct.failed == rp.result.failed && direct.mRef == rp.result.mRef;
    double worstReplay = 0.;
    for (int i = 0; i < 5; ++i) {
      replayEqual = replayEqual && sameBits(direct.par(i), rp.result.par(i));
      worstReplay =
          std::max(worstReplay, std::abs(direct.par(i) - rp.result.par(i)) / std::max(std::abs(direct.par(i)), 1e-300));
      for (int j = 0; j < 5; ++j) {
        replayEqual = replayEqual && sameBits(direct.cov(i, j), rp.result.cov(i, j));
        worstReplay =
            std::max(worstReplay,
                     std::abs(direct.cov(i, j) - rp.result.cov(i, j)) / std::max(std::abs(direct.cov(i, j)), 1e-300));
      }
    }
    replayEqual =
        replayEqual && sameBits(direct.point(0), rp.result.point(0)) && sameBits(direct.point(1), rp.result.point(1));
    group.replayEqual += replayEqual ? 1 : 0;
    group.worstReplay = std::max(group.worstReplay, worstReplay);
    group.refNodeOk += (direct.mRef == N - 2) ? 1 : 0;

    ::lst::FittedState stored{};
    std::vector<double> bufF(bl::kFitScratchDoubles<N>, kNaN);
    ALPAKA_ACCELERATOR_NAMESPACE::lst::fitState<N, 1, true>(
        acc, fitHits.data(), kBFieldF, stored, bufF.data(), 0, fitMaps, gaps.data());
    const auto status = static_cast<::lst::SeedStateStatus>(stored.status);
    if (status == ::lst::SeedStateStatus::kOk)
      ++group.ok;
    else if (status == ::lst::SeedStateStatus::kFitFailed)
      ++group.failed;
    else
      ++group.otherStatus;
    if (status == ::lst::SeedStateStatus::kOk) {
      const float expect[21] = {float(direct.point(0)),  float(direct.point(1)),
                                float(direct.par(4)),    float(cms::alpakatools::reducePhiRange(acc, direct.par(0))),
                                float(direct.par(3)),    float(direct.par(2)),
                                float(direct.cov(0, 0)), float(direct.cov(0, 1)),
                                float(direct.cov(1, 1)), float(direct.cov(0, 2)),
                                float(direct.cov(1, 2)), float(direct.cov(2, 2)),
                                float(direct.cov(3, 3)), float(direct.cov(3, 4)),
                                float(direct.cov(4, 4)), float(direct.cov(0, 3)),
                                float(direct.cov(0, 4)), float(direct.cov(1, 3)),
                                float(direct.cov(1, 4)), float(direct.cov(2, 3)),
                                float(direct.cov(2, 4))};
      const auto got15 = rowFloats(stored.row);
      bool equal = true;
      for (int k = 0; k < 15; ++k)
        equal = equal && sameBits(got15[k], expect[k]);
      for (int k = 0; k < 6; ++k)
        equal = equal && sameBits(stored.covCircleLine[k], expect[15 + k]);
      group.storedEqual += equal ? 1 : 0;
      // the largest circle-line correlation
      for (int i = 0; i < 3; ++i)
        for (int j = 3; j < 5; ++j) {
          const double c = direct.cov(i, j) / std::sqrt(direct.cov(i, i) * direct.cov(j, j));
          if (std::isfinite(c))
            group.cornerCaseCircleLine = std::max(group.cornerCaseCircleLine, std::abs(c));
        }
    }

    // the dense reference, for the fits that did not fail
    if (!direct.failed) {
      const DenseResult dense = denseCheck<double, N>(acc, maps.rho.get(), hits, fastFit, rp);
      const DenseResult denseExt = denseCheck<long double, N>(acc, maps.rho.get(), hits, fastFit, rp);
      ++group.denseCases;
      group.worstSigmaC = std::max(group.worstSigmaC, dense.sigmaC);
      group.worstCov5 = std::max(group.worstCov5, dense.cov5);
      group.worstSigmaCExt = std::max(group.worstSigmaCExt, denseExt.sigmaC);
      group.worstCov5Ext = std::max(group.worstCov5Ext, denseExt.cov5);
      group.worstCancellation = std::max(group.worstCancellation, rp.lineCancellation);
      if (denseExt.cov5Normalized > group.worstCov5Normalized) {
        group.worstCov5Normalized = denseExt.cov5Normalized;
        group.worstElement = 10 * denseExt.worstI + denseExt.worstJ;
      }
    }

    // the single-precision walk against the double-precision walk: the case's chords and its state
    walkAndStateChecks<N>(acc, maps, hits, hitsCov, fastFit, field, ctx, walks, states);

    // the precomputed walk against the walk inside the fit
    precomputedChecks<N>(acc, maps, fitHits, hits, hitsCov, fastFit, field, fitMaps, precomputed);

    // the prepared data of the variant
    const PreparedComparison prepared = preparedIdentical<N>(acc, hits, hitsCov, fastFit, rp.bEff, ctx);
    group.preparedEqual += prepared.same ? 1 : 0;
    if (!prepared.same && prepared.maxRel >= group.preparedMaxRel) {
      group.preparedMaxRel = prepared.maxRel;
      group.preparedWorstElement = prepared.firstDiff;
    }

    // the off path
    ::lst::FittedState offNow{}, offBefore{}, offMaps{};
    std::vector<double> b1(bl::kFitScratchDoubles<N>, kNaN), b2(bl::kFitScratchDoubles<N>, kNaN),
        b3(bl::kFitScratchDoubles<N>, kNaN);
    ALPAKA_ACCELERATOR_NAMESPACE::lst::fitState<N, 1>(acc, fitHits.data(), kBFieldF, offNow, b1.data(), 0);
    fitStateBefore<N, 1>(acc, fitHits.data(), kBFieldF, offBefore, b2.data(), 0);
    ALPAKA_ACCELERATOR_NAMESPACE::lst::fitState<N, 1, false>(
        acc, fitHits.data(), kBFieldF, offMaps, b3.data(), 0, fitMaps);
    group.offEqual += sameState(offNow, offBefore) ? 1 : 0;
    group.offEqualWithMaps += sameState(offMaps, offBefore) ? 1 : 0;
    bool zero = true;
    for (int k = 0; k < 6; ++k)
      zero = zero && offNow.covCircleLine[k] == 0.f && offMaps.covCircleLine[k] == 0.f;
    group.offZeroCircleLine += zero ? 1 : 0;
  }

  using Groups = std::map<std::pair<std::string, int>, Group>;

  // The same helices on a map, with only the comparison of the two walks.
  template <int N>
  void runWalkCase(const Acc1D& acc,
                   const Maps& maps,
                   const std::vector<double>& radii,
                   double pt,
                   int q,
                   double phi0,
                   double cot,
                   bool noiseless,
                   std::mt19937& rng,
                   WalkTable& walks,
                   StateStats& states,
                   PrecomputedStats& precomputed) {
    std::vector<::lst::FitHit> fitHits;
    makeHits(radii, pt, q, phi0, cot, noiseless, rng, fitHits);
    ::riemannFit::Matrix3xNd<N> hits;
    Eigen::Matrix<float, 6, N> hitsCov;
    for (int i = 0; i < N; ++i) {
      hits(0, i) = fitHits[i].x;
      hits(1, i) = fitHits[i].y;
      hits(2, i) = fitHits[i].z;
      for (int k = 0; k < 6; ++k)
        hitsCov(k, i) = fitHits[i].cov[k];
    }
    const double field = kBFieldF;
    ::riemannFit::Vector4d fastFit;
    bl::fastFit(acc, hits, fastFit);
    const bl::FitContext ctx{true, maps.rho.get(), maps.field.get(), field};
    walkAndStateChecks<N>(acc, maps, hits, hitsCov, fastFit, field, ctx, walks, states);
    const ::lst::FitCorrectionMaps fitMaps{maps.rho.get(), maps.field.get(), field};
    precomputedChecks<N>(acc, maps, fitHits, hits, hitsCov, fastFit, field, fitMaps, precomputed);
  }

  struct CheckKernel {
    ALPAKA_FN_ACC void operator()(const Acc1D& acc,
                                  const Maps* allMaps,
                                  int nMaps,
                                  const Maps* walkOnlyMaps,
                                  int nWalkOnlyMaps,
                                  Groups* groups,
                                  WalkTable* walks,
                                  StateTable* states,
                                  PrecomputedTable* precomputed) const {
      std::mt19937 rng(20261122);
      const std::vector<double> radii3 = {3.0, 6.8, 10.9};
      const std::vector<double> radii5 = {3.0, 6.8, 10.9, 16.0, 23.5};
      const std::vector<double> radii8 = {3.0, 6.8, 10.9, 16.0, 36.0, 36.16, 51.0, 51.16};
      const std::vector<double> radii14 = {
          3.0, 6.8, 10.9, 16.0, 23.0, 23.16, 36.0, 36.16, 51.0, 51.16, 68.0, 68.16, 87.0, 87.16};
      const double pts[3] = {0.9, 2.5, 10.};
      const double phis[3] = {0.3, 2.6, -1.7};
      const double cots[3] = {0.4, -1.3, 2.2};
      for (int im = 0; im < nMaps; ++im) {
        const Maps& maps = allMaps[im];
        for (int smear = 0; smear <= kSmearings; ++smear) {
          const bool noiseless = smear == 0;
          for (int q : {+1, -1})
            for (double pt : pts)
              for (int a = 0; a < 3; ++a) {
                runCase<3>(acc,
                           maps,
                           radii3,
                           pt,
                           q,
                           phis[a],
                           cots[a],
                           noiseless,
                           rng,
                           (*groups)[{maps.name, 3}],
                           *walks,
                           (*states)[{maps.name, 3}],
                           (*precomputed)[{maps.name, 3}]);
                runCase<5>(acc,
                           maps,
                           radii5,
                           pt,
                           q,
                           phis[a],
                           cots[a],
                           noiseless,
                           rng,
                           (*groups)[{maps.name, 5}],
                           *walks,
                           (*states)[{maps.name, 5}],
                           (*precomputed)[{maps.name, 5}]);
                runCase<8>(acc,
                           maps,
                           radii8,
                           pt,
                           q,
                           phis[a],
                           cots[a],
                           noiseless,
                           rng,
                           (*groups)[{maps.name, 8}],
                           *walks,
                           (*states)[{maps.name, 8}],
                           (*precomputed)[{maps.name, 8}]);
                runCase<14>(acc,
                            maps,
                            radii14,
                            pt,
                            q,
                            phis[a],
                            cots[a],
                            noiseless,
                            rng,
                            (*groups)[{maps.name, 14}],
                            *walks,
                            (*states)[{maps.name, 14}],
                            (*precomputed)[{maps.name, 14}]);
              }
        }
      }
      // the maps that only enter the comparison of the two walks, with the same helices
      for (int im = 0; im < nWalkOnlyMaps; ++im) {
        const Maps& maps = walkOnlyMaps[im];
        for (int smear = 0; smear <= kSmearings; ++smear) {
          const bool noiseless = smear == 0;
          for (int q : {+1, -1})
            for (double pt : pts)
              for (int a = 0; a < 3; ++a) {
                runWalkCase<3>(
                    acc, maps, radii3, pt, q, phis[a], cots[a], noiseless, rng, *walks, (*states)[{maps.name, 3}], (*precomputed)[{maps.name, 3}]);
                runWalkCase<5>(
                    acc, maps, radii5, pt, q, phis[a], cots[a], noiseless, rng, *walks, (*states)[{maps.name, 5}], (*precomputed)[{maps.name, 5}]);
                runWalkCase<8>(
                    acc, maps, radii8, pt, q, phis[a], cots[a], noiseless, rng, *walks, (*states)[{maps.name, 8}], (*precomputed)[{maps.name, 8}]);
                runWalkCase<14>(
                    acc, maps, radii14, pt, q, phis[a], cots[a], noiseless, rng, *walks, (*states)[{maps.name, 14}], (*precomputed)[{maps.name, 14}]);
              }
        }
      }
      // chords across the lattice
      std::mt19937 chordRng(20261123);
      for (int im = 0; im < nMaps; ++im)
        latticeChords(acc, allMaps[im], chordRng, *walks);
      for (int im = 0; im < nWalkOnlyMaps; ++im)
        latticeChords(acc, walkOnlyMaps[im], chordRng, *walks);
      // chords across the lattice, precomputed against walked
      std::mt19937 precomputedRng(20261124);
      for (int im = 0; im < nMaps; ++im)
        precomputedChords(acc, allMaps[im], precomputedRng, (*precomputed)[{allMaps[im].name, 0}]);
      for (int im = 0; im < nWalkOnlyMaps; ++im)
        precomputedChords(acc, walkOnlyMaps[im], precomputedRng, (*precomputed)[{walkOnlyMaps[im].name, 0}]);
    }
  };

  // ---- the outer-tracker strip rules: brokenline::outerStripRules and fitOuterWithCorrectionsAndStripRules

  using StripRecords = ::lst::StripRuleRecords<14>;
  constexpr double kStripSig2m = 26.e-4 * 26.e-4;           // cm^2, the precise coordinate of a 2S strip
  constexpr double kStripSig2s = 1.44 * 1.44;               // cm^2, 5 cm / sqrt(12) along the strip
  constexpr double kSensorSpacing = 0.18;                   // cm, the two sensors of a module along z
  constexpr double kFirstModuleZ = 40., kModuleStep = 13.;  // cm, |z| of the inner sensor of module k: first + k step
  constexpr double kTolMovedToTruth = 1e-6;  // cm, a noiseless hit after the coarse-coordinate rule from its crossing
  constexpr int kStripToys = 10000;          // smeared tracks per configuration of the covariance report
  // The noiseless check of the state's own point: the last hit displaced along its strip by kLastHitOffset (cm, about
  // 0.6 of the half strip), the other nodes with strips of kShortStripSig2s along E (cm^2, pixel-like), so that the
  // line through them is exact and the last hit's own weight in the line negligible; the tolerance of the state's
  // distance from the true helix at its own point (cm), against cot(theta) times the arc difference, of the order of
  // the displacement (centimetres), for a state whose z is evaluated at another arc than its point's, and above the
  // noiseless states' distance from the helix that the fit's energy-loss model of the uniform map gives (below 1e-2 cm)
  constexpr double kLastHitOffset = 1.5;
  constexpr double kShortStripSig2s = 0.01 * 0.01;
  constexpr double kTolStateOnHelix = 1e-2;

  // The crossing of a helix with one sensor of an endcap-like module: the true point, the measured hit (the truth moved
  // along the strip E to the strip centre and smeared along the precise axis M, or the truth when noiseless), and the
  // module's axes: E radial at the azimuth of the crossing with the module's inner sensor, M = z x E.
  struct EndcapCrossing {
    double truth[3], hit[3], m[3], e[3];
  };

  // the crossings of a helix (helixAt) with the two sensors of nModules modules, inner then outer sensor per module
  std::vector<EndcapCrossing> endcapCrossings(
      int nModules, double pt, int q, double phi0, double cot, bool smear, std::mt19937& rng) {
    const double radius = pt / double(kBFieldF);
    const double halfStrip = std::sqrt(3. * kStripSig2s);
    std::uniform_real_distribution<double> strip(-halfStrip, halfStrip);
    std::normal_distribution<double> gaus(0., 1.);
    std::vector<EndcapCrossing> out;
    for (int k = 0; k < nModules; ++k) {
      double e[3] = {0., 0., 0.};
      for (int sensor = 0; sensor < 2; ++sensor) {
        const double z = std::copysign(kFirstModuleZ + kModuleStep * k + kSensorSpacing * sensor, cot);
        const double s = (z - 0.5) / cot;  // helixAt starts at z0 = 0.5
        EndcapCrossing c;
        helixAt(s, radius, q, phi0, cot, c.truth[0], c.truth[1], c.truth[2]);
        if (sensor == 0) {
          const double r = std::hypot(c.truth[0], c.truth[1]);
          e[0] = c.truth[0] / r;
          e[1] = c.truth[1] / r;
        }
        c.e[0] = e[0];
        c.e[1] = e[1];
        c.e[2] = 0.;
        c.m[0] = -e[1];
        c.m[1] = e[0];
        c.m[2] = 0.;
        const double alongE = smear ? strip(rng) : 0., alongM = smear ? std::sqrt(kStripSig2m) * gaus(rng) : 0.;
        for (int j = 0; j < 3; ++j)
          c.hit[j] = c.truth[j] + alongE * c.e[j] + alongM * c.m[j];
        out.push_back(c);
      }
    }
    return out;
  }

  // the helix of a case (helixAt), to compare a state with the truth at its own point
  struct TrueHelix {
    double radius, phi0, cot;
    int q;
  };

  // The distance of a state from the true helix at the state's own point P: the closest point of the helix's
  // transverse circle to P, on the turn nearest to the transverse arc sNear; dT = |P - centre| - radius, dz = z_e minus
  // the helix's z there, dPhi = phi_e minus the helix's direction there.
  struct HelixResidual {
    double dT, dz, dPhi;
  };
  HelixResidual helixResidual(const bl::OuterStateWithCorrections& state, TrueHelix const& h, double sNear) {
    double x0, y0, z0;
    helixAt(0., h.radius, h.q, h.phi0, h.cot, x0, y0, z0);
    // x - xc = -(R/q) sin(phi), y - yc = (R/q) cos(phi), with phi the direction at the transverse arc s
    const double xc = x0 + (h.radius / h.q) * std::sin(h.phi0), yc = y0 - (h.radius / h.q) * std::cos(h.phi0);
    const double dx = state.point(0) - xc, dy = state.point(1) - yc;
    const double phi = std::atan2(-h.q * dx, h.q * dy);
    double s = (h.phi0 - phi) * h.radius / h.q;
    const double turn = 2. * M_PI * h.radius;
    s += std::round((sNear - s) / turn) * turn;
    return {
        std::hypot(dx, dy) - h.radius, state.par(4) - (z0 + h.cot * s), std::remainder(state.par(0) - phi, 2. * M_PI)};
  }

  // The fit nodes of the crossings: every sensor a node without partners (bothSensors), or one node per module with
  // the other sensor as its partner, the inner sensor the node except in the outermost module (of 2S modules, whose
  // strips are equally long), so that the last node is the outermost hit.
  struct StripLayout {
    std::vector<EndcapCrossing> nodes;
    std::vector<int> partner;  // per node: the index in partners, or -1
    std::vector<EndcapCrossing> partners;
  };
  StripLayout stripLayout(std::vector<EndcapCrossing> const& crossings, bool bothSensors) {
    StripLayout layout;
    const int nModules = crossings.size() / 2;
    for (int k = 0; k < nModules; ++k) {
      if (bothSensors) {
        layout.nodes.push_back(crossings[2 * k]);
        layout.partner.push_back(-1);
        layout.nodes.push_back(crossings[2 * k + 1]);
        layout.partner.push_back(-1);
        continue;
      }
      const bool outermost = k == nModules - 1;
      layout.nodes.push_back(crossings[2 * k + (outermost ? 1 : 0)]);
      layout.partner.push_back(layout.partners.size());
      layout.partners.push_back(crossings[2 * k + (outermost ? 0 : 1)]);
    }
    return layout;
  }

  // The hits (double), their covariances sigma_m^2 M M^T + sigma_s^2 E E^T (float), the fit hits of lst::fitState and
  // the strip-rule records of a layout; with active false the records are zero, so that no rule acts. sig2sInner:
  // sigma_s^2 of every node but the last.
  template <int N>
  void stripInputs(StripLayout const& layout,
                   bool active,
                   ::riemannFit::Matrix3xNd<N>& hits,
                   Eigen::Matrix<float, 6, N>& hitsCov,
                   std::vector<::lst::FitHit>& fitHits,
                   StripRecords& records,
                   double sig2sInner = kStripSig2s) {
    std::memset(&records, 0, sizeof(records));
    fitHits.resize(N);
    for (int i = 0; i < N; ++i) {
      EndcapCrossing const& c = layout.nodes[i];
      const double* m = c.m;
      const double* e = c.e;
      const double sig2s = i < N - 1 ? sig2sInner : kStripSig2s;
      const double cov[6] = {kStripSig2m * m[0] * m[0] + sig2s * e[0] * e[0],
                             kStripSig2m * m[0] * m[1] + sig2s * e[0] * e[1],
                             kStripSig2m * m[1] * m[1] + sig2s * e[1] * e[1],
                             kStripSig2m * m[0] * m[2] + sig2s * e[0] * e[2],
                             kStripSig2m * m[1] * m[2] + sig2s * e[1] * e[2],
                             kStripSig2m * m[2] * m[2] + sig2s * e[2] * e[2]};
      for (int j = 0; j < 3; ++j)
        hits(j, i) = c.hit[j];
      fitHits[i].x = c.hit[0];
      fitHits[i].y = c.hit[1];
      fitHits[i].z = c.hit[2];
      for (int k = 0; k < 6; ++k) {
        hitsCov(k, i) = cov[k];
        fitHits[i].cov[k] = cov[k];
      }
      if (!active)
        continue;
      const float sensor[::lst::kStripSensorValues] = {float(m[0]),
                                                       float(m[1]),
                                                       float(m[2]),
                                                       float(e[0]),
                                                       float(e[1]),
                                                       float(e[2]),
                                                       float(kStripSig2m),
                                                       float(sig2s)};
      std::memcpy(records.sensor[i], sensor, sizeof(sensor));
      if (layout.partner[i] >= 0) {
        EndcapCrossing const& p = layout.partners[layout.partner[i]];
        records.partner[i][0] = float(p.hit[0]);
        records.partner[i][1] = float(p.hit[1]);
        records.partner[i][2] = float(p.hit[2]);
        records.partner[i][3] = float(kStripSig2m);
      }
    }
  }

  // the preparation of the circle stage of the corrected fit, as fitOuterWithCorrections runs it: the effective field,
  // prepareBrokenLineDataOuter with the walk inside the fit, lineOnPreFitArcs, lineDipSteps
  template <int N, typename TLane>
  void prepareCircleStage(const Acc1D& acc,
                          const ::riemannFit::Matrix3xNd<N>& hits,
                          const Eigen::Matrix<float, 6, N>& hitsCov,
                          const ::riemannFit::Vector4d& fastFit,
                          const bl::FitContext& ctx,
                          TLane& lane) {
    const double bEff = bl::outerEffectiveBField(acc, hits, N, fastFit, ctx.bFieldOrigin, ctx.bMap);
    bl::OuterTrackEnd trackEnd;
    bl::prepareBrokenLineDataOuter<bl::kOuterWalkFloat, false>(
        acc, hits, hitsCov, fastFit, bEff, lane.prepared, lane.workspace, ctx, trackEnd);
    if (!lane.prepared.failed)
      bl::lineOnPreFitArcs(acc, hitsCov, fastFit, lane.prepared, lane.workspace);
    bl::lineDipSteps(lane.prepared, lane.workspace);
  }

  bool sameOuterState(const bl::OuterStateWithCorrections& a, const bl::OuterStateWithCorrections& b) {
    bool same = a.failed == b.failed && a.mRef == b.mRef && a.qCharge == b.qCharge &&
                sameBits(a.point(0), b.point(0)) && sameBits(a.point(1), b.point(1));
    for (int i = 0; i < 5; ++i) {
      same = same && sameBits(a.par(i), b.par(i));
      for (int j = 0; j < 5; ++j)
        same = same && sameBits(a.cov(i, j), b.cov(i, j));
    }
    return same;
  }

  struct StripStats {
    int cases = 0;
    int identityEqual = 0;  // (a) inactive records: the fit with the rules, move on and off, equal to the fit without
    int storedEqual = 0;    // (a) the same through lst::fitState
    int replayEqual = 0;    // (b) outerStripRules equal to the replay of the vector-hit fit's sequence, move on and off
    int noiselessCases = 0, noiselessWithin = 0, movedHits = 0;  // (c)
    double worstMovedToTruth = 0., worstNoiselessStateSigma = 0.;
    // (c) the last hit displaced along its strip: cases, cases with the state with the move within kTolStateOnHelix of
    // the true helix at its own point (transverse and z), the worst |dT|, |dz| and |dPhi| of that state, and the worst
    // |dT|, |dz| of the state without the rules (reported)
    int shiftedCases = 0, shiftedWithin = 0;
    double worstShiftedDt = 0., worstShiftedDz = 0., worstShiftedDphi = 0., worstPlainDt = 0., worstPlainDz = 0.;
    // where (a) or (b) differ: the worst |difference| of a state parameter in standard deviations and of a covariance
    // element over sqrt(C_ii C_jj); the worst |difference| of a hit position (cm) after the rule
    double worstIdentitySigma = 0., worstIdentityCov = 0., worstReplayHit = 0.;
  };

  // the worst differences of two states, in standard deviations of b and relative to sqrt(C_ii C_jj) of b
  void stateDifference(const bl::OuterStateWithCorrections& a,
                       const bl::OuterStateWithCorrections& b,
                       double& worstSigma,
                       double& worstCov) {
    if (a.failed || b.failed)
      return;
    for (int i = 0; i < 5; ++i) {
      if (b.cov(i, i) > 0.)
        worstSigma = std::max(worstSigma, std::abs(a.par(i) - b.par(i)) / std::sqrt(b.cov(i, i)));
      for (int j = 0; j < 5; ++j)
        if (b.cov(i, i) > 0. && b.cov(j, j) > 0.)
          worstCov = std::max(worstCov, std::abs(a.cov(i, j) - b.cov(i, j)) / std::sqrt(b.cov(i, i) * b.cov(j, j)));
    }
  }
  using StripTable = std::map<std::pair<std::string, int>, StripStats>;

  // (a) to (c) on one track and layout of N nodes.
  template <int N>
  void stripRuleCase(const Acc1D& acc,
                     const Maps& maps,
                     StripLayout const& layout,
                     TrueHelix const& helix,
                     bool noiseless,
                     StripStats& st) {
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    const double field = kBFieldF;
    const ::lst::FitCorrectionMaps fitMaps{maps.rho.get(), maps.field.get(), field};
    const bl::FitContext ctx{true, fitMaps.rhoMap, fitMaps.bMap, fitMaps.bFieldOrigin};
    ::riemannFit::Matrix3xNd<N> hits;
    Eigen::Matrix<float, 6, N> hitsCov;
    std::vector<::lst::FitHit> fitHits;
    StripRecords inactive, active;
    stripInputs<N>(layout, false, hits, hitsCov, fitHits, inactive);
    stripInputs<N>(layout, true, hits, hitsCov, fitHits, active);
    ::riemannFit::Vector4d fastFit;
    bl::fastFit(acc, hits, fastFit);
    ++st.cases;
    auto newLane = [&](std::vector<double>& buf) {
      buf.assign(bl::kFitScratchDoubles<N>, kNaN);
      return bl::LaneScratch<N, 1>(buf.data(), 0);
    };

    // (a) inactive records
    std::vector<double> bufD, bufR;
    auto laneD = newLane(bufD);
    bl::OuterStateWithCorrections without;
    bl::fitOuterWithCorrections<bl::kOuterWalkFloat, false>(
        acc, hits, hitsCov, fastFit, field, laneD.prepared, laneD.workspace, ctx, without);
    bool identity = true;
    for (bool move : {false, true}) {
      StripRecords records = inactive;
      ALPAKA_ACCELERATOR_NAMESPACE::lst::StripSensors<N> sensors{records.sensor};
      ALPAKA_ACCELERATOR_NAMESPACE::lst::StripPartners<N> partners{records.partner};
      ALPAKA_ACCELERATOR_NAMESPACE::lst::StripMoved<N> moved(records.moved);
      auto laneR = newLane(bufR);
      bl::OuterStateWithCorrections with;
      bl::fitOuterWithCorrectionsAndStripRules<bl::kOuterWalkFloat, false>(
          acc, hits, hitsCov, fastFit, field, laneR.prepared, laneR.workspace, ctx, sensors, partners, moved, move, with);
      identity = identity && sameOuterState(with, without);
      stateDifference(with, without, st.worstIdentitySigma, st.worstIdentityCov);
    }
    st.identityEqual += identity ? 1 : 0;
    {
      const std::vector<double> gaps = precomputedGaps<N>(acc, fitHits, fitMaps);
      ::lst::FittedState plain{}, ruled{};
      std::vector<double> b1(bl::kFitScratchDoubles<N>, kNaN), b2(bl::kFitScratchDoubles<N>, kNaN);
      ALPAKA_ACCELERATOR_NAMESPACE::lst::fitState<N, 1, true>(
          acc, fitHits.data(), kBFieldF, plain, b1.data(), 0, fitMaps, gaps.data());
      StripRecords records = inactive;
      ALPAKA_ACCELERATOR_NAMESPACE::lst::fitState<N, 1, true, bl::kOuterPrecomputedWalk, true>(
          acc, fitHits.data(), kBFieldF, ruled, b2.data(), 0, fitMaps, gaps.data(), &records, true);
      st.storedEqual += sameState(plain, ruled) ? 1 : 0;
    }

    // (b) outerStripRules against the replay of the vector-hit fit's sequence (moveCoarseCoordinates of
    // RecoTracker/PixelSeeding/plugins/alpaka/BrokenLineFitKernels.h without its copy of the hits), from the public
    // functions of BrokenLine.h, on two lanes prepared alike: every scratch element, hit, covariance, pre-fit and record
    bool replayEqual = true;
    for (bool move : {false, true}) {
      std::vector<double> bufA, bufB;
      auto laneA = newLane(bufA);
      auto laneB = newLane(bufB);
      prepareCircleStage<N>(acc, hits, hitsCov, fastFit, ctx, laneA);
      prepareCircleStage<N>(acc, hits, hitsCov, fastFit, ctx, laneB);
      ::riemannFit::Matrix3xNd<N> hA = hits, hB = hits;
      Eigen::Matrix<float, 6, N> gA = hitsCov, gB = hitsCov;
      ::riemannFit::Vector4d fA = fastFit, fB = fastFit;
      StripRecords rA = active, rB = active;
      ALPAKA_ACCELERATOR_NAMESPACE::lst::StripSensors<N> sA{rA.sensor}, sB{rB.sensor};
      ALPAKA_ACCELERATOR_NAMESPACE::lst::StripPartners<N> pA{rA.partner}, pB{rB.partner};
      ALPAKA_ACCELERATOR_NAMESPACE::lst::StripMoved<N> mA(rA.moved), mB(rB.moved);
      bl::outerStripRules(acc, hA, gA, sA, pA, mA, fA, laneA.prepared, laneA.workspace, move);
      auto& data = laneB.prepared;
      auto& fitWs = laneB.workspace;
      int nCandidates = 0;
      for (int i = 0; i < N; i++) {
        mB(0, i) = 0.f;
        const bl::HitSensor sensor = sB.sensor(i);
        bl::PartnerSensor partner = pB.partner(i);
        if (!data.failed && bl::hasPartner(partner)) {
          bl::projectPartner(acc, fB, data, fitWs, i, hB(0, i), hB(1, i), hB(2, i), sensor, partner);
          pB.setPartner(i, partner);
        }
        nCandidates += bl::isCoarseCandidate(sensor) ? 1 : 0;
      }
      if (move && nCandidates > 0 && !data.failed &&
          bl::coarseCoordinateRule(acc, hB, gB, sB, pB, mB, fB, data, fitWs) != 0) {
        const double slopeMeasured = -data.qCharge / fB(3);
        bl::fastFit(acc, hB, fB);
        bl::preFitGeometry(acc, hB, fB, data);
        bl::reprojectDipShift(acc, slopeMeasured, -data.qCharge / fB(3), fitWs);
      }
      for (int i = 0; i < N; ++i)
        for (int j = 0; j < 3; ++j)
          st.worstReplayHit = std::max(st.worstReplayHit, std::abs(hA(j, i) - hB(j, i)));
      replayEqual = replayEqual && !std::memcmp(bufA.data(), bufB.data(), bufA.size() * sizeof(double)) &&
                    !std::memcmp(&rA, &rB, sizeof(StripRecords)) && !std::memcmp(hA.data(), hB.data(), sizeof(hA)) &&
                    !std::memcmp(gA.data(), gB.data(), sizeof(gA)) && !std::memcmp(fA.data(), fB.data(), sizeof(fA));
    }
    st.replayEqual += replayEqual ? 1 : 0;

    // (c) noiseless hits, in the uniform field of the helices: the coarse-coordinate rule leaves every hit on its
    // crossing (the line of lineOnPreFitArcs goes through the noiseless hits); the state with the rules against the
    // state without them, in standard deviations of the latter (reported)
    if (noiseless && maps.name == "uniform") {
      ++st.noiselessCases;
      std::vector<double> bufA;
      auto laneA = newLane(bufA);
      prepareCircleStage<N>(acc, hits, hitsCov, fastFit, ctx, laneA);
      ::riemannFit::Matrix3xNd<N> hA = hits;
      Eigen::Matrix<float, 6, N> gA = hitsCov;
      ::riemannFit::Vector4d fA = fastFit;
      StripRecords rA = active;
      ALPAKA_ACCELERATOR_NAMESPACE::lst::StripSensors<N> sA{rA.sensor};
      ALPAKA_ACCELERATOR_NAMESPACE::lst::StripPartners<N> pA{rA.partner};
      ALPAKA_ACCELERATOR_NAMESPACE::lst::StripMoved<N> mA(rA.moved);
      bl::outerStripRules(acc, hA, gA, sA, pA, mA, fA, laneA.prepared, laneA.workspace, true);
      bool within = true;
      for (int i = 0; i < N; ++i) {
        const double d = std::sqrt(std::pow(hA(0, i) - layout.nodes[i].truth[0], 2) +
                                   std::pow(hA(1, i) - layout.nodes[i].truth[1], 2) +
                                   std::pow(hA(2, i) - layout.nodes[i].truth[2], 2));
        st.worstMovedToTruth = std::max(st.worstMovedToTruth, d);
        within = within && d <= kTolMovedToTruth;
        st.movedHits += rA.moved[i] != 0.f ? 1 : 0;
      }
      st.noiselessWithin += within ? 1 : 0;
      StripRecords records = active;
      ALPAKA_ACCELERATOR_NAMESPACE::lst::StripSensors<N> sensors{records.sensor};
      ALPAKA_ACCELERATOR_NAMESPACE::lst::StripPartners<N> partners{records.partner};
      ALPAKA_ACCELERATOR_NAMESPACE::lst::StripMoved<N> moved(records.moved);
      std::vector<double> bufW;
      auto laneW = newLane(bufW);
      bl::OuterStateWithCorrections with;
      bl::fitOuterWithCorrectionsAndStripRules<bl::kOuterWalkFloat, false>(
          acc, hits, hitsCov, fastFit, field, laneW.prepared, laneW.workspace, ctx, sensors, partners, moved, true, with);
      if (!with.failed && !without.failed)
        for (int i = 0; i < 5; ++i)
          if (without.cov(i, i) > 0.)
            st.worstNoiselessStateSigma = std::max(
                st.worstNoiselessStateSigma, std::abs(with.par(i) - without.par(i)) / std::sqrt(without.cov(i, i)));

      // the last hit alone displaced along its strip, the others on their crossings with short strips: the rule moves
      // it back onto the crossing that the line through the other hits predicts, the state is reported at the point of
      // the moved hit, and its z must be the helix's z at that point, not at the hit as measured
      const double sLast = (layout.nodes[N - 1].truth[2] - 0.5) / helix.cot;  // helixAt starts at z0 = 0.5
      for (double offset : {kLastHitOffset, -kLastHitOffset}) {
        ++st.shiftedCases;
        StripLayout shifted = layout;
        EndcapCrossing& last = shifted.nodes[N - 1];
        for (int j = 0; j < 3; ++j)
          last.hit[j] = last.truth[j] + offset * last.e[j];
        ::riemannFit::Matrix3xNd<N> hitsS;
        Eigen::Matrix<float, 6, N> hitsCovS;
        std::vector<::lst::FitHit> fitHitsS;
        StripRecords recordsS;
        stripInputs<N>(shifted, true, hitsS, hitsCovS, fitHitsS, recordsS, kShortStripSig2s);
        ::riemannFit::Vector4d fastFitS;
        bl::fastFit(acc, hitsS, fastFitS);
        std::vector<double> bufP, bufS;
        auto laneP = newLane(bufP);
        bl::OuterStateWithCorrections plainS;
        bl::fitOuterWithCorrections<bl::kOuterWalkFloat, false>(
            acc, hitsS, hitsCovS, fastFitS, field, laneP.prepared, laneP.workspace, ctx, plainS);
        if (!plainS.failed) {
          const HelixResidual r = helixResidual(plainS, helix, sLast);
          st.worstPlainDt = std::max(st.worstPlainDt, std::abs(r.dT));
          st.worstPlainDz = std::max(st.worstPlainDz, std::abs(r.dz));
        }
        ALPAKA_ACCELERATOR_NAMESPACE::lst::StripSensors<N> sensorsS{recordsS.sensor};
        ALPAKA_ACCELERATOR_NAMESPACE::lst::StripPartners<N> partnersS{recordsS.partner};
        ALPAKA_ACCELERATOR_NAMESPACE::lst::StripMoved<N> movedS(recordsS.moved);
        auto laneS = newLane(bufS);
        bl::OuterStateWithCorrections movedState;
        bl::fitOuterWithCorrectionsAndStripRules<bl::kOuterWalkFloat, false>(acc,
                                                                             hitsS,
                                                                             hitsCovS,
                                                                             fastFitS,
                                                                             field,
                                                                             laneS.prepared,
                                                                             laneS.workspace,
                                                                             ctx,
                                                                             sensorsS,
                                                                             partnersS,
                                                                             movedS,
                                                                             true,
                                                                             movedState);
        if (movedState.failed)
          continue;
        const HelixResidual r = helixResidual(movedState, helix, sLast);
        st.worstShiftedDt = std::max(st.worstShiftedDt, std::abs(r.dT));
        st.worstShiftedDz = std::max(st.worstShiftedDz, std::abs(r.dz));
        st.worstShiftedDphi = std::max(st.worstShiftedDphi, std::abs(r.dPhi));
        st.shiftedWithin += (std::abs(r.dT) <= kTolStateOnHelix && std::abs(r.dz) <= kTolStateOnHelix) ? 1 : 0;
      }
    }
  }

  // (d) The covariance report: kStripToys smeared tracks (the hit at its strip centre, uniform within the strip, and
  // smeared along the precise axis; no scattering or energy loss simulated) fitted with a configuration of the rules;
  // the empirical variance of each state parameter (phi_e, x_T from the points across the mean direction, kappa,
  // cot(theta), z_e) about its mean over the fit's mean variance. It measures how well the rules' independence
  // approximation states the errors: reported, not a pass criterion.
  struct ToyStats {
    std::string name;
    int n = 0, toys = 0, failed = 0, movedHits = 0;
    double ratio[5] = {};
    double meanMovedToTruth = 0., meanMeasuredToTruth = 0.;  // along E, over the hits the rule moved
  };

  template <int N>
  ToyStats stripToys(const Acc1D& acc,
                     const Maps& maps,
                     std::string const& name,
                     bool bothSensors,
                     bool rules,
                     bool move,
                     std::mt19937& rng) {
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    const double field = kBFieldF;
    const ::lst::FitCorrectionMaps fitMaps{maps.rho.get(), maps.field.get(), field};
    const bl::FitContext ctx{true, fitMaps.rhoMap, fitMaps.bMap, fitMaps.bFieldOrigin};
    const int nModules = bothSensors ? N / 2 : N;
    ToyStats ts;
    ts.name = name;
    ts.n = N;
    std::vector<std::array<double, 7>> states;  // point (2), phi_e, kappa, cot, z_e, then unused
    double meanVariance[5] = {};
    std::vector<double> buf(bl::kFitScratchDoubles<N>, kNaN);
    int nMovedMeasured = 0;
    for (int t = 0; t < kStripToys; ++t) {
      const StripLayout layout = stripLayout(endcapCrossings(nModules, 10., 1, 0.3, 2.5, true, rng), bothSensors);
      ::riemannFit::Matrix3xNd<N> hits;
      Eigen::Matrix<float, 6, N> hitsCov;
      std::vector<::lst::FitHit> fitHits;
      StripRecords records;
      stripInputs<N>(layout, rules, hits, hitsCov, fitHits, records);
      ::riemannFit::Vector4d fastFit;
      bl::fastFit(acc, hits, fastFit);
      bl::LaneScratch<N, 1> lane(buf.data(), 0);
      bl::OuterStateWithCorrections state;
      ++ts.toys;
      if (rules) {
        ALPAKA_ACCELERATOR_NAMESPACE::lst::StripSensors<N> sensors{records.sensor};
        ALPAKA_ACCELERATOR_NAMESPACE::lst::StripPartners<N> partners{records.partner};
        ALPAKA_ACCELERATOR_NAMESPACE::lst::StripMoved<N> moved(records.moved);
        bl::fitOuterWithCorrectionsAndStripRules<bl::kOuterWalkFloat, false>(acc,
                                                                             hits,
                                                                             hitsCov,
                                                                             fastFit,
                                                                             field,
                                                                             lane.prepared,
                                                                             lane.workspace,
                                                                             ctx,
                                                                             sensors,
                                                                             partners,
                                                                             moved,
                                                                             move,
                                                                             state);
        // where the rule moved the hits, on a separate preparation of the same hits
        if (move) {
          std::vector<double> bufC(bl::kFitScratchDoubles<N>, kNaN);
          bl::LaneScratch<N, 1> laneC(bufC.data(), 0);
          prepareCircleStage<N>(acc, hits, hitsCov, fastFit, ctx, laneC);
          ::riemannFit::Matrix3xNd<N> hC = hits;
          Eigen::Matrix<float, 6, N> gC = hitsCov;
          ::riemannFit::Vector4d fC = fastFit;
          StripRecords rC;
          stripInputs<N>(layout, true, hits, hitsCov, fitHits, rC);
          ALPAKA_ACCELERATOR_NAMESPACE::lst::StripSensors<N> sC{rC.sensor};
          ALPAKA_ACCELERATOR_NAMESPACE::lst::StripPartners<N> pC{rC.partner};
          ALPAKA_ACCELERATOR_NAMESPACE::lst::StripMoved<N> mC(rC.moved);
          bl::outerStripRules(acc, hC, gC, sC, pC, mC, fC, laneC.prepared, laneC.workspace, true);
          for (int i = 0; i < N; ++i) {
            if (rC.moved[i] == 0.f)
              continue;
            EndcapCrossing const& c = layout.nodes[i];
            double moved = 0., measured = 0.;
            for (int j = 0; j < 3; ++j) {
              moved += (hC(j, i) - c.truth[j]) * c.e[j];
              measured += (c.hit[j] - c.truth[j]) * c.e[j];
            }
            ts.meanMovedToTruth += std::abs(moved);
            ts.meanMeasuredToTruth += std::abs(measured);
            ++nMovedMeasured;
          }
        }
      } else {
        bl::fitOuterWithCorrections<bl::kOuterWalkFloat, false>(
            acc, hits, hitsCov, fastFit, field, lane.prepared, lane.workspace, ctx, state);
      }
      if (state.failed) {
        ++ts.failed;
        continue;
      }
      states.push_back({state.point(0), state.point(1), state.par(0), state.par(2), state.par(3), state.par(4), 0.});
      for (int k = 0; k < 5; ++k)
        meanVariance[k] += state.cov(k, k);
    }
    ts.movedHits = nMovedMeasured;
    if (nMovedMeasured > 0) {
      ts.meanMovedToTruth /= nMovedMeasured;
      ts.meanMeasuredToTruth /= nMovedMeasured;
    }
    const double nOk = states.size();
    if (nOk < 2)
      return ts;
    std::array<double, 6> mean{};
    for (auto const& s : states)
      for (int k = 0; k < 6; ++k)
        mean[k] += s[k] / nOk;
    // x_T: the offset of the point across the mean direction
    const double ux = -std::sin(mean[2]), uy = std::cos(mean[2]);
    double variance[5] = {};
    for (auto const& s : states) {
      const double d[5] = {
          s[2] - mean[2], (s[0] - mean[0]) * ux + (s[1] - mean[1]) * uy, s[3] - mean[3], s[4] - mean[4], s[5] - mean[5]};
      for (int k = 0; k < 5; ++k)
        variance[k] += d[k] * d[k] / (nOk - 1.);
    }
    for (int k = 0; k < 5; ++k) {
      const double meanFitVariance = meanVariance[k] / nOk;
      ts.ratio[k] = meanFitVariance > 0. ? variance[k] / meanFitVariance : kNaN;
    }
    return ts;
  }

  // a uniform map of low density (1e-4 / cm, a silicon-like dE/dx), Bz = 1, Br = 0: the fit's scattering terms small
  // against the strips' errors, for the covariance report whose toys do not scatter
  Maps makeThin() {
    Maps maps{"thin", std::make_unique<blMaterialMap::Map>(), std::make_unique<blBFieldMap::Map>()};
    for (int c = 0; c < blMaterialMap::kSize; ++c)
      setCell(*maps.rho, c, 1e-4f);
    for (int i = 0; i < blBFieldMap::kNNodes; ++i) {
      maps.field->bz[i] = 1.f;
      maps.field->br[i] = 0.f;
    }
    return maps;
  }

  struct StripRuleKernel {
    ALPAKA_FN_ACC void operator()(const Acc1D& acc,
                                  const Maps* allMaps,
                                  int nMaps,
                                  const Maps* thin,
                                  StripTable* table,
                                  std::vector<ToyStats>* toys) const {
      std::mt19937 rng(20261125);
      const double pts[2] = {2.5, 10.};
      const double phis[3] = {0.3, 2.6, -1.7};
      const double cots[2] = {2.5, -3.0};
      for (int im = 0; im < nMaps; ++im) {
        const Maps& maps = allMaps[im];
        for (int smear = 0; smear <= kSmearings; ++smear) {
          const bool noiseless = smear == 0;
          for (int q : {+1, -1})
            for (double pt : pts)
              for (double phi0 : phis)
                for (double cot : cots) {
                  const auto crossings7 = endcapCrossings(7, pt, q, phi0, cot, !noiseless, rng);
                  const auto crossings4 = endcapCrossings(4, pt, q, phi0, cot, !noiseless, rng);
                  const auto crossings14 = endcapCrossings(14, pt, q, phi0, cot, !noiseless, rng);
                  const auto crossings8 = endcapCrossings(8, pt, q, phi0, cot, !noiseless, rng);
                  const TrueHelix helix{pt / double(kBFieldF), phi0, cot, q};
                  stripRuleCase<8>(
                      acc, maps, stripLayout(crossings4, true), helix, noiseless, (*table)[{maps.name + " both", 8}]);
                  stripRuleCase<14>(
                      acc, maps, stripLayout(crossings7, true), helix, noiseless, (*table)[{maps.name + " both", 14}]);
                  stripRuleCase<8>(
                      acc, maps, stripLayout(crossings8, false), helix, noiseless, (*table)[{maps.name + " module", 8}]);
                  stripRuleCase<14>(acc,
                                    maps,
                                    stripLayout(crossings14, false),
                                    helix,
                                    noiseless,
                                    (*table)[{maps.name + " module", 14}]);
                }
        }
      }
      std::mt19937 toyRng(20261126);
      toys->push_back(stripToys<8>(acc, *thin, "both sensors, no rule", true, false, false, toyRng));
      toys->push_back(stripToys<8>(acc, *thin, "both sensors, move", true, true, true, toyRng));
      toys->push_back(stripToys<8>(acc, *thin, "one node per module, partners", false, true, false, toyRng));
      toys->push_back(stripToys<8>(acc, *thin, "one node per module, move and partners", false, true, true, toyRng));
      toys->push_back(stripToys<14>(acc, *thin, "both sensors, no rule", true, false, false, toyRng));
      toys->push_back(stripToys<14>(acc, *thin, "both sensors, move", true, true, true, toyRng));
      toys->push_back(stripToys<14>(acc, *thin, "one node per module, partners", false, true, false, toyRng));
      toys->push_back(stripToys<14>(acc, *thin, "one node per module, move and partners", false, true, true, toyRng));
    }
  };

}  // namespace

int main() {
  auto const& devices = cms::alpakatools::devices<Platform>();
  if (devices.empty()) {
    std::printf("no device for %s\n", EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE));
    return 1;
  }
  Queue queue(devices.front());
  Maps maps[2] = {makeUniform(), makeStepRadial()};
  Maps real{"real T35", std::make_unique<blMaterialMap::Map>(), std::make_unique<blBFieldMap::Map>()};
  const bool haveReal = makeReal(real);
  if (!haveReal)
    std::printf("material map of the T35 tracker not found under CMSSW_SEARCH_PATH: its comparisons are skipped\n");
  Groups groups;
  WalkTable walks;
  StateTable states;
  PrecomputedTable precomputed;
  alpaka::exec<Acc1D>(queue,
                      cms::alpakatools::make_workdiv<Acc1D>(1, 1),
                      CheckKernel{},
                      maps,
                      2,
                      &real,
                      haveReal ? 1 : 0,
                      &groups,
                      &walks,
                      &states,
                      &precomputed);
  alpaka::wait(queue);
  StripTable stripTable;
  std::vector<ToyStats> stripToyStats;
  const Maps thin = makeThin();
  alpaka::exec<Acc1D>(queue,
                      cms::alpakatools::make_workdiv<Acc1D>(1, 1),
                      StripRuleKernel{},
                      maps,
                      2,
                      &thin,
                      &stripTable,
                      &stripToyStats);
  alpaka::wait(queue);

  std::printf(
      "Outer-node Broken Line fit with the fit corrections against a dense reference (serial backend)\n"
      "field %.7g GeV/cm/c (float) = bFieldOrigin; %d smearings + 1 noiseless per (q, pT, direction); tolerance of the "
      "dense checks %.0e (max |diff| / max |ref|)\n\n",
      double(kBFieldF),
      kSmearings,
      kTolDense);
  std::printf(
      "Table 1. The corrected fit. Columns: cases; stored status kOk / kFitFailed / other; reference node m = n-2; "
      "replay of fitOuterWithCorrections from its stages bitwise equal (max rel diff); lst::fitState's stored floats "
      "equal to the state rounded to float (of the kOk cases); largest |circle-line correlation|\n\n");
  std::printf(
      "| map          |  N | cases | ok / failed / other | m=n-2 | replay= (max rel) | stored= | max|rho_cl| |\n");
  bool pass = true;
  for (auto const& [key, g] : groups) {
    std::printf("| %-12s | %2d | %5d | %4d / %4d / %4d    | %5d | %5d (%8.1e) | %7d | %10.3f |\n",
                key.first.c_str(),
                key.second,
                g.cases,
                g.ok,
                g.failed,
                g.otherStatus,
                g.refNodeOk,
                g.replayEqual,
                g.worstReplay,
                g.storedEqual,
                g.cornerCaseCircleLine);
    pass = pass && g.refNodeOk == g.cases;
  }
  std::printf(
      "\nTable 2. Against the dense reference (fits that did not fail): worst relative difference of cov(u_m, u_b, "
      "Delta-kappa) and of the joint 5x5 at b, against the reference computed in double and in long double (the "
      "tolerance applies to the long double one; the double one shows the conditioning of the dense reference)\n\n");
  std::printf(
      "| map          |  N | cases | cov(u_m,u_b,dk) double / long double | joint 5x5 double / long double | 5x5 in "
      "sigmas (element) | var(t) cancellation |\n");
  double worstAll[4] = {0., 0., 0., 0.};
  std::map<int, std::array<double, 4>> worstByN;
  for (auto const& [key, g] : groups) {
    std::printf("| %-12s | %2d | %5d | %16.2e / %16.2e | %14.2e / %14.2e | %10.2e (%d,%d)   | %19.2e |\n",
                key.first.c_str(),
                key.second,
                g.denseCases,
                g.worstSigmaC,
                g.worstSigmaCExt,
                g.worstCov5,
                g.worstCov5Ext,
                g.worstCov5Normalized,
                g.worstElement / 10,
                g.worstElement % 10,
                g.worstCancellation);
    const double v[4] = {g.worstSigmaC, g.worstSigmaCExt, g.worstCov5, g.worstCov5Ext};
    auto& w = worstByN[key.second];
    for (int k = 0; k < 4; ++k) {
      worstAll[k] = std::max(worstAll[k], v[k]);
      w[k] = std::max(w[k], v[k]);
    }
    pass = pass && g.worstSigmaCExt <= kTolDense && g.worstCov5Ext <= kTolDense && g.denseCases > 0;
  }
  std::printf(
      "\nworst relative difference per N, both maps (cov(u_m,u_b,dk) double / long double; joint 5x5 double / "
      "long double):\n");
  for (auto const& [n, w] : worstByN)
    std::printf("  N = %2d: %.2e / %.2e; %.2e / %.2e\n", n, w[0], w[1], w[2], w[3]);
  std::printf("  all:    %.2e / %.2e; %.2e / %.2e\n", worstAll[0], worstAll[1], worstAll[2], worstAll[3]);

  std::printf(
      "\nTable 3. Identities (cases): prepareBrokenLineDataOuter = prepareBrokenLineData (prepared data, workspace, "
      "scalars bitwise); off path: lst::fitState = its code before the corrections (row, status, nFit, refFallback "
      "bitwise), the same with non-null maps, covCircleLine zero\n\n");
  std::printf("| map          |  N | cases | prepared= (max rel, element) | off= | off= (maps) | off cl=0 |\n");
  for (auto const& [key, g] : groups) {
    std::printf("| %-12s | %2d | %5d | %9d (%8.1e, %4d)       | %4d | %11d | %8d |\n",
                key.first.c_str(),
                key.second,
                g.cases,
                g.preparedEqual,
                g.preparedMaxRel,
                g.preparedWorstElement,
                g.offEqual,
                g.offEqualWithMaps,
                g.offZeroCircleLine);
    pass = pass && g.preparedEqual == g.cases && g.offEqual == g.cases && g.offEqualWithMaps == g.cases &&
           g.offZeroCircleLine == g.cases;
  }

  std::printf(
      "\nTable 4. The material walk in single precision (segmentWalkFloat) against the walk in double precision "
      "(segmentWalk), per map and class of chords: worst relative difference of W, S1, S2 and the column sum e, and "
      "the worst difference of the mean ln(I) = eLnI/e and ln(rho_e) = eLnRho/e (in brackets the relative difference "
      "of eLnI and eLnRho); chords with a difference above %.0e; the same for the double-precision walk with the "
      "chord's ends moved outward to their neighbouring floats (the scale set by float hit positions); chords where "
      "the two walks differ by more than %.0e and more than that change; chords with L bitwise equal and with every "
      "value bitwise equal. Tolerance %.0e on the two synthetic maps for the chords inside the box (not the class "
      "leaving the box); bitwise equality for the chords of zero length and with a non-finite end on every map\n\n",
      kTolWalk,
      kTolWalk,
      kTolWalk);
  std::printf(
      "| map          | chords                   |     n |        W |       S1 |       S2 |        e | "
      "ln I (eLnI)        | ln rho_e (eLnRho)  | >tol | ulp: worst | >tol | >tol,>ulp | L=    | all=  |\n");
  bool passWalk = true;
  for (auto const& [key, w] : walks) {
    const double ulpWorst = *std::max_element(w.worstUlp.begin(), w.worstUlp.end());
    std::printf(
        "| %-12s | %-24s | %5d | %8.1e | %8.1e | %8.1e | %8.1e | %8.1e (%7.1e) | %8.1e (%7.1e) | %4d | %10.1e | %4d | "
        "%9d | %5d | %5d |\n",
        key.first.c_str(),
        key.second.c_str(),
        w.chords,
        w.worst[0],
        w.worst[1],
        w.worst[2],
        w.worst[3],
        w.worst[4],
        w.worstRelLog[0],
        w.worst[5],
        w.worstRelLog[1],
        w.above,
        ulpWorst,
        w.aboveUlp,
        w.aboveOwnUlp,
        w.lengthEqual,
        w.identical);
    if (key.second == "zero length" || key.second == "a non-finite end")
      passWalk = passWalk && w.identical == w.chords;
    else if (key.second != "leaving the box" && key.first != "real T35")
      passWalk = passWalk && w.above == 0;
  }
  std::printf("\nworst chord per map and class (r0, z0, r1, z1) [cm]:\n");
  for (auto const& [key, w] : walks)
    if (w.worstAll > 0.)
      std::printf("  %-12s %-24s %.1e at (%.9g, %.9g, %.9g, %.9g)\n",
                  key.first.c_str(),
                  key.second.c_str(),
                  w.worstAll,
                  w.worstChord[0],
                  w.worstChord[1],
                  w.worstChord[2],
                  w.worstChord[3]);

  std::printf(
      "\nTable 5. The corrected state of fitOuterWithCorrections with the single-precision walk against the state with "
      "the double-precision walk: cases, compared (neither failed), the failure flag different; worst |difference| of "
      "each parameter (phi, x_T, kappa, cot(theta), z) and of the point in units of the standard deviation of the "
      "double-precision state; worst relative difference of the diagonal of the covariance and of all its elements, "
      "and the worst |difference| / sqrt(C_ii C_jj). Tolerance %.0e for the parameters\n\n",
      kTolState);
  std::printf(
      "| map          |  N | cases | cmp | fail!= |  d phi   |  d x_T   | d kappa  |  d cot   |   d z    | d point  | "
      "cov diag | cov rel  | cov norm |\n");
  bool passState = true;
  for (auto const& [key, st] : states) {
    std::printf(
        "| %-12s | %2d | %5d | %3d | %6d | %8.1e | %8.1e | %8.1e | %8.1e | %8.1e | %8.1e | %8.1e | %8.1e | %8.1e |\n",
        key.first.c_str(),
        key.second,
        st.cases,
        st.compared,
        st.failedDiffer,
        st.worstPar[0],
        st.worstPar[1],
        st.worstPar[2],
        st.worstPar[3],
        st.worstPar[4],
        st.worstPoint,
        st.worstCovDiag,
        st.worstCovRel,
        st.worstCovNorm);
    passState = passState && st.failedDiffer == 0 && st.compared > 0 && st.worstPoint <= kTolState &&
                *std::max_element(st.worstPar.begin(), st.worstPar.end()) <= kTolState;
  }
  std::printf("\nsingle-precision walk: moments %s, states %s\n",
              passWalk ? "within tolerance" : "FAIL",
              passState ? "within tolerance" : "FAIL");
  pass = pass && passWalk && passState;

  std::printf(
      "\nTable 6. The precomputed material walk (lst::fitGapMoments, then rescaledGapMoments) against the walk inside "
      "the fit (segmentWalk), brokenline::kOuterPrecomputedWalk = %s. N = 0: chords across the lattice "
      "(outerGapMoments rescaled, against segmentWalk with the same 3-D path). Otherwise per case: the gaps' moments "
      "with the fit's 3-D paths and unscaled, bitwise equal (worst relative difference); the state of "
      "fitOuterWithCorrections bitwise equal, the failure flag different, the worst |difference| of each parameter in "
      "standard deviations, of the point, and the worst relative difference of the covariance; lst::fitState's stored "
      "state bitwise equal. Required: every comparison bitwise\n\n",
      bl::kOuterPrecomputedWalk ? "true" : "false");
  std::printf(
      "| map          |  N | gaps or chords | equal / unscaled equal (worst) | cases | state= | fail!= |  d phi   |  "
      "d x_T   | d kappa  |  d cot   |   d z    | d point  | cov rel  | stored= |\n");
  bool passPrecomputed = !precomputed.empty();
  for (auto const& [key, st] : precomputed) {
    const bool chords = key.second == 0;
    std::printf(
        "| %-12s | %2d | %14d | %6d / %6d (%8.1e)       | %5d | %6d | %6d | %8.1e | %8.1e | %8.1e | %8.1e | %8.1e | %8.1e | "
        "%8.1e | %7d |\n",
        key.first.c_str(),
        key.second,
        chords ? st.chords : st.gaps,
        chords ? st.chordsEqual : st.gapsEqual,
        chords ? st.chordsEqual : st.gapsRawEqual,
        chords ? st.worstChord : st.worstGap,
        st.cases,
        st.statesEqual,
        st.failedDiffer,
        st.worstPar[0],
        st.worstPar[1],
        st.worstPar[2],
        st.worstPar[3],
        st.worstPar[4],
        st.worstPoint,
        st.worstCovRel,
        st.storedEqual);
    if (chords)
      passPrecomputed = passPrecomputed && st.chords > 0 && st.chordsEqual == st.chords;
    else
      passPrecomputed = passPrecomputed && st.cases > 0 && st.gapsEqual == st.gaps && st.gapsRawEqual == st.gaps &&
                        st.statesEqual == st.cases && st.storedEqual == st.cases;
  }
  std::printf("\nprecomputed walk: %s\n", passPrecomputed ? "bitwise equal to the walk inside the fit" : "FAIL");
  pass = pass && passPrecomputed;

  std::printf(
      "\nTable 7. The outer-tracker strip rules on endcap-like helices (2S strips, radial, sigma_m 26 um, sigma_s 1.44 "
      "cm, the two sensors 0.18 cm apart), with both sensors as nodes or one node per module and its partner. "
      "Columns: cases; (a) every record inactive: fitOuterWithCorrectionsAndStripRules (move on and off) bitwise equal "
      "to fitOuterWithCorrections, lst::fitState with the rules bitwise equal to it without; (b) outerStripRules "
      "bitwise equal to the replay of the vector-hit fit's sequence (move on and off); (c) noiseless, uniform map: "
      "cases, cases with every hit within %.0e cm of its crossing after the rule, the worst distance, the moved hits, "
      "the worst difference of the state with the rules from the state without in standard deviations (reported); "
      "where (a) or (b) differ, the worst difference of a parameter of (a) in standard deviations and of a covariance "
      "element over sqrt(C_ii C_jj), and of a hit position of (b); (c) with the last hit displaced by +-%.2g cm along "
      "its strip and the other nodes with strips of sigma_s %.2g cm: cases, cases with the state with the move within "
      "%.0e cm of the true helix at its own point (transverse distance and z), the worst |dT| and |dz| [cm] and |dphi| "
      "of that state, the worst |dT| and |dz| of the state without the rules (reported). Required: (a), (b), (c) for "
      "every case\n\n",
      kTolMovedToTruth,
      kLastHitOffset,
      std::sqrt(kShortStripSig2s),
      kTolStateOnHelix);
  std::printf(
      "| map, layout               |  N | cases | (a) fit= | (a) stored= | (b) replay= | (c) cases | within "
      "| worst [cm] | moved | d state [sd] | (a) d [sd] | (a) d cov | (b) d hit [cm] | shifted | within | dT move "
      "| dz move | dphi move | dT none | dz none |\n");
  bool passStrip = !stripTable.empty();
  for (auto const& [key, st] : stripTable) {
    std::printf(
        "| %-25s | %2d | %5d | %8d | %11d | %11d | %9d | %6d | %10.1e | %5d | %12.1e | %10.1e | %9.1e | %14.1e | %7d "
        "| %6d | %7.1e | %7.1e | %9.1e | %7.1e | %7.1e |\n",
        key.first.c_str(),
        key.second,
        st.cases,
        st.identityEqual,
        st.storedEqual,
        st.replayEqual,
        st.noiselessCases,
        st.noiselessWithin,
        st.worstMovedToTruth,
        st.movedHits,
        st.worstNoiselessStateSigma,
        st.worstIdentitySigma,
        st.worstIdentityCov,
        st.worstReplayHit,
        st.shiftedCases,
        st.shiftedWithin,
        st.worstShiftedDt,
        st.worstShiftedDz,
        st.worstShiftedDphi,
        st.worstPlainDt,
        st.worstPlainDz);
    passStrip = passStrip && st.cases > 0 && st.identityEqual == st.cases && st.storedEqual == st.cases &&
                st.replayEqual == st.cases && st.noiselessWithin == st.noiselessCases &&
                st.shiftedWithin == st.shiftedCases;
  }
  std::printf(
      "\nTable 8. Smeared toys on the thin map (%d per configuration, pT 10 GeV, cot(theta) 2.5; the hit at its strip "
      "centre and smeared along the precise axis, no scattering or energy loss simulated): failed fits; the empirical "
      "variance of each parameter of the state at b about its mean over the fit's mean variance; for the move, the "
      "moved hits and the mean |distance along the strip| from the true crossing after the rule and as measured. "
      "Reported, not a pass criterion\n\n",
      kStripToys);
  std::printf(
      "| configuration                          |  N | toys | failed |  phi_e  |   x_T   |  kappa  |   cot   |   z_e   "
      "| moved  | after [cm] | measured [cm] |\n");
  for (auto const& ts : stripToyStats)
    std::printf("| %-38s | %2d | %4d | %6d | %7.3f | %7.3f | %7.3f | %7.3f | %7.3f | %6d | %10.2e | %13.2e |\n",
                ts.name.c_str(),
                ts.n,
                ts.toys,
                ts.failed,
                ts.ratio[0],
                ts.ratio[1],
                ts.ratio[2],
                ts.ratio[3],
                ts.ratio[4],
                ts.movedHits,
                ts.meanMovedToTruth,
                ts.meanMeasuredToTruth);
  std::printf("\nstrip rules: %s\n", passStrip ? "identities and noiseless checks pass" : "FAIL");
  pass = pass && passStrip;

  std::printf("\nRESULT: %s\n", pass ? "all checks pass" : "FAIL");
  return pass ? 0 : 1;
}
