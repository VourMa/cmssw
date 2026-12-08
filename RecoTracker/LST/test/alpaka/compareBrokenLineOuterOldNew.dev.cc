// Old against new: the outer-node Broken Line fits before the second rebase (dense C_u, in-place Cholesky inverse,
// (n+1)x(n+1) work array; vendored as brokenlineOld by scripts/vendor-old-brokenline.sh into BrokenLineOuterOld.h)
// against their port onto the band solver and lane scratch of cms-sw#52511 (brokenline::lineFitOuter,
// brokenline::circleFitOuter, lst::fitState), on the same synthetic hit lists. Workspace tool, not part of the PR.
//
// Built for the serial backend only: the kernel body generates the helices with std:: containers and random engines,
// so it runs as host code; the fits are templates on TAcc. It prints tables and exits with 0; it asserts nothing.
//
// Inputs: the layouts of testBrokenLineOuter (branch blf-seeds-unit-tests): the ladder (the first N hits, N = 3..14)
// and the seven named layouts, noiseless and smeared (kSmearings smearings each), both charges, four pT, three
// (phi, cot) directions. The hits go through lst::FitHit (float positions and covariances) as in the fit kernels.
//
// Reported per N and per class of the reference node m (m = n-2, m < n-2):
//   - fastFit and the prepared data (qCharge, radii, sTransverse, sTotal, zInSZplane, varBeta): cases bitwise equal
//   - mRef and refFallback of both states: cases equal
//   - the double outputs (circle point and par, circle cov, line par, line cov): relative differences, max and median
//   - the outputs rounded to float as lst::fitState stores them: values that differ, and their ulp distribution
// and, information on the new code alone: lineFitOuter leaves the prepared data unchanged; lst::fitState with S = 1
// equals the direct calls stored the same way; lst::fitState with the interleaved GPU layout (S = 16, lane 5) equals
// S = 1; the outputs are finite with the scratch filled with NaN on entry.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "FWCore/Utilities/interface/stringize.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/devices.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "HeterogeneousCore/AlpakaMath/interface/deltaPhi.h"
#include "RecoTracker/PixelTrackFitting/interface/alpaka/BrokenLine.h"
#include "RecoTracker/LSTCore/interface/alpaka/SeedStateFit.h"
#include "RecoTracker/LST/test/BrokenLineOuterOld.h"

using namespace ALPAKA_ACCELERATOR_NAMESPACE;
namespace blNew = ALPAKA_ACCELERATOR_NAMESPACE::brokenline;
namespace blOld = ALPAKA_ACCELERATOR_NAMESPACE::brokenlineOld;

namespace {

  constexpr float kBFieldF = 0.0113921f;  // GeV/cm/c, 3.8 T; the fit kernels take the field as float
  constexpr int kSmearings = 10;          // smeared hit sets per (layout, q, pT, direction)
  constexpr uint32_t kInterleavedS = 16;  // the GPU layout of the N = 14 kernels
  constexpr uint32_t kInterleavedLane = 5;
  constexpr int kStoredFloats = 15;
  const char* const kStoredNames[kStoredFloats] = {"x",
                                                   "y",
                                                   "z",
                                                   "phi",
                                                   "cotTheta",
                                                   "kappa",
                                                   "covC00",
                                                   "covC01",
                                                   "covC11",
                                                   "covC02",
                                                   "covC12",
                                                   "covC22",
                                                   "covL00",
                                                   "covL01",
                                                   "covL11"};

  // the ulp bins: 0 (equal), 1, 2, 3-4, 5-16, > 16
  constexpr int kUlpBins = 6;
  const char* const kUlpBinNames[kUlpBins] = {"0", "1", "2", "3-4", "5-16", ">16"};
  int ulpBin(int64_t d) {
    if (d <= 2)
      return int(d);
    if (d <= 4)
      return 3;
    if (d <= 16)
      return 4;
    return 5;
  }

  // ulp distance of two finite floats (monotone integer image of the bit patterns)
  int64_t ulpDistance(float a, float b) {
    if (std::isnan(a) || std::isnan(b))
      return std::numeric_limits<int64_t>::max();
    auto image = [](float f) {
      int32_t i;
      std::memcpy(&i, &f, sizeof(i));
      return i < 0 ? int64_t(std::numeric_limits<int32_t>::min()) - int64_t(i) : int64_t(i);
    };
    return std::abs(image(a) - image(b));
  }

  // ulp distance of two finite doubles
  int64_t ulpDistance(double a, double b) {
    if (std::isnan(a) || std::isnan(b))
      return std::numeric_limits<int64_t>::max();
    auto image = [](double f) {
      int64_t i;
      std::memcpy(&i, &f, sizeof(i));
      return i < 0 ? std::numeric_limits<int64_t>::min() - i : i;
    };
    const int64_t ia = image(a), ib = image(b);
    return ia > ib ? ia - ib : ib - ia;
  }

  double relDiff(double a, double b) {
    if (a == b)
      return 0.;
    return std::abs(a - b) / std::max(std::abs(a), std::abs(b));
  }

  bool sameBits(double a, double b) { return !std::memcmp(&a, &b, sizeof(double)); }

  struct Group {
    int cases = 0;
    int fastFitEqual = 0;
    int preparedEqual = 0;
    std::array<int, 6> preparedQuantityEqual{};  // qCharge, radii, sTransverse, sTotal, zInSZplane, varBeta
    std::array<double, 6> preparedMaxRel{};      // the largest relative difference of an element
    std::array<int64_t, 6> preparedMaxUlp{};     // the largest ulp distance of an element
    std::array<double, 4> fastFitMaxRel{};
    int refEqual = 0;
    std::vector<double> relCirclePar, relCircleCov, relLinePar, relLineCov;
    int floatsCompared = 0;
    int floatsDiffer = 0;
    std::array<int, kUlpBins> ulpHist{};
    int64_t maxUlp = 0;
    std::array<int, kStoredFloats> fieldDiffer{};
    // the new code alone
    int lineKeepsData = 0;
    int fitStateEqualsDirect = 0;
    int interleavedEqualsContiguous = 0;
    int finite = 0;
    std::map<std::string, int64_t> maxUlpByLayout;
  };

  // the key: N and the class of the reference node (0: m = n-2, 1: m < n-2)
  using GroupKey = std::pair<int, int>;
  // the cases with m < n-2 by whether sTotal increases over every gap of the chord (m, n-1) (0: yes, 1: no)
  using ChordGroups = std::array<Group, 2>;

  // the stored row, as lst::fitState writes it
  template <typename TCircle, typename TLine>
  void storeRow(const Acc1D& acc, const TCircle& circle, const TLine& line, ::lst::BLFStateRow& row) {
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
  }

  std::array<float, kStoredFloats> rowFloats(const ::lst::BLFStateRow& r) {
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

  bool sameRow(const ::lst::BLFStateRow& a, const ::lst::BLFStateRow& b) {
    const auto fa = rowFloats(a), fb = rowFloats(b);
    return !std::memcmp(fa.data(), fb.data(), sizeof(float) * kStoredFloats) && a.charge == b.charge;
  }

  // helix at transverse arc length s; q > 0 bends clockwise for Bz > 0 (as testBrokenLineOuter)
  void helixAt(double s,
               double radius,
               int q,
               double phi0,
               double cot,
               double x0,
               double y0,
               double z0,
               double& x,
               double& y,
               double& z) {
    const double phi = phi0 - q * s / radius;
    x = x0 + (radius / q) * (std::sin(phi0) - std::sin(phi));
    y = y0 + (radius / q) * (std::cos(phi) - std::cos(phi0));
    z = z0 + cot * s;
  }

  // the hits of a helix crossing the given transverse radii, smeared or not, as the fit kernels receive them
  template <int N>
  void makeHits(const std::vector<double>& radii,
                double pt,
                int q,
                double phi0,
                double cot,
                bool noiseless,
                std::mt19937& rng,
                ::lst::FitHit* fitHits) {
    const double radius = pt / double(kBFieldF);
    const double d0 = 0.01, z0 = 0.5;
    const double x0 = -d0 * std::sin(phi0), y0 = d0 * std::cos(phi0);
    std::normal_distribution<double> gaus(0., 1.);
    double sPrev = 0;
    for (int i = 0; i < N; ++i) {
      double lo = sPrev, hi = M_PI * radius, x, y, z;
      for (int it = 0; it < 200; ++it) {
        const double mid = 0.5 * (lo + hi);
        helixAt(mid, radius, q, phi0, cot, x0, y0, z0, x, y, z);
        (std::hypot(x, y) < radii[i] ? lo : hi) = mid;
      }
      helixAt(lo, radius, q, phi0, cot, x0, y0, z0, x, y, z);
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

  template <int N>
  void runCase(const Acc1D& acc,
               const char* layout,
               const std::vector<double>& radii,
               double pt,
               int q,
               double phi0,
               double cot,
               bool noiseless,
               std::mt19937& rng,
               std::map<GroupKey, Group>& groups,
               ChordGroups& chordGroups) {
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    // a heap array: GCC's -Warray-bounds warns falsely about the loop below on a local array of N hits
    std::vector<::lst::FitHit> fitHits(N);
    makeHits<N>(radii, pt, q, phi0, cot, noiseless, rng, fitHits.data());

    // the inputs as lst::fitState builds them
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

    // ---- old: the chain of the old lst::fitState, one work array for both fits
    ::riemannFit::Vector4d oFast;
    blOld::fastFit(acc, hits, oFast);
    blOld::PreparedBrokenLineData<N> od;
    blOld::prepareBrokenLineData(acc, hits, oFast, field, od);
    const blOld::PreparedBrokenLineData<N> odOrig = od;
    std::vector<double> oWork((N + 1) * (N + 1), kNaN);
    blOld::OuterLineState ol;
    blOld::lineFitOuter(acc, hits, hitsCov, oFast, field, od, ol, oWork.data());
    blOld::OuterCircleState oc;
    blOld::circleFitOuter(acc, hits, hitsCov, oFast, field, od, oc, oWork.data());

    // ---- new: the direct calls, contiguous lane scratch filled with NaN on entry
    ::riemannFit::Vector4d nFast;
    blNew::fastFit(acc, hits, nFast);
    std::vector<double> buf(blNew::kFitScratchDoubles<N>, kNaN);
    blNew::LaneScratch<N, 1> ls(buf.data(), 0);
    auto& nd = ls.prepared;
    auto& ws = ls.workspace;
    const blNew::FitContext ctx{false, nullptr, nullptr, 0.};
    blNew::prepareBrokenLineData(acc, hits, hitsCov, nFast, field, nd, ws, ctx);
    // a copy of the prepared data before the fits
    const int ndQ = nd.qCharge;
    const ::riemannFit::Matrix2xNd<N> ndRadii = nd.radii;
    const ::riemannFit::VectorNd<N> ndST = nd.sTransverse, ndSTot = nd.sTotal, ndZ = nd.zInSZplane, ndVB = nd.varBeta;
    blNew::OuterLineState nl;
    blNew::lineFitOuter(acc, hits, hitsCov, nFast, field, nd, ws, nl);
    const bool lineKeepsData =
        ndQ == nd.qCharge &&
        ((ndRadii.array() == nd.radii.array()).all() && (ndST.array() == nd.sTransverse.array()).all() &&
         (ndSTot.array() == nd.sTotal.array()).all() && (ndZ.array() == nd.zInSZplane.array()).all() &&
         (ndVB.array() == nd.varBeta.array()).all());
    blNew::OuterCircleState nc;
    blNew::circleFitOuter(acc, hits, hitsCov, nFast, field, nd, ws, nc);

    // ---- new: lst::fitState, contiguous (as on the CPU backends) and interleaved (as on the GPUs)
    ::lst::FittedState stContig{}, stInter{};
    std::vector<double> buf1(blNew::kFitScratchDoubles<N>, kNaN);
    ALPAKA_ACCELERATOR_NAMESPACE::lst::fitState<N, 1>(acc, fitHits.data(), kBFieldF, stContig, buf1.data(), 0);
    std::vector<double> bufS(kInterleavedS * blNew::kFitScratchDoubles<N>, kNaN);
    ALPAKA_ACCELERATOR_NAMESPACE::lst::fitState<N, kInterleavedS>(
        acc, fitHits.data(), kBFieldF, stInter, bufS.data(), kInterleavedLane);

    // ---- the stored rows
    ::lst::BLFStateRow rowOld{}, rowNewDirect{};
    storeRow(acc, oc, ol, rowOld);
    storeRow(acc, nc, nl, rowNewDirect);
    const ::lst::BLFStateRow& rowNew = stContig.row;

    // ---- comparisons
    const int m = nc.mRef;
    bool chordIncreasing = true;
    for (int k = m; k < N - 1; ++k)
      chordIncreasing = chordIncreasing && ndSTot(k + 1) > ndSTot(k);
    Group dummy;
    Group& gc = m < N - 2 ? chordGroups[chordIncreasing ? 0 : 1] : dummy;
    Group& gk = groups[GroupKey(N, m == N - 2 ? 0 : 1)];
    for (Group* gp : {&gk, &gc}) {
      Group& g = *gp;
      g.cases++;
      bool fastEq = true;
      for (int k = 0; k < 4; ++k) {
        fastEq = fastEq && sameBits(oFast(k), nFast(k));
        g.fastFitMaxRel[k] = std::max(g.fastFitMaxRel[k], relDiff(oFast(k), nFast(k)));
      }
      g.fastFitEqual += fastEq;

      // the prepared data, before any fit on both sides
      std::array<bool, 6> qEq{};
      qEq[0] = odOrig.qCharge == ndQ;
      qEq[1] = qEq[2] = qEq[3] = qEq[4] = qEq[5] = true;
      auto element = [&g](int k, double a, double b) {
        g.preparedMaxRel[k] = std::max(g.preparedMaxRel[k], relDiff(a, b));
        g.preparedMaxUlp[k] = std::max(g.preparedMaxUlp[k], ulpDistance(a, b));
        return sameBits(a, b);
      };
      for (int i = 0; i < N; ++i) {
        qEq[1] = element(1, odOrig.radii(0, i), ndRadii(0, i)) && qEq[1];
        qEq[1] = element(1, odOrig.radii(1, i), ndRadii(1, i)) && qEq[1];
        qEq[2] = element(2, odOrig.sTransverse(i), ndST(i)) && qEq[2];
        qEq[3] = element(3, odOrig.sTotal(i), ndSTot(i)) && qEq[3];
        qEq[4] = element(4, odOrig.zInSZplane(i), ndZ(i)) && qEq[4];
        qEq[5] = element(5, odOrig.varBeta(i), ndVB(i)) && qEq[5];
      }
      bool prepEq = true;
      for (int k = 0; k < 6; ++k) {
        g.preparedQuantityEqual[k] += qEq[k];
        prepEq = prepEq && qEq[k];
      }
      g.preparedEqual += prepEq;

      g.refEqual += oc.mRef == nc.mRef && ol.mRef == nl.mRef && oc.refFallback == nc.refFallback &&
                    ol.refFallback == nl.refFallback && nc.mRef == nl.mRef;

      for (int k = 0; k < 2; ++k)
        g.relCirclePar.push_back(relDiff(oc.point(k), nc.point(k)));
      for (int k = 0; k < 3; ++k)
        g.relCirclePar.push_back(relDiff(oc.par(k), nc.par(k)));
      for (int k = 0; k < 9; ++k)
        g.relCircleCov.push_back(relDiff(oc.cov.data()[k], nc.cov.data()[k]));
      for (int k = 0; k < 2; ++k)
        g.relLinePar.push_back(relDiff(ol.par(k), nl.par(k)));
      for (int k = 0; k < 4; ++k)
        g.relLineCov.push_back(relDiff(ol.cov.data()[k], nl.cov.data()[k]));

      const auto fOld = rowFloats(rowOld), fNew = rowFloats(rowNew);
      int64_t caseMaxUlp = 0;
      for (int k = 0; k < kStoredFloats; ++k) {
        const int64_t d = ulpDistance(fOld[k], fNew[k]);
        g.floatsCompared++;
        if (d != 0) {
          g.floatsDiffer++;
          g.fieldDiffer[k]++;
        }
        g.ulpHist[ulpBin(d)]++;
        g.maxUlp = std::max(g.maxUlp, d);
        caseMaxUlp = std::max(caseMaxUlp, d);
      }
      auto& layoutMax = g.maxUlpByLayout[layout];
      layoutMax = std::max(layoutMax, caseMaxUlp);

      g.lineKeepsData += lineKeepsData;
      g.fitStateEqualsDirect += sameRow(rowNew, rowNewDirect) && stContig.refFallback == nc.refFallback;
      g.interleavedEqualsContiguous += sameRow(stInter.row, stContig.row) && stInter.status == stContig.status &&
                                       stInter.refFallback == stContig.refFallback;
      bool fin = true;
      for (float f : fNew)
        fin = fin && std::isfinite(f);
      for (float f : rowFloats(stInter.row))
        fin = fin && std::isfinite(f);
      g.finite += fin;
    }
  }

  // the ladder of testBrokenLineOuter: four pixel hits, then the two hits of each outer-tracker module pair
  constexpr int kLadderMinN = 3, kLadderMaxN = 14;
  constexpr double kLadder[kLadderMaxN] = {3, 7, 11, 16, 23, 23.16, 36, 36.16, 51, 51.16, 68, 68.16, 87, 87.16};

  template <int... Ns>
  void runLadder(std::integer_sequence<int, Ns...>,
                 const Acc1D& acc,
                 double pt,
                 int q,
                 double phi0,
                 double cot,
                 bool noiseless,
                 std::mt19937& rng,
                 std::map<GroupKey, Group>& groups,
                 ChordGroups& chordGroups) {
    (runCase<kLadderMinN + Ns>(acc,
                               "ladder",
                               std::vector<double>(kLadder, kLadder + kLadderMinN + Ns),
                               pt,
                               q,
                               phi0,
                               cot,
                               noiseless,
                               rng,
                               groups,
                               chordGroups),
     ...);
  }

  struct CompareKernel {
    ALPAKA_FN_ACC void operator()(const Acc1D& acc, std::map<GroupKey, Group>* groups, ChordGroups* chords) const {
      std::mt19937 rng(12345);
      const std::vector<double> layoutA = {23, 23.16, 36, 36.16, 51, 51.16, 68, 68.16, 87, 87.16};
      const std::vector<double> layoutB = {3, 7, 11, 16, 23, 23.16, 36, 36.16, 51, 51.16, 68, 68.16};
      const std::vector<double> layoutC = {23, 23.16, 30, 30.16, 32.3, 32.46};
      const std::vector<double> layoutD = {23, 23.16, 51, 51.16, 81, 81.16};
      const std::vector<double> layoutE = {23, 23.16, 36, 36.16, 51, 51.16, 68};
      const std::vector<double> layoutF = {40, 40.16, 40.5, 40.66, 41.2};
      const std::vector<double> layoutG = {3, 7, 11, 16};
      const double pts[4] = {0.8, 2., 5., 20.};
      const double phis[3] = {0.3, 3.1, -1.7};
      const double cots[3] = {0.3, -1.2, 2.5};
      auto& gr = *groups;
      auto& ch = *chords;
      for (int smear = 0; smear <= kSmearings; ++smear) {
        const bool noiseless = smear == 0;
        for (int q : {+1, -1})
          for (double pt : pts)
            for (int a = 0; a < 3; ++a) {
              runCase<10>(acc, "OT pairs", layoutA, pt, q, phis[a], cots[a], noiseless, rng, gr, ch);
              runCase<12>(acc, "pixel+OT", layoutB, pt, q, phis[a], cots[a], noiseless, rng, gr, ch);
              runCase<6>(acc, "chord 2.3", layoutC, pt, q, phis[a], cots[a], noiseless, rng, gr, ch);
              runCase<6>(acc, "chord 30", layoutD, pt, q, phis[a], cots[a], noiseless, rng, gr, ch);
              runCase<7>(acc, "single last", layoutE, pt, q, phis[a], cots[a], noiseless, rng, gr, ch);
              runCase<5>(acc, "fallback", layoutF, pt, q, phis[a], cots[a], noiseless, rng, gr, ch);
              runCase<4>(acc, "pixel quad", layoutG, pt, q, phis[a], cots[a], noiseless, rng, gr, ch);
              runLadder(std::make_integer_sequence<int, kLadderMaxN - kLadderMinN + 1>{},
                        acc,
                        pt,
                        q,
                        phis[a],
                        cots[a],
                        noiseless,
                        rng,
                        gr,
                        ch);
            }
      }
    }
  };

  double maxOf(const std::vector<double>& v) { return v.empty() ? 0. : *std::max_element(v.begin(), v.end()); }
  double medianOf(std::vector<double> v) {
    if (v.empty())
      return 0.;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
  }

  void merge(Group& t, const Group& g) {
    t.cases += g.cases;
    t.fastFitEqual += g.fastFitEqual;
    t.preparedEqual += g.preparedEqual;
    for (int k = 0; k < 6; ++k) {
      t.preparedQuantityEqual[k] += g.preparedQuantityEqual[k];
      t.preparedMaxRel[k] = std::max(t.preparedMaxRel[k], g.preparedMaxRel[k]);
      t.preparedMaxUlp[k] = std::max(t.preparedMaxUlp[k], g.preparedMaxUlp[k]);
    }
    for (int k = 0; k < 4; ++k)
      t.fastFitMaxRel[k] = std::max(t.fastFitMaxRel[k], g.fastFitMaxRel[k]);
    t.refEqual += g.refEqual;
    t.relCirclePar.insert(t.relCirclePar.end(), g.relCirclePar.begin(), g.relCirclePar.end());
    t.relCircleCov.insert(t.relCircleCov.end(), g.relCircleCov.begin(), g.relCircleCov.end());
    t.relLinePar.insert(t.relLinePar.end(), g.relLinePar.begin(), g.relLinePar.end());
    t.relLineCov.insert(t.relLineCov.end(), g.relLineCov.begin(), g.relLineCov.end());
    t.floatsCompared += g.floatsCompared;
    t.floatsDiffer += g.floatsDiffer;
    for (int k = 0; k < kUlpBins; ++k)
      t.ulpHist[k] += g.ulpHist[k];
    t.maxUlp = std::max(t.maxUlp, g.maxUlp);
    for (int k = 0; k < kStoredFloats; ++k)
      t.fieldDiffer[k] += g.fieldDiffer[k];
    t.lineKeepsData += g.lineKeepsData;
    t.fitStateEqualsDirect += g.fitStateEqualsDirect;
    t.interleavedEqualsContiguous += g.interleavedEqualsContiguous;
    t.finite += g.finite;
    for (auto const& [k, v] : g.maxUlpByLayout)
      t.maxUlpByLayout[k] = std::max(t.maxUlpByLayout[k], v);
  }

  void printRow(const char* label, const Group& g) {
    std::printf("| %-10s | %5d | %5d | %5d | %5d | %8.1e / %8.1e | %8.1e / %8.1e | %8.1e / %8.1e | %8.1e / %8.1e |",
                label,
                g.cases,
                g.fastFitEqual,
                g.preparedEqual,
                g.refEqual,
                maxOf(g.relCirclePar),
                medianOf(g.relCirclePar),
                maxOf(g.relCircleCov),
                medianOf(g.relCircleCov),
                maxOf(g.relLinePar),
                medianOf(g.relLinePar),
                maxOf(g.relLineCov),
                medianOf(g.relLineCov));
    std::printf(" %5d / %5d |", g.floatsDiffer, g.floatsCompared);
    for (int k = 1; k < kUlpBins; ++k)
      std::printf(" %4d", g.ulpHist[k]);
    std::printf(" | %6lld |\n", static_cast<long long>(g.maxUlp));
  }

  void printNewOnly(const char* label, const Group& g) {
    std::printf("| %-10s | %5d | %5d | %5d | %5d | %5d |\n",
                label,
                g.cases,
                g.lineKeepsData,
                g.fitStateEqualsDirect,
                g.interleavedEqualsContiguous,
                g.finite);
  }

}  // namespace

int main() {
  auto const& devices = cms::alpakatools::devices<Platform>();
  if (devices.empty()) {
    std::printf("no device for %s\n", EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE));
    return 1;
  }
  Queue queue(devices.front());
  std::map<GroupKey, Group> groups;
  ChordGroups chordGroups;
  alpaka::exec<Acc1D>(queue, cms::alpakatools::make_workdiv<Acc1D>(1, 1), CompareKernel{}, &groups, &chordGroups);
  alpaka::wait(queue);

  std::printf(
      "Old (brokenlineOld, dense C_u + in-place Cholesky) against new (brokenline, band LDL^T + lane scratch)\n");
  std::printf("field %.7g GeV/cm/c (float); %d smearings + 1 noiseless per (layout, q, pT, direction)\n\n",
              double(kBFieldF),
              kSmearings);

  std::printf(
      "Table 1. Per N and class of m. Columns: cases; fastFit bitwise equal (cases); prepared data bitwise equal "
      "(cases); mRef and refFallback equal (cases); relative differences max / median of the double outputs: circle "
      "(point, par), circle cov, line par, line cov; stored floats that differ / compared; their ulp distribution "
      "(1, 2, 3-4, 5-16, >16); max ulp.\n\n");
  std::printf(
      "| N, m       | cases | fast= | prep= | mRef= | circle par max/median | circle cov max/median |  line par "
      "max/median  |  line cov max/median  | floats differ |    1    2  3-4 5-16  >16 | maxulp |\n");
  Group total, totalByClass[2];
  for (auto const& [key, g] : groups) {
    char label[32];
    std::snprintf(label, sizeof(label), "%2d, %s", key.first, key.second == 0 ? "n-2" : "<n-2");
    printRow(label, g);
    merge(total, g);
    merge(totalByClass[key.second], g);
  }
  printRow("all, n-2", totalByClass[0]);
  printRow("all, <n-2", totalByClass[1]);
  printRow("all", total);

  std::printf(
      "\nTable 2. fastFit and the prepared data: cases bitwise equal per quantity (all cases: %d), the largest "
      "relative "
      "difference and the largest ulp distance (double) of an element\n",
      total.cases);
  const char* const fNames[4] = {"fastFit X0", "fastFit Y0", "fastFit R", "fastFit tan"};
  for (int k = 0; k < 4; ++k)
    std::printf("  %-12s max rel %8.1e\n", fNames[k], total.fastFitMaxRel[k]);
  const char* const qNames[6] = {"qCharge", "radii", "sTransverse", "sTotal", "zInSZplane", "varBeta"};
  for (int k = 0; k < 6; ++k)
    std::printf("  %-12s %5d  max rel %8.1e  max ulp %lld\n",
                qNames[k],
                total.preparedQuantityEqual[k],
                total.preparedMaxRel[k],
                static_cast<long long>(total.preparedMaxUlp[k]));
  std::printf("  varBeta, m = n-2 / m < n-2: equal in %d / %d of %d / %d cases, max ulp %lld / %lld\n",
              totalByClass[0].preparedQuantityEqual[5],
              totalByClass[1].preparedQuantityEqual[5],
              totalByClass[0].cases,
              totalByClass[1].cases,
              static_cast<long long>(totalByClass[0].preparedMaxUlp[5]),
              static_cast<long long>(totalByClass[1].preparedMaxUlp[5]));

  std::printf("\nTable 3. Stored floats that differ, per field (m = n-2 / m < n-2 / all)\n");
  for (int k = 0; k < kStoredFloats; ++k)
    std::printf("  %-9s %5d / %5d / %5d\n",
                kStoredNames[k],
                totalByClass[0].fieldDiffer[k],
                totalByClass[1].fieldDiffer[k],
                total.fieldDiffer[k]);

  std::printf("\nTable 4. Max ulp of the stored floats per layout\n");
  for (auto const& [k, v] : total.maxUlpByLayout)
    std::printf("  %-12s %lld\n", k.c_str(), static_cast<long long>(v));

  std::printf(
      "\nTable 5. The new code alone (cases): lineFitOuter leaves the prepared data unchanged; lst::fitState (S = 1) "
      "equals the direct calls stored the same way; lst::fitState interleaved (S = %u, lane %u) equals S = 1; outputs "
      "finite with the scratch filled with NaN on entry\n\n",
      kInterleavedS,
      kInterleavedLane);
  std::printf("| N, m       | cases | line= | fitS= | ilv=  | fin.  |\n");
  for (auto const& [key, g] : groups) {
    char label[32];
    std::snprintf(label, sizeof(label), "%2d, %s", key.first, key.second == 0 ? "n-2" : "<n-2");
    printNewOnly(label, g);
  }
  printNewOnly("all", total);
  std::printf(
      "\nTable 6. The cases with m < n-2 by whether sTotal increases over every gap of the chord (m, n-1), where the "
      "sum of matXX0 over the gaps equals |sTotal(n-1) - sTotal(m)| / X0 up to rounding; columns as in Table 1\n\n");
  printRow("increasing", chordGroups[0]);
  printRow("not incr.", chordGroups[1]);
  std::printf("\nulp bins: ");
  for (int k = 0; k < kUlpBins; ++k)
    std::printf("%s%s", kUlpBinNames[k], k + 1 < kUlpBins ? ", " : "\n");
  return 0;
}
