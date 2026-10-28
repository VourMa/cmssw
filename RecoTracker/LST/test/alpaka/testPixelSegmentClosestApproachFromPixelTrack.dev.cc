// Runs lst::closestApproachFromPixelTrack in a kernel on each device of the backend, on rows of a pixel-track SoA
// built here, and compares every output with an independent double-precision evaluation of the same arithmetic:
// pT = 1 / |q/pT|, momentum pT (cos phi, sin phi, cot(theta)), dxy = -tip, dz = zip, and the reco::TrackBase ptError
// and etaError of the perigee errors of rho = -B q/pT and theta. Also checks the charge (the given seed-state charge,
// also when it differs from the sign of q/pT), both failure statuses with zero outputs, that covariance elements other
// than var(q/pT), cov(q/pT, cot(theta)) and var(cot(theta)) are not read, and, on CPU backends, bit identity with the
// same call on the host.

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "DataFormats/Portable/interface/PortableHostCollection.h"
#include "DataFormats/Portable/interface/alpaka/PortableCollection.h"
#include "DataFormats/TrackSoA/interface/TracksSoA.h"
#include "FWCore/Utilities/interface/stringize.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/LST/interface/PixelSegmentClosestApproachFromPixelTrack.h"

using namespace ALPAKA_ACCELERATOR_NAMESPACE;

namespace {

  using Result = lst::PixelSegmentClosestApproach;

  template <typename T>
  using DeviceCollection = ALPAKA_ACCELERATOR_NAMESPACE::PortableCollection<T>;

  constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  constexpr float kInfinity = std::numeric_limits<float>::infinity();
  // the unit roundoff of float: a correctly rounded float operation has a relative error of at most this
  constexpr double kRoundoff = 0x1p-24;
  // B of a uniform 3.8 T field, 1 / inverseBzAtOriginInGeV()
  constexpr float kBField = static_cast<float>(1. / (1.f / (3.8f * 2.99792458e-3f)));

  // the covariance elements that the function reads: var(q/pT), cov(q/pT, cot(theta)), var(cot(theta))
  constexpr int kVarQOverPt = 9, kCovQOverPtCot = 10, kVarCot = 12;

  struct ClosestApproachKernel {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  reco::TrackSoAConstView tracks,
                                  int8_t const* __restrict__ charges,
                                  float bField,
                                  Result* __restrict__ results,
                                  int32_t nRows) const {
      for (int32_t i : cms::alpakatools::uniform_elements(acc, nRows))
        results[i] = lst::closestApproachFromPixelTrack(tracks, i, bField, charges[i]);
    }
  };

  // a row of the SoA: the state (phi, tip, q/pT, cot(theta), zip) and the covariance, packed upper triangle
  struct Row {
    float state[5];
    float covariance[15];
    int8_t charge;      // the seed-state charge given to the function
    uint8_t expected;   // the expected status
    char const* label;  // for an invalid row
  };

  // random rows of pixel tracks: pT log-uniform in 0.5-100 GeV, |eta| < 4, both signs of q/pT, |tip| < 2 cm,
  // |zip| < 20 cm; positive-definite (q/pT, cot(theta)) errors with a correlation within +-0.5 for half of the rows and
  // none (as reco::copyFromCircle writes) for the other half; the covariance elements not read are NaN. The given
  // charge is the sign of q/pT, except for one row in ten.
  std::vector<Row> makeRows(int nRows, uint32_t seed) {
    std::mt19937 engine(seed);
    std::uniform_real_distribution<double> uniform(0., 1.);
    std::vector<Row> rows(nRows);
    for (int i = 0; i < nRows; ++i) {
      Row& row = rows[i];
      const double pt = 0.5 * std::exp(std::log(200.) * uniform(engine));
      const int sign = uniform(engine) < 0.5 ? -1 : 1;
      const double cot = std::sinh(8. * uniform(engine) - 4.);
      row.state[0] = 2. * M_PI * uniform(engine) - M_PI;
      row.state[1] = 4. * uniform(engine) - 2.;
      row.state[2] = sign / pt;
      row.state[3] = cot;
      row.state[4] = 40. * uniform(engine) - 20.;
      for (float& element : row.covariance)
        element = kNaN;
      const double sigmaQOverPt = (0.005 + 0.05 * uniform(engine)) / pt;
      const double sigmaCot = (1.e-3 + 1.e-2 * uniform(engine)) * (1. + cot * cot);
      const double correlation = i % 2 == 0 ? 0. : uniform(engine) - 0.5;
      row.covariance[kVarQOverPt] = sigmaQOverPt * sigmaQOverPt;
      row.covariance[kCovQOverPtCot] = correlation * sigmaQOverPt * sigmaCot;
      row.covariance[kVarCot] = sigmaCot * sigmaCot;
      row.charge = i % 10 == 9 ? -sign : sign;
      row.expected = Result::kValid;
      row.label = "";
    }
    return rows;
  }

  // Invalid rows, from a valid row `good` (a copy, as rows grows): q/pT = 0 (either sign of zero), each read element
  // non-finite, a finite row whose ptErr overflows a float: kNonFinite; a zero given charge: kNotConverged.
  void addInvalidRows(Row const good, std::vector<Row>& rows) {
    auto add = [&](Row row, uint8_t expected, char const* label) {
      row.expected = expected;
      row.label = label;
      rows.push_back(row);
    };
    Row row = good;
    row.state[2] = 0.f;
    add(row, Result::kNonFinite, "q/pT = 0");
    row.state[2] = -0.f;
    add(row, Result::kNonFinite, "q/pT = -0");
    for (float bad : {kNaN, kInfinity, -kInfinity}) {
      for (int k = 0; k < 5; ++k) {
        row = good;
        row.state[k] = bad;
        add(row, Result::kNonFinite, "non-finite state element");
      }
      for (int k : {kVarQOverPt, kCovQOverPtCot, kVarCot}) {
        row = good;
        row.covariance[k] = bad;
        add(row, Result::kNonFinite, "non-finite read covariance element");
      }
    }
    row = good;
    row.state[2] = std::copysign(1.e-20f, good.state[2]);
    row.covariance[kVarQOverPt] = 1.e10f;
    add(row, Result::kNonFinite, "finite row with a ptErr above the float range");
    row = good;
    row.charge = 0;
    add(row, Result::kNotConverged, "zero charge");
  }

  struct MaxDifference {
    double value = 0;
    int index = -1;
    void update(double difference, int i) {
      if (std::isnan(value))  // a NaN difference is kept
        return;
      if (!(difference <= value)) {  // NaN counts as a difference
        value = difference;
        index = i;
      }
    }
  };

  bool sameBits(float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); }

  bool sameBits(Result const& a, Result const& b) {
    return sameBits(a.px, b.px) && sameBits(a.py, b.py) && sameBits(a.pz, b.pz) && sameBits(a.dxy, b.dxy) &&
           sameBits(a.dz, b.dz) && sameBits(a.ptErr, b.ptErr) && sameBits(a.etaErr, b.etaErr) && a.charge == b.charge &&
           a.status == b.status;
  }

  bool isZero(Result const& result) {
    return result.px == 0.f && result.py == 0.f && result.pz == 0.f && result.dxy == 0.f && result.dz == 0.f &&
           result.ptErr == 0.f && result.etaErr == 0.f && result.charge == 0;
  }

  // the independent evaluation in double from the float row
  struct Reference {
    double px, py, pz, pt, dxy, dz, ptErr, etaErr;
  };

  Reference reference(Row const& row, double bField) {
    const double phi = row.state[0], tip = row.state[1], qOverPt = row.state[2], cot = row.state[3], zip = row.state[4];
    Reference result;
    result.pt = 1. / std::abs(qOverPt);
    result.px = result.pt * std::cos(phi);
    result.py = result.pt * std::sin(phi);
    result.pz = result.pt * cot;
    result.dxy = -tip;
    result.dz = zip;
    // theta = atan2(pT, pz): dtheta / dcot = -sin^2(theta); rho = -B q/pT: drho / d(q/pT) = -B
    const double sinTheta = 1. / std::sqrt(1. + cot * cot);
    const double p = result.pt / sinTheta;
    const double varRho = bField * bField * row.covariance[kVarQOverPt];
    const double covRhoTheta = bField * sinTheta * sinTheta * row.covariance[kCovQOverPtCot];
    const double varTheta = std::pow(sinTheta, 4) * row.covariance[kVarCot];
    const double charge = qOverPt > 0. ? 1. : -1.;
    // reco::TrackBase::ptError with rho in the q/p slot, and etaError = sigma(theta) / sin(theta)
    result.ptErr = std::sqrt(result.pt * result.pt * p * p * varRho +
                             2. * charge * p * result.pt * result.pz * covRhoTheta + result.pz * result.pz * varTheta);
    result.etaErr = std::sqrt(varTheta) / sinTheta;
    return result;
  }

  // Tolerances, relative, in units of the float unit roundoff u = 2^-24, for float inputs given exactly to both:
  // - px, py: 1 / |q/pT| (one rounding), the float sine or cosine (at most 2 ulp of a result below 1 on CUDA, so 2 u
  //   of pT), the product (one rounding): at most 4 u of pT, asserted at 8 u;
  // - pz: 1 / |q/pT| and the product: 2 u of |pz|, asserted at 4 u;
  // - dxy, dz: a negation and a copy, exact;
  // - ptErr: the function forms its double variances from the float pT (1 u) and pz (2 u), so each term of ptErr^2
  //   carries at most 6 u; with |correlation| <= 0.5 the sum is at least half the sum of the absolute values of its
  //   terms, so ptErr^2 carries at most 3 * 6 u and ptErr 9 u, plus its float rounding: 10 u, asserted at 16 u;
  // - etaErr: p / pT from the float pT and pz (3 u) and the float rounding: 4 u, asserted at 8 u.
  constexpr double kTransverseTolerance = 8. * kRoundoff, kPzTolerance = 4. * kRoundoff,
                   kPtErrTolerance = 16. * kRoundoff, kEtaErrTolerance = 8. * kRoundoff;

  bool compareReference(std::vector<Row> const& rows, int nGenerated, double bField, Result const* results) {
    const int nRows = rows.size();
    int nWrongStatus = 0, nWrongCharge = 0, nInvalidNotZero = 0, nOppositeCharge = 0, nDxyDz = 0;
    MaxDifference transverse, pz, ptErr, etaErr;
    for (int i = 0; i < nRows; ++i) {
      Row const& row = rows[i];
      Result const& result = results[i];
      if (result.status != row.expected) {
        ++nWrongStatus;
        std::cout << "  row " << i << " (" << row.label << "): status " << int(result.status) << ", expected "
                  << int(row.expected) << "\n";
        continue;
      }
      if (result.status != Result::kValid) {
        nInvalidNotZero += isZero(result) ? 0 : 1;
        continue;
      }
      nWrongCharge += result.charge == row.charge ? 0 : 1;
      nOppositeCharge += (row.charge > 0) != (row.state[2] > 0.f) ? 1 : 0;
      const Reference expected = reference(row, bField);
      transverse.update(std::max(std::abs(result.px - expected.px), std::abs(result.py - expected.py)) / expected.pt,
                        i);
      pz.update(std::abs(result.pz - expected.pz) / std::abs(expected.pz), i);
      nDxyDz += result.dxy == expected.dxy && result.dz == expected.dz ? 0 : 1;
      ptErr.update(std::abs(result.ptErr - expected.ptErr) / expected.ptErr, i);
      etaErr.update(std::abs(result.etaErr - expected.etaErr) / expected.etaErr, i);
    }
    std::cout << "  " << nRows << " rows (" << nGenerated << " valid, " << nRows - nGenerated
              << " invalid): " << nWrongStatus << " with an unexpected status, " << nWrongCharge
              << " with a charge other than the given one (" << nOppositeCharge
              << " valid rows given the charge opposite to the sign of q/pT), " << nInvalidNotZero
              << " invalid with non-zero outputs, " << nDxyDz << " with dxy != -tip or dz != zip\n"
              << "  max relative difference from the double evaluation: px, py " << transverse.value << " of pT (row "
              << transverse.index << "), pz " << pz.value << " (row " << pz.index << "), ptErr " << ptErr.value
              << " (row " << ptErr.index << "), etaErr " << etaErr.value << " (row " << etaErr.index << ")\n";
    const bool failed = nWrongStatus != 0 || nWrongCharge != 0 || nInvalidNotZero != 0 || nDxyDz != 0 ||
                        nOppositeCharge == 0 || !(transverse.value < kTransverseTolerance) ||
                        !(pz.value < kPzTolerance) || !(ptErr.value < kPtErrTolerance) ||
                        !(etaErr.value < kEtaErrTolerance);
    std::cout << (failed ? "  FAILED" : "  passed") << " (tolerances: px, py " << kTransverseTolerance << " of pT, pz "
              << kPzTolerance << ", ptErr " << kPtErrTolerance << ", etaErr " << kEtaErrTolerance
              << ", dxy and dz exact)\n";
    return failed;
  }

  // bit-identical results on CPU backends; unused on the others
  [[maybe_unused]] bool compareBits(std::vector<Result> const& host, Result const* device) {
    int nDifferent = 0;
    for (std::size_t i = 0; i < host.size(); ++i)
      nDifferent += sameBits(host[i], device[i]) ? 0 : 1;
    std::cout << "  rows with a result not bit-identical to the host: " << nDifferent << " of " << host.size() << "\n";
    std::cout << (nDifferent != 0 ? "  FAILED" : "  passed") << " (tolerance: bit-identical)\n";
    return nDifferent != 0;
  }

}  // namespace

int main() {
  auto const& devices = cms::alpakatools::devices<Platform>();
  if (devices.empty()) {
    std::cerr << "No devices available for the " EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE) " backend, "
      "the test will be skipped.\n";
    exit(EXIT_FAILURE);
  }

  std::vector<Row> rows = makeRows(100000, 20261028);
  const int nGenerated = rows.size();
  addInvalidRows(rows[0], rows);
  const int32_t nRows = rows.size();

  PortableHostCollection<reco::TrackSoA> tracksHost(cms::alpakatools::host(), nRows);
  auto chargesHost = cms::alpakatools::make_host_buffer<int8_t[], Platform>(nRows);
  auto resultsHost = cms::alpakatools::make_host_buffer<Result[], Platform>(nRows);
  {
    auto view = tracksHost.view();
    view.nTracks() = nRows;
    for (int32_t i = 0; i < nRows; ++i) {
      for (int k = 0; k < 5; ++k)
        view[i].state()(k) = rows[i].state[k];
      for (int k = 0; k < 15; ++k)
        view[i].covariance()(k) = rows[i].covariance[k];
      chargesHost[i] = rows[i].charge;
    }
  }
  std::vector<Result> host(nRows);
  for (int32_t i = 0; i < nRows; ++i)
    host[i] = lst::closestApproachFromPixelTrack(tracksHost.const_view(), i, kBField, rows[i].charge);

  bool failed = false;
  for (auto const& device : devices) {
    Queue queue(device);
    DeviceCollection<reco::TrackSoA> tracks(queue, nRows);
    alpaka::memcpy(queue, tracks.buffer(), tracksHost.buffer());
    auto charges = cms::alpakatools::make_device_buffer<int8_t[]>(queue, nRows);
    alpaka::memcpy(queue, charges, chargesHost);
    auto results = cms::alpakatools::make_device_buffer<Result[]>(queue, nRows);

    const auto workDiv = cms::alpakatools::make_workdiv<Acc1D>(cms::alpakatools::divide_up_by(nRows, 128), 128);
    alpaka::exec<Acc1D>(
        queue, workDiv, ClosestApproachKernel{}, tracks.const_view(), charges.data(), kBField, results.data(), nRows);
    alpaka::memcpy(queue, resultsHost, results);
    alpaka::wait(queue);

    std::cout << EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE) " " << alpaka::getName(device) << "\n";
    failed = compareReference(rows, nGenerated, kBField, resultsHost.data()) || failed;
    if constexpr (std::is_same_v<Device, alpaka::DevCpu>)
      failed = compareBits(host, resultsHost.data()) || failed;
  }
  return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
