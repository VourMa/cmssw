// Runs both closest-approach functions in a kernel on each device of the backend on the same tracks and checks that
// they agree: lst::closestApproach on the Broken Line Fit state at the last hit of a noiseless helix in a uniform
// field, and lst::closestApproachFromPixelTrack on the pixel-track SoA state of the same helix (its exact transverse
// closest approach to the beam-spot point, in double, rounded to float), with the same (kappa, cot(theta)) errors:
// var(q/pT) = var(kappa) / B^2, cov(q/pT, cot(theta)) = 0, var(cot(theta)) the same. The beam line has no tilt, which
// the pixel-track state ignores. Only states that turned by at most blfTestStates::kMaxTurnAngle are asserted, as in
// the tests of lst::closestApproach. The charge of lst::closestApproach is checked against that of the stored state,
// that of the function on the pixel-track state against the charge it is given (the opposite of the state's for one
// state in seven).
//
// Tolerances, from the established precision of lst::closestApproach and the float rounding of the pixel-track row:
// - lst::closestApproach is within 10 position units (positionUnit below, as testPixelSegmentClosestApproach), 5e-6
//   of |p| in momentum and 1e-5 relative in ptErr and etaErr (against the uniform-field closed forms) of the exact
//   closest approach on the host; on GPUs within 10 more units, 5e-6 more in momentum and 1e-3 more in the ptErr and
//   etaErr variances (5e-4 in the errors) of the host (testPixelSegmentClosestApproachDevice);
// - lst::closestApproachFromPixelTrack differs from the exact closest approach by the float rounding of tip and zip
//   (6e-8 of |dxy| and |dz|), of phi (at most pi * 6e-8 rad), q/pT, 1 / |q/pT|, cot(theta), the float sine and cosine
//   (2 ulp) and the products: at most 12 * 6e-8 < 1e-6 of |p| in momentum; its pT and that of lst::closestApproach
//   are each within 10 float roundings of the exact pT, and ptErr scales as pT^2, so ptErr and etaErr agree within
//   2 * 20 * 6e-8 = 2.4e-6, asserted at 3e-6 on top of the tolerances above.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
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
#include "RecoTracker/LST/interface/PixelSegmentClosestApproach.h"
#include "RecoTracker/LST/interface/PixelSegmentClosestApproachFromPixelTrack.h"

#include "RecoTracker/LST/test/BLFTestStates.h"

using namespace ALPAKA_ACCELERATOR_NAMESPACE;

namespace {

  using blfTestStates::TestState;
  using Result = lst::PixelSegmentClosestApproach;
  using beamLineClosestApproach::BeamLine;

  template <typename T>
  using DeviceCollection = ALPAKA_ACCELERATOR_NAMESPACE::PortableCollection<T>;

  constexpr double kNewtonTolerance = 1.e-6, kFloatRounding = 6.e-8, kFloatPosition = 1.e-5;
  constexpr double kPositionUnits = 10., kMomentumTolerance = 5. * kNewtonTolerance, kClosedFormTolerance = 1.e-5,
                   kStatusMismatchTolerance = 1.e-4, kGPUErrorTolerance = 5.e-4;
  constexpr double kRowMomentumTolerance = 1.e-6, kRowErrorTolerance = 3.e-6;

  // the position unit of the comparison of lst::closestApproach with the exact closest approach
  // (testPixelSegmentClosestApproach): its Newton search and float rounding, and the float rounding of the stored state
  // carried over the path length from the state point to the beam line
  double positionUnit(TestState const& state, float bField) {
    const double momentumRatio = std::sqrt(1. + state.cot * state.cot);
    const double arcPerRadian = state.pt * momentumRatio / bField;
    const double pathLength = state.arcToHit * momentumRatio;
    const double hitDistance = std::abs(state.row.x) + std::abs(state.row.y) + std::abs(state.row.z);
    return kFloatPosition + (kNewtonTolerance + kFloatRounding * momentumRatio * momentumRatio) * arcPerRadian +
           kFloatRounding * (hitDistance + 4. * pathLength);
  }

  // The pixel-track state of the generating helix of a state: its exact transverse closest approach to the beam-spot
  // point (x0, y0), on the circle along the line from the centre to that point, in double; the position there from
  // the helix. Returns (phi, tip, q/pT, cot(theta), zip) with tip = -dxy and zip = dz relative to (x0, y0, z0).
  void pixelTrackState(TestState const& state, double bField, double pixelState[5]) {
    const double w = -state.charge * bField / state.pt;  // dphi / ds_T
    const double centreX = state.vertex[0] - std::sin(state.phi0) / w;
    const double centreY = state.vertex[1] + std::cos(state.phi0) / w;
    const double x0 = state.beamLine.position.x, y0 = state.beamLine.position.y, z0 = state.beamLine.position.z;
    const double distance = std::hypot(x0 - centreX, y0 - centreY);
    const double pcaX = centreX + (x0 - centreX) / (std::abs(w) * distance);
    const double pcaY = centreY + (y0 - centreY) / (std::abs(w) * distance);
    // the momentum direction (cos phi, sin phi) is perpendicular to the radius: (-sin phi, cos phi) = -w (pca - centre)
    const double phiPCA = std::atan2(w * (pcaX - centreX), -w * (pcaY - centreY));
    const double arc = std::remainder(phiPCA - state.phi0, 2. * M_PI) / w;
    double position[3], phi;
    blfTestStates::helixAt(state, bField, arc, position, phi);
    const double cosPhi = std::cos(phi), sinPhi = std::sin(phi);
    const double dxy = -(position[0] - x0) * sinPhi + (position[1] - y0) * cosPhi;
    const double dz = (position[2] - z0) - ((position[0] - x0) * cosPhi + (position[1] - y0) * sinPhi) * state.cot;
    pixelState[0] = std::remainder(phi, 2. * M_PI);
    pixelState[1] = -dxy;
    pixelState[2] = state.charge / state.pt;
    pixelState[3] = state.cot;
    pixelState[4] = dz;
  }

  struct BothPathsKernel {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  lst::BLFStateRow const* __restrict__ rows,
                                  BeamLine const* __restrict__ beamLines,
                                  reco::TrackSoAConstView tracks,
                                  int8_t const* __restrict__ givenCharges,
                                  float bField,
                                  Result* __restrict__ fromState,
                                  Result* __restrict__ fromPixelTrack,
                                  int32_t nStates) const {
      for (int32_t i : cms::alpakatools::uniform_elements(acc, nStates)) {
        fromState[i] = lst::closestApproach(rows[i], lst::UniformField(bField), beamLines[i]);
        fromPixelTrack[i] = lst::closestApproachFromPixelTrack(tracks, i, bField, givenCharges[i]);
      }
    }
  };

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

  // onCPU: the tolerances of lst::closestApproach on the host; else those of a GPU
  bool compare(std::vector<TestState> const& states,
               float bField,
               int8_t const* givenCharges,
               Result const* fromState,
               Result const* fromPixelTrack,
               bool onCPU) {
    const int nStates = states.size();
    const double positionUnits = onCPU ? kPositionUnits : 2. * kPositionUnits;
    const double momentumTolerance = (onCPU ? kMomentumTolerance : 2. * kMomentumTolerance) + kRowMomentumTolerance;
    const double errorTolerance = kClosedFormTolerance + kRowErrorTolerance + (onCPU ? 0. : kGPUErrorTolerance);
    int nAsserted = 0, nNotValid = 0, nPixelTrackNotValid = 0, nChargeMismatch = 0, nCompared = 0;
    MaxDifference dxy, dz, momentum, ptErr, etaErr;
    for (int i = 0; i < nStates; ++i) {
      TestState const& state = states[i];
      if (blfTestStates::turnAngle(state, bField) > blfTestStates::kMaxTurnAngle)
        continue;
      ++nAsserted;
      Result const& a = fromState[i];
      Result const& b = fromPixelTrack[i];
      if (b.status != Result::kValid) {
        ++nPixelTrackNotValid;
        continue;
      }
      if (a.status != Result::kValid) {
        ++nNotValid;
        continue;
      }
      ++nCompared;
      // the charge of lst::closestApproach is that of the stored state, that of the function on the pixel-track state
      // the one it was given
      nChargeMismatch += a.charge == state.row.charge && b.charge == givenCharges[i] ? 0 : 1;
      const double unit = positionUnit(state, bField);
      // the float rounding of tip and zip in the pixel-track row
      const double rowRounding = kFloatRounding * (std::abs(b.dxy) + std::abs(b.dz));
      dxy.update(std::max(0., std::abs(a.dxy - b.dxy) - rowRounding) / unit, i);
      dz.update(std::max(0., std::abs(a.dz - b.dz) - rowRounding) / unit, i);
      momentum.update(std::hypot(a.px - b.px, a.py - b.py, a.pz - b.pz) / std::hypot(b.px, b.py, b.pz), i);
      ptErr.update(std::abs(a.ptErr - b.ptErr) / b.ptErr, i);
      etaErr.update(std::abs(a.etaErr - b.etaErr) / b.etaErr, i);
    }
    std::cout << "  " << nStates << " states, " << nAsserted << " asserted (turning angle up to "
              << blfTestStates::kMaxTurnAngle << " rad), " << nCompared << " compared; not valid: " << nNotValid
              << " from the stored state, " << nPixelTrackNotValid << " from the pixel-track state; " << nChargeMismatch
              << " with a charge other than expected (the state's from the stored state, the given one from the "
              << "pixel-track state)\n"
              << "  max |dxy difference| " << dxy.value << " position units beyond the row rounding (state "
              << dxy.index << "), |dz difference| " << dz.value << " (state " << dz.index << ")\n"
              << "  max |momentum difference| / |p| " << momentum.value << " (state " << momentum.index << ")\n"
              << "  max relative difference: ptErr " << ptErr.value << " (state " << ptErr.index << "), etaErr "
              << etaErr.value << " (state " << etaErr.index << ")\n";
    const double notValidTolerance = onCPU ? 0. : kStatusMismatchTolerance * nStates;
    const bool failed = nPixelTrackNotValid != 0 || !(nNotValid <= notValidTolerance) || nChargeMismatch != 0 ||
                        !(nAsserted >= 0.95 * nStates) || !(dxy.value < positionUnits) || !(dz.value < positionUnits) ||
                        !(momentum.value < momentumTolerance) || !(ptErr.value < errorTolerance) ||
                        !(etaErr.value < errorTolerance);
    std::cout << (failed ? "  FAILED" : "  passed") << " (tolerances: not valid from the stored state "
              << notValidTolerance << ", dxy and dz " << positionUnits << " units, momentum " << momentumTolerance
              << ", ptErr and etaErr " << errorTolerance << ")\n";
    return failed;
  }

}  // namespace

int main() {
  auto const& devices = cms::alpakatools::devices<Platform>();
  if (devices.empty()) {
    std::cerr << "No devices available for the " EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE) " backend, "
      "the test will be skipped.\n";
    exit(EXIT_FAILURE);
  }

  const float bField = blfTestStates::bField();
  std::vector<TestState> states = blfTestStates::makeStates(100000, 20261028);
  const int32_t nStates = states.size();

  PortableHostCollection<reco::TrackSoA> tracksHost(cms::alpakatools::host(), nStates);
  auto rowsHost = cms::alpakatools::make_host_buffer<lst::BLFStateRow[], Platform>(nStates);
  auto givenChargesHost = cms::alpakatools::make_host_buffer<int8_t[], Platform>(nStates);
  auto beamLinesHost = cms::alpakatools::make_host_buffer<BeamLine[], Platform>(nStates);
  auto fromStateHost = cms::alpakatools::make_host_buffer<Result[], Platform>(nStates);
  auto fromPixelTrackHost = cms::alpakatools::make_host_buffer<Result[], Platform>(nStates);
  auto view = tracksHost.view();
  view.nTracks() = nStates;
  for (int32_t i = 0; i < nStates; ++i) {
    TestState& state = states[i];
    // no tilt: the pixel-track state is relative to the beam-spot point
    state.beamLine.direction = {0.f, 0.f, 1.f};
    double pixelState[5];
    pixelTrackState(state, bField, pixelState);
    for (int k = 0; k < 5; ++k)
      view[i].state()(k) = pixelState[k];
    for (int k = 0; k < 15; ++k)
      view[i].covariance()(k) = 0.f;
    view[i].covariance()(9) = double(state.row.covCircle[5]) / (double(bField) * bField);
    view[i].covariance()(12) = state.row.covLine[0];
    rowsHost[i] = state.row;
    // the charge given to the function on the pixel-track state: the state's, the opposite for one state in seven
    givenChargesHost[i] = i % 7 == 6 ? -state.charge : state.charge;
    beamLinesHost[i] = state.beamLine;
  }

  bool failed = false;
  for (auto const& device : devices) {
    Queue queue(device);
    DeviceCollection<reco::TrackSoA> tracks(queue, nStates);
    alpaka::memcpy(queue, tracks.buffer(), tracksHost.buffer());
    auto rows = cms::alpakatools::make_device_buffer<lst::BLFStateRow[]>(queue, nStates);
    auto beamLines = cms::alpakatools::make_device_buffer<BeamLine[]>(queue, nStates);
    auto givenCharges = cms::alpakatools::make_device_buffer<int8_t[]>(queue, nStates);
    auto fromState = cms::alpakatools::make_device_buffer<Result[]>(queue, nStates);
    auto fromPixelTrack = cms::alpakatools::make_device_buffer<Result[]>(queue, nStates);
    alpaka::memcpy(queue, rows, rowsHost);
    alpaka::memcpy(queue, beamLines, beamLinesHost);
    alpaka::memcpy(queue, givenCharges, givenChargesHost);

    const auto workDiv = cms::alpakatools::make_workdiv<Acc1D>(cms::alpakatools::divide_up_by(nStates, 128), 128);
    alpaka::exec<Acc1D>(queue,
                        workDiv,
                        BothPathsKernel{},
                        rows.data(),
                        beamLines.data(),
                        tracks.const_view(),
                        givenCharges.data(),
                        bField,
                        fromState.data(),
                        fromPixelTrack.data(),
                        nStates);
    alpaka::memcpy(queue, fromStateHost, fromState);
    alpaka::memcpy(queue, fromPixelTrackHost, fromPixelTrack);
    alpaka::wait(queue);

    std::cout << EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE) " " << alpaka::getName(device) << "\n";
    failed = compare(states,
                     bField,
                     givenChargesHost.data(),
                     fromStateHost.data(),
                     fromPixelTrackHost.data(),
                     std::is_same_v<Device, alpaka::DevCpu>) ||
             failed;
  }
  return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
