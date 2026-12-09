// Unit test of the seed-state fit of the LST track candidates (RecoTracker/LSTCore/interface/alpaka/TCSeedStateFit.h),
// run end to end through its launcher on every device of the backend, on a synthetic event: noiseless helices in a
// uniform 3.8 T field (T5, T4, pT3, pT5 of 8 to 18 hits, and edge cases) and candidates made to end in every status.
// Checked: rows, statuses, fitted-hit counts and state hits against expectations; the kOk states against the truth
// with the tolerances of LSTInputDeviceTestTracks.h; the covariances of the fitted OT hits, which the fit computes from
// the local variances and frames of their modules in the OT module table, against the host; the counters; rows
// independent of the candidate order and of junk rows beyond the candidate count. With the fit corrections (uniform
// maps) and the outer-tracker strip rules (the hits moved along their strips, the partner sensors, both): the statuses
// counted, the state on the hit of the fit without the rules, the number of fitted hits unchanged by the move, and the
// rows independent of the candidate order, which reads and writes the strip-rule records of each candidate. The fits
// of all sizes in one kernel launch: the rows and counters of the per-size launches, bit for bit, without and with the
// corrections and the strip rules. The cap of the fit size (maxFitHits), in both launch layouts, without and with the
// corrections: with the largest fit size, the rows of the fit without the cap, bit for bit; with a lower cap, a
// candidate fitted with at most the cap's hits as without it, bit for bit, and one with more fitted with the cap's
// hits, those of a host reference of the rule above the largest size, with its state on the same hit. The choice of
// the hits above the fit size that keeps the macro-pixel hits of the PS modules (preferMacroPixelHits), on pT5 and T5
// candidates of PS, 2S and one-hit modules under every cap: the hits of a host reference of the rule, itself checked on
// worked examples, the state on the outermost hit, and the rows of the switch off where nothing is dropped; on the main
// event, the rows of the switch off for the candidates fitted with all their hits.

#include <Eigen/Core>  // before the SoA headers with Eigen columns

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "DataFormats/TrackingRecHitSoA/interface/alpaka/Phase2OTRecHitsSoACollection.h"
#include "FWCore/Utilities/interface/stringize.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/devices.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "RecoLocalTracker/Phase2TrackerRecHits/interface/alpaka/Phase2OTModuleParamsCollection.h"
#include "RecoTracker/LSTCore/interface/OTHitCovariance.h"
#include "RecoTracker/LSTCore/interface/TCSeedStatesHostCollection.h"
#include "RecoTracker/LSTCore/interface/alpaka/LST.h"
#include "RecoTracker/LSTCore/interface/alpaka/LSTInputDeviceCollection.h"
#include "RecoTracker/LSTCore/interface/alpaka/TCSeedStateFit.h"
#include "RecoTracker/LSTCore/interface/alpaka/TCSeedStatesDeviceCollection.h"
#include "RecoTracker/LSTCore/interface/alpaka/TrackCandidatesDeviceCollection.h"
#include "RecoTracker/PixelTrackFitting/interface/BLBFieldMap.h"
#include "RecoTracker/PixelTrackFitting/interface/BLMaterialMap.h"
#include "RecoTracker/LST/test/BLFTestStates.h"
#include "RecoTracker/LST/test/alpaka/LSTInputDeviceTestTracks.h"
#include "RecoTracker/LST/test/alpaka/TCSeedStateTestEvent.h"

using namespace ALPAKA_ACCELERATOR_NAMESPACE;

namespace {

  namespace tc = ALPAKA_ACCELERATOR_NAMESPACE::lst::tcSeedState;
  using namespace ALPAKA_ACCELERATOR_NAMESPACE::lstInputDeviceTest;
  // the test surfaces, not the geometry class of the same name that LST.h brings in
  using ALPAKA_ACCELERATOR_NAMESPACE::lstInputDeviceTest::Surface;
  using ::lst::LSTObjType;
  using tcSeedStateTest::Candidate;
  using tcSeedStateTest::Event;
  using tcSeedStateTest::Ref;
  using tcSeedStateTest::Row;
  using tcSeedStateTest::sameBits;

  constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

  // ---------------------------------------------------------------------------------------------------------------
  // The event

  // what a candidate must give
  struct Expected {
    SeedStateStatus status;
    uint32_t nFit;
    uint32_t stateHit;
    int track = -1;  // the generated track and its hit the state sits on, for the truth (kOk)
    int node = -1;
  };

  struct Builder {
    float bField;
    Event event;
    std::vector<GeneratedTrack> tracks;
    std::vector<Expected> expected;  // one per candidate
    std::vector<std::string> incomplete;
    std::map<std::pair<bool, double>, TestHit> moduleFrames;  // the first hit on each OT surface (barrel, radius or z)

    // a row from a hit of a generated track: its position and its global covariance from its module frame
    static Row rowOf(TestHit const& hit, uint32_t detId, uint32_t idx) {
      Row row{hit.x, hit.y, hit.z, {}, detId, idx};
      fit::hitCovariance(frameOf(hit), hit.varX, hit.varY, row.cov);
      return row;
    }

    // an OT row, with the local variances and the module frame from which the fit computes its covariance
    Ref addOT(TestHit const& hit) {
      Row row = rowOf(hit, 0x10000000u + event.nOT(), 0);
      row.varX = hit.varX;
      row.varY = hit.varY;
      row.module = event.moduleOf(frameOf(hit));
      event.ot.push_back(row);
      return {false, event.nOT() - 1};
    }

    // a pixel track of nHits hits whose slots hold the given pixel hits, then copies of the given OT rows
    uint32_t addPixelTrack(std::vector<TestHit> const& pixelHits, std::vector<Ref> const& otHits, uint32_t nHits) {
      tcSeedStateTest::PixelTrack track{static_cast<uint32_t>(event.it.size()),
                                        static_cast<uint32_t>(pixelHits.size() + otHits.size()),
                                        nHits,
                                        static_cast<uint32_t>(10 + 2 * event.pixelTracks.size())};
      for (auto const& hit : pixelHits)
        event.it.push_back(rowOf(hit, ::lst::kPixelModuleId, 7000u + uint32_t(event.it.size())));
      for (Ref ot : otHits) {
        Row row = event.ot[ot.row];
        row.idx = ot.row;
        event.it.push_back(row);
      }
      event.pixelTracks.push_back(track);
      return event.pixelTracks.size() - 1;
    }

    int generateTrack(std::string const& label, Helix const& helix, std::vector<Surface> const& surfaces) {
      tracks.push_back(generate(helix, surfaces, bField, nullptr));
      // the OT hits on a surface that an earlier track crossed sit on the module of that surface and take its frame, so
      // that the rows of different tracks share a module
      for (std::size_t i = 0; i < tracks.back().hits.size(); ++i) {
        if (!surfaces[i].isOT)
          continue;
        TestHit& hit = tracks.back().hits[i];
        auto const [module, isNew] = moduleFrames.try_emplace({surfaces[i].barrel, surfaces[i].value}, hit);
        if (!isNew) {
          std::copy(module->second.origin, module->second.origin + 3, hit.origin);
          std::copy(module->second.rotation, module->second.rotation + 9, hit.rotation);
        }
      }
      if (!tracks.back().complete)
        incomplete.push_back(label);
      return tracks.size() - 1;
    }

    // A candidate from a helix through nPixel pixel surfaces (the slots of its pixel track, nHits hits) and then OT
    // modules of two sensors (the OT layer slots from 2 up): every hit fitted, or for more than 14 hits the pixel
    // hits and a stride of the OT hits; the state on the outermost OT hit.
    Candidate& addHelixCandidate(std::string const& label,
                                 LSTObjType type,
                                 Helix const& helix,
                                 std::vector<Surface> const& surfaces,
                                 int nPixel,
                                 uint32_t nHits,
                                 uint32_t nFit) {
      const int track = generateTrack(label, helix, surfaces);
      std::vector<TestHit> const& hits = tracks[track].hits;
      std::vector<TestHit> pixelHits(hits.begin(), hits.begin() + std::min<std::size_t>(nPixel, hits.size()));
      std::vector<Ref> ot;
      for (std::size_t i = nPixel; i < hits.size(); ++i)
        ot.push_back(addOT(hits[i]));
      Candidate& candidate = event.addCandidate(label, type, ::lst::kInvalidU32Idx);
      if (nPixel > 0)
        event.setPixelSlots(candidate, addPixelTrack(pixelHits, {}, nHits));
      for (std::size_t m = 0; m + 1 < ot.size(); m += 2) {
        candidate.slots[2 + m / 2][0] = ot[m];
        candidate.slots[2 + m / 2][1] = ot[m + 1];
      }
      expected.push_back({SeedStateStatus::kOk,
                          nFit,
                          ot.empty() ? ::lst::kInvalidU32Idx : ::lst::encodeStateHitOT(ot.back().row),
                          track,
                          int(hits.size()) - 1});
      return candidate;
    }
  };

  // OT barrel modules of two sensors 0.4 cm apart at the given radii
  std::vector<Surface> barrelModules(std::vector<double> const& radii) {
    std::vector<Surface> surfaces;
    for (double r : radii) {
      surfaces.push_back(otBarrel(r));
      surfaces.push_back(otBarrel(r + 0.4));
    }
    return surfaces;
  }
  // OT endcap modules of two sensors 0.4 cm apart at the given |z|, on the side of cot
  std::vector<Surface> endcapModules(std::vector<double> const& zs, double cot) {
    const double side = cot > 0. ? 1. : -1.;
    std::vector<Surface> surfaces;
    for (double z : zs) {
      surfaces.push_back(otDisc(side * z));
      surfaces.push_back(otDisc(side * (z + 0.4)));
    }
    return surfaces;
  }
  std::vector<Surface> pixelBarrel4() {
    std::vector<Surface> surfaces;
    surfaces.reserve(kPixelBarrelRadii.size());
    for (double r : kPixelBarrelRadii)
      surfaces.push_back(pixelBarrel(r));
    return surfaces;
  }
  template <typename... Lists>
  std::vector<Surface> join(Lists const&... lists) {
    std::vector<Surface> all;
    (all.insert(all.end(), lists.begin(), lists.end()), ...);
    return all;
  }

  const std::vector<double> kRadii7 = {23.0, 35.7, 50.8, 68.6, 88.6, 100.0, 108.0};
  std::vector<double> radii(int n) { return std::vector<double>(kRadii7.begin(), kRadii7.begin() + n); }

  Helix helix(double pt, int charge, double phi0, double cot) { return {{0.02, -0.01, 0.5}, phi0, pt, cot, charge}; }

  Builder buildEvent(float bField) {
    Builder builder{bField, {}, {}, {}, {}, {}};
    Event& event = builder.event;

    // every hit fitted, T5 and T4 of 8 to 14 hits, central and forward, both charges
    builder.addHelixCandidate("T5, 10 hits", LSTObjType::T5, helix(5., 1, 0.3, 0.4), barrelModules(radii(5)), 0, 0, 10);
    builder.addHelixCandidate(
        "T5, 12 hits", LSTObjType::T5, helix(2., -1, 2.1, -0.7), barrelModules(radii(6)), 0, 0, 12);
    builder.addHelixCandidate(
        "T5, 14 hits", LSTObjType::T5, helix(50., 1, -2.8, 0.1), barrelModules(radii(7)), 0, 0, 14);
    builder.addHelixCandidate(
        "T4, 8 hits", LSTObjType::T4, helix(1.2, -1, -1.0, 0.9), barrelModules(radii(4)), 0, 0, 8);
    builder.addHelixCandidate("T5 forward, 10 hits",
                              LSTObjType::T5,
                              helix(3., 1, 1.3, 4.),
                              endcapModules({131., 155., 185., 220., 265.}, 4.),
                              0,
                              0,
                              10);
    // a T5 holding a pixel seed index: its row holds none
    builder
        .addHelixCandidate(
            "T5 holding pixelSeedIndex 7", LSTObjType::T5, helix(8., -1, 0.9, -0.2), barrelModules(radii(5)), 0, 0, 10)
        .pixelSeedIndex = 7;

    // pT3 and pT5: the pixel hits from hitsIT
    builder.addHelixCandidate("pT3, 10 hits",
                              LSTObjType::pT3,
                              helix(4., -1, -0.4, 0.3),
                              join(pixelBarrel4(), barrelModules(radii(3))),
                              4,
                              4,
                              10);
    builder.addHelixCandidate("pT5, 14 hits",
                              LSTObjType::pT5,
                              helix(20., 1, 2.6, -0.5),
                              join(pixelBarrel4(), barrelModules(radii(5))),
                              4,
                              4,
                              14);
    // a pixel track of 6 hits: its slots hold its hits 0, 1, 2 and 5
    builder.addHelixCandidate("pT5, 14 hits, a pixel track of 6 hits",
                              LSTObjType::pT5,
                              helix(10., -1, 1.7, 0.6),
                              join(pixelBarrel4(), barrelModules(radii(5))),
                              4,
                              6,
                              14);
    // 4 pixel and 14 OT hits: the pixel hits and a stride of 10 OT hits, the outermost last
    builder.addHelixCandidate("pT5, 18 hits",
                              LSTObjType::pT5,
                              helix(30., 1, -1.9, 0.2),
                              join(pixelBarrel4(), barrelModules(radii(7))),
                              4,
                              4,
                              14);
    {
      // the pixel track's last slot is the candidate's first OT hit: the copy in the pLS slot is fitted, the OT slot's
      // is not; 9 hits, one dropped
      const std::string label = "pT3, an OT hit shared with the pixel track";
      std::vector<Surface> pixel3 = pixelBarrel4();
      pixel3.resize(3);
      const int track = builder.generateTrack(label, helix(6., 1, 0.1, -0.3), join(pixel3, barrelModules(radii(3))));
      auto const& hits = builder.tracks[track].hits;
      std::vector<Ref> ot;
      for (std::size_t i = 3; i < hits.size(); ++i)
        ot.push_back(builder.addOT(hits[i]));
      const uint32_t pixel =
          builder.addPixelTrack(std::vector<TestHit>(hits.begin(), hits.begin() + 3), {ot.front()}, 5);
      Candidate& candidate = event.addCandidate(label, LSTObjType::pT3, 0);
      event.setPixelSlots(candidate, pixel);
      for (int m = 0; m < 3; ++m) {
        candidate.slots[2 + m][0] = ot[2 * m];
        candidate.slots[2 + m][1] = ot[2 * m + 1];
      }
      builder.expected.push_back(
          {SeedStateStatus::kOk, 8, ::lst::encodeStateHitOT(ot.back().row), track, int(hits.size()) - 1});
    }
    {
      // the outer hit of the outermost module moved onto the transverse position of its inner hit: the pair is
      // degenerate, its inner hit is the last node; 9 hits, one dropped
      const std::string label = "T5, a degenerate outermost pair";
      const int track = builder.generateTrack(label, helix(15., -1, -2.2, 0.5), barrelModules(radii(5)));
      TestHit moved = builder.tracks[track].hits[9];
      moved.x = builder.tracks[track].hits[8].x;
      moved.y = builder.tracks[track].hits[8].y;
      std::vector<Ref> ot;
      ot.reserve(9);
      for (int i = 0; i < 9; ++i)
        ot.push_back(builder.addOT(builder.tracks[track].hits[i]));
      ot.push_back(builder.addOT(moved));
      Candidate& candidate = event.addCandidate(label, LSTObjType::T5, ::lst::kInvalidU32Idx);
      for (int m = 0; m < 5; ++m) {
        candidate.slots[2 + m][0] = ot[2 * m + 1];
        candidate.slots[2 + m][1] = ot[2 * m];
      }
      builder.expected.push_back({SeedStateStatus::kOk, 8, ::lst::encodeStateHitOT(ot[8].row), track, 8});
    }
    {
      // the pixel hits outside the OT hits (a pT3 of outer pixel hits): the state on pixel slot 3 of a 6-hit pixel
      // track, its hit 5
      const std::string label = "pT3, the state on a pixel hit";
      std::vector<Surface> outer;
      for (double r : {68.6, 88.6, 100.0, 108.0})
        outer.push_back(pixelBarrel(r));
      const int track = builder.generateTrack(label, helix(25., 1, 0.6, 0.2), join(barrelModules(radii(3)), outer));
      auto const& hits = builder.tracks[track].hits;
      std::vector<Ref> ot;
      ot.reserve(6);
      for (int i = 0; i < 6; ++i)
        ot.push_back(builder.addOT(hits[i]));
      const uint32_t pixel = builder.addPixelTrack(std::vector<TestHit>(hits.begin() + 6, hits.end()), {}, 6);
      Candidate& candidate = event.addCandidate(label, LSTObjType::pT3, 0);
      event.setPixelSlots(candidate, pixel);
      for (int m = 0; m < 3; ++m) {
        candidate.slots[2 + m][0] = ot[2 * m];
        candidate.slots[2 + m][1] = ot[2 * m + 1];
      }
      builder.expected.push_back({SeedStateStatus::kOk, 10, ::lst::encodeStateHitPixel(5), track, 9});
    }

    // not fitted
    {
      const std::string label = "pLS";
      const int track = builder.generateTrack(label, helix(3., -1, 1.1, 0.1), pixelBarrel4());
      const uint32_t pixel = builder.addPixelTrack(builder.tracks[track].hits, {}, 4);
      Candidate& candidate = event.addCandidate(label, LSTObjType::pLS, 0);
      event.setPLSSlots(candidate, pixel);
      builder.expected.push_back({SeedStateStatus::kNotFitted, 0, ::lst::kInvalidU32Idx});
    }
    {
      const std::string label = "pLS, a pixel track of 5 hits";
      const int track = builder.generateTrack(label, helix(1.5, 1, -2.5, -0.8), pixelBarrel4());
      const uint32_t pixel = builder.addPixelTrack(builder.tracks[track].hits, {}, 5);
      Candidate& candidate = event.addCandidate(label, LSTObjType::pLS, 0);
      event.setPLSSlots(candidate, pixel);
      builder.expected.push_back({SeedStateStatus::kNotFitted, 0, ::lst::kInvalidU32Idx});
    }
    builder.addHelixCandidate(
        "T4, 4 hits: too few", LSTObjType::T4, helix(2., 1, 0.2, 0.), barrelModules(radii(2)), 0, 0, 0);
    builder.expected.back() = {SeedStateStatus::kNotFitted, 0, ::lst::kInvalidU32Idx};

    // the checks of the state
    {
      builder.addHelixCandidate(
          "T5, a NaN position", LSTObjType::T5, helix(4., -1, 2.9, 0.3), barrelModules(radii(5)), 0, 0, 10);
      event.ot[event.index(event.candidates.back().slots[4][0])].x = kNaN;
      builder.expected.back().status = SeedStateStatus::kNonFinite;
    }
    {
      // negative hit variances make every hit weight negative: the solve stays finite, the variances do not stay
      // positive
      builder.addHelixCandidate(
          "T5, negative hit variances", LSTObjType::T5, helix(20., 1, -0.7, -0.2), barrelModules(radii(5)), 0, 0, 10);
      for (int slot = 2; slot <= 6; ++slot)
        for (int k = 0; k < 2; ++k) {
          Row& row = event.ot[event.candidates.back().slots[slot][k].row];
          for (float& value : row.cov)
            value = -value;
          row.varX = -row.varX;
          row.varY = -row.varY;
        }
      builder.expected.back().status = SeedStateStatus::kNonPositiveVariance;
    }
    {
      // The zigzag of the device LST input's test (testLSTInputDeviceKernels.dev.cc): the three hits that set the
      // fit's charge (first, middle, last) bend one way by 1 um, the two others lie 50 um on the other side; with
      // 100 um errors the fitted curvature has the opposite sign. Its 5 hits in three slots, the last one holding one
      // hit twice.
      const double xs[5] = {3., 7., 11., 15., 19.}, ys[5] = {0., -50e-4, 1e-4, -50e-4, 0.};
      std::vector<Ref> ot;
      for (int i = 0; i < 5; ++i) {
        TestHit hit{};
        hit.x = xs[i];
        hit.y = ys[i];
        hit.z = 0.1 * xs[i];
        const double azimuth = std::atan2(ys[i], xs[i]);
        const float axes[9] = {float(-std::sin(azimuth)),
                               float(std::cos(azimuth)),
                               0.f,
                               0.f,
                               0.f,
                               1.f,
                               float(std::cos(azimuth)),
                               float(std::sin(azimuth)),
                               0.f};
        std::copy(axes, axes + 9, hit.rotation);
        hit.origin[0] = hit.x;
        hit.origin[1] = hit.y;
        hit.origin[2] = hit.z;
        hit.varX = hit.varY = 1e-4;
        ot.push_back(builder.addOT(hit));
      }
      Candidate& candidate = event.addCandidate("T5, zigzag", LSTObjType::T5, ::lst::kInvalidU32Idx);
      candidate.slots[2][0] = ot[0];
      candidate.slots[2][1] = ot[1];
      candidate.slots[3][0] = ot[2];
      candidate.slots[3][1] = ot[3];
      candidate.slots[4][0] = ot[4];
      candidate.slots[4][1] = ot[4];
      builder.expected.push_back({SeedStateStatus::kChargeMismatch, 5, ::lst::encodeStateHitOT(ot[4].row)});
    }
    return builder;
  }

  // pT3 candidates whose pixel track's OT hit and the inner hit of their first OT slot, two different OT rows, have the
  // same transverse position and are 0.147 cm apart in z (two rechits in one macro-pixel column of a PS module): the
  // one on the helix is the one closer to the origin, in the pixel track or in the OT slot. Only that one is fitted;
  // two consecutive nodes of no transverse separation would make the circle fit non-finite. 9 hits, one dropped.
  Builder buildCoincidentEvent(float bField) {
    Builder builder{bField, {}, {}, {}, {}, {}};
    Event& event = builder.event;
    for (bool inPixelTrack : {true, false}) {
      const std::string label = std::string("pT3, an OT hit of the pixel track at the transverse position of an OT ") +
                                "slot hit, the one on the helix in the " + (inPixelTrack ? "pixel track" : "OT slot");
      std::vector<Surface> pixel3 = pixelBarrel4();
      pixel3.resize(3);
      const int track = builder.generateTrack(label,
                                              inPixelTrack ? helix(6., 1, 0.1, -0.3) : helix(9., -1, 2.4, 0.5),
                                              join(pixel3, barrelModules(radii(3))));
      auto const& hits = builder.tracks[track].hits;
      std::vector<Ref> ot;
      for (std::size_t i = 3; i < hits.size(); ++i)
        ot.push_back(builder.addOT(hits[i]));
      // the other rechit: the first OT hit moved away from the origin along z, on the same module
      TestHit moved = hits[3];
      moved.z += moved.z < 0.f ? -0.147f : 0.147f;
      const Ref other = builder.addOT(moved);
      const uint32_t pixel = builder.addPixelTrack(
          std::vector<TestHit>(hits.begin(), hits.begin() + 3), {inPixelTrack ? ot.front() : other}, 5);
      Candidate& candidate = event.addCandidate(label, LSTObjType::pT3, 0);
      event.setPixelSlots(candidate, pixel);
      candidate.slots[2][0] = inPixelTrack ? other : ot[0];
      candidate.slots[2][1] = ot[1];
      for (int m = 1; m < 3; ++m) {
        candidate.slots[2 + m][0] = ot[2 * m];
        candidate.slots[2 + m][1] = ot[2 * m + 1];
      }
      builder.expected.push_back(
          {SeedStateStatus::kOk, 8, ::lst::encodeStateHitOT(ot.back().row), track, int(hits.size()) - 1});
    }
    return builder;
  }

  // ---------------------------------------------------------------------------------------------------------------
  // The launcher on an event whose candidate i is candidate order[i]

  // The candidates followed by nSpare rows of junk that the fit must not read, as a track-candidate collection
  // larger than its candidate count holds: every type and an invalid one, pixel seed indices out of range, and hit
  // indices out of range or of a hit of NaN position and covariance (nanHit).
  ::lst::TrackCandidatesBaseHostCollection withSpareRows(::lst::TrackCandidatesBaseHostCollection const& candidates,
                                                         uint32_t nSpare,
                                                         uint32_t nanHit,
                                                         uint32_t nHits) {
    auto const in = candidates.const_view();
    const uint32_t n = in.metadata().size();
    ::lst::TrackCandidatesBaseHostCollection out(cms::alpakatools::host(), n + nSpare);
    auto view = out.view();
    view.nTrackCandidates() = in.nTrackCandidates();
    for (uint32_t i = 0; i < n; ++i) {
      view.trackCandidateType()[i] = in.trackCandidateType()[i];
      view.pixelSeedIndex()[i] = in.pixelSeedIndex()[i];
      view.hitIndices()[i] = in.hitIndices()[i];
    }
    const LSTObjType types[] = {
        LSTObjType::T5, LSTObjType::T4, LSTObjType::pT3, LSTObjType::pT5, LSTObjType::pLS, static_cast<LSTObjType>(90)};
    for (uint32_t s = 0; s < nSpare; ++s) {
      view.trackCandidateType()[n + s] = types[s % 6];
      view.pixelSeedIndex()[n + s] = 0xbad00000u + s;
      for (uint32_t slot = 0; slot < tcSeedStateTest::kLayers; ++slot)
        for (uint32_t k = 0; k < 2; ++k) {
          const uint32_t kind = (s + slot + k) % 3;
          view.hitIndices()[n + s][slot][k] = kind == 0 ? nanHit : kind == 1 ? nHits + 1000 * slot : 0x7ffffff0u + slot;
        }
    }
    return out;
  }

  // with fitInputs, also the hits of each candidate's fit as the fit read them, in candidate order; with
  // fitAllSizesInOneLaunch, the fits of all sizes in one kernel launch; maxFitHits, the cap of the fit size;
  // preferMacroPixelHits, the choice of the hits above the fit size that keeps the macro-pixel hits of PS modules
  ::lst::TCSeedStatesHostCollection runFit(Queue& queue,
                                           Event const& event,
                                           std::vector<uint32_t> const& order,
                                           float bField,
                                           uint32_t nSpare = 0,
                                           uint32_t nanHit = ::lst::kTCEmptyHitIdx,
                                           std::vector<tc::FitInput>* fitInputs = nullptr,
                                           ::lst::FitCorrectionMaps const* maps = nullptr,
                                           tc::StripRuleOptions stripRules = {},
                                           bool fitAllSizesInOneLaunch = false,
                                           uint32_t maxFitHits = tc::kMaxFitHits,
                                           bool preferMacroPixelHits = false) {
    const auto inputHost = tcSeedStateTest::makeInput(event, bField);
    const auto otRecHitsHost = tcSeedStateTest::makeOTRecHits(event);
    const uint32_t nOT = event.nOT(), nIT = event.it.size(), nPLS = event.pixelTracks.size();
    const auto otModulesHost = tcSeedStateTest::makeOTModules(event);
    const uint32_t nTCs = order.size();
    const auto candidatesHost =
        nSpare == 0 ? tcSeedStateTest::makeCandidates(event, order)
                    : withSpareRows(tcSeedStateTest::makeCandidates(event, order), nSpare, nanHit, nOT + nIT);
    ALPAKA_ACCELERATOR_NAMESPACE::lst::LSTInputDeviceCollection input(queue, nOT + nIT, nPLS, nIT);
    alpaka::memcpy(queue, input.buffer(), inputHost.buffer());
    ALPAKA_ACCELERATOR_NAMESPACE::reco::Phase2OTRecHitsSoACollection otRecHits(queue, nOT);
    alpaka::memcpy(queue, otRecHits.buffer(), otRecHitsHost.buffer());
    ALPAKA_ACCELERATOR_NAMESPACE::Phase2OTModuleParamsCollection otModules(queue,
                                                                           otModulesHost.view().metadata().size());
    alpaka::memcpy(queue, otModules.buffer(), otModulesHost.buffer());
    ALPAKA_ACCELERATOR_NAMESPACE::lst::TrackCandidatesBaseDeviceCollection candidates(queue, nTCs + nSpare);
    alpaka::memcpy(queue, candidates.buffer(), candidatesHost.buffer());

    ALPAKA_ACCELERATOR_NAMESPACE::lst::TCSeedStatesDeviceCollection seedStates(queue, nTCs, nTCs);
    auto inputs = cms::alpakatools::make_device_buffer<tc::FitInput[]>(queue, nTCs);
    auto states = cms::alpakatools::make_device_buffer<FittedState[]>(queue, nTCs);
    auto lists = cms::alpakatools::make_device_buffer<uint32_t[]>(queue, tc::kNumFitSizes * nTCs);
    auto counters = cms::alpakatools::make_device_buffer<tc::Counters>(queue);
    std::optional<cms::alpakatools::device_buffer<Device, tc::StripRuleRecords[]>> records;
    if (stripRules.any())
      records.emplace(cms::alpakatools::make_device_buffer<tc::StripRuleRecords[]>(queue, nTCs));
    tc::fitSeedStates(
        queue,
        input.const_view(),
        ::lst::OTHitCovarianceInputs{otRecHits.const_view(), otModules.const_view()},
        candidates.const_view(),
        nTCs,
        seedStates.view(),
        {inputs.data(), states.data(), lists.data(), counters.data(), records ? records->data() : nullptr},
        maps != nullptr,
        maps != nullptr ? *maps : ::lst::FitCorrectionMaps{},
        true,
        stripRules,
        fitAllSizesInOneLaunch,
        maxFitHits,
        preferMacroPixelHits);
    ::lst::TCSeedStatesHostCollection host(cms::alpakatools::host(), nTCs, nTCs);
    alpaka::memcpy(queue, host.buffer(), seedStates.buffer());
    if (fitInputs != nullptr) {
      fitInputs->resize(nTCs);
      alpaka::memcpy(queue, cms::alpakatools::make_host_view(fitInputs->data(), nTCs), inputs);
    }
    alpaka::wait(queue);
    return host;
  }

  // The covariance of every fitted OT hit, which the fit computes from the entry of the OT rechit of its row in the OT
  // module table (the local variances and the frame of its module), against the host computation of its row (Builder::rowOf). A fitted hit is an OT row's if its position is that
  // row's, bit for bit; hits of NaN position are left out.
  void checkOTCovariances(Checks& checks,
                          Builder const& builder,
                          std::vector<uint32_t> const& order,
                          std::vector<tc::FitInput> const& fitInputs,
                          ::lst::TCSeedStatesHostCollection const& result) {
    auto const state = result.const_view().state();
    for (uint32_t i = 0; i < order.size(); ++i) {
      const std::string& label = builder.event.candidates[order[i]].label;
      for (uint32_t k = 0; k < state[i].nFit(); ++k) {
        ::lst::FitHit const& hit = fitInputs[i].hits[k];
        if (std::isnan(hit.x) || std::isnan(hit.y) || std::isnan(hit.z))
          continue;
        for (Row const& row : builder.event.ot) {
          if (!(sameBits(hit.x, row.x) && sameBits(hit.y, row.y) && sameBits(hit.z, row.z)))
            continue;
          const double scale =
              std::max({std::abs(double(row.cov[0])), std::abs(double(row.cov[2])), std::abs(double(row.cov[5]))});
          double deviation = 0.;
          for (int c = 0; c < 6; ++c)
            deviation = std::max(deviation, std::abs(double(hit.cov[c]) - row.cov[c]) / scale);
          checks("fit inputs: OT-hit covariance from the OT module table, host vs kernel", kHitCovariance, "rel")
              .add(deviation, label);
          break;
        }
      }
    }
  }

  // a row as the fit's state
  FittedState fittedState(::lst::TCSeedStatesSoA::ConstView const& view, uint32_t i) {
    auto const state = view.state();
    FittedState fitted;
    fitted.row.x = state[i].x();
    fitted.row.y = state[i].y();
    fitted.row.z = state[i].z();
    fitted.row.phi = state[i].phi();
    fitted.row.cotTheta = state[i].cotTheta();
    fitted.row.kappa = state[i].kappa();
    for (int k = 0; k < 6; ++k)
      fitted.row.covCircle[k] = state.covCircle()[i][k];
    for (int k = 0; k < 3; ++k)
      fitted.row.covLine[k] = state.covLine()[i][k];
    fitted.row.charge = state[i].charge();
    fitted.stateHit = state[i].stateHit();
    fitted.status = state[i].status();
    fitted.nFit = state[i].nFit();
    fitted.refFallback = state[i].refFallback();
    return fitted;
  }

  // every column of row i of a and row j of b, bit for bit
  bool sameRow(::lst::TCSeedStatesSoA::ConstView const& a,
               uint32_t i,
               ::lst::TCSeedStatesSoA::ConstView const& b,
               uint32_t j) {
    const FittedState x = fittedState(a, i), y = fittedState(b, j);
    bool same = sameBits(x.row.x, y.row.x) && sameBits(x.row.y, y.row.y) && sameBits(x.row.z, y.row.z) &&
                sameBits(x.row.phi, y.row.phi) && sameBits(x.row.cotTheta, y.row.cotTheta) &&
                sameBits(x.row.kappa, y.row.kappa) && x.row.charge == y.row.charge && x.stateHit == y.stateHit &&
                x.status == y.status && x.nFit == y.nFit && x.refFallback == y.refFallback;
    for (int k = 0; k < 6; ++k)
      same = same && sameBits(x.row.covCircle[k], y.row.covCircle[k]);
    for (int k = 0; k < 3; ++k)
      same = same && sameBits(x.row.covLine[k], y.row.covLine[k]);
    return same && a.state()[i].type() == b.state()[j].type() &&
           a.state()[i].pixelSeedIndex() == b.state()[j].pixelSeedIndex();
  }

  bool sameCounters(::lst::TCSeedStatesHostCollection const& a, ::lst::TCSeedStatesHostCollection const& b) {
    auto const x = a.const_view().extra(), y = b.const_view().extra();
    return x.nTCs() == y.nTCs() && x.nNotFittedPLS() == y.nNotFittedPLS() && x.nTooFewHits() == y.nTooFewHits() &&
           x.nNonFinite() == y.nNonFinite() && x.nChargeMismatch() == y.nChargeMismatch() &&
           x.nNonPositiveVariance() == y.nNonPositiveVariance();
  }

  struct Counts {
    uint32_t nOk = 0, nNotFittedPLS = 0, nTooFewHits = 0, nNonFinite = 0, nChargeMismatch = 0, nNonPositiveVariance = 0;
  };

  // the rows of an event in candidate order against the expectations, and the counters
  Counts evaluate(Checks& checks,
                  std::string const& prefix,
                  Builder const& builder,
                  std::vector<uint32_t> const& order,
                  ::lst::TCSeedStatesHostCollection const& result) {
    auto const view = result.const_view();
    auto const state = view.state();
    auto const extra = view.extra();
    const uint32_t n = order.size();
    checks(prefix + "rows: one per candidate", 0., "")
        .require(uint32_t(state.metadata().size()) == n && extra.nTCs() == n, prefix);
    checks(prefix + "B: the field of the input", 0., "").require(sameBits(state.B(), builder.bField), prefix);
    Counts counts;
    for (uint32_t i = 0; i < n; ++i) {
      Candidate const& candidate = builder.event.candidates[order[i]];
      Expected const& expected = builder.expected[order[i]];
      const std::string& label = candidate.label;
      const FittedState fitted = fittedState(view, i);
      const bool pixelSeed =
          candidate.type == LSTObjType::pT3 || candidate.type == LSTObjType::pT5 || candidate.type == LSTObjType::pLS;
      checks(prefix + "type", 0., "").require(state[i].type() == candidate.type, label);
      checks(prefix + "pixelSeedIndex: the candidate's for pT3, pT5, pLS, none for T5, T4", 0., "")
          .require(state[i].pixelSeedIndex() == (pixelSeed ? candidate.pixelSeedIndex : ::lst::kInvalidU32Idx), label);
      checks(prefix + "status", 0., "")
          .require(fitted.status == static_cast<uint8_t>(expected.status),
                   label + ": " + statusName(fitted.status) + ", expected " +
                       statusName(static_cast<uint8_t>(expected.status)));
      checks(prefix + "number of fitted hits", 0., "")
          .require(fitted.nFit == expected.nFit,
                   label + ": " + std::to_string(fitted.nFit) + ", expected " + std::to_string(expected.nFit));
      checks(prefix + "state hit", 0., "").require(fitted.stateHit == expected.stateHit, label);
      switch (static_cast<SeedStateStatus>(fitted.status)) {
        case SeedStateStatus::kOk:
          ++counts.nOk;
          break;
        case SeedStateStatus::kNotFitted:
          if (candidate.type == LSTObjType::pLS)
            ++counts.nNotFittedPLS;
          else
            ++counts.nTooFewHits;
          break;
        case SeedStateStatus::kNonFinite:
          ++counts.nNonFinite;
          break;
        case SeedStateStatus::kChargeMismatch:
          ++counts.nChargeMismatch;
          break;
        case SeedStateStatus::kNonPositiveVariance:
          ++counts.nNonPositiveVariance;
          break;
        case SeedStateStatus::kFitFailed:  // the fits with the corrections only, not run here
          break;
      }
      if (expected.status == SeedStateStatus::kNotFitted) {
        auto const& row = fitted.row;
        bool allNaN = std::isnan(row.x) && std::isnan(row.y) && std::isnan(row.z) && std::isnan(row.phi) &&
                      std::isnan(row.cotTheta) && std::isnan(row.kappa);
        for (float value : row.covCircle)
          allNaN = allNaN && std::isnan(value);
        for (float value : row.covLine)
          allNaN = allNaN && std::isnan(value);
        checks(prefix + "unfit rows: NaN state, no charge, no fallback", 0., "")
            .require(allNaN && row.charge == 0 && fitted.refFallback == 0, label);
      }
      if (expected.status == SeedStateStatus::kOk && fitted.status == static_cast<uint8_t>(SeedStateStatus::kOk) &&
          expected.track >= 0) {
        checkTruth(checks, prefix, fitted, builder.tracks[expected.track], expected.node, builder.bField, label);
        checks(prefix + "no reference fallback (earlier nodes more than 2 cm away)", 0., "")
            .require(fitted.refFallback == 0, label);
      }
    }
    checks(prefix + "counters: the statuses of the rows", 0., "")
        .require(extra.nNotFittedPLS() == counts.nNotFittedPLS && extra.nTooFewHits() == counts.nTooFewHits &&
                     extra.nNonFinite() == counts.nNonFinite && extra.nChargeMismatch() == counts.nChargeMismatch &&
                     extra.nNonPositiveVariance() == counts.nNonPositiveVariance,
                 prefix);
    checks(prefix + "counters: an exact partition of the rows", 0., "")
        .require(counts.nOk + extra.nNotFittedPLS() + extra.nTooFewHits() + extra.nNonFinite() +
                         extra.nChargeMismatch() + extra.nNonPositiveVariance() ==
                     extra.nTCs(),
                 prefix);
    return counts;
  }

  // Uniform maps of the fit with the corrections, on the device: a silicon-like X0 density of 0.004 / cm everywhere,
  // Bz = 1 and Br = 0 relative to bFieldOrigin.
  struct DeviceMaps {
    cms::alpakatools::device_buffer<Device, blMaterialMap::Map> rho;
    cms::alpakatools::device_buffer<Device, blBFieldMap::Map> field;
    ::lst::FitCorrectionMaps maps;
  };
  DeviceMaps uniformDeviceMaps(Queue& queue, float bField) {
    auto rho = std::make_unique<blMaterialMap::Map>();
    auto field = std::make_unique<blBFieldMap::Map>();
    constexpr float kX0Density = 0.004f, kSiliconX0 = 9.37f, kSiliconRhoE = 1.1614f, kSiliconLnI = 5.1533f;
    const float fraction = kX0Density * kSiliconX0;
    for (int c = 0; c < blMaterialMap::kSize; ++c) {
      rho->rho[c] = kX0Density;
      rho->dedx[c] = blMaterialMap::DeDx{fraction * kSiliconRhoE, kSiliconLnI, std::log(fraction * kSiliconRhoE)};
    }
    for (int i = 0; i < blBFieldMap::kNNodes; ++i) {
      field->bz[i] = 1.f;
      field->br[i] = 0.f;
    }
    DeviceMaps device{cms::alpakatools::make_device_buffer<blMaterialMap::Map>(queue),
                      cms::alpakatools::make_device_buffer<blBFieldMap::Map>(queue),
                      {}};
    alpaka::memcpy(queue, device.rho, cms::alpakatools::make_host_view(*rho));
    alpaka::memcpy(queue, device.field, cms::alpakatools::make_host_view(*field));
    alpaka::wait(queue);
    device.maps = ::lst::FitCorrectionMaps{device.rho.data(), device.field.data(), static_cast<double>(bField)};
    return device;
  }

  // The fits with the corrections and the strip rules against the fit with the corrections alone (reference): the
  // statuses counted, a fitted state on the reference's hit, the number of fitted hits unchanged without the partners,
  // the counters a partition of the rows with the failed fits; and the rows of the permuted candidates bit for bit.
  void checkStripRules(Checks& checks,
                       std::string const& name,
                       Builder const& builder,
                       std::vector<uint32_t> const& permuted,
                       tc::StripRuleOptions options,
                       ::lst::TCSeedStatesHostCollection const& reference,
                       ::lst::TCSeedStatesHostCollection const& result,
                       ::lst::TCSeedStatesHostCollection const& resultPermuted) {
    auto const view = result.const_view();
    auto const extra = view.extra();
    const uint32_t n = builder.event.candidates.size();
    int counts[6] = {};
    for (uint32_t i = 0; i < n; ++i) {
      const std::string& label = builder.event.candidates[i].label;
      const FittedState fitted = fittedState(view, i);
      const FittedState ref = fittedState(reference.const_view(), i);
      ++counts[std::min<int>(fitted.status, 5)];
      checks(name + ": the type of the row", 0., "")
          .require(view.state()[i].type() == builder.event.candidates[i].type, label);
      if (fitted.nFit > 0 && ref.nFit > 0)
        checks(name + ": the state on the hit of the fit without the rules", 0., "")
            .require(fitted.stateHit == ref.stateHit, label);
      if (!options.partners)
        checks(name + ": the fitted hits of the fit without the rules", 0., "")
            .require(fitted.nFit == ref.nFit && fitted.stateHit == ref.stateHit, label);
      else
        checks(name + ": no more fitted hits than without the rules", 0., "").require(fitted.nFit <= ref.nFit, label);
      if (fitted.status == static_cast<uint8_t>(SeedStateStatus::kOk))
        checks(name + ": a kOk state passes the checks of a stored state", 0., "")
            .require(::lst::checkState(fitted.row) == SeedStateStatus::kOk, label);
    }
    for (uint32_t i = 0; i < n; ++i)
      checks(name + ": the rows of the permuted candidates, bit for bit", 0., "")
          .require(sameRow(resultPermuted.const_view(), i, view, permuted[i]),
                   builder.event.candidates[permuted[i]].label);
    const uint32_t nFitFailed = counts[static_cast<int>(SeedStateStatus::kFitFailed)];
    const uint32_t nOk = counts[static_cast<int>(SeedStateStatus::kOk)];
    checks(name + ": counters and failed fits, an exact partition of the rows", 0., "")
        .require(nOk + nFitFailed + extra.nNotFittedPLS() + extra.nTooFewHits() + extra.nNonFinite() +
                         extra.nChargeMismatch() + extra.nNonPositiveVariance() ==
                     extra.nTCs(),
                 name);
    std::cout << "  " << name << ": " << nOk << " kOk, " << extra.nNotFittedPLS() << " pLS, " << extra.nTooFewHits()
              << " too few hits, " << extra.nNonFinite() << " kNonFinite, " << extra.nChargeMismatch()
              << " kChargeMismatch, " << extra.nNonPositiveVariance() << " kNonPositiveVariance, " << nFitFailed
              << " kFitFailed\n";
  }

  // The positions, among the n hits of a candidate ordered inside out (isPixel per hit), of the m hits of its fit when
  // n is above m + 1 and m is the largest fit size or the cap: every pixel hit, and of the OT hits the first one, then
  // the ones at a uniform stride of nOT / (m - nPixel) rounded to the nearest hit, the outermost one last, and every
  // remaining OT hit once only as many are left as are still wanted. At most m pixel hits.
  std::vector<uint32_t> strideReference(std::vector<bool> const& isPixel, uint32_t m) {
    const int n = isPixel.size();
    const int nPixel = std::count(isPixel.begin(), isPixel.end(), true);
    const int nOT = n - nPixel, nWantOT = static_cast<int>(m) - nPixel;
    const float increment = nWantOT > 0 ? std::max(1.f, static_cast<float>(nOT) / static_cast<float>(nWantOT)) : 1.f;
    std::vector<uint32_t> positions;
    int next = nWantOT <= 0 ? -1 : (nWantOT == 1 ? nOT - 1 : 0), iOT = 0, kOT = 0;
    for (int i = 0; i < n && positions.size() < m; ++i) {
      if (isPixel[i]) {
        positions.push_back(i);
        continue;
      }
      if (iOT == next || nOT - iOT <= nWantOT - kOT) {
        positions.push_back(i);
        ++kOT;
        next = kOT >= nWantOT
                   ? -1
                   : (kOT == nWantOT - 1 ? nOT - 1 : static_cast<int>(static_cast<float>(kOT) * increment + 0.5f));
      }
      ++iOT;
    }
    return positions;
  }

  // the distance in units in the last place of two floats of the same sign; 0 for two NaNs
  uint32_t ulpDistance(float a, float b) {
    if (std::isnan(a) && std::isnan(b))
      return 0;
    const int64_t x = std::bit_cast<int32_t>(a), y = std::bit_cast<int32_t>(b);
    return static_cast<uint32_t>(std::min<int64_t>(std::abs(x - y), std::numeric_limits<uint32_t>::max()));
  }

  // the largest distance in ulp between the floats of row i of a and row j of b
  uint32_t maxUlpOfRows(::lst::TCSeedStatesSoA::ConstView const& a,
                        uint32_t i,
                        ::lst::TCSeedStatesSoA::ConstView const& b,
                        uint32_t j) {
    const FittedState x = fittedState(a, i), y = fittedState(b, j);
    uint32_t worst = std::max({ulpDistance(x.row.x, y.row.x),
                               ulpDistance(x.row.y, y.row.y),
                               ulpDistance(x.row.z, y.row.z),
                               ulpDistance(x.row.phi, y.row.phi),
                               ulpDistance(x.row.cotTheta, y.row.cotTheta),
                               ulpDistance(x.row.kappa, y.row.kappa)});
    for (int k = 0; k < 6; ++k)
      worst = std::max(worst, ulpDistance(x.row.covCircle[k], y.row.covCircle[k]));
    for (int k = 0; k < 3; ++k)
      worst = std::max(worst, ulpDistance(x.row.covLine[k], y.row.covLine[k]));
    return worst;
  }

  // the hits of a generated track in the fit's order: by 3D distance from the origin, as the fit sorts its hits
  std::vector<uint32_t> insideOut(GeneratedTrack const& track) {
    std::vector<uint32_t> order(track.hits.size());
    std::iota(order.begin(), order.end(), 0u);
    auto d2 = [&track](uint32_t i) {
      TestHit const& hit = track.hits[i];
      return hit.x * hit.x + hit.y * hit.y + hit.z * hit.z;
    };
    std::stable_sort(order.begin(), order.end(), [&d2](uint32_t a, uint32_t b) { return d2(a) < d2(b); });
    return order;
  }

  // The fit with the cap maxFitHits (capped, the inputs of its fits cappedInputs) against the fit without it
  // (reference, referenceInputs), candidates in event order: a candidate whose fit without the cap has at most cap
  // hits (its expected fit size: the fit of a NaN hit may count its hits otherwise), its row and fitted hits bit for
  // bit; one with more, of a kOk expectation, a kOk state with cap hits on the
  // same hit; when its fit sees every hit of its generated track (all of them fitted without the cap, or more than one
  // above the largest fit size), the hits of strideReference among them. Returns the candidates checked hit by hit.
  // name: the setting, in the labels of the checks.
  uint32_t checkCap(Checks& checks,
                    std::string const& name,
                    Builder const& builder,
                    uint32_t cap,
                    ::lst::TCSeedStatesHostCollection const& reference,
                    std::vector<tc::FitInput> const& referenceInputs,
                    ::lst::TCSeedStatesHostCollection const& capped,
                    std::vector<tc::FitInput> const& cappedInputs) {
    uint32_t nByHits = 0;
    for (uint32_t i = 0; i < builder.event.candidates.size(); ++i) {
      const std::string label = name + ": " + builder.event.candidates[i].label;
      Expected const& expected = builder.expected[i];
      const FittedState ref = fittedState(reference.const_view(), i), fitted = fittedState(capped.const_view(), i);
      if (expected.nFit <= cap) {
        bool sameHits = true;
        for (uint32_t k = 0; k < expected.nFit; ++k)
          sameHits = sameHits && sameBits(cappedInputs[i].hits[k].x, referenceInputs[i].hits[k].x) &&
                     sameBits(cappedInputs[i].hits[k].y, referenceInputs[i].hits[k].y) &&
                     sameBits(cappedInputs[i].hits[k].z, referenceInputs[i].hits[k].z);
        checks("cap: at most the cap's hits, the row without the cap, bit for bit", 0., "")
            .require(sameRow(capped.const_view(), i, reference.const_view(), i) && sameHits, label);
        continue;
      }
      if (expected.status != SeedStateStatus::kOk || expected.track < 0)
        continue;
      checks("cap: above the cap, a kOk state of the cap's hits on the same hit", 0., "")
          .require(fitted.status == static_cast<uint8_t>(SeedStateStatus::kOk) && fitted.nFit == cap &&
                       fitted.stateHit == ref.stateHit && ::lst::checkState(fitted.row) == SeedStateStatus::kOk,
                   label);
      GeneratedTrack const& track = builder.tracks[expected.track];
      const uint32_t nHits = track.hits.size();
      if (nHits != ref.nFit && nHits <= tc::kMaxFitHits + 1)
        continue;
      if (nHits == cap + 1)
        continue;
      const std::vector<uint32_t> order = insideOut(track);
      std::vector<bool> isPixel;
      for (uint32_t k : order)
        isPixel.push_back(!track.hits[k].isOT);
      const std::vector<uint32_t> positions = strideReference(isPixel, cap);
      bool sameHits = positions.size() == cap;
      for (uint32_t k = 0; sameHits && k < cap; ++k) {
        TestHit const& hit = track.hits[order[positions[k]]];
        sameHits = sameBits(cappedInputs[i].hits[k].x, hit.x) && sameBits(cappedInputs[i].hits[k].y, hit.y) &&
                   sameBits(cappedInputs[i].hits[k].z, hit.z);
      }
      checks("cap: above the cap, the hits of the rule above the largest fit size", 0., "").require(sameHits, label);
      ++nByHits;
    }
    auto const a = capped.const_view().extra(), b = reference.const_view().extra();
    checks("cap: the counters of the selection without the cap", 0., "")
        .require(a.nTCs() == b.nTCs() && a.nNotFittedPLS() == b.nNotFittedPLS() && a.nTooFewHits() == b.nTooFewHits(),
                 name);
    return nByHits;
  }

  // ---------------------------------------------------------------------------------------------------------------
  // The choice of the hits above the fit size that keeps the macro-pixel hits of the PS modules (preferMacroPixelHits)

  // the local y error of the strip sensor of a PS module (2.5 cm strips); its macro-pixel sensor's is kPSSigmaY
  constexpr double kPSStripSigmaY = 2.5 / std::numbers::sqrt3 / 2.;

  // A candidate of the rule: its hits inside out, with the OT layer slot of each (-1 for a pixel hit), its coarse
  // variance and, for an OT hit, its row.
  struct MacroPixelCase {
    std::string label;
    std::vector<TestHit> hits;
    std::vector<int> slot;
    std::vector<float> varY;
    std::vector<uint32_t> row;
  };

  // A candidate of nPixel pixel hits (the first pixel-barrel surfaces, a pixel track of as many hits) and of one OT
  // barrel module of two sensors 0.4 cm apart per entry of `modules`, at the radii of kRadii7, in the OT layer slots
  // from 2 up. Each entry gives the kind of the inner and the outer sensor: 'P' the macro-pixel sensor of a PS module,
  // 'S' its strip sensor, '2' a strip sensor of a 2S module, '-' no hit (the slot then holds one hit).
  MacroPixelCase addMacroPixelCase(Builder& builder,
                                   std::string const& label,
                                   LSTObjType type,
                                   Helix const& helix,
                                   int nPixel,
                                   std::vector<std::string> const& modules) {
    std::vector<Surface> surfaces = pixelBarrel4();
    surfaces.resize(nPixel);
    for (std::size_t m = 0; m < modules.size(); ++m) {
      surfaces.push_back(otBarrel(kRadii7[m]));
      surfaces.push_back(otBarrel(kRadii7[m] + 0.4));
    }
    const int track = builder.generateTrack(label, helix, surfaces);
    std::vector<TestHit>& hits = builder.tracks[track].hits;
    MacroPixelCase out{label, {}, {}, {}, {}};
    for (int i = 0; i < nPixel; ++i) {
      out.hits.push_back(hits[i]);
      out.slot.push_back(-1);
      out.varY.push_back(hits[i].varY);
      out.row.push_back(::lst::kInvalidU32Idx);
    }
    std::vector<Ref> ot;
    std::vector<int> otSlot;
    for (std::size_t m = 0; m < modules.size(); ++m)
      for (int k = 0; k < 2; ++k) {
        const char kind = modules[m][k];
        if (kind == '-')
          continue;
        TestHit& hit = hits[nPixel + 2 * m + k];
        const double sigmaX = kind == '2' ? k2SSigmaX : kPSSigmaX;
        const double sigmaY = kind == '2' ? k2SSigmaY : (kind == 'S' ? kPSStripSigmaY : kPSSigmaY);
        hit.varX = sigmaX * sigmaX;
        hit.varY = sigmaY * sigmaY;
        ot.push_back(builder.addOT(hit));
        otSlot.push_back(2 + static_cast<int>(m));
        out.hits.push_back(hit);
        out.slot.push_back(2 + static_cast<int>(m));
        out.varY.push_back(hit.varY);
        out.row.push_back(ot.back().row);
      }
    const uint32_t pixel =
        nPixel > 0 ? builder.addPixelTrack(std::vector<TestHit>(hits.begin(), hits.begin() + nPixel), {}, nPixel) : 0;
    Candidate& candidate = builder.event.addCandidate(label, type, ::lst::kInvalidU32Idx);
    if (nPixel > 0)
      builder.event.setPixelSlots(candidate, pixel);
    for (std::size_t k = 0; k < ot.size(); ++k)
      candidate.slots[otSlot[k]][tcSeedStateTest::isEmpty(candidate.slots[otSlot[k]][0]) ? 0 : 1] = ot[k];
    // inside out, as the fit sorts its hits
    std::vector<uint32_t> order(out.hits.size());
    std::iota(order.begin(), order.end(), 0u);
    auto d2 = [&out](uint32_t i) {
      TestHit const& hit = out.hits[i];
      return hit.x * hit.x + hit.y * hit.y + hit.z * hit.z;
    };
    std::stable_sort(order.begin(), order.end(), [&d2](uint32_t a, uint32_t b) { return d2(a) < d2(b); });
    MacroPixelCase sorted{label, {}, {}, {}, {}};
    for (uint32_t i : order) {
      sorted.hits.push_back(out.hits[i]);
      sorted.slot.push_back(out.slot[i]);
      sorted.varY.push_back(out.varY[i]);
      sorted.row.push_back(out.row[i]);
    }
    return sorted;
  }

  // The host reference of the rule: the positions among the hits of a case (inside out) of the nFit hits of its fit.
  // The two hits of an OT layer slot are a pair, taken inside out by its inner hit. Dropped until nFit hits are left:
  // first the inner hit of the outermost slot if it is a 2S pair (coarse variances within a factor 4 of each other);
  // then, of each pair of the other slots whose coarse variances differ by more than a factor 4, the hit of the larger
  // one; then the outer hit of each of those pairs still whole; never the outermost hit. Then the stride of the rule
  // above the largest fit size (strideReference) on the hits left.
  std::vector<uint32_t> macroPixelReference(MacroPixelCase const& c, uint32_t nFit) {
    const uint32_t n = c.hits.size();
    const int outermost = *std::max_element(c.slot.begin(), c.slot.end());
    std::vector<std::pair<uint32_t, uint32_t>> pairs;
    for (uint32_t i = 0; i < n; ++i)
      for (uint32_t j = i + 1; j < n; ++j)
        if (c.slot[i] >= 0 && c.slot[i] != outermost && c.slot[j] == c.slot[i])
          pairs.emplace_back(i, j);
    std::vector<bool> kept(n, true);
    uint32_t nKept = n;
    if (n > nFit && n >= 2 && c.slot[n - 1] == outermost && c.slot[n - 2] == outermost) {
      const float larger = std::max(c.varY[n - 2], c.varY[n - 1]), smaller = std::min(c.varY[n - 2], c.varY[n - 1]);
      if (!(larger > 4.f * smaller)) {
        kept[n - 2] = false;
        --nKept;
      }
    }
    for (auto const& [i, j] : pairs) {
      const float larger = std::max(c.varY[i], c.varY[j]), smaller = std::min(c.varY[i], c.varY[j]);
      const uint32_t drop = c.varY[j] > c.varY[i] ? j : i;
      if (nKept > nFit && larger > 4.f * smaller && drop != n - 1) {
        kept[drop] = false;
        --nKept;
      }
    }
    for (auto const& [i, j] : pairs) {
      if (nKept > nFit && kept[i] && kept[j] && j != n - 1) {
        kept[j] = false;
        --nKept;
      }
    }
    std::vector<uint32_t> left;
    std::vector<bool> isPixel;
    for (uint32_t i = 0; i < n; ++i)
      if (kept[i]) {
        left.push_back(i);
        isPixel.push_back(c.slot[i] < 0);
      }
    std::vector<uint32_t> positions;
    for (uint32_t k : strideReference(isPixel, nFit))
      positions.push_back(left[k]);
    return positions;
  }

  // the hits of fit input `input`, its first positions.size() ones, are the hits of the case at those positions
  bool sameFitHits(tc::FitInput const& input, MacroPixelCase const& c, std::vector<uint32_t> const& positions) {
    bool same = positions.size() <= tc::kMaxFitHits;
    for (uint32_t k = 0; same && k < positions.size(); ++k) {
      TestHit const& hit = c.hits[positions[k]];
      same = sameBits(input.hits[k].x, hit.x) && sameBits(input.hits[k].y, hit.y) && sameBits(input.hits[k].z, hit.z);
    }
    return same;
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
  const Builder builder = buildEvent(bField);
  const Builder coincident = buildCoincidentEvent(bField);
  const uint32_t nCandidates = builder.event.candidates.size();
  std::vector<uint32_t> order(nCandidates), permuted(nCandidates);
  std::iota(order.begin(), order.end(), 0u);
  std::iota(permuted.begin(), permuted.end(), 0u);
  std::mt19937 rng(7);
  std::shuffle(permuted.begin(), permuted.end(), rng);

  // The candidates of the choice of the hits that keeps the macro-pixel hits of the PS modules, in an event of their
  // own: PS modules with the macro-pixel sensor inner or outer, 2S modules, a module of one hit.
  Builder macroPixelBuilder{bField, {}, {}, {}, {}, {}};
  std::vector<MacroPixelCase> macroPixelCases;
  macroPixelCases.push_back(addMacroPixelCase(macroPixelBuilder,
                                              "pT5, 14 hits, 5 PS modules",
                                              LSTObjType::pT5,
                                              helix(20., 1, 2.6, -0.5),
                                              4,
                                              {"PS", "PS", "PS", "PS", "PS"}));
  macroPixelCases.push_back(addMacroPixelCase(macroPixelBuilder,
                                              "pT5, 14 hits, 5 PS modules, the macro-pixel sensor outer in two",
                                              LSTObjType::pT5,
                                              helix(12., -1, 0.8, 0.3),
                                              4,
                                              {"PS", "SP", "PS", "SP", "PS"}));
  macroPixelCases.push_back(addMacroPixelCase(macroPixelBuilder,
                                              "pT5, 14 hits, 3 PS and 2 2S modules",
                                              LSTObjType::pT5,
                                              helix(8., 1, -1.2, 0.1),
                                              4,
                                              {"PS", "PS", "PS", "22", "22"}));
  macroPixelCases.push_back(addMacroPixelCase(macroPixelBuilder,
                                              "pT5, 13 hits, a PS module of one hit",
                                              LSTObjType::pT5,
                                              helix(15., -1, 2.0, -0.2),
                                              4,
                                              {"PS", "PS", "P-", "PS", "PS"}));
  macroPixelCases.push_back(addMacroPixelCase(macroPixelBuilder,
                                              "T5, 14 hits, 7 2S modules",
                                              LSTObjType::T5,
                                              helix(30., 1, -2.4, 0.4),
                                              0,
                                              {"22", "22", "22", "22", "22", "22", "22"}));
  macroPixelCases.push_back(addMacroPixelCase(macroPixelBuilder,
                                              "pT3, 10 hits, 3 PS modules",
                                              LSTObjType::pT3,
                                              helix(5., -1, -0.3, -0.6),
                                              4,
                                              {"PS", "PS", "PS"}));

  // a 14-hit pT5 ending on a 2S module, and a 13-hit one whose fit is of 12 hits (a module of one hit)
  macroPixelCases.push_back(addMacroPixelCase(macroPixelBuilder,
                                              "pT5, 14 hits, 4 PS modules and an outermost 2S module",
                                              LSTObjType::pT5,
                                              helix(18., 1, 1.4, -0.4),
                                              4,
                                              {"PS", "PS", "PS", "PS", "22"}));
  macroPixelCases.push_back(addMacroPixelCase(macroPixelBuilder,
                                              "pT5, 13 hits, a PS module of one hit and an outermost 2S module",
                                              LSTObjType::pT5,
                                              helix(10., -1, -1.6, 0.5),
                                              4,
                                              {"PS", "PS", "PS", "P-", "22"}));

  bool failed = false;
  {
    Checks checks;
    // the host reference of the rule that keeps the macro-pixel hits on worked examples (positions inside out, the
    // 4 pixel hits of a pT5 first): under a cap of 10, the 14-hit pT5 of 5 PS modules drops the strip hits of its
    // modules 1 to 4 (where the stride drops the strip hit of module 1 and the macro-pixel hits of modules 3 to 5);
    // with the macro-pixel sensor outer in modules 2 and 4, their inner strip hits; with 3 PS and 2 2S modules, the
    // inner hit of the outermost 2S module, then the strip hits of the PS modules, then under a cap of 8 or 6 the
    // outer hit of the inner 2S module and the stride on the hits left; the 13-hit pT5 (a fit of 12 without a cap)
    // the strip hit of module 1, under a cap of 10 those of modules 1, 2 and 4; the 14-hit T5 of 2S modules the inner
    // hit of its outermost module and the outer hits of its modules 1 to 3 under a cap of 10, and under a cap of 6 the
    // outer hits of its modules 1 to 6 and then the stride; the pT5 ending on a 2S module the inner hit of that
    // module, then the strip hits of its PS modules 1 to 3; the one with an outermost PS module (above) keeps both
    // hits of it; the 13-hit pT5 ending on a 2S module needs only the inner hit of that module.
    using Positions = std::vector<uint32_t>;
    const std::pair<std::string, bool> examples[] = {
        {"pT5 5 PS, cap 10", macroPixelReference(macroPixelCases[0], 10) == Positions{0, 1, 2, 3, 4, 6, 8, 10, 12, 13}},
        {"pT5 5 PS, cap 10, the stride",
         strideReference({true, true, true, true, false, false, false, false, false, false, false, false, false, false},
                         10) == Positions{0, 1, 2, 3, 4, 6, 7, 9, 11, 13}},
        {"pT5 5 PS, macro-pixel sensor outer in 2, cap 10",
         macroPixelReference(macroPixelCases[1], 10) == Positions{0, 1, 2, 3, 4, 7, 8, 11, 12, 13}},
        {"pT5 3 PS 2 2S, cap 10",
         macroPixelReference(macroPixelCases[2], 10) == Positions{0, 1, 2, 3, 4, 6, 8, 10, 11, 13}},
        {"pT5 3 PS 2 2S, cap 8", macroPixelReference(macroPixelCases[2], 8) == Positions{0, 1, 2, 3, 4, 6, 10, 13}},
        {"pT5 3 PS 2 2S, cap 6", macroPixelReference(macroPixelCases[2], 6) == Positions{0, 1, 2, 3, 4, 13}},
        {"pT5 13 hits, fit of 12",
         macroPixelReference(macroPixelCases[3], 12) == Positions{0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12}},
        {"pT5 13 hits, cap 10",
         macroPixelReference(macroPixelCases[3], 10) == Positions{0, 1, 2, 3, 4, 6, 8, 9, 11, 12}},
        {"T5 7 2S, cap 10", macroPixelReference(macroPixelCases[4], 10) == Positions{0, 2, 4, 6, 7, 8, 9, 10, 11, 13}},
        {"T5 7 2S, cap 6", macroPixelReference(macroPixelCases[4], 6) == Positions{0, 2, 4, 8, 10, 13}},
        {"pT5 4 PS, 2S outermost, cap 10",
         macroPixelReference(macroPixelCases[6], 10) == Positions{0, 1, 2, 3, 4, 6, 8, 10, 11, 13}},
        {"pT5 4 PS, 2S outermost, cap 12 (the inner hit of the outermost module alone and one strip hit)",
         macroPixelReference(macroPixelCases[6], 12) == Positions{0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 13}},
        {"pT5 13 hits, 2S outermost, fit of 12 (the inner hit of the outermost module alone)",
         macroPixelReference(macroPixelCases[7], 12) == Positions{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12}}};
    for (auto const& [label, passed] : examples)
      checks("macro-pixel hits: the reference of the rule on worked examples", 0., "").require(passed, label);
    for (auto const& label : macroPixelBuilder.incomplete)
      checks("tracks: every helix crosses every surface of its layout", 0., "").require(false, label);
    // the host reference of the rule above the largest fit size, on two candidates under a cap of 8: a T5 of 10 OT
    // hits keeps its OT hits 0, 1, 3, 4, 5, 6, 8 and 9; a pT5 of 4 pixel and 10 OT hits its pixel hits and its OT hits
    // 0, 3, 5 and 9 (positions 4, 7, 9 and 13)
    checks("cap: the reference of the rule on two worked examples", 0., "")
        .require(strideReference(std::vector<bool>(10, false), 8) == std::vector<uint32_t>{0, 1, 3, 4, 5, 6, 8, 9},
                 "T5, 10 hits");
    std::vector<bool> pT5(14, false);
    std::fill(pT5.begin(), pT5.begin() + 4, true);
    checks("cap: the reference of the rule on two worked examples", 0., "")
        .require(strideReference(pT5, 8) == std::vector<uint32_t>{0, 1, 2, 3, 4, 7, 9, 13}, "pT5, 14 hits");
    for (auto const& label : builder.incomplete)
      checks("tracks: every helix crosses every surface of its layout", 0., "").require(false, label);
    for (auto const& label : coincident.incomplete)
      checks("tracks: every helix crosses every surface of its layout", 0., "").require(false, label);
    checks("tracks: every helix crosses every surface of its layout", 0., "").require(true, "all");
    // an LST that has not computed the seed states (here one that has not run) hands out none
    ALPAKA_ACCELERATOR_NAMESPACE::lst::LST lst;
    checks("LST without the seed states: none", 0., "").require(lst.getTCSeedStates() == nullptr, "");
    std::cout << nCandidates << " candidates; " << builder.event.nOT() << " OT rows, " << builder.event.it.size()
              << " pLS slots, " << builder.event.pixelTracks.size() << " pixel tracks\n";
    failed = checks.report();
  }

  for (auto const& device : devices) {
    Queue queue(device);
    std::cout << EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE) " " << alpaka::getName(device) << "\n";
    Checks checks;
    std::vector<tc::FitInput> fitInputs;
    const auto inOrder = runFit(queue, builder.event, order, bField, 0, ::lst::kTCEmptyHitIdx, &fitInputs);
    const Counts counts = evaluate(checks, "", builder, order, inOrder);
    checkOTCovariances(checks, builder, order, fitInputs, inOrder);
    const auto inPermutedOrder = runFit(queue, builder.event, permuted, bField);
    evaluate(checks, "permuted: ", builder, permuted, inPermutedOrder);
    for (uint32_t i = 0; i < nCandidates; ++i)
      checks("permuted: the rows of the permuted candidates, bit for bit", 0., "")
          .require(sameRow(inPermutedOrder.const_view(), i, inOrder.const_view(), permuted[i]),
                   builder.event.candidates[permuted[i]].label);
    checks("permuted: the same counters", 0., "").require(sameCounters(inOrder, inPermutedOrder), "");
    {
      // The candidate collection with spare rows of junk beyond the candidate count, as the track-candidate builder
      // leaves its unused rows: the launcher must read the first nTCs rows only. The event gets an OT row of NaN
      // position and covariance that only the spare rows refer to, in both runs.
      constexpr uint32_t kSpareRows = 37;
      tcSeedStateTest::Event event = builder.event;
      const uint32_t nanHit = event.nOT();
      event.ot.push_back(
          {kNaN, kNaN, kNaN, {kNaN, kNaN, kNaN, kNaN, kNaN, kNaN}, 0x10000000u + nanHit, 0, kNaN, kNaN, 0});
      const auto plain = runFit(queue, event, order, bField);
      const auto spare = runFit(queue, event, order, bField, kSpareRows, nanHit);
      checks("spare rows: nTCs rows", 0., "")
          .require(uint32_t(spare.const_view().state().metadata().size()) == nCandidates &&
                       spare.const_view().extra().nTCs() == nCandidates,
                   "");
      for (uint32_t i = 0; i < nCandidates; ++i)
        checks("spare rows: the rows of the candidates, bit for bit", 0., "")
            .require(sameRow(spare.const_view(), i, plain.const_view(), i), builder.event.candidates[i].label);
      checks("spare rows: the same counters", 0., "").require(sameCounters(spare, plain), "");
    }
    const auto empty = runFit(queue, builder.event, {}, bField);
    evaluate(checks, "no candidates: ", builder, {}, empty);
    {
      auto const extra = empty.const_view().extra();
      checks("no candidates: every counter zero", 0., "")
          .require(extra.nTCs() == 0 && extra.nNotFittedPLS() == 0 && extra.nTooFewHits() == 0 &&
                       extra.nNonFinite() == 0 && extra.nChargeMismatch() == 0 && extra.nNonPositiveVariance() == 0,
                   "");
    }
    {
      // an OT hit of the pixel track and an OT slot hit at the same transverse position: one of them fitted, a kOk
      // state against the truth
      std::vector<uint32_t> coincidentOrder(coincident.event.candidates.size());
      std::iota(coincidentOrder.begin(), coincidentOrder.end(), 0u);
      const auto rows = runFit(queue, coincident.event, coincidentOrder, bField);
      const Counts coincidentCounts =
          evaluate(checks, "coincident transverse positions: ", coincident, coincidentOrder, rows);
      checks("coincident transverse positions: every state kOk", 0., "")
          .require(coincidentCounts.nOk == coincidentOrder.size(), "");
    }
    std::cout << "  rows: " << counts.nOk << " kOk, " << counts.nNotFittedPLS << " pLS, " << counts.nTooFewHits
              << " too few hits, " << counts.nNonFinite << " kNonFinite, " << counts.nChargeMismatch
              << " kChargeMismatch, " << counts.nNonPositiveVariance << " kNonPositiveVariance\n";
    {
      // the fit with the corrections, without and with the outer-tracker strip rules
      const DeviceMaps maps = uniformDeviceMaps(queue, bField);
      const auto corrected = runFit(queue, builder.event, order, bField, 0, ::lst::kTCEmptyHitIdx, nullptr, &maps.maps);
      const std::pair<std::string, tc::StripRuleOptions> settings[] = {{"strip rules, move", {true, false}},
                                                                       {"strip rules, partners", {false, true}},
                                                                       {"strip rules, both", {true, true}}};
      for (auto const& [name, options] : settings) {
        const auto ruled =
            runFit(queue, builder.event, order, bField, 0, ::lst::kTCEmptyHitIdx, nullptr, &maps.maps, options);
        const auto ruledPermuted =
            runFit(queue, builder.event, permuted, bField, 0, ::lst::kTCEmptyHitIdx, nullptr, &maps.maps, options);
        checkStripRules(checks, name, builder, permuted, options, corrected, ruled, ruledPermuted);
      }
      // the fits of all sizes in one kernel launch against the per-size launches, in both orders, without and with the
      // corrections and the strip rules (each setting has its own kernel)
      struct Layouts {
        std::string name;
        ::lst::FitCorrectionMaps const* maps;
        tc::StripRuleOptions stripRules;
      };
      const Layouts layouts[] = {{"no corrections", nullptr, {}},
                                 {"corrections", &maps.maps, {}},
                                 {"corrections, strip rules both", &maps.maps, {true, true}},
                                 {"corrections, strip rules move", &maps.maps, {true, false}}};
      for (auto const& [name, layoutMaps, options] : layouts)
        for (auto const* candidateOrder : {&order, &permuted}) {
          const auto perSize = runFit(
              queue, builder.event, *candidateOrder, bField, 0, ::lst::kTCEmptyHitIdx, nullptr, layoutMaps, options);
          const auto oneLaunch = runFit(queue,
                                        builder.event,
                                        *candidateOrder,
                                        bField,
                                        0,
                                        ::lst::kTCEmptyHitIdx,
                                        nullptr,
                                        layoutMaps,
                                        options,
                                        true);
          const std::string label = name + (candidateOrder == &order ? "" : ", permuted");
          for (uint32_t i = 0; i < nCandidates; ++i)
            checks("all sizes in one launch: the rows of the per-size launches, bit for bit", 0., "")
                .require(sameRow(oneLaunch.const_view(), i, perSize.const_view(), i),
                         label + ": " + builder.event.candidates[(*candidateOrder)[i]].label);
          checks("all sizes in one launch: the counters of the per-size launches", 0., "")
              .require(sameCounters(oneLaunch, perSize), label);
        }
      const auto emptyOneLaunch =
          runFit(queue, builder.event, {}, bField, 0, ::lst::kTCEmptyHitIdx, nullptr, nullptr, {}, true);
      checks("all sizes in one launch: no candidates, the counters of the per-size launches", 0., "")
          .require(sameCounters(emptyOneLaunch, empty), "");

      // The cap of the fit size, in both layouts, without and with the corrections. The largest fit size is no cap:
      // the rows of the fit without it, bit for bit. Each lower cap: checkCap against the fit without the cap, and the
      // candidates checked hit by hit. The launch of all sizes against the per-size launches under each cap: the same
      // fit hits, sizes, state hits, statuses, charges and counters; the largest difference of their floats printed,
      // not checked: the two kernels compile the same fit code separately, and the compiler may fuse multiply-adds
      // differently in each, which shows on some inputs only (the bit-for-bit check of the two layouts without the
      // cap above passes on these candidates).
      for (auto const* capMaps : {static_cast<::lst::FitCorrectionMaps const*>(nullptr), &maps.maps}) {
        const std::string corrections = capMaps == nullptr ? "no corrections" : "corrections";
        std::map<uint32_t, std::pair<::lst::TCSeedStatesHostCollection, std::vector<tc::FitInput>>> perSizeOfCap;
        for (const bool oneLaunch : {false, true}) {
          const std::string layout = corrections + (oneLaunch ? ", one launch" : ", per size");
          std::vector<tc::FitInput> referenceInputs;
          const auto reference = runFit(
              queue, builder.event, order, bField, 0, ::lst::kTCEmptyHitIdx, &referenceInputs, capMaps, {}, oneLaunch);
          for (const uint32_t cap : {14u, 12u, 10u, 8u, 6u}) {
            const std::string name = "cap " + std::to_string(cap) + ", " + layout;
            std::vector<tc::FitInput> cappedInputs;
            auto capped = runFit(queue,
                                 builder.event,
                                 order,
                                 bField,
                                 0,
                                 ::lst::kTCEmptyHitIdx,
                                 &cappedInputs,
                                 capMaps,
                                 {},
                                 oneLaunch,
                                 cap);
            const uint32_t nByHits =
                checkCap(checks, name, builder, cap, reference, referenceInputs, capped, cappedInputs);
            if (cap == tc::kMaxFitHits) {
              for (uint32_t i = 0; i < nCandidates; ++i)
                checks("cap of the largest fit size: the rows without the cap, bit for bit", 0., "")
                    .require(sameRow(capped.const_view(), i, reference.const_view(), i),
                             layout + ": " + builder.event.candidates[i].label);
              checks("cap of the largest fit size: the counters without the cap", 0., "")
                  .require(sameCounters(capped, reference), layout);
            } else {
              checks("cap: candidates above it checked hit by hit", 0., "").require(nByHits > 0, name);
            }
            if (!oneLaunch) {
              perSizeOfCap.emplace(cap, std::make_pair(std::move(capped), std::move(cappedInputs)));
              continue;
            }
            auto const& [perSize, perSizeInputs] = perSizeOfCap.at(cap);
            uint32_t worstUlp = 0;
            std::string worstLabel = "none";
            for (uint32_t i = 0; i < nCandidates; ++i) {
              const FittedState a = fittedState(capped.const_view(), i), b = fittedState(perSize.const_view(), i);
              bool sameHits = true;
              for (uint32_t k = 0; k < a.nFit && k < tc::kMaxFitHits; ++k)
                sameHits = sameHits && sameBits(cappedInputs[i].hits[k].x, perSizeInputs[i].hits[k].x) &&
                           sameBits(cappedInputs[i].hits[k].y, perSizeInputs[i].hits[k].y) &&
                           sameBits(cappedInputs[i].hits[k].z, perSizeInputs[i].hits[k].z);
              checks("cap: all sizes in one launch, the per-size fit hits, size, state hit, status, charge", 0., "")
                  .require(sameHits && a.nFit == b.nFit && a.stateHit == b.stateHit && a.status == b.status &&
                               a.row.charge == b.row.charge,
                           name + ": " + builder.event.candidates[i].label);
              const uint32_t ulps = maxUlpOfRows(capped.const_view(), i, perSize.const_view(), i);
              if (ulps > worstUlp) {
                worstUlp = ulps;
                worstLabel = builder.event.candidates[i].label;
              }
            }
            checks("cap: the launch of all sizes, the counters of the per-size launches", 0., "")
                .require(sameCounters(capped, perSize), name);
            std::cout << "  " << name << ": largest float difference from the per-size launches " << worstUlp
                      << " ulp (" << worstLabel << ")\n";
          }
        }
      }
    }
    {
      // The choice of the hits above the fit size that keeps the macro-pixel hits (preferMacroPixelHits), under every
      // cap: with the switch, the hits of the reference of the rule and a kOk state of the fit size on the outermost
      // hit; nothing dropped, the row of the switch off, bit for bit; the switch off, from two hits above the fit size,
      // the hits of the stride of the rule above the largest fit size.
      std::vector<uint32_t> caseOrder(macroPixelCases.size());
      std::iota(caseOrder.begin(), caseOrder.end(), 0u);
      uint32_t nDropped = 0;
      for (const uint32_t cap : {14u, 12u, 10u, 8u, 6u}) {
        std::vector<tc::FitInput> onInputs, offInputs;
        const auto on = runFit(queue,
                               macroPixelBuilder.event,
                               caseOrder,
                               bField,
                               0,
                               ::lst::kTCEmptyHitIdx,
                               &onInputs,
                               nullptr,
                               {},
                               false,
                               cap,
                               true);
        const auto off = runFit(queue,
                                macroPixelBuilder.event,
                                caseOrder,
                                bField,
                                0,
                                ::lst::kTCEmptyHitIdx,
                                &offInputs,
                                nullptr,
                                {},
                                false,
                                cap,
                                false);
        for (uint32_t i = 0; i < macroPixelCases.size(); ++i) {
          MacroPixelCase const& c = macroPixelCases[i];
          const uint32_t n = c.hits.size(), nFit = tc::fitSize(n, cap);
          const std::string label = "cap " + std::to_string(cap) + ": " + c.label;
          const FittedState a = fittedState(on.const_view(), i), b = fittedState(off.const_view(), i);
          checks("macro-pixel hits: a kOk state of the fit size on the outermost hit", 0., "")
              .require(a.status == static_cast<uint8_t>(SeedStateStatus::kOk) && a.nFit == nFit &&
                           a.stateHit == ::lst::encodeStateHitOT(c.row.back()) && b.stateHit == a.stateHit &&
                           ::lst::checkState(a.row) == SeedStateStatus::kOk,
                       label);
          checks("macro-pixel hits: the hits of the reference of the rule", 0., "")
              .require(sameFitHits(onInputs[i], c, macroPixelReference(c, nFit)), label);
          if (n <= nFit) {
            checks("macro-pixel hits: nothing dropped, the row of the switch off, bit for bit", 0., "")
                .require(sameRow(on.const_view(), i, off.const_view(), i), label);
            continue;
          }
          ++nDropped;
          // the outermost OT module: a 2S module keeps its outer hit only, so that the last two nodes are the outermost
          // hit and a hit of an earlier module; a PS module keeps both its hits
          auto fitted = [&](std::size_t h) {
            for (uint32_t k = 0; k < nFit; ++k)
              if (sameBits(onInputs[i].hits[k].x, c.hits[h].x) && sameBits(onInputs[i].hits[k].y, c.hits[h].y) &&
                  sameBits(onInputs[i].hits[k].z, c.hits[h].z))
                return true;
            return false;
          };
          // the node is the x of a hit of a module inside the outermost one
          auto earlierModule = [&](float x) {
            for (std::size_t h = 0; h + 2 < n; ++h)
              if (sameBits(x, c.hits[h].x) && c.slot[h] != c.slot[n - 1])
                return true;
            return false;
          };
          if (c.slot[n - 2] == c.slot[n - 1]) {
            const float larger = std::max(c.varY[n - 2], c.varY[n - 1]);
            const float smaller = std::min(c.varY[n - 2], c.varY[n - 1]);
            const bool outermostPS = larger > 4.f * smaller;
            // under a cap of 8 or less, the stride on the hits left may also take the inner hit of a PS module
            if (outermostPS && cap >= 10)
              checks("macro-pixel hits: an outermost PS module keeps both its hits", 0., "")
                  .require(fitted(n - 2) && fitted(n - 1), label);
            else if (!outermostPS)
              checks("macro-pixel hits: an outermost 2S module keeps its outer hit only", 0., "")
                  .require(!fitted(n - 2) && sameBits(onInputs[i].hits[nFit - 1].x, c.hits[n - 1].x) &&
                               earlierModule(onInputs[i].hits[nFit - 2].x),
                           label);
          }
          if (n == nFit + 1) {
            // the switch off: the hit at the smallest transverse separation from the previous hit is dropped, never a
            // pixel hit or the outermost one
            int drop = -1;
            float smallest = std::numeric_limits<float>::max();
            for (uint32_t k = 1; k + 1 < n; ++k) {
              if (c.slot[k] < 0)
                continue;
              const float dx = c.hits[k].x - c.hits[k - 1].x;
              const float dy = c.hits[k].y - c.hits[k - 1].y;
              if (dx * dx + dy * dy < smallest) {
                smallest = dx * dx + dy * dy;
                drop = static_cast<int>(k);
              }
            }
            std::vector<uint32_t> positions;
            for (uint32_t k = 0; k < n; ++k)
              if (static_cast<int>(k) != drop)
                positions.push_back(k);
            checks("macro-pixel hits: the switch off, the hit closest to its inner neighbour dropped", 0., "")
                .require(drop >= 0 && sameFitHits(offInputs[i], c, positions), label);
            continue;
          }
          std::vector<bool> isPixel;
          for (int slot : c.slot)
            isPixel.push_back(slot < 0);
          checks("macro-pixel hits: the switch off, the stride above the largest fit size", 0., "")
              .require(sameFitHits(offInputs[i], c, strideReference(isPixel, nFit)), label);
        }
      }
      checks("macro-pixel hits: candidates with hits dropped", 0., "").require(nDropped > 0, "");
      // the main event with the switch: a candidate fitted with all its hits, the row of the switch off, bit for bit;
      // one with more hits than the cap, a kOk state of the cap's hits on the same hit
      for (const uint32_t cap : {14u, 10u}) {
        const auto on = runFit(
            queue, builder.event, order, bField, 0, ::lst::kTCEmptyHitIdx, nullptr, nullptr, {}, false, cap, true);
        const auto off = runFit(
            queue, builder.event, order, bField, 0, ::lst::kTCEmptyHitIdx, nullptr, nullptr, {}, false, cap, false);
        for (uint32_t i = 0; i < nCandidates; ++i) {
          Expected const& expected = builder.expected[i];
          if (expected.track < 0)
            continue;
          const uint32_t nHits = builder.tracks[expected.track].hits.size();
          const std::string label = "cap " + std::to_string(cap) + ": " + builder.event.candidates[i].label;
          if (nHits == expected.nFit && nHits <= cap) {
            checks("macro-pixel hits: main event, all hits fitted, the row of the switch off, bit for bit", 0., "")
                .require(sameRow(on.const_view(), i, off.const_view(), i), label);
          } else if (expected.status == SeedStateStatus::kOk && nHits > cap) {
            const FittedState a = fittedState(on.const_view(), i), b = fittedState(off.const_view(), i);
            checks("macro-pixel hits: main event, above the cap, a kOk state of the cap's hits on the same hit", 0., "")
                .require(a.status == static_cast<uint8_t>(SeedStateStatus::kOk) &&
                             a.nFit == std::min(expected.nFit, cap) && a.stateHit == b.stateHit,
                         label);
          }
        }
      }
    }
    failed = checks.report() || failed;
  }
  std::cout << (failed ? "FAILED" : "passed") << "\n";
  return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
