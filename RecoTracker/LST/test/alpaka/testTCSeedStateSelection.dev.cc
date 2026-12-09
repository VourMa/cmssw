// Unit test of the hit selection of the seed-state fit of the LST track candidates
// (RecoTracker/LSTCore/interface/alpaka/TCSeedStateSelection.h): which hits are collected, in which order, which are
// fitted, and on which hit the state sits. Run in a kernel on every device of the backend on a synthetic LST input and
// synthetic candidates: hand-built cases against their expected hits, then random candidates against the properties
// every selection must have; both with both hits of every double-sided OT module fitted and with only the inner hit
// of each module except the outermost one. The hits-block rows behind the pixel slots hold junk, so that reading them would change
// the order and the fit inputs. Every check is exact: the selection only moves and compares values, and the global
// covariance it computes for an OT hit from the local variances and frame of its module (the OT module table) is exact
// for the frames used here. Also the selection with one node per double-sided OT module and the other sensor's hit as
// its partner (combineSensors): hand-built cases against their nodes and partners, random candidates against the
// properties of the partners; and the strip-rule records of the fitted hits against the rows and modules they come
// from.

#include <Eigen/Core>  // before the SoA headers with Eigen columns

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "DataFormats/Portable/interface/PortableHostCollection.h"
#include "DataFormats/Portable/interface/alpaka/PortableCollection.h"
#include "DataFormats/TrackingRecHitSoA/interface/alpaka/Phase2OTRecHitsSoACollection.h"
#include "FWCore/Utilities/interface/stringize.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/devices.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoLocalTracker/Phase2TrackerRecHits/interface/alpaka/Phase2OTModuleParamsCollection.h"
#include "RecoTracker/LSTCore/interface/LSTInputHostCollection.h"
#include "RecoTracker/LSTCore/interface/OTHitCovariance.h"
#include "RecoTracker/LSTCore/interface/TrackCandidatesHostCollection.h"
#include "RecoTracker/LSTCore/interface/alpaka/LSTInputDeviceCollection.h"
#include "RecoTracker/LSTCore/interface/alpaka/TCSeedStateSelection.h"
#include "RecoTracker/LSTCore/interface/alpaka/TrackCandidatesDeviceCollection.h"
#include "RecoTracker/LST/test/alpaka/TCSeedStateTestEvent.h"

using namespace ALPAKA_ACCELERATOR_NAMESPACE;

namespace {

  namespace tc = ALPAKA_ACCELERATOR_NAMESPACE::lst::tcSeedState;
  // not a using-directive: Event is also a type of the backend namespace
  using ::lst::LSTObjType;
  using tcSeedStateTest::Candidate;
  using tcSeedStateTest::Event;
  using tcSeedStateTest::expectedStateHit;
  using tcSeedStateTest::isPixel;
  using tcSeedStateTest::kEmpty;
  using tcSeedStateTest::kLayers;
  using tcSeedStateTest::makeCandidates;
  using tcSeedStateTest::makeInput;
  using tcSeedStateTest::makeOTRecHits;
  using tcSeedStateTest::otIndex;
  using tcSeedStateTest::PixelTrack;
  using tcSeedStateTest::Ref;
  using tcSeedStateTest::Row;
  using tcSeedStateTest::sameBits;

  // ---------------------------------------------------------------------------------------------------------------
  // The synthetic event

  // a covariance unique to every row, so that a mix-up of rows shows
  void fillCovariance(Row& row, uint32_t serial) {
    for (int k = 0; k < 6; ++k)
      row.cov[k] = 1e-4f * (serial + 1) + 1e-6f * k;
  }

  // The OT rows sit on kModules module frames, row r on frame r % kModules, so that rows share a frame; the table of
  // the frames lists them in an order different from that of the rows (Event::moduleOf), and the OT module table, one
  // entry per frame and local variances, in that order too (tcSeedStateTest::otModuleEntries). The rotation of a
  // module only permutes and flips the axes: the global covariance from the local variances is then exact, whatever
  // fused multiply-adds the compilers of the host and of the device form, and the fit computes cov of the row bit for
  // bit. The four rotations (rows: the local axes in the global frame) and local variances unique to every row show a
  // mix-up of rows, of module-table entries or of the two variances.
  constexpr uint32_t kModules = 6;
  constexpr float kRotations[4][9] = {{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f},
                                      {0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f},
                                      {0.f, 0.f, 1.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f},
                                      {-1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 1.f, 0.f}};

  Ref addOT(Event& event, float x, float y, float z) {
    const uint32_t serial = event.ot.size();
    Row row{x, y, z, {}, 0x10000000u + serial, 0};
    row.varX = 1e-4f * (serial + 1);
    row.varY = 1e-4f * (serial + 1) + 3e-6f;
    const uint32_t module = serial % kModules;
    row.module = event.moduleOf(SOAFrame<float>(float(module), 0.f, 0.f, SOARotation<float>(kRotations[module % 4])));
    tcSeedStateTest::setOTCovariance(event, row);
    event.ot.push_back(row);
    return {false, serial};
  }

  // an OT module at radius r: the inner hit at (r, 1, r / 2), the outer one at (r + dx, 1 + dy, r / 2 + dz)
  struct Module {
    Ref inner, outer;
  };
  Module addModule(Event& event, float r, float dx, float dy = 0.f, float dz = 0.f) {
    const Ref inner = addOT(event, r, 1.f, 0.5f * r);
    const Ref outer = addOT(event, r + dx, 1.f + dy, 0.5f * r + dz);
    return {inner, outer};
  }

  // the standard module of OT layer slot `slot` (2 to 12): radius 20 + 10 (slot - 2) cm, the two hits
  // 0.10 + 0.02 (slot - 2) cm apart, so that the smallest separation of a candidate is in its innermost module
  float layerRadius(int slot) { return 20.f + 10.f * (slot - 2); }
  float layerSeparation(int slot) { return 0.10f + 0.02f * (slot - 2); }
  Module addLayer(Event& event, int slot) { return addModule(event, layerRadius(slot), layerSeparation(slot)); }

  // a slot hit of a pixel track: a pixel hit at radius r (y = 1, z = r / 2), or a copy of OT row `ot`
  struct SlotHit {
    float r;
    int ot = -1;
  };

  // a pixel track of nHits hits with the given slot hits (at most 4); its hits rows hold junk
  uint32_t addPixelTrack(Event& event, std::vector<SlotHit> const& slots, uint32_t nHits) {
    PixelTrack track{static_cast<uint32_t>(event.it.size()),
                     static_cast<uint32_t>(slots.size()),
                     nHits,
                     static_cast<uint32_t>(100 + 3 * event.pixelTracks.size())};
    for (auto const& slot : slots) {
      Row row;
      if (slot.ot >= 0) {
        row = event.ot[slot.ot];
        row.idx = slot.ot;
      } else {
        row = Row{slot.r, 1.f, 0.5f * slot.r, {}, ::lst::kPixelModuleId, 5000u + uint32_t(event.it.size())};
        fillCovariance(row, 1000 + event.it.size());
      }
      event.it.push_back(row);
    }
    event.pixelTracks.push_back(track);
    return event.pixelTracks.size() - 1;
  }

  void setModule(Candidate& candidate, int slot, Module const& module, bool outerFirst = false) {
    candidate.slots[slot][0] = outerFirst ? module.outer : module.inner;
    candidate.slots[slot][1] = outerFirst ? module.inner : module.outer;
  }

  // ---------------------------------------------------------------------------------------------------------------
  // The kernel

  struct Output {
    uint8_t preparation;
    tc::Collected collected;
    tc::Selection selection;
    tc::FitInput fitInput;
    ::lst::FittedState state;
    uint32_t rowPixelSeedIndex;
    tc::StripRuleRecords records;
  };

  struct SelectionKernel {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ::lst::LSTInputConstView input,
                                  ::lst::OTHitCovarianceInputs otHits,
                                  ::lst::TrackCandidatesBaseConst candidates,
                                  uint32_t nCandidates,
                                  bool fitBothHitsOfOTModules,
                                  bool combineSensors,
                                  bool withRecords,
                                  Output* outputs) const {
      const tc::InputHits hits{input.hits(), input.hitsIT(), input.pixelSeeds(), input.hits().nHitsOT(), otHits};
      for (uint32_t i : cms::alpakatools::uniform_elements(acc, nCandidates)) {
        Output& out = outputs[i];
        const LSTObjType type = candidates.trackCandidateType()[i];
        out.preparation = static_cast<uint8_t>(tc::prepareCandidate(hits,
                                                                    candidates.hitIndices()[i],
                                                                    type,
                                                                    fitBothHitsOfOTModules,
                                                                    out.collected,
                                                                    out.selection,
                                                                    out.fitInput,
                                                                    out.state,
                                                                    combineSensors,
                                                                    withRecords ? &out.records : nullptr));
        out.rowPixelSeedIndex = tc::rowPixelSeedIndex(type, candidates.pixelSeedIndex()[i]);
      }
    }
  };

  std::vector<Output> run(Queue& queue,
                          Event const& event,
                          bool fitBothHitsOfOTModules,
                          bool combineSensors = false,
                          bool withRecords = false) {
    const uint32_t nOT = event.nOT(), nIT = event.it.size(), nPLS = event.pixelTracks.size();
    const uint32_t nCandidates = event.candidates.size();
    std::vector<uint32_t> order(nCandidates);
    for (uint32_t i = 0; i < nCandidates; ++i)
      order[i] = i;
    const auto inputHost = makeInput(event, 3.8f * 2.99792458e-3f);
    const auto candidatesHost = makeCandidates(event, order);

    ALPAKA_ACCELERATOR_NAMESPACE::lst::LSTInputDeviceCollection inputDevice(queue, nOT + nIT, nPLS, nIT);
    alpaka::memcpy(queue, inputDevice.buffer(), inputHost.buffer());
    const auto otRecHitsHost = makeOTRecHits(event);
    ALPAKA_ACCELERATOR_NAMESPACE::reco::Phase2OTRecHitsSoACollection otRecHitsDevice(queue, nOT);
    alpaka::memcpy(queue, otRecHitsDevice.buffer(), otRecHitsHost.buffer());
    const auto otModulesHost = tcSeedStateTest::makeOTModules(event);
    ALPAKA_ACCELERATOR_NAMESPACE::Phase2OTModuleParamsCollection otModulesDevice(
        queue, otModulesHost.view().metadata().size());
    alpaka::memcpy(queue, otModulesDevice.buffer(), otModulesHost.buffer());
    ALPAKA_ACCELERATOR_NAMESPACE::lst::TrackCandidatesBaseDeviceCollection candidatesDevice(queue, nCandidates);
    alpaka::memcpy(queue, candidatesDevice.buffer(), candidatesHost.buffer());
    auto outputs = cms::alpakatools::make_device_buffer<Output[]>(queue, nCandidates);
    constexpr uint32_t kThreads = 32;
    alpaka::exec<Acc1D>(
        queue,
        cms::alpakatools::make_workdiv<Acc1D>(cms::alpakatools::divide_up_by(nCandidates, kThreads), kThreads),
        SelectionKernel{},
        inputDevice.const_view(),
        ::lst::OTHitCovarianceInputs{otRecHitsDevice.const_view(), otModulesDevice.const_view()},
        candidatesDevice.const_view(),
        nCandidates,
        fitBothHitsOfOTModules,
        combineSensors,
        withRecords,
        outputs.data());
    auto outputsHost = cms::alpakatools::make_host_buffer<Output[]>(queue, nCandidates);
    alpaka::memcpy(queue, outputsHost, outputs);
    alpaka::wait(queue);
    return std::vector<Output>(outputsHost.data(), outputsHost.data() + nCandidates);
  }

  // the squared 3D distance from the origin, by which the selection orders the hits
  float distance2(Row const& row) { return row.x * row.x + row.y * row.y + row.z * row.z; }

  // ---------------------------------------------------------------------------------------------------------------
  // Checks

  struct Checks {
    int failures = 0, count = 0;
    void require(bool condition, std::string const& what, std::string const& label) {
      ++count;
      if (!condition) {
        ++failures;
        if (failures <= 40)
          std::cout << "    FAILED " << what << " [" << label << "]\n";
      }
    }
  };

  std::string describe(Event const& event, uint32_t const* hits, uint32_t n) {
    std::string text;
    for (uint32_t i = 0; i < n; ++i) {
      const Ref ref = event.ref(hits[i]);
      text += (i ? " " : "") + std::string(ref.it ? "it" : "ot") + std::to_string(ref.row);
    }
    return text;
  }

  // The properties of every output: the collected hits ordered inside out, no OT hit twice; the fit size of their
  // count; the fitted hits a subset in the same order, with every pixel hit and the outermost hit last; the fit inputs
  // the values of the rows they come from (hitsIT for a pLS slot, never the junk of its hits row); the state unfit with
  // the hit of the last fitted hit; the pixelSeedIndex of the row.
  void checkProperties(Checks& checks, Event const& event, Candidate const& candidate, Output const& out) {
    const std::string& label = candidate.label;
    auto const& unfit = out.state.row;
    bool allNaN = std::isnan(unfit.x) && std::isnan(unfit.y) && std::isnan(unfit.z) && std::isnan(unfit.phi) &&
                  std::isnan(unfit.cotTheta) && std::isnan(unfit.kappa);
    for (float value : unfit.covCircle)
      allNaN = allNaN && std::isnan(value);
    for (float value : unfit.covLine)
      allNaN = allNaN && std::isnan(value);
    checks.require(allNaN && unfit.charge == 0 && out.state.nFit == 0 && out.state.refFallback == 0 &&
                       out.state.status == static_cast<uint8_t>(::lst::SeedStateStatus::kNotFitted),
                   "the state is unfit until the fit",
                   label);
    const bool pixelSeed =
        candidate.type == LSTObjType::pT3 || candidate.type == LSTObjType::pT5 || candidate.type == LSTObjType::pLS;
    checks.require(out.rowPixelSeedIndex == (pixelSeed ? candidate.pixelSeedIndex : ::lst::kInvalidU32Idx),
                   "the pixelSeedIndex of the row",
                   label);
    if (candidate.type == LSTObjType::pLS) {
      checks.require(
          out.preparation == static_cast<uint8_t>(tc::Preparation::kPLS) && out.state.stateHit == ::lst::kInvalidU32Idx,
          "a pLS is not fitted, and has no state hit",
          label);
      return;
    }
    tc::Collected const& collected = out.collected;
    tc::Selection const& selection = out.selection;
    bool ordered = true, distinct = true;
    for (uint32_t i = 0; i < collected.n; ++i) {
      if (i > 0 &&
          distance2(event.row(event.ref(collected.hits[i]))) < distance2(event.row(event.ref(collected.hits[i - 1]))))
        ordered = false;
      for (uint32_t j = 0; j < i; ++j)
        if (collected.hits[i] == collected.hits[j] ||
            (otIndex(event, collected.hits[i]) >= 0 &&
             otIndex(event, collected.hits[i]) == otIndex(event, collected.hits[j])))
          distinct = false;
    }
    checks.require(ordered, "the collected hits are ordered inside out", label);
    checks.require(distinct, "no hit and no OT hit is collected twice", label);
    checks.require(selection.nCollected == collected.n && selection.nFit == tc::fitSize(collected.n),
                   "the fit size of the collected hits",
                   label);
    if (selection.nFit == 0) {
      checks.require(out.preparation == static_cast<uint8_t>(tc::Preparation::kTooFewHits) &&
                         out.state.stateHit == ::lst::kInvalidU32Idx,
                     "too few hits: not fitted, no state hit",
                     label);
      return;
    }
    checks.require(out.preparation == static_cast<uint8_t>(tc::Preparation::kFit), "fitted", label);
    uint32_t position = 0;
    bool subset = true;
    for (uint32_t i = 0; i < selection.nFit; ++i) {
      while (position < collected.n && collected.hits[position] != selection.hits[i])
        ++position;
      subset = subset && position < collected.n;
      ++position;
    }
    checks.require(subset, "the fitted hits are collected hits, in their order", label);
    bool pixelsKept = true;
    for (uint32_t i = 0; i < collected.n; ++i)
      if (isPixel(event, collected.hits[i]))
        pixelsKept = pixelsKept && std::find(selection.hits, selection.hits + selection.nFit, collected.hits[i]) !=
                                       selection.hits + selection.nFit;
    checks.require(pixelsKept, "every pixel hit is fitted", label);
    checks.require(selection.hits[selection.nFit - 1] == collected.hits[collected.n - 1],
                   "the outermost collected hit is the last fitted hit",
                   label);
    bool inputs = true;
    for (uint32_t i = 0; i < selection.nFit; ++i) {
      Row const& row = event.row(event.ref(selection.hits[i]));
      ::lst::FitHit const& hit = out.fitInput.hits[i];
      inputs = inputs && sameBits(hit.x, row.x) && sameBits(hit.y, row.y) && sameBits(hit.z, row.z);
      for (int k = 0; k < 6; ++k)
        inputs = inputs && sameBits(hit.cov[k], row.cov[k]);
    }
    checks.require(inputs, "the fit inputs are the rows of the fitted hits (hitsIT for a pLS slot)", label);
    checks.require(out.state.stateHit == expectedStateHit(event, selection.hits[selection.nFit - 1]),
                   "the state hit is the last fitted hit",
                   label);
  }

  // a hand-built case and what it must give
  struct Expectation {
    tc::Preparation preparation;
    uint32_t nCollected;
    std::vector<Ref> fit;   // the fitted hits, inside out
    uint32_t stateHit;      // encoded
    std::vector<Ref> kept;  // hits that must be collected
    std::vector<Ref> lost;  // hits that must not be collected
  };

  void checkExpectation(
      Checks& checks, Event const& event, Candidate const& candidate, Output const& out, Expectation const& expected) {
    const std::string& label = candidate.label;
    checks.require(out.preparation == static_cast<uint8_t>(expected.preparation), "the outcome", label);
    if (expected.preparation == tc::Preparation::kPLS)
      return;
    checks.require(
        out.collected.n == expected.nCollected,
        "collected " + std::to_string(out.collected.n) + " hits, expected " + std::to_string(expected.nCollected),
        label);
    std::vector<uint32_t> fit;
    fit.reserve(expected.fit.size());
    for (Ref ref : expected.fit)
      fit.push_back(event.index(ref));
    const bool sameHits = out.selection.nFit == fit.size() && std::equal(fit.begin(), fit.end(), out.selection.hits);
    checks.require(sameHits,
                   "fitted " + describe(event, out.selection.hits, out.selection.nFit) + ", expected " +
                       describe(event, fit.data(), fit.size()),
                   label);
    checks.require(out.state.stateHit == expected.stateHit, "the encoded state hit", label);
    auto collected = [&](Ref ref) {
      return std::find(out.collected.hits, out.collected.hits + out.collected.n, event.index(ref)) !=
             out.collected.hits + out.collected.n;
    };
    for (Ref ref : expected.kept)
      checks.require(collected(ref), "collected: " + describe(event, std::vector{event.index(ref)}.data(), 1), label);
    for (Ref ref : expected.lost)
      checks.require(
          !collected(ref), "not collected: " + describe(event, std::vector{event.index(ref)}.data(), 1), label);
  }

  uint32_t otHit(Ref ref) { return ::lst::encodeStateHitOT(ref.row); }

  // With only the inner hit of each double-sided OT module fitted: no OT layer slot other than the outermost filled
  // one has both its hits collected.
  void checkOneHitPerModule(Checks& checks, Event const& event, Candidate const& candidate, Output const& out) {
    if (candidate.type == LSTObjType::pLS)
      return;
    int outermost = -1;
    for (int slot = ::lst::Params_TC::kPixelLayerSlots; slot < int(kLayers); ++slot)
      if (!tcSeedStateTest::isEmpty(candidate.slots[slot][0]))
        outermost = slot;
    auto collected = [&](Ref ref) {
      return !tcSeedStateTest::isEmpty(ref) &&
             std::find(out.collected.hits, out.collected.hits + out.collected.n, event.index(ref)) !=
                 out.collected.hits + out.collected.n;
    };
    bool oneHit = true;
    for (int slot = ::lst::Params_TC::kPixelLayerSlots; slot < outermost; ++slot) {
      Ref const* hits = candidate.slots[slot];
      if (!(hits[0] == hits[1]) && collected(hits[0]) && collected(hits[1]))
        oneHit = false;
    }
    checks.require(oneHit, "one hit per OT module but the outermost", candidate.label);
  }

  // the OT row behind an input hit index: the row itself, or for an OT hit of a pLS slot the OT row it copies; null for
  // a pixel hit
  Row const* otRowOf(Event const& event, uint32_t index) {
    const Ref ref = event.ref(index);
    if (!ref.it)
      return &event.ot[ref.row];
    Row const& row = event.it[ref.row];
    return row.detId == ::lst::kPixelModuleId ? nullptr : &event.ot[row.idx];
  }

  // The partners of combineSensors: each one is the other hit of an OT layer slot of the candidate whose hit it is the
  // partner of, and is not collected; the hits of a fit share no partner.
  void checkPartners(Checks& checks, Event const& event, Candidate const& candidate, Output const& out) {
    if (candidate.type == LSTObjType::pLS || out.selection.nFit == 0)
      return;
    tc::Selection const& selection = out.selection;
    bool sameSlot = true, notCollected = true, distinct = true;
    for (uint32_t i = 0; i < selection.nFit; ++i) {
      const uint32_t partner = selection.partner[i];
      if (partner == tc::kNoPartner)
        continue;
      bool found = false;
      for (int slot = ::lst::Params_TC::kPixelLayerSlots; slot < int(kLayers); ++slot) {
        const uint32_t a = event.index(candidate.slots[slot][0]), b = event.index(candidate.slots[slot][1]);
        if ((a == selection.hits[i] && b == partner) || (b == selection.hits[i] && a == partner))
          found = true;
      }
      sameSlot = sameSlot && found;
      notCollected = notCollected && std::find(out.collected.hits, out.collected.hits + out.collected.n, partner) ==
                                         out.collected.hits + out.collected.n;
      for (uint32_t j = 0; j < i; ++j)
        distinct = distinct && selection.partner[j] != partner;
    }
    checks.require(sameSlot, "a partner is the other hit of its node's OT layer slot", candidate.label);
    checks.require(notCollected, "a partner is not a collected hit", candidate.label);
    checks.require(distinct, "no two fitted hits share a partner", candidate.label);
  }

  // The strip-rule records of the fitted hits: for an OT hit rows x and y of its module frame's rotation and its local
  // variances, zeros for a pixel hit; with partners, the position and local x variance of the partner's row, zeros
  // without a partner; the moved flags zero.
  void checkRecords(
      Checks& checks, Event const& event, Candidate const& candidate, Output const& out, bool withPartners) {
    if (candidate.type == LSTObjType::pLS || out.selection.nFit == 0)
      return;
    bool sensors = true, partners = true, moved = true;
    for (uint32_t i = 0; i < out.selection.nFit; ++i) {
      float const* sensor = out.records.sensor[i];
      float const* partner = out.records.partner[i];
      moved = moved && out.records.moved[i] == 0.f;
      Row const* row = otRowOf(event, out.selection.hits[i]);
      if (row == nullptr) {
        for (int k = 0; k < ::lst::kStripSensorValues; ++k)
          sensors = sensors && sensor[k] == 0.f;
      } else {
        auto const& r = event.frames[row->module].rotation();
        const float expected[::lst::kStripSensorValues] = {
            r.xx(), r.xy(), r.xz(), r.yx(), r.yy(), r.yz(), row->varX, row->varY};
        for (int k = 0; k < ::lst::kStripSensorValues; ++k)
          sensors = sensors && sameBits(sensor[k], expected[k]);
      }
      const uint32_t p = withPartners ? out.selection.partner[i] : tc::kNoPartner;
      float expected[::lst::kStripPartnerValues] = {};
      if (p != tc::kNoPartner) {
        Row const& partnerRow = event.row(event.ref(p));
        Row const* partnerOT = otRowOf(event, p);
        expected[0] = partnerRow.x;
        expected[1] = partnerRow.y;
        expected[2] = partnerRow.z;
        expected[3] = partnerOT != nullptr ? partnerOT->varX : -1.f;
      }
      for (int k = 0; k < ::lst::kStripPartnerValues; ++k)
        partners = partners && sameBits(partner[k], expected[k]);
    }
    checks.require(
        sensors, "the sensor records are the module frames and variances of the fitted hits", candidate.label);
    checks.require(partners, "the partner records are the rows of the partners", candidate.label);
    checks.require(moved, "the moved flags are cleared", candidate.label);
  }

  // A hand-built case of combineSensors: its expectation and the partner of each fitted hit (kEmpty: none).
  void checkExpectedPartners(Checks& checks,
                             Event const& event,
                             Candidate const& candidate,
                             Output const& out,
                             std::vector<Ref> const& partners) {
    bool same = out.selection.nFit == partners.size();
    for (uint32_t i = 0; same && i < out.selection.nFit; ++i)
      same = isEmpty(partners[i]) ? out.selection.partner[i] == tc::kNoPartner
                                  : out.selection.partner[i] == event.index(partners[i]);
    std::string got;
    for (uint32_t i = 0; i < out.selection.nFit; ++i)
      got +=
          (i ? " " : "") + (out.selection.partner[i] == tc::kNoPartner ? std::string("-")
                                                                       : describe(event, &out.selection.partner[i], 1));
    checks.require(same, "the partners of the fitted hits: " + got, candidate.label);
  }

  // ---------------------------------------------------------------------------------------------------------------
  // The hand-built cases

  struct Cases {
    Event event;
    std::vector<Expectation> expectations;   // one per candidate
    std::vector<std::vector<Ref>> partners;  // combineSensors: per candidate the partner of each fitted hit
    // for some candidates: hits that must be collected, each with the layer slot of its entry
    std::map<std::size_t, std::vector<std::pair<Ref, int>>> slots;
  };

  // the hits of a hand-built case that must be collected, each in an entry of the given layer slot
  void checkSlots(Checks& checks,
                  Event const& event,
                  Candidate const& candidate,
                  Output const& out,
                  std::vector<std::pair<Ref, int>> const& slots) {
    for (auto const& [ref, slot] : slots) {
      const uint32_t index = event.index(ref);
      const auto entry = std::find(out.collected.hits, out.collected.hits + out.collected.n, index);
      checks.require(
          entry != out.collected.hits + out.collected.n && out.collected.slot[entry - out.collected.hits] == slot,
          "collected in an entry of slot " + std::to_string(slot) + ": " + describe(event, &index, 1),
          candidate.label);
    }
  }

  // the standard modules of slots first..last
  std::vector<Module> addLayers(Event& event, int first, int last) {
    std::vector<Module> modules(kLayers);
    for (int slot = first; slot <= last; ++slot)
      modules[slot] = addLayer(event, slot);
    return modules;
  }

  // the inner and outer hits of the modules of slots first..last, inside out
  std::vector<Ref> hitsOf(std::vector<Module> const& modules, int first, int last) {
    std::vector<Ref> refs;
    for (int slot = first; slot <= last; ++slot) {
      refs.push_back(modules[slot].inner);
      refs.push_back(modules[slot].outer);
    }
    return refs;
  }

  // the four slot hits of a standard pixel track at radii 3, 7, 11 and 16 cm
  uint32_t addStandardPixelTrack(Event& event, uint32_t nHits = 4) {
    return addPixelTrack(event, {{3.f}, {7.f}, {11.f}, {16.f}}, nHits);
  }
  std::vector<Ref> pixelHitsOf(Event const& event, uint32_t pixelTrack) {
    std::vector<Ref> refs;
    refs.reserve(event.pixelTracks[pixelTrack].nSlots);
    for (uint32_t slot = 0; slot < event.pixelTracks[pixelTrack].nSlots; ++slot)
      refs.push_back(event.slot(pixelTrack, slot));
    return refs;
  }

  template <typename... Lists>
  std::vector<Ref> join(Lists const&... lists) {
    std::vector<Ref> all;
    (all.insert(all.end(), lists.begin(), lists.end()), ...);
    return all;
  }

  // positions in a list
  std::vector<Ref> pick(std::vector<Ref> const& list, std::vector<int> const& positions) {
    std::vector<Ref> picked;
    picked.reserve(positions.size());
    for (int position : positions)
      picked.push_back(list[position]);
    return picked;
  }

  // the list without the entry at position
  std::vector<Ref> without(std::vector<Ref> list, int position) {
    list.erase(list.begin() + position);
    return list;
  }

  Cases buildCases() {
    Cases cases;
    Event& event = cases.event;
    auto expect = [&](Expectation expectation) { cases.expectations.push_back(std::move(expectation)); };
    // the first pixel track (pLS row 0, its slot 0 at hitsIT row 0): its slot 0 is the outermost hit of a candidate
    // below, so that the search of the pixel track of a state hit is checked at its lower end
    const uint32_t first = addPixelTrack(event, {{250.f}, {7.f}, {11.f}, {16.f}}, 5);
    // a pixel track whose slot rows a T5 or a T4 must ignore
    const uint32_t ignored = addStandardPixelTrack(event);

    // identity: every hit fitted, inside out (some slots list their outer hit first)
    for (int last : {6, 7, 8}) {
      const auto modules = addLayers(event, 2, last);
      Candidate& candidate =
          event.addCandidate("T5, " + std::to_string(2 * (last - 1)) + " hits", LSTObjType::T5, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= last; ++slot)
        setModule(candidate, slot, modules[slot], slot % 2 == 0);
      event.setPixelSlots(candidate, ignored);
      candidate.pixelSeedIndex = ::lst::kInvalidU32Idx;
      const auto hits = hitsOf(modules, 2, last);
      expect({tc::Preparation::kFit, uint32_t(hits.size()), hits, otHit(hits.back()), {}, pixelHitsOf(event, ignored)});
    }
    {
      const auto modules = addLayers(event, 2, 5);
      Candidate& candidate = event.addCandidate("T4, 8 hits", LSTObjType::T4, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= 5; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto hits = hitsOf(modules, 2, 5);
      expect({tc::Preparation::kFit, 8, hits, otHit(hits.back()), {}, {}});
    }
    {
      // an empty slot between the filled ones
      auto modules = addLayers(event, 2, 7);
      Candidate& candidate = event.addCandidate("T5, 10 hits, slot 4 empty", LSTObjType::T5, ::lst::kInvalidU32Idx);
      for (int slot : {2, 3, 5, 6, 7})
        setModule(candidate, slot, modules[slot]);
      const auto hits = join(hitsOf(modules, 2, 3), hitsOf(modules, 5, 7));
      expect({tc::Preparation::kFit, 10, hits, otHit(hits.back()), {}, {modules[4].inner, modules[4].outer}});
    }
    // the pixelSeedIndex of a T5 or a T4 is none, whatever the candidate holds
    {
      const auto modules = addLayers(event, 2, 6);
      Candidate& candidate = event.addCandidate("T5 holding pixelSeedIndex 7", LSTObjType::T5, 7);
      for (int slot = 2; slot <= 6; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto hits = hitsOf(modules, 2, 6);
      expect({tc::Preparation::kFit, 10, hits, otHit(hits.back()), {}, {}});
    }

    // pT3 and pT5: the pixel hits from hitsIT, then the OT hits
    {
      const uint32_t pixel = addStandardPixelTrack(event);
      const auto modules = addLayers(event, 2, 4);
      Candidate& candidate = event.addCandidate("pT3, 10 hits", LSTObjType::pT3, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto hits = join(pixelHitsOf(event, pixel), hitsOf(modules, 2, 4));
      expect({tc::Preparation::kFit, 10, hits, otHit(hits.back()), {}, {}});
    }
    {
      const uint32_t pixel = addStandardPixelTrack(event, 7);
      const auto modules = addLayers(event, 2, 6);
      Candidate& candidate = event.addCandidate("pT5, 14 hits, a pixel track of 7 hits", LSTObjType::pT5, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 6; ++slot)
        setModule(candidate, slot, modules[slot], true);
      const auto hits = join(pixelHitsOf(event, pixel), hitsOf(modules, 2, 6));
      expect({tc::Preparation::kFit, 14, hits, otHit(hits.back()), {}, {}});
    }
    {
      // 4 pixel and 14 OT hits: the pixel hits and 10 OT hits by the rounded stride 14 / 10 from the first, the
      // outermost forced: OT positions round(1.4 k) for k = 0..8, then 13
      const uint32_t pixel = addStandardPixelTrack(event);
      const auto modules = addLayers(event, 2, 8);
      Candidate& candidate = event.addCandidate("pT5, 18 hits: stride", LSTObjType::pT5, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 8; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto ot = hitsOf(modules, 2, 8);
      const auto hits = join(pixelHitsOf(event, pixel), pick(ot, {0, 1, 3, 4, 6, 7, 8, 10, 11, 13}));
      expect({tc::Preparation::kFit, 18, hits, otHit(ot.back()), {}, {}});
    }
    {
      // 4 pixel and 12 OT hits: OT positions round(1.2 k) for k = 0..8, then 11
      const uint32_t pixel = addStandardPixelTrack(event);
      const auto modules = addLayers(event, 2, 7);
      Candidate& candidate = event.addCandidate("pT5, 16 hits: stride", LSTObjType::pT5, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 7; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto ot = hitsOf(modules, 2, 7);
      const auto hits = join(pixelHitsOf(event, pixel), pick(ot, {0, 1, 2, 4, 5, 6, 7, 8, 10, 11}));
      expect({tc::Preparation::kFit, 16, hits, otHit(ot.back()), {}, {}});
    }

    // an OT hit of the pixel track that is also an OT hit of the candidate: the pLS copy, collected first, is kept
    {
      const auto modules = addLayers(event, 2, 4);
      const uint32_t pixel = addPixelTrack(event, {{3.f}, {7.f}, {11.f}, {0.f, int(modules[2].inner.row)}}, 5);
      Candidate& candidate = event.addCandidate("pT3, a pLS slot sharing an OT hit", LSTObjType::pT3, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      // 9 hits: one too many, the smallest separation is the innermost module (0.10 cm): its outer hit is dropped
      const auto collected = join(pixelHitsOf(event, pixel), hitsOf(modules, 2, 4));
      const auto all = without(collected, 4);  // the OT copy of the shared hit
      expect(
          {tc::Preparation::kFit, 9, without(all, 4), otHit(all.back()), {event.slot(pixel, 3)}, {modules[2].inner}});
    }
    {
      // the shared hit is the outermost hit: the state sits on the pLS copy, encoded by its OT index
      const auto modules = addLayers(event, 2, 4);
      const uint32_t pixel = addPixelTrack(event, {{3.f}, {7.f}, {11.f}, {0.f, int(modules[4].outer.row)}}, 4);
      Candidate& candidate = event.addCandidate("pT3, the outermost hit shared with a pLS slot", LSTObjType::pT3, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto pixels = pixelHitsOf(event, pixel);
      // 9 hits, the outer hit of the innermost module dropped
      const std::vector<Ref> hits = {pixels[0],
                                     pixels[1],
                                     pixels[2],
                                     modules[2].inner,
                                     modules[3].inner,
                                     modules[3].outer,
                                     modules[4].inner,
                                     pixels[3]};
      expect({tc::Preparation::kFit, 9, hits, otHit(modules[4].outer), {}, {modules[4].outer}});
    }
    // The shared hit's slot partner degenerate with it (the same transverse position, 0.3 cm apart in z): the pLS copy
    // stands for the shared hit, so the partner is tested against it, else the two would be consecutive nodes of no
    // transverse separation; the outer one of the two is dropped.
    for (bool sharedFirst : {true, false}) {
      // the partner outer: dropped, whether the shared hit is listed first in its slot or second
      auto modules = addLayers(event, 2, 4);
      modules[2] = addModule(event, layerRadius(2), 0.f, 0.f, 0.3f);
      const uint32_t pixel = addPixelTrack(event, {{3.f}, {7.f}, {11.f}, {0.f, int(modules[2].inner.row)}}, 5);
      Candidate& candidate =
          event.addCandidate(std::string("pT3, a shared OT hit with an outer degenerate partner, listed ") +
                                 (sharedFirst ? "first" : "second"),
                             LSTObjType::pT3,
                             0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot], !sharedFirst && slot == 2);
      // 8 hits: the pixel hits with the pLS copy of the shared hit, then modules 3 and 4
      const auto hits = join(pixelHitsOf(event, pixel), hitsOf(modules, 3, 4));
      expect({tc::Preparation::kFit,
              8,
              hits,
              otHit(modules[4].outer),
              {event.slot(pixel, 3)},
              {modules[2].inner, modules[2].outer}});
    }
    {
      // the partner inner: it takes the entry of the pLS copy, the outer hit of the pair
      auto modules = addLayers(event, 2, 4);
      modules[2] = addModule(event, layerRadius(2), 0.f, 0.f, 0.3f);
      const uint32_t pixel = addPixelTrack(event, {{3.f}, {7.f}, {11.f}, {0.f, int(modules[2].outer.row)}}, 5);
      Candidate& candidate =
          event.addCandidate("pT3, a shared OT hit with an inner degenerate partner", LSTObjType::pT3, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      // 8 hits: the three pixel hits, the partner, modules 3 and 4
      const auto pixels = pixelHitsOf(event, pixel);
      const auto hits = join(pick(pixels, {0, 1, 2}), std::vector<Ref>{modules[2].inner}, hitsOf(modules, 3, 4));
      expect({tc::Preparation::kFit,
              8,
              hits,
              otHit(modules[4].outer),
              {modules[2].inner},
              {event.slot(pixel, 3), modules[2].outer}});
    }

    // A pixel track's OT hit and a different OT rechit of an OT slot at the same transverse position, 0.147 cm apart
    // in z (two rechits in one macro-pixel column of a PS module): one entry, in the pLS slot, with the one of the two
    // closer to the origin in 3D, else the two would be consecutive nodes of no transverse separation.
    for (bool pixelTrackInner : {true, false}) {
      const auto modules = addLayers(event, 2, 6);
      const float r = layerRadius(2);
      const Ref other = addOT(event, r, 1.f, 0.5f * r + (pixelTrackInner ? -0.147f : 0.147f));
      const uint32_t pixel = addPixelTrack(event, {{3.f}, {7.f}, {11.f}, {0.f, int(other.row)}}, 5);
      const std::string label = std::string("pT5, an OT hit of a pLS slot at the transverse position of an OT slot ") +
                                "hit, the " + (pixelTrackInner ? "pLS" : "OT") + " slot's one inner";
      Candidate& candidate = event.addCandidate(label, LSTObjType::pT5, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 6; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto pixels = pixelHitsOf(event, pixel);
      const Ref inner = pixelTrackInner ? pixels[3] : modules[2].inner;
      const Ref outer = pixelTrackInner ? modules[2].inner : pixels[3];
      // 13 hits: the pixel hits, the inner one of the two in pLS slot 1, the outer hit of module 2 and modules 3 to 6;
      // one too many, the smallest separation (0.10 cm) is the outer hit of module 2's, which is dropped
      expect({tc::Preparation::kFit,
              13,
              join(pick(pixels, {0, 1, 2}), std::vector<Ref>{inner}, hitsOf(modules, 3, 6)),
              otHit(modules[6].outer),
              {inner, modules[2].outer},
              {outer}});
      cases.slots[cases.expectations.size() - 1] = {{inner, 1}, {modules[2].outer, 2}};
    }

    // two equal indices in a slot count once
    {
      const auto modules = addLayers(event, 2, 5);
      Candidate& candidate =
          event.addCandidate("T4, a slot with two equal indices", LSTObjType::T4, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= 5; ++slot)
        setModule(candidate, slot, modules[slot]);
      candidate.slots[3][1] = modules[3].inner;
      // 7 hits: the outer hit of the innermost module dropped
      expect(
          {tc::Preparation::kFit,
           7,
           {modules[2].inner, modules[3].inner, modules[4].inner, modules[4].outer, modules[5].inner, modules[5].outer},
           otHit(modules[5].outer),
           {},
           {}});
    }
    {
      // a pixel track with 3 slot hits: its last pixel slot repeats its third hit
      const uint32_t pixel = addPixelTrack(event, {{3.f}, {7.f}, {11.f}}, 3);
      const auto modules = addLayers(event, 2, 4);
      Candidate& candidate = event.addCandidate("pT3, a pixel track of 3 hits", LSTObjType::pT3, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto all = join(pixelHitsOf(event, pixel), hitsOf(modules, 2, 4));
      expect({tc::Preparation::kFit, 9, without(all, 4), otHit(all.back()), {}, {}});
    }

    // degenerate pairs: the outer hit of a pair closer than 1e-4 cm transversely is dropped (here 0.3 cm apart in z,
    // the farther one listed first), the inner one kept
    for (float dy : {0.f, 0.9e-4f, 1.1e-4f}) {
      auto modules = addLayers(event, 2, 6);
      modules[4] = addModule(event, layerRadius(4), 0.f, dy, 0.3f);
      Candidate& candidate =
          event.addCandidate("T5, a pair " + std::to_string(dy) + " cm apart", LSTObjType::T5, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= 6; ++slot)
        setModule(candidate, slot, modules[slot], true);
      const auto all = hitsOf(modules, 2, 6);
      if (dy < 1e-4f) {
        // 9 hits: the outer hit of the innermost module dropped
        expect({tc::Preparation::kFit,
                9,
                without(without(all, 5), 1),
                otHit(all.back()),
                {modules[4].inner},
                {modules[4].outer}});
      } else {
        expect({tc::Preparation::kFit, 10, all, otHit(all.back()), {modules[4].inner, modules[4].outer}, {}});
      }
    }
    {
      // a degenerate outermost pair: the state sits on its inner hit
      auto modules = addLayers(event, 2, 6);
      modules[6] = addModule(event, layerRadius(6), 0.f, 0.f, 0.3f);
      Candidate& candidate =
          event.addCandidate("T5, a degenerate outermost pair", LSTObjType::T5, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= 6; ++slot)
        setModule(candidate, slot, modules[slot], true);
      const auto all = hitsOf(modules, 2, 6);
      expect({tc::Preparation::kFit,
              9,
              without(without(all, 9), 1),
              otHit(modules[6].inner),
              {modules[6].inner},
              {modules[6].outer}});
    }
    {
      // one hit too many (slot 3 lists its inner hit twice) with the smallest separation (0.01 cm) at the outermost
      // pair: that pair is kept, the next smallest (the innermost module, 0.10 cm) loses its outer hit
      auto modules = addLayers(event, 2, 6);
      modules[6] = addModule(event, layerRadius(6), 0.01f);
      Candidate& candidate =
          event.addCandidate("T5, one hit too many, the closest pair outermost", LSTObjType::T5, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= 6; ++slot)
        setModule(candidate, slot, modules[slot]);
      candidate.slots[3][1] = modules[3].inner;
      expect({tc::Preparation::kFit,
              9,
              {modules[2].inner,
               modules[3].inner,
               modules[4].inner,
               modules[4].outer,
               modules[5].inner,
               modules[5].outer,
               modules[6].inner,
               modules[6].outer},
              otHit(modules[6].outer),
              {},
              {}});
    }

    // the smallest sizes, and 13 and 15 hits
    {
      const auto modules = addLayers(event, 2, 3);
      Candidate& candidate = event.addCandidate("T4, 4 hits: too few", LSTObjType::T4, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= 3; ++slot)
        setModule(candidate, slot, modules[slot]);
      expect({tc::Preparation::kTooFewHits, 4, {}, ::lst::kInvalidU32Idx, {}, {}});
    }
    {
      auto modules = addLayers(event, 2, 4);
      modules[3] = addModule(event, layerRadius(3), 0.f, 0.f, 0.3f);
      Candidate& candidate = event.addCandidate("T4, 5 hits", LSTObjType::T4, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      expect({tc::Preparation::kFit,
              5,
              {modules[2].inner, modules[2].outer, modules[3].inner, modules[4].inner, modules[4].outer},
              otHit(modules[4].outer),
              {},
              {}});
    }
    {
      const auto modules = addLayers(event, 2, 4);
      Candidate& candidate = event.addCandidate("T4, 6 hits", LSTObjType::T4, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto hits = hitsOf(modules, 2, 4);
      expect({tc::Preparation::kFit, 6, hits, otHit(hits.back()), {}, {}});
    }
    {
      auto modules = addLayers(event, 2, 8);
      modules[5] = addModule(event, layerRadius(5), 0.f, 0.f, 0.3f);
      Candidate& candidate = event.addCandidate("T5, 13 hits", LSTObjType::T5, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= 8; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto all = hitsOf(modules, 2, 8);
      expect({tc::Preparation::kFit, 13, without(without(all, 7), 1), otHit(all.back()), {}, {}});
    }
    {
      const uint32_t pixel = addStandardPixelTrack(event);
      auto modules = addLayers(event, 2, 7);
      modules[5] = addModule(event, layerRadius(5), 0.f, 0.f, 0.3f);
      Candidate& candidate = event.addCandidate("pT5, 15 hits", LSTObjType::pT5, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 7; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto all = join(pixelHitsOf(event, pixel), hitsOf(modules, 2, 7));
      // the outer hit of slot 5 is degenerate, then the innermost module loses its outer hit (never a pixel hit)
      expect({tc::Preparation::kFit, 15, without(without(all, 11), 5), otHit(all.back()), {}, {}});
    }

    // a pLS is not fitted
    {
      const uint32_t pixel = addStandardPixelTrack(event);
      Candidate& candidate = event.addCandidate("pLS", LSTObjType::pLS, 0);
      event.setPLSSlots(candidate, pixel);
      expect({tc::Preparation::kPLS, 0, {}, ::lst::kInvalidU32Idx, {}, {}});
    }

    // the state on a pixel hit (pixel hits placed outside the OT hits): its position in its pixel track, from its
    // slot and the hit count of the track: slot 3 of a 6-hit track is hit 5, slot 2 is hit 2
    {
      const uint32_t pixel = addPixelTrack(event, {{3.f}, {7.f}, {11.f}, {250.f}}, 6);
      const auto modules = addLayers(event, 2, 4);
      Candidate& candidate = event.addCandidate("pT3, the state on pixel slot 3", LSTObjType::pT3, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto pixels = pixelHitsOf(event, pixel);
      const auto hits = join(pick(pixels, {0, 1, 2}), hitsOf(modules, 2, 4), pick(pixels, {3}));
      expect({tc::Preparation::kFit, 10, hits, ::lst::encodeStateHitPixel(5), {}, {}});
    }
    {
      const uint32_t pixel = addPixelTrack(event, {{3.f}, {7.f}, {260.f}, {250.f}}, 6);
      const auto modules = addLayers(event, 2, 4);
      Candidate& candidate = event.addCandidate("pT3, the state on pixel slot 2", LSTObjType::pT3, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto pixels = pixelHitsOf(event, pixel);
      const auto hits = join(pick(pixels, {0, 1}), hitsOf(modules, 2, 4), pick(pixels, {3, 2}));
      expect({tc::Preparation::kFit, 10, hits, ::lst::encodeStateHitPixel(2), {}, {}});
    }
    {
      // slot 0 of the first pixel track, the hit at its firstHit: hit 0
      const auto modules = addLayers(event, 2, 4);
      Candidate& candidate =
          event.addCandidate("pT3, the state on slot 0 of the first pixel track", LSTObjType::pT3, 0);
      event.setPixelSlots(candidate, first);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto pixels = pixelHitsOf(event, first);
      const auto hits = join(pick(pixels, {1, 2, 3}), hitsOf(modules, 2, 4), pick(pixels, {0}));
      expect({tc::Preparation::kFit, 10, hits, ::lst::encodeStateHitPixel(0), {}, {}});
    }
    return cases;
  }

  // The hand-built cases with only the inner hit of each double-sided OT module fitted, except the outermost one.
  Cases buildOneHitCases() {
    Cases cases;
    Event& event = cases.event;
    auto expect = [&](Expectation expectation) { cases.expectations.push_back(std::move(expectation)); };
    // the inner hits of the modules of slots first..last
    auto innerOf = [](std::vector<Module> const& modules, int first, int last) {
      std::vector<Ref> refs;
      for (int slot = first; slot <= last; ++slot)
        refs.push_back(modules[slot].inner);
      return refs;
    };
    // T5: 4 inner hits and the outermost pair (some slots list their outer hit first)
    {
      const auto modules = addLayers(event, 2, 6);
      Candidate& candidate = event.addCandidate("T5, 10 hits", LSTObjType::T5, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= 6; ++slot)
        setModule(candidate, slot, modules[slot], slot % 2 == 0);
      const auto hits = join(innerOf(modules, 2, 5), hitsOf(modules, 6, 6));
      expect({tc::Preparation::kFit,
              6,
              hits,
              otHit(modules[6].outer),
              {},
              {modules[2].outer, modules[3].outer, modules[4].outer, modules[5].outer}});
    }
    {
      const auto modules = addLayers(event, 2, 8);
      Candidate& candidate = event.addCandidate("T5, 14 hits", LSTObjType::T5, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= 8; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto hits = join(innerOf(modules, 2, 7), hitsOf(modules, 8, 8));
      expect({tc::Preparation::kFit, 8, hits, otHit(modules[8].outer), {}, {}});
    }
    {
      // an empty slot, and the outermost filled slot below the last slot
      const auto modules = addLayers(event, 2, 7);
      Candidate& candidate = event.addCandidate("T5, 10 hits, slot 5 empty", LSTObjType::T5, ::lst::kInvalidU32Idx);
      for (int slot : {2, 3, 4, 6, 7})
        setModule(candidate, slot, modules[slot]);
      const auto hits = join(innerOf(modules, 2, 4), innerOf(modules, 6, 6), hitsOf(modules, 7, 7));
      expect({tc::Preparation::kFit, 6, hits, otHit(modules[7].outer), {}, {modules[5].inner, modules[6].outer}});
    }
    {
      // a degenerate outermost pair: today's rule, the state on its inner hit
      auto modules = addLayers(event, 2, 6);
      modules[6] = addModule(event, layerRadius(6), 0.f, 0.f, 0.3f);
      Candidate& candidate =
          event.addCandidate("T5, a degenerate outermost pair", LSTObjType::T5, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= 6; ++slot)
        setModule(candidate, slot, modules[slot], true);
      const auto hits = innerOf(modules, 2, 6);
      expect({tc::Preparation::kFit, 5, hits, otHit(modules[6].inner), {}, {modules[6].outer}});
    }
    // T4: 3 inner hits and the outermost pair
    {
      const auto modules = addLayers(event, 2, 5);
      Candidate& candidate = event.addCandidate("T4, 8 hits", LSTObjType::T4, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= 5; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto hits = join(innerOf(modules, 2, 4), hitsOf(modules, 5, 5));
      expect({tc::Preparation::kFit, 5, hits, otHit(modules[5].outer), {}, {}});
    }
    {
      // the hit kept is the one closer to the origin, whatever its place in the slot: here the second one
      auto modules = addLayers(event, 2, 5);
      modules[3] = addModule(event, layerRadius(3), -0.10f);
      Candidate& candidate = event.addCandidate(
          "T4, a module whose second listed hit is the closer one", LSTObjType::T4, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= 5; ++slot)
        setModule(candidate, slot, modules[slot]);
      expect({tc::Preparation::kFit,
              5,
              {modules[2].inner, modules[3].outer, modules[4].inner, modules[5].inner, modules[5].outer},
              otHit(modules[5].outer),
              {},
              {modules[3].inner}});
    }
    // pT3 and pT5: every pixel hit, the inner hits, the outermost pair
    {
      const uint32_t pixel = addStandardPixelTrack(event);
      const auto modules = addLayers(event, 2, 4);
      Candidate& candidate = event.addCandidate("pT3, 10 hits", LSTObjType::pT3, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto hits = join(pixelHitsOf(event, pixel), innerOf(modules, 2, 3), hitsOf(modules, 4, 4));
      expect({tc::Preparation::kFit, 8, hits, otHit(modules[4].outer), {}, {}});
    }
    {
      const uint32_t pixel = addStandardPixelTrack(event, 7);
      const auto modules = addLayers(event, 2, 6);
      Candidate& candidate = event.addCandidate("pT5, 14 hits, a pixel track of 7 hits", LSTObjType::pT5, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 6; ++slot)
        setModule(candidate, slot, modules[slot], true);
      const auto hits = join(pixelHitsOf(event, pixel), innerOf(modules, 2, 5), hitsOf(modules, 6, 6));
      expect({tc::Preparation::kFit, 10, hits, otHit(modules[6].outer), {}, {}});
    }
    {
      const uint32_t pixel = addStandardPixelTrack(event);
      const auto modules = addLayers(event, 2, 8);
      Candidate& candidate = event.addCandidate("pT5, 18 hits", LSTObjType::pT5, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 8; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto hits = join(pixelHitsOf(event, pixel), innerOf(modules, 2, 7), hitsOf(modules, 8, 8));
      expect({tc::Preparation::kFit, 12, hits, otHit(modules[8].outer), {}, {}});
    }
    {
      // the inner hit of a module is an OT hit of the pixel track: the pLS copy stands for it, the outer hit is
      // dropped; 7 hits, one too many: the smallest transverse separation (9 cm, from the pixel hit at 11 cm) is the
      // pLS copy's, which the fit-size choice drops
      const auto modules = addLayers(event, 2, 4);
      const uint32_t pixel = addPixelTrack(event, {{3.f}, {7.f}, {11.f}, {0.f, int(modules[2].inner.row)}}, 5);
      Candidate& candidate =
          event.addCandidate("pT3, a pLS slot sharing the inner hit of a module", LSTObjType::pT3, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto pixels = pixelHitsOf(event, pixel);
      const auto hits = join(pick(pixels, {0, 1, 2}), innerOf(modules, 3, 3), hitsOf(modules, 4, 4));
      expect({tc::Preparation::kFit,
              7,
              hits,
              otHit(modules[4].outer),
              {event.slot(pixel, 3)},
              {modules[2].inner, modules[2].outer, modules[3].outer}});
    }
    {
      // the outer hit of a module is an OT hit of the pixel track: the pLS copy is kept, with the inner hit
      const auto modules = addLayers(event, 2, 4);
      const uint32_t pixel = addPixelTrack(event, {{3.f}, {7.f}, {11.f}, {0.f, int(modules[2].outer.row)}}, 5);
      Candidate& candidate =
          event.addCandidate("pT3, a pLS slot sharing the outer hit of a module", LSTObjType::pT3, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto pixels = pixelHitsOf(event, pixel);
      const auto hits = join(pick(pixels, {0, 1, 2}),
                             std::vector<Ref>{modules[2].inner, pixels[3]},
                             innerOf(modules, 3, 3),
                             hitsOf(modules, 4, 4));
      expect({tc::Preparation::kFit,
              8,
              hits,
              otHit(modules[4].outer),
              {event.slot(pixel, 3), modules[2].inner},
              {modules[2].outer, modules[3].outer}});
    }
    {
      // the inner hit of a module at the transverse position of an OT hit of the pixel track, 0.147 cm closer to the
      // origin in z (two rechits in one macro-pixel column): it takes the entry of the pLS slot, the outer hit of the
      // module is dropped
      const auto modules = addLayers(event, 2, 5);
      const float r = layerRadius(2);
      const Ref other = addOT(event, r, 1.f, 0.5f * r + 0.147f);
      const uint32_t pixel = addPixelTrack(event, {{3.f}, {7.f}, {11.f}, {0.f, int(other.row)}}, 5);
      Candidate& candidate = event.addCandidate(
          "pT5, the inner hit of a module at the transverse position of an OT hit of a pLS slot", LSTObjType::pT5, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 5; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto pixels = pixelHitsOf(event, pixel);
      const auto hits = join(pick(pixels, {0, 1, 2}), innerOf(modules, 2, 4), hitsOf(modules, 5, 5));
      expect({tc::Preparation::kFit,
              8,
              hits,
              otHit(modules[5].outer),
              {modules[2].inner},
              {pixels[3], modules[2].outer, modules[3].outer}});
      cases.slots[cases.expectations.size() - 1] = {{modules[2].inner, 1}};
    }
    return cases;
  }

  // The standard module of a slot with the two strips equally long, as a 2S module: the outer hit's variance along its
  // strip that of the inner hit (the standard modules have it larger, as a PS module).
  Module addLayerEqualStrips(Event& event, int slot) {
    const Module module = addLayer(event, slot);
    Row& outer = event.ot[module.outer.row];
    outer.varY = event.ot[module.inner.row].varY;
    tcSeedStateTest::setOTCovariance(event, outer);
    return module;
  }

  // The hand-built cases with one node per double-sided OT module and its partner (combineSensors).
  Cases buildCombineCases() {
    Cases cases;
    Event& event = cases.event;
    auto expect = [&](Expectation expectation, std::vector<Ref> partners) {
      cases.expectations.push_back(std::move(expectation));
      cases.partners.push_back(std::move(partners));
    };
    auto innerOf = [](std::vector<Module> const& modules, int first, int last) {
      std::vector<Ref> refs;
      for (int slot = first; slot <= last; ++slot)
        refs.push_back(modules[slot].inner);
      return refs;
    };
    auto outerOf = [](std::vector<Module> const& modules, int first, int last) {
      std::vector<Ref> refs;
      for (int slot = first; slot <= last; ++slot)
        refs.push_back(modules[slot].outer);
      return refs;
    };
    const std::vector<Ref> none1{kEmpty}, none2{kEmpty, kEmpty}, none3{kEmpty, kEmpty, kEmpty},
        none4{kEmpty, kEmpty, kEmpty, kEmpty};
    // T5, an outermost PS module: the inner hits with the outer ones as partners, the outermost pair both nodes
    {
      const auto modules = addLayers(event, 2, 6);
      Candidate& candidate = event.addCandidate("T5, an outermost PS module", LSTObjType::T5, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= 6; ++slot)
        setModule(candidate, slot, modules[slot], slot % 2 == 0);
      expect({tc::Preparation::kFit,
              6,
              join(innerOf(modules, 2, 5), hitsOf(modules, 6, 6)),
              otHit(modules[6].outer),
              {},
              outerOf(modules, 2, 5)},
             join(outerOf(modules, 2, 5), none2));
    }
    // T5, an outermost 2S module: one node, its outer hit, the state's, with the inner one as its partner
    {
      auto modules = addLayers(event, 2, 5);
      modules[6] = addLayerEqualStrips(event, 6);
      Candidate& candidate = event.addCandidate("T5, an outermost 2S module", LSTObjType::T5, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= 6; ++slot)
        setModule(candidate, slot, modules[slot]);
      expect({tc::Preparation::kFit,
              5,
              join(innerOf(modules, 2, 5), outerOf(modules, 6, 6)),
              otHit(modules[6].outer),
              {},
              {modules[6].inner}},
             join(outerOf(modules, 2, 5), innerOf(modules, 6, 6)));
    }
    // T5, a degenerate outermost pair: its inner hit, the state's, with the dropped outer one as its partner
    {
      auto modules = addLayers(event, 2, 6);
      modules[6] = addModule(event, layerRadius(6), 0.f, 0.f, 0.3f);
      Candidate& candidate =
          event.addCandidate("T5, a degenerate outermost pair", LSTObjType::T5, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= 6; ++slot)
        setModule(candidate, slot, modules[slot], true);
      expect({tc::Preparation::kFit, 5, innerOf(modules, 2, 6), otHit(modules[6].inner), {}, {modules[6].outer}},
             outerOf(modules, 2, 6));
    }
    // T5, 7 collected hits: the fit-size choice drops the node of slot 3, and its partner with it
    {
      const auto modules = addLayers(event, 2, 7);
      Candidate& candidate =
          event.addCandidate("T5, a node dropped by the fit-size choice", LSTObjType::T5, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= 7; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto nodes = join(innerOf(modules, 2, 6), hitsOf(modules, 7, 7));
      expect({tc::Preparation::kFit, 7, without(nodes, 1), otHit(modules[7].outer), {modules[3].inner}, {}},
             join(outerOf(modules, 2, 2), outerOf(modules, 4, 6), none2));
    }
    // T4, an outermost PS module
    {
      const auto modules = addLayers(event, 2, 5);
      Candidate& candidate = event.addCandidate("T4, an outermost PS module", LSTObjType::T4, ::lst::kInvalidU32Idx);
      for (int slot = 2; slot <= 5; ++slot)
        setModule(candidate, slot, modules[slot]);
      expect({tc::Preparation::kFit,
              5,
              join(innerOf(modules, 2, 4), hitsOf(modules, 5, 5)),
              otHit(modules[5].outer),
              {},
              outerOf(modules, 2, 4)},
             join(outerOf(modules, 2, 4), none2));
    }
    // pT3, an outermost PS module: the pixel hits have no partner
    {
      const uint32_t pixel = addStandardPixelTrack(event);
      const auto modules = addLayers(event, 2, 4);
      Candidate& candidate = event.addCandidate("pT3, an outermost PS module", LSTObjType::pT3, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      expect({tc::Preparation::kFit,
              8,
              join(pixelHitsOf(event, pixel), innerOf(modules, 2, 3), hitsOf(modules, 4, 4)),
              otHit(modules[4].outer),
              {},
              {}},
             join(none4, outerOf(modules, 2, 3), none2));
    }
    // pT3, an outermost 2S module, 7 collected hits: the node of slot 2, closest to the last pixel hit, is dropped
    {
      const uint32_t pixel = addStandardPixelTrack(event);
      auto modules = addLayers(event, 2, 3);
      modules[4] = addLayerEqualStrips(event, 4);
      Candidate& candidate = event.addCandidate("pT3, an outermost 2S module", LSTObjType::pT3, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      expect({tc::Preparation::kFit,
              7,
              join(pixelHitsOf(event, pixel), innerOf(modules, 3, 3), outerOf(modules, 4, 4)),
              otHit(modules[4].outer),
              {},
              {modules[4].inner}},
             join(none4, outerOf(modules, 3, 3), innerOf(modules, 4, 4)));
    }
    // pT5, an outermost PS module
    {
      const uint32_t pixel = addStandardPixelTrack(event);
      const auto modules = addLayers(event, 2, 6);
      Candidate& candidate = event.addCandidate("pT5, an outermost PS module", LSTObjType::pT5, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 6; ++slot)
        setModule(candidate, slot, modules[slot], true);
      expect({tc::Preparation::kFit,
              10,
              join(pixelHitsOf(event, pixel), innerOf(modules, 2, 5), hitsOf(modules, 6, 6)),
              otHit(modules[6].outer),
              {},
              {}},
             join(none4, outerOf(modules, 2, 5), none2));
    }
    // the inner hit of a module is an OT hit of the pixel track: the slot is skipped, no partner
    {
      const auto modules = addLayers(event, 2, 4);
      const uint32_t pixel = addPixelTrack(event, {{3.f}, {7.f}, {11.f}, {0.f, int(modules[2].inner.row)}}, 5);
      Candidate& candidate =
          event.addCandidate("pT3, a pLS slot sharing the inner hit of a module", LSTObjType::pT3, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto pixels = pixelHitsOf(event, pixel);
      expect({tc::Preparation::kFit,
              7,
              join(pick(pixels, {0, 1, 2}), innerOf(modules, 3, 3), hitsOf(modules, 4, 4)),
              otHit(modules[4].outer),
              {event.slot(pixel, 3)},
              {modules[2].inner, modules[2].outer, modules[3].outer}},
             join(none3, outerOf(modules, 3, 3), none2));
    }
    // the outer hit of a module is an OT hit of the pixel track: the slot is taken as it is, no partner
    {
      const auto modules = addLayers(event, 2, 4);
      const uint32_t pixel = addPixelTrack(event, {{3.f}, {7.f}, {11.f}, {0.f, int(modules[2].outer.row)}}, 5);
      Candidate& candidate =
          event.addCandidate("pT3, a pLS slot sharing the outer hit of a module", LSTObjType::pT3, 0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto pixels = pixelHitsOf(event, pixel);
      expect({tc::Preparation::kFit,
              8,
              join(pick(pixels, {0, 1, 2}),
                   std::vector<Ref>{modules[2].inner, pixels[3]},
                   innerOf(modules, 3, 3),
                   hitsOf(modules, 4, 4)),
              otHit(modules[4].outer),
              {event.slot(pixel, 3), modules[2].inner},
              {modules[2].outer, modules[3].outer}},
             join(none4, none1, outerOf(modules, 3, 3), none2));
    }
    // the inner hit of an outermost module of equal strips (whose inner hit, appended, would become the partner of the
    // outer one) at the transverse position of an OT hit of the pixel track and 0.147 cm closer to the origin in z: it
    // takes the entry of the pLS slot, and the outer hit of the module is a node of its own, with no partner, the
    // entry before it being of another slot; 7 hits, one too many: the node of slot 2, closest to the last pixel hit,
    // is dropped
    {
      auto modules = addLayers(event, 2, 3);
      modules[4] = addLayerEqualStrips(event, 4);
      const float r = layerRadius(4);
      const Ref other = addOT(event, r, 1.f, 0.5f * r + 0.147f);
      const uint32_t pixel = addPixelTrack(event, {{3.f}, {7.f}, {11.f}, {0.f, int(other.row)}}, 5);
      Candidate& candidate = event.addCandidate(
          "pT3, the inner hit of an outermost 2S module at the transverse position of an OT hit of a pLS slot",
          LSTObjType::pT3,
          0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto pixels = pixelHitsOf(event, pixel);
      expect({tc::Preparation::kFit,
              7,
              join(pick(pixels, {0, 1, 2}), innerOf(modules, 3, 4), outerOf(modules, 4, 4)),
              otHit(modules[4].outer),
              {modules[2].inner, modules[4].inner, modules[4].outer},
              {pixels[3]}},
             join(none3, outerOf(modules, 3, 3), none2));
      cases.slots[cases.expectations.size() - 1] = {{modules[4].inner, 1}, {modules[4].outer, 4}};
    }
    // an OT hit of the pixel track and a hit of the candidate at the same transverse position, 0.147 cm apart in z, the
    // candidate's hit closer to the origin: it takes the entry of the pLS slot, and its would-be partner, the other hit
    // of its module, becomes the partner of that entry, which has none
    {
      // the inner hit of a module other than the outermost one: its outer hit is the entry's partner
      const auto modules = addLayers(event, 2, 5);
      const Row twin = event.ot[modules[2].inner.row];
      const Ref other = addOT(event, twin.x, twin.y, twin.z + 0.147f);
      const uint32_t pixel = addPixelTrack(event, {{3.f}, {7.f}, {11.f}, {0.f, int(other.row)}}, 5);
      Candidate& candidate = event.addCandidate(
          "pT5, the inner hit of a module at the transverse position of an OT hit of a pLS slot, the outer hit its "
          "partner",
          LSTObjType::pT5,
          0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 5; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto pixels = pixelHitsOf(event, pixel);
      expect({tc::Preparation::kFit,
              8,
              join(pick(pixels, {0, 1, 2}), innerOf(modules, 2, 4), hitsOf(modules, 5, 5)),
              otHit(modules[5].outer),
              {},
              {pixels[3], modules[2].outer}},
             join(none3, outerOf(modules, 2, 4), none2));
      cases.slots[cases.expectations.size() - 1] = {{modules[2].inner, 1}};
    }
    {
      // the OT hit of the pixel track closer to the origin, and on another sensor than the inner hit of the module
      // (each OT row of the test is a sensor of its own): the entry keeps it, with no partner, and the outer hit of the
      // module, the would-be partner, is dropped
      const auto modules = addLayers(event, 2, 5);
      const Row twin = event.ot[modules[2].inner.row];
      const Ref other = addOT(event, twin.x, twin.y, twin.z - 0.147f);
      const uint32_t pixel = addPixelTrack(event, {{3.f}, {7.f}, {11.f}, {0.f, int(other.row)}}, 5);
      Candidate& candidate = event.addCandidate(
          "pT5, the inner hit of a module at the transverse position of a closer OT hit of a pLS slot on another "
          "sensor, no partner",
          LSTObjType::pT5,
          0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 5; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto pixels = pixelHitsOf(event, pixel);
      expect({tc::Preparation::kFit,
              8,
              join(pixels, innerOf(modules, 3, 4), hitsOf(modules, 5, 5)),
              otHit(modules[5].outer),
              {},
              {modules[2].inner, modules[2].outer}},
             join(none4, outerOf(modules, 3, 4), none2));
      cases.slots[cases.expectations.size() - 1] = {{pixels[3], 1}};
    }
    {
      // the outer hit of an outermost module of equal strips: the inner hit, its would-be partner, is the entry's
      // partner
      auto modules = addLayers(event, 2, 3);
      modules[4] = addLayerEqualStrips(event, 4);
      const Row twin = event.ot[modules[4].outer.row];
      const Ref other = addOT(event, twin.x, twin.y, twin.z + 0.147f);
      const uint32_t pixel = addPixelTrack(event, {{3.f}, {7.f}, {11.f}, {0.f, int(other.row)}}, 5);
      Candidate& candidate = event.addCandidate(
          "pT3, the outer hit of an outermost 2S module at the transverse position of an OT hit of a pLS slot, the "
          "inner hit its partner",
          LSTObjType::pT3,
          0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto pixels = pixelHitsOf(event, pixel);
      expect({tc::Preparation::kFit,
              6,
              join(pick(pixels, {0, 1, 2}), innerOf(modules, 2, 3), outerOf(modules, 4, 4)),
              otHit(modules[4].outer),
              {},
              {pixels[3], modules[4].inner}},
             join(none3, outerOf(modules, 2, 3), innerOf(modules, 4, 4)));
      cases.slots[cases.expectations.size() - 1] = {{modules[4].outer, 1}};
    }
    {
      // the inner hit of a degenerate outermost pair: the dropped outer hit is the entry's partner
      auto modules = addLayers(event, 2, 3);
      modules[4] = addModule(event, layerRadius(4), 0.f, 0.f, 0.3f);
      const Row twin = event.ot[modules[4].inner.row];
      const Ref other = addOT(event, twin.x, twin.y, twin.z + 0.147f);
      const uint32_t pixel = addPixelTrack(event, {{3.f}, {7.f}, {11.f}, {0.f, int(other.row)}}, 5);
      Candidate& candidate = event.addCandidate(
          "pT3, the inner hit of a degenerate outermost pair at the transverse position of an OT hit of a pLS slot",
          LSTObjType::pT3,
          0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 4; ++slot)
        setModule(candidate, slot, modules[slot]);
      const auto pixels = pixelHitsOf(event, pixel);
      expect({tc::Preparation::kFit,
              6,
              join(pick(pixels, {0, 1, 2}), innerOf(modules, 2, 4)),
              otHit(modules[4].inner),
              {},
              {pixels[3], modules[4].outer}},
             join(none3, outerOf(modules, 2, 4)));
      cases.slots[cases.expectations.size() - 1] = {{modules[4].inner, 1}};
    }
    {
      // The outer hit of an outermost module of equal strips at the transverse position of the inner hit of a module
      // other than the outermost one, which has a partner (an unphysical layout, the outer hit 60 cm from the origin
      // in z): the entry keeps its partner and the inner hit of the outermost module, its would-be partner, is a node.
      auto modules = addLayers(event, 2, 4);
      const Row twin = event.ot[modules[2].inner.row];
      const Ref inner = addOT(event, layerRadius(5), 1.f, 0.5f * layerRadius(5));
      const Ref outer = addOT(event, twin.x, twin.y, 60.f);
      event.ot[outer.row].varY = event.ot[inner.row].varY;
      tcSeedStateTest::setOTCovariance(event, event.ot[outer.row]);
      modules[5] = {inner, outer};
      const uint32_t pixel = addStandardPixelTrack(event);
      Candidate& candidate = event.addCandidate(
          "pT3, the outer hit of an outermost 2S module at the transverse position of a node with a partner",
          LSTObjType::pT3,
          0);
      event.setPixelSlots(candidate, pixel);
      for (int slot = 2; slot <= 5; ++slot)
        setModule(candidate, slot, modules[slot]);
      expect({tc::Preparation::kFit,
              8,
              join(pixelHitsOf(event, pixel), innerOf(modules, 2, 5)),
              otHit(modules[5].inner),
              {},
              {modules[5].outer}},
             join(none4, outerOf(modules, 2, 4), none1));
      cases.slots[cases.expectations.size() - 1] = {{modules[5].inner, 5}, {modules[2].inner, 2}};
    }
    return cases;
  }

  // ---------------------------------------------------------------------------------------------------------------
  // Random candidates: OT modules at increasing random radii, some degenerate, some sharing a hit with the pixel track
  // or listing one hit twice; pixel tracks of 3 to 12 hits, some with an OT hit in a slot.

  Event buildRandom(int nCandidates, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(0.f, 1.f);
    Event event;
    for (int c = 0; c < nCandidates; ++c) {
      const float pick = uniform(rng);
      const LSTObjType type = pick < 0.3f    ? LSTObjType::T5
                              : pick < 0.5f  ? LSTObjType::T4
                              : pick < 0.75f ? LSTObjType::pT3
                              : pick < 0.95f ? LSTObjType::pT5
                                             : LSTObjType::pLS;
      const int nLayers = type == LSTObjType::T4 ? 4 : type == LSTObjType::pT3 ? 3 : 5 + int(3 * uniform(rng));
      std::vector<int> slots;
      for (int slot = 2; slot < int(kLayers); ++slot)
        slots.push_back(slot);
      std::shuffle(slots.begin(), slots.end(), rng);
      slots.resize(std::min<std::size_t>(nLayers, slots.size()));
      std::sort(slots.begin(), slots.end());
      std::vector<Module> modules(kLayers);
      float r = 20.f;
      for (int slot : slots) {
        r += 3.f + 12.f * uniform(rng);
        const float kind = uniform(rng);
        if (kind < 0.15f)
          modules[slot] = addModule(event, r, 0.f, 0.f, 0.2f);  // degenerate
        else if (kind < 0.25f)
          modules[slot] = addModule(event, r, 0.f, 2e-4f * uniform(rng), 0.2f);  // around the tolerance
        else
          modules[slot] = addModule(event, r, 0.005f + 0.5f * uniform(rng), 0.01f * uniform(rng));
      }
      const bool pixelSlots = type == LSTObjType::pT3 || type == LSTObjType::pT5 || type == LSTObjType::pLS;
      uint32_t pixel = 0;
      if (pixelSlots) {
        const uint32_t nHits = 3 + int(10 * uniform(rng));
        std::vector<SlotHit> slotHits = {{3.f}, {7.f}, {11.f}, {16.f}};
        slotHits.resize(std::min(nHits, 4u));
        if (nHits > 3 && uniform(rng) < 0.4f && !slots.empty())
          slotHits[3] = {0.f, int(modules[slots[0]].inner.row)};
        pixel = addPixelTrack(event, slotHits, nHits);
      }
      Candidate& candidate =
          event.addCandidate("random " + std::to_string(c), type, pixelSlots ? 0u : uint32_t(uniform(rng) * 10));
      if (pixelSlots)
        event.setPixelSlots(candidate, pixel);
      for (int slot : slots) {
        setModule(candidate, slot, modules[slot], uniform(rng) < 0.5f);
        if (uniform(rng) < 0.05f)
          candidate.slots[slot][1] = candidate.slots[slot][0];
      }
    }
    return event;
  }

}  // namespace

int main() {
  auto const& devices = cms::alpakatools::devices<Platform>();
  if (devices.empty()) {
    std::cerr << "No devices available for the " EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE) " backend, "
      "the test will be skipped.\n";
    exit(EXIT_FAILURE);
  }

  const Cases cases = buildCases();
  const Cases oneHitCases = buildOneHitCases();
  const Cases combineCases = buildCombineCases();
  const tcSeedStateTest::Event randomEvent = buildRandom(400, 1234);
  bool failed = false;
  for (auto const& device : devices) {
    Queue queue(device);
    std::cout << EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE) " " << alpaka::getName(device) << "\n";
    Checks checks;
    const std::vector<Output> outputs = run(queue, cases.event, true);
    for (std::size_t i = 0; i < outputs.size(); ++i) {
      checkProperties(checks, cases.event, cases.event.candidates[i], outputs[i]);
      checkExpectation(checks, cases.event, cases.event.candidates[i], outputs[i], cases.expectations[i]);
      if (auto const slots = cases.slots.find(i); slots != cases.slots.end())
        checkSlots(checks, cases.event, cases.event.candidates[i], outputs[i], slots->second);
    }
    std::cout << "  " << outputs.size() << " hand-built candidates: " << checks.count - checks.failures << " of "
              << checks.count << " checks passed\n";
    // only the inner hit of each OT module but the outermost: the expectations; with both hits: the properties, and
    // the fit sizes of the two settings
    Checks oneHitChecks;
    const std::vector<Output> oneHitOutputs = run(queue, oneHitCases.event, false);
    const std::vector<Output> bothHitsOutputs = run(queue, oneHitCases.event, true);
    for (std::size_t i = 0; i < oneHitOutputs.size(); ++i) {
      Candidate const& candidate = oneHitCases.event.candidates[i];
      checkProperties(oneHitChecks, oneHitCases.event, candidate, oneHitOutputs[i]);
      checkExpectation(oneHitChecks, oneHitCases.event, candidate, oneHitOutputs[i], oneHitCases.expectations[i]);
      if (auto const slots = oneHitCases.slots.find(i); slots != oneHitCases.slots.end())
        checkSlots(oneHitChecks, oneHitCases.event, candidate, oneHitOutputs[i], slots->second);
      checkOneHitPerModule(oneHitChecks, oneHitCases.event, candidate, oneHitOutputs[i]);
      checkProperties(oneHitChecks, oneHitCases.event, candidate, bothHitsOutputs[i]);
      std::cout << "    " << candidate.label << ": fit size " << bothHitsOutputs[i].selection.nFit
                << " with both hits of every OT module, " << oneHitOutputs[i].selection.nFit
                << " with one hit per OT module but the outermost\n";
    }
    std::cout << "  " << oneHitOutputs.size() << " hand-built candidates, one hit per OT module but the outermost: "
              << oneHitChecks.count - oneHitChecks.failures << " of " << oneHitChecks.count << " checks passed\n";
    // one node per OT module with its partner, with the strip-rule records: the expectations and the partners
    Checks combineChecks;
    const std::vector<Output> combineOutputs = run(queue, combineCases.event, true, true, true);
    const std::vector<Output> combineBothHits = run(queue, combineCases.event, true);
    for (std::size_t i = 0; i < combineOutputs.size(); ++i) {
      Candidate const& candidate = combineCases.event.candidates[i];
      checkProperties(combineChecks, combineCases.event, candidate, combineOutputs[i]);
      checkExpectation(combineChecks, combineCases.event, candidate, combineOutputs[i], combineCases.expectations[i]);
      if (auto const slots = combineCases.slots.find(i); slots != combineCases.slots.end())
        checkSlots(combineChecks, combineCases.event, candidate, combineOutputs[i], slots->second);
      checkOneHitPerModule(combineChecks, combineCases.event, candidate, combineOutputs[i]);
      checkPartners(combineChecks, combineCases.event, candidate, combineOutputs[i]);
      checkRecords(combineChecks, combineCases.event, candidate, combineOutputs[i], true);
      checkExpectedPartners(combineChecks, combineCases.event, candidate, combineOutputs[i], combineCases.partners[i]);
      std::cout << "    " << candidate.label << ": fit size " << combineBothHits[i].selection.nFit
                << " with both hits of every OT module, " << combineOutputs[i].selection.nFit
                << " with one node per OT module and its partner\n";
    }
    std::cout << "  " << combineOutputs.size() << " hand-built candidates, one node per OT module and its partner: "
              << combineChecks.count - combineChecks.failures << " of " << combineChecks.count << " checks passed\n";
    // the random candidates with one node per OT module and its partner: the properties, the partners and the records,
    // the state on the hit of the fit with both hits; and the records without the partners, which leave the selection
    // as it is
    {
      Checks randomChecks;
      const std::vector<Output> combined = run(queue, randomEvent, true, true, true);
      const std::vector<Output> bothHits = run(queue, randomEvent, true);
      const std::vector<Output> bothHitsWithRecords = run(queue, randomEvent, true, false, true);
      int counts[16] = {}, nPartners = 0;
      for (std::size_t i = 0; i < combined.size(); ++i) {
        Candidate const& candidate = randomEvent.candidates[i];
        checkProperties(randomChecks, randomEvent, candidate, combined[i]);
        checkOneHitPerModule(randomChecks, randomEvent, candidate, combined[i]);
        checkPartners(randomChecks, randomEvent, candidate, combined[i]);
        checkRecords(randomChecks, randomEvent, candidate, combined[i], true);
        if (combined[i].selection.nFit > 0 && bothHits[i].selection.nFit > 0)
          randomChecks.require(combined[i].state.stateHit == bothHits[i].state.stateHit,
                               "the state hit of the fit with both hits of every OT module",
                               candidate.label);
        const tc::Selection& a = bothHitsWithRecords[i].selection;
        const tc::Selection& b = bothHits[i].selection;
        randomChecks.require(a.nFit == b.nFit && std::equal(a.hits, a.hits + a.nFit, b.hits),
                             "the records leave the selection as it is",
                             candidate.label);
        checkRecords(randomChecks, randomEvent, candidate, bothHitsWithRecords[i], false);
        ++counts[std::min(combined[i].selection.nFit, 15u)];
        for (uint32_t k = 0; k < combined[i].selection.nFit; ++k)
          nPartners += combined[i].selection.partner[k] != tc::kNoPartner ? 1 : 0;
      }
      std::cout << "  " << combined.size() << " random candidates, one node per OT module and its partner: "
                << randomChecks.count - randomChecks.failures << " of " << randomChecks.count << " checks passed; "
                << nPartners << " partners; fit sizes:";
      for (int n = 0; n < 16; ++n)
        if (counts[n] > 0)
          std::cout << " " << n << ":" << counts[n];
      std::cout << "\n";
      failed = failed || randomChecks.failures > 0 || combineChecks.failures > 0;
    }
    for (bool fitBothHitsOfOTModules : {true, false}) {
      Checks randomChecks;
      const std::vector<Output> randomOutputs = run(queue, randomEvent, fitBothHitsOfOTModules);
      const std::vector<Output> referenceOutputs =
          fitBothHitsOfOTModules ? randomOutputs : run(queue, randomEvent, true);
      int counts[16] = {};
      for (std::size_t i = 0; i < randomOutputs.size(); ++i) {
        Candidate const& candidate = randomEvent.candidates[i];
        checkProperties(randomChecks, randomEvent, candidate, randomOutputs[i]);
        if (!fitBothHitsOfOTModules) {
          checkOneHitPerModule(randomChecks, randomEvent, candidate, randomOutputs[i]);
          // the outermost OT module is treated as with both hits: a fitted state sits on the same hit
          if (randomOutputs[i].selection.nFit > 0 && referenceOutputs[i].selection.nFit > 0)
            randomChecks.require(randomOutputs[i].state.stateHit == referenceOutputs[i].state.stateHit,
                                 "the state hit of the fit with both hits of every OT module",
                                 candidate.label);
        }
        ++counts[std::min(randomOutputs[i].selection.nFit, 15u)];
      }
      std::cout << "  " << randomOutputs.size() << " random candidates, "
                << (fitBothHitsOfOTModules ? "both hits of every OT module" : "one hit per OT module but the outermost")
                << ": " << randomChecks.count - randomChecks.failures << " of " << randomChecks.count
                << " checks passed; fit sizes:";
      for (int n = 0; n < 16; ++n)
        if (counts[n] > 0)
          std::cout << " " << n << ":" << counts[n];
      std::cout << "\n";
      failed = failed || randomChecks.failures > 0;
    }
    failed = failed || checks.failures > 0 || oneHitChecks.failures > 0;
  }
  std::cout << (failed ? "FAILED" : "passed") << "\n";
  return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
