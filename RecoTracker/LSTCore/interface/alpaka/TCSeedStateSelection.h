#ifndef RecoTracker_LSTCore_interface_alpaka_TCSeedStateSelection_h
#define RecoTracker_LSTCore_interface_alpaka_TCSeedStateSelection_h

// The per-candidate work of the seed-state fit of the track candidates: which hits are fitted, in which order, and
// on which hit the state sits. Compiled only in CMSSW, as the fit (TCSeedStateFit.h).
#ifndef LST_STANDALONE

#include <Eigen/Core>  // before the SoA headers with Eigen columns

#include <cstdint>
#include <limits>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/LSTCore/interface/Common.h"
#include "RecoTracker/LSTCore/interface/LSTInputSoA.h"
#include "RecoTracker/LSTCore/interface/OTHitCovariance.h"
#include "RecoTracker/LSTCore/interface/PixelSegmentParameters.h"
#include "RecoTracker/LSTCore/interface/SeedStateFitTypes.h"
#include "RecoTracker/LSTCore/interface/SeedStateSoA.h"
#include "RecoTracker/LSTCore/interface/TrackCandidatesSoA.h"
#include "RecoTracker/LSTCore/interface/alpaka/SeedStateFit.h"
#include "RecoTracker/LSTCore/interface/alpaka/TCSeedStateFit.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst::tcSeedState {

  // Two hits of one layer slot whose transverse positions are closer than this are degenerate for the circle fit.
  // It happens to the two sensors of a 2S endcap module crossed by a straight enough track;
  // the line fit is not affected, the two hits still being apart in z.
  // The outer hit of such a pair is not fitted. The value, squared in cm^2, sits between the coincidences
  // left by the float rounding of the global transforms of the two sensors (below 1e-5 cm) and the genuine
  // separations of the two sensors (from a few 1e-3 cm).
  constexpr float kMaxDegenerateSeparation2 = 1e-4f * 1e-4f;

  // stands for "not an OT hit" in the search of duplicate OT hits
  constexpr uint32_t kNoOTHit = std::numeric_limits<uint32_t>::max();

  // stands for "no partner" in the partners of the hits (collectHits with combineSensors)
  constexpr uint32_t kNoPartner = std::numeric_limits<uint32_t>::max();

  // the most hits a track candidate can have: two per layer slot
  constexpr uint32_t kMaxCandidateHits = ::lst::Params_TC::kHits;

  // The pixel hits of pT3 and pT5 are fitted with their OT hits; a T5 or a T4 has none,
  // and a pLS is not fitted here (its seed state is the one of its pixel track).
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE constexpr bool usesPixelSlots(::lst::LSTObjType type) {
    return type == ::lst::LSTObjType::pT3 || type == ::lst::LSTObjType::pT5;
  }

  // The pixelSeedIndex of a row: the candidate's for the types with a pixel seed (pT3, pT5, pLS), none otherwise.
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE constexpr uint32_t rowPixelSeedIndex(::lst::LSTObjType type,
                                                                           uint32_t candidatePixelSeedIndex) {
    return usesPixelSlots(type) || type == ::lst::LSTObjType::pLS ? candidatePixelSeedIndex : ::lst::kInvalidU32Idx;
  }

  // The hits of the LST input as the fit reads them.
  // - A hit index h < nHitsOT is an OT row of `hits`, with its position there. Its global covariance is computed from
  //   row h of the OT rechits and the local variances and frame of its module (otHits), as the device LST input
  //   computes it for the fits of the pixel tracks: the LST input does not store it, since the fit needs it for few of
  //   the OT rows.
  // - A hit index h >= nHitsOT is a pLS hit slot: its row of `hits` holds pLS kinematics
  //   (see RecoTracker/LST/plugins/alpaka/LSTInputDeviceKernels.dev.cc, FillPixelSegmentsKernel),
  //   so its position and covariance are read from hitsIT[h - nHitsOT], the values that entered
  //   the fit of the pixel track; its detid tells a pixel hit from an OT hit of the pixel track.
  struct InputHits {
    ::lst::HitsBaseConst hits;
    ::lst::HitsITConst hitsIT;
    ::lst::PixelSeedsConst pixelSeeds;
    uint32_t nHitsOT;
    ::lst::OTHitCovarianceInputs otHits;

    ALPAKA_FN_ACC bool isPixel(uint32_t h) const { return h >= nHitsOT && hits.detid()[h] == ::lst::kPixelModuleId; }

    // The LSTOTHits index of an OT hit, kNoOTHit for a pixel hit. The OT rows of `hits` are the OT rechits in the
    // order of LSTOTHits, so an OT row is its own index; an OT hit of a pLS slot refers to its OT rechit row by
    // hitsIT.idxs.
    ALPAKA_FN_ACC uint32_t otIndex(uint32_t h) const {
      if (h < nHitsOT)
        return h;
      return isPixel(h) ? kNoOTHit : hitsIT.idxs()[h - nHitsOT];
    }

    ALPAKA_FN_ACC void position(uint32_t h, float& x, float& y, float& z) const {
      if (h < nHitsOT) {
        x = hits.xs()[h];
        y = hits.ys()[h];
        z = hits.zs()[h];
      } else {
        x = hitsIT.xs()[h - nHitsOT];
        y = hitsIT.ys()[h - nHitsOT];
        z = hitsIT.zs()[h - nHitsOT];
      }
    }

    // the row of the OT module table of the module of OT hit h (an OT row or an OT hit of a pLS slot)
    ALPAKA_FN_ACC auto otModule(uint32_t h) const {
      return otHits.otModules[otHits.otRecHits.moduleIndex()[otIndex(h)]];
    }

    // the local variance along the strip, the coarse coordinate, of OT hit h, as its covariance takes it
    ALPAKA_FN_ACC float coarseVariance(uint32_t h) const { return otModule(h).yerrLocal(); }

    ALPAKA_FN_ACC ::lst::FitHit fitHit(uint32_t h) const {
      ::lst::FitHit hit;
      position(h, hit.x, hit.y, hit.z);
      if (h < nHitsOT) {
        otHits.covariance(h, hit.cov);
      } else {
        auto const& cov = hitsIT.cov()[h - nHitsOT];
        for (int k = 0; k < 6; ++k)
          hit.cov[k] = cov[k];
      }
      return hit;
    }

    // The encoded hit a state on hit h sits on:
    // - an OT hit by its LSTOTHits index;
    // - a pixel hit by its position k in its pixel track,
    //   from its slot in its pLS and the hit count of the pixel track,
    //   as the LST input fills the slots.
    ALPAKA_FN_ACC uint32_t stateHit(uint32_t h) const {
      if (!isPixel(h))
        return ::lst::encodeStateHitOT(otIndex(h));
      // the pLS whose slots hold h: the last one whose first slot is not above h (firstHit increases with the pLS)
      uint32_t low = 0, high = pixelSeeds.metadata().size();
      while (high - low > 1) {
        const uint32_t middle = (low + high) / 2;
        if (pixelSeeds.firstHit()[middle] <= h)
          low = middle;
        else
          high = middle;
      }
      const uint32_t nHits = pixelSeeds.nHits()[low];
      const uint32_t nSlots = nHits < ::lst::kMaxPLSHitsInHitsSoA ? nHits : ::lst::kMaxPLSHitsInHitsSoA;
      return ::lst::encodeStateHitPixel(::lst::pixelSegmentHitOfSlot(h - pixelSeeds.firstHit()[low], nSlots, nHits));
    }
  };

  // The hits of a track candidate kept by collectHits, with their transverse position
  // and squared 3D distance from the origin.
  struct Collected {
    uint32_t n;
    uint32_t hits[kMaxCandidateHits];
    float x[kMaxCandidateHits], y[kMaxCandidateHits], d2[kMaxCandidateHits];
    // the hit on the other sensor of the hit's module, which is not a node of its own (combineSensors), or kNoPartner
    uint32_t partner[kMaxCandidateHits];
  };

  // The hits of the fit of a track candidate.
  struct Selection {
    uint32_t nCollected;         // hits kept by collectHits
    uint32_t nFit;               // hits of the fit, 0 if too few
    uint32_t hits[kMaxFitHits];  // their indices, inside out; the last one is the hit the state sits on
    // with combineSensors (selectPartners): the partner of each hit of the fit, or kNoPartner
    uint32_t partner[kMaxFitHits];
  };

  // The hits of a track candidate, slot by slot (for a pT3 or a pT5 the two pLS slots first, then the OT slots):
  // - an OT hit already collected is skipped, so that the first copy wins: a pixel track's OT hit can be an OT hit of
  //   the candidate's outer object too, and LSTOutputConverter skips such a shared hit when it builds the seed's hits.
  // - of the two hits of a slot, the one closer to the origin in 3D comes first, and the other one is dropped if the
  //   pair is degenerate (kMaxDegenerateSeparation2), so that the inner hit of a degenerate outermost pair is the last
  //   hit; when one hit of a slot is skipped as a copy, the other one is tested against that copy the same way;
  // - a slot always holds two hit indices; an empty second index is read as the first one;
  // - without fitBothHitsOfOTModules, an OT layer slot other than the outermost one of the candidate keeps only the hit
  //   closer to the origin in 3D, the lower sensor of its double-sided module (the macro-pixel hit of a PS module, the
  //   inner strip of a 2S module), the two sensors of a module being only a few mm apart. The outermost OT slot keeps
  //   both hits, so that the state sits on the same last hit as with both hits of every module. A pLS slot keeps its
  //   hits (its OT hits are those of the pixel track, not the two sensors of a module).
  //   The other hit is dropped before the duplicate and degenerate rules, unless it is already collected as an OT hit
  //   of a pLS slot: then the slot is taken as it is, the copy standing for that hit.
  // - with combineSensors (the partner measurements of the strip rules), each double-sided OT module is one node: an OT
  //   layer slot other than the outermost one keeps its inner hit as without fitBothHitsOfOTModules, and the other hit
  //   becomes that hit's partner instead of being dropped (no partner when the slot is taken as it is, or when its
  //   inner hit is a copy already collected). In the outermost OT slot, when its two hits are kept, the outer one (the
  //   hit the state sits on) is the node and the inner one its partner if the outer hit is no coarser along its strip
  //   than the inner one (a 2S module, whose two strips are equally long); otherwise (a PS module, whose outer hit is
  //   on the strip sensor and inner one on the macro-pixel sensor, which measures the coarse coordinate far better)
  //   both stay nodes, the partner carrying only the precise coordinate. When the pair is degenerate, the dropped
  //   outer hit becomes the partner of the inner one. Every other hit has no partner (kNoPartner).
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void collectHits(InputHits const& input,
                                                  ::lst::Params_TC::ArrayUxHits const& slots,
                                                  bool pixelSlots,
                                                  bool fitBothHitsOfOTModules,
                                                  Collected& collected,
                                                  bool combineSensors = false) {
    uint32_t seenOT[kMaxCandidateHits], seenAt[kMaxCandidateHits];
    uint32_t nSeen = 0;
    uint32_t n = 0;
    auto entryOf = [&](uint32_t otHit) -> int {
      if (otHit == kNoOTHit)
        return -1;
      for (uint32_t i = 0; i < nSeen; ++i)
        if (seenOT[i] == otHit)
          return static_cast<int>(seenAt[i]);
      return -1;
    };
    auto set = [&](uint32_t entry, uint32_t h, uint32_t otHit, float x, float y, float z) {
      collected.hits[entry] = h;
      collected.x[entry] = x;
      collected.y[entry] = y;
      collected.d2[entry] = x * x + y * y + z * z;
      if (otHit != kNoOTHit) {
        seenOT[nSeen] = otHit;
        seenAt[nSeen] = entry;
        ++nSeen;
      }
    };
    // the partner of the hits the slot pushes
    uint32_t slotPartner = kNoPartner;
    auto push = [&](uint32_t h, uint32_t otHit, float x, float y, float z) {
      collected.partner[n] = slotPartner;
      set(n++, h, otHit, x, y, z);
    };
    // one node per double-sided OT module, but in the outermost one
    const bool oneHitPerModule = !fitBothHitsOfOTModules || combineSensors;
    // the outermost filled OT layer slot, which keeps both its hits; only needed with oneHitPerModule
    int outermostOTSlot = ::lst::Params_TC::kLayers;
    if (oneHitPerModule) {
      for (int slot = ::lst::Params_TC::kLayers - 1; slot >= ::lst::Params_TC::kPixelLayerSlots; --slot) {
        if (slots[slot][0] != ::lst::kTCEmptyHitIdx) {
          outermostOTSlot = slot;
          break;
        }
      }
    }
    for (int slot = pixelSlots ? 0 : ::lst::Params_TC::kPixelLayerSlots; slot < ::lst::Params_TC::kLayers; ++slot) {
      uint32_t h0 = slots[slot][0];
      if (h0 == ::lst::kTCEmptyHitIdx)
        continue;
      uint32_t h1 = slots[slot][1] == ::lst::kTCEmptyHitIdx ? h0 : slots[slot][1];
      slotPartner = kNoPartner;
      if (oneHitPerModule && slot >= ::lst::Params_TC::kPixelLayerSlots && slot < outermostOTSlot) {
        // only the inner hit of the module, by the order the pair takes below
        float xa, ya, za, xb, yb, zb;
        input.position(h0, xa, ya, za);
        input.position(h1, xb, yb, zb);
        const bool innerIs1 = xa * xa + ya * ya + za * za > xb * xb + yb * yb + zb * zb;
        const uint32_t inner = innerIs1 ? h1 : h0, outer = innerIs1 ? h0 : h1;
        if (entryOf(input.otIndex(outer)) < 0) {
          if (combineSensors && outer != inner)
            slotPartner = outer;
          h0 = h1 = inner;
        }
      }
      const uint32_t ot0 = input.otIndex(h0), ot1 = input.otIndex(h1);
      const int copy0 = entryOf(ot0), copy1 = entryOf(ot1);
      const bool duplicate0 = copy0 >= 0;
      const bool duplicate1 = copy1 >= 0 || (!duplicate0 && (h0 == h1 || (ot0 != kNoOTHit && ot0 == ot1)));
      if (duplicate0 && duplicate1)
        continue;
      float x0, y0, z0, x1, y1, z1;
      input.position(h0, x0, y0, z0);
      input.position(h1, x1, y1, z1);
      if (duplicate0 || duplicate1) {
        // One hit of the slot is already collected, or is the other one listed twice.
        const bool keep1 = duplicate0;
        const uint32_t h = keep1 ? h1 : h0, ot = keep1 ? ot1 : ot0;
        const float x = keep1 ? x1 : x0, y = keep1 ? y1 : y0, z = keep1 ? z1 : z0;
        const int copy = keep1 ? copy0 : copy1;
        if (copy >= 0) {
          const float dx = x - collected.x[copy], dy = y - collected.y[copy];
          if (dx * dx + dy * dy < kMaxDegenerateSeparation2) {
            if (x * x + y * y + z * z < collected.d2[copy])
              set(static_cast<uint32_t>(copy), h, ot, x, y, z);
            continue;
          }
        }
        push(h, ot, x, y, z);
        continue;
      }
      const bool swap = x0 * x0 + y0 * y0 + z0 * z0 > x1 * x1 + y1 * y1 + z1 * z1;
      if (swap)
        push(h1, ot1, x1, y1, z1);
      else
        push(h0, ot0, x0, y0, z0);
      const float dx = x1 - x0, dy = y1 - y0;
      const bool combineOutermost = combineSensors && slot == outermostOTSlot;
      if (dx * dx + dy * dy < kMaxDegenerateSeparation2) {
        if (combineOutermost)
          collected.partner[n - 1] = swap ? h0 : h1;
        continue;
      }
      if (combineOutermost && input.coarseVariance(swap ? h0 : h1) <= input.coarseVariance(swap ? h1 : h0)) {
        // the inner hit just pushed becomes the partner of the outer one
        if (nSeen > 0 && seenAt[nSeen - 1] == n - 1)
          --nSeen;
        --n;
        slotPartner = swap ? h1 : h0;
      }
      if (swap)
        push(h0, ot0, x0, y0, z0);
      else
        push(h1, ot1, x1, y1, z1);
    }
    collected.n = n;
  }

  // the collected hits ordered by 3D distance from the origin, inside out (a stable insertion sort)
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void sortInsideOut(Collected& collected) {
    for (uint32_t i = 1; i < collected.n; ++i) {
      const uint32_t h = collected.hits[i];
      const float x = collected.x[i], y = collected.y[i], d2 = collected.d2[i];
      const uint32_t partner = collected.partner[i];
      uint32_t j = i;
      while (j > 0 && collected.d2[j - 1] > d2) {
        collected.hits[j] = collected.hits[j - 1];
        collected.x[j] = collected.x[j - 1];
        collected.y[j] = collected.y[j - 1];
        collected.d2[j] = collected.d2[j - 1];
        collected.partner[j] = collected.partner[j - 1];
        --j;
      }
      collected.hits[j] = h;
      collected.x[j] = x;
      collected.y[j] = y;
      collected.d2[j] = d2;
      collected.partner[j] = partner;
    }
  }

  // m of the nSrc hits of src, in their order: every pixel hit, and the OT hits by a uniform stride rounded to the
  // nearest hit with the outermost OT hit forced, for its lever arm Requires nSrc >= m and at most m pixel hits.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void strideKeepingPixels(
      InputHits const& input, uint32_t const* src, uint32_t nSrc, uint32_t m, uint32_t* dst) {
    int nPixel = 0;
    for (uint32_t i = 0; i < nSrc; ++i)
      nPixel += input.isPixel(src[i]) ? 1 : 0;
    const int nOT = static_cast<int>(nSrc) - nPixel;
    const int nWantOT = static_cast<int>(m) - nPixel;
    float increment = nWantOT > 0 ? static_cast<float>(nOT) / static_cast<float>(nWantOT) : 0.f;
    if (increment < 1.f)
      increment = 1.f;
    // the position among the OT hits of the next OT hit to keep; the last one kept is the outermost
    int nextOT = nWantOT > 0 ? (nWantOT == 1 ? nOT - 1 : 0) : -1;
    int nOut = 0, iOT = 0, kOT = 0;
    for (uint32_t i = 0; i < nSrc && nOut < static_cast<int>(m); ++i) {
      if (input.isPixel(src[i])) {
        dst[nOut++] = src[i];
        continue;
      }
      // also keep every remaining OT hit once only as many are left as are still wanted
      if (iOT == nextOT || nOT - iOT <= nWantOT - kOT) {
        dst[nOut++] = src[i];
        ++kOT;
        if (kOT >= nWantOT)
          nextOT = -1;
        else if (kOT == nWantOT - 1)
          nextOT = nOT - 1;
        else
          nextOT = static_cast<int>(static_cast<float>(kOT) * increment + 0.5f);
      }
      ++iOT;
    }
  }

  // The hits of the fit among the collected hits, ordered inside out (fitSize):
  // - as many as the fit size: all of them;
  // - one more: the hit at the smallest transverse separation from the previous hit is dropped, as the hit that adds
  //   the least to the circle fit; never a pixel hit, and never the outermost hit, on which the state must sit (a seed
  //   puts its state on its last hit); without such a hit, the stride below;
  // - more: the fit size by strideKeepingPixels.
  // With the cap maxFitHits (isFitHitsCap), the fit size is that of fitSize(n, maxFitHits): above the cap, the same
  // rules with maxFitHits as the largest fit size.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void chooseFitHits(InputHits const& input,
                                                    Collected const& collected,
                                                    Selection& selection,
                                                    uint32_t maxFitHits = kMaxFitHits) {
    const uint32_t n = collected.n;
    const uint32_t nFit = fitSize(n, maxFitHits);
    selection.nCollected = n;
    selection.nFit = nFit;
    if (nFit == 0)
      return;
    if (n == nFit) {
      for (uint32_t i = 0; i < n; ++i)
        selection.hits[i] = collected.hits[i];
      return;
    }
    if (n == nFit + 1) {
      int drop = -1;
      float smallest = std::numeric_limits<float>::max();
      // i = n - 1 is not a candidate: the outermost hit stays the last node
      for (uint32_t i = 1; i + 1 < n; ++i) {
        if (input.isPixel(collected.hits[i]))
          continue;
        const float dx = collected.x[i] - collected.x[i - 1], dy = collected.y[i] - collected.y[i - 1];
        const float separation2 = dx * dx + dy * dy;
        if (separation2 < smallest) {
          smallest = separation2;
          drop = static_cast<int>(i);
        }
      }
      if (drop >= 0) {
        for (uint32_t i = 0; i < nFit; ++i)
          selection.hits[i] = collected.hits[i < static_cast<uint32_t>(drop) ? i : i + 1];
        return;
      }
    }
    strideKeepingPixels(input, collected.hits, n, nFit, selection.hits);
  }

  // The partner of each hit of the fit (combineSensors): the partner of its collected entry, so that a node that
  // chooseFitHits drops takes its partner with it.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void selectPartners(Collected const& collected, Selection& selection) {
    for (uint32_t i = 0; i < selection.nFit; ++i) {
      selection.partner[i] = kNoPartner;
      for (uint32_t k = 0; k < collected.n; ++k) {
        if (collected.hits[k] == selection.hits[i]) {
          selection.partner[i] = collected.partner[k];
          break;
        }
      }
    }
  }

  // The strip-rule records of the hits of the fit (StripRuleRecords): for an OT hit the local x (precise) and y
  // (coarse) axes of its module in global coordinates, rows x and y of the module frame's rotation, and the module's
  // local variances, the values its covariance is made of (OTHitCovarianceInputs::covariance); zeros for a pixel hit.
  // With withPartners, the partner of each hit (Selection::partner) with its position and the local x variance of its
  // module; zeros otherwise. The moved flags are cleared.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void fillStripRuleRecords(InputHits const& input,
                                                           Selection const& selection,
                                                           bool withPartners,
                                                           StripRuleRecords& records) {
    for (uint32_t i = 0; i < selection.nFit; ++i) {
      float* sensor = records.sensor[i];
      float* partner = records.partner[i];
      for (int k = 0; k < ::lst::kStripSensorValues; ++k)
        sensor[k] = 0.f;
      for (int k = 0; k < ::lst::kStripPartnerValues; ++k)
        partner[k] = 0.f;
      records.moved[i] = 0.f;
      const uint32_t h = selection.hits[i];
      if (input.isPixel(h))
        continue;
      auto const module = input.otModule(h);
      const SOAFrame<float> frame = module.frame();
      auto const& r = frame.rotation();
      sensor[0] = r.xx();
      sensor[1] = r.xy();
      sensor[2] = r.xz();
      sensor[3] = r.yx();
      sensor[4] = r.yy();
      sensor[5] = r.yz();
      sensor[6] = module.xerrLocal();
      sensor[7] = module.yerrLocal();
      const uint32_t p = withPartners ? selection.partner[i] : kNoPartner;
      if (p == kNoPartner)
        continue;
      input.position(p, partner[0], partner[1], partner[2]);
      partner[3] = input.otModule(p).xerrLocal();
    }
  }

  // What prepareCandidate decided for a track candidate.
  enum class Preparation : uint8_t { kFit, kPLS, kTooFewHits };

  // The work of the prepare kernel for one track candidate; fitBothHitsOfOTModules and combineSensors as in
  // collectHits. records: if not null, the strip-rule records of the hits of the fit (fillStripRuleRecords), with the
  // partners of combineSensors. maxFitHits: the cap of the fit size (chooseFitHits).
  ALPAKA_FN_ACC ALPAKA_FN_INLINE Preparation prepareCandidate(InputHits const& input,
                                                              ::lst::Params_TC::ArrayUxHits const& slots,
                                                              ::lst::LSTObjType type,
                                                              bool fitBothHitsOfOTModules,
                                                              Collected& collected,
                                                              Selection& selection,
                                                              FitInput& fitInput,
                                                              ::lst::FittedState& state,
                                                              bool combineSensors = false,
                                                              StripRuleRecords* records = nullptr,
                                                              uint32_t maxFitHits = kMaxFitHits) {
    collected.n = 0;
    selection.nCollected = 0;
    selection.nFit = 0;
    if (type == ::lst::LSTObjType::pLS) {
      setUnfit(state, ::lst::kInvalidU32Idx);
      return Preparation::kPLS;
    }
    collectHits(input, slots, usesPixelSlots(type), fitBothHitsOfOTModules, collected, combineSensors);
    sortInsideOut(collected);
    chooseFitHits(input, collected, selection, maxFitHits);
    if (selection.nFit == 0) {
      setUnfit(state, ::lst::kInvalidU32Idx);
      return Preparation::kTooFewHits;
    }
    for (uint32_t i = 0; i < selection.nFit; ++i)
      fitInput.hits[i] = input.fitHit(selection.hits[i]);
    if (combineSensors)
      selectPartners(collected, selection);
    if (records != nullptr)
      fillStripRuleRecords(input, selection, combineSensors, *records);
    setUnfit(state, input.stateHit(selection.hits[selection.nFit - 1]));
    return Preparation::kFit;
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst::tcSeedState

#endif  // LST_STANDALONE

#endif
