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

  // Two collected hits whose transverse positions are closer than this are degenerate for the circle fit, whose arc
  // length would not step between them; the line fit is not affected, the two hits still being apart in z. It happens
  // to the two sensors of a 2S endcap module crossed by a straight enough track, and to a pixel track's OT hit and
  // another rechit in the same macro-pixel column of a flat barrel PS module, which then have the same x-y and are a
  // macro-pixel length apart in z.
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

  // The two hits of a double-sided OT module whose coarse variances (along the strip) differ by more than this ratio
  // are taken for the macro-pixel and the strip hit of a PS module (preferMacroPixelHits in chooseFitHits): their
  // local y errors differ by a factor of about 17 (1.5 mm macro-pixels, 2.5 cm strips), while the two strip sensors of
  // a 2S module have equal ones.
  constexpr float kPSCoarseVarianceRatio = 4.f;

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
    // the layer slot the hit was collected from, so that the two hits of an OT module are known after the sort
    uint8_t slot[kMaxCandidateHits];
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
  //   hit; any hit is likewise tested against every hit already collected, of any slot (a pixel track's OT hit and
  //   another rechit in the same macro-pixel column of a flat barrel PS module have the same x-y): if degenerate, it
  //   is not appended, and the earlier entry keeps its slot and partner and holds the one of the two closer to the
  //   origin in 3D. The slot sets no partner on an entry that is not its own, but as stated for combineSensors below;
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
  //   outer hit becomes the partner of the inner one. When a node is not appended, being degenerate with an earlier
  //   entry, its would-be partner (the outer hit of a slot other than the outermost one, the dropped outer hit of a
  //   degenerate outermost pair, the inner hit of an outermost 2S module) becomes the partner of that entry if the
  //   entry has none and holds that node or another hit of its sensor (two rechits of one macro-pixel column), so that
  //   the would-be partner is the other sensor's hit for the entry too; otherwise the entry keeps its own and the
  //   would-be partner is dropped, but for the inner hit of an outermost 2S module, which is then a node. When the
  //   inner hit of an outermost pair that is not degenerate is not appended, the outer hit is a node without partner.
  //   Every other hit has no partner (kNoPartner).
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
    // the slot that pushes
    uint8_t pushingSlot = 0;
    // the entry of the last hit that push did not append
    uint32_t mergedEntry = 0;
    // Appends a hit, unless it is degenerate with a hit already collected from any slot: that entry then keeps its
    // place, slot and partner and holds the one of the two closer to the origin in 3D, and the OT index of the hit
    // points to it, so that a later copy of the hit is a duplicate. Returns whether the hit was appended.
    auto push = [&](uint32_t h, uint32_t otHit, float x, float y, float z) -> bool {
      for (uint32_t i = 0; i < n; ++i) {
        const float dx = x - collected.x[i], dy = y - collected.y[i];
        if (dx * dx + dy * dy < kMaxDegenerateSeparation2) {
          mergedEntry = i;
          if (x * x + y * y + z * z < collected.d2[i]) {
            set(i, h, otHit, x, y, z);
          } else if (otHit != kNoOTHit) {
            seenOT[nSeen] = otHit;
            seenAt[nSeen] = i;
            ++nSeen;
          }
          return false;
        }
      }
      collected.partner[n] = slotPartner;
      collected.slot[n] = pushingSlot;
      set(n++, h, otHit, x, y, z);
      return true;
    };
    // With combineSensors: partner p, the would-be partner of hit h that push did not append, for the entry h went to,
    // if the entry has none and holds h or another hit of the sensor of h (the OT module table has one entry per
    // sensor), so that p is the hit of the other sensor of the entry's module; returns whether it is taken.
    auto partnerMerged = [&](uint32_t h, uint32_t p) -> bool {
      if (collected.partner[mergedEntry] != kNoPartner)
        return false;
      const uint32_t e = collected.hits[mergedEntry];
      if (e != h) {
        const uint32_t otE = input.otIndex(e), otH = input.otIndex(h);
        if (otE == kNoOTHit || otH == kNoOTHit ||
            input.otHits.otRecHits.moduleIndex()[otE] != input.otHits.otRecHits.moduleIndex()[otH])
          return false;
      }
      collected.partner[mergedEntry] = p;
      return true;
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
      pushingSlot = static_cast<uint8_t>(slot);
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
        // the inner hit of a module not appended: its partner (combineSensors) goes to the entry it went to, if the
        // entry has none and is on its sensor
        if (!push(h, ot, x, y, z) && slotPartner != kNoPartner)
          partnerMerged(h, slotPartner);
        continue;
      }
      const bool swap = x0 * x0 + y0 * y0 + z0 * z0 > x1 * x1 + y1 * y1 + z1 * z1;
      // when the inner hit is not appended (degenerate with a hit of an earlier slot), entry n - 1 is not its own, and
      // the slot sets a partner on the entry the inner hit went to only by partnerMerged
      const bool innerPushed = swap ? push(h1, ot1, x1, y1, z1) : push(h0, ot0, x0, y0, z0);
      const float dx = x1 - x0, dy = y1 - y0;
      const bool combineOutermost = combineSensors && slot == outermostOTSlot;
      if (dx * dx + dy * dy < kMaxDegenerateSeparation2) {
        // the dropped outer hit becomes the partner of the inner one, or of the entry the inner one went to (if the
        // entry has none and is on the inner hit's sensor)
        if (combineOutermost) {
          if (innerPushed)
            collected.partner[n - 1] = swap ? h0 : h1;
          else
            partnerMerged(swap ? h1 : h0, swap ? h0 : h1);
        }
        continue;
      }
      if (combineOutermost && innerPushed &&
          input.coarseVariance(swap ? h0 : h1) <= input.coarseVariance(swap ? h1 : h0)) {
        // the inner hit just pushed becomes the partner of the outer one
        if (nSeen > 0 && seenAt[nSeen - 1] == n - 1)
          --nSeen;
        --n;
        slotPartner = swap ? h1 : h0;
      }
      const bool outerPushed = swap ? push(h0, ot0, x0, y0, z0) : push(h1, ot1, x1, y1, z1);
      if (!outerPushed && slotPartner != kNoPartner && !partnerMerged(swap ? h0 : h1, slotPartner)) {
        // the outer hit went to an entry that has a partner already or is on another sensor: its would-be partner, the
        // inner hit, is a node
        slotPartner = kNoPartner;
        if (swap)
          push(h1, ot1, x1, y1, z1);
        else
          push(h0, ot0, x0, y0, z0);
      }
    }
    collected.n = n;
  }

  // the collected hits ordered by 3D distance from the origin, inside out (a stable insertion sort)
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void sortInsideOut(Collected& collected) {
    for (uint32_t i = 1; i < collected.n; ++i) {
      const uint32_t h = collected.hits[i];
      const float x = collected.x[i], y = collected.y[i], d2 = collected.d2[i];
      const uint32_t partner = collected.partner[i];
      const uint8_t slot = collected.slot[i];
      uint32_t j = i;
      while (j > 0 && collected.d2[j - 1] > d2) {
        collected.hits[j] = collected.hits[j - 1];
        collected.x[j] = collected.x[j - 1];
        collected.y[j] = collected.y[j - 1];
        collected.d2[j] = collected.d2[j - 1];
        collected.partner[j] = collected.partner[j - 1];
        collected.slot[j] = collected.slot[j - 1];
        --j;
      }
      collected.hits[j] = h;
      collected.x[j] = x;
      collected.y[j] = y;
      collected.d2[j] = d2;
      collected.partner[j] = partner;
      collected.slot[j] = slot;
    }
  }

  // m of the nSrc hits of src, in their order: every pixel hit, and the OT hits by a uniform stride rounded to the
  // nearest hit with the outermost OT hit forced, for its lever arm Requires nSrc >= m and at most m pixel hits.
  // Only the hits of src whose bit is set in `kept` are taken (bit i for src[i]; all by default), as if the others were
  // not in src.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void strideKeepingPixels(
      InputHits const& input, uint32_t const* src, uint32_t nSrc, uint32_t m, uint32_t* dst, uint32_t kept = ~0u) {
    static_assert(kMaxCandidateHits <= 32, "the kept hits of a track candidate are bits of a 32-bit mask");
    int nPixel = 0, nKept = 0;
    for (uint32_t i = 0; i < nSrc; ++i) {
      if (((kept >> i) & 1u) == 0)
        continue;
      ++nKept;
      nPixel += input.isPixel(src[i]) ? 1 : 0;
    }
    const int nOT = nKept - nPixel;
    const int nWantOT = static_cast<int>(m) - nPixel;
    float increment = nWantOT > 0 ? static_cast<float>(nOT) / static_cast<float>(nWantOT) : 0.f;
    if (increment < 1.f)
      increment = 1.f;
    // the position among the OT hits of the next OT hit to keep; the last one kept is the outermost
    int nextOT = nWantOT > 0 ? (nWantOT == 1 ? nOT - 1 : 0) : -1;
    int nOut = 0, iOT = 0, kOT = 0;
    for (uint32_t i = 0; i < nSrc && nOut < static_cast<int>(m); ++i) {
      if (((kept >> i) & 1u) == 0)
        continue;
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

  // The nFit hits of the fit among the n > nFit collected hits, in their order, that keep the macro-pixel hit of every
  // PS module where they can (preferMacroPixelHits in chooseFitHits). The two collected hits of one OT layer slot (the
  // two sensors of a double-sided module, Collected::slot) are a pair; hits are dropped until nFit are left:
  // - first, if the outermost OT layer slot holds a pair whose coarse variances are within kPSCoarseVarianceRatio of
  //   each other (a 2S module, whose two strips are equally long), its inner hit: the two strip hits of the last
  //   module lie a few mm apart in the transverse plane, and two nodes that close at the end of the fit make the
  //   circle fit ill-conditioned; an outermost PS module keeps both its hits;
  // - then, the pairs of the other layer slots taken inside out, by their inner hit: of each pair whose coarse
  //   variances differ by more than kPSCoarseVarianceRatio (a PS module), the hit of the larger one, the strip hit;
  // - then, of each pair still whole (a 2S module), its outer hit;
  // - then, if more than nFit hits are left, strideKeepingPixels on them.
  // No step drops a pixel hit or the outermost hit (the state sits on it); the last two steps leave the outermost OT
  // layer slot alone.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void chooseFitHitsKeepingMacroPixels(InputHits const& input,
                                                                      Collected const& collected,
                                                                      uint32_t nFit,
                                                                      uint32_t* dst) {
    const uint32_t n = collected.n;
    int outermostOTSlot = -1;
    for (uint32_t i = 0; i < n; ++i)
      if (collected.slot[i] >= ::lst::Params_TC::kPixelLayerSlots && collected.slot[i] > outermostOTSlot)
        outermostOTSlot = collected.slot[i];
    // bit i for collected hit i (strideKeepingPixels)
    uint32_t kept = n < 32 ? (1u << n) - 1u : ~0u;
    uint32_t nKept = n;
    if (outermostOTSlot >= 0) {
      // the hits of the outermost OT layer slot: the outermost collected hit and, if the slot has a second one, another
      int other = -1;
      for (uint32_t i = 0; i + 1 < n; ++i)
        if (collected.slot[i] == outermostOTSlot)
          other = static_cast<int>(i);
      if (other >= 0 && collected.slot[n - 1] == outermostOTSlot) {
        const float vi = input.coarseVariance(collected.hits[other]), vj = input.coarseVariance(collected.hits[n - 1]);
        const float larger = vi > vj ? vi : vj, smaller = vi > vj ? vj : vi;
        if (!(larger > kPSCoarseVarianceRatio * smaller) && !input.isPixel(collected.hits[other])) {
          kept &= ~(1u << other);
          --nKept;
        }
      }
    }
    for (int step = 0; step < 2 && nKept > nFit; ++step) {
      for (uint32_t i = 0; i + 1 < n && nKept > nFit; ++i) {
        const int slot = collected.slot[i];
        if (slot < ::lst::Params_TC::kPixelLayerSlots || slot == outermostOTSlot || ((kept >> i) & 1u) == 0)
          continue;
        // the other hit of the slot, outside hit i
        uint32_t j = i + 1;
        while (j < n && collected.slot[j] != slot)
          ++j;
        if (j == n || ((kept >> j) & 1u) == 0)
          continue;
        uint32_t drop = j;
        if (step == 0) {
          const float vi = input.coarseVariance(collected.hits[i]), vj = input.coarseVariance(collected.hits[j]);
          const float larger = vi > vj ? vi : vj, smaller = vi > vj ? vj : vi;
          if (!(larger > kPSCoarseVarianceRatio * smaller))
            continue;
          drop = vj > vi ? j : i;
        }
        if (drop == n - 1 || input.isPixel(collected.hits[drop]))
          continue;
        kept &= ~(1u << drop);
        --nKept;
      }
    }
    strideKeepingPixels(input, collected.hits, n, nFit, dst, kept);
  }

  // The hits of the fit among the collected hits, ordered inside out (fitSize):
  // - as many as the fit size: all of them;
  // - one more: the hit at the smallest transverse separation from the previous hit is dropped, as the hit that adds
  //   the least to the circle fit; never a pixel hit, and never the outermost hit, on which the state must sit (a seed
  //   puts its state on its last hit); without such a hit, the stride below;
  // - more: the fit size by strideKeepingPixels.
  // With the cap maxFitHits (isFitHitsCap), the fit size is that of fitSize(n, maxFitHits): above the cap, the same
  // rules with maxFitHits as the largest fit size. With preferMacroPixelHits, more collected hits than the fit size are
  // chosen by chooseFitHitsKeepingMacroPixels instead (both rules above): the two strip hits of an outermost 2S module
  // are a few mm apart, which makes the circle fit ill-conditioned, so its inner hit goes first, then the strip hits
  // of the PS modules, then the outer hits of the 2S modules. It needs the collected hits of fitBothHitsOfOTModules
  // without combineSensors (collectHits), which give the two hits of every module.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void chooseFitHits(InputHits const& input,
                                                    Collected const& collected,
                                                    Selection& selection,
                                                    uint32_t maxFitHits = kMaxFitHits,
                                                    bool preferMacroPixelHits = false) {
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
    if (preferMacroPixelHits) {
      chooseFitHitsKeepingMacroPixels(input, collected, nFit, selection.hits);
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
  // partners of combineSensors. maxFitHits: the cap of the fit size, and preferMacroPixelHits: keep the macro-pixel
  // hits of the PS modules when hits are dropped (chooseFitHits; only with fitBothHitsOfOTModules and without
  // combineSensors).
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
                                                              uint32_t maxFitHits = kMaxFitHits,
                                                              bool preferMacroPixelHits = false) {
    collected.n = 0;
    selection.nCollected = 0;
    selection.nFit = 0;
    if (type == ::lst::LSTObjType::pLS) {
      setUnfit(state, ::lst::kInvalidU32Idx);
      return Preparation::kPLS;
    }
    collectHits(input, slots, usesPixelSlots(type), fitBothHitsOfOTModules, collected, combineSensors);
    sortInsideOut(collected);
    chooseFitHits(input, collected, selection, maxFitHits, preferMacroPixelHits);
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
