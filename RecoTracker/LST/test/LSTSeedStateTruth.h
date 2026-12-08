// The LST seed types of the seeds of a collection, for the per-seed study of the seed states at their last hit
// (analyzer LSTSeedStateTruth), on top of the generic per-seed record and truth of TrajectorySeedStateTruth.h. Release
// classes only (no header of RecoTracker/LST or RecoTracker/LSTCore), so that the same source builds on every stack
// whose seeds are plain TrajectorySeeds.

#ifndef RecoTracker_LST_test_LSTSeedStateTruth_h
#define RecoTracker_LST_test_LSTSeedStateTruth_h

#include <vector>

#include "DataFormats/Common/interface/View.h"
#include "DataFormats/TrackerRecHit2D/interface/BaseTrackerRecHit.h"
#include "DataFormats/TrajectorySeed/interface/TrajectorySeed.h"

#include "RecoTracker/LST/test/TrajectorySeedStateTruth.h"

namespace lstseedtruth {

  using seedstatetruth::isPixelDetId;

  // The seed types, as far as they can be told from the seeds alone: kPLS is exact (the seed is one of the pixel-line
  // seeds that the converter writes in a collection of its own); the others come from the hit counts of the seed
  // (classifySeedTypes) and are not exact, with the same counts a pT3 whose pixel track carries outer-tracker hits
  // looks like a pT5, and a T5 that lost hits like a T4.
  enum SeedType : int { kUnknown = 0, kPLS = 1, kPT3 = 2, kPT5 = 3, kT5 = 4, kT4 = 5 };

  // The thresholds of the hit-count seed typing.
  struct TypeCuts {
    unsigned int maxOTHitsPT3 = 6;  // a pT3 adds the 6 hits of a triplet to its pixel track
    unsigned int maxHitsT4 = 8;     // a T4 has 4 mini-doublets of 2 hits, a T5 5 or more of 2
  };

  // The seeds are the same: the same hits (DetId and cluster key, in order) and the same stored state.
  inline bool sameSeed(TrajectorySeed const& a, TrajectorySeed const& b) {
    if (a.nHits() != b.nHits())
      return false;
    auto ia = a.recHits().begin();
    auto ib = b.recHits().begin();
    for (; ia != a.recHits().end(); ++ia, ++ib) {
      if (ia->geographicalId() != ib->geographicalId())
        return false;
      auto const* ta = dynamic_cast<BaseTrackerRecHit const*>(&*ia);
      auto const* tb = dynamic_cast<BaseTrackerRecHit const*>(&*ib);
      unsigned int const ka = ta != nullptr ? ta->firstClusterRef().rawIndex() : 0u;
      unsigned int const kb = tb != nullptr ? tb->firstClusterRef().rawIndex() : 0u;
      if (ka != kb)
        return false;
    }
    auto const& sa = a.startingState();
    auto const& sb = b.startingState();
    return sa.detId() == sb.detId() && sa.parameters().vector() == sb.parameters().vector();
  }

  // The type of each seed of a collection. The pixel-line seeds are found among them by order: the pixel-line
  // collection is the subsequence of the seed collection of the seeds that are made from a pixel-line candidate, in
  // the same order and equal. The others are typed by hit counts: a seed with pixel hits that is not a pixel-line seed
  // is a pT3 up to cuts.maxOTHitsPT3 outer-tracker hits and a pT5 above; a seed with no pixel hit is a T4 up to
  // cuts.maxHitsT4 hits and a T5 above. Without the pixel-line collection (plsSeeds null), a seed with pixel hits is
  // kUnknown. nUnmatchedPLS is set to the number of pixel-line seeds not found in the collection (0 if consistent).
  inline std::vector<int> classifySeedTypes(edm::View<TrajectorySeed> const& seeds,
                                            edm::View<TrajectorySeed> const* plsSeeds,
                                            TypeCuts const& cuts,
                                            std::vector<bool>& typeExact,
                                            unsigned int& nUnmatchedPLS) {
    std::vector<int> types(seeds.size(), kUnknown);
    typeExact.assign(seeds.size(), false);
    size_t nextPLS = 0;
    for (size_t i = 0; i < seeds.size(); ++i) {
      TrajectorySeed const& seed = seeds[i];
      if (plsSeeds != nullptr && nextPLS < plsSeeds->size() && sameSeed(seed, (*plsSeeds)[nextPLS])) {
        types[i] = kPLS;
        typeExact[i] = true;
        ++nextPLS;
        continue;
      }
      unsigned int nPixel = 0, nOT = 0;
      for (auto const& hit : seed.recHits())
        isPixelDetId(hit.geographicalId().rawId()) ? ++nPixel : ++nOT;
      if (nPixel > 0) {
        if (plsSeeds != nullptr)
          types[i] = nOT <= cuts.maxOTHitsPT3 ? kPT3 : kPT5;
      } else {
        types[i] = seed.nHits() <= cuts.maxHitsT4 ? kT4 : kT5;
      }
    }
    nUnmatchedPLS = plsSeeds != nullptr ? static_cast<unsigned int>(plsSeeds->size() - nextPLS) : 0u;
    return types;
  }

}  // namespace lstseedtruth

#endif
