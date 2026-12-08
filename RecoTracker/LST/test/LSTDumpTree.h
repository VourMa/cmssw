// The dump machinery shared by the LST dump analyzers (LSTUpstreamDumper, LSTInputDumper, LSTSeedStateDumper) and
// the per-seed trees of LSTHitIndexChecker, and the rechit lists of the pixel tracks by seed index (HitLists).
//
// File format (TFileService, inside the module's directory):
//  - one TTree per dumped product or part of a product, with the branches run (UInt_t), lumi (UInt_t),
//    event (ULong64_t), row (UInt_t) and one ULong64_t branch per column holding the raw bits: a float its 32-bit
//    pattern zero-extended, a double its 64-bit pattern, a signed integer sign-extended then reinterpreted, an
//    unsigned integer or a bool zero-extended; a fixed-size array column becomes name_0, name_1, ...;
//  - a TTree "columns" with one entry per column: tree, column, ctype (f32, f64, i8, i16, i32, i64, u8, u16, u32,
//    u64 or bool), written by the analyzer from DumpTree::columnNames() and DumpTree::columnTypes().
// A DumpTree declares its columns by running, once, the column function that later fills it, so the declared and the
// filled columns cannot diverge. The helpers are in an unnamed namespace: each analyzer keeps its own copy.

#ifndef RecoTracker_LST_test_LSTDumpTree_h
#define RecoTracker_LST_test_LSTDumpTree_h

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "TTree.h"

#include "CommonTools/UtilAlgos/interface/TFileService.h"
#include "DataFormats/Provenance/interface/EventID.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/TrackerRecHit2D/interface/BaseTrackerRecHit.h"
#include "DataFormats/TrackerRecHit2D/interface/OmniClusterRef.h"
#include "DataFormats/TrackingRecHit/interface/TrackingRecHit.h"
#include "DataFormats/TrajectorySeed/interface/TrajectorySeed.h"
#include "FWCore/Utilities/interface/EDMException.h"
#include "FWCore/Utilities/interface/InputTag.h"

namespace {

  template <typename T>
  constexpr std::string_view columnType() {
    if constexpr (std::is_enum_v<T>) {
      return columnType<std::underlying_type_t<T>>();
    } else if constexpr (std::is_same_v<T, bool>) {
      return "bool";
    } else if constexpr (std::is_same_v<T, float>) {
      static_assert(sizeof(float) == 4);
      return "f32";
    } else if constexpr (std::is_same_v<T, double>) {
      static_assert(sizeof(double) == 8);
      return "f64";
    } else if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
      static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8);
      return sizeof(T) == 1 ? "i8" : sizeof(T) == 2 ? "i16" : sizeof(T) == 4 ? "i32" : "i64";
    } else {
      static_assert(std::is_integral_v<T> && std::is_unsigned_v<T>, "unsupported column type");
      static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8);
      return sizeof(T) == 1 ? "u8" : sizeof(T) == 2 ? "u16" : sizeof(T) == 4 ? "u32" : "u64";
    }
  }

  template <typename T>
  uint64_t rawBits(T value) {
    if constexpr (std::is_enum_v<T>) {
      return rawBits(static_cast<std::underlying_type_t<T>>(value));
    } else if constexpr (std::is_same_v<T, bool>) {
      return value ? 1 : 0;
    } else if constexpr (std::is_same_v<T, float>) {
      uint32_t bits;
      std::memcpy(&bits, &value, sizeof(bits));
      return bits;
    } else if constexpr (std::is_same_v<T, double>) {
      uint64_t bits;
      std::memcpy(&bits, &value, sizeof(bits));
      return bits;
    } else if constexpr (std::is_signed_v<T>) {
      const int64_t extended = value;
      uint64_t bits;
      std::memcpy(&bits, &extended, sizeof(bits));
      return bits;
    } else {
      return static_cast<uint64_t>(value);
    }
  }

  // One tree of the dump. Its column list is declared by running, once, the same column function that later fills
  // it, with no data behind it: column() records the name and type and does not call the getter. The declared and
  // the filled columns therefore cannot diverge.
  class DumpTree {
  public:
    template <typename Columns>
    DumpTree(TFileService& fs, std::string name, Columns&& columns) : name_(std::move(name)) {
      declaring_ = true;
      columns(*this);
      declaring_ = false;
      values_.resize(columnNames_.size());
      tree_ = fs.make<TTree>(name_.c_str(), name_.c_str());
      tree_->Branch("run", &run_, "run/i");
      tree_->Branch("lumi", &lumi_, "lumi/i");
      tree_->Branch("event", &event_, "event/l");
      tree_->Branch("row", &row_, "row/i");
      for (size_t column = 0; column < columnNames_.size(); ++column)
        tree_->Branch(columnNames_[column].c_str(), &values_[column], (columnNames_[column] + "/l").c_str());
    }

    template <typename Getter>
    void column(std::string const& name, Getter&& get) {
      using Type = std::remove_cvref_t<std::invoke_result_t<Getter>>;
      if (declaring_) {
        columnNames_.push_back(name);
        columnTypes_.emplace_back(columnType<Type>());
      } else {
        if (next_ >= values_.size())
          throw edm::Exception(edm::errors::LogicError, "LSTUpstreamDumper")
              << "tree " << name_ << ": more columns filled than declared";
        values_[next_++] = rawBits<Type>(get());
      }
    }

    template <typename Columns>
    void fill(edm::EventID const& id, uint32_t row, Columns&& columns) {
      run_ = id.run();
      lumi_ = id.luminosityBlock();
      event_ = id.event();
      row_ = row;
      next_ = 0;
      columns(*this);
      if (next_ != values_.size())
        throw edm::Exception(edm::errors::LogicError, "LSTUpstreamDumper")
            << "tree " << name_ << ": " << next_ << " columns filled, " << values_.size() << " declared";
      tree_->Fill();
    }

    std::string const& name() const { return name_; }
    std::vector<std::string> const& columnNames() const { return columnNames_; }
    std::vector<std::string> const& columnTypes() const { return columnTypes_; }

  private:
    const std::string name_;
    TTree* tree_ = nullptr;
    bool declaring_ = false;
    size_t next_ = 0;
    std::vector<std::string> columnNames_;
    std::vector<std::string> columnTypes_;
    std::vector<unsigned long long> values_;
    unsigned int run_ = 0;
    unsigned int lumi_ = 0;
    unsigned long long event_ = 0;
    unsigned int row_ = 0;
  };

  std::string treeName(edm::InputTag const& tag) {
    std::string name = tag.encode();
    for (auto& character : name)
      if (character == ':')
        character = '_';
    return name;
  }

  // 64-bit FNV-1a over 32-bit words, each fed as its four bytes from the least significant one
  class ContentHash {
  public:
    void add(uint32_t word) {
      for (int byte = 0; byte < 4; ++byte) {
        hash_ ^= (word >> (8 * byte)) & 0xFF;
        hash_ *= kPrime;
      }
    }
    uint64_t value() const { return hash_; }

  private:
    static constexpr uint64_t kOffsetBasis = 0xcbf29ce484222325ULL;
    static constexpr uint64_t kPrime = 0x100000001b3ULL;
    uint64_t hash_ = kOffsetBasis;
  };

  // The hit hash of a hit sequence: the 64-bit FNV-1a hash (ContentHash) over, for each hit in order, the words
  // (rawId of the hit's detector, index of the hit's first cluster in its cluster collection). A hit that is invalid
  // or is not a tracker hit has no cluster: its second word is kNoCluster. The index of a cluster is what the pixel
  // tracks, the seeds made from them and the LST input all keep of a hit, whatever the container the hit sits in.
  constexpr uint32_t kNoCluster = 0xFFFFFFFF;

  inline void addHit(ContentHash& hash, TrackingRecHit const& hit) {
    hash.add(hit.geographicalId().rawId());
    auto const* trackerHit = dynamic_cast<BaseTrackerRecHit const*>(&hit);
    hash.add(trackerHit != nullptr && hit.isValid() ? trackerHit->firstClusterRef().index() : kNoCluster);
  }

  inline uint64_t seedHitHash(TrajectorySeed const& seed) {
    ContentHash hash;
    for (auto const& hit : seed.recHits())
      addHit(hash, hit);
    return hash.value();
  }

  // the hit hash of a pixel track; the caller has checked that the track has its hits
  inline uint64_t trackHitHash(reco::Track const& track) {
    ContentHash hash;
    for (size_t ihit = 0; ihit < track.recHitsSize(); ++ihit)
      addHit(hash, *track.recHit(ihit));
    return hash.value();
  }

  // the hit hash of a hit sequence given as pointers; the same value as seedHitHash for a seed with these hits
  inline uint64_t hitListHash(std::span<TrackingRecHit const* const> hits) {
    ContentHash hash;
    for (auto const* hit : hits)
      addHit(hash, *hit);
    return hash.value();
  }

  // the two words of addHit for one hit: the rawId of its detector and the index of its first cluster (kNoCluster
  // for an invalid or non-tracker hit)
  inline uint64_t hitIdentity(TrackingRecHit const& hit) {
    auto const* trackerHit = dynamic_cast<BaseTrackerRecHit const*>(&hit);
    const uint32_t cluster =
        trackerHit != nullptr && hit.isValid() ? trackerHit->firstClusterRef().index() : kNoCluster;
    return uint64_t(hit.geographicalId().rawId()) << 32 | cluster;
  }

  // Rechit lists by index: list i is hits()[offsets()[i] .. offsets()[i + 1]). Used for the rechits of the fitted
  // pixel tracks by seed index, taken from the LST input's pointer product (lst::LSTPixelTrackHits) or from the
  // trajectory seeds of those tracks (one seed per seed index, its hits in the order of the track).
  class HitLists {
  public:
    HitLists() : offsets_(1, 0) {}

    void clear() {
      offsets_.assign(1, 0);
      hits_.clear();
    }
    // one list per seed, the seed's hits in order
    template <typename Seeds>
    void fromSeeds(Seeds const& seeds) {
      clear();
      for (auto const& seed : seeds)
        appendSeed(seed);
    }
    // one more list: the hits of a seed, in order
    void appendSeed(TrajectorySeed const& seed) {
      for (auto const& hit : seed.recHits())
        hits_.push_back(&hit);
      offsets_.push_back(hits_.size());
    }
    // the lists of an offsets-and-pointers product; false (and no list) if the offsets are not consistent
    bool fromOffsets(std::vector<uint32_t> const& offsets, std::vector<TrackingRecHit const*> const& hits) {
      clear();
      if (offsets.empty() || offsets.front() != 0 || offsets.back() != hits.size() ||
          !std::is_sorted(offsets.begin(), offsets.end()))
        return false;
      offsets_ = offsets;
      hits_ = hits;
      return true;
    }

    uint32_t size() const { return offsets_.size() - 1; }
    std::span<TrackingRecHit const* const> operator[](uint32_t i) const {
      return std::span<TrackingRecHit const* const>(hits_.data() + offsets_[i], offsets_[i + 1] - offsets_[i]);
    }

  private:
    std::vector<uint32_t> offsets_;
    std::vector<TrackingRecHit const*> hits_;
  };

  // two hit lists with the same hits (detector rawId and cluster index) in the same order
  inline bool sameHitList(std::span<TrackingRecHit const* const> a, std::span<TrackingRecHit const* const> b) {
    if (a.size() != b.size())
      return false;
    for (size_t i = 0; i < a.size(); ++i)
      if (hitIdentity(*a[i]) != hitIdentity(*b[i]))
        return false;
    return true;
  }

}  // namespace

#endif
