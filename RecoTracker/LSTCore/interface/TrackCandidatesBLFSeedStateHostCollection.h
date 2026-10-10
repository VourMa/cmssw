#ifndef RecoTracker_LSTCore_interface_TrackCandidatesBLFSeedStateHostCollection_h
#define RecoTracker_LSTCore_interface_TrackCandidatesBLFSeedStateHostCollection_h

#include "RecoTracker/LSTCore/interface/TrackCandidatesSoA.h"
#include "DataFormats/Portable/interface/PortableHostCollection.h"

namespace lst {
  using TrackCandidatesBLFSeedStateHostCollection = PortableHostCollection<TrackCandidatesBLFSeedStateSoA>;
}  // namespace lst
#endif
