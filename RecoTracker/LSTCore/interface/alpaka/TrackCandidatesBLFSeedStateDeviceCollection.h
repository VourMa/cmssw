#ifndef RecoTracker_LSTCore_interface_TrackCandidatesBLFSeedStateDeviceCollection_h
#define RecoTracker_LSTCore_interface_TrackCandidatesBLFSeedStateDeviceCollection_h

#include "DataFormats/Portable/interface/alpaka/PortableCollection.h"

#include "RecoTracker/LSTCore/interface/alpaka/Common.h"
#include "RecoTracker/LSTCore/interface/TrackCandidatesSoA.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {
  using TrackCandidatesBLFSeedStateDeviceCollection = PortableCollection<TrackCandidatesBLFSeedStateSoA>;
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst
#endif
