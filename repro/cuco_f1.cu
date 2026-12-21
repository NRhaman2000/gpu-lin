// SPDX-License-Identifier: MIT
//
// cuco_f1.cu - Minimal reproducer: cuco::static_map's insert succeeds for a
// key that is already present, after an unrelated key was erased, with no
// concurrency.
//
// Uses only the library's public host API (bulk insert, erase, contains,
// size), one call at a time, so every operation finishes before the next.
//
// Steps:
//   1. insert 40 filler keys (1000..1039), one call each
//   2. insert K                                      -> returns 1
//   3. erase the 40 filler keys
//   4. insert K again    K is present, so expected 0 -> returns 1
//   5. size()            expected 1 (only K)
//   6. erase K, then contains(K): expected false
//
// The fillers occupy slots early in K's probe sequence, so K lands further
// along. Erasing them turns those slots into erased slots, which the second
// insert of K claims without looking further for K. The program tries K = 1,
// 2, ... until the fillers happen to sit in K's way, so it does not depend on
// hash internals, then replays the steps for that K on a fresh map. It runs
// for the probing scheme GPU-Lin uses (linear_probing<1>) and for the library
// default (linear_probing<4>).
//
// Build (cuCollections at d3f8e61, CCCL v3.6.1):
//   nvcc -std=c++17 -arch=sm_75 --expt-extended-lambda \
//        -I cccl/libcudacxx/include -I cccl/cub -I cccl/thrust \
//        -I cuCollections/include cuco_f1.cu -o cuco_f1

#include <thrust/device_vector.h>

#include <cstdint>
#include <cstdio>
#include <cuco/static_map.cuh>

namespace {

constexpr uint32_t kEmptyKey = 0xFFFFFFFFu;
constexpr uint32_t kErasedKey = 0xFFFFFFFEu;
constexpr uint32_t kEmptyValue = 0xFFFFFFFFu;
constexpr std::size_t kCapacity = 64;

template <int kCgSize>
using Map = cuco::static_map<
    uint32_t, uint32_t, cuco::extent<std::size_t>, cuda::thread_scope_device,
    cuda::std::equal_to<uint32_t>,
    cuco::linear_probing<kCgSize, cuco::default_hash_function<uint32_t>>>;

template <int kCgSize>
Map<kCgSize> MakeMap() {
  return Map<kCgSize>(kCapacity, cuco::empty_key<uint32_t>{kEmptyKey},
                      cuco::empty_value<uint32_t>{kEmptyValue},
                      cuco::erased_key<uint32_t>{kErasedKey});
}

template <typename M>
std::size_t Insert(M& map, uint32_t key, uint32_t value) {
  thrust::device_vector<cuco::pair<uint32_t, uint32_t>> pairs(
      1, cuco::pair<uint32_t, uint32_t>{key, value});
  return map.insert(pairs.begin(), pairs.end());
}

template <typename M>
void Erase(M& map, uint32_t key) {
  thrust::device_vector<uint32_t> keys(1, key);
  map.erase(keys.begin(), keys.end());
}

template <typename M>
bool Contains(M& map, uint32_t key) {
  thrust::device_vector<uint32_t> keys(1, key);
  thrust::device_vector<bool> found(1);
  map.contains(keys.begin(), keys.end(), found.begin());
  return found[0];
}

constexpr uint32_t kFirstFiller = 1000;
constexpr uint32_t kFillers = 40;

// Runs steps 1-3 on `map` for key `k`.
template <typename M>
void Prepare(M& map, uint32_t k) {
  for (uint32_t f = kFirstFiller; f < kFirstFiller + kFillers; ++f) {
    Insert(map, f, f);
  }
  Insert(map, k, 2);
  for (uint32_t f = kFirstFiller; f < kFirstFiller + kFillers; ++f) {
    Erase(map, f);
  }
}

template <int kCgSize>
bool Reproduce() {
  std::printf("== linear_probing<%d>, capacity %zu, %u fillers\n", kCgSize,
              kCapacity, kFillers);
  uint32_t k = 0;
  for (uint32_t candidate = 1; candidate <= 200 && k == 0; ++candidate) {
    auto map = MakeMap<kCgSize>();
    Prepare(map, candidate);
    if (Insert(map, candidate, 3) != 0) k = candidate;
  }
  if (k == 0) {
    std::printf("RESULT: not reproduced for K = 1..200\n");
    return false;
  }

  auto map = MakeMap<kCgSize>();
  for (uint32_t f = kFirstFiller; f < kFirstFiller + kFillers; ++f) {
    Insert(map, f, f);
  }
  std::printf("1. insert fillers %u..%u     size() = %zu\n", kFirstFiller,
              kFirstFiller + kFillers - 1, map.size());
  std::printf("2. insert K = %u           -> %zu\n", k, Insert(map, k, 2));
  for (uint32_t f = kFirstFiller; f < kFirstFiller + kFillers; ++f) {
    Erase(map, f);
  }
  std::printf("3. erase the fillers         size() = %zu\n", map.size());
  std::printf("4. insert K again         -> %zu   (expected 0: K is present)\n",
              Insert(map, k, 3));
  std::printf("5. size()                 -> %zu   (expected 1)\n", map.size());
  Erase(map, k);
  std::printf("6. erase K, contains(K)   -> %d   (expected 0)\n",
              Contains(map, k));
  std::printf("RESULT: REPRODUCED\n");
  return true;
}

}  // namespace

int main() {
  const bool p1 = Reproduce<1>();
  const bool p4 = Reproduce<4>();
  return (p1 || p4) ? 2 : 0;
}
