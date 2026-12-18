// SPDX-License-Identifier: MIT
//
// toy_map.cuh - Lock-free open-addressing hash map used as a control target.
//
// The correct variant is the known-good baseline: GPU-Lin must never report it
// (TEST_PLAN T2). The planted variants each break one atomicity step and must
// be detected (TEST_PLAN T3). See docs/DESIGN.md section 3.5.
//
// Slot layout (one 64-bit word, so a key and its value change together):
//
//   bits 63..32  key word: the key, kEmptyKeyWord, or (key | kErasedBit)
//   bits 31..0   value word
//
// An erased slot keeps its key and is revived by the next insert of that key.
// A key therefore occupies at most one slot for the lifetime of the table, so
// probe sequences stay short however many times a key is inserted and erased.

#ifndef GPULIN_CUDA_ADAPTERS_TOY_MAP_CUH_
#define GPULIN_CUDA_ADAPTERS_TOY_MAP_CUH_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gpulin {
namespace cuda {

/// Which version of the toy map to build.
enum class ToyVariant {
  kCorrect,  ///< Every state change is a single 64-bit atomicCAS.
  kP1,       ///< Insert claims a slot with a plain store instead of atomicCAS.
  kP2,  ///< Insert revives an erased slot with separate key and value writes.
  kP3,  ///< Erase marks a slot with a plain store instead of atomicCAS.
};

template <ToyVariant kVariant>
struct ToyVariantTraits;
template <>
struct ToyVariantTraits<ToyVariant::kCorrect> {
  static constexpr const char* kName = "toy";
};
template <>
struct ToyVariantTraits<ToyVariant::kP1> {
  static constexpr const char* kName = "toy-p1";
};
template <>
struct ToyVariantTraits<ToyVariant::kP2> {
  static constexpr const char* kName = "toy-p2";
};
template <>
struct ToyVariantTraits<ToyVariant::kP3> {
  static constexpr const char* kName = "toy-p3";
};

/// Open-addressing map with linear probing. Keys must be below 2^31.
template <ToyVariant kVariant>
class ToyMap {
 public:
  static constexpr const char* kName = ToyVariantTraits<kVariant>::kName;
  static constexpr bool kWarpCooperative = false;

  static constexpr uint32_t kEmptyKeyWord = 0xFFFFFFFFu;
  static constexpr uint32_t kErasedBit = 0x80000000u;
  static constexpr uint32_t kMaxKey = kErasedBit - 1;

  /// Trivially copyable handle passed to kernels by value.
  class DeviceView {
   public:
    DeviceView(unsigned long long* slots, uint32_t mask)
        : slots_(slots), mask_(mask) {}

    /// Inserts `key` if absent. Returns true if this call inserted it.
    __device__ bool Insert(uint32_t key, uint32_t value) const {
      const unsigned long long desired = Pack(key, value);
      uint32_t i = Home(key);
      for (uint32_t probes = 0; probes <= mask_;) {
        const unsigned long long seen = Load(i);
        const uint32_t word = KeyWord(seen);
        if (word == kEmptyKeyWord || word == (key | kErasedBit)) {
          if (kVariant == ToyVariant::kP1) {
            // P1: check-then-act. Two threads can both see the slot free and
            // both "win" it.
            Store(i, desired);
            return true;
          }
          if (kVariant == ToyVariant::kP2 && word != kEmptyKeyWord) {
            // P2: the key word is claimed atomically, but the value is
            // written afterwards. In between, the slot is live with the
            // value of the erased pair.
            if (atomicCAS(KeyWordPtr(i), word, key) == word) {
              ValueWordPtr(i)[0] = value;
              return true;
            }
            continue;  // Lost the race: re-read the same slot.
          }
          if (atomicCAS(&slots_[i], seen, desired) == seen) return true;
          continue;  // Lost the race: re-read the same slot.
        }
        if (word == key) return false;  // Live pair with this key.
        i = (i + 1) & mask_;
        ++probes;
      }
      return false;  // Table full; capacity is sized so this cannot happen.
    }

    /// Looks up `key`. Returns true and sets `*value` if it is present.
    __device__ bool Find(uint32_t key, uint32_t* value) const {
      uint32_t i = Home(key);
      for (uint32_t probes = 0; probes <= mask_; ++probes) {
        const unsigned long long seen = Load(i);
        const uint32_t word = KeyWord(seen);
        if (word == kEmptyKeyWord) return false;
        if (word == key) {
          *value = ValueWord(seen);
          return true;
        }
        if (word == (key | kErasedBit)) return false;
        i = (i + 1) & mask_;
      }
      return false;
    }

    /// Erases `key`. Returns true if this call erased it.
    __device__ bool Erase(uint32_t key) const {
      uint32_t i = Home(key);
      for (uint32_t probes = 0; probes <= mask_;) {
        const unsigned long long seen = Load(i);
        const uint32_t word = KeyWord(seen);
        if (word == kEmptyKeyWord) return false;
        if (word == (key | kErasedBit)) return false;
        if (word == key) {
          const unsigned long long erased =
              Pack(key | kErasedBit, ValueWord(seen));
          if (kVariant == ToyVariant::kP3) {
            // P3: check-then-act. Two threads can both see the pair live and
            // both report erasing it.
            Store(i, erased);
            return true;
          }
          if (atomicCAS(&slots_[i], seen, erased) == seen) return true;
          continue;  // Slot changed: re-read it.
        }
        i = (i + 1) & mask_;
        ++probes;
      }
      return false;
    }

   private:
    static __device__ unsigned long long Pack(uint32_t key_word,
                                              uint32_t value) {
      return (static_cast<unsigned long long>(key_word) << 32) | value;
    }
    static __device__ uint32_t KeyWord(unsigned long long slot) {
      return static_cast<uint32_t>(slot >> 32);
    }
    static __device__ uint32_t ValueWord(unsigned long long slot) {
      return static_cast<uint32_t>(slot);
    }

    /// Hashes `key` to its first probe position (MurmurHash3 finalizer).
    __device__ uint32_t Home(uint32_t key) const {
      key ^= key >> 16;
      key *= 0x85ebca6bu;
      key ^= key >> 13;
      key *= 0xc2b2ae35u;
      key ^= key >> 16;
      return key & mask_;
    }

    /// Reads a whole slot in one 64-bit load. Volatile forces a fresh read
    /// from memory on every probe instead of a cached register value.
    __device__ unsigned long long Load(uint32_t i) const {
      return *reinterpret_cast<volatile unsigned long long*>(&slots_[i]);
    }
    __device__ void Store(uint32_t i, unsigned long long v) const {
      *reinterpret_cast<volatile unsigned long long*>(&slots_[i]) = v;
    }

    // 32-bit halves of a slot. CUDA targets are little-endian, so the value
    // word is at the lower address.
    __device__ unsigned int* KeyWordPtr(uint32_t i) const {
      return reinterpret_cast<unsigned int*>(&slots_[i]) + 1;
    }
    __device__ volatile unsigned int* ValueWordPtr(uint32_t i) const {
      return reinterpret_cast<volatile unsigned int*>(&slots_[i]);
    }

    unsigned long long* slots_;
    uint32_t mask_;
  };

  /// Allocates a table with at least `capacity` slots (rounded up to a power
  /// of two). Sets `*error` and returns an empty map on failure.
  static ToyMap Create(size_t capacity, cudaError_t* error) {
    size_t slots = 1024;
    while (slots < capacity) slots *= 2;
    ToyMap map;
    *error = cudaMalloc(&map.slots_, slots * sizeof(unsigned long long));
    if (*error != cudaSuccess) return ToyMap();
    // Every byte 0xFF: key word kEmptyKeyWord in every slot.
    *error = cudaMemset(map.slots_, 0xFF, slots * sizeof(unsigned long long));
    map.mask_ = static_cast<uint32_t>(slots - 1);
    return map;
  }

  DeviceView View() const { return DeviceView(slots_, mask_); }

  void Destroy() {
    if (slots_ != nullptr) cudaFree(slots_);
    slots_ = nullptr;
  }

 private:
  unsigned long long* slots_ = nullptr;
  uint32_t mask_ = 0;
};

}  // namespace cuda
}  // namespace gpulin

#endif  // GPULIN_CUDA_ADAPTERS_TOY_MAP_CUH_
