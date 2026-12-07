#pragma once
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ollm/ollm.h"

namespace ollm {

// Byte-level BPE. Ids 0..255 are raw bytes; merge i creates id 256+i.
// Encode: repeatedly take the adjacent pair with the lowest merge index and merge
// every non-overlapping occurrence left to right. Worst case O(n * passes).
class Tokenizer {
 public:
  static constexpr uint32_t kMaxTokenBytes = 1024;
  static constexpr uint64_t kMaxTotalTokenBytes = 64ull << 20;

  // merges: n_merges little-endian (u32 a, u32 b) pairs; may be unaligned.
  ollm_status init(const uint8_t* merges, uint32_t n_merges);
  void encode(const uint8_t* text, size_t n, std::vector<int32_t>* out) const;
  // Appends bytes to *out. BAD_TOKEN if any id is outside [0, vocab).
  ollm_status decode(const int32_t* ids, size_t n, std::vector<uint8_t>* out) const;
  size_t decoded_size(const int32_t* ids, size_t n, ollm_status* st) const;
  uint32_t vocab() const { return 256u + static_cast<uint32_t>(merges_.size()); }

 private:
  std::vector<std::pair<uint32_t, uint32_t>> merges_;
  std::unordered_map<uint64_t, uint32_t> rank_;
  std::vector<uint64_t> off_;  // size vocab+1
  std::vector<uint8_t> bytes_;
};

inline uint32_t load_u32_le(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

}  // namespace ollm
