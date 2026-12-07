#include "tokenizer.h"

#include <cstring>

namespace ollm {

ollm_status Tokenizer::init(const uint8_t* merges, uint32_t n_merges) {
  merges_.clear();
  rank_.clear();
  off_.clear();
  bytes_.clear();
  merges_.reserve(n_merges);
  rank_.reserve(n_merges);
  std::vector<uint32_t> len(256u + static_cast<size_t>(n_merges), 1u);
  uint64_t total = 256;
  for (uint32_t i = 0; i < n_merges; ++i) {
    const uint32_t a = load_u32_le(merges + 8ull * i);
    const uint32_t b = load_u32_le(merges + 8ull * i + 4);
    const uint32_t limit = 256u + i;  // may only reference earlier tokens
    if (a >= limit || b >= limit) return OLLM_ERR_BAD_HEADER;
    const uint64_t key = (static_cast<uint64_t>(a) << 32) | b;
    if (!rank_.emplace(key, i).second) return OLLM_ERR_BAD_HEADER;  // duplicate pair
    const uint64_t l = static_cast<uint64_t>(len[a]) + len[b];
    if (l > kMaxTokenBytes) return OLLM_ERR_BAD_HEADER;
    len[limit] = static_cast<uint32_t>(l);
    total += l;
    if (total > kMaxTotalTokenBytes) return OLLM_ERR_TOO_LARGE;
    merges_.emplace_back(a, b);
  }
  off_.resize(len.size() + 1);
  off_[0] = 0;
  for (size_t t = 0; t < len.size(); ++t) off_[t + 1] = off_[t] + len[t];
  bytes_.resize(static_cast<size_t>(off_.back()));
  for (uint32_t t = 0; t < 256; ++t) bytes_[static_cast<size_t>(off_[t])] = static_cast<uint8_t>(t);
  for (uint32_t i = 0; i < n_merges; ++i) {
    const uint32_t t = 256u + i;
    const auto& m = merges_[i];
    uint8_t* dst = bytes_.data() + off_[t];
    std::memcpy(dst, bytes_.data() + off_[m.first], len[m.first]);
    std::memcpy(dst + len[m.first], bytes_.data() + off_[m.second], len[m.second]);
  }
  return OLLM_OK;
}

void Tokenizer::encode(const uint8_t* text, size_t n, std::vector<int32_t>* out) const {
  std::vector<uint32_t> ids(text, text + n);
  while (ids.size() >= 2) {
    uint32_t best = UINT32_MAX;
    for (size_t i = 0; i + 1 < ids.size(); ++i) {
      auto it = rank_.find((static_cast<uint64_t>(ids[i]) << 32) | ids[i + 1]);
      if (it != rank_.end() && it->second < best) best = it->second;
    }
    if (best == UINT32_MAX) break;
    const uint32_t a = merges_[best].first, b = merges_[best].second, nid = 256u + best;
    size_t w = 0, i = 0;
    while (i < ids.size()) {
      if (i + 1 < ids.size() && ids[i] == a && ids[i + 1] == b) {
        ids[w++] = nid;
        i += 2;
      } else {
        ids[w++] = ids[i++];
      }
    }
    ids.resize(w);
  }
  out->assign(ids.begin(), ids.end());
}

size_t Tokenizer::decoded_size(const int32_t* ids, size_t n, ollm_status* st) const {
  uint64_t total = 0;
  const uint32_t v = vocab();
  for (size_t i = 0; i < n; ++i) {
    if (ids[i] < 0 || static_cast<uint32_t>(ids[i]) >= v) {
      *st = OLLM_ERR_BAD_TOKEN;
      return 0;
    }
    const uint32_t t = static_cast<uint32_t>(ids[i]);
    total += off_[t + 1] - off_[t];
  }
  *st = OLLM_OK;
  return static_cast<size_t>(total);
}

ollm_status Tokenizer::decode(const int32_t* ids, size_t n, std::vector<uint8_t>* out) const {
  ollm_status st;
  const size_t need = decoded_size(ids, n, &st);
  if (st != OLLM_OK) return st;
  out->clear();
  out->reserve(need);
  for (size_t i = 0; i < n; ++i) {
    const uint32_t t = static_cast<uint32_t>(ids[i]);
    out->insert(out->end(), bytes_.begin() + static_cast<std::ptrdiff_t>(off_[t]),
                bytes_.begin() + static_cast<std::ptrdiff_t>(off_[t + 1]));
  }
  return OLLM_OK;
}

}  // namespace ollm
