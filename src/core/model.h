#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ollm/ollm.h"
#include "platform/platform.h"
#include "tokenizer.h"

namespace ollm {

static_assert(sizeof(void*) == 8, "ollm requires a 64-bit build");

enum Dtype : uint32_t { kF32 = 0, kQ8_0 = 1 };

constexpr uint32_t kQ8Block = 32;
constexpr uint32_t kQ8BlockBytes = 36;  // f32 scale + 32 x int8
constexpr uint64_t kTensorAlign = 32;
constexpr uint64_t kHeaderBytes = 64;
constexpr uint32_t kFormatVersion = 1;

// Built-in sanity caps (hostile-header defense).
constexpr uint32_t kMaxVocab = 1u << 21;
constexpr uint32_t kMaxDim = 1u << 16;
constexpr uint32_t kMaxLayers = 256;
constexpr uint32_t kMaxHeads = 1024;
constexpr uint32_t kMaxFfn = 1u << 18;
constexpr uint32_t kMaxCtx = 1u << 20;

struct ModelConfig {
  uint32_t dtype = 0, vocab = 0, dim = 0, n_layers = 0, n_heads = 0, n_kv_heads = 0;
  uint32_t ffn_dim = 0, n_ctx = 0, n_merges = 0;
  float rope_theta = 0, norm_eps = 0;
  uint64_t data_offset = 0;
  uint32_t head_dim = 0, kv_dim = 0;  // derived
};

struct Matrix {
  const uint8_t* data = nullptr;
  uint32_t rows = 0, cols = 0, dtype = 0;
};

struct LayerWeights {
  const float* attn_norm = nullptr;
  Matrix wq, wk, wv, wo;
  const float* ffn_norm = nullptr;
  Matrix w1, w2, w3;
};

// Parses and validates the 64-byte header (all checks except file size).
ollm_status parse_header(const uint8_t* p, uint64_t size, ModelConfig* cfg);
// Exact byte size a file with this config must have. Overflow-checked.
ollm_status compute_expected_size(const ModelConfig& cfg, uint64_t* total);

class Model {
 public:
  ~Model();
  static ollm_status load_path(const std::string& path_utf8, const ollm_load_options& o,
                               std::unique_ptr<Model>* out);
  static ollm_status load_memory(const void* data, uint64_t size, const ollm_load_options& o,
                                 std::unique_ptr<Model>* out);

  ModelConfig cfg;
  Tokenizer tok;
  Matrix tok_emb, output;
  const float* final_norm = nullptr;
  std::vector<LayerWeights> layers;
  bool mapped = false;
  uint64_t file_size = 0;

 private:
  ollm_status bind(const uint8_t* base, uint64_t size);
  plat::MappedFile map_;
  void* buf_ = nullptr;
};

}  // namespace ollm
