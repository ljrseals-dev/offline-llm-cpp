#include "model.h"

#include <cmath>
#include <cstring>

namespace ollm {

namespace {

bool mul_ok(uint64_t a, uint64_t b, uint64_t* out) {
  if (a != 0 && b > UINT64_MAX / a) return false;
  *out = a * b;
  return true;
}
bool add_ok(uint64_t a, uint64_t b, uint64_t* out) {
  if (b > UINT64_MAX - a) return false;
  *out = a + b;
  return true;
}
bool align_up(uint64_t v, uint64_t a, uint64_t* out) {
  uint64_t t;
  if (!add_ok(v, a - 1, &t)) return false;
  *out = t / a * a;
  return true;
}

// Bytes for a rows x cols matrix of the given dtype.
bool matrix_bytes(uint32_t dtype, uint64_t rows, uint64_t cols, uint64_t* out) {
  if (dtype == kF32) {
    uint64_t n;
    return mul_ok(rows, cols, &n) && mul_ok(n, 4, out);
  }
  uint64_t per_row;
  if (!mul_ok(cols / kQ8Block, kQ8BlockBytes, &per_row)) return false;
  return mul_ok(rows, per_row, out);
}

// Walks tensors in file order. Calls visit(offset) for each, in this order:
// tok_emb, per layer {attn_norm, wq, wk, wv, wo, ffn_norm, w1, w2, w3}, final_norm, output.
struct Walker {
  const ModelConfig& c;
  uint64_t cursor;
  bool ok = true;
  explicit Walker(const ModelConfig& cfg) : c(cfg), cursor(cfg.data_offset) {}

  uint64_t take(uint64_t bytes) {
    uint64_t start = 0;
    if (!ok) return 0;
    if (!align_up(cursor, kTensorAlign, &start) || !add_ok(start, bytes, &cursor)) {
      ok = false;
      return 0;
    }
    return start;
  }
  uint64_t mat(uint64_t rows, uint64_t cols) {
    uint64_t b;
    if (!matrix_bytes(c.dtype, rows, cols, &b)) {
      ok = false;
      return 0;
    }
    return take(b);
  }
  uint64_t vec(uint64_t n) {
    uint64_t b;
    if (!mul_ok(n, 4, &b)) {
      ok = false;
      return 0;
    }
    return take(b);
  }
};

bool finite_pos(float f) { return std::isfinite(f) && f > 0.0f; }

}  // namespace

ollm_status parse_header(const uint8_t* p, uint64_t size, ModelConfig* cfg) {
  if (!plat::is_little_endian()) return OLLM_ERR_UNSUPPORTED;
  if (size < 4) return OLLM_ERR_TRUNCATED;
  if (std::memcmp(p, "OLLM", 4) != 0) return OLLM_ERR_BAD_MAGIC;
  if (size < kHeaderBytes) return OLLM_ERR_TRUNCATED;
  if (load_u32_le(p + 4) != kFormatVersion) return OLLM_ERR_BAD_VERSION;
  ModelConfig c;
  c.dtype = load_u32_le(p + 8);
  c.vocab = load_u32_le(p + 12);
  c.dim = load_u32_le(p + 16);
  c.n_layers = load_u32_le(p + 20);
  c.n_heads = load_u32_le(p + 24);
  c.n_kv_heads = load_u32_le(p + 28);
  c.ffn_dim = load_u32_le(p + 32);
  c.n_ctx = load_u32_le(p + 36);
  const uint32_t theta_bits = load_u32_le(p + 40), eps_bits = load_u32_le(p + 44);
  std::memcpy(&c.rope_theta, &theta_bits, 4);
  std::memcpy(&c.norm_eps, &eps_bits, 4);
  c.n_merges = load_u32_le(p + 48);
  c.data_offset = static_cast<uint64_t>(load_u32_le(p + 56)) | (static_cast<uint64_t>(load_u32_le(p + 60)) << 32);

  if (c.dtype > kQ8_0) return OLLM_ERR_BAD_HEADER;
  if (c.vocab == 0 || c.vocab > kMaxVocab || c.dim == 0 || c.dim > kMaxDim || c.n_layers == 0 ||
      c.n_layers > kMaxLayers || c.n_heads == 0 || c.n_heads > kMaxHeads || c.n_kv_heads == 0 ||
      c.n_kv_heads > c.n_heads || c.ffn_dim == 0 || c.ffn_dim > kMaxFfn || c.n_ctx == 0 || c.n_ctx > kMaxCtx)
    return OLLM_ERR_BAD_HEADER;
  if (c.n_merges > kMaxVocab || c.vocab != 256u + c.n_merges) return OLLM_ERR_BAD_HEADER;
  if (c.dim % c.n_heads != 0 || c.n_heads % c.n_kv_heads != 0) return OLLM_ERR_BAD_HEADER;
  c.head_dim = c.dim / c.n_heads;
  if (c.head_dim % 2 != 0) return OLLM_ERR_BAD_HEADER;  // RoPE pairs
  c.kv_dim = c.n_kv_heads * c.head_dim;
  if (!finite_pos(c.rope_theta) || !finite_pos(c.norm_eps)) return OLLM_ERR_BAD_HEADER;
  if (c.dtype == kQ8_0 && (c.dim % kQ8Block != 0 || c.ffn_dim % kQ8Block != 0)) return OLLM_ERR_BAD_HEADER;
  if (load_u32_le(p + 52) != 0) return OLLM_ERR_BAD_HEADER;  // reserved
  uint64_t expect_off;
  if (!mul_ok(c.n_merges, 8, &expect_off) || !add_ok(expect_off, kHeaderBytes, &expect_off) ||
      !align_up(expect_off, kTensorAlign, &expect_off) || c.data_offset != expect_off)
    return OLLM_ERR_BAD_HEADER;
  *cfg = c;
  return OLLM_OK;
}

ollm_status compute_expected_size(const ModelConfig& c, uint64_t* total) {
  Walker w(c);
  w.mat(c.vocab, c.dim);
  for (uint32_t l = 0; l < c.n_layers; ++l) {
    w.vec(c.dim);
    w.mat(c.dim, c.dim);
    w.mat(c.kv_dim, c.dim);
    w.mat(c.kv_dim, c.dim);
    w.mat(c.dim, c.dim);
    w.vec(c.dim);
    w.mat(c.ffn_dim, c.dim);
    w.mat(c.dim, c.ffn_dim);
    w.mat(c.ffn_dim, c.dim);
  }
  w.vec(c.dim);
  w.mat(c.vocab, c.dim);
  if (!w.ok) return OLLM_ERR_TOO_LARGE;
  *total = w.cursor;
  return OLLM_OK;
}

Model::~Model() {
  plat::unmap(&map_);
  if (buf_ != nullptr) plat::aligned_free(buf_);
}

ollm_status Model::bind(const uint8_t* base, uint64_t size) {
  if (reinterpret_cast<uintptr_t>(base) % kTensorAlign != 0) return OLLM_ERR_INTERNAL;
  ollm_status st = parse_header(base, size, &cfg);
  if (st != OLLM_OK) return st;
  uint64_t expect = 0;
  st = compute_expected_size(cfg, &expect);
  if (st != OLLM_OK) return st;
  if (size < expect) return OLLM_ERR_TRUNCATED;
  if (size > expect) return OLLM_ERR_BAD_HEADER;  // trailing bytes: refuse to guess
  st = tok.init(base + kHeaderBytes, cfg.n_merges);
  if (st != OLLM_OK) return st;

  Walker w(cfg);
  auto M = [&](uint64_t r, uint64_t c) {
    Matrix m;
    m.rows = static_cast<uint32_t>(r);
    m.cols = static_cast<uint32_t>(c);
    m.dtype = cfg.dtype;
    m.data = base + w.mat(r, c);
    return m;
  };
  auto V = [&](uint64_t n) { return reinterpret_cast<const float*>(base + w.vec(n)); };
  tok_emb = M(cfg.vocab, cfg.dim);
  layers.assign(cfg.n_layers, LayerWeights{});
  for (auto& L : layers) {
    L.attn_norm = V(cfg.dim);
    L.wq = M(cfg.dim, cfg.dim);
    L.wk = M(cfg.kv_dim, cfg.dim);
    L.wv = M(cfg.kv_dim, cfg.dim);
    L.wo = M(cfg.dim, cfg.dim);
    L.ffn_norm = V(cfg.dim);
    L.w1 = M(cfg.ffn_dim, cfg.dim);
    L.w2 = M(cfg.dim, cfg.ffn_dim);
    L.w3 = M(cfg.ffn_dim, cfg.dim);
  }
  final_norm = V(cfg.dim);
  output = M(cfg.vocab, cfg.dim);
  if (!w.ok || w.cursor != expect) return OLLM_ERR_INTERNAL;
  file_size = size;
  return OLLM_OK;
}

ollm_status Model::load_memory(const void* data, uint64_t size, const ollm_load_options& o,
                               std::unique_ptr<Model>* out) {
  if (data == nullptr && size != 0) return OLLM_ERR_INVALID_ARG;
  const uint64_t cap = o.max_alloc_bytes ? o.max_alloc_bytes : (8ull << 30);
  if (size > cap) return OLLM_ERR_TOO_LARGE;
  std::unique_ptr<Model> m(new Model());
  m->buf_ = plat::aligned_alloc_bytes(64, static_cast<size_t>(size));
  if (m->buf_ == nullptr) return OLLM_ERR_OOM;
  if (size) std::memcpy(m->buf_, data, static_cast<size_t>(size));
  ollm_status st = m->bind(static_cast<const uint8_t*>(m->buf_), size);
  if (st != OLLM_OK) return st;
  m->mapped = false;
  *out = std::move(m);
  return OLLM_OK;
}

ollm_status Model::load_path(const std::string& path, const ollm_load_options& o, std::unique_ptr<Model>* out) {
  if (path.empty() || path.find('\0') != std::string::npos) return OLLM_ERR_INVALID_ARG;
  const uint64_t cap = o.max_alloc_bytes ? o.max_alloc_bytes : (8ull << 30);
  uint64_t size = 0;
  switch (plat::stat_file(path, &size)) {
    case plat::Status::Ok: break;
    default: return OLLM_ERR_IO;
  }
  if (size == 0) return OLLM_ERR_TRUNCATED;
  std::unique_ptr<Model> m(new Model());
  if (!(o.flags & OLLM_LOAD_NO_MMAP)) {
    const plat::Status ms = plat::map_file(path, &m->map_);
    if (ms == plat::Status::Ok) {
      ollm_status st = m->bind(m->map_.data, m->map_.size);
      if (st != OLLM_OK) return st;
      m->mapped = true;
      *out = std::move(m);
      return OLLM_OK;
    }
    if (ms == plat::Status::Empty) return OLLM_ERR_TRUNCATED;
    if (ms != plat::Status::MapFailed) return OLLM_ERR_IO;
    // MapFailed: fall through to buffered read.
  }
  if (size > cap) return OLLM_ERR_TOO_LARGE;
  std::FILE* f = plat::open_utf8(path, "rb");
  if (f == nullptr) return OLLM_ERR_IO;
  m->buf_ = plat::aligned_alloc_bytes(64, static_cast<size_t>(size));
  if (m->buf_ == nullptr) {
    std::fclose(f);
    return OLLM_ERR_OOM;
  }
  size_t got = std::fread(m->buf_, 1, static_cast<size_t>(size), f);
  std::fclose(f);
  if (got != size) return OLLM_ERR_IO;
  ollm_status st = m->bind(static_cast<const uint8_t*>(m->buf_), size);
  if (st != OLLM_OK) return st;
  m->mapped = false;
  *out = std::move(m);
  return OLLM_OK;
}

}  // namespace ollm
