#include "engine.h"

#include <cmath>
#include <cstring>
#include <new>

namespace ollm {

namespace {
bool mul_ok(uint64_t a, uint64_t b, uint64_t* out) {
  if (a != 0 && b > UINT64_MAX / a) return false;
  *out = a * b;
  return true;
}

void rmsnorm(float* out, const float* x, const float* w, uint32_t n, float eps) {
  float ss = 0.0f;
  for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
  const float scale = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
  for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * scale * w[i];
}
}  // namespace

ollm_status Context::create(const Model& m, const ollm_context_options& o, std::unique_ptr<Context>* out) {
  const ModelConfig& c = m.cfg;
  const uint64_t cap = o.max_alloc_bytes ? o.max_alloc_bytes : (4ull << 30);
  // Total floats we are about to allocate (KV cache dominates), overflow-checked.
  uint64_t kv = 0, rope = 0, scratch = 0, bytes = 0;
  if (!mul_ok(c.n_layers, c.n_ctx, &kv) || !mul_ok(kv, c.kv_dim, &kv) || !mul_ok(kv, 2, &kv) ||
      !mul_ok(c.n_ctx, c.head_dim, &rope))
    return OLLM_ERR_TOO_LARGE;
  scratch = 6ull * c.dim + 2ull * c.kv_dim + 2ull * c.ffn_dim + c.n_ctx + c.vocab;
  if (!mul_ok(kv + rope + scratch, 4, &bytes) || bytes > cap) return OLLM_ERR_TOO_LARGE;

  unsigned threads = o.n_threads == 0 ? 1u : o.n_threads;
  if (threads > 256) threads = 256;
  std::unique_ptr<Context> ctx;
  try {
    ctx.reset(new Context(m, threads));
    const uint32_t half = c.head_dim / 2;
    ctx->kc_.assign(static_cast<size_t>(kv / 2), 0.0f);
    ctx->vc_.assign(static_cast<size_t>(kv / 2), 0.0f);
    ctx->rope_cos_.resize(static_cast<size_t>(c.n_ctx) * half);
    ctx->rope_sin_.resize(static_cast<size_t>(c.n_ctx) * half);
    for (uint32_t i = 0; i < half; ++i) {
      const double freq = std::pow(static_cast<double>(c.rope_theta), -2.0 * i / static_cast<double>(c.head_dim));
      for (uint32_t p = 0; p < c.n_ctx; ++p) {
        const double a = static_cast<double>(p) * freq;
        ctx->rope_cos_[static_cast<size_t>(p) * half + i] = static_cast<float>(std::cos(a));
        ctx->rope_sin_[static_cast<size_t>(p) * half + i] = static_cast<float>(std::sin(a));
      }
    }
    ctx->x_.resize(c.dim);
    ctx->xb_.resize(c.dim);
    ctx->q_.resize(c.dim);
    ctx->ao_.resize(c.dim);
    ctx->tmp_.resize(c.dim);
    ctx->k_buf_.resize(c.kv_dim);
    ctx->v_buf_.resize(c.kv_dim);
    ctx->att_.resize(c.n_ctx);
    ctx->h1_.resize(c.ffn_dim);
    ctx->h3_.resize(c.ffn_dim);
  } catch (const std::bad_alloc&) {
    return OLLM_ERR_OOM;
  } catch (const std::exception&) {  // std::system_error from thread creation
    return OLLM_ERR_OOM;
  }
  ctx->k_ = &kernels_scalar();
  if (!(o.flags & OLLM_CTX_FORCE_SCALAR)) {
    if (const KernelSet* s = kernels_simd()) ctx->k_ = s;
  }
  *out = std::move(ctx);
  return OLLM_OK;
}

void Context::dequant_row(const Matrix& w, uint32_t r, float* out) const {
  if (w.dtype == kF32) {
    std::memcpy(out, w.data + static_cast<uint64_t>(r) * w.cols * 4, static_cast<size_t>(w.cols) * 4);
    return;
  }
  const uint8_t* row = w.data + static_cast<uint64_t>(r) * (w.cols / kQ8Block) * kQ8BlockBytes;
  for (uint32_t b = 0; b < w.cols / kQ8Block; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * kQ8BlockBytes;
    float scale;
    std::memcpy(&scale, blk, 4);
    for (uint32_t j = 0; j < kQ8Block; ++j)
      out[b * kQ8Block + j] = scale * static_cast<float>(static_cast<int8_t>(blk[4 + j]));
  }
}

void Context::matvec(float* out, const Matrix& w, const float* x) {
  const uint64_t row_bytes = (w.dtype == kF32) ? static_cast<uint64_t>(w.cols) * 4
                                               : static_cast<uint64_t>(w.cols / kQ8Block) * kQ8BlockBytes;
  const DotF32Fn dot = k_->dot_f32;
  const unsigned n = pool_.size();
  auto work = [&](unsigned t) {
    // Each output row is computed by exactly one thread with the same code, so
    // results are bit-identical for any thread count.
    const uint32_t r0 = static_cast<uint32_t>(static_cast<uint64_t>(w.rows) * t / n);
    const uint32_t r1 = static_cast<uint32_t>(static_cast<uint64_t>(w.rows) * (t + 1) / n);
    for (uint32_t r = r0; r < r1; ++r) {
      const uint8_t* row = w.data + r * row_bytes;
      out[r] = (w.dtype == kF32) ? dot(reinterpret_cast<const float*>(row), x, w.cols) : dot_q8_scalar(row, x, w.cols);
    }
  };
  pool_.run(work);
}

ollm_status Context::step(int32_t token, float* logits_out) {
  const ModelConfig& c = m_.cfg;
  if (token < 0 || static_cast<uint32_t>(token) >= c.vocab) return OLLM_ERR_BAD_TOKEN;
  if (pos_ >= c.n_ctx) return OLLM_ERR_CTX_OVERFLOW;

  const uint32_t hd = c.head_dim, half = hd / 2, group = c.n_heads / c.n_kv_heads;
  const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(hd));
  float* x = x_.data();
  dequant_row(m_.tok_emb, static_cast<uint32_t>(token), x);

  auto rope = [&](float* v, uint32_t heads) {
    const float* cs = &rope_cos_[static_cast<size_t>(pos_) * half];
    const float* sn = &rope_sin_[static_cast<size_t>(pos_) * half];
    for (uint32_t h = 0; h < heads; ++h) {
      float* p = v + static_cast<size_t>(h) * hd;
      for (uint32_t i = 0; i < half; ++i) {
        const float a = p[2 * i], b = p[2 * i + 1];
        p[2 * i] = a * cs[i] - b * sn[i];
        p[2 * i + 1] = a * sn[i] + b * cs[i];
      }
    }
  };

  for (uint32_t l = 0; l < c.n_layers; ++l) {
    const LayerWeights& L = m_.layers[l];
    rmsnorm(xb_.data(), x, L.attn_norm, c.dim, c.norm_eps);
    matvec(q_.data(), L.wq, xb_.data());
    matvec(k_buf_.data(), L.wk, xb_.data());
    matvec(v_buf_.data(), L.wv, xb_.data());
    rope(q_.data(), c.n_heads);
    rope(k_buf_.data(), c.n_kv_heads);

    const size_t layer_base = static_cast<size_t>(l) * c.n_ctx * c.kv_dim;
    std::memcpy(&kc_[layer_base + static_cast<size_t>(pos_) * c.kv_dim], k_buf_.data(), sizeof(float) * c.kv_dim);
    std::memcpy(&vc_[layer_base + static_cast<size_t>(pos_) * c.kv_dim], v_buf_.data(), sizeof(float) * c.kv_dim);

    for (uint32_t h = 0; h < c.n_heads; ++h) {
      const uint32_t kvh = h / group;
      const float* qh = &q_[static_cast<size_t>(h) * hd];
      float* sc = att_.data();
      float mx = -INFINITY;
      for (uint32_t t = 0; t <= pos_; ++t) {
        const float* kt = &kc_[layer_base + static_cast<size_t>(t) * c.kv_dim + static_cast<size_t>(kvh) * hd];
        sc[t] = k_->dot_f32(qh, kt, hd) * inv_sqrt;
        if (sc[t] > mx) mx = sc[t];
      }
      float sum = 0.0f;
      for (uint32_t t = 0; t <= pos_; ++t) {
        sc[t] = std::exp(sc[t] - mx);
        sum += sc[t];
      }
      float* oh = &ao_[static_cast<size_t>(h) * hd];
      for (uint32_t i = 0; i < hd; ++i) oh[i] = 0.0f;
      for (uint32_t t = 0; t <= pos_; ++t) {
        const float p = sc[t] / sum;
        const float* vt = &vc_[layer_base + static_cast<size_t>(t) * c.kv_dim + static_cast<size_t>(kvh) * hd];
        for (uint32_t i = 0; i < hd; ++i) oh[i] += p * vt[i];
      }
    }
    matvec(tmp_.data(), L.wo, ao_.data());
    for (uint32_t i = 0; i < c.dim; ++i) x[i] += tmp_[i];

    rmsnorm(xb_.data(), x, L.ffn_norm, c.dim, c.norm_eps);
    matvec(h1_.data(), L.w1, xb_.data());
    matvec(h3_.data(), L.w3, xb_.data());
    for (uint32_t i = 0; i < c.ffn_dim; ++i) {
      const float a = h1_[i];
      h1_[i] = (a / (1.0f + std::exp(-a))) * h3_[i];
    }
    matvec(tmp_.data(), L.w2, h1_.data());
    for (uint32_t i = 0; i < c.dim; ++i) x[i] += tmp_[i];
  }
  if (logits_out != nullptr) {
    rmsnorm(xb_.data(), x, m_.final_norm, c.dim, c.norm_eps);
    matvec(logits_out, m_.output, xb_.data());
  }
  ++pos_;
  return OLLM_OK;
}

}  // namespace ollm
