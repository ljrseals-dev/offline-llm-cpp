#include <cstring>
#include <new>

#include "core/engine.h"
#include "core/model.h"
#include "ollm/ollm.h"

struct ollm_model {
  std::unique_ptr<ollm::Model> m;
};
struct ollm_context {
  std::unique_ptr<ollm::Context> c;
};

// Every entry point converts exceptions to status codes (no throw across the ABI).
#define OLLM_GUARD_BEGIN try {
#define OLLM_GUARD_END                       \
  }                                          \
  catch (const std::bad_alloc&) {            \
    return OLLM_ERR_OOM;                     \
  }                                          \
  catch (...) {                              \
    return OLLM_ERR_INTERNAL;                \
  }

extern "C" {

uint32_t ollm_api_version(void) { return OLLM_API_VERSION; }

const char* ollm_status_str(ollm_status s) {
  switch (s) {
    case OLLM_OK: return "ok";
    case OLLM_ERR_INVALID_ARG: return "invalid argument";
    case OLLM_ERR_IO: return "i/o error";
    case OLLM_ERR_BAD_MAGIC: return "bad magic";
    case OLLM_ERR_BAD_VERSION: return "bad version";
    case OLLM_ERR_TRUNCATED: return "truncated file";
    case OLLM_ERR_BAD_HEADER: return "bad header";
    case OLLM_ERR_TOO_LARGE: return "too large";
    case OLLM_ERR_UNSUPPORTED: return "unsupported";
    case OLLM_ERR_OOM: return "out of memory";
    case OLLM_ERR_BAD_TOKEN: return "bad token";
    case OLLM_ERR_CTX_OVERFLOW: return "context overflow";
    case OLLM_ERR_BUFFER_TOO_SMALL: return "buffer too small";
    case OLLM_ERR_INTERNAL: return "internal error";
  }
  return "unknown";
}

ollm_status ollm_load_model(const char* path, const ollm_load_options* opts, ollm_model** out) {
  if (path == nullptr || out == nullptr) return OLLM_ERR_INVALID_ARG;
  *out = nullptr;
  OLLM_GUARD_BEGIN
  ollm_load_options o{};
  if (opts) o = *opts;
  std::unique_ptr<ollm::Model> m;
  ollm_status st = ollm::Model::load_path(path, o, &m);
  if (st != OLLM_OK) return st;
  *out = new ollm_model{std::move(m)};
  return OLLM_OK;
  OLLM_GUARD_END
}

ollm_status ollm_load_model_from_memory(const void* data, uint64_t size, const ollm_load_options* opts,
                                        ollm_model** out) {
  if (out == nullptr) return OLLM_ERR_INVALID_ARG;
  *out = nullptr;
  OLLM_GUARD_BEGIN
  ollm_load_options o{};
  if (opts) o = *opts;
  std::unique_ptr<ollm::Model> m;
  ollm_status st = ollm::Model::load_memory(data, size, o, &m);
  if (st != OLLM_OK) return st;
  *out = new ollm_model{std::move(m)};
  return OLLM_OK;
  OLLM_GUARD_END
}

void ollm_model_free(ollm_model* m) { delete m; }

ollm_status ollm_model_get_info(const ollm_model* m, ollm_model_info* out) {
  if (m == nullptr || out == nullptr) return OLLM_ERR_INVALID_ARG;
  const auto& c = m->m->cfg;
  out->vocab = c.vocab;
  out->dim = c.dim;
  out->n_layers = c.n_layers;
  out->n_heads = c.n_heads;
  out->n_kv_heads = c.n_kv_heads;
  out->ffn_dim = c.ffn_dim;
  out->n_ctx = c.n_ctx;
  out->dtype = c.dtype;
  out->is_mapped = m->m->mapped ? 1u : 0u;
  out->file_size = m->m->file_size;
  return OLLM_OK;
}

ollm_status ollm_tokenize(const ollm_model* m, const char* text, size_t len, int32_t* ids, size_t cap,
                          size_t* n_out) {
  if (m == nullptr || n_out == nullptr || (text == nullptr && len != 0) || (ids == nullptr && cap != 0))
    return OLLM_ERR_INVALID_ARG;
  OLLM_GUARD_BEGIN
  std::vector<int32_t> v;
  m->m->tok.encode(reinterpret_cast<const uint8_t*>(text), len, &v);
  *n_out = v.size();
  if (v.size() > cap) return OLLM_ERR_BUFFER_TOO_SMALL;
  if (!v.empty()) std::memcpy(ids, v.data(), v.size() * sizeof(int32_t));
  return OLLM_OK;
  OLLM_GUARD_END
}

ollm_status ollm_detokenize(const ollm_model* m, const int32_t* ids, size_t n, char* out, size_t cap,
                            size_t* n_out) {
  if (m == nullptr || n_out == nullptr || (ids == nullptr && n != 0) || (out == nullptr && cap != 0))
    return OLLM_ERR_INVALID_ARG;
  OLLM_GUARD_BEGIN
  ollm_status st;
  const size_t need = m->m->tok.decoded_size(ids, n, &st);
  if (st != OLLM_OK) return st;
  *n_out = need;
  if (need > cap) return OLLM_ERR_BUFFER_TOO_SMALL;
  std::vector<uint8_t> v;
  st = m->m->tok.decode(ids, n, &v);
  if (st != OLLM_OK) return st;
  if (!v.empty()) std::memcpy(out, v.data(), v.size());
  return OLLM_OK;
  OLLM_GUARD_END
}

ollm_status ollm_context_new(const ollm_model* m, const ollm_context_options* opts, ollm_context** out) {
  if (m == nullptr || out == nullptr) return OLLM_ERR_INVALID_ARG;
  *out = nullptr;
  OLLM_GUARD_BEGIN
  ollm_context_options o{};
  if (opts) o = *opts;
  std::unique_ptr<ollm::Context> c;
  ollm_status st = ollm::Context::create(*m->m, o, &c);
  if (st != OLLM_OK) return st;
  *out = new ollm_context{std::move(c)};
  return OLLM_OK;
  OLLM_GUARD_END
}

void ollm_context_free(ollm_context* c) { delete c; }

ollm_status ollm_context_reset(ollm_context* c) {
  if (c == nullptr) return OLLM_ERR_INVALID_ARG;
  c->c->reset();
  return OLLM_OK;
}

uint32_t ollm_context_pos(const ollm_context* c) { return c ? c->c->pos() : 0; }
const char* ollm_context_kernel_name(const ollm_context* c) { return c ? c->c->kernel_name() : ""; }

ollm_status ollm_decode_step(ollm_context* c, int32_t token, float* logits) {
  if (c == nullptr) return OLLM_ERR_INVALID_ARG;
  OLLM_GUARD_BEGIN
  return c->c->step(token, logits);
  OLLM_GUARD_END
}

}  // extern "C"
