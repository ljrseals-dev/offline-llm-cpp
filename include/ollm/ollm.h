/* ollm public C ABI (offline-llm-cpp v1.1).
 * - No exceptions cross this boundary; every call returns an ollm_status.
 * - Paths are UTF-8 on every OS.
 * - Nothing here prints to stdout/stderr.
 * - Little-endian hosts and 64-bit builds only. */
#ifndef OLLM_OLLM_H
#define OLLM_OLLM_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && !defined(OLLM_STATIC)
#  ifdef OLLM_BUILDING
#    define OLLM_API __declspec(dllexport)
#  else
#    define OLLM_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define OLLM_API __attribute__((visibility("default")))
#else
#  define OLLM_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define OLLM_API_VERSION 1u

typedef enum ollm_status {
  OLLM_OK = 0,
  OLLM_ERR_INVALID_ARG = 1,
  OLLM_ERR_IO = 2,              /* missing file, directory, unreadable */
  OLLM_ERR_BAD_MAGIC = 3,
  OLLM_ERR_BAD_VERSION = 4,     /* includes byte-swapped (big-endian) files */
  OLLM_ERR_TRUNCATED = 5,       /* file shorter than the header requires */
  OLLM_ERR_BAD_HEADER = 6,      /* inconsistent or out-of-range fields */
  OLLM_ERR_TOO_LARGE = 7,       /* exceeds a configured or built-in cap */
  OLLM_ERR_UNSUPPORTED = 8,     /* e.g. big-endian host */
  OLLM_ERR_OOM = 9,
  OLLM_ERR_BAD_TOKEN = 10,      /* token id outside [0, vocab) */
  OLLM_ERR_CTX_OVERFLOW = 11,   /* position would exceed n_ctx; state unchanged */
  OLLM_ERR_BUFFER_TOO_SMALL = 12,
  OLLM_ERR_INTERNAL = 13
} ollm_status;

typedef struct ollm_model ollm_model;
typedef struct ollm_context ollm_context;

enum { OLLM_LOAD_NO_MMAP = 1u };      /* always read into memory instead of mapping */
enum { OLLM_CTX_FORCE_SCALAR = 1u };  /* never use SIMD kernels */

typedef struct ollm_load_options {
  uint32_t flags;
  uint64_t max_alloc_bytes;           /* 0 = default (8 GiB). Caps buffered reads. */
} ollm_load_options;

typedef struct ollm_context_options {
  uint32_t n_threads;                 /* 0 = 1 */
  uint32_t flags;
  uint64_t max_alloc_bytes;           /* 0 = default (4 GiB). Caps KV cache + scratch. */
} ollm_context_options;

typedef struct ollm_model_info {
  uint32_t vocab, dim, n_layers, n_heads, n_kv_heads, ffn_dim, n_ctx;
  uint32_t dtype;                     /* 0 = f32, 1 = q8_0 */
  uint32_t is_mapped;                 /* 1 if weights are memory-mapped */
  uint64_t file_size;
} ollm_model_info;

OLLM_API uint32_t ollm_api_version(void);
OLLM_API const char* ollm_status_str(ollm_status s);

OLLM_API ollm_status ollm_load_model(const char* path_utf8, const ollm_load_options* opts,
                                     ollm_model** out);
OLLM_API ollm_status ollm_load_model_from_memory(const void* data, uint64_t size,
                                                 const ollm_load_options* opts,
                                                 ollm_model** out);
OLLM_API void ollm_model_free(ollm_model* m);
OLLM_API ollm_status ollm_model_get_info(const ollm_model* m, ollm_model_info* out);

/* If cap is too small: returns OLLM_ERR_BUFFER_TOO_SMALL and sets *n_out to the
 * required count. ids may be NULL when cap == 0 (size query). */
OLLM_API ollm_status ollm_tokenize(const ollm_model* m, const char* text, size_t len,
                                   int32_t* ids, size_t cap, size_t* n_out);
OLLM_API ollm_status ollm_detokenize(const ollm_model* m, const int32_t* ids, size_t n,
                                     char* out, size_t cap, size_t* n_out);

OLLM_API ollm_status ollm_context_new(const ollm_model* m, const ollm_context_options* opts,
                                      ollm_context** out);
OLLM_API void ollm_context_free(ollm_context* c);
OLLM_API ollm_status ollm_context_reset(ollm_context* c);
OLLM_API uint32_t ollm_context_pos(const ollm_context* c);
OLLM_API const char* ollm_context_kernel_name(const ollm_context* c);

/* Feed one token at the current position. logits (vocab floats) may be NULL to
 * skip the output projection. On error the context state is unchanged. */
OLLM_API ollm_status ollm_decode_step(ollm_context* c, int32_t token, float* logits);

#ifdef __cplusplus
}
#endif
#endif /* OLLM_OLLM_H */
