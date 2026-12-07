#pragma once
#include <cstddef>
#include <cstdint>

namespace ollm {

using DotF32Fn = float (*)(const float* a, const float* b, size_t n);

struct KernelSet {
  const char* name;
  DotF32Fn dot_f32;
};

float dot_f32_scalar(const float* a, const float* b, size_t n);
// One q8_0 row (cols/32 blocks of {f32 scale, 32 x int8}) dot x. Scalar only.
float dot_q8_scalar(const uint8_t* row, const float* x, size_t cols);

const KernelSet& kernels_scalar();
// Best SIMD set usable on THIS cpu with THIS build, or nullptr.
const KernelSet* kernels_simd();

#if defined(OLLM_HAVE_AVX2)
float dot_f32_avx2(const float* a, const float* b, size_t n);
#endif
#if defined(OLLM_HAVE_NEON)
float dot_f32_neon(const float* a, const float* b, size_t n);
#endif

}  // namespace ollm
