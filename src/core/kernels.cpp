#include "kernels.h"

#include <cstring>

#include "platform/platform.h"

namespace ollm {

float dot_f32_scalar(const float* a, const float* b, size_t n) {
  float s = 0.0f;
  for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}

float dot_q8_scalar(const uint8_t* row, const float* x, size_t cols) {
  float total = 0.0f;
  const size_t nb = cols / 32;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* blk = row + b * 36;
    float scale;
    std::memcpy(&scale, blk, 4);
    float acc = 0.0f;
    for (size_t j = 0; j < 32; ++j) acc += static_cast<float>(static_cast<int8_t>(blk[4 + j])) * x[b * 32 + j];
    total += scale * acc;
  }
  return total;
}

const KernelSet& kernels_scalar() {
  static const KernelSet k{"scalar", &dot_f32_scalar};
  return k;
}

const KernelSet* kernels_simd() {
#if defined(OLLM_HAVE_AVX2)
  static const KernelSet avx2{"avx2", &dot_f32_avx2};
  if (plat::cpu_features().avx2) return &avx2;
#endif
#if defined(OLLM_HAVE_NEON)
  static const KernelSet neon{"neon", &dot_f32_neon};
  if (plat::cpu_features().neon) return &neon;
#endif
  return nullptr;
}

}  // namespace ollm
