#include "kernels.h"
#if defined(OLLM_HAVE_AVX2)
#include <immintrin.h>
namespace ollm {
float dot_f32_avx2(const float* a, const float* b, size_t n) {
  __m256 acc = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 8 <= n; i += 8)
    acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
  float t[8];
  _mm256_storeu_ps(t, acc);
  float s = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}
}  // namespace ollm
#endif
