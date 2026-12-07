// NOTE: not compiled or run on the Linux x86 machine this was authored on.
#include "kernels.h"
#if defined(OLLM_HAVE_NEON)
#include <arm_neon.h>
namespace ollm {
float dot_f32_neon(const float* a, const float* b, size_t n) {
  float32x4_t acc = vdupq_n_f32(0.0f);
  size_t i = 0;
  for (; i + 4 <= n; i += 4) acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
  float s = vaddvq_f32(acc);
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}
}  // namespace ollm
#endif
