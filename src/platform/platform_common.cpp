#include "platform.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(_WIN32)
#  include <malloc.h>
#endif
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#  include <intrin.h>
#endif

namespace ollm {
namespace plat {

static std::atomic<bool> g_fail_map{false};
static std::atomic<uint64_t> g_max_alloc{0};

void debug_set_fail_map(bool fail) { g_fail_map.store(fail); }
bool debug_fail_map() { return g_fail_map.load(); }
uint64_t debug_max_single_alloc() { return g_max_alloc.load(); }
void debug_reset_alloc_stats() { g_max_alloc.store(0); }

unsigned thread_count() {
  unsigned n = std::thread::hardware_concurrency();
  return n == 0 ? 1u : n;
}

void* aligned_alloc_bytes(size_t alignment, size_t n) {
  if (n == 0) n = 1;
  uint64_t prev = g_max_alloc.load();
  while (prev < n && !g_max_alloc.compare_exchange_weak(prev, n)) {
  }
#if defined(_WIN32)
  return _aligned_malloc(n, alignment);
#else
  void* p = nullptr;
  if (posix_memalign(&p, alignment < sizeof(void*) ? sizeof(void*) : alignment, n) != 0) return nullptr;
  return p;
#endif
}

void aligned_free(void* p) {
#if defined(_WIN32)
  _aligned_free(p);
#else
  std::free(p);
#endif
}

uint64_t now_ns() {
  using namespace std::chrono;
  return static_cast<uint64_t>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

bool is_little_endian() {
  const uint32_t one = 1;
  unsigned char b[4];
  std::memcpy(b, &one, 4);
  return b[0] == 1;
}

const char* os_name() {
#if defined(_WIN32)
  return "windows";
#elif defined(__APPLE__)
  return "macos";
#elif defined(__linux__)
  return "linux";
#else
  return "unknown";
#endif
}

const char* arch_name() {
#if defined(__x86_64__) || defined(_M_X64)
  return "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
  return "arm64";
#elif defined(__riscv)
  return "riscv";
#else
  return "unknown";
#endif
}

CpuFeatures cpu_features() {
  CpuFeatures f;
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  int r[4];
  __cpuid(r, 0);
  if (r[0] >= 7) {
    __cpuid(r, 1);
    const bool osxsave = ((r[2] >> 27) & 1) != 0;
    const bool avx = ((r[2] >> 28) & 1) != 0;
    if (osxsave && avx) {
      const unsigned long long xcr0 = _xgetbv(0);
      if ((xcr0 & 6) == 6) {
        __cpuidex(r, 7, 0);
        f.avx2 = ((r[1] >> 5) & 1) != 0;
        f.avx512f = ((r[1] >> 16) & 1) != 0 && (xcr0 & 0xE0) == 0xE0;
      }
    }
  }
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
  __builtin_cpu_init();
  f.avx2 = __builtin_cpu_supports("avx2") != 0;
  f.avx512f = __builtin_cpu_supports("avx512f") != 0;
#elif defined(__aarch64__) || defined(_M_ARM64)
  f.neon = true;  // mandatory on AArch64
#endif
  return f;
}

}  // namespace plat
}  // namespace ollm
