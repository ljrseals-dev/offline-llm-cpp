// Tracks the largest single operator-new request so hostile-input tests can
// assert "no allocation above the cap".
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <new>

static std::atomic<uint64_t> g_max_new{0};

uint64_t ollm_test_max_new() { return g_max_new.load(); }
void ollm_test_reset_new() { g_max_new.store(0); }

static void* tracked(std::size_t n) {
  uint64_t prev = g_max_new.load();
  while (prev < n && !g_max_new.compare_exchange_weak(prev, n)) {
  }
  void* p = std::malloc(n ? n : 1);
  if (!p) throw std::bad_alloc();
  return p;
}

void* operator new(std::size_t n) { return tracked(n); }
void* operator new[](std::size_t n) { return tracked(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
