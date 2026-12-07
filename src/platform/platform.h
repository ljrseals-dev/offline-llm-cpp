// The ONLY place OS-specific code may live (invariant X4).
// Core code includes this header and nothing OS-specific.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace ollm {
namespace plat {

enum class Status { Ok, NotFound, Io, NotRegular, Empty, MapFailed };

struct MappedFile {
  const uint8_t* data = nullptr;
  uint64_t size = 0;
  void* h0 = nullptr;  // OS handles (opaque)
  void* h1 = nullptr;
};

// File metadata. Fails with NotFound / NotRegular / Io.
Status stat_file(const std::string& path_utf8, uint64_t* size);
// Read-only mapping. Fails with MapFailed (caller falls back to buffered read), Empty, ...
Status map_file(const std::string& path_utf8, MappedFile* out);
void unmap(MappedFile* m);

std::FILE* open_utf8(const std::string& path_utf8, const char* mode);
int seek64(std::FILE* f, int64_t offset, int whence);
int64_t tell64(std::FILE* f);

unsigned thread_count();
void* aligned_alloc_bytes(size_t alignment, size_t n);  // nullptr on failure
void aligned_free(void* p);
uint64_t now_ns();
void set_binary_stdio();  // stdin/stdout/stderr -> binary, "\n" only
std::vector<std::string> utf8_args(int argc, char** argv);

struct CpuFeatures {
  bool avx2 = false;
  bool avx512f = false;
  bool neon = false;
};
CpuFeatures cpu_features();

bool is_little_endian();
const char* os_name();
const char* arch_name();

// Test hooks.
void debug_set_fail_map(bool fail);
bool debug_fail_map();
uint64_t debug_max_single_alloc();
void debug_reset_alloc_stats();

}  // namespace plat
}  // namespace ollm
