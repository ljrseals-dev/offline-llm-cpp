// Linux + macOS implementation.
#include "platform.h"

#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ollm {
namespace plat {

Status stat_file(const std::string& path, uint64_t* size) {
  struct stat st;
  if (::stat(path.c_str(), &st) != 0) {
    return (errno == ENOENT || errno == ENOTDIR) ? Status::NotFound : Status::Io;
  }
  if (!S_ISREG(st.st_mode)) return Status::NotRegular;
  *size = static_cast<uint64_t>(st.st_size);
  return Status::Ok;
}

Status map_file(const std::string& path, MappedFile* out) {
  *out = MappedFile{};
  if (debug_fail_map()) return Status::MapFailed;
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return (errno == ENOENT || errno == ENOTDIR) ? Status::NotFound : Status::Io;
  struct stat st;
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    return Status::Io;
  }
  if (!S_ISREG(st.st_mode)) {
    ::close(fd);
    return Status::NotRegular;
  }
  if (st.st_size <= 0) {
    ::close(fd);
    return Status::Empty;
  }
  void* p = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (p == MAP_FAILED) return Status::MapFailed;
  out->data = static_cast<const uint8_t*>(p);
  out->size = static_cast<uint64_t>(st.st_size);
  out->h0 = p;
  return Status::Ok;
}

void unmap(MappedFile* m) {
  if (m->h0 != nullptr) ::munmap(m->h0, static_cast<size_t>(m->size));
  *m = MappedFile{};
}

std::FILE* open_utf8(const std::string& path, const char* mode) { return std::fopen(path.c_str(), mode); }
int seek64(std::FILE* f, int64_t off, int whence) { return ::fseeko(f, static_cast<off_t>(off), whence); }
int64_t tell64(std::FILE* f) { return static_cast<int64_t>(::ftello(f)); }

void set_binary_stdio() {}

std::vector<std::string> utf8_args(int argc, char** argv) {
  std::vector<std::string> v;
  for (int i = 0; i < argc; ++i) v.emplace_back(argv[i]);
  return v;
}

}  // namespace plat
}  // namespace ollm
