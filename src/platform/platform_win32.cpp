// Windows implementation. NOTE: written to the Win32 docs; compile-verified only
// on a Windows runner (not on the Linux machine this was authored on).
#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#  define NOMINMAX
#endif
#include "platform.h"

#include <fcntl.h>
#include <io.h>
#include <shellapi.h>
#include <windows.h>

namespace ollm {
namespace plat {

// UTF-8 -> wide, with the \\?\ prefix for long absolute paths (>= 240 chars).
static bool widen(const std::string& utf8, std::wstring* out) {
  out->clear();
  if (utf8.empty()) return false;
  int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
  if (n <= 0) return false;
  std::wstring w(static_cast<size_t>(n), L'\0');
  MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), static_cast<int>(utf8.size()), &w[0], n);
  if (w.rfind(L"\\\\?\\", 0) == 0) {
    *out = w;
    return true;
  }
  DWORD need = GetFullPathNameW(w.c_str(), 0, nullptr, nullptr);
  if (need == 0) return false;
  std::wstring full(need, L'\0');
  DWORD got = GetFullPathNameW(w.c_str(), need, &full[0], nullptr);
  if (got == 0 || got >= need) return false;
  full.resize(got);
  if (full.size() >= 240) {
    if (full.rfind(L"\\\\", 0) == 0) full = L"\\\\?\\UNC\\" + full.substr(2);
    else full = L"\\\\?\\" + full;
  }
  *out = full;
  return true;
}

static Status classify_error(DWORD e) {
  return (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) ? Status::NotFound : Status::Io;
}

Status stat_file(const std::string& path, uint64_t* size) {
  std::wstring w;
  if (!widen(path, &w)) return Status::Io;
  WIN32_FILE_ATTRIBUTE_DATA d;
  if (!GetFileAttributesExW(w.c_str(), GetFileExInfoStandard, &d)) return classify_error(GetLastError());
  if (d.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) return Status::NotRegular;
  *size = (static_cast<uint64_t>(d.nFileSizeHigh) << 32) | d.nFileSizeLow;
  return Status::Ok;
}

Status map_file(const std::string& path, MappedFile* out) {
  *out = MappedFile{};
  if (debug_fail_map()) return Status::MapFailed;
  std::wstring w;
  if (!widen(path, &w)) return Status::Io;
  HANDLE f = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
  if (f == INVALID_HANDLE_VALUE) return classify_error(GetLastError());
  BY_HANDLE_FILE_INFORMATION info;
  if (!GetFileInformationByHandle(f, &info)) {
    CloseHandle(f);
    return Status::Io;
  }
  if (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
    CloseHandle(f);
    return Status::NotRegular;
  }
  const uint64_t size = (static_cast<uint64_t>(info.nFileSizeHigh) << 32) | info.nFileSizeLow;
  if (size == 0) {
    CloseHandle(f);
    return Status::Empty;
  }
  HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
  CloseHandle(f);
  if (m == nullptr) return Status::MapFailed;
  void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
  if (p == nullptr) {
    CloseHandle(m);
    return Status::MapFailed;
  }
  out->data = static_cast<const uint8_t*>(p);
  out->size = size;
  out->h0 = p;
  out->h1 = m;
  return Status::Ok;
}

void unmap(MappedFile* m) {
  if (m->h0 != nullptr) UnmapViewOfFile(m->h0);
  if (m->h1 != nullptr) CloseHandle(static_cast<HANDLE>(m->h1));
  *m = MappedFile{};
}

std::FILE* open_utf8(const std::string& path, const char* mode) {
  std::wstring w;
  if (!widen(path, &w)) return nullptr;
  std::wstring wm;
  for (const char* c = mode; *c; ++c) wm.push_back(static_cast<wchar_t>(*c));
  return _wfopen(w.c_str(), wm.c_str());
}
int seek64(std::FILE* f, int64_t off, int whence) { return _fseeki64(f, off, whence); }
int64_t tell64(std::FILE* f) { return _ftelli64(f); }

void set_binary_stdio() {
  _setmode(_fileno(stdin), _O_BINARY);
  _setmode(_fileno(stdout), _O_BINARY);
  _setmode(_fileno(stderr), _O_BINARY);
}

std::vector<std::string> utf8_args(int, char**) {
  std::vector<std::string> v;
  int n = 0;
  LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &n);
  if (wargv == nullptr) return v;
  for (int i = 0; i < n; ++i) {
    int len = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
    std::string s(len > 0 ? static_cast<size_t>(len - 1) : 0, '\0');
    if (len > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, &s[0], len, nullptr, nullptr);
    v.push_back(s);
  }
  LocalFree(wargv);
  return v;
}

}  // namespace plat
}  // namespace ollm
