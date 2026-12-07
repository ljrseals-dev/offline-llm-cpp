// CLI front end: the only place that prints.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "ollm/ollm.h"
#include "platform/platform.h"

#ifndef OLLM_COMPILER_ID
#  define OLLM_COMPILER_ID "unknown"
#endif
#include <cstddef>
#if defined(_LIBCPP_VERSION)
#  define OLLM_STDLIB_ID "libc++"
#elif defined(__GLIBCXX__)
#  define OLLM_STDLIB_ID "libstdc++"
#elif defined(_MSVC_STL_VERSION)
#  define OLLM_STDLIB_ID "msvc-stl"
#else
#  define OLLM_STDLIB_ID "unknown"
#endif

namespace {

int fail(const char* what, ollm_status st) {
  std::fprintf(stderr, "error: %s: %s\n", what, ollm_status_str(st));
  return 2;
}

void usage() {
  std::fputs(
      "usage:\n"
      "  ollm platform\n"
      "  ollm info <model>\n"
      "  ollm tokenize <model> (--text <utf8> | --hex <hexbytes> | --file <path>)\n"
      "  ollm detok <model> <id>...        (raw bytes to stdout)\n"
      "  ollm gen <model> (--text <t> | --ids \"1 2 3\") [-n N] [-t threads] [--scalar]\n"
      "  ollm bench <model> [--prompt N] [--gen N] [--reps N] [-t threads] [--scalar]\n"
      "  ollm ppl <model> <textfile> [-t threads]\n",
      stderr);
}

bool hex_decode(const std::string& h, std::string* out) {
  if (h.size() % 2) return false;
  out->clear();
  for (size_t i = 0; i < h.size(); i += 2) {
    unsigned v = 0;
    for (int k = 0; k < 2; ++k) {
      char c = h[i + static_cast<size_t>(k)];
      unsigned d = (c >= '0' && c <= '9') ? c - '0' : (c >= 'a' && c <= 'f') ? c - 'a' + 10 : (c >= 'A' && c <= 'F') ? c - 'A' + 10 : 99;
      if (d > 15) return false;
      v = v * 16 + d;
    }
    out->push_back(static_cast<char>(v));
  }
  return true;
}

bool read_file(const std::string& path, std::string* out) {
  std::FILE* f = ollm::plat::open_utf8(path, "rb");
  if (!f) return false;
  char buf[65536];
  size_t n;
  out->clear();
  while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out->append(buf, n);
  std::fclose(f);
  return true;
}

struct Opts {
  std::string text, hex, file, ids;
  bool have_text = false, have_hex = false, have_file = false, have_ids = false, scalar = false;
  unsigned n = 16, threads = 1, prompt = 8, gen = 32, reps = 1;
};

int argmax(const float* v, uint32_t n) {
  int b = 0;
  for (uint32_t i = 1; i < n; ++i)
    if (v[i] > v[b]) b = static_cast<int>(i);
  return b;
}

bool parse_opts(const std::vector<std::string>& a, size_t from, Opts* o) {
  for (size_t i = from; i < a.size(); ++i) {
    const std::string& k = a[i];
    auto need = [&](std::string* dst) { if (i + 1 >= a.size()) return false; *dst = a[++i]; return true; };
    std::string v;
    if (k == "--text") { if (!need(&o->text)) return false; o->have_text = true; }
    else if (k == "--hex") { if (!need(&o->hex)) return false; o->have_hex = true; }
    else if (k == "--file") { if (!need(&o->file)) return false; o->have_file = true; }
    else if (k == "--ids") { if (!need(&o->ids)) return false; o->have_ids = true; }
    else if (k == "--scalar") o->scalar = true;
    else if (k == "-n") { if (!need(&v)) return false; o->n = static_cast<unsigned>(std::strtoul(v.c_str(), nullptr, 10)); }
    else if (k == "-t") { if (!need(&v)) return false; o->threads = static_cast<unsigned>(std::strtoul(v.c_str(), nullptr, 10)); }
    else if (k == "--prompt") { if (!need(&v)) return false; o->prompt = static_cast<unsigned>(std::strtoul(v.c_str(), nullptr, 10)); }
    else if (k == "--reps") { if (!need(&v)) return false; o->reps = static_cast<unsigned>(std::strtoul(v.c_str(), nullptr, 10)); }
    else if (k == "--gen") { if (!need(&v)) return false; o->gen = static_cast<unsigned>(std::strtoul(v.c_str(), nullptr, 10)); }
    else return false;
  }
  return true;
}

bool get_text(const Opts& o, std::string* text) {
  if (o.have_text) { *text = o.text; return true; }
  if (o.have_hex) return hex_decode(o.hex, text);
  if (o.have_file) return read_file(o.file, text);
  return false;
}

void print_ids(const std::vector<int32_t>& ids) {
  for (size_t i = 0; i < ids.size(); ++i) std::printf(i ? " %d" : "%d", ids[i]);
  std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
  ollm::plat::set_binary_stdio();
  const std::vector<std::string> a = ollm::plat::utf8_args(argc, argv);
  if (a.size() < 2) { usage(); return 1; }
  const std::string& cmd = a[1];

  if (cmd == "platform") {
    const auto f = ollm::plat::cpu_features();
    std::printf("{\"os\":\"%s\",\"arch\":\"%s\",\"compiler\":\"%s\",\"std_lib\":\"%s\",\"endianness\":\"%s\",\"simd\":[",
                ollm::plat::os_name(), ollm::plat::arch_name(), OLLM_COMPILER_ID, OLLM_STDLIB_ID,
                ollm::plat::is_little_endian() ? "little" : "big");
    bool first = true;
    auto add = [&](bool on, const char* n) { if (on) { std::printf("%s\"%s\"", first ? "" : ",", n); first = false; } };
    add(f.avx2, "avx2"); add(f.avx512f, "avx512f"); add(f.neon, "neon");
    std::printf("],\"threads\":%u}\n", ollm::plat::thread_count());
    return 0;
  }
  if (a.size() < 3) { usage(); return 1; }

  ollm_model* m = nullptr;
  ollm_status st = ollm_load_model(a[2].c_str(), nullptr, &m);
  if (st != OLLM_OK) return fail("load_model", st);
  ollm_model_info info;
  ollm_model_get_info(m, &info);
  int rc = 0;

  if (cmd == "info") {
    std::printf("{\"vocab\":%u,\"dim\":%u,\"n_layers\":%u,\"n_heads\":%u,\"n_kv_heads\":%u,\"ffn_dim\":%u,"
                "\"n_ctx\":%u,\"dtype\":\"%s\",\"mapped\":%u,\"file_size\":%llu}\n",
                info.vocab, info.dim, info.n_layers, info.n_heads, info.n_kv_heads, info.ffn_dim, info.n_ctx,
                info.dtype == 0 ? "f32" : "q8_0", info.is_mapped, static_cast<unsigned long long>(info.file_size));
  } else if (cmd == "tokenize" || cmd == "gen") {
    Opts o;
    if (!parse_opts(a, 3, &o)) { usage(); ollm_model_free(m); return 1; }
    std::vector<int32_t> ids;
    if (o.have_ids) {
      size_t pos = 0;
      while (pos < o.ids.size()) {
        char* end = nullptr;
        int64_t v = std::strtoll(o.ids.c_str() + pos, &end, 10);
        if (end == o.ids.c_str() + pos) break;
        ids.push_back(static_cast<int32_t>(v));
        pos = static_cast<size_t>(end - o.ids.c_str());
      }
    } else {
      std::string text;
      if (!get_text(o, &text)) { usage(); ollm_model_free(m); return 1; }
      size_t n = 0;
      st = ollm_tokenize(m, text.data(), text.size(), nullptr, 0, &n);
      if (st != OLLM_OK && st != OLLM_ERR_BUFFER_TOO_SMALL) { ollm_model_free(m); return fail("tokenize", st); }
      ids.resize(n);
      st = ollm_tokenize(m, text.data(), text.size(), ids.data(), ids.size(), &n);
      if (st != OLLM_OK) { ollm_model_free(m); return fail("tokenize", st); }
    }
    if (cmd == "tokenize") {
      print_ids(ids);
    } else {
      ollm_context_options co{};
      co.n_threads = o.threads;
      co.flags = o.scalar ? OLLM_CTX_FORCE_SCALAR : 0;
      ollm_context* ctx = nullptr;
      st = ollm_context_new(m, &co, &ctx);
      if (st != OLLM_OK) { ollm_model_free(m); return fail("context_new", st); }
      std::vector<float> logits(info.vocab);
      std::vector<int32_t> out;
      st = OLLM_OK;
      if (ids.empty()) st = OLLM_ERR_INVALID_ARG;
      for (size_t i = 0; st == OLLM_OK && i < ids.size(); ++i) st = ollm_decode_step(ctx, ids[i], logits.data());
      for (unsigned g = 0; st == OLLM_OK && g < o.n; ++g) {
        int32_t next = argmax(logits.data(), info.vocab);
        out.push_back(next);
        if (g + 1 < o.n) st = ollm_decode_step(ctx, next, logits.data());
      }
      if (st != OLLM_OK) rc = fail("generate", st);
      else print_ids(out);
      ollm_context_free(ctx);
    }
  } else if (cmd == "detok") {
    std::vector<int32_t> ids;
    for (size_t i = 3; i < a.size(); ++i) ids.push_back(static_cast<int32_t>(std::strtoll(a[i].c_str(), nullptr, 10)));
    size_t n = 0;
    st = ollm_detokenize(m, ids.data(), ids.size(), nullptr, 0, &n);
    if (st != OLLM_OK && st != OLLM_ERR_BUFFER_TOO_SMALL) { ollm_model_free(m); return fail("detokenize", st); }
    std::vector<char> buf(n);
    st = ollm_detokenize(m, ids.data(), ids.size(), buf.data(), buf.size(), &n);
    if (st != OLLM_OK) { ollm_model_free(m); return fail("detokenize", st); }
    if (n) std::fwrite(buf.data(), 1, n, stdout);
  } else if (cmd == "bench") {
    Opts o;
    if (!parse_opts(a, 3, &o)) { usage(); ollm_model_free(m); return 1; }
    ollm_context_options co{};
    co.n_threads = o.threads;
    co.flags = o.scalar ? OLLM_CTX_FORCE_SCALAR : 0;
    ollm_context* ctx = nullptr;
    st = ollm_context_new(m, &co, &ctx);
    if (st != OLLM_OK) { ollm_model_free(m); return fail("context_new", st); }
    const unsigned total = std::min<unsigned>(o.prompt + o.gen, info.n_ctx);
    std::vector<float> logits(info.vocab);
    const uint64_t t0 = ollm::plat::now_ns();
    int32_t tok = 1;
    unsigned done = 0;
    for (unsigned rep = 0; rep < (o.reps ? o.reps : 1u) && st == OLLM_OK; ++rep) {
      ollm_context_reset(ctx);
      tok = 1;
      for (unsigned i = 0; i < total && st == OLLM_OK; ++i, ++done) {
        st = ollm_decode_step(ctx, tok, logits.data());
        tok = argmax(logits.data(), info.vocab);
      }
    }
    const double secs = static_cast<double>(ollm::plat::now_ns() - t0) / 1e9;
    if (st != OLLM_OK) rc = fail("bench", st);
    else std::printf("{\"tokens\":%u,\"seconds\":%.6f,\"tok_per_s\":%.2f,\"kernel\":\"%s\",\"threads\":%u}\n", done,
                     secs, secs > 0 ? done / secs : 0.0, ollm_context_kernel_name(ctx), o.threads);
    ollm_context_free(ctx);
  } else if (cmd == "ppl") {
    if (a.size() < 4) { usage(); ollm_model_free(m); return 1; }
    Opts o;
    std::vector<std::string> rest(a.begin(), a.end());
    if (!parse_opts(rest, 4, &o)) { usage(); ollm_model_free(m); return 1; }
    std::string text;
    if (!read_file(a[3], &text)) { ollm_model_free(m); return fail("read text", OLLM_ERR_IO); }
    std::vector<int32_t> ids(text.size() + 1);
    size_t n = 0;
    st = ollm_tokenize(m, text.data(), text.size(), ids.data(), ids.size(), &n);
    if (st != OLLM_OK) { ollm_model_free(m); return fail("tokenize", st); }
    ids.resize(std::min<size_t>(n, info.n_ctx));
    ollm_context_options co{};
    co.n_threads = o.threads;
    ollm_context* ctx = nullptr;
    st = ollm_context_new(m, &co, &ctx);
    if (st != OLLM_OK || ids.size() < 2) { ollm_model_free(m); return fail("ppl", st == OLLM_OK ? OLLM_ERR_INVALID_ARG : st); }
    std::vector<float> logits(info.vocab);
    double nll = 0;
    for (size_t i = 0; i + 1 < ids.size() && st == OLLM_OK; ++i) {
      st = ollm_decode_step(ctx, ids[i], logits.data());
      float mx = logits[0];
      for (float v : logits) mx = std::max(mx, v);
      double s = 0;
      for (float v : logits) s += std::exp(static_cast<double>(v - mx));
      nll += -(static_cast<double>(logits[static_cast<size_t>(ids[i + 1])] - mx) - std::log(s));
    }
    if (st != OLLM_OK) rc = fail("ppl", st);
    else std::printf("{\"tokens\":%zu,\"ppl\":%.9g}\n", ids.size() - 1, std::exp(nll / static_cast<double>(ids.size() - 1)));
    ollm_context_free(ctx);
  } else {
    usage();
    rc = 1;
  }
  ollm_model_free(m);
  return rc;
}
