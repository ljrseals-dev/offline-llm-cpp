// ollm test suite. One CASE line per matrix cell:
//   CASE<TAB>id<TAB>PASS|FAIL|SKIP<TAB>evidence
// Exit code != 0 if any case FAILs. Graders for net/rep/san/perf/eol_2/xt live in tools/.
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "core/kernels.h"
#include "core/model.h"
#include "ollm/ollm.h"
#include "platform/platform.h"

extern "C" int ollm_c_header_check(void);
uint64_t ollm_test_max_new();
void ollm_test_reset_new();

namespace fs = std::filesystem;
using Bytes = std::vector<uint8_t>;

namespace {

constexpr double kTFp = 1e-4;       // T_fp: max abs logit error vs float64 reference
constexpr double kPMax = 0.02;      // P_max: |ppl_q8 - ppl_f32| / ppl_f32
constexpr uint64_t kAllocCap = 64ull << 20;

// ---- tiny framework -------------------------------------------------------------
std::string g_fails, g_note;
bool g_skip = false;
int g_nfail = 0;
std::string g_fixtures;
int g_fuzz_iters = 1500;

void note(const char* fmt, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  if (!g_note.empty()) g_note += "; ";
  g_note += buf;
}
void fail(const char* fmt, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  if (g_fails.size() < 600) {
    if (!g_fails.empty()) g_fails += " | ";
    g_fails += buf;
  }
}
#define CHECK(cond, ...) do { if (!(cond)) fail(__VA_ARGS__); } while (0)
void skip(const std::string& why) { g_skip = true; g_note = why; }

// ---- helpers ----------------------------------------------------------------------
Bytes read_all(const std::string& path) {
  Bytes b;
  std::FILE* f = ollm::plat::open_utf8(path, "rb");
  if (!f) return b;
  uint8_t buf[65536];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + n);
  std::fclose(f);
  return b;
}
bool write_all(const std::string& path, const Bytes& b) {
  std::FILE* f = ollm::plat::open_utf8(path, "wb");
  if (!f) return false;
  bool ok = b.empty() || std::fwrite(b.data(), 1, b.size(), f) == b.size();
  return std::fclose(f) == 0 && ok;
}
std::string model_path(const char* which) { return (fs::path(g_fixtures) / (std::string("model_") + which + ".ollm")).string(); }

struct Model {
  ollm_model* m = nullptr;
  ollm_model_info info{};
  Model() = default;
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;
  ~Model() { ollm_model_free(m); }
  ollm_status open(const std::string& p, uint32_t flags = 0) {
    ollm_load_options o{};
    o.flags = flags;
    ollm_status st = ollm_load_model(p.c_str(), &o, &m);
    if (st == OLLM_OK) ollm_model_get_info(m, &info);
    return st;
  }
};
struct Ctx {
  ollm_context* c = nullptr;
  ~Ctx() { ollm_context_free(c); }
  ollm_status open(const ollm_model* m, uint32_t threads = 1, uint32_t flags = 0) {
    ollm_context_options o{};
    o.n_threads = threads;
    o.flags = flags;
    return ollm_context_new(m, &o, &c);
  }
};

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  size_t i = 0;
  for (;;) {
    size_t j = s.find(sep, i);
    if (j == std::string::npos) { out.push_back(s.substr(i)); break; }
    out.push_back(s.substr(i, j - i));
    i = j + 1;
  }
  return out;
}
std::vector<int32_t> parse_ids(const std::string& s) {
  std::vector<int32_t> v;
  for (const auto& t : split(s, ' ')) if (!t.empty()) v.push_back(static_cast<int32_t>(std::strtol(t.c_str(), nullptr, 10)));
  return v;
}
Bytes unhex(const std::string& h) {
  Bytes b;
  for (size_t i = 0; i + 1 < h.size(); i += 2) b.push_back(static_cast<uint8_t>(std::strtoul(h.substr(i, 2).c_str(), nullptr, 16)));
  return b;
}

struct TokCase { std::string group; Bytes text; std::vector<int32_t> ids; };
struct NumCase { std::string group, model; std::vector<int32_t> prompt, greedy; std::vector<double> logits; };
struct PplCase { std::string model; std::vector<int32_t> ids; double ref; };
std::vector<TokCase> g_tok;
std::vector<NumCase> g_num;
std::vector<PplCase> g_ppl;

bool load_fixtures() {
  Bytes raw = read_all((fs::path(g_fixtures) / "cases.txt").string());
  if (raw.empty()) return false;
  std::string all(raw.begin(), raw.end());
  for (auto line : split(all, '\n')) {
    if (!line.empty() && line.back() == '\r') line.pop_back();  // tolerate autocrlf
    if (line.empty()) continue;
    auto f = split(line, '\t');
    if (f[0] == "TOK" && f.size() == 4) g_tok.push_back({f[1], unhex(f[2]), parse_ids(f[3])});
    else if (f[0] == "NUM" && f.size() == 6) {
      NumCase n{f[1], f[2], parse_ids(f[3]), parse_ids(f[4]), {}};
      for (const auto& t : split(f[5], ' ')) if (!t.empty()) n.logits.push_back(std::strtod(t.c_str(), nullptr));
      g_num.push_back(std::move(n));
    } else if (f[0] == "PPL" && f.size() == 4) g_ppl.push_back({f[1], parse_ids(f[2]), std::strtod(f[3].c_str(), nullptr)});
  }
  return !g_tok.empty() && !g_num.empty() && !g_ppl.empty();
}

double max_abs_err(const std::vector<float>& got, const std::vector<double>& want) {
  if (got.size() != want.size()) return 1e30;
  double m = 0;
  for (size_t i = 0; i < got.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(got[i]) - want[i]));
  return m;
}
int argmax(const std::vector<float>& v) { return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin()); }

// Feed prompt, return last logits (and status).
ollm_status feed(ollm_context* c, const std::vector<int32_t>& ids, std::vector<float>* logits) {
  ollm_status st = OLLM_OK;
  for (int32_t t : ids) { st = ollm_decode_step(c, t, logits->data()); if (st != OLLM_OK) return st; }
  return st;
}
// Same definition the reference uses: first token = argmax after prompt, later tokens fed back.
std::vector<int32_t> greedy(ollm_context* c, std::vector<float>* logits, size_t n) {
  std::vector<int32_t> out;
  for (size_t g = 0; g < n; ++g) {
    int32_t nx = argmax(*logits);
    out.push_back(nx);
    if (g + 1 < n && ollm_decode_step(c, nx, logits->data()) != OLLM_OK) break;
  }
  return out;
}

// ---- tokenizer: tok_1..3, eol_1 -------------------------------------------------------
void tok_group(const char* group) {
  Model m;
  CHECK(m.open(model_path("f32")) == OLLM_OK, "open model");
  if (!m.m) return;
  int n = 0;
  for (const auto& t : g_tok) {
    if (t.group != group) continue;
    ++n;
    size_t cnt = 0;
    std::vector<int32_t> ids(t.text.size() + 1);
    ollm_status st = ollm_tokenize(m.m, reinterpret_cast<const char*>(t.text.data()), t.text.size(), ids.data(), ids.size(), &cnt);
    CHECK(st == OLLM_OK, "tokenize status %d", st);
    ids.resize(cnt);
    CHECK(ids == t.ids, "id mismatch on case %d (len %zu): got %zu ids want %zu", n, t.text.size(), ids.size(), t.ids.size());
    std::vector<char> back(t.text.size() + 1);
    size_t bn = 0;
    st = ollm_detokenize(m.m, ids.data(), ids.size(), back.data(), back.size(), &bn);
    CHECK(st == OLLM_OK && bn == t.text.size() && (bn == 0 || std::memcmp(back.data(), t.text.data(), bn) == 0), "round-trip mismatch on case %d", n);
    if (t.ids.size() > 1) {  // buffer-too-small contract
      std::vector<int32_t> small(t.ids.size() - 1);
      size_t need = 0;
      st = ollm_tokenize(m.m, reinterpret_cast<const char*>(t.text.data()), t.text.size(), small.data(), small.size(), &need);
      CHECK(st == OLLM_ERR_BUFFER_TOO_SMALL && need == t.ids.size(), "too-small contract");
    }
  }
  CHECK(n > 0, "no fixtures for %s", group);
  note("%d cases exact", n);
}

// ---- numeric: num_1..3, q_1, q_2 -------------------------------------------------------
void num_group(const char* group, const char* model, bool logits, bool toks, uint32_t flags = 0) {
  Model m;
  CHECK(m.open(model_path(model)) == OLLM_OK, "open model");
  if (!m.m) return;
  double worst = 0;
  int n = 0;
  for (const auto& c : g_num) {
    if (c.group != group || c.model != model) continue;
    ++n;
    Ctx cx;
    CHECK(cx.open(m.m, 1, flags) == OLLM_OK, "ctx");
    if (!cx.c) return;
    std::vector<float> lg(m.info.vocab);
    CHECK(feed(cx.c, c.prompt, &lg) == OLLM_OK, "feed case %d", n);
    if (logits) {
      double e = max_abs_err(lg, c.logits);
      worst = std::max(worst, e);
      CHECK(e <= kTFp, "case %d max_abs_err %.3g > T_fp %.1g", n, e, kTFp);
    }
    if (toks) {
      auto g = greedy(cx.c, &lg, c.greedy.size());
      CHECK(g == c.greedy, "case %d greedy tokens differ", n);
    }
  }
  CHECK(n > 0, "no fixtures for %s/%s", group, model);
  if (logits) note("%d cases, max_abs_err=%.3g (T_fp=%.1g)", n, worst, kTFp);
  else note("%d cases, greedy tokens identical to reference", n);
}

double engine_ppl(ollm_model* m, uint32_t vocab, const std::vector<int32_t>& ids) {
  Ctx cx;
  if (cx.open(m) != OLLM_OK) return -1;
  std::vector<float> lg(vocab);
  double nll = 0;
  for (size_t i = 0; i + 1 < ids.size(); ++i) {
    if (ollm_decode_step(cx.c, ids[i], lg.data()) != OLLM_OK) return -1;
    float mx = *std::max_element(lg.begin(), lg.end());
    double s = 0;
    for (float v : lg) s += std::exp(static_cast<double>(v - mx));
    nll += -(static_cast<double>(lg[static_cast<size_t>(ids[i + 1])] - mx) - std::log(s));
  }
  return std::exp(nll / static_cast<double>(ids.size() - 1));
}
void q_3() {
  double p[2] = {0, 0}, r[2] = {0, 0};
  const char* names[2] = {"f32", "q8"};
  for (int k = 0; k < 2; ++k) {
    Model m;
    CHECK(m.open(model_path(names[k])) == OLLM_OK, "open");
    if (!m.m) return;
    for (const auto& c : g_ppl) if (c.model == names[k]) { p[k] = engine_ppl(m.m, m.info.vocab, c.ids); r[k] = c.ref; }
    CHECK(p[k] > 0 && std::fabs(p[k] - r[k]) / r[k] < 1e-4, "%s ppl %.6f vs reference %.6f", names[k], p[k], r[k]);
  }
  const double delta = std::fabs(p[1] - p[0]) / p[0];
  CHECK(delta <= kPMax, "ppl delta %.4f > P_max %.2f", delta, kPMax);
  note("ppl f32=%.5f q8=%.5f delta=%.5f (P_max=%.2f)", p[0], p[1], delta, kPMax);
}

// ---- determinism --------------------------------------------------------------------------
void det_1() {
  Model m;
  CHECK(m.open(model_path("f32")) == OLLM_OK, "open");
  if (!m.m) return;
  const NumCase* base = nullptr;
  for (const auto& c : g_num) if (c.group == "num_1" && c.model == "f32" && c.prompt.size() >= 5) { base = &c; break; }
  if (!base) { fail("no fixture"); return; }
  std::vector<int32_t> ref_toks;
  std::vector<float> ref_logits;
  int runs = 0;
  for (uint32_t threads : {1u, 2u, 4u}) {
    for (int r = 0; r < 5; ++r, ++runs) {
      Ctx cx;
      CHECK(cx.open(m.m, threads) == OLLM_OK, "ctx");
      if (!cx.c) return;
      std::vector<float> lg(m.info.vocab);
      feed(cx.c, base->prompt, &lg);
      auto g = greedy(cx.c, &lg, 12);
      if (ref_toks.empty()) { ref_toks = g; ref_logits = lg; }
      CHECK(g == ref_toks, "tokens differ: threads=%u run=%d", threads, r);
      CHECK(std::memcmp(lg.data(), ref_logits.data(), lg.size() * sizeof(float)) == 0, "logits not bit-identical: threads=%u run=%d", threads, r);
    }
  }
  note("%d runs (threads 1/2/4 x5), tokens and logits bit-identical", runs);
}
void det_2() {
  Model m;
  CHECK(m.open(model_path("f32")) == OLLM_OK, "open");
  if (!m.m) return;
  Ctx probe;
  probe.open(m.m, 1, 0);
  if (std::strcmp(ollm_context_kernel_name(probe.c), "scalar") == 0) { skip("no SIMD kernel active on this CPU/build"); return; }
  int n = 0;
  for (const auto& c : g_num) {
    if (c.model != "f32") continue;
    ++n;
    Ctx a, b;
    a.open(m.m, 1, OLLM_CTX_FORCE_SCALAR);
    b.open(m.m, 1, 0);
    std::vector<float> la(m.info.vocab), lb(m.info.vocab);
    feed(a.c, c.prompt, &la);
    feed(b.c, c.prompt, &lb);
    CHECK(greedy(a.c, &la, c.greedy.size()) == greedy(b.c, &lb, c.greedy.size()), "scalar vs %s greedy differ (case %d)", ollm_context_kernel_name(b.c), n);
  }
  note("scalar vs %s greedy identical on %d cases", ollm_context_kernel_name(probe.c), n);
}

// ---- model-file hostility ----------------------------------------------------------------------
void put_u32(Bytes& b, size_t off, uint32_t v) { for (int i = 0; i < 4; ++i) b[off + static_cast<size_t>(i)] = static_cast<uint8_t>(v >> (8 * i)); }
void put_f32(Bytes& b, size_t off, float f) { uint32_t u; std::memcpy(&u, &f, 4); put_u32(b, off, u); }
ollm_status try_load(const Bytes& b, ollm_model** out = nullptr) {
  ollm_model* m = nullptr;
  ollm_load_options o{};
  o.max_alloc_bytes = kAllocCap;
  ollm_status st = ollm_load_model_from_memory(b.data(), b.size(), &o, &m);
  if (out) *out = m; else ollm_model_free(m);
  return st;
}
enum Hdr { H_VER = 4, H_DTYPE = 8, H_VOCAB = 12, H_DIM = 16, H_LAYERS = 20, H_HEADS = 24, H_KV = 28, H_FFN = 32, H_CTX = 36, H_THETA = 40, H_EPS = 44, H_MERGES = 48, H_RES = 52, H_OFF = 56 };

void mdl_1() {
  const Bytes good = read_all(model_path("f32"));
  CHECK(good.size() > 1000, "fixture missing");
  CHECK(try_load(good) == OLLM_OK, "pristine model must load");
  int n = 0;
  auto expect = [&](const Bytes& b, const char* what, ollm_status want) {
    ++n;
    ollm_status st = try_load(b);
    CHECK(st == want, "%s: got %d want %d", what, st, want);
  };
  expect({}, "empty", OLLM_ERR_TRUNCATED);
  Bytes bad = good; bad[0] = 'X'; expect(bad, "bad magic", OLLM_ERR_BAD_MAGIC);
  for (uint32_t v : {0u, 2u, 0xFFFFFFFFu, 0x01000000u}) { bad = good; put_u32(bad, H_VER, v); expect(bad, "bad version", OLLM_ERR_BAD_VERSION); }
  bad = good; bad.push_back(0); expect(bad, "trailing byte", OLLM_ERR_BAD_HEADER);
  // Truncate at every length through the header + merge table, then sampled lengths through the tensors.
  const size_t hdr_end = 64 + 8 * 96 + 64;
  for (size_t len = 0; len < hdr_end; ++len) {
    Bytes t(good.begin(), good.begin() + static_cast<std::ptrdiff_t>(len));
    ++n;
    ollm_status st = try_load(t);
    CHECK(st != OLLM_OK, "truncation to %zu loaded OK", len);
    if (len >= 4 && len < 64) CHECK(st == OLLM_ERR_TRUNCATED, "len %zu: got %d", len, st);
  }
  for (size_t len = hdr_end; len < good.size(); len += good.size() / 211 + 1) {
    Bytes t(good.begin(), good.begin() + static_cast<std::ptrdiff_t>(len));
    ++n;
    CHECK(try_load(t) == OLLM_ERR_TRUNCATED, "truncation to %zu", len);
  }
  Bytes t(good.begin(), good.end() - 1); expect(t, "short by one byte", OLLM_ERR_TRUNCATED);
  // Same through the mapped path-based loader.
  fs::path tmp = fs::temp_directory_path() / ("ollm_mdl1_" + std::to_string(ollm::plat::now_ns()));
  fs::create_directories(tmp);
  const std::string p = (tmp / "trunc.ollm").string();
  write_all(p, t);
  Model mm;
  CHECK(mm.open(p) == OLLM_ERR_TRUNCATED, "file-based truncated load");
  fs::remove_all(tmp);
  note("%d malformed inputs rejected with specific codes", n);
}

void mdl_2() {
  const Bytes good = read_all(model_path("f32"));
  struct Mut { const char* name; size_t off; uint32_t v; };
  const Mut muts[] = {
      {"layers=2^32-1", H_LAYERS, 0xFFFFFFFFu}, {"layers=257", H_LAYERS, 257}, {"layers=0", H_LAYERS, 0},
      {"dim=2^32-1", H_DIM, 0xFFFFFFFFu}, {"dim=65537", H_DIM, 65537}, {"dim=0", H_DIM, 0},
      {"vocab=2^32-1", H_VOCAB, 0xFFFFFFFFu}, {"vocab mismatch", H_VOCAB, 353}, {"vocab=0", H_VOCAB, 0},
      {"ffn=2^32-1", H_FFN, 0xFFFFFFFFu}, {"ffn=0", H_FFN, 0}, {"ctx=2^32-1", H_CTX, 0xFFFFFFFFu}, {"ctx=0", H_CTX, 0},
      {"merges=2^32-1", H_MERGES, 0xFFFFFFFFu}, {"merges=2^21+1", H_MERGES, (1u << 21) + 1},
      {"heads=0", H_HEADS, 0}, {"heads=3 (dim%heads)", H_HEADS, 3}, {"heads=2^32-1", H_HEADS, 0xFFFFFFFFu},
      {"kv=0", H_KV, 0}, {"kv=3 (heads%kv)", H_KV, 3}, {"kv>heads", H_KV, 8}, {"dtype=7", H_DTYPE, 7},
      {"reserved!=0", H_RES, 1}, {"data_offset wrong", H_OFF, 9999}, {"data_offset hi bits", H_OFF + 4, 1}};
  int n = 0;
  ollm_test_reset_new();
  ollm::plat::debug_reset_alloc_stats();
  for (const auto& mu : muts) {
    Bytes b = good;
    put_u32(b, mu.off, mu.v);
    ++n;
    CHECK(try_load(b) != OLLM_OK, "%s was accepted", mu.name);
  }
  Bytes b = good; put_f32(b, H_THETA, std::nanf("")); ++n; CHECK(try_load(b) == OLLM_ERR_BAD_HEADER, "theta NaN");
  b = good; put_f32(b, H_EPS, -1.0f); ++n; CHECK(try_load(b) == OLLM_ERR_BAD_HEADER, "eps<0");
  b = good; put_f32(b, H_THETA, INFINITY); ++n; CHECK(try_load(b) == OLLM_ERR_BAD_HEADER, "theta inf");
  // All caps maxed at once: header-valid but implies a multi-hundred-GB file.
  b = good; put_u32(b, H_LAYERS, 256); put_u32(b, H_DIM, 65536); put_u32(b, H_FFN, 1u << 18);
  ++n; CHECK(try_load(b) == OLLM_ERR_TRUNCATED, "max-caps header must be rejected as truncated");
  // Hostile merge tables.
  const size_t mo = 64;
  b = good; for (uint32_t i = 0; i < 96; ++i) { put_u32(b, mo + 8 * i, i ? 255 + i : 0); put_u32(b, mo + 8 * i + 4, i ? 255 + i : 0); }
  ++n; CHECK(try_load(b) == OLLM_ERR_BAD_HEADER, "exponential token-length chain");
  b = good; put_u32(b, mo, 400); ++n; CHECK(try_load(b) == OLLM_ERR_BAD_HEADER, "merge references future token");
  b = good; std::memcpy(&b[mo + 8], &b[mo], 8); ++n; CHECK(try_load(b) == OLLM_ERR_BAD_HEADER, "duplicate merge pair");
  const uint64_t big_new = ollm_test_max_new(), big_plat = ollm::plat::debug_max_single_alloc();
  CHECK(big_new <= kAllocCap && big_plat <= kAllocCap, "allocation above cap: new=%llu plat=%llu", (unsigned long long)big_new, (unsigned long long)big_plat);
  // Context caps: header-valid model with a 1M-token context must not allocate GBs.
  b = good; put_u32(b, H_CTX, 1u << 20);
  ollm_model* hm = nullptr;
  if (try_load(b, &hm) == OLLM_OK) {
    ollm_context_options o{};
    o.max_alloc_bytes = 16ull << 20;
    ollm_context* c = nullptr;
    ++n;
    CHECK(ollm_context_new(hm, &o, &c) == OLLM_ERR_TOO_LARGE && c == nullptr, "context cap not enforced");
  } else fail("1M-ctx header should load");
  ollm_model_free(hm);
  note("%d hostile headers rejected; max single alloc %llu B (cap %llu)", n, (unsigned long long)std::max(big_new, big_plat), (unsigned long long)kAllocCap);
}

struct Rng { uint64_t s; uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; } };
void mdl_3() {
  const Bytes bases[2] = {read_all(model_path("f32")), read_all(model_path("q8"))};
  Rng r{0x9E3779B97F4A7C15ull};
  int loaded = 0, rejected = 0;
  const std::string text = "the quick brown fox";
  for (int it = 0; it < g_fuzz_iters; ++it) {
    Bytes b = bases[it & 1];
    int flips = 1 + static_cast<int>(r.next() % 4);
    for (int k = 0; k < flips; ++k) {
      size_t pos = (r.next() & 1) ? static_cast<size_t>(r.next() % 1024) : static_cast<size_t>(r.next() % b.size());
      b[pos] ^= static_cast<uint8_t>(1u << (r.next() % 8));
    }
    ollm_model* m = nullptr;
    ollm_load_options o{};
    o.max_alloc_bytes = kAllocCap;
    ollm_status st = ollm_load_model_from_memory(b.data(), b.size(), &o, &m);
    if (st != OLLM_OK) { ++rejected; CHECK(m == nullptr, "model returned on error"); continue; }
    ++loaded;
    ollm_model_info info;
    ollm_model_get_info(m, &info);
    std::vector<int32_t> ids(text.size() + 1);
    size_t cnt = 0;
    ollm_tokenize(m, text.data(), text.size(), ids.data(), ids.size(), &cnt);
    std::vector<char> back(text.size() * 8 + 64);
    size_t bn = 0;
    ollm_detokenize(m, ids.data(), cnt, back.data(), back.size(), &bn);
    ollm_context_options co{};
    co.max_alloc_bytes = 32ull << 20;
    co.n_threads = 1 + (it % 3);
    ollm_context* c = nullptr;
    if (ollm_context_new(m, &co, &c) == OLLM_OK) {
      std::vector<float> lg(info.vocab);
      for (int s = 0; s < 4; ++s) ollm_decode_step(c, static_cast<int32_t>(r.next() % info.vocab), lg.data());
      ollm_decode_step(c, static_cast<int32_t>(info.vocab), lg.data());  // BAD_TOKEN, must not crash
    }
    ollm_context_free(c);
    ollm_model_free(m);
  }
  CHECK(rejected > 0, "fuzzer never produced a rejection (suspicious)");
  note("%d mutants: %d rejected cleanly, %d loaded and ran 5 steps (run under ASan/UBSan via san_2)", g_fuzz_iters, rejected, loaded);
}

// ---- context limits ---------------------------------------------------------------------------------
void ctx_n(int delta) {
  Model m;
  CHECK(m.open(model_path("f32")) == OLLM_OK, "open");
  if (!m.m) return;
  const uint32_t n_ctx = m.info.n_ctx;
  Ctx cx;
  cx.open(m.m);
  std::vector<float> lg(m.info.vocab);
  const uint32_t want = static_cast<uint32_t>(static_cast<int>(n_ctx) + delta);
  ollm_status last = OLLM_OK;
  uint32_t fed = 0;
  for (; fed < want; ++fed) { last = ollm_decode_step(cx.c, static_cast<int32_t>((fed * 7 + 3) % m.info.vocab), lg.data()); if (last != OLLM_OK) break; }
  if (delta <= 0) {
    CHECK(last == OLLM_OK && fed == want && ollm_context_pos(cx.c) == want, "n_ctx%+d: fed %u status %d", delta, fed, last);
  } else {
    CHECK(last == OLLM_ERR_CTX_OVERFLOW && fed == n_ctx, "n_ctx+1: expected overflow after %u tokens, got %d after %u", n_ctx, last, fed);
    CHECK(ollm_context_pos(cx.c) == n_ctx, "pos changed by failed step");
    std::vector<float> before = lg;
    CHECK(ollm_decode_step(cx.c, 5, lg.data()) == OLLM_ERR_CTX_OVERFLOW, "second overflow");
    CHECK(lg == before, "logits buffer written on error");
    CHECK(ollm_context_reset(cx.c) == OLLM_OK && ollm_context_pos(cx.c) == 0, "reset");
    std::vector<float> a(m.info.vocab), b(m.info.vocab);
    Ctx fresh; fresh.open(m.m);
    ollm_decode_step(cx.c, 5, a.data());
    ollm_decode_step(fresh.c, 5, b.data());
    CHECK(a == b, "reset context differs from fresh context");
  }
  for (int32_t bad : {-1, static_cast<int32_t>(m.info.vocab), INT32_MAX, INT32_MIN}) {
    Ctx c2; c2.open(m.m);
    CHECK(ollm_decode_step(c2.c, bad, lg.data()) == OLLM_ERR_BAD_TOKEN && ollm_context_pos(c2.c) == 0, "bad token %d", bad);
  }
  note("n_ctx=%u, fed %u tokens, last status %d", n_ctx, fed, last);
}

// ---- platform: plat_1..3, map_1..3, big_*, end_*, eol_1 ---------------------------------------------------
struct TmpDir {
  fs::path p;
  TmpDir() { p = fs::temp_directory_path() / ("ollm_t_" + std::to_string(ollm::plat::now_ns())); fs::create_directories(p); }
  ~TmpDir() { std::error_code ec; fs::remove_all(p, ec); }
};
std::vector<float> first_num_logits(ollm_model* m, uint32_t vocab, const NumCase** which) {
  for (const auto& c : g_num) if (c.group == "num_1" && c.model == "f32") {
    Ctx cx; cx.open(m);
    std::vector<float> lg(vocab);
    feed(cx.c, c.prompt, &lg);
    if (which) *which = &c;
    return lg;
  }
  return {};
}

void plat_1() {
  TmpDir t;
  const fs::path name = fs::path("m" "\xC3\xB6" "del \xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E \xF0\x9F\x98\x80  spaced.ollm");
  fs::path dir = t.p / ("d\xC3\xA9tour dir");
  fs::create_directories(dir);
  const std::string p = (dir / name).string();
  CHECK(write_all(p, read_all(model_path("f32"))), "could not stage unicode-named copy");
  Model m;
  CHECK(m.open(p) == OLLM_OK, "load via UTF-8 path with spaces/non-ASCII failed");
  if (m.m) {
    const NumCase* nc = nullptr;
    auto lg = first_num_logits(m.m, m.info.vocab, &nc);
    CHECK(nc && max_abs_err(lg, nc->logits) <= kTFp, "logits wrong after unicode-path load");
  }
  note("loaded from '%s'", p.substr(t.p.string().size()).c_str());
}
void plat_2() {
  TmpDir t;
  Model m;
  CHECK(m.open((t.p / "does_not_exist.ollm").string()) == OLLM_ERR_IO, "nonexistent");
  CHECK(m.open(t.p.string()) == OLLM_ERR_IO, "directory");
  ollm_model* out = nullptr;
  CHECK(ollm_load_model("", nullptr, &out) == OLLM_ERR_INVALID_ARG, "empty path");
  CHECK(ollm_load_model(nullptr, nullptr, &out) == OLLM_ERR_INVALID_ARG, "null path");
  CHECK(ollm_load_model("x", nullptr, nullptr) == OLLM_ERR_INVALID_ARG, "null out");
  const std::string e = (t.p / "empty.ollm").string();
  write_all(e, {});
  CHECK(m.open(e) == OLLM_ERR_TRUNCATED, "zero-byte file");
  CHECK(m.open(e, OLLM_LOAD_NO_MMAP) == OLLM_ERR_TRUNCATED, "zero-byte file (buffered)");
  CHECK(ollm_load_model_from_memory(nullptr, 8, nullptr, &out) == OLLM_ERR_INVALID_ARG, "null memory with size");
  CHECK(ollm_load_model_from_memory(nullptr, 0, nullptr, &out) == OLLM_ERR_TRUNCATED, "zero-length memory");
  CHECK(ollm_c_header_check() == static_cast<int>(OLLM_API_VERSION), "C header check");
  note("error codes for 8 bad-path scenarios as specified");
}
void plat_3() {
  TmpDir t;
  fs::path deep = t.p;
  for (int i = 0; i < 8; ++i) deep /= std::string(40, static_cast<char>('a' + i));
  std::error_code ec;
  fs::create_directories(deep, ec);
  if (ec) {
    if (std::string(ollm::plat::os_name()) == "windows") { skip("long paths not enabled for the test harness here: " + ec.message()); return; }
    fail("create_directories failed: %s", ec.message().c_str());
    return;
  }
  const std::string p = (deep / "model.ollm").string();
  CHECK(p.size() > 300, "path only %zu chars", p.size());
  CHECK(write_all(p, read_all(model_path("f32"))), "write to long path");
  Model m;
  CHECK(m.open(p) == OLLM_OK, "load from %zu-char path failed", p.size());
  note("loaded from %zu-char path", p.size());
}

void map_1() {
  Model m;
  CHECK(m.open(model_path("f32")) == OLLM_OK, "open");
  if (!m.m) return;
  CHECK(m.info.is_mapped == 1, "default load must memory-map");
  const NumCase* nc = nullptr;
  auto lg = first_num_logits(m.m, m.info.vocab, &nc);
  CHECK(nc && max_abs_err(lg, nc->logits) <= kTFp, "logits wrong on mapped model");
  note("mapped=1, logits within T_fp");
}
void map_2() {
  Model a, b;
  CHECK(a.open(model_path("f32")) == OLLM_OK && b.open(model_path("f32"), OLLM_LOAD_NO_MMAP) == OLLM_OK, "open");
  if (!a.m || !b.m) return;
  CHECK(b.info.is_mapped == 0, "NO_MMAP must not map");
  auto la = first_num_logits(a.m, a.info.vocab, nullptr), lb = first_num_logits(b.m, b.info.vocab, nullptr);
  CHECK(!la.empty() && la == lb, "mapped vs buffered logits differ");
  note("buffered path bit-identical to mapped path");
}
void map_3() {
  ollm::plat::debug_set_fail_map(true);
  Model m;
  ollm_status st = m.open(model_path("f32"));
  ollm_load_options o{};
  o.max_alloc_bytes = 1024;
  ollm_model* tiny = nullptr;
  ollm_status st2 = ollm_load_model(model_path("f32").c_str(), &o, &tiny);
  ollm::plat::debug_set_fail_map(false);
  CHECK(st == OLLM_OK && m.info.is_mapped == 0, "map failure did not fall back to buffered read (status %d)", st);
  CHECK(st2 == OLLM_ERR_TOO_LARGE && tiny == nullptr, "buffered fallback ignored max_alloc_bytes (status %d)", st2);
  if (m.m) {
    const NumCase* nc = nullptr;
    auto lg = first_num_logits(m.m, m.info.vocab, &nc);
    CHECK(nc && max_abs_err(lg, nc->logits) <= kTFp, "fallback model wrong");
  }
  note("forced map failure -> buffered fallback ok; cap enforced on fallback");
}

void big_1() {
  using ollm::ModelConfig;
  ModelConfig c;
  c.dtype = 0; c.dim = 4096; c.n_layers = 32; c.n_heads = 32; c.n_kv_heads = 8; c.ffn_dim = 14336;
  c.n_merges = 31744; c.vocab = 32000; c.n_ctx = 4096; c.head_dim = 128; c.kv_dim = 1024;
  c.data_offset = 64 + 8ull * c.n_merges;
  const uint64_t d = c.dim, kv = c.kv_dim, f = c.ffn_dim, v = c.vocab;
  const uint64_t per_layer = 2 * d + 2 * d * d + 2 * kv * d + 3 * f * d;
  const uint64_t want = c.data_offset + 4 * (v * d + c.n_layers * per_layer + d + v * d);
  uint64_t got = 0;
  CHECK(ollm::compute_expected_size(c, &got) == OLLM_OK && got == want, "size %llu != %llu", (unsigned long long)got, (unsigned long long)want);
  CHECK(got > (4ull << 30), "test config should exceed 4 GiB");
  ModelConfig o = c;
  o.vocab = UINT32_MAX; o.dim = UINT32_MAX;
  CHECK(ollm::compute_expected_size(o, &got) == OLLM_ERR_TOO_LARGE, "overflow not detected");
  note("7B-class layout = %.2f GiB computed exactly in 64-bit; u64 overflow detected", static_cast<double>(want) / (1ull << 30));
}
void big_2() {
  if (std::string(ollm::plat::os_name()) == "windows") { skip("sparse >4GiB file creation is not portable on NTFS (would write 5 GiB); covered by big_1"); return; }
  TmpDir t;
  const std::string p = (t.p / "huge.bin").string();
  const int64_t off = (5ll << 30) + 12345;
  std::FILE* f = ollm::plat::open_utf8(p, "wb");
  if (!f) { skip("cannot create file"); return; }
  bool ok = ollm::plat::seek64(f, off, 0) == 0 && std::fputc(0xA5, f) != EOF;
  ok = (std::fclose(f) == 0) && ok;
  if (!ok) { std::error_code ec; fs::remove(p, ec); skip("filesystem cannot create a sparse >4GiB file here"); return; }
  ollm::plat::MappedFile mf;
  ollm::plat::debug_reset_alloc_stats();
  CHECK(ollm::plat::map_file(p, &mf) == ollm::plat::Status::Ok, "map 5 GiB file");
  if (mf.data) {
    CHECK(mf.size == static_cast<uint64_t>(off) + 1, "size %llu", (unsigned long long)mf.size);
    CHECK(mf.data[off] == 0xA5, "read past 4 GiB returned wrong byte");
    ollm::plat::unmap(&mf);
  }
  Model m;
  CHECK(m.open(p) == OLLM_ERR_BAD_MAGIC, "5 GiB non-model must fail cleanly");
  CHECK(ollm::plat::debug_max_single_alloc() < (1u << 20), "loader allocated for a file it rejected");
  ollm_load_options o{}; o.flags = OLLM_LOAD_NO_MMAP; o.max_alloc_bytes = 1ull << 30;
  ollm_model* mm = nullptr;
  CHECK(ollm_load_model(p.c_str(), &o, &mm) == OLLM_ERR_TOO_LARGE, "buffered read of 5 GiB must be capped");
  note("mapped and read byte at offset %lld (>4GiB); rejected without allocating", (long long)off);
}

void end_1() {
  CHECK(ollm::plat::is_little_endian(), "host is big-endian");
  const uint32_t one = 1; unsigned char b; std::memcpy(&b, &one, 1);
  CHECK(b == 1, "independent endianness probe disagrees");
  Bytes good = read_all(model_path("f32"));
  CHECK(good.size() > 8 && good[4] == 1 && good[5] == 0 && good[6] == 0 && good[7] == 0, "file header is not little-endian");
  note("host little-endian; file format little-endian");
}
void end_2() {
  Bytes good = read_all(model_path("f32"));
  Bytes b = good;
  put_u32(b, H_VER, 0x01000000u);  // version 1 written big-endian
  CHECK(try_load(b) == OLLM_ERR_BAD_VERSION, "byte-swapped version");
  b = good;
  for (size_t off = 4; off < 64; off += 4) std::swap(b[off], b[off + 3]), std::swap(b[off + 1], b[off + 2]);
  CHECK(try_load(b) == OLLM_ERR_BAD_VERSION, "fully byte-swapped header");
  note("big-endian-written headers rejected with BAD_VERSION");
}

// ---- SIMD ----------------------------------------------------------------------------------------------
void simd_1() {
  const ollm::KernelSet* s = ollm::kernels_simd();
  if (!s) { skip("no SIMD kernel for this build/CPU (scalar-only)"); return; }
  const ollm::KernelSet& sc = ollm::kernels_scalar();
  Rng r{12345};
  auto rnd = [&] { return static_cast<float>(static_cast<double>(r.next() % 2000001) / 1000000.0 - 1.0); };
  std::vector<float> a(400), b(400);
  double worst = 0;
  int n = 0;
  for (size_t len = 0; len <= 300; ++len) {
    for (size_t off : {0u, 1u, 3u}) {
      for (auto& x : a) x = rnd();
      for (auto& x : b) x = rnd();
      double exact = 0, mag = 0;
      for (size_t i = 0; i < len; ++i) { exact += static_cast<double>(a[off + i]) * b[off + i]; mag += std::fabs(static_cast<double>(a[off + i]) * b[off + i]); }
      const double bound = 1e-5 * mag + 1e-6;
      const double e1 = std::fabs(sc.dot_f32(&a[off], &b[off], len) - exact), e2 = std::fabs(s->dot_f32(&a[off], &b[off], len) - exact);
      worst = std::max(worst, e2 / bound);
      ++n;
      CHECK(e1 <= bound && e2 <= bound, "len=%zu off=%zu scalar_err=%.3g simd_err=%.3g bound=%.3g", len, off, e1, e2, bound);
    }
  }
  note("%s vs scalar vs float64 on %d vectors (len 0..300, offsets 0/1/3), worst=%.2f of bound", s->name, n, worst);
}
void simd_2() {
  const ollm::KernelSet* ks = ollm::kernels_simd();
  if (!ks) { skip("no SIMD kernel for this build/CPU (scalar-only)"); return; }
  Model m;
  CHECK(m.open(model_path("f32")) == OLLM_OK, "open");
  if (!m.m) return;
  double worst = 0;
  int n = 0;
  for (const auto& c : g_num) {
    if (c.model != "f32") continue;
    Ctx a, b;
    a.open(m.m, 1, OLLM_CTX_FORCE_SCALAR);
    b.open(m.m, 1, 0);
    std::vector<float> la(m.info.vocab), lb(m.info.vocab);
    feed(a.c, c.prompt, &la); feed(b.c, c.prompt, &lb);
    const double e = max_abs_err(lb, std::vector<double>(la.begin(), la.end()));
    worst = std::max(worst, e);
    ++n;
    CHECK(e <= kTFp, "scalar vs simd logits differ by %.3g", e);
    CHECK(max_abs_err(lb, c.logits) <= kTFp, "simd logits outside T_fp of reference");
  }
  note("scalar vs %s max_abs_err=%.3g over %d prompts (T_fp=%.1g)", ks->name, worst, n, kTFp);
}

// ---- cross-platform emit ---------------------------------------------------------------------------------
int emit_xplat(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return 1;
  Model m;
  if (m.open(model_path("f32")) != OLLM_OK) return 1;
  Ctx probe; probe.open(m.m);
  ollm::plat::CpuFeatures cf = ollm::plat::cpu_features();
  std::fprintf(f, "META os=%s arch=%s kernel=%s avx2=%d neon=%d\n", ollm::plat::os_name(), ollm::plat::arch_name(), ollm_context_kernel_name(probe.c), cf.avx2, cf.neon);
  int i = 0;
  for (const auto& t : g_tok) {
    std::vector<int32_t> ids(t.text.size() + 1);
    size_t cnt = 0;
    ollm_tokenize(m.m, reinterpret_cast<const char*>(t.text.data()), t.text.size(), ids.data(), ids.size(), &cnt);
    std::fprintf(f, "TOK %d", i++);
    for (size_t k = 0; k < cnt; ++k) std::fprintf(f, " %d", ids[k]);
    std::fprintf(f, "\n");
  }
  i = 0;
  for (const auto& c : g_num) {
    if (c.model != "f32") continue;
    Ctx cx; cx.open(m.m);
    std::vector<float> lg(m.info.vocab);
    feed(cx.c, c.prompt, &lg);
    std::fprintf(f, "LOGITS %d", i);
    for (float v : lg) std::fprintf(f, " %.9g", static_cast<double>(v));
    auto g = greedy(cx.c, &lg, c.greedy.size());
    std::fprintf(f, "\nGREEDY %d", i++);
    for (int32_t t : g) std::fprintf(f, " %d", t);
    std::fprintf(f, "\n");
  }
  std::fclose(f);
  return 0;
}

struct Entry { const char* id; void (*fn)(); };
const Entry kCases[] = {
    {"tok_1", [] { tok_group("tok_1"); }}, {"tok_2", [] { tok_group("tok_2"); }}, {"tok_3", [] { tok_group("tok_3"); }},
    {"eol_1", [] { tok_group("eol_1"); }},
    {"num_1", [] { num_group("num_1", "f32", true, true); }}, {"num_2", [] { num_group("num_2", "f32", true, true); }},
    {"num_3", [] { num_group("num_3", "f32", true, true); }},
    {"q_1", [] { num_group("q_1", "q8", true, false); }}, {"q_2", [] { num_group("q_1", "q8", false, true); }}, {"q_3", q_3},
    {"det_1", det_1}, {"det_2", det_2},
    {"mdl_1", mdl_1}, {"mdl_2", mdl_2}, {"mdl_3", mdl_3},
    {"ctx_1", [] { ctx_n(-1); }}, {"ctx_2", [] { ctx_n(0); }}, {"ctx_3", [] { ctx_n(1); }},
    {"plat_1", plat_1}, {"plat_2", plat_2}, {"plat_3", plat_3},
    {"map_1", map_1}, {"map_2", map_2}, {"map_3", map_3},
    {"big_1", big_1}, {"big_2", big_2}, {"end_1", end_1}, {"end_2", end_2},
    {"simd_1", simd_1}, {"simd_2", simd_2}};

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> only;
  std::string emit;
  g_fixtures = OLLM_FIXTURE_DIR;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--fixtures" && i + 1 < argc) g_fixtures = argv[++i];
    else if (a == "--only" && i + 1 < argc) only = split(argv[++i], ',');
    else if (a == "--fuzz-iters" && i + 1 < argc) g_fuzz_iters = std::atoi(argv[++i]);
    else if (a == "--emit-xplat" && i + 1 < argc) emit = argv[++i];
    else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
  }
  if (!load_fixtures()) { std::fprintf(stderr, "cannot load fixtures from %s\n", g_fixtures.c_str()); return 2; }
  if (!emit.empty()) return emit_xplat(emit);
  for (const auto& e : kCases) {
    if (!only.empty() && std::find(only.begin(), only.end(), e.id) == only.end()) continue;
    g_fails.clear(); g_note.clear(); g_skip = false;
    e.fn();
    const char* status = !g_fails.empty() ? "FAIL" : g_skip ? "SKIP" : "PASS";
    if (!g_fails.empty()) ++g_nfail;
    std::printf("CASE\t%s\t%s\t%s\n", e.id, status, (!g_fails.empty() ? g_fails : g_note).c_str());
    std::fflush(stdout);
  }
  return g_nfail ? 1 : 0;
}
