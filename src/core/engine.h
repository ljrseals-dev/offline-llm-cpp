#pragma once
#include <memory>
#include <vector>

#include "kernels.h"
#include "model.h"
#include "threadpool.h"

namespace ollm {

class Context {
 public:
  static ollm_status create(const Model& m, const ollm_context_options& o, std::unique_ptr<Context>* out);
  ollm_status step(int32_t token, float* logits_out);
  void reset() { pos_ = 0; }
  uint32_t pos() const { return pos_; }
  const char* kernel_name() const { return k_->name; }

 private:
  explicit Context(const Model& m, unsigned threads) : m_(m), pool_(threads) {}
  void matvec(float* out, const Matrix& w, const float* x);
  void dequant_row(const Matrix& w, uint32_t r, float* out) const;

  const Model& m_;
  ThreadPool pool_;
  const KernelSet* k_ = nullptr;
  uint32_t pos_ = 0;
  std::vector<float> kc_, vc_, rope_cos_, rope_sin_;
  std::vector<float> x_, xb_, q_, k_buf_, v_buf_, ao_, att_, h1_, h3_, tmp_;
};

}  // namespace ollm
