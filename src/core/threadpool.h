#pragma once
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace ollm {

// Fixed pool. run(f) calls f(i) for i in [0, size()) exactly once each; the
// calling thread runs i == 0. f must not throw.
class ThreadPool {
 public:
  explicit ThreadPool(unsigned n) : n_(n == 0 ? 1u : n) {
    for (unsigned i = 1; i < n_; ++i) workers_.emplace_back([this, i] { loop(i); });
  }
  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lk(m_);
      stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& t : workers_) t.join();
  }
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  unsigned size() const { return n_; }

  template <class F>
  void run(F& f) {
    run_raw([](void* c, unsigned i) { (*static_cast<F*>(c))(i); }, &f);
  }

 private:
  using Fn = void (*)(void*, unsigned);
  void run_raw(Fn fn, void* ctx) {
    if (n_ == 1) {
      fn(ctx, 0);
      return;
    }
    {
      std::lock_guard<std::mutex> lk(m_);
      fn_ = fn;
      ctx_ = ctx;
      pending_ = n_ - 1;
      ++gen_;
    }
    cv_work_.notify_all();
    fn(ctx, 0);
    std::unique_lock<std::mutex> lk(m_);
    cv_done_.wait(lk, [this] { return pending_ == 0; });
  }
  void loop(unsigned idx) {
    uint64_t seen = 0;
    for (;;) {
      Fn fn;
      void* ctx;
      {
        std::unique_lock<std::mutex> lk(m_);
        cv_work_.wait(lk, [&] { return stop_ || gen_ != seen; });
        if (stop_) return;
        seen = gen_;
        fn = fn_;
        ctx = ctx_;
      }
      fn(ctx, idx);
      {
        std::lock_guard<std::mutex> lk(m_);
        if (--pending_ == 0) cv_done_.notify_one();
      }
    }
  }

  unsigned n_;
  std::vector<std::thread> workers_;
  std::mutex m_;
  std::condition_variable cv_work_, cv_done_;
  Fn fn_ = nullptr;
  void* ctx_ = nullptr;
  unsigned pending_ = 0;
  uint64_t gen_ = 0;
  bool stop_ = false;
};

}  // namespace ollm
