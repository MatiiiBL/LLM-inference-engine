// In-process tensor parallelism for tests: `world` ranks as threads, joined
// by a Communicator over shared memory. It lets every build, MPI or not, run
// the sharded forward pass, and lets TSan watch it.
//
// The collectives are deterministic: an allreduce sums the ranks' values in
// rank order, ((r0 + r1) + r2) + ..., the same arithmetic on every rank, so
// every rank gets bit-identical results, as Communicator requires.
//
// A rank that throws aborts the group: the others' pending and later
// collectives throw GroupAborted instead of waiting forever, and run()
// rethrows the first real exception on the calling thread.
//
// Non-blocking allreduces: by default the Communicator base class's
// synchronous start_allreduce_sum serves them. With defer_allreduces(true),
// start_allreduce_sum only records the request, and the sum is computed at
// its wait(), so a caller that reads or writes the buffer before waiting
// sees its own partial sum, not the result, and a test notices. Each
// rank's Comm counts the calls it gets, so tests can tell which path a pass
// took.
//
// Point-to-point send/recv (pipeline stages) go through a mailbox per
// (sender, receiver) pair: send copies the data in and returns, recv waits
// for the oldest message from that sender. ThreadGrid runs a TP x PP grid
// of ranks as threads, each with its own rank of a tensor group (its stage)
// and of a pipeline group (its tp_rank), grid_position's layout.
//
// Header-only so it needs no build-file entry of its own.

#ifndef MINILLM_TESTS_PARALLEL_THREAD_GROUP_H
#define MINILLM_TESTS_PARALLEL_THREAD_GROUP_H

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "minillm/parallel.h"

namespace minillm::test {

struct GroupAborted : std::runtime_error {
  GroupAborted() : std::runtime_error("ThreadGroup: another rank failed") {}
};

class ThreadGroup {
 public:
  explicit ThreadGroup(int world) : world_(world), slots_(static_cast<std::size_t>(world)) {
    if (world < 1) throw std::invalid_argument("ThreadGroup: world must be >= 1");
    for (int r = 0; r < world; ++r) comms_.push_back(std::make_unique<Comm>(*this, r));
  }

  int size() const { return world_; }
  Communicator& comm(int rank) { return *comms_[static_cast<std::size_t>(rank)]; }

  /// Calls rank `rank`'s communicator has received, since the last
  /// reset_counts().
  struct Counts {
    std::int64_t allreduce = 0;    ///< allreduce_sum, the base class's synchronous starts included
    std::int64_t started = 0;      ///< start_allreduce_sum
    std::int64_t waited = 0;       ///< wait
    std::int64_t progress = 0;     ///< progress
    std::int64_t outstanding = 0;  ///< started, not yet waited for
    std::int64_t max_outstanding = 0;  ///< the most ever in flight at once
    /// progress calls made while some request was outstanding
    std::int64_t progress_in_flight = 0;
  };
  Counts counts(int rank) const { return comms_[static_cast<std::size_t>(rank)]->counts; }
  void reset_counts() {
    for (const auto& c : comms_) c->counts = Counts{};
  }

  /// Off (the default): start_allreduce_sum is the base class's, a
  /// synchronous allreduce_sum. On: it is deferred to the request's wait().
  /// Set it before run(), not during.
  void defer_allreduces(bool on) { defer_ = on; }

  /// Runs body(rank) for every rank on its own thread, and waits for all of
  /// them. Rethrows the first exception that is not GroupAborted.
  void run(const std::function<void(int rank)>& body) {
    begin_run();
    std::vector<std::exception_ptr> errors(static_cast<std::size_t>(world_));
    std::vector<std::thread> threads;
    for (int r = 0; r < world_; ++r) {
      threads.emplace_back([&, r] {
        try {
          body(r);
        } catch (...) {
          errors[static_cast<std::size_t>(r)] = std::current_exception();
          abort();
        }
      });
    }
    for (std::thread& t : threads) t.join();
    std::exception_ptr aborted;
    for (const std::exception_ptr& e : errors) {
      if (!e) continue;
      try {
        std::rethrow_exception(e);
      } catch (const GroupAborted&) {
        aborted = e;
      } catch (...) {
        throw;
      }
    }
    if (aborted) std::rethrow_exception(aborted);
  }

 private:
  friend class ThreadGrid;

  void begin_run() {
    std::lock_guard<std::mutex> lock(mu_);
    aborted_ = false;
    arrived_ = 0;
    mail_.clear();
  }

  struct Comm final : Communicator {
    Comm(ThreadGroup& g, int r) : group(g), me(r) {}
    int rank() const override { return me; }
    int size() const override { return group.world_; }

    void allreduce_sum(float* data, std::int64_t count) override {
      ++counts.allreduce;
      reduce(data, count);
    }

    Request start_allreduce_sum(float* data, std::int64_t count) override {
      ++counts.started;
      ++counts.outstanding;
      counts.max_outstanding = std::max(counts.max_outstanding, counts.outstanding);
      if (!group.defer_) return Communicator::start_allreduce_sum(data, count);
      pending.push_back({data, count, next_id});
      return Request{next_id++};
    }

    void wait(Request request) override {
      ++counts.waited;
      --counts.outstanding;
      if (!group.defer_) return;
      // Requests are waited for in the order they were started, on every
      // rank, so the deferred sums run in the same order everywhere.
      if (pending.empty() || pending.front().id != request.id) {
        throw std::logic_error("ThreadGroup: wait() out of order or on an unknown request");
      }
      const Pending p = pending.front();
      pending.erase(pending.begin());
      reduce(p.data, p.count);
    }

    void progress() override {
      ++counts.progress;
      if (counts.outstanding > 0) ++counts.progress_in_flight;
    }

    void reduce(float* data, std::int64_t count) {
      group.post(me, data);
      group.barrier();
      sum.assign(static_cast<std::size_t>(count), 0.0f);
      for (int r = 0; r < group.world_; ++r) {
        const auto* src = static_cast<const float*>(group.slots_[static_cast<std::size_t>(r)]);
        for (std::int64_t i = 0; i < count; ++i) {
          sum[static_cast<std::size_t>(i)] = r == 0 ? src[i] : sum[static_cast<std::size_t>(i)] + src[i];
        }
      }
      group.barrier();  // every rank has read every buffer
      std::memcpy(data, sum.data(), static_cast<std::size_t>(count) * sizeof(float));
    }

    void allgatherv(const float* send, float* recv, std::span<const std::int64_t> counts,
                    std::span<const std::int64_t> displs) override {
      // The contract (parallel.h) forbids overlapping send and recv, as MPI
      // does; enforce it here so the tests catch a caller that breaks it.
      std::int64_t total = 0;
      for (std::size_t r = 0; r < counts.size(); ++r) total = std::max(total, displs[r] + counts[r]);
      const auto at = [](const float* p) { return reinterpret_cast<std::uintptr_t>(p); };
      const std::uintptr_t s0 = at(send), s1 = at(send + counts[static_cast<std::size_t>(me)]);
      if (s0 < at(recv + total) && at(recv) < s1) {
        throw std::logic_error("ThreadGroup::allgatherv: send overlaps recv");
      }
      group.post(me, send);
      group.barrier();
      for (int r = 0; r < group.world_; ++r) {
        const auto ri = static_cast<std::size_t>(r);
        std::memcpy(recv + displs[ri], group.slots_[ri],
                    static_cast<std::size_t>(counts[ri]) * sizeof(float));
      }
      group.barrier();
    }

    void broadcast(void* data, std::int64_t bytes, int root) override {
      if (me == root) group.post(me, data);
      group.barrier();
      if (me != root) {
        std::memcpy(data, group.slots_[static_cast<std::size_t>(root)],
                    static_cast<std::size_t>(bytes));
      }
      group.barrier();
    }

    void send(const float* data, std::int64_t count, int dest) override {
      if (dest < 0 || dest >= group.world_ || dest == me) {
        throw std::logic_error("ThreadGroup::send: bad destination " + std::to_string(dest));
      }
      std::lock_guard<std::mutex> lock(group.mu_);
      if (group.aborted_) throw GroupAborted();
      group.mail_[{me, dest}].emplace_back(data, data + count);
      group.cv_.notify_all();
    }

    void recv(float* data, std::int64_t count, int src) override {
      if (src < 0 || src >= group.world_ || src == me) {
        throw std::logic_error("ThreadGroup::recv: bad source " + std::to_string(src));
      }
      std::unique_lock<std::mutex> lock(group.mu_);
      std::deque<std::vector<float>>& box = group.mail_[{src, me}];
      group.cv_.wait(lock, [&] { return !box.empty() || group.aborted_; });
      if (box.empty()) throw GroupAborted();
      if (static_cast<std::int64_t>(box.front().size()) != count) {
        throw std::logic_error("ThreadGroup::recv: expected " + std::to_string(count) +
                               " floats, the message has " + std::to_string(box.front().size()));
      }
      std::memcpy(data, box.front().data(), static_cast<std::size_t>(count) * sizeof(float));
      box.pop_front();
    }

    struct Pending {
      float* data;
      std::int64_t count;
      std::int64_t id;
    };

    ThreadGroup& group;
    int me;
    std::vector<float> sum;
    Counts counts;
    std::vector<Pending> pending;  ///< deferred requests, oldest first
    std::int64_t next_id = 0;
  };

  void post(int rank, const void* p) {
    std::lock_guard<std::mutex> lock(mu_);
    slots_[static_cast<std::size_t>(rank)] = p;
  }

  void barrier() {
    std::unique_lock<std::mutex> lock(mu_);
    if (aborted_) throw GroupAborted();
    const std::uint64_t generation = generation_;
    if (++arrived_ == world_) {
      arrived_ = 0;
      ++generation_;
      cv_.notify_all();
      return;
    }
    cv_.wait(lock, [&] { return generation_ != generation || aborted_; });
    if (aborted_ && generation_ == generation) throw GroupAborted();
  }

  void abort() {
    std::lock_guard<std::mutex> lock(mu_);
    aborted_ = true;
    cv_.notify_all();
  }

  int world_;
  std::vector<const void*> slots_;
  std::vector<std::unique_ptr<Comm>> comms_;
  std::mutex mu_;
  std::condition_variable cv_;
  int arrived_ = 0;
  std::uint64_t generation_ = 0;
  bool aborted_ = false;
  bool defer_ = false;
  /// Messages in flight, by (sender, receiver), oldest first.
  std::map<std::pair<int, int>, std::deque<std::vector<float>>> mail_;
};

/// tp * stages ranks as threads, in grid_position's layout: world rank
/// w = stage * tp + tp_rank. Rank w's tensor group is stage w / tp's
/// ThreadGroup, its pipeline group tp_rank w % tp's. A rank that throws
/// aborts every group, so no rank is left waiting.
class ThreadGrid {
 public:
  ThreadGrid(int tp, int stages) : tp_(tp), stages_(stages) {
    if (tp < 1 || stages < 1) throw std::invalid_argument("ThreadGrid: tp and stages must be >= 1");
    for (int s = 0; s < stages; ++s) tensor_.push_back(std::make_unique<ThreadGroup>(tp));
    for (int t = 0; t < tp; ++t) pipeline_.push_back(std::make_unique<ThreadGroup>(stages));
  }

  int tp() const { return tp_; }
  int stages() const { return stages_; }
  int size() const { return tp_ * stages_; }
  Communicator& tensor(int rank) {
    return tensor_[static_cast<std::size_t>(rank / tp_)]->comm(rank % tp_);
  }
  Communicator& pipeline(int rank) {
    return pipeline_[static_cast<std::size_t>(rank % tp_)]->comm(rank / tp_);
  }

  /// As ThreadGroup::run, over every rank of the grid.
  void run(const std::function<void(int rank)>& body) {
    for (auto& g : tensor_) g->begin_run();
    for (auto& g : pipeline_) g->begin_run();
    const int world = size();
    std::vector<std::exception_ptr> errors(static_cast<std::size_t>(world));
    std::vector<std::thread> threads;
    for (int r = 0; r < world; ++r) {
      threads.emplace_back([&, r] {
        try {
          body(r);
        } catch (...) {
          errors[static_cast<std::size_t>(r)] = std::current_exception();
          for (auto& g : tensor_) g->abort();
          for (auto& g : pipeline_) g->abort();
        }
      });
    }
    for (std::thread& t : threads) t.join();
    std::exception_ptr aborted;
    for (const std::exception_ptr& e : errors) {
      if (!e) continue;
      try {
        std::rethrow_exception(e);
      } catch (const GroupAborted&) {
        aborted = e;
      } catch (...) {
        throw;
      }
    }
    if (aborted) std::rethrow_exception(aborted);
  }

 private:
  int tp_, stages_;
  std::vector<std::unique_ptr<ThreadGroup>> tensor_;
  std::vector<std::unique_ptr<ThreadGroup>> pipeline_;
};

}  // namespace minillm::test

#endif  // MINILLM_TESTS_PARALLEL_THREAD_GROUP_H
