// minillm — mpi_communicator.h
//
// The Communicator of parallel.h over MPI, one rank per process. Built only
// with -DMINILLM_MPI=ON (library minillm_mpi); nothing else in the engine
// links MPI. This header does not include <mpi.h>.
//
// Every collective is timed with MPI_Wtime, per kind, so a caller can split
// a forward pass into compute and communication. MPI_Wtime around a
// blocking collective measures two things at once: the wait for the slowest
// rank to arrive (load imbalance) and the transfer itself. With
// set_sync_timing(true) each collective is preceded by a timed MPI_Barrier:
// wait_seconds is then the time to the last rank's arrival plus the
// barrier's own latency (a caller can measure an idle barrier and subtract
// it per sync), and seconds is the collective started in step, without
// arrival skew. A diagnostic mode, off by default: it adds one barrier per
// collective.

#ifndef MINILLM_MPI_COMMUNICATOR_H
#define MINILLM_MPI_COMMUNICATOR_H

#include <cstdint>
#include <memory>
#include <span>

#include "minillm/parallel.h"

namespace minillm {

/// MPI_Init_thread / MPI_Finalize, scoped. MPI_THREAD_FUNNELED: only the
/// thread that created the session calls MPI; the kernel pool's workers
/// never do. Throws std::runtime_error if MPI is already initialized or
/// cannot provide that thread level.
class MpiSession {
 public:
  MpiSession(int* argc, char*** argv);
  ~MpiSession();
  MpiSession(const MpiSession&) = delete;
  MpiSession& operator=(const MpiSession&) = delete;

  /// Rank and size in MPI_COMM_WORLD.
  int rank() const { return rank_; }
  int size() const { return size_; }

 private:
  int rank_ = 0;
  int size_ = 1;
};

/// Seconds since an arbitrary epoch, MPI_Wtime.
double mpi_wtime();

class MpiCommunicator final : public Communicator {
 public:
  /// One collective kind's counters since the last reset_stats().
  struct OpStats {
    std::int64_t calls = 0;
    std::int64_t bytes = 0;     ///< payload bytes per rank: what each rank contributes
    double seconds = 0.0;       ///< inside the collective
    double wait_seconds = 0.0;  ///< in the barrier before it (sync timing only)
    std::int64_t syncs = 0;     ///< barriers before it (sync timing only)
  };
  struct Stats {
    OpStats allreduce;
    OpStats allgather;
    OpStats broadcast;
    double total_seconds() const {
      return allreduce.seconds + allreduce.wait_seconds + allgather.seconds +
             allgather.wait_seconds + broadcast.seconds + broadcast.wait_seconds;
    }
  };

  /// A duplicate of MPI_COMM_WORLD, so the engine's collectives never match
  /// a caller's by accident. MPI must be initialized (MpiSession).
  MpiCommunicator();
  ~MpiCommunicator() override;
  MpiCommunicator(const MpiCommunicator&) = delete;
  MpiCommunicator& operator=(const MpiCommunicator&) = delete;

  int rank() const override;
  int size() const override;
  /// MPI_Allreduce(MPI_IN_PLACE, MPI_FLOAT, MPI_SUM).
  void allreduce_sum(float* data, std::int64_t count) override;
  /// MPI_Allgatherv of MPI_FLOAT.
  void allgatherv(const float* send, float* recv, std::span<const std::int64_t> counts,
                  std::span<const std::int64_t> displs) override;
  /// MPI_Bcast of MPI_BYTE.
  void broadcast(void* data, std::int64_t bytes, int root) override;

  /// MPI_Barrier, untimed.
  void barrier();

  const Stats& stats() const;
  void reset_stats();
  /// Diagnostic: a timed barrier before every collective (see above).
  void set_sync_timing(bool on);
  bool sync_timing() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace minillm

#endif  // MINILLM_MPI_COMMUNICATOR_H
