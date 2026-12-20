// MpiCommunicator and MpiSession (include/minillm/mpi_communicator.h).
//
// MPI counts are int. Every count is checked against INT_MAX before the
// call, so a huge tensor fails with a message instead of wrapping.

#include "minillm/mpi_communicator.h"

#include <mpi.h>

#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace minillm {
namespace {

void check(int code, const char* what) {
  if (code == MPI_SUCCESS) return;
  char text[MPI_MAX_ERROR_STRING];
  int len = 0;
  MPI_Error_string(code, text, &len);
  throw std::runtime_error(std::string("MpiCommunicator: ") + what + " failed: " +
                           std::string(text, static_cast<std::size_t>(len)));
}

int to_int(std::int64_t n, const char* what) {
  if (n < 0 || n > INT_MAX) {
    throw std::invalid_argument(std::string("MpiCommunicator: ") + what + " " + std::to_string(n) +
                                " does not fit an MPI count");
  }
  return static_cast<int>(n);
}

}  // namespace

MpiSession::MpiSession(int* argc, char*** argv) {
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (initialized) throw std::runtime_error("MpiSession: MPI is already initialized");
  int provided = 0;
  check(MPI_Init_thread(argc, argv, MPI_THREAD_FUNNELED, &provided), "MPI_Init_thread");
  if (provided < MPI_THREAD_FUNNELED) {
    MPI_Finalize();
    throw std::runtime_error("MpiSession: MPI does not provide MPI_THREAD_FUNNELED");
  }
  MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
  MPI_Comm_size(MPI_COMM_WORLD, &size_);
}

MpiSession::~MpiSession() { MPI_Finalize(); }

double mpi_wtime() { return MPI_Wtime(); }

struct MpiCommunicator::Impl {
  MPI_Comm comm = MPI_COMM_NULL;
  int rank = 0;
  int size = 1;
  Stats stats;
  bool sync_timing = false;
  std::vector<int> counts, displs;  ///< allgatherv's, reused

  /// One non-blocking allreduce: its MPI request (MPI_REQUEST_NULL once
  /// MPI_Test or MPI_Wait has completed it), its Request::id, and whether
  /// wait() is still due.
  struct Slot {
    MPI_Request request = MPI_REQUEST_NULL;
    std::int64_t id = -1;
    bool in_use = false;
  };
  /// A slot is reused once waited for, so this stops growing at the most
  /// requests ever in flight at once; ids are not reused, so a stale
  /// Request never names a newer one.
  std::vector<Slot> slots;
  std::int64_t outstanding = 0;
  std::int64_t next_id = 0;

  /// The outstanding slot holding `id`, or nullptr.
  Slot* find(std::int64_t id) {
    for (Slot& s : slots) {
      if (s.in_use && s.id == id) return &s;
    }
    return nullptr;
  }

  /// The barrier before a timed collective, when sync timing is on.
  void wait(OpStats& op) {
    if (!sync_timing) return;
    const double t0 = MPI_Wtime();
    check(MPI_Barrier(comm), "MPI_Barrier");
    op.wait_seconds += MPI_Wtime() - t0;
    op.syncs += 1;
  }
};

MpiCommunicator::MpiCommunicator() : impl_(std::make_unique<Impl>()) {
  check(MPI_Comm_dup(MPI_COMM_WORLD, &impl_->comm), "MPI_Comm_dup");
  MPI_Comm_rank(impl_->comm, &impl_->rank);
  MPI_Comm_size(impl_->comm, &impl_->size);
}

MpiCommunicator::MpiCommunicator(int color, int key) : impl_(std::make_unique<Impl>()) {
  check(MPI_Comm_split(MPI_COMM_WORLD, color, key, &impl_->comm), "MPI_Comm_split");
  MPI_Comm_rank(impl_->comm, &impl_->rank);
  MPI_Comm_size(impl_->comm, &impl_->size);
}

MpiCommunicator::~MpiCommunicator() {
  // A communicator that outlives MPI_Finalize (a function-local static, say)
  // has nothing left to free.
  int finalized = 0;
  MPI_Finalized(&finalized);
  if (!finalized && impl_ && impl_->comm != MPI_COMM_NULL) MPI_Comm_free(&impl_->comm);
}

int MpiCommunicator::rank() const { return impl_->rank; }
int MpiCommunicator::size() const { return impl_->size; }

void MpiCommunicator::allreduce_sum(float* data, std::int64_t count) {
  Impl& m = *impl_;
  const int n = to_int(count, "allreduce count");
  m.wait(m.stats.allreduce);
  const double t0 = MPI_Wtime();
  check(MPI_Allreduce(MPI_IN_PLACE, data, n, MPI_FLOAT, MPI_SUM, m.comm), "MPI_Allreduce");
  OpStats& op = m.stats.allreduce;
  op.seconds += MPI_Wtime() - t0;
  op.calls += 1;
  op.bytes += count * static_cast<std::int64_t>(sizeof(float));
}

void MpiCommunicator::allgatherv(const float* send, float* recv,
                                 std::span<const std::int64_t> counts,
                                 std::span<const std::int64_t> displs) {
  Impl& m = *impl_;
  const auto size = static_cast<std::size_t>(m.size);
  if (counts.size() != size || displs.size() != size) {
    throw std::invalid_argument("MpiCommunicator::allgatherv: counts and displs need " +
                                std::to_string(m.size) + " entries");
  }
  m.counts.resize(size);
  m.displs.resize(size);
  for (std::size_t r = 0; r < size; ++r) {
    m.counts[r] = to_int(counts[r], "allgatherv count");
    m.displs[r] = to_int(displs[r], "allgatherv displacement");
  }
  const int mine = m.counts[static_cast<std::size_t>(m.rank)];
  // A send buffer that is already this rank's place in recv is MPI's
  // in-place case; passed as itself it would alias recv, which MPI forbids
  // (MPICH-family libraries reject it).
  const bool in_place = send == recv + m.displs[static_cast<std::size_t>(m.rank)];
  m.wait(m.stats.allgather);
  const double t0 = MPI_Wtime();
  check(MPI_Allgatherv(in_place ? MPI_IN_PLACE : send, mine, MPI_FLOAT, recv, m.counts.data(),
                       m.displs.data(), MPI_FLOAT, m.comm),
        "MPI_Allgatherv");
  OpStats& op = m.stats.allgather;
  op.seconds += MPI_Wtime() - t0;
  op.calls += 1;
  op.bytes += static_cast<std::int64_t>(mine) * static_cast<std::int64_t>(sizeof(float));
}

void MpiCommunicator::broadcast(void* data, std::int64_t bytes, int root) {
  Impl& m = *impl_;
  const int n = to_int(bytes, "broadcast size");
  m.wait(m.stats.broadcast);
  const double t0 = MPI_Wtime();
  check(MPI_Bcast(data, n, MPI_BYTE, root, m.comm), "MPI_Bcast");
  OpStats& op = m.stats.broadcast;
  op.seconds += MPI_Wtime() - t0;
  op.calls += 1;
  op.bytes += bytes;
}

void MpiCommunicator::send(const float* data, std::int64_t count, int dest) {
  Impl& m = *impl_;
  const int n = to_int(count, "send count");
  const double t0 = MPI_Wtime();
  check(MPI_Send(data, n, MPI_FLOAT, dest, 0, m.comm), "MPI_Send");
  OpStats& op = m.stats.send;
  op.seconds += MPI_Wtime() - t0;
  op.calls += 1;
  op.bytes += count * static_cast<std::int64_t>(sizeof(float));
}

void MpiCommunicator::recv(float* data, std::int64_t count, int src) {
  Impl& m = *impl_;
  const int n = to_int(count, "recv count");
  const double t0 = MPI_Wtime();
  MPI_Status status;
  check(MPI_Recv(data, n, MPI_FLOAT, src, 0, m.comm, &status), "MPI_Recv");
  int got = 0;
  MPI_Get_count(&status, MPI_FLOAT, &got);
  if (got != n) {
    throw std::runtime_error("MpiCommunicator::recv: expected " + std::to_string(n) +
                             " floats from rank " + std::to_string(src) + ", got " +
                             std::to_string(got));
  }
  OpStats& op = m.stats.recv;
  op.seconds += MPI_Wtime() - t0;
  op.calls += 1;
  op.bytes += count * static_cast<std::int64_t>(sizeof(float));
}

Communicator::Request MpiCommunicator::start_allreduce_sum(float* data, std::int64_t count) {
  Impl& m = *impl_;
  const int n = to_int(count, "allreduce count");
  std::size_t free = 0;
  while (free < m.slots.size() && m.slots[free].in_use) ++free;
  if (free == m.slots.size()) m.slots.emplace_back();
  Impl::Slot& slot = m.slots[free];
  const double t0 = MPI_Wtime();
  check(MPI_Iallreduce(MPI_IN_PLACE, data, n, MPI_FLOAT, MPI_SUM, m.comm, &slot.request),
        "MPI_Iallreduce");
  AsyncStats& op = m.stats.iallreduce;
  op.start_seconds += MPI_Wtime() - t0;
  op.calls += 1;
  op.bytes += count * static_cast<std::int64_t>(sizeof(float));
  slot.id = m.next_id++;
  slot.in_use = true;
  ++m.outstanding;
  return Request{slot.id};
}

void MpiCommunicator::wait(Request request) {
  Impl& m = *impl_;
  Impl::Slot* found = m.find(request.id);
  if (found == nullptr) {
    throw std::invalid_argument("MpiCommunicator::wait: request " + std::to_string(request.id) +
                                " is not outstanding");
  }
  Impl::Slot& slot = *found;
  // A request progress() has completed is already MPI_REQUEST_NULL, and
  // MPI_Wait returns at once.
  const double t0 = MPI_Wtime();
  check(MPI_Wait(&slot.request, MPI_STATUS_IGNORE), "MPI_Wait");
  m.stats.iallreduce.wait_seconds += MPI_Wtime() - t0;
  slot.in_use = false;
  --m.outstanding;
}

void MpiCommunicator::progress() {
  Impl& m = *impl_;
  if (m.outstanding == 0) return;
  const double t0 = MPI_Wtime();
  for (Impl::Slot& slot : m.slots) {
    if (!slot.in_use || slot.request == MPI_REQUEST_NULL) continue;
    int done = 0;
    check(MPI_Test(&slot.request, &done, MPI_STATUS_IGNORE), "MPI_Test");
    if (done != 0) m.stats.iallreduce.done_before_wait += 1;
  }
  m.stats.iallreduce.progress_seconds += MPI_Wtime() - t0;
}

std::int64_t MpiCommunicator::outstanding() const { return impl_->outstanding; }

void MpiCommunicator::barrier() { check(MPI_Barrier(impl_->comm), "MPI_Barrier"); }

const MpiCommunicator::Stats& MpiCommunicator::stats() const { return impl_->stats; }

void MpiCommunicator::reset_stats() { impl_->stats = Stats{}; }

void MpiCommunicator::set_sync_timing(bool on) { impl_->sync_timing = on; }

bool MpiCommunicator::sync_timing() const { return impl_->sync_timing; }

}  // namespace minillm
