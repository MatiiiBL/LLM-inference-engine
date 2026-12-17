// A minimal PMPI profiling layer (in the spirit of mpiP): counts, bytes and
// time of every MPI collective the engine calls, independent of
// MpiCommunicator's own MPI_Wtime counters, so the two can be checked
// against each other.
//
// The MPI standard's profiling interface: every MPI_X is also callable as
// PMPI_X, so a library that defines MPI_X itself, times the call and
// forwards it to PMPI_X sees every call the program makes, without the
// program changing. It is linked into minillm_mpi_bench_pmpi as an object
// library, so the executable's own definitions win over libmpi's on both
// ELF and Mach-O.
//
// At MPI_Finalize every rank sends its totals to rank 0, which prints one
// line per (call, message-size bucket):
//
//   MPIPROF {"np":4,"call":"MPI_Allreduce","bucket_bytes":4096,"calls":...,
//            "bytes":...,"s_min":...,"s_mean":...,"s_max":...}
//
// where s_min/mean/max are over ranks of each rank's total seconds in that
// bucket. Buckets are powers of 4 of the payload one rank contributes.

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

enum Call { kAllreduce, kIallreduce, kTest, kWait, kAllgatherv, kBcast, kBarrier, kCalls };
constexpr const char* kNames[kCalls] = {"MPI_Allreduce", "MPI_Iallreduce", "MPI_Test", "MPI_Wait",
                                        "MPI_Allgatherv", "MPI_Bcast", "MPI_Barrier"};
constexpr int kBuckets = 16;  // 1 B, 4 B, ... 4^15 B = 1 GiB and up

struct Cell {
  double calls = 0, bytes = 0, seconds = 0;
};
std::array<std::array<Cell, kBuckets>, kCalls> g_cells;

int bucket_of(std::int64_t bytes) {
  int b = 0;
  while (b + 1 < kBuckets && (std::int64_t{1} << (2 * (b + 1))) <= bytes) ++b;
  return b;
}

std::int64_t payload(int count, MPI_Datatype type) {
  int size = 0;
  PMPI_Type_size(type, &size);
  return static_cast<std::int64_t>(count) * size;
}

void add(Call c, std::int64_t bytes, double seconds) {
  Cell& cell = g_cells[c][static_cast<std::size_t>(bucket_of(bytes))];
  cell.calls += 1;
  cell.bytes += static_cast<double>(bytes);
  cell.seconds += seconds;
}

void report() {
  int rank = 0, np = 1;
  PMPI_Comm_rank(MPI_COMM_WORLD, &rank);
  PMPI_Comm_size(MPI_COMM_WORLD, &np);
  constexpr int n = kCalls * kBuckets * 3;
  std::vector<double> mine;
  mine.reserve(n);
  for (const auto& call : g_cells) {
    for (const Cell& c : call) {
      mine.push_back(c.calls);
      mine.push_back(c.bytes);
      mine.push_back(c.seconds);
    }
  }
  std::vector<double> all(rank == 0 ? static_cast<std::size_t>(n) * np : 0);
  PMPI_Gather(mine.data(), n, MPI_DOUBLE, all.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  if (rank != 0) return;
  for (int c = 0; c < kCalls; ++c) {
    for (int b = 0; b < kBuckets; ++b) {
      const int at = (c * kBuckets + b) * 3;
      double calls = 0, bytes = 0, lo = 1e300, hi = 0, sum = 0;
      for (int r = 0; r < np; ++r) {
        const double* x = all.data() + static_cast<std::size_t>(r) * n + at;
        calls = std::max(calls, x[0]);
        bytes = std::max(bytes, x[1]);
        lo = std::min(lo, x[2]);
        hi = std::max(hi, x[2]);
        sum += x[2];
      }
      if (calls == 0) continue;
      std::printf(
          "MPIPROF {\"np\":%d,\"call\":\"%s\",\"bucket_bytes\":%lld,\"calls\":%.0f,\"bytes\":%.0f,"
          "\"s_min\":%.6f,\"s_mean\":%.6f,\"s_max\":%.6f}\n",
          np, kNames[c], static_cast<long long>(std::int64_t{1} << (2 * b)), calls, bytes, lo,
          sum / np, hi);
    }
  }
  std::fflush(stdout);
}

}  // namespace

extern "C" {

int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype type, MPI_Op op,
                  MPI_Comm comm) {
  const double t0 = PMPI_Wtime();
  const int rc = PMPI_Allreduce(sendbuf, recvbuf, count, type, op, comm);
  add(kAllreduce, payload(count, type), PMPI_Wtime() - t0);
  return rc;
}

int MPI_Iallreduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype type, MPI_Op op,
                   MPI_Comm comm, MPI_Request* request) {
  const double t0 = PMPI_Wtime();
  const int rc = PMPI_Iallreduce(sendbuf, recvbuf, count, type, op, comm, request);
  add(kIallreduce, payload(count, type), PMPI_Wtime() - t0);
  return rc;
}

// MpiCommunicator::progress() (--overlap): MPI_Test on each outstanding
// request between chunks.
int MPI_Test(MPI_Request* request, int* flag, MPI_Status* status) {
  const double t0 = PMPI_Wtime();
  const int rc = PMPI_Test(request, flag, status);
  add(kTest, 0, PMPI_Wtime() - t0);
  return rc;
}

int MPI_Wait(MPI_Request* request, MPI_Status* status) {
  const double t0 = PMPI_Wtime();
  const int rc = PMPI_Wait(request, status);
  add(kWait, 0, PMPI_Wtime() - t0);
  return rc;
}

int MPI_Allgatherv(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf,
                   const int recvcounts[], const int displs[], MPI_Datatype recvtype,
                   MPI_Comm comm) {
  const double t0 = PMPI_Wtime();
  const int rc = PMPI_Allgatherv(sendbuf, sendcount, sendtype, recvbuf, recvcounts, displs,
                                 recvtype, comm);
  add(kAllgatherv, payload(sendcount, sendtype), PMPI_Wtime() - t0);
  return rc;
}

int MPI_Bcast(void* buffer, int count, MPI_Datatype type, int root, MPI_Comm comm) {
  const double t0 = PMPI_Wtime();
  const int rc = PMPI_Bcast(buffer, count, type, root, comm);
  add(kBcast, payload(count, type), PMPI_Wtime() - t0);
  return rc;
}

int MPI_Barrier(MPI_Comm comm) {
  const double t0 = PMPI_Wtime();
  const int rc = PMPI_Barrier(comm);
  add(kBarrier, 0, PMPI_Wtime() - t0);
  return rc;
}

int MPI_Finalize(void) {
  report();
  return PMPI_Finalize();
}

}  // extern "C"
