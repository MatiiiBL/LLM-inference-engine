// main() for test_mpi: one doctest run per MPI rank.
//
// Every rank runs every test case, in the same order, because the cases
// make collective calls. Rank 0 reports in full; the other ranks print only
// failures (doctest --minimal), so a check that fails on rank 2 alone still
// shows up. All ranks then agree on the exit status, so mpirun's is the
// worst rank's whichever rank it reports.
//
// Each rank runs its kernels on one thread unless MINILLM_TEST_THREADS says
// otherwise: the ranks are the parallelism here, and a pool per rank on a
// shared machine oversubscribes it (kernel-pool stalls under load are a
// known failure mode; see src/runtime/thread_pool.cpp).

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>
#include <mpi.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include "common/oracle.h"
#include "minillm/mpi_communicator.h"
#include "minillm/runtime.h"

int main(int argc, char** argv) {
  minillm::MpiSession mpi(&argc, &argv);
  const char* threads = std::getenv("MINILLM_TEST_THREADS");
  minillm::set_num_threads(threads != nullptr ? std::atoi(threads) : 1);

  doctest::Context context;
  context.applyCommandLine(argc, argv);
  if (mpi.rank() != 0) {
    context.setOption("minimal", true);
    context.setOption("no-version", true);
  }
  const int result = context.run();

  int failed = result != 0 ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (mpi.rank() == 0) {
    minillm::test::print_skip_summary();
    std::printf("[minillm] test_mpi: %d rank(s), %s\n", mpi.size(),
                failed != 0 ? "a rank failed" : "every rank passed");
  }
  return failed;
}
