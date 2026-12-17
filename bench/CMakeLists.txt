# The benchmark executable — owned by workflow 10-bench-ci.

add_executable(minillm_bench
  bench_main.cpp)
target_link_libraries(minillm_bench
  PRIVATE minillm_model)

# The tensor-parallel study (docs/distributed.md): run under mpirun.
if(MINILLM_MPI)
  add_executable(minillm_mpi_bench
    mpi_bench.cpp)
  target_link_libraries(minillm_mpi_bench
    PRIVATE minillm_mpi MPI::MPI_CXX)

  # The same benchmark with a PMPI profiling layer (mpi/pmpi_profile.cpp)
  # linked in as objects, so its MPI_* definitions take precedence over
  # libmpi's: it prints MPIPROF lines at MPI_Finalize, an account of the MPI
  # traffic that does not rely on MpiCommunicator's own timers.
  add_library(minillm_pmpi OBJECT mpi/pmpi_profile.cpp)
  target_link_libraries(minillm_pmpi PRIVATE minillm_common MPI::MPI_CXX)
  add_executable(minillm_mpi_bench_pmpi
    mpi_bench.cpp
    $<TARGET_OBJECTS:minillm_pmpi>)
  target_link_libraries(minillm_mpi_bench_pmpi
    PRIVATE minillm_mpi MPI::MPI_CXX)
endif()
