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
endif()
