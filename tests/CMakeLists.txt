# One test executable per module. Like src/CMakeLists.txt, every file a Wave 1
# workflow will own is already listed, so no workflow edits a build file.
#
# Add test cases to the files that exist. If you are convinced you need a new
# source file, stop and report it.

# --- shared harness: npy reader, allclose, oracle paths, tolerances ---------
add_library(minillm_test_common STATIC
  common/npy.cpp
  common/allclose.cpp
  common/oracle.cpp)
target_include_directories(minillm_test_common PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(minillm_test_common PUBLIC minillm_tensor doctest::doctest)
target_compile_definitions(minillm_test_common PUBLIC
  MINILLM_ORACLE_DIR="${MINILLM_ORACLE_DIR}"
  MINILLM_MODELS_DIR="${MINILLM_MODELS_DIR}")

# Each test links only its own module: ops, attention and model re-export
# everything below them (including minillm_ops_ref, the oracle every
# comparison needs), so a test never has to name a transitive dependency.
#
# minillm_add_test(<name> SOURCES ... LIBS ...)
#   builds tests/<name> into the executable test_<name> and registers it with
#   ctest under <name>.
function(minillm_add_test name)
  cmake_parse_arguments(ARG "" "" "SOURCES;LIBS" ${ARGN})
  add_executable(test_${name} ${ARG_SOURCES} "${CMAKE_CURRENT_SOURCE_DIR}/common/doctest_main.cpp")
  target_link_libraries(test_${name} PRIVATE minillm_test_common ${ARG_LIBS})
  add_test(NAME ${name} COMMAND test_${name})
  set_tests_properties(${name} PROPERTIES TIMEOUT 600)
endfunction()

# --- complete in Phase 0 ---------------------------------------------------
minillm_add_test(tensor
  SOURCES tensor/test_tensor.cpp
  LIBS minillm_tensor)

minillm_add_test(ops_ref
  SOURCES
    ops_ref/test_elementwise.cpp
    ops_ref/test_matmul.cpp
    ops_ref/test_norm.cpp
    ops_ref/test_rope.cpp
    ops_ref/test_attention.cpp
  LIBS minillm_ops_ref)

# --- Wave 1: each workflow owns exactly one of these -----------------------
minillm_add_test(loader
  SOURCES loader/test_loader.cpp
  LIBS minillm_loader)

minillm_add_test(tokenizer
  SOURCES tokenizer/test_tokenizer.cpp
  LIBS minillm_tokenizer)

# norm (which tests ops::embedding) and matmul also link the loader: the
# reference for a Q8_0 weight is ref:: on convert_to_f32 of it.
minillm_add_test(norm
  SOURCES norm/test_norm.cpp
  LIBS minillm_ops minillm_loader)

minillm_add_test(matmul
  SOURCES matmul/test_matmul.cpp
  LIBS minillm_ops minillm_loader)

minillm_add_test(rope
  SOURCES rope/test_rope.cpp
  LIBS minillm_ops)

minillm_add_test(attention
  SOURCES attention/test_attention.cpp attention/test_kv_cache.cpp
  LIBS minillm_attention)

minillm_add_test(sampling
  SOURCES sampling/test_sampler.cpp
  LIBS minillm_sampling)

minillm_add_test(runtime
  SOURCES runtime/test_runtime.cpp
  LIBS minillm_runtime)

minillm_add_test(model
  SOURCES model/test_model.cpp
  LIBS minillm_model)

minillm_add_test(cli
  SOURCES cli/test_cli.cpp
  LIBS minillm_tokenizer minillm_sampling)

# --- tensor parallelism: the plan, the slicing, ranks as threads -----------
minillm_add_test(parallel
  SOURCES parallel/test_parallel.cpp parallel/test_pipeline.cpp
  LIBS minillm_model)

# --- tensor parallelism over MPI (MINILLM_MPI=ON only) ---------------------
# One executable, run under mpiexec at 1, 2 and 4 ranks. Its own main()
# (mpi/mpi_main.cpp) initializes MPI and makes every rank agree on the exit
# status. Labelled `mpi`: `ctest -L mpi` runs just these.
if(MINILLM_MPI)
  add_executable(test_mpi mpi/test_mpi.cpp mpi/test_mpi_pipeline.cpp mpi/mpi_main.cpp)
  target_link_libraries(test_mpi PRIVATE minillm_test_common minillm_mpi MPI::MPI_CXX)
  foreach(np 1 2 4)
    add_test(NAME mpi_np${np}
             COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} ${np} ${MINILLM_MPIEXEC_FLAGS}
                     ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_mpi> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(mpi_np${np} PROPERTIES TIMEOUT 600 LABELS mpi PROCESSORS ${np})
  endforeach()

  # The minillm-mpi binary itself, at 4 ranks, against minillm.
  add_test(NAME mpi_cli
           COMMAND "${CMAKE_COMMAND}"
                   "-DLAUNCH=${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};4;${MINILLM_MPIEXEC_FLAGS};${MPIEXEC_PREFLAGS}"
                   "-DPOSTFLAGS=${MPIEXEC_POSTFLAGS}"
                   "-DMINILLM=$<TARGET_FILE:minillm_cli>"
                   "-DMINILLM_MPI=$<TARGET_FILE:minillm_mpi_cli>"
                   "-DMODEL=${MINILLM_MODELS_DIR}/SmolLM2-135M"
                   -P "${CMAKE_CURRENT_SOURCE_DIR}/mpi/cli_matches_minillm.cmake")
  set_tests_properties(mpi_cli PROPERTIES TIMEOUT 600 LABELS mpi PROCESSORS 4)
endif()

# --- the benchmarks' command lines (no benchmark runs) ----------------------
if(TARGET minillm_bench)
  set(bench_args "-DBENCH=$<TARGET_FILE:minillm_bench>")
  if(TARGET minillm_mpi_bench)
    list(APPEND bench_args "-DMPI_BENCH=$<TARGET_FILE:minillm_mpi_bench>"
         "-DLAUNCH=${MPIEXEC_EXECUTABLE}\;${MPIEXEC_NUMPROC_FLAG}\;2\;${MINILLM_MPIEXEC_FLAGS}\;${MPIEXEC_PREFLAGS}"
         "-DPOSTFLAGS=${MPIEXEC_POSTFLAGS}")
  endif()
  add_test(NAME bench_args
           COMMAND "${CMAKE_COMMAND}" ${bench_args}
                   -P "${CMAKE_CURRENT_SOURCE_DIR}/bench/rejects_bad_numbers.cmake")
  set_tests_properties(bench_args PROPERTIES TIMEOUT 600)
endif()
