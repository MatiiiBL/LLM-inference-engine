# The benchmark executable — owned by workflow 10-bench-ci.

add_executable(minillm_bench
  bench_main.cpp)
target_link_libraries(minillm_bench
  PRIVATE minillm_model)

# The token ids the Q8_0 quality gate scores, found from any working directory.
target_compile_definitions(minillm_bench
  PRIVATE MINILLM_BENCH_QUALITY_IDS="${CMAKE_CURRENT_SOURCE_DIR}/quality/ids.txt")
