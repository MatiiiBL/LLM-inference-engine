# The benchmark executable — owned by workflow 10-bench-ci.

add_executable(minillm_bench
  bench_main.cpp)
target_link_libraries(minillm_bench
  PRIVATE minillm_model)

# Speculative decoding and the paged KV cache get executables of their own:
# short runs, run by hand (nice -n 19), outside ci/run.sh's bench stage. Both
# print minillm_bench's BENCH line format. The speculative one tokenizes real
# prompts: acceptance rates measured on synthetic ids would mean nothing.
add_executable(minillm_bench_spec
  bench_spec.cpp)
target_link_libraries(minillm_bench_spec
  PRIVATE minillm_speculative minillm_tokenizer)

add_executable(minillm_bench_paged
  bench_paged.cpp)
target_link_libraries(minillm_bench_paged
  PRIVATE minillm_model)
