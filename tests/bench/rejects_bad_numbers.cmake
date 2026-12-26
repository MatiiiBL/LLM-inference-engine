# ctest `bench_args`: minillm_bench, and minillm_mpi_bench where it is built,
# refuse a number that is malformed or out of range instead of running with
# another one. Nothing is timed: --model-dir names no model, so even a number
# let through by mistake stops there.
#
#   cmake -DBENCH=... [-DMPI_BENCH=... -DLAUNCH=mpiexec;-n;2 [-DPOSTFLAGS=...]]
#         -P rejects_bad_numbers.cmake

cmake_minimum_required(VERSION 3.24)

# rejects(<status> <flag> <value> <command>...): the command with the flag
# exits with <status> and names the flag and the value.
function(rejects status flag value)
  execute_process(COMMAND ${ARGN} --model-dir /nonexistent ${flag} ${value} ${POSTFLAGS}
                  INPUT_FILE /dev/null
                  OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE code)
  string(FIND "${err}" "${flag} needs an integer" message)
  string(FIND "${err}" "got '${value}'" got)
  if(NOT code EQUAL status OR message EQUAL -1 OR got EQUAL -1)
    message(FATAL_ERROR "${flag} ${value}: exit status ${code}, expected ${status} and a message "
                        "naming both:\n${out}\n${err}")
  endif()
endfunction()

# 4294967299 is 3 and 4294967297 is 1 once cut to 32 bits.
foreach(value 1e3 2 4294967299 99999999999999999999)
  rejects(1 --samples ${value} ${BENCH})
endforeach()
rejects(1 --prompt-tokens 99999999999999999999 ${BENCH})

if(MPI_BENCH)
  foreach(value 1e3 0 4294967297 99999999999999999999)
    rejects(2 --reps ${value} ${LAUNCH} ${MPI_BENCH})
  endforeach()
  rejects(2 --prompt-tokens 99999999999999999999 ${LAUNCH} ${MPI_BENCH})
  rejects(2 --pp 4294967297 ${LAUNCH} ${MPI_BENCH})
endif()
