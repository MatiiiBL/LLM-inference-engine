# ctest `mpi_cli`: runs the minillm-mpi binary itself under mpiexec.
#
# test_mpi and test_parallel cover the library. This covers src/mpi/main.cpp:
# its arguments, generation loop, streaming and exit status. The standard is
# the claim in docs/distributed.md: at 4 ranks it prints what the
# single-process minillm prints for the same prompt, byte for byte.
#
#   cmake -DMINILLM=... -DMINILLM_MPI=... -DLAUNCH=mpiexec;-n;4 -DMODEL=dir
#         [-DPOSTFLAGS=...] -P cli_matches_minillm.cmake

cmake_minimum_required(VERSION 3.24)

# run(<prefix> <command>...): <prefix>_out, <prefix>_err and <prefix>_code.
# mpiexec may give the ranks a terminal, which turns \n into \r\n.
function(run prefix)
  execute_process(COMMAND ${ARGN} INPUT_FILE /dev/null
                  OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE code)
  string(REPLACE "\r" "" out "${out}")
  string(REPLACE "\r" "" err "${err}")
  set(${prefix}_out "${out}" PARENT_SCOPE)
  set(${prefix}_err "${err}" PARENT_SCOPE)
  set(${prefix}_code "${code}" PARENT_SCOPE)
endfunction()

# ids(<variable> <what> <stderr>): the "<what> ids: ..." line of --print-ids.
function(ids variable what err)
  if(NOT err MATCHES "${what} ids:([ 0-9]+)")
    message(FATAL_ERROR "no '${what} ids:' line in:\n${err}")
  endif()
  set(${variable} "${CMAKE_MATCH_1}" PARENT_SCOPE)
endfunction()

# --- errors, which need no checkpoint ---------------------------------------
run(usage ${LAUNCH} ${MINILLM_MPI} --no-such-flag ${POSTFLAGS})
if(NOT usage_code EQUAL 2 OR NOT usage_err MATCHES "unknown argument '--no-such-flag'")
  message(FATAL_ERROR "an unknown flag: exit status ${usage_code}, expected 2:\n${usage_err}")
endif()
run(nowhere ${LAUNCH} ${MINILLM_MPI} --model /nonexistent --prompt x ${POSTFLAGS})
if(nowhere_code EQUAL 0 OR NOT nowhere_err MATCHES "/nonexistent")
  message(FATAL_ERROR "a missing model: exit status ${nowhere_code}:\n${nowhere_err}")
endif()

# A number that is malformed or out of range: every one of the 4 ranks must
# exit with status 2. The shell around each rank reports its status and then
# exits 0, because mpiexec kills the remaining ranks once one of them fails.
foreach(bad "--max-tokens 1e3" "--max-tokens 99999999999999999999" "--max-tokens 0"
            "--threads 2x" "--threads 4294967297" "--pp 2.0" "--microbatches 1e3")
  separate_arguments(bad)
  list(GET bad 0 flag)
  list(GET bad 1 value)
  run(number ${LAUNCH} sh -c [["$@" || echo "status $?"]] sh
      ${MINILLM_MPI} --model /nonexistent --prompt x ${flag} ${value} ${POSTFLAGS})
  string(REGEX MATCHALL "status 2" exits "${number_out}")
  list(LENGTH exits n_exits)
  string(FIND "${number_err}" "${flag} must be an integer" message)
  string(FIND "${number_err}" "got '${value}'" got)
  if(NOT n_exits EQUAL 4 OR message EQUAL -1 OR got EQUAL -1)
    message(FATAL_ERROR "${flag} ${value}: ${n_exits} of 4 ranks exited with status 2:\n"
                        "${number_out}\n${number_err}")
  endif()
endforeach()

# mpiexec can give ranks different arguments. Only the fifth rank's are bad
# here: it must say so, and the other four must stop too, not wait for it.
list(GET LAUNCH 1 numproc_flag)
run(mixed ${LAUNCH} ${MINILLM_MPI} --model /nonexistent --prompt x
    : ${numproc_flag} 1 ${MINILLM_MPI} --max-tokens 1e3 ${POSTFLAGS} TIMEOUT 30)
if(NOT mixed_code EQUAL 2 OR NOT mixed_err MATCHES "--max-tokens must be an integer >= 1, got '1e3'")
  message(FATAL_ERROR "a bad number on one rank only: exit status ${mixed_code}, expected 2:\n"
                      "${mixed_err}")
endif()

if(NOT EXISTS "${MODEL}/model.safetensors")
  # The form ci/run.sh's skip audit reads.
  message("\n[minillm] 1 check(s) skipped:\n"
          "  - mpi_cli: missing checkpoint: ${MODEL}/model.safetensors\n"
          "[minillm] oracle dir: (not used)")
  return()
endif()

# --- the same text and ids as minillm ---------------------------------------
# The first run stops at eos. The second stops at --max-tokens, inside a CJK
# character whose bytes are split across tokens, so its text ends in the
# U+FFFD that only the UTF-8 streaming writes.
set(prompts "def fibonacci(n):" "Tokyo (東京")
set(lengths 64 9)
set(stops "eos" "max-tokens")
foreach(prompt max_tokens stop IN ZIP_LISTS prompts lengths stops)
  set(args --model ${MODEL} --prompt ${prompt} --max-tokens ${max_tokens} --threads 1 --print-ids)
  run(one ${MINILLM} ${args})
  run(tp ${LAUNCH} ${MINILLM_MPI} ${args} ${POSTFLAGS})
  if(NOT one_code EQUAL 0 OR NOT tp_code EQUAL 0)
    message(FATAL_ERROR "'${prompt}': exit status ${one_code} from minillm, ${tp_code} from "
                        "minillm-mpi:\n${one_err}\n${tp_err}")
  endif()
  if(NOT one_err MATCHES "stopped at ${stop}")
    message(FATAL_ERROR "'${prompt}' no longer stops at ${stop}; this test needs one that does:\n"
                        "${one_err}")
  endif()
  foreach(what prompt generated)
    ids(one_ids ${what} "${one_err}")
    ids(tp_ids ${what} "${tp_err}")
    if(NOT one_ids STREQUAL tp_ids)
      message(FATAL_ERROR "'${prompt}': ${what} ids differ\n  minillm:    ${one_ids}\n"
                          "  minillm-mpi:${tp_ids}")
    endif()
  endforeach()
  if(NOT one_out STREQUAL tp_out)
    message(FATAL_ERROR "'${prompt}': the text differs\n--- minillm\n${one_out}\n"
                        "--- minillm-mpi\n${tp_out}")
  endif()
  message(STATUS "'${prompt}': identical ids and text:${tp_ids}")
endforeach()
