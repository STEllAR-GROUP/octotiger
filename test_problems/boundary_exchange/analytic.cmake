# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

if(KERNEL STREQUAL "AMR_CUDA")
  set(gpu_options --number_gpus=1 --executors_per_gpu=2)
endif()
execute_process(
  COMMAND "${SOLVER}" --hpx:threads=3 --hpx:bind=none
    "--config_file=${CMAKE_CURRENT_LIST_DIR}/../amr/amr.ini"
    --disable_output=true --amr_boundary_kernel_type=${KERNEL} ${gpu_options}
  RESULT_VARIABLE status OUTPUT_VARIABLE output)

# The refinement plane has 8 x 8 fine faces. Require zero absolute and
# relative errors over a positive sample volume, and successful cleanup.
if(NOT status STREQUAL "0"
    OR NOT output MATCHES "\n64 amr boundaries[\r\n]"
    OR NOT output MATCHES "AMR Error: 0[.]0+e[+]00 [1-9][.][0-9]+e[+-][0-9]+ 0[.]0+e[+]00")
  message(FATAL_ERROR "${KERNEL} analytic exchange failed (exit ${status})\n${output}")
endif()
