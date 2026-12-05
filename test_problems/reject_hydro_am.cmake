file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/reject_hydro_am.ini" "correct_am_hydro=on\n")
foreach(option "--correct_am_hydro=on" "--angmom=on" "--config_file=${CMAKE_CURRENT_BINARY_DIR}/reject_hydro_am.ini")
  execute_process(COMMAND "${OCTOTIGER}" --hpx:threads=1 "${option}" --stop_step=0
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE output TIMEOUT 30)
  if(status STREQUAL "0" OR NOT output MATCHES "correct_am_hydro must be off")
    message(FATAL_ERROR "Expected startup to reject ${option}, got ${status}\n${output}")
  endif()
endforeach()
