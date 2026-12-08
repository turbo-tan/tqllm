# Probe before the sanitizer attaches so the test respects the caller's CUDA device visibility.
execute_process(COMMAND "${TEST_BINARY}" --check-device RESULT_VARIABLE probe)
if(probe STREQUAL "77")
  return()
elseif(NOT probe STREQUAL "0")
  message(FATAL_ERROR "CUDA device probe failed: ${probe}")
endif()

execute_process(COMMAND "${SANITIZER}" --tool racecheck --racecheck-report hazard --error-exitcode 1 "${TEST_BINARY}"
                RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE output)
message("${output}")
if(NOT result STREQUAL "0" OR
   NOT output MATCHES "mmq_build_tiles: [1-9][0-9]* cases x [1-9][0-9]* launches, 0 failed launches" OR
   NOT output MATCHES "RACECHECK SUMMARY: 0 hazards displayed \\(0 errors, 0 warnings\\)")
  message(FATAL_ERROR "MMQ tile racecheck did not complete without errors or warnings (exit: ${result})")
endif()
