# CPU backend (src/backends/cpu): the qwen35 dense / qwen35moe engine on the host, no GPU.
# The AVX2 / FMA / F16C kernels carry __attribute__((target(...))) and run only after a cpuid check; every other line is
# built for the baseline ISA, so the same binary runs (scalar) on CPUs without AVX2.

set(TQ_CPU_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src/backends/cpu)
set(TQLLM_CPU_SOURCES
  src/experts/cpu_moe.cpp
  src/experts/cpu_kquant.cpp
  ${TQ_CPU_SRC}/cpu_simd_kernels.cpp
  ${TQ_CPU_SRC}/cpu_tile_gemm.cpp
  ${TQ_CPU_SRC}/cpu_requant.cpp
  ${TQ_CPU_SRC}/engine_qwen35_cpu.cpp
  ${TQ_CPU_SRC}/builtin_cpu.cpp
)
# the backend's sources go into tqllm itself: register_builtin_engines() (builtin_cpu.cpp) is called by registry.cpp
target_sources(tqllm PRIVATE ${TQLLM_CPU_SOURCES} src/engine/model.cpp src/engine/registry.cpp src/formats/weight/dequant.cpp
               src/formats/weight/tqsense.cpp $<TARGET_OBJECTS:tqllm-gguf-mapped-host>)
target_include_directories(tqllm PRIVATE ${TQ_CPU_SRC})
target_link_libraries(tqllm PUBLIC Threads::Threads)
target_compile_definitions(tqllm PUBLIC TQLLM_WITH_CPU=1)

if(BUILD_TESTING)
  add_executable(test-cpu-backend tests/cpu_backend_ops.cpp)
  target_include_directories(test-cpu-backend PRIVATE ${TQ_CPU_SRC} ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/experts)
  target_link_libraries(test-cpu-backend PRIVATE tqllm)
  add_test(NAME cpu-backend COMMAND test-cpu-backend)
  set_tests_properties(cpu-backend PROPERTIES LABELS cpu)
  add_executable(test-cpu-prompt-reuse tests/cpu_prompt_reuse.cpp)  # what the CPU engine says it reused, on a tiny model
  target_include_directories(test-cpu-prompt-reuse PRIVATE ${TQ_CPU_SRC} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(test-cpu-prompt-reuse PRIVATE tqllm)
  add_test(NAME cpu-prompt-reuse COMMAND test-cpu-prompt-reuse)
  set_tests_properties(cpu-prompt-reuse PROPERTIES LABELS cpu)
endif()

# the OpenAI-compatible server over the CPU engine (tools/tqserve.cpp: its CUDA parts are under TQLLM_WITH_CUDA)
add_executable(tqserve tools/tqserve.cpp)
target_include_directories(tqserve PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/tools ${CMAKE_CURRENT_SOURCE_DIR}/src
                           ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(tqserve PRIVATE tqllm tqjinja)
target_compile_definitions(tqserve PRIVATE TQLLM_COMMIT="${TQLLM_COMMIT}")
install(TARGETS tqserve RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
