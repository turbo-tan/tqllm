# AMD ROCm/HIP backend (src/backends/hip): wave32 RDNA3 / RDNA4 (gfx11xx / gfx12xx).
# Shared files stay free of HIP symbols (tests/test_layering.py); host/runtime code compiles through isolated
# BEFORE PRIVATE spelling aliases in src/backends/hip/shim/.
if(CMAKE_VERSION VERSION_LESS 3.24)
  message(FATAL_ERROR "TQLLM_HIP requires CMake 3.24 or newer (found ${CMAKE_VERSION})")
endif()

# Always target AMD ROCm even on mixed CUDA+ROCm hosts where HIP_PLATFORM may be set to nvidia.
if((DEFINED CMAKE_HIP_PLATFORM AND NOT CMAKE_HIP_PLATFORM STREQUAL "amd") OR
   (DEFINED HIP_PLATFORM AND NOT HIP_PLATFORM STREQUAL "amd"))
  message(FATAL_ERROR "TQLLM_HIP targets AMD ROCm only (CMAKE_HIP_PLATFORM=${CMAKE_HIP_PLATFORM}, HIP_PLATFORM=${HIP_PLATFORM})")
endif()
set(CMAKE_HIP_PLATFORM "amd" CACHE STRING "HIP platform" FORCE)
set(HIP_PLATFORM "amd" CACHE STRING "HIP platform" FORCE)
set(ENV{HIP_PLATFORM} "amd")

# Locate ROCm root and clang HIP compiler before enable_language(HIP) so /opt/rocm works without manual PATH/PREFIX_PATH.
find_program(_tq_hipconfig NAMES hipconfig HINTS "$ENV{ROCM_PATH}/bin" /opt/rocm/bin)
set(TQLLM_ROCM_ROOT "")
if(_tq_hipconfig)
  execute_process(COMMAND "${_tq_hipconfig}" --rocmpath
                  OUTPUT_VARIABLE TQLLM_ROCM_ROOT
                  OUTPUT_STRIP_TRAILING_WHITESPACE
                  ERROR_QUIET)
endif()
if(NOT TQLLM_ROCM_ROOT AND DEFINED ENV{ROCM_PATH} AND EXISTS "$ENV{ROCM_PATH}")
  set(TQLLM_ROCM_ROOT "$ENV{ROCM_PATH}")
elseif(NOT TQLLM_ROCM_ROOT AND EXISTS "/opt/rocm")
  set(TQLLM_ROCM_ROOT "/opt/rocm")
endif()
if(TQLLM_ROCM_ROOT)
  list(PREPEND CMAKE_PREFIX_PATH "${TQLLM_ROCM_ROOT}" "${TQLLM_ROCM_ROOT}/lib/cmake")
endif()
if(NOT CMAKE_HIP_COMPILER AND NOT DEFINED ENV{HIPCXX})
  set(_tq_hip_clang_dir "")
  if(_tq_hipconfig)
    execute_process(COMMAND "${_tq_hipconfig}" --hipclangpath
                    OUTPUT_VARIABLE _tq_hip_clang_dir
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET)
  endif()
  if(_tq_hip_clang_dir AND EXISTS "${_tq_hip_clang_dir}/clang++")
    set(CMAKE_HIP_COMPILER "${_tq_hip_clang_dir}/clang++" CACHE FILEPATH "HIP compiler" FORCE)
  elseif(TQLLM_ROCM_ROOT AND EXISTS "${TQLLM_ROCM_ROOT}/llvm/bin/clang++")
    set(CMAKE_HIP_COMPILER "${TQLLM_ROCM_ROOT}/llvm/bin/clang++" CACHE FILEPATH "HIP compiler" FORCE)
  endif()
endif()

if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR "${CMAKE_HIP_ARCHITECTURES}" STREQUAL "")
  set(CMAKE_HIP_ARCHITECTURES "gfx1100;gfx1201" CACHE STRING
      "AMD HIP target architectures (wave32 RDNA3/RDNA4: gfx11xx, gfx12xx)" FORCE)
endif()

# Resolve "native" and validate every target BEFORE enable_language(HIP) so wave64/unsupported GPUs fail fast.
set(_tq_rdna34_regex "^gfx1[12][0-9a-fA-F][0-9a-fA-F](:[a-zA-Z0-9_+-]+)*$")
set(_tq_resolved_archs "")
foreach(_tq_hip_arch IN LISTS CMAKE_HIP_ARCHITECTURES)
  if(_tq_hip_arch STREQUAL "native")
    find_program(_tq_amdgpu_arch NAMES amdgpu-arch rocm_agent_enumerator
                 HINTS "${TQLLM_ROCM_ROOT}/llvm/bin" "${TQLLM_ROCM_ROOT}/bin" /opt/rocm/llvm/bin /opt/rocm/bin)
    if(NOT _tq_amdgpu_arch)
      message(FATAL_ERROR "CMAKE_HIP_ARCHITECTURES=native requires amdgpu-arch or rocm_agent_enumerator; pass explicit -DCMAKE_HIP_ARCHITECTURES=gfx1100;gfx1201")
    endif()
    execute_process(COMMAND "${_tq_amdgpu_arch}"
                    OUTPUT_VARIABLE _tq_native_out
                    RESULT_VARIABLE _tq_native_rc
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET)
    if(NOT _tq_native_rc EQUAL 0 OR NOT _tq_native_out)
      message(FATAL_ERROR "CMAKE_HIP_ARCHITECTURES=native found no AMD GPU; pass explicit -DCMAKE_HIP_ARCHITECTURES=gfx1100;gfx1201")
    endif()
    string(REGEX REPLACE "[ \t\r\n]+" ";" _tq_native_list "${_tq_native_out}")
    set(_tq_native_found FALSE)
    set(_tq_native_skipped "")
    foreach(_tq_det IN LISTS _tq_native_list)
      if(_tq_det AND NOT _tq_det STREQUAL "gfx000")
        if(_tq_det MATCHES "${_tq_rdna34_regex}")
          list(APPEND _tq_resolved_archs "${_tq_det}")
          set(_tq_native_found TRUE)
        else()
          list(APPEND _tq_native_skipped "${_tq_det}")
        endif()
      endif()
    endforeach()
    if(NOT _tq_native_found)
      message(FATAL_ERROR
        "CMAKE_HIP_ARCHITECTURES=native found no supported wave32 RDNA3/RDNA4 GPU (gfx11xx / gfx12xx); "
        "detected unsupported targets: ${_tq_native_skipped}")
    endif()
    if(_tq_native_skipped)
      list(REMOVE_DUPLICATES _tq_native_skipped)
      message(STATUS "TQLLM_HIP: native ignored unsupported GPU arch(es): ${_tq_native_skipped}")
    endif()
  else()
    list(APPEND _tq_resolved_archs "${_tq_hip_arch}")
  endif()
endforeach()
list(REMOVE_DUPLICATES _tq_resolved_archs)
if(NOT _tq_resolved_archs)
  message(FATAL_ERROR "TQLLM_HIP requires at least one wave32 RDNA3/RDNA4 target (e.g. gfx1100;gfx1201)")
endif()
foreach(_tq_hip_arch IN LISTS _tq_resolved_archs)
  if(NOT _tq_hip_arch MATCHES "${_tq_rdna34_regex}")
    message(FATAL_ERROR
      "TQLLM_HIP requires wave32 RDNA3/RDNA4 targets (gfx11xx / gfx12xx); refusing '${_tq_hip_arch}' "
      "(wave64 CDNA/GCN and older targets are not supported)")
  endif()
endforeach()
set(CMAKE_HIP_ARCHITECTURES "${_tq_resolved_archs}" CACHE STRING
    "AMD HIP target architectures (wave32 RDNA3/RDNA4: gfx11xx, gfx12xx)" FORCE)

# Match CUDA's per-thread default stream semantics (null stream capture and stream-ordered copies).
add_compile_definitions(HIP_API_PER_THREAD_DEFAULT_STREAM=1 $<$<COMPILE_LANGUAGE:HIP>:TQLLM_DEVICE_CODE=1>)
add_compile_options($<$<COMPILE_LANGUAGE:HIP>:-fgpu-default-stream=per-thread>)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
enable_language(HIP)

# Guard against an LLVM 21 AMDGPUAttributorPass (AAPotentialValues) miscompilation that can fold single-store
# workgroup-shared (addrspace(3)) scalar loads across __syncthreads() to the thread-local register (observed in
# ds41_attn.cu::k_idx_topk on both gfx1100 and gfx1201; also protects moe.cu::cpu_post_k and future kernels).
# Pass -nogpuinc -nogpulib so the probe does not depend on default ROCm install paths, and fail closed on Clang >= 21.
list(GET CMAKE_HIP_ARCHITECTURES 0 _tq_hip_probe_arch)
set(_tq_hip_probe_src "${CMAKE_CURRENT_BINARY_DIR}/tqllm_hip_flag_probe.hip")
set(_tq_hip_probe_out "${CMAKE_CURRENT_BINARY_DIR}/tqllm_hip_flag_probe.ll")
file(WRITE "${_tq_hip_probe_src}" "__attribute__((global)) void _tq_probe_noop() {}\n")
execute_process(
  COMMAND "${CMAKE_HIP_COMPILER}" -x hip --cuda-device-only "--offload-arch=${_tq_hip_probe_arch}"
          -nogpuinc -nogpulib -O3 -mllvm -attributor-max-potential-values-iterations=0
          -S -emit-llvm "${_tq_hip_probe_src}" -o "${_tq_hip_probe_out}"
  RESULT_VARIABLE _tq_hip_attr_flag_rc
  OUTPUT_VARIABLE _tq_hip_attr_flag_out
  ERROR_VARIABLE _tq_hip_attr_flag_err
)
file(REMOVE "${_tq_hip_probe_src}" "${_tq_hip_probe_out}")
if(_tq_hip_attr_flag_rc EQUAL 0)
  add_compile_options("$<$<COMPILE_LANGUAGE:HIP>:SHELL:-mllvm -attributor-max-potential-values-iterations=0>")
  message(STATUS "TQLLM_HIP: enabled -mllvm -attributor-max-potential-values-iterations=0 (AMDGPUAttributorPass LDS guard)")
elseif(CMAKE_HIP_COMPILER_ID STREQUAL "Clang" AND CMAKE_HIP_COMPILER_VERSION VERSION_GREATER_EQUAL "21.0")
  message(FATAL_ERROR
    "TQLLM_HIP: ${CMAKE_HIP_COMPILER_ID} ${CMAKE_HIP_COMPILER_VERSION} requires "
    "-mllvm -attributor-max-potential-values-iterations=0 to avoid LLVM 21 AMDGPUAttributorPass LDS miscompilation, "
    "but the compiler probe failed (rc=${_tq_hip_attr_flag_rc}):\n${_tq_hip_attr_flag_err}${_tq_hip_attr_flag_out}")
else()
  message(STATUS "TQLLM_HIP: -mllvm -attributor-max-potential-values-iterations=0 not supported by "
                 "${CMAKE_HIP_COMPILER_ID} ${CMAKE_HIP_COMPILER_VERSION}; skipping LLVM 21 attributor guard")
endif()

find_package(hip REQUIRED)
find_package(hipblas REQUIRED)
find_package(hipblaslt QUIET)

set(TQ_HIP_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src/backends/hip)
set(TQ_HIP_SHIM ${TQ_HIP_SRC}/shim)

set(TQLLM_HIP_CU_SOURCES
  src/core/attention_gen.cu
  src/core/common_kernels.cu
  src/core/norm_rope.cu
  src/experts/moe.cu
  src/experts/moe_common.cu
  src/formats/kv/qsa_gather.cu
  src/formats/weight/gsq_activation.cu
  src/formats/weight/mxfp4_transpose.cu
  src/spec/dflash.cu
  src/spec/gumbel_gpu.cu
  src/vision/vision.cu
  src/models/mistral/nemochonk/nemochonk_kernels.cu
  src/models/mistral/nemochonk/nemochonk_gdp.cu
  src/models/mistral/nemochonk/nemochonk_attn.cu
  src/models/deepseek/ds41/ds41_kernels.cu
  src/models/deepseek/ds41/ds41_attn.cu
  src/models/deepseek/ds41/ds41_attn_mqa.cu
  src/models/deepseek/ds41/ds41_dspark_attn.cu
  src/models/deepseek/ds41/ds41_dspark_kernels.cu
  src/models/qwen/qwen4exp/qwen4exp_gdn_fused.cu
  src/models/qwen/qwen4exp/qwen4exp_tree.cu
  src/models/qwen/qwen4exp/qwen4exp_gemv_r2.cu
  src/models/qwen/qwen4exp/qwen4exp_gemv_r4few.cu
  src/models/qwen/qwen4exp/qwen4exp_gemv_r4seg.cu
)
set_source_files_properties(${TQLLM_HIP_CU_SOURCES} src/models/qwen/qwen4exp/fn_loop_cuda.cu PROPERTIES LANGUAGE HIP)
# Preserve explicit __fadd_rn/__fmul_rn separate rounding (matching CUDA & CPU dequant -ffp-contract=off).
set_source_files_properties(
  ${TQ_HIP_SRC}/fitq2_act_hip.hip
  ${TQ_HIP_SRC}/fitq2_dense_plain8_hip.hip
  ${TQ_HIP_SRC}/fitq2_dense_lo_hip.hip
  ${TQ_HIP_SRC}/fitq2_dense_hi_hip.hip
  ${TQ_HIP_SRC}/fitq2_experts_hip.hip
  ${TQ_HIP_SRC}/models/qwen4exp/qwen4exp_hip.hip
  ${TQ_HIP_SRC}/models/qwen4exp/qwen4exp_embd_hip.hip
  src/spec/dflash.cu
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off"
)
# Shared TUs mixing FMA dot-product loops with explicit __fadd_rn/__fmul_rn separate-rounding calls:
# -ffp-contract=on preserves single-expression FMA contraction (matching peer GEMV/GDN/attention TUs)
# while keeping cross-call __fadd_rn(..., __fmul_rn(...)) uncontracted.
set_source_files_properties(
  src/models/qwen/qwen4exp/qwen4exp_gdn_fused.cu
  src/models/qwen/qwen4exp/qwen4exp_tree.cu
  src/models/qwen/qwen4exp/qwen4exp_gemv_r4seg.cu
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=on"
)

set(TQLLM_HIP_SOURCES
  src/engine/model.cpp
  src/engine/registry.cpp
  src/core/tp_comm_host.cpp
  src/core/tp_comm_inproc.cpp
  src/backends/cuda/split_launch.cpp
  src/backends/cuda/builtin_ds41.cpp
  src/backends/cuda/builtin_nemochonk.cpp
  src/formats/kv/kv_registry.cpp
  src/formats/weight/dequant.cpp
  src/formats/weight/tqsense.cpp
  src/formats/weight/weight_registry.cpp
  src/formats/weight/fp.cpp
  src/formats/weight/mxfp4.cpp
  src/formats/weight/fitq/fitq2.cpp
  src/experts/mixed_expert_cache.cpp
  src/experts/mixed_expert_cache_ops.cpp
  src/experts/mixed_expert_cache_tier.cpp
  src/experts/host_tier_speeds.cpp
  src/experts/moe_cpu_pool.cpp
  src/experts/expert_parallel.cpp
  src/experts/expert_parallel_rules.cpp
  src/spec/dflash2_drafter.cpp
  src/spec/draft_tree.cpp
  src/spec/suffix_copy.cpp
  src/vision/vision.cpp
  src/vision/vision_ds41.cpp
  src/vision/vision_nemochonk.cpp
  src/vision/vision_muse.cpp
  src/models/mistral/nemochonk/nemochonk_cuda.cpp
  src/models/mistral/nemochonk/nemochonk_cuda_load.cpp
  src/models/mistral/nemochonk/nemochonk_cuda_setup_experts.cpp
  src/models/mistral/nemochonk/nemochonk_kv.cpp
  src/models/mistral/nemochonk/nemochonk_host_tier.cpp
  src/models/mistral/nemochonk/nemochonk_cuda_mtp.cpp
  src/models/mistral/nemochonk/nemochonk_cuda_forward.cpp
  src/models/mistral/nemochonk/nemochonk_cuda_graph.cpp
  src/models/mistral/nemochonk/nemochonk_cuda_moe.cpp
  src/models/mistral/nemochonk/nemochonk_cuda_prefill.cpp
  src/models/deepseek/ds41/ds41_route_trace.cpp
  src/models/deepseek/ds41/ds41_cuda.cpp
  src/models/deepseek/ds41/ds41_cuda_load.cpp
  src/models/deepseek/ds41/ds41_cuda_forward.cpp
  src/models/deepseek/ds41/ds41_cuda_prefill.cpp
  src/models/deepseek/ds41/ds41_cuda_prefill_moe.cpp
  src/models/deepseek/ds41/ds41_cuda_super_prefill.cpp
  src/models/deepseek/ds41/ds41_dspark.cpp
  ${TQLLM_HIP_CU_SOURCES}
  $<TARGET_OBJECTS:tqllm-gguf-mapped-host>
  $<TARGET_OBJECTS:tqllm-cpu-x3-host>
  $<TARGET_OBJECTS:tqllm-cpu-experts-host>
  $<TARGET_OBJECTS:tqllm-host-tier-exec-host>
  ${TQ_HIP_SRC}/blas_hip.cpp
  ${TQ_HIP_SRC}/blas_sgemm_hip.hip
  ${TQ_HIP_SRC}/device_caps_hip.cpp
  ${TQ_HIP_SRC}/kv_memory_hip.cpp
  ${TQ_HIP_SRC}/kv_qsa_hip.hip
  ${TQ_HIP_SRC}/qsa_key_cache_hip.hip
  ${TQ_HIP_SRC}/qsa_select_hip.hip
  ${TQ_HIP_SRC}/fp_hip.hip
  ${TQ_HIP_SRC}/q8_hip.hip
  ${TQ_HIP_SRC}/q8_experts_hip.hip
  ${TQ_HIP_SRC}/mxfp8_hip.hip
  ${TQ_HIP_SRC}/nvfp4_hip.hip
  ${TQ_HIP_SRC}/nvfp4_experts_hip.hip
  ${TQ_HIP_SRC}/kquant_hip.hip
  ${TQ_HIP_SRC}/kquant_k56_hip.hip
  ${TQ_HIP_SRC}/iq4_hip.hip
  ${TQ_HIP_SRC}/kquant_experts_hip.hip
  ${TQ_HIP_SRC}/iq4_experts_hip.hip
  ${TQ_HIP_SRC}/head_fast_hip.hip
  ${TQ_HIP_SRC}/attention_gen_tc_hip.hip
  ${TQ_HIP_SRC}/fp8_gemm_hip.hip
  ${TQ_HIP_SRC}/mxfp4_hip.hip
  ${TQ_HIP_SRC}/mxfp4_experts_hip.hip
  ${TQ_HIP_SRC}/fitq2_act_hip.hip
  ${TQ_HIP_SRC}/fitq2_dense_plain8_hip.hip
  ${TQ_HIP_SRC}/fitq2_dense_lo_hip.hip
  ${TQ_HIP_SRC}/fitq2_dense_hi_hip.hip
  ${TQ_HIP_SRC}/fitq2_experts_hip.hip
  ${TQ_HIP_SRC}/models/qwen4exp/qwen4exp_hip.hip
  ${TQ_HIP_SRC}/models/qwen4exp/qwen4exp_embd_hip.hip
  ${TQ_HIP_SRC}/models/qwen4exp/qwen4exp_attn_hip.hip
  ${TQ_HIP_SRC}/models/qwen4exp/qwen4exp_gemv_hip.hip
  ${TQ_HIP_SRC}/models/nemochonk/nemochonk_attn_hip.hip
  ${TQ_HIP_SRC}/models/ds41/ds41_idx_hip.hip
  ${TQ_HIP_SRC}/models/ds41/ds41_attn_mqa_hip.hip
  ${TQ_HIP_SRC}/vision_hip.hip
  ${TQ_HIP_SRC}/cuda_stubs_hip.cpp
  ${TQ_HIP_SRC}/builtin_hip.cpp
)
target_sources(tqllm PRIVATE ${TQLLM_HIP_SOURCES})
if(BUILD_SHARED_LIBS)
  set_target_properties(tqllm-cpu-experts-host PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
set_source_files_properties(src/core/tp_comm_host.cpp PROPERTIES COMPILE_DEFINITIONS TQLLM_COMMIT="${TQLLM_COMMIT}")
target_include_directories(tqllm BEFORE PRIVATE ${TQ_HIP_SHIM})
target_include_directories(tqllm PRIVATE ${TQ_HIP_SRC} ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(tqllm PUBLIC hip::host roc::hipblas Threads::Threads)
if(TARGET roc::hipblaslt)
  target_link_libraries(tqllm PRIVATE roc::hipblaslt)
  target_compile_definitions(tqllm PRIVATE TQLLM_HIP_WITH_HIPBLASLT=1)
  message(STATUS "TQLLM_HIP: enabled hipBLASLt fast path for FP16/BF16 GEMM")
else()
  message(WARNING "TQLLM_HIP: hipBLASLt not found; falling back to hipBLAS (FP16/BF16 GEMM will be slower on RDNA4)")
endif()
target_compile_definitions(tqllm PUBLIC TQLLM_WITH_HIP=1 HIP_API_PER_THREAD_DEFAULT_STREAM=1)
# tqllm is declared in CMakeLists.txt before include(cmake/hip.cmake), so add_compile_options() above does not reach it.
target_compile_options(tqllm PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-fgpu-default-stream=per-thread>)
if(_tq_hip_attr_flag_rc EQUAL 0)
  target_compile_options(tqllm PRIVATE "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-mllvm -attributor-max-potential-values-iterations=0>")
endif()

# Flash-Next / Qwen4 engine objects (compiled once, linked directly into tqserve and FlashNext tests so
# tqserve_flashnext.cpp static engine registration runs before builtin_hip.cpp's fallback).
add_library(tqllm-flashnext OBJECT
  src/models/qwen/qwen4exp/fn_layer_forward.cpp
  src/models/qwen/qwen4exp/fn_prefill.cpp
  src/models/qwen/qwen4exp/fn_step.cpp
  src/models/qwen/qwen4exp/fn_step_multi.cpp
  src/models/qwen/qwen4exp/fn_mtp.cpp
  src/models/qwen/qwen4exp/fn_loop.cpp
  src/models/qwen/qwen4exp/fn_loop_cuda.cu
  src/models/qwen/qwen4exp/fn_engine_load.cpp
  src/models/qwen/qwen4exp/fn_engine_prefill.cpp
  src/models/qwen/qwen4exp/fn_engine_decode.cpp
  src/models/qwen/qwen4exp/fn_state_io.cpp
  src/models/qwen/qwen4exp/tqserve_flashnext.cpp
)
set_target_properties(tqllm-flashnext PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(tqllm-flashnext BEFORE PRIVATE ${TQ_HIP_SHIM})
target_include_directories(tqllm-flashnext PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(tqllm-flashnext PRIVATE -Wall -Wextra)
target_link_libraries(tqllm-flashnext PRIVATE tqllm)
set(TQLLM_FLASHNEXT_SERVE $<TARGET_OBJECTS:tqllm-flashnext>)

# OpenAI-compatible server over the HIP backend (CUDA-only parts in tools/tqserve.cpp stay under TQLLM_WITH_CUDA).
add_executable(tqserve tools/tqserve.cpp ${TQLLM_FLASHNEXT_SERVE})
target_include_directories(tqserve BEFORE PRIVATE ${TQ_HIP_SHIM})
target_include_directories(tqserve PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/tools
                           ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_compile_definitions(tqserve PRIVATE TQLLM_WITH_VISION=1 TQLLM_WITH_CUDA_HEALTH=1 TQLLM_WITH_DEVICE_TELEMETRY=1 TQLLM_COMMIT="${TQLLM_COMMIT}")
target_link_libraries(tqserve PRIVATE tqllm tqjinja)
install(TARGETS tqserve RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

add_executable(tqvision tools/tqvision.cpp)
target_include_directories(tqvision BEFORE PRIVATE ${TQ_HIP_SHIM})
target_link_libraries(tqvision PRIVATE tqllm)

if(BUILD_TESTING)
  # Graph capture ownership test (runs on CPU without a GPU; exercises graph_capture.hpp against the HIP shim).
  add_executable(test-graph-ownership tests/graph_ownership.cpp)
  target_include_directories(test-graph-ownership BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_link_libraries(test-graph-ownership PRIVATE hip::host)
  add_test(NAME graph_ownership COMMAND test-graph-ownership)

  # Device / runtime tests compiled for all configured HIP targets (run locally on RDNA3/RDNA4 hardware).
  set_source_files_properties(tests/kv_mem_count.cu tests/graph_runner.cu tests/gumbel_gpu.cu PROPERTIES LANGUAGE HIP)

  add_executable(test-gumbel-gpu tests/gumbel_gpu.cu)
  target_include_directories(test-gumbel-gpu BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_link_libraries(test-gumbel-gpu PRIVATE tqllm)
  add_test(NAME gumbel_gpu COMMAND test-gumbel-gpu)

  add_executable(test-kv-mem-count tests/kv_mem_count.cu)
  target_include_directories(test-kv-mem-count BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_link_libraries(test-kv-mem-count PRIVATE tqllm)
  add_test(NAME kv_mem_count COMMAND test-kv-mem-count)

  add_executable(test-graph-runner tests/graph_runner.cu $<TARGET_OBJECTS:tqllm-os-host>)
  target_include_directories(test-graph-runner BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_link_libraries(test-graph-runner PRIVATE hip::host)
  add_test(NAME graph_runner COMMAND test-graph-runner)

  add_executable(test-tp-comm-host tests/tp_comm_host.cpp)
  target_include_directories(test-tp-comm-host BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_link_libraries(test-tp-comm-host PRIVATE tqllm)
  add_test(NAME tp-comm-host COMMAND test-tp-comm-host)

  add_executable(test-tp-comm-inproc tests/tp_comm_inproc.cpp)
  target_include_directories(test-tp-comm-inproc BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_link_libraries(test-tp-comm-inproc PRIVATE tqllm)
  add_test(NAME tp-comm-inproc COMMAND test-tp-comm-inproc)

  add_executable(test-hip-device tests/hip_device.hip)
  target_include_directories(test-hip-device BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_include_directories(test-hip-device PRIVATE ${TQ_HIP_SRC} ${TQ_HIP_SRC}/models/ds41)
  target_link_libraries(test-hip-device PRIVATE tqllm)
  add_test(NAME hip-device COMMAND test-hip-device)

  add_executable(test-kv-vmm-hip tests/kv_vmm_hip.hip)
  target_include_directories(test-kv-vmm-hip BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_include_directories(test-kv-vmm-hip PRIVATE ${TQ_HIP_SRC})
  target_link_libraries(test-kv-vmm-hip PRIVATE tqllm)
  add_test(NAME kv-vmm-hip COMMAND test-kv-vmm-hip)
  set_tests_properties(kv-vmm-hip PROPERTIES RUN_SERIAL TRUE)

  add_executable(test-nemochonk-hip tests/nemochonk_hip.cpp)
  target_include_directories(test-nemochonk-hip BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_include_directories(test-nemochonk-hip PRIVATE ${TQ_HIP_SRC})
  target_link_libraries(test-nemochonk-hip PRIVATE tqllm-nemochonk-host tqllm)
  add_test(NAME nemochonk-hip COMMAND test-nemochonk-hip)

  add_executable(test-q8-hip tests/q8_hip.cpp)
  target_include_directories(test-q8-hip BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_include_directories(test-q8-hip PRIVATE ${TQ_HIP_SRC})
  target_link_libraries(test-q8-hip PRIVATE tqllm-nemochonk-host tqllm)
  add_test(NAME q8-hip COMMAND test-q8-hip)

  add_executable(test-mxfp8-hip tests/mxfp8_hip.cpp)
  target_include_directories(test-mxfp8-hip BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_include_directories(test-mxfp8-hip PRIVATE ${TQ_HIP_SRC})
  target_link_libraries(test-mxfp8-hip PRIVATE tqllm-nemochonk-host tqllm)
  add_test(NAME mxfp8-hip COMMAND test-mxfp8-hip)

  add_executable(test-nvfp4-hip tests/nvfp4_hip.cpp)
  target_include_directories(test-nvfp4-hip BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_include_directories(test-nvfp4-hip PRIVATE ${TQ_HIP_SRC})
  target_link_libraries(test-nvfp4-hip PRIVATE tqllm-nemochonk-host tqllm)
  add_test(NAME nvfp4-hip COMMAND test-nvfp4-hip)

  add_executable(test-kquant-hip tests/kquant_hip.cpp)
  target_include_directories(test-kquant-hip BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_include_directories(test-kquant-hip PRIVATE ${TQ_HIP_SRC})
  target_link_libraries(test-kquant-hip PRIVATE tqllm-nemochonk-host tqllm)
  add_test(NAME kquant-hip COMMAND test-kquant-hip)

  add_executable(test-fitq2-hip tests/fitq2_hip.cpp)
  target_include_directories(test-fitq2-hip BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_include_directories(test-fitq2-hip PRIVATE ${TQ_HIP_SRC})
  target_link_libraries(test-fitq2-hip PRIVATE tqllm-nemochonk-host tqllm)
  add_test(NAME fitq2-hip COMMAND test-fitq2-hip)

  add_executable(test-ds41-hip tests/ds41_hip.cpp)
  target_include_directories(test-ds41-hip BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_include_directories(test-ds41-hip PRIVATE ${TQ_HIP_SRC})
  target_link_libraries(test-ds41-hip PRIVATE tqllm-ds41-host tqllm)
  add_test(NAME ds41-hip COMMAND test-ds41-hip)

  add_executable(test-kv-qsa-hip tests/kv_qsa_hip.cpp)
  target_include_directories(test-kv-qsa-hip BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_include_directories(test-kv-qsa-hip PRIVATE ${TQ_HIP_SRC})
  target_link_libraries(test-kv-qsa-hip PRIVATE tqllm)
  add_test(NAME kv-qsa-hip COMMAND test-kv-qsa-hip)

  add_executable(test-fn-kv-builtin tests/fn_kv_builtin.cpp)  # needs no card: the built-in KV formats pass the Flash-Next check
  target_include_directories(test-fn-kv-builtin BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_include_directories(test-fn-kv-builtin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/models/qwen/qwen4exp)
  target_link_libraries(test-fn-kv-builtin PRIVATE tqllm)
  add_test(NAME fn-kv-builtin COMMAND test-fn-kv-builtin)

  add_executable(test-flashnext-hip tests/flashnext_hip.cpp ${TQLLM_FLASHNEXT_SERVE})
  target_include_directories(test-flashnext-hip BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_include_directories(test-flashnext-hip PRIVATE ${TQ_HIP_SRC} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(test-flashnext-hip PRIVATE tqllm)
  add_test(NAME flashnext-hip COMMAND test-flashnext-hip)

  add_executable(test-head-fast-hip tests/head_fast_hip.cpp)
  target_include_directories(test-head-fast-hip BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_include_directories(test-head-fast-hip PRIVATE ${TQ_HIP_SRC})
  target_link_libraries(test-head-fast-hip PRIVATE tqllm)
  add_test(NAME head-fast-hip COMMAND test-head-fast-hip)

  foreach(_vis IN ITEMS workspace ds41 nemochonk muse hip)
    add_executable(test-vision-${_vis} tests/vision_${_vis}.cpp)
    target_include_directories(test-vision-${_vis} BEFORE PRIVATE ${TQ_HIP_SHIM})
    target_link_libraries(test-vision-${_vis} PRIVATE tqllm)
    add_test(NAME vision-${_vis} COMMAND test-vision-${_vis})
    list(APPEND TQLLM_BACKEND_GPU_TESTS vision-${_vis})
  endforeach()
  target_include_directories(test-vision-muse PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine ${CMAKE_CURRENT_SOURCE_DIR}/src/models/muse/glimmer)
  target_compile_definitions(test-vision-muse PRIVATE TQLLM_WITH_VISION=1)

  add_executable(test-scheduler-vision tests/scheduler_vision.cpp)
  target_include_directories(test-scheduler-vision BEFORE PRIVATE ${TQ_HIP_SHIM})
  target_include_directories(test-scheduler-vision PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_definitions(test-scheduler-vision PRIVATE TQLLM_WITH_VISION=1 TQLLM_WITH_CUDA_HEALTH=1)
  target_link_libraries(test-scheduler-vision PRIVATE tqllm)
  add_test(NAME scheduler-vision-encode-failure COMMAND test-scheduler-vision encode)
  add_test(NAME scheduler-vision-embeddings-failure COMMAND test-scheduler-vision embeddings)
  add_test(NAME direct-vision-encode-failure COMMAND test-scheduler-vision direct)
  add_test(NAME direct-stream-vision-encode-failure COMMAND test-scheduler-vision direct-stream)
  add_test(NAME direct-vision-attachment-failure COMMAND test-scheduler-vision attach)
  add_test(NAME direct-stream-vision-attachment-failure COMMAND test-scheduler-vision attach-stream)
  add_test(NAME scheduler-vision-cache COMMAND test-scheduler-vision cache)
  add_test(NAME scheduler-vision-release COMMAND test-scheduler-vision release)

  list(APPEND TQLLM_BACKEND_GPU_TESTS
    gumbel_gpu kv_mem_count graph_runner tp-comm-host tp-comm-inproc hip-device kv-vmm-hip nemochonk-hip q8-hip mxfp8-hip nvfp4-hip
    kquant-hip fitq2-hip ds41-hip kv-qsa-hip flashnext-hip head-fast-hip
    scheduler-vision-encode-failure scheduler-vision-embeddings-failure direct-vision-encode-failure
    direct-stream-vision-encode-failure direct-vision-attachment-failure direct-stream-vision-attachment-failure
    scheduler-vision-cache scheduler-vision-release)
  set_tests_properties(${TQLLM_BACKEND_GPU_TESTS} PROPERTIES TIMEOUT 90 SKIP_RETURN_CODE 77)
endif()
