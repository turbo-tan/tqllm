# Vulkan compute backend (src/backends/vulkan): any Vulkan 1.2 GPU with 8 / 16-bit storage, built for old cards first
# (AMD Polaris on Mesa RADV: wave64, no FP16 math, no int8 dot). Shaders are GLSL compiled to SPIR-V at build time.
find_package(Vulkan REQUIRED)
find_program(TQLLM_GLSLANG NAMES glslangValidator glslang REQUIRED)
set(TQ_VK_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src/backends/vulkan)
set(TQ_VK_GEN ${CMAKE_CURRENT_BINARY_DIR}/generated/vk)
file(MAKE_DIRECTORY ${TQ_VK_GEN})
# name|source|defines (comma separated)|storage buffers|push constant bytes
set(TQ_VK_SHADERS
  "inkling_attention|inkling_attention||6|40" "inkling_attention_fp16|inkling_attention|F16_KV=1|6|40"
  "inkling_kv_update|inkling_kv_update||8|20" "inkling_attention_pack|inkling_attention_pack||5|0"
  "inkling_kv_update_q4|inkling_kv_update|QUERIES=4|8|20"
  "inkling_expert_activate|inkling_expert_activate||4|24"
  "inkling_q8_rows|inkling_q8_rows||5|16" "inkling_q8_rows_32|inkling_q8_rows|ACT_BLOCK=32u|5|16"
  "inkling_q8_rows_fma|inkling_q8_rows|FMA_DOT=1|5|16" "inkling_q8_rows_fma_32|inkling_q8_rows|FMA_DOT=1,ACT_BLOCK=32u|5|16"
  "inkling_q8_batch_fma|inkling_q8_rows|FMA_DOT=1,BATCH_PAIRS=1|5|16"
  "inkling_q8_batch_fma_32|inkling_q8_rows|FMA_DOT=1,BATCH_PAIRS=1,ACT_BLOCK=32u|5|16"
  "nvfp4_rows|nvfp4_rows||5|16" "nvfp4_rows_fma|nvfp4_rows|FMA_DOT=1|5|16"
  "nvfp4_rows_fma8|nvfp4_rows|FMA_DOT=1,ROW_LANES=8u,FLEX_LANES=1|5|16"
  "nvfp4_rows_fma8_32|nvfp4_rows|FMA_DOT=1,ROW_LANES=8u,ACT_BLOCK=32u,SHORT_ACT_BLOCK=1|5|16"
  "nvfp4_batch_fma8|nvfp4_rows|FMA_DOT=1,BATCH_PAIRS=1,ROW_LANES=8u,FLEX_LANES=1|5|16"
  "nvfp4_batch_fma8_32|nvfp4_rows|FMA_DOT=1,BATCH_PAIRS=1,ROW_LANES=8u,ACT_BLOCK=32u,SHORT_ACT_BLOCK=1|5|16"
  "nvfp4_rows_32|nvfp4_rows|ACT_BLOCK=32u,SHORT_ACT_BLOCK=1,FMA_DOT=1|5|16"
  "inkling_q8_batch|inkling_q8_rows|BATCH_PAIRS=1|5|16" "inkling_q8_batch_32|inkling_q8_rows|BATCH_PAIRS=1,ACT_BLOCK=32u|5|16"
  "nvfp4_batch|nvfp4_rows|BATCH_PAIRS=1,FMA_DOT=1|5|16" "nvfp4_batch_32|nvfp4_rows|BATCH_PAIRS=1,FMA_DOT=1,ACT_BLOCK=32u,SHORT_ACT_BLOCK=1|5|16"
  "inkling_expert_activate_batch|inkling_expert_activate|BATCH_PAIRS=1|4|24"
  "matvec_bf16|matvec|FMT=30|3|16" "matvec_iq2_xxs|matvec|FMT=116|4|16" "matvec_iq2_xs|matvec|FMT=117|4|16" "matvec_iq3_xxs|matvec|FMT=118|4|16" "matvec_iq1_s|matvec|FMT=119|4|16" "matvec_iq3_s|matvec|FMT=121|4|16" "matvec_iq2_s|matvec|FMT=122|4|16" "matvec_iq4_xs|matvec|FMT=123|4|16" "matvec_iq1_m|matvec|FMT=129|4|16" "mvx_iq2_xxs|matvec|FMT=116,EXPERTS=1|5|20" "mvx_iq2_xs|matvec|FMT=117,EXPERTS=1|5|20" "mvx_iq3_xxs|matvec|FMT=118,EXPERTS=1|5|20" "mvx_iq1_s|matvec|FMT=119,EXPERTS=1|5|20" "mvx_iq3_s|matvec|FMT=121,EXPERTS=1|5|20" "mvx_iq2_s|matvec|FMT=122,EXPERTS=1|5|20" "mvx_iq4_xs|matvec|FMT=123,EXPERTS=1|5|20" "mvx_iq1_m|matvec|FMT=129,EXPERTS=1|5|20" "mvx_q4_k|matvec|FMT=12,EXPERTS=1|5|20" "mvx_q5_k|matvec|FMT=13,EXPERTS=1|5|20" "mvx_q6_k|matvec|FMT=14,EXPERTS=1|5|20" "mvx_q8_0|matvec|FMT=8,EXPERTS=1|5|20" "mvxg_iq2_xxs|mvxg|FMT=116|5|20" "mvxg_iq2_xs|mvxg|FMT=117|5|20" "mvxg_iq3_xxs|mvxg|FMT=118|5|20" "mvxg_iq1_s|mvxg|FMT=119|5|20" "mvxg_iq3_s|mvxg|FMT=121|5|20" "mvxg_iq2_s|mvxg|FMT=122|5|20" "mvxg_iq4_xs|mvxg|FMT=123|5|20" "mvxg_iq1_m|mvxg|FMT=129|5|20" "mvxg_q4_k|mvxg|FMT=12|5|20" "mvxg_q5_k|mvxg|FMT=13|5|20" "mvxg_q6_k|mvxg|FMT=14|5|20" "mvxg_q8_0|mvxg|FMT=8|5|20" "mvxgp_iq2_xxs|mvxg|FMT=116,BM_ROWS=256|5|20" "mvxgp_iq2_xs|mvxg|FMT=117,BM_ROWS=256|5|20" "mvxgp_iq3_xxs|mvxg|FMT=118,BM_ROWS=128|5|20" "mvxgp_iq1_s|mvxg|FMT=119,BM_ROWS=256|5|20" "mvxgp_iq3_s|mvxg|FMT=121,BM_ROWS=128|5|20" "mvxgp_iq2_s|mvxg|FMT=122,BM_ROWS=128|5|20" "mvxgp_iq4_xs|mvxg|FMT=123,BM_ROWS=128|5|20" "mvxgp_iq1_m|mvxg|FMT=129,BM_ROWS=256|5|20" "mvxgp_q4_k|mvxg|FMT=12,BM_ROWS=128|5|20" "mvxgp_q5_k|mvxg|FMT=13,BM_ROWS=128|5|20" "mvxgp_q6_k|mvxg|FMT=14,BM_ROWS=128|5|20" "mvxgp_q8_0|mvxg|FMT=8,BM_ROWS=128|5|20" "q4_hc_norm|qwen4|MODE=1|3|16" "q4_hc_low|qwen4|MODE=2|2|16" "q4_hc_mix|qwen4|MODE=3|3|16" "q4_hc_combine|qwen4|MODE=4|3|16" "q4_ple_gate|qwen4|MODE=5|4|16" "q4_ple_conv|qwen4|MODE=6|6|16" "q4_moe_sum|qwen4|MODE=7|4|16" "q4_gdn_out|qwen4|MODE=8|3|16" "q4_split2|qwen4|MODE=9|3|16" "matvec_f32|matvec|FMT=0|3|16" "matvec_q8_0|matvec|FMT=8|3|16" "matvec_q4_k|matvec|FMT=12|3|16" "matvec_q5_k|matvec|FMT=13|3|16" "matvec_q6_k|matvec|FMT=14|3|16"
  "mvk_q4_k_r1|matvec_k|FMT=12,ROWS=1|4|16" "mvk_q4_k_r2|matvec_k|FMT=12,ROWS=2|4|16" "mvk_q4_k_r4|matvec_k|FMT=12,ROWS=4|4|16" "mvk_q4_k_r8|matvec_k|FMT=12,ROWS=8|4|16" "mvk_q4_k_r16|matvec_k|FMT=12,ROWS=16|4|16"
  "mvk_q5_k_r1|matvec_k|FMT=13,ROWS=1|4|16" "mvk_q5_k_r2|matvec_k|FMT=13,ROWS=2|4|16" "mvk_q5_k_r4|matvec_k|FMT=13,ROWS=4|4|16" "mvk_q5_k_r8|matvec_k|FMT=13,ROWS=8|4|16"
  "mvk_q4_k_r2_q8|matvec_k|FMT=12,ROWS=2,QUERIES=8|4|16" "mvk_q5_k_r2_q8|matvec_k|FMT=13,ROWS=2,QUERIES=8|4|16"
  "mvk_q4_k_glu_r4|matvec_k|FMT=12,ROWS=4,GLU=1|4|16" "mvk_q4_k_glu_r8|matvec_k|FMT=12,ROWS=8,GLU=1|4|16"
  "mvk_q5_k_glu_r4|matvec_k|FMT=13,ROWS=4,GLU=1|4|16"
  "mvq8_r1_q4|matvec_q8|ROWS=1,QUERIES=4|4|16" "mvq8_r2_q4|matvec_q8|ROWS=2,QUERIES=4|4|16"
  "mvq8_r1_q8|matvec_q8|ROWS=1,QUERIES=8|4|16" "mvq8_r2_q8|matvec_q8|ROWS=2,QUERIES=8|4|16"
  "matvec_f32_q4|matvec|FMT=0,QUERIES=4|3|16" "matvec_bf16_q4|matvec|FMT=30,QUERIES=4|3|16"
  "matvec_f32_q8|matvec|FMT=0,QUERIES=8|3|16" "matvec_bf16_q8|matvec|FMT=30,QUERIES=8|3|16"
  "mvq8_r1|matvec_q8|ROWS=1|4|16" "mvq8_r2|matvec_q8|ROWS=2|4|16" "mvq8_r4|matvec_q8|ROWS=4|4|16"
  "mviq4_r2|matvec_iq4|ROWS=2|3|16" "mviq4_r4|matvec_iq4|ROWS=4|3|16"
  "mviq4_r2_q4|matvec_iq4|ROWS=2,QUERIES=4|3|16" "mviq4_r2_q8|matvec_iq4|ROWS=2,QUERIES=8|3|16"
  "b8_q8|matmul8|FMT=8|4|16" "b8_q4_k|matmul8|FMT=12|4|16" "b8_q5_k|matmul8|FMT=13|4|16" "b8_iq4_xs|matmul8|FMT=23|3|16"
  "b16_q8|matmul16|FMT=8|4|16" "b16_q4_k|matmul16|FMT=12|4|16" "b16_q5_k|matmul16|FMT=13|4|16" "b16_iq4_xs|matmul16|FMT=23|3|16"
  "df_conv|dflash2|MODE=1|4|16" "df_kv_write|dflash2|MODE=2|4|24" "df_attn|dflash2|MODE=3|5|28" "df_add|dflash2|MODE=4|2|4" "df_swiglu|dflash2|MODE=5|2|8" "df_topk16|dflash2|MODE=6|4|12"
  "mm2_q8s|matmul|FMT=16,MR=2,FMACHAIN=1|3|28"
  "mvq6_r1|matvec_q6|ROWS=1|4|20" "mvq6_r2|matvec_q6|ROWS=2|4|20" "mvq6_r4|matvec_q6|ROWS=4|4|20" "mvq6_r8|matvec_q6|ROWS=8|4|20"
  "mvq6_r2_q8|matvec_q6|ROWS=2,QUERIES=8|4|20"
  "mm_q4_k_m2t32|matmul|FMT=12,MR=2,TOKENS=32|3|28" "mm_q4_k_m4t16|matmul|FMT=12,MR=4,TOKENS=16|3|28" "mm_q4_k_m2t16|matmul|FMT=12,MR=2,TOKENS=16|3|28" "mm_q4_k_m4t32|matmul|FMT=12,MR=4,TOKENS=32|3|28" "mm_q4_k_s2t32|matmul|FMT=12,MR=2,TOKENS=32,SCALARX=1|3|28" "mm_q4_k_s4t32|matmul|FMT=12,MR=4,TOKENS=32,SCALARX=1|3|28" "mm_q4_k_s2t64|matmul|FMT=12,MR=2,TOKENS=64,SCALARX=1|3|28" "mm_q4_k_s1t32|matmul|FMT=12,MR=1,TOKENS=32,SCALARX=1|3|28" "mm_q4_k_nox|matmul|FMT=12,MR=2,TOKENS=32,NOX=1|3|28" "mm_q4_k_fc2t32|matmul|FMT=12,MR=2,TOKENS=32,FMACHAIN=1|3|28" "mm_q4_k_fc2t16|matmul|FMT=12,MR=2,TOKENS=16,FMACHAIN=1|3|28" "mm_q4_k_fc4t16|matmul|FMT=12,MR=4,TOKENS=16,FMACHAIN=1|3|28" "mm_q4_k_fc1t32|matmul|FMT=12,MR=1,TOKENS=32,FMACHAIN=1|3|28"
  "mmt_q8_0|matmul_tiled|FMT=8|3|28" "mmt_q4_k|matmul_tiled|FMT=12|3|28" "mmt_q5_k|matmul_tiled|FMT=13|3|28" "mmt_q6s|matmul_tiled|FMT=15|3|28" "mmt64_q4_k|matmul_tiled|FMT=12,BNT=64|3|28" "mmt64r8_q4_k|matmul_tiled|FMT=12,BNT=64,TMR=8|3|28" "mmt32r8_q4_k|matmul_tiled|FMT=12,BNT=32,TMR=8|3|28"
  "mm8_q8_0|matmul_t8|FMT=8|3|28" "mm8_q4_k|matmul_t8|FMT=12|3|28" "mm8_q5_k|matmul_t8|FMT=13|3|28" "mm8_q6s|matmul_t8|FMT=15|3|28"
  "mm2_q8_0|matmul|FMT=8,MR=2,FMACHAIN=1|3|28" "mm2_q4_k|matmul|FMT=12,MR=2,FMACHAIN=1|3|28" "mm2_q5_k|matmul|FMT=13,MR=2,FMACHAIN=1|3|28" "mm2_q6s|matmul|FMT=15,MR=2,FMACHAIN=1|3|28"
  "gemm_q4_k|gemm|FMT=12,SMASK=7u,SMUL=4u|3|28" "gemm_q5_k|gemm|FMT=13|3|28" "gemm_q6s|gemm|FMT=15,SMASK=15u,SMUL=9u|3|28" "gemm_q8s|gemm|FMT=16|3|28" "gemm_f32|gemm|FMT=0|3|28" "gemm_iq4_xs|gemm|FMT=23|3|28" "gemm_bf16|gemm|FMT=30|3|28"
  "mms_q4_k|mm_small|FMT=12|3|28" "mms_q5_k|mm_small|FMT=13|3|28" "mms_q6s|mm_small|FMT=15|3|28" "mms_q8s|mm_small|FMT=16|3|28" "mms_f32|mm_small|FMT=0|3|28" "mms_bf16|mm_small|FMT=30|3|28"
  "gemm64_q4_k|gemm|FMT=12,BNT=64,SMASK=7u,SMUL=4u|3|28" "gemm64_q5_k|gemm|FMT=13,BNT=64|3|28" "gemm64_q6s|gemm|FMT=15,BNT=64,SMASK=15u,SMUL=9u|3|28" "gemm64_q8s|gemm|FMT=16,BNT=64|3|28" "gemm64_f32|gemm|FMT=0,BNT=64|3|28" "gemm64_iq4_xs|gemm|FMT=23,BNT=64|3|28" "gemm64_bf16|gemm|FMT=30,BNT=64|3|28" "gemm_q4_k_a2|gemm|FMT=12,AHEAD=2,SMASK=7u,SMUL=4u|3|28" "gemm_q4_k_noload|gemm|FMT=12,AHEAD=2,NOLOAD=1|3|28"
  "gemm_q4_k_s37|gemm|FMT=12|3|28" "gemm_q5_k_s7x4|gemm|FMT=13,SMASK=7u,SMUL=4u|3|28" "gemm_q5_k_s15x9|gemm|FMT=13,SMASK=15u,SMUL=9u|3|28"
  "gemm_q6s_s37|gemm|FMT=15|3|28" "gemm_q6s_a2|gemm|FMT=15,AHEAD=2,SMASK=15u,SMUL=9u|3|28" "gemm_q6s_nox|gemm|FMT=15,NOXLOAD=1,SMASK=15u,SMUL=9u|3|28" "gemm_q8s_s15x9|gemm|FMT=16,SMASK=15u,SMUL=9u|3|28"
  "matmul_q8_0|matmul|FMT=8|3|28" "matmul_q4_k|matmul|FMT=12|3|28" "matmul_q5_k|matmul|FMT=13|3|28" "matmul_q6s|matmul|FMT=15|3|28"
  "embed_batch_q8_0|embed_batch|FMT=8|3|8" "embed_batch_q4_k|embed_batch|FMT=12|3|8" "embed_batch_q5_k|embed_batch|FMT=13|3|8"
  "embed_batch_q6_k|embed_batch|FMT=14|3|8" "rope_batch|rope_batch||2|24" "kv_store_batch|kv_store_batch||5|8"
  "gdn_conv_batch|gdn_conv_batch||4|12" "gdn_delta_batch|gdn_delta_batch||7|28" "attention_prefill|attention_prefill||5|20" "attention_prefill_qsa|attention_prefill|QSA=1|6|32"
  "rope_batch_tab|rope_batch|TAB=1|3|24" "rope_tab|rope|TAB=1|3|16"
  "qsa_key_store|qsa|MODE=1|3|36" "qsa_pool|qsa|MODE=2|5|36" "qsa_query|qsa|MODE=3|4|36" "qsa_score|qsa|MODE=4|4|36" "qsa_topk|qsa|MODE=5|3|36"
  "embed_q8_0|embed|FMT=8|3|8" "embed_q4_k|embed|FMT=12|3|8" "embed_q5_k|embed|FMT=13|3|8" "embed_q6_k|embed|FMT=14|3|8"
  "norm|norm||3|32" "rope|rope||2|16" "kv_store|kv_store||5|4" "attention|attention||5|20" "attention_split|attention_split||5|24" "attention_merge|attention_merge||4|16"
  "attention_split_qsa|attention_split|QSA=1|6|32" "attention_merge_qsa|attention_merge|QSA=1|4|20"
  "gdn_conv|gdn_conv||4|8" "gdn_delta|gdn_delta||7|20" "gdn_out|gdn_out||3|8" "silu_mul|silu_mul||2|4" "moe_combine|moe_combine||6|8" "moe_combine_batch|moe_combine_batch||4|12" "kq_gemm_q4_k|kq_gemm|FMT=12|7|16" "kq_gemm_q5_k|kq_gemm|FMT=13|7|16" "kq_gemm_q6_k|kq_gemm|FMT=14|7|16" "kq_rows_q4_k|kq_rows|FMT=12|7|16" "kq_rows_q5_k|kq_rows|FMT=13|7|16" "kq_rows_q6_k|kq_rows|FMT=14|7|16" "argmax|argmax||4|12"
  "mvtqt_r1|matvec_tqt|KB=8,ROWS=1|4|16" "mvtqt_r2|matvec_tqt|KB=8,ROWS=2|4|16" "mvtqt_r4|matvec_tqt|KB=8,ROWS=4|4|16"
  "mvtqt3_r1|matvec_tqt|KB=6,ROWS=1|4|16" "mvtqt3_r2|matvec_tqt|KB=6,ROWS=2|4|16" "mvtqt3_r4|matvec_tqt|KB=6,ROWS=4|4|16"
  "gemm_tqt|gemm|FMT=306,SMASK=7u,SMUL=4u|3|28" "gemm64_tqt|gemm|FMT=306,BNT=64,SMASK=7u,SMUL=4u|3|28"
  "gemm_tqt3|gemm|FMT=308,SMASK=7u,SMUL=4u|3|28" "gemm64_tqt3|gemm|FMT=308,BNT=64,SMASK=7u,SMUL=4u|3|28"
  "muse_rot128|muse_ops|MODE=1|2|16" "muse_swiglu|muse_ops|MODE=2|3|16" "muse_add|muse_ops|MODE=3|2|8"
  "muse_rope|muse_ops|MODE=4|3|20" "muse_kv_store|muse_ops|MODE=5|5|12" "muse_softcap|muse_ops|MODE=6|1|12"
  "muse_attn_split|muse_attn|MODE=1|5|28" "muse_attn_merge|muse_attn|MODE=2|4|16" "muse_attn_prefill|muse_attn|MODE=3|6|24")
set(TQ_VK_HEADERS)
set(TQ_VK_INCLUDES "")
set(TQ_VK_TABLE "")
foreach(entry IN LISTS TQ_VK_SHADERS)
  string(REPLACE "|" ";" parts "${entry}")
  list(GET parts 0 name)
  list(GET parts 1 source)
  list(GET parts 2 defines)
  list(GET parts 3 buffers)
  list(GET parts 4 push)
  set(flags)
  if(defines)
    string(REPLACE "," ";" defs "${defines}")
    foreach(d IN LISTS defs)
      list(APPEND flags "-D${d}")
    endforeach()
  endif()
  set(out ${TQ_VK_GEN}/${name}.spv.h)
  add_custom_command(OUTPUT ${out}
    COMMAND ${TQLLM_GLSLANG} -V --target-env vulkan1.2 -S comp ${flags} -I${TQ_VK_SRC}/shaders --vn spv_${name} -o ${out}
            ${TQ_VK_SRC}/shaders/${source}.comp
    DEPENDS ${TQ_VK_SRC}/shaders/${source}.comp ${TQ_VK_SRC}/shaders/common.glsl ${TQ_VK_SRC}/shaders/qsa_select.glsl ${TQ_VK_SRC}/shaders/quant.glsl ${TQ_VK_SRC}/shaders/iq.glsl ${TQ_VK_SRC}/shaders/tqt.glsl
    COMMENT "SPIR-V ${name}" VERBATIM)
  list(APPEND TQ_VK_HEADERS ${out})
  string(APPEND TQ_VK_INCLUDES "#include \"${name}.spv.h\"\n")
  string(APPEND TQ_VK_TABLE "{\"${name}\", spv_${name}, sizeof(spv_${name}) / 4, ${buffers}, ${push}},\n")
endforeach()
file(CONFIGURE OUTPUT ${TQ_VK_GEN}/vk_shader_headers.inc CONTENT "${TQ_VK_INCLUDES}")
file(CONFIGURE OUTPUT ${TQ_VK_GEN}/vk_shader_table.inc CONTENT "${TQ_VK_TABLE}")
add_custom_target(tqvk_shaders DEPENDS ${TQ_VK_HEADERS})
# the backend's sources go into tqllm itself: register_builtin_engines() (builtin_vulkan.cpp) is called by registry.cpp
set(TQLLM_VULKAN_SOURCES src/models/inkling2/loop/inkling2_gguf.cpp src/experts/cpu_moe.cpp src/experts/cpu_kquant.cpp ${TQ_VK_SRC}/vk_device.cpp ${TQ_VK_SRC}/vk_shaders.cpp src/formats/weight/tqsense.cpp ${TQ_VK_SRC}/vk_iq.cpp ${TQ_VK_SRC}/engine_qwen4_vulkan.cpp ${TQ_VK_SRC}/engine_vulkan.cpp
    ${TQ_VK_SRC}/builtin_vulkan.cpp ${TQ_VK_SRC}/engine_inkling_vulkan.cpp ${TQ_VK_SRC}/engine_muse_vulkan.cpp)
target_sources(tqllm PRIVATE ${TQLLM_VULKAN_SOURCES} src/engine/model.cpp src/engine/registry.cpp src/formats/weight/dequant.cpp
               $<TARGET_OBJECTS:tqllm-gguf-mapped-host>)
add_dependencies(tqllm tqvk_shaders)
# inkling_situ.hpp must not be fused into fma: its mul / add steps equal the activation shader's bit for bit
set_source_files_properties(${TQ_VK_SRC}/engine_inkling_vulkan.cpp tests/vulkan_ops.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
target_include_directories(tqllm PRIVATE ${TQ_VK_GEN} ${TQ_VK_SRC})
target_link_libraries(tqllm PUBLIC Vulkan::Vulkan Threads::Threads)
target_compile_definitions(tqllm PUBLIC TQLLM_WITH_VULKAN=1)
add_executable(tqvk-run tools/tqvk_run.cpp)
target_include_directories(tqvk-run PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tqvk-run PRIVATE tqllm)
install(TARGETS tqvk-run RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
if(BUILD_TESTING)
  # kernel oracles against host dequantisation (src/formats/weight/dequant.cpp); exit 77 (skipped) without a Vulkan GPU
  add_executable(test-vulkan-ops tests/vulkan_ops.cpp)
  target_include_directories(test-vulkan-ops PRIVATE ${TQ_VK_SRC} ${TQ_VK_GEN} ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/experts)
  target_link_libraries(test-vulkan-ops PRIVATE tqllm)
  add_test(NAME vulkan-ops COMMAND test-vulkan-ops)
  set_tests_properties(vulkan-ops PROPERTIES SKIP_RETURN_CODE 77 LABELS vulkan)
  # the qwen4exp engine on split shared-input pairs + an IQ4_NL n-gram table (v2 files) = the merged file's logits
  add_executable(test-vulkan-qwen4-split-load tests/vulkan_qwen4_split_load.cpp)
  target_include_directories(test-vulkan-qwen4-split-load PRIVATE ${TQ_VK_SRC} ${TQ_VK_GEN} ${CMAKE_CURRENT_SOURCE_DIR}/src
                             ${CMAKE_CURRENT_SOURCE_DIR}/src/formats/weight ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(test-vulkan-qwen4-split-load PRIVATE tqllm)
  add_test(NAME vulkan-qwen4-split-load COMMAND test-vulkan-qwen4-split-load)
  set_tests_properties(vulkan-qwen4-split-load PROPERTIES SKIP_RETURN_CODE 77 LABELS vulkan)
  # Muse-Glimmer-1.5 Vulkan engine (TQT3 / TQT / Q8_0, SWA ring + global NoPE, VRAM->GTT spill) vs MuseCpu FP32 oracle
  add_executable(test-muse-vulkan tests/muse_vulkan.cpp src/models/muse/glimmer/muse_cpu.cpp)
  target_include_directories(test-muse-vulkan PRIVATE ${TQ_VK_SRC} ${TQ_VK_GEN} ${CMAKE_CURRENT_SOURCE_DIR}/src
                             ${CMAKE_CURRENT_SOURCE_DIR}/src/models/muse/glimmer ${CMAKE_CURRENT_SOURCE_DIR}/src/formats/weight
                             ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(test-muse-vulkan PRIVATE tqllm)
  target_compile_options(test-muse-vulkan PRIVATE -UNDEBUG)  # its checks are assert()
  add_test(NAME muse-vulkan COMMAND test-muse-vulkan)
  set_tests_properties(muse-vulkan PROPERTIES SKIP_RETURN_CODE 77 LABELS vulkan)
endif()
# the OpenAI-compatible server over the Vulkan engine (tools/tqserve.cpp: its CUDA parts are under TQLLM_WITH_CUDA)
add_executable(tqserve tools/tqserve.cpp)
target_include_directories(tqserve PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/tools ${CMAKE_CURRENT_SOURCE_DIR}/src
                           ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(tqserve PRIVATE tqllm tqjinja)
target_compile_definitions(tqserve PRIVATE TQLLM_COMMIT="${TQLLM_COMMIT}")
install(TARGETS tqserve RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
