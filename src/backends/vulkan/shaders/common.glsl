// Shared by every Vulkan compute shader. FP32 arithmetic only: the oldest targets (GCN gfx8, RX 580) have 8 / 16-bit
// storage but no FP16 math and no int8 dot product, so packed data is loaded narrow and widened to FP32.
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

float sigmoid(float x) { return x >= 0.0 ? 1.0 / (1.0 + exp(-x)) : exp(x) / (1.0 + exp(x)); }

// Sum over the workgroup (WG threads, any subgroup size). Every invocation gets the total. `red` holds one float per
// subgroup; the caller declares it as shared float red[WG / 8].
#define WG_SUM(value, red, result)                                                                  \
    {                                                                                               \
        float s_ = subgroupAdd(value);                                                              \
        if (gl_NumSubgroups == 1) { result = s_; }                                                  \
        else {                                                                                      \
            barrier();                                                                              \
            if (subgroupElect()) red[gl_SubgroupID] = s_;                                           \
            barrier();                                                                              \
            float t_ = 0.0;                                                                         \
            for (uint i_ = 0; i_ < gl_NumSubgroups; ++i_) t_ += red[i_];                            \
            result = t_;                                                                            \
        }                                                                                           \
    }
#define WG_MAX(value, red, result)                                                                  \
    {                                                                                               \
        float s_ = subgroupMax(value);                                                              \
        if (gl_NumSubgroups == 1) { result = s_; }                                                  \
        else {                                                                                      \
            barrier();                                                                              \
            if (subgroupElect()) red[gl_SubgroupID] = s_;                                           \
            barrier();                                                                              \
            float t_ = red[0];                                                                      \
            for (uint i_ = 1; i_ < gl_NumSubgroups; ++i_) t_ = max(t_, red[i_]);                    \
            result = t_;                                                                            \
        }                                                                                           \
    }
