// FNT-k with 512-weight scale groups (types 334-337 for k = 4..7, 342 for k = 8, 343 / 344 for k = 2 / 3; Qwen4 MoE expert rows of 2048 / 512): fnt_kernels.cuh instantiated for
// 4 blocks per group, plain h128 basis only (no group-mixed variant)
#include "fnt_kernels.cuh"

namespace tqllm_cuda {
void trellis_run_g512(const TrellisCall & k) {
    switch (k.t.kb) {
        case 2: fntk::run_code<fntk::Fnt512Code<2>, false>(k); break;
        case 3: fntk::run_code<fntk::Fnt512Code<3>, false>(k); break;
        case 4: fntk::run_code<fntk::Fnt512Code<4>, false>(k); break;
        case 5: fntk::run_code<fntk::Fnt512Code<5>, false>(k); break;
        case 6: fntk::run_code<fntk::Fnt512Code<6>, false>(k); break;
        case 7: fntk::run_code<fntk::Fnt512Code<7>, false>(k); break;
        case 8: fntk::run_code<fntk::Fnt512Code<8>, false>(k); break;
        default: throw std::invalid_argument("FNT 512-groups: k must be 2..8");
    }
}
}  // namespace tqllm_cuda
