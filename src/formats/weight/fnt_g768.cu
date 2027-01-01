// FNT-k with 768-weight scale groups (types 380-386 for k = 2..8; NemoChonk's up matrices, rows of 768): fnt_kernels.cuh
// instantiated for 6 blocks per group, plain h128 basis only (no group-mixed variant)
#include "fnt_kernels.cuh"

namespace tqllm_cuda {
void trellis_run_g768(const TrellisCall & k) {
    switch (k.t.kb) {
        case 2: fntk::run_code<fntk::Fnt768Code<2>, false>(k); break;
        case 3: fntk::run_code<fntk::Fnt768Code<3>, false>(k); break;
        case 4: fntk::run_code<fntk::Fnt768Code<4>, false>(k); break;
        case 5: fntk::run_code<fntk::Fnt768Code<5>, false>(k); break;
        case 6: fntk::run_code<fntk::Fnt768Code<6>, false>(k); break;
        case 7: fntk::run_code<fntk::Fnt768Code<7>, false>(k); break;
        case 8: fntk::run_code<fntk::Fnt768Code<8>, false>(k); break;
        default: throw std::invalid_argument("FNT 768-groups: k must be 2..8");
    }
}
}  // namespace tqllm_cuda
