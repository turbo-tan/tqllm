// Group-mixed FNT-k with 640-weight scale groups: split from fnt.cu for object SASS budget
#include "fnt_kernels.cuh"

namespace tqllm_cuda {
void trellis_run_g640_mix(const TrellisCall & k) {
    switch (k.t.kb) {
        case 4: fntk::run_code<fntk::FntCode<4>, true>(k); break;
        case 5: fntk::run_code<fntk::FntCode<5>, true>(k); break;
        case 6: fntk::run_code<fntk::FntCode<6>, true>(k); break;
        default: fntk::run_code<fntk::FntCode<7>, true>(k); break;
    }
}
}  // namespace tqllm_cuda
