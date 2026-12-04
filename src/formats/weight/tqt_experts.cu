// TQT routed experts (type 306, tqt-c2-v1; the dense format is tqt.cpp / tqt.cu): the trellis kernels of fnt_kernels.cuh
// with KB = 8 (one stream byte per weight pair), an 18-bit window and one FP16 scale per 128-block, in the plain basis
// (the kernels rotate their inputs by TQ4's 128-Hadamard), so a MoE engine runs TQT experts like FNT ones.
#include "fnt_kernels.cuh"

namespace tqllm_cuda {
void trellis_run_tqt(const TrellisCall & k) { fntk::run_code<fntk::TqtCode, false>(k); }
}  // namespace tqllm_cuda
