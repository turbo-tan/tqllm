// TQT / TQT3 / TQT2 routed experts (types 306 / 308 / 307): the trellis kernels of fnt_kernels.cuh
// with KB = 8 / 6 / 4 and one FP16 scale per 128-block, in the plain basis (the kernels rotate their inputs
// by TQ4's 128-Hadamard), so a MoE engine or drafter runs TQT/TQT3/TQT2 experts natively.
#include "fnt_kernels.cuh"

#include <stdexcept>
#include <string>

namespace tqllm_cuda {
void trellis_run_tqt(const TrellisCall & k) {
    if (k.t.kb == 8) fntk::run_code<fntk::TqtCode, false>(k);
    else if (k.t.kb == 6) fntk::run_code<fntk::Tqt3Code, false>(k);
    else if (k.t.kb == 4) fntk::run_code<fntk::Tqt2Code, false>(k);
    else throw std::invalid_argument("TQT experts: unsupported kb " + std::to_string(k.t.kb));
}
}  // namespace tqllm_cuda
