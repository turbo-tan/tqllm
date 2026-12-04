#include "mmq_experts.cuh"  // split from mmq_experts.cu: the MMQ kernels of IQ2_S and IQ2_XXS

TQ_MMQ_RUN(GGML_TYPE_IQ2_S);
TQ_MMQ_RUN(GGML_TYPE_IQ2_XXS);
TQ_MMQ_WARM(GGML_TYPE_IQ2_S);
TQ_MMQ_WARM(GGML_TYPE_IQ2_XXS);
