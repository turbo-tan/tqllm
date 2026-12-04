#include "mmq_experts.cuh"  // split from mmq_experts.cu: the MMQ kernels of IQ3_S and IQ3_XXS

TQ_MMQ_RUN(GGML_TYPE_IQ3_S);
TQ_MMQ_RUN(GGML_TYPE_IQ3_XXS);
TQ_MMQ_WARM(GGML_TYPE_IQ3_S);
TQ_MMQ_WARM(GGML_TYPE_IQ3_XXS);
