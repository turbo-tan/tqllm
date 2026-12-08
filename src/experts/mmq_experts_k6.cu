#include "mmq_experts.cuh"  // split from mmq_experts.cu: the MMQ kernels of Q6_K

TQ_MMQ_RUN(GGML_TYPE_Q6_K);
TQ_MMQ_WARM(GGML_TYPE_Q6_K);
