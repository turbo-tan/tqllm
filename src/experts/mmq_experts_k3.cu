#include "mmq_experts.cuh"  // split from mmq_experts.cu: the MMQ kernels of Q3_K

TQ_MMQ_RUN(GGML_TYPE_Q3_K);
TQ_MMQ_WARM(GGML_TYPE_Q3_K);
