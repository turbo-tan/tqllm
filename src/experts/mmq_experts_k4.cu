#include "mmq_experts.cuh"  // split from mmq_experts.cu: the MMQ kernels of Q4_K and Q5_K

TQ_MMQ_RUN(GGML_TYPE_Q4_K);
TQ_MMQ_RUN(GGML_TYPE_Q5_K);
TQ_MMQ_WARM(GGML_TYPE_Q4_K);
TQ_MMQ_WARM(GGML_TYPE_Q5_K);
