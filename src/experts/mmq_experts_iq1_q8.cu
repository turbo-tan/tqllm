#include "mmq_experts.cuh"  // split from mmq_experts.cu: the MMQ kernels of IQ1_S and Q8_0

TQ_MMQ_RUN(GGML_TYPE_IQ1_S);
TQ_MMQ_RUN(GGML_TYPE_Q8_0);
TQ_MMQ_WARM(GGML_TYPE_IQ1_S);
TQ_MMQ_WARM(GGML_TYPE_Q8_0);
