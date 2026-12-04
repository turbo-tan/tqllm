#include "mmq_experts.cuh"  // split from mmq_experts.cu: the MMQ kernels of IQ4_XS and IQ4_NL

TQ_MMQ_RUN(GGML_TYPE_IQ4_XS);
TQ_MMQ_RUN(GGML_TYPE_IQ4_NL);
TQ_MMQ_WARM(GGML_TYPE_IQ4_XS);
TQ_MMQ_WARM(GGML_TYPE_IQ4_NL);
