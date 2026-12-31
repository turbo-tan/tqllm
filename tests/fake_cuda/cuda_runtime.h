#pragma once
// Minimal fake CUDA runtime header for CPU-only compilation of tests/tp_comm_abort.cpp.
struct CUstream_st;
using cudaStream_t = CUstream_st *;
