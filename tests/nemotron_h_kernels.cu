#include "mamba2_scan.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using tqllm_nemotron::bf16;
using tqllm_nemotron::f16;

void ck(cudaError_t e, const char * where) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", where, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <typename T>
struct DevBuf {
    T * ptr = nullptr;
    size_t count = 0;

    explicit DevBuf(size_t n) : count(n) {
        if (n) {
            ck(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc");
        }
    }
    ~DevBuf() {
        if (ptr) {
            cudaFree(ptr);
        }
    }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;

    void upload(const std::vector<T> & h) {
        if (h.size() != count) {
            std::fprintf(stderr, "DevBuf::upload size mismatch\n");
            std::exit(1);
        }
        if (count) {
            ck(cudaMemcpy(ptr, h.data(), count * sizeof(T), cudaMemcpyHostToDevice), "upload");
        }
    }
    std::vector<T> download() const {
        std::vector<T> h(count);
        if (count) {
            ck(cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
        }
        return h;
    }
};

double silu_f64(double x) {
    return x / (1.0 + std::exp(-x));
}

double softplus_f64(double x) {
    return (x > 20.0) ? x : std::log1p(std::exp(x));
}

template <typename T>
T pack_val(double x);

template <>
float pack_val<float>(double x) { return static_cast<float>(x); }

template <>
f16 pack_val<f16>(double x) { return __float2half_rn(static_cast<float>(x)); }

template <>
bf16 pack_val<bf16>(double x) { return __float2bfloat16_rn(static_cast<float>(x)); }

double unpack_val(float v) { return static_cast<double>(v); }
double unpack_val(f16 v) { return static_cast<double>(__half2float(v)); }
double unpack_val(bf16 v) { return static_cast<double>(__bfloat162float(v)); }

template <typename T>
const char * dtype_name();
template <> const char * dtype_name<float>() { return "f32"; }
template <> const char * dtype_name<f16>() { return "f16"; }
template <> const char * dtype_name<bf16>() { return "bf16"; }

template <typename T>
double dtype_atol();
template <> double dtype_atol<float>() { return 1e-5; }
template <> double dtype_atol<f16>() { return 5e-3; }
template <> double dtype_atol<bf16>() { return 2e-2; }

template <typename T>
double dtype_rtol();
template <> double dtype_rtol<float>() { return 1e-5; }
template <> double dtype_rtol<f16>() { return 5e-3; }
template <> double dtype_rtol<bf16>() { return 2e-2; }

template <typename T>
void check_close(const std::vector<T> & got, const std::vector<double> & ref, double atol, double rtol, const std::string & label) {
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "FAIL %s: size mismatch %zu vs %zu\n", label.c_str(), got.size(), ref.size());
        std::exit(1);
    }
    double max_err = 0.0;
    size_t worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = unpack_val(got[i]);
        const double r = ref[i];
        const double err = std::fabs(g - r);
        const double lim = atol + rtol * std::fabs(r);
        if (err > max_err) {
            max_err = err;
            worst = i;
        }
        if (!(err <= lim)) {
            std::fprintf(stderr,
                "FAIL %s at idx %zu: got=%.8f ref=%.8f err=%.8f lim=%.8f\n",
                label.c_str(), i, g, r, err, lim);
            std::exit(1);
        }
    }
    std::printf("  PASS %-42s max_err=%.3e (idx %zu)\n", label.c_str(), max_err, worst);
}

// Exact FP64 CPU reference for mamba2_conv1d_step.
void ref_conv1d_step(
    const std::vector<double> & xbc_in,
    std::vector<double> & conv_state,
    const std::vector<double> & conv_w,
    const std::vector<double> * conv_b,
    std::vector<double> & xbc_out,
    int n_seqs, int d_conv_ch, int d_conv, int in_stride
) {
    const int hist = d_conv - 1;
    xbc_out.assign(size_t(n_seqs) * d_conv_ch, 0.0);
    for (int s = 0; s < n_seqs; ++s) {
        for (int c = 0; c < d_conv_ch; ++c) {
            const double x_cur = xbc_in[size_t(s) * in_stride + c];
            double acc = 0.0;
            for (int k = 0; k < hist; ++k) {
                acc += conv_state[(size_t(s) * d_conv_ch + c) * hist + k] * conv_w[size_t(c) * d_conv + k];
            }
            acc += x_cur * conv_w[size_t(c) * d_conv + hist];
            if (conv_b) {
                acc += (*conv_b)[c];
            }
            for (int k = 0; k < hist - 1; ++k) {
                conv_state[(size_t(s) * d_conv_ch + c) * hist + k] =
                    conv_state[(size_t(s) * d_conv_ch + c) * hist + k + 1];
            }
            if (hist > 0) {
                conv_state[(size_t(s) * d_conv_ch + c) * hist + hist - 1] = x_cur;
            }
            xbc_out[size_t(s) * d_conv_ch + c] = silu_f64(acc);
        }
    }
}

// Exact FP64 CPU reference for mamba2_step.
void ref_mamba2_step(
    std::vector<double> & state,
    const std::vector<double> & xbc,
    const std::vector<double> & z,
    const std::vector<double> & dt_in,
    const std::vector<double> & dt_bias,
    const std::vector<double> & A,
    const std::vector<double> & D,
    std::vector<double> & y_gated,
    int n_seqs, int n_head, int head_dim, int d_state, int n_group,
    int z_stride, int dt_stride, double dt_min
) {
    const int d_inner = n_head * head_dim;
    const int d_conv_ch = d_inner + 2 * n_group * d_state;
    y_gated.assign(size_t(n_seqs) * d_inner, 0.0);

    for (int s = 0; s < n_seqs; ++s) {
        for (int h = 0; h < n_head; ++h) {
            const int g = h / (n_head / n_group);
            const double dt_raw = dt_in[size_t(s) * dt_stride + h] + dt_bias[h];
            double dt = softplus_f64(dt_raw);
            if (dt < dt_min) {
                dt = dt_min;
            }
            const double dA = std::exp(dt * A[h]);
            for (int d = 0; d < head_dim; ++d) {
                const double x_val = xbc[size_t(s) * d_conv_ch + h * head_dim + d];
                double y_acc = 0.0;
                const size_t s_base = ((size_t(s) * n_head + h) * head_dim + d) * d_state;
                const size_t b_base = size_t(s) * d_conv_ch + d_inner + size_t(g) * d_state;
                const size_t c_base = b_base + size_t(n_group) * d_state;
                for (int n = 0; n < d_state; ++n) {
                    const double s_new = dA * state[s_base + n] + (dt * xbc[b_base + n]) * x_val;
                    state[s_base + n] = s_new;
                    y_acc += s_new * xbc[c_base + n];
                }
                const double y_val = y_acc + D[h] * x_val;
                const double z_val = z[size_t(s) * z_stride + h * head_dim + d];
                y_gated[size_t(s) * d_inner + h * head_dim + d] = y_val * silu_f64(z_val);
            }
        }
    }
}

// Exact FP64 CPU reference for mamba2_group_rmsnorm.
void ref_group_rmsnorm(
    const std::vector<double> & y_gated,
    const std::vector<double> & norm_w,
    std::vector<double> & out,
    int n_seqs, int d_inner, int n_group, double eps
) {
    const int group_dim = d_inner / n_group;
    out.assign(size_t(n_seqs) * d_inner, 0.0);
    for (int s = 0; s < n_seqs; ++s) {
        for (int g = 0; g < n_group; ++g) {
            const int base = g * group_dim;
            double sum_sq = 0.0;
            for (int i = 0; i < group_dim; ++i) {
                const double v = y_gated[size_t(s) * d_inner + base + i];
                sum_sq += v * v;
            }
            const double inv_rms = 1.0 / std::sqrt(sum_sq / double(group_dim) + eps);
            for (int i = 0; i < group_dim; ++i) {
                out[size_t(s) * d_inner + base + i] =
                    (y_gated[size_t(s) * d_inner + base + i] * inv_rms) * norm_w[base + i];
            }
        }
    }
}

void call_conv1d(const float * in, float * st, const float * w, const float * b, float * out,
                 int ns, int ch, int dc, int str, cudaStream_t s) {
    tqllm_nemotron::mamba2_conv1d_step_f32(in, st, w, b, out, ns, ch, dc, str, s);
}
void call_conv1d(const f16 * in, float * st, const float * w, const float * b, f16 * out,
                 int ns, int ch, int dc, int str, cudaStream_t s) {
    tqllm_nemotron::mamba2_conv1d_step_f16(in, st, w, b, out, ns, ch, dc, str, s);
}
void call_conv1d(const bf16 * in, float * st, const float * w, const float * b, bf16 * out,
                 int ns, int ch, int dc, int str, cudaStream_t s) {
    tqllm_nemotron::mamba2_conv1d_step_bf16(in, st, w, b, out, ns, ch, dc, str, s);
}

void call_step(float * st, const float * xbc, const float * z, const float * dt,
               const float * dtb, const float * A, const float * D, float * yg,
               int ns, int nh, int hd, int ds, int ng, int zs, int dts, float dtm, cudaStream_t s) {
    tqllm_nemotron::mamba2_step_f32(st, xbc, z, dt, dtb, A, D, yg, ns, nh, hd, ds, ng, zs, dts, dtm, s);
}
void call_step(float * st, const f16 * xbc, const f16 * z, const f16 * dt,
               const float * dtb, const float * A, const float * D, float * yg,
               int ns, int nh, int hd, int ds, int ng, int zs, int dts, float dtm, cudaStream_t s) {
    tqllm_nemotron::mamba2_step_f16(st, xbc, z, dt, dtb, A, D, yg, ns, nh, hd, ds, ng, zs, dts, dtm, s);
}
void call_step(float * st, const bf16 * xbc, const bf16 * z, const bf16 * dt,
               const float * dtb, const float * A, const float * D, float * yg,
               int ns, int nh, int hd, int ds, int ng, int zs, int dts, float dtm, cudaStream_t s) {
    tqllm_nemotron::mamba2_step_bf16(st, xbc, z, dt, dtb, A, D, yg, ns, nh, hd, ds, ng, zs, dts, dtm, s);
}

void call_gnorm(const float * yg, const float * w, float * out, int ns, int di, int ng, float eps, cudaStream_t s) {
    tqllm_nemotron::mamba2_group_rmsnorm_f32(yg, w, out, ns, di, ng, eps, s);
}
void call_gnorm(const float * yg, const float * w, f16 * out, int ns, int di, int ng, float eps, cudaStream_t s) {
    tqllm_nemotron::mamba2_group_rmsnorm_f16(yg, w, out, ns, di, ng, eps, s);
}
void call_gnorm(const float * yg, const float * w, bf16 * out, int ns, int di, int ng, float eps, cudaStream_t s) {
    tqllm_nemotron::mamba2_group_rmsnorm_bf16(yg, w, out, ns, di, ng, eps, s);
}

void call_relu2(const float * x, const float * mul, float * y, size_t n, float sc, cudaStream_t s) {
    tqllm_nemotron::relu2_mul_f32(x, mul, y, n, sc, s);
}
void call_relu2(const f16 * x, const f16 * mul, f16 * y, size_t n, float sc, cudaStream_t s) {
    tqllm_nemotron::relu2_mul_f16(x, mul, y, n, sc, s);
}
void call_relu2(const bf16 * x, const bf16 * mul, bf16 * y, size_t n, float sc, cudaStream_t s) {
    tqllm_nemotron::relu2_mul_bf16(x, mul, y, n, sc, s);
}

template <typename T>
void test_conv1d(std::mt19937 & rng, bool nonzero_init, bool use_bias) {
    const int n_seqs = 2;
    const int d_conv_ch = 320;
    const int d_conv = 4;
    const int in_stride = d_conv_ch + 64;  // test zero-copy strided slice
    const int hist = d_conv - 1;

    std::uniform_real_distribution<double> dist(-1.2, 1.2);
    std::vector<float> h_w(size_t(d_conv_ch) * d_conv);
    std::vector<double> r_w(h_w.size());
    for (size_t i = 0; i < h_w.size(); ++i) {
        h_w[i] = static_cast<float>(dist(rng));
        r_w[i] = static_cast<double>(h_w[i]);
    }
    std::vector<float> h_b(d_conv_ch);
    std::vector<double> r_b(d_conv_ch);
    for (int i = 0; i < d_conv_ch; ++i) {
        h_b[i] = static_cast<float>(dist(rng));
        r_b[i] = static_cast<double>(h_b[i]);
    }

    std::vector<float> h_st(size_t(n_seqs) * d_conv_ch * hist, 0.0f);
    std::vector<double> r_st(h_st.size(), 0.0);
    if (nonzero_init) {
        for (size_t i = 0; i < h_st.size(); ++i) {
            h_st[i] = static_cast<float>(dist(rng));
            r_st[i] = static_cast<double>(h_st[i]);
        }
    }

    DevBuf<float> d_st(h_st.size());
    DevBuf<float> d_w(h_w.size());
    DevBuf<float> d_b(h_b.size());
    DevBuf<T> d_in(size_t(n_seqs) * in_stride);
    DevBuf<T> d_out(size_t(n_seqs) * d_conv_ch);
    d_st.upload(h_st);
    d_w.upload(h_w);
    d_b.upload(h_b);

    // Run 3 sequential decode steps so state shifts completely through the window.
    std::vector<double> r_out;
    for (int step = 0; step < 3; ++step) {
        std::vector<T> h_in(size_t(n_seqs) * in_stride);
        std::vector<double> r_in(h_in.size());
        for (size_t i = 0; i < h_in.size(); ++i) {
            h_in[i] = pack_val<T>(dist(rng));
            r_in[i] = unpack_val(h_in[i]);
        }
        d_in.upload(h_in);
        call_conv1d(d_in.ptr, d_st.ptr, d_w.ptr, use_bias ? d_b.ptr : nullptr,
                    d_out.ptr, n_seqs, d_conv_ch, d_conv, in_stride, nullptr);
        ck(cudaDeviceSynchronize(), "conv1d sync");
        ref_conv1d_step(r_in, r_st, r_w, use_bias ? &r_b : nullptr, r_out, n_seqs, d_conv_ch, d_conv, in_stride);
    }

    const std::string tag = std::string("conv1d_") + dtype_name<T>() +
                            (nonzero_init ? "_nz" : "_z") + (use_bias ? "_bias" : "_nobias");
    check_close(d_out.download(), r_out, dtype_atol<T>(), dtype_rtol<T>(), tag + ".out");
    check_close(d_st.download(), r_st, 1e-5, 1e-5, tag + ".state");
}

template <typename T>
void test_mamba2_step(std::mt19937 & rng, int d_state, bool nonzero_init) {
    const int n_seqs = 2;
    const int n_head = 8;
    const int head_dim = 16;
    const int n_group = 2;
    const int d_inner = n_head * head_dim;
    const int d_conv_ch = d_inner + 2 * n_group * d_state;
    const int z_stride = d_inner + 32;
    const int dt_stride = n_head + 16;
    const float dt_min = 1e-4f;

    std::uniform_real_distribution<double> dist(-0.8, 0.8);
    std::uniform_real_distribution<double> a_dist(-2.0, -0.05);

    std::vector<float> h_dtb(n_head), h_A(n_head), h_D(n_head);
    std::vector<double> r_dtb(n_head), r_A(n_head), r_D(n_head);
    for (int h = 0; h < n_head; ++h) {
        h_dtb[h] = static_cast<float>(dist(rng));
        h_A[h] = static_cast<float>(a_dist(rng));
        h_D[h] = static_cast<float>(dist(rng));
        r_dtb[h] = static_cast<double>(h_dtb[h]);
        r_A[h] = static_cast<double>(h_A[h]);
        r_D[h] = static_cast<double>(h_D[h]);
    }

    const size_t st_elems = size_t(n_seqs) * n_head * head_dim * d_state;
    std::vector<float> h_st(st_elems, 0.0f);
    std::vector<double> r_st(st_elems, 0.0);
    if (nonzero_init) {
        for (size_t i = 0; i < st_elems; ++i) {
            h_st[i] = static_cast<float>(dist(rng));
            r_st[i] = static_cast<double>(h_st[i]);
        }
    }

    DevBuf<float> d_st(st_elems);
    DevBuf<float> d_dtb(n_head), d_A(n_head), d_D(n_head);
    DevBuf<T> d_xbc(size_t(n_seqs) * d_conv_ch);
    DevBuf<T> d_z(size_t(n_seqs) * z_stride);
    DevBuf<T> d_dt(size_t(n_seqs) * dt_stride);
    DevBuf<float> d_yg(size_t(n_seqs) * d_inner);

    d_st.upload(h_st);
    d_dtb.upload(h_dtb);
    d_A.upload(h_A);
    d_D.upload(h_D);

    std::vector<double> r_yg;
    for (int step = 0; step < 2; ++step) {
        std::vector<T> h_xbc(size_t(n_seqs) * d_conv_ch);
        std::vector<T> h_z(size_t(n_seqs) * z_stride);
        std::vector<T> h_dt(size_t(n_seqs) * dt_stride);
        std::vector<double> r_xbc(h_xbc.size()), r_z(h_z.size()), r_dt(h_dt.size());
        for (size_t i = 0; i < h_xbc.size(); ++i) {
            h_xbc[i] = pack_val<T>(dist(rng));
            r_xbc[i] = unpack_val(h_xbc[i]);
        }
        for (size_t i = 0; i < h_z.size(); ++i) {
            h_z[i] = pack_val<T>(dist(rng));
            r_z[i] = unpack_val(h_z[i]);
        }
        for (size_t i = 0; i < h_dt.size(); ++i) {
            h_dt[i] = pack_val<T>(dist(rng));
            r_dt[i] = unpack_val(h_dt[i]);
        }
        d_xbc.upload(h_xbc);
        d_z.upload(h_z);
        d_dt.upload(h_dt);

        call_step(d_st.ptr, d_xbc.ptr, d_z.ptr, d_dt.ptr, d_dtb.ptr, d_A.ptr, d_D.ptr, d_yg.ptr,
                  n_seqs, n_head, head_dim, d_state, n_group, z_stride, dt_stride, dt_min, nullptr);
        ck(cudaDeviceSynchronize(), "mamba2_step sync");
        ref_mamba2_step(r_st, r_xbc, r_z, r_dt, r_dtb, r_A, r_D, r_yg,
                        n_seqs, n_head, head_dim, d_state, n_group, z_stride, dt_stride, dt_min);
    }

    const std::string tag = std::string("mamba2_step_") + dtype_name<T>() +
                            "_ds" + std::to_string(d_state) + (nonzero_init ? "_nz" : "_z");
    // Outputs y_gated and state are FP32 accumulated from quantized inputs.
    check_close(d_yg.download(), r_yg, 1e-4, 1e-4, tag + ".y_gated");
    check_close(d_st.download(), r_st, 1e-4, 1e-4, tag + ".state");
}

template <typename T>
void test_group_rmsnorm(std::mt19937 & rng) {
    const int n_seqs = 2;
    const int d_inner = 512;
    const int n_group = 8;
    const float eps = 1e-5f;

    std::uniform_real_distribution<double> dist(-1.5, 1.5);
    std::vector<float> h_yg(size_t(n_seqs) * d_inner), h_w(d_inner);
    std::vector<double> r_yg(h_yg.size()), r_w(h_w.size());
    for (size_t i = 0; i < h_yg.size(); ++i) {
        h_yg[i] = static_cast<float>(dist(rng));
        r_yg[i] = static_cast<double>(h_yg[i]);
    }
    for (size_t i = 0; i < h_w.size(); ++i) {
        h_w[i] = static_cast<float>(0.5 + 0.5 * dist(rng));
        r_w[i] = static_cast<double>(h_w[i]);
    }

    DevBuf<float> d_yg(h_yg.size()), d_w(h_w.size());
    DevBuf<T> d_out(h_yg.size());
    d_yg.upload(h_yg);
    d_w.upload(h_w);

    call_gnorm(d_yg.ptr, d_w.ptr, d_out.ptr, n_seqs, d_inner, n_group, eps, nullptr);
    ck(cudaDeviceSynchronize(), "group_rmsnorm sync");

    std::vector<double> r_out;
    ref_group_rmsnorm(r_yg, r_w, r_out, n_seqs, d_inner, n_group, eps);
    check_close(d_out.download(), r_out, dtype_atol<T>(), dtype_rtol<T>(),
                std::string("group_rmsnorm_") + dtype_name<T>());
}

template <typename T>
void test_relu2_mul(std::mt19937 & rng, bool use_mul, float scale) {
    const size_t n = 1029;
    std::uniform_real_distribution<double> dist(-2.0, 2.0);
    std::vector<T> h_x(n), h_m(n);
    std::vector<double> r_out(n);
    for (size_t i = 0; i < n; ++i) {
        const double xv = (i % 17 == 0) ? 0.0 : dist(rng);
        h_x[i] = pack_val<T>(xv);
        h_m[i] = pack_val<T>(dist(rng));
        const double xq = unpack_val(h_x[i]);
        const double mq = use_mul ? unpack_val(h_m[i]) : 1.0;
        const double r = (xq > 0.0) ? (xq * xq) : 0.0;
        r_out[i] = r * mq * double(scale);
    }

    DevBuf<T> d_x(n), d_m(n), d_y(n);
    d_x.upload(h_x);
    d_m.upload(h_m);

    call_relu2(d_x.ptr, use_mul ? d_m.ptr : nullptr, d_y.ptr, n, scale, nullptr);
    ck(cudaDeviceSynchronize(), "relu2_mul sync");

    const std::string tag = std::string("relu2_") + dtype_name<T>() + (use_mul ? "_mul" : "_plain");
    check_close(d_y.download(), r_out, dtype_atol<T>(), dtype_rtol<T>(), tag);
}

template <typename T>
void run_all_for_dtype(std::mt19937 & rng) {
    test_conv1d<T>(rng, false, true);
    test_conv1d<T>(rng, true, true);
    test_conv1d<T>(rng, true, false);
    test_mamba2_step<T>(rng, 64, false);
    test_mamba2_step<T>(rng, 64, true);
    test_mamba2_step<T>(rng, 128, true);
    test_group_rmsnorm<T>(rng);
    test_relu2_mul<T>(rng, false, 1.0f);
    test_relu2_mul<T>(rng, true, 2.5f);
}

void test_mamba2_prefill_parity(std::mt19937 & rng) {
    const int n_tok = 64;
    const int n_head = 16;
    const int head_dim = 32;
    const int d_state = 128;
    const int n_group = 4;
    const int d_conv = 4;
    const int d_inner = n_head * head_dim;
    const int d_conv_ch = d_inner + 2 * n_group * d_state;
    const int d_in_proj = d_inner + d_conv_ch + n_head;
    const float eps = 1e-5f;

    std::uniform_real_distribution<double> dist(-0.5, 0.5);
    std::uniform_real_distribution<double> a_dist(-2.0, -0.1);
    std::vector<bf16> h_in(size_t(n_tok) * d_in_proj);
    for (auto & v : h_in) v = pack_val<bf16>(dist(rng));
    std::vector<float> h_cw(size_t(d_conv_ch) * d_conv), h_cb(d_conv_ch), h_dtb(n_head), h_a(n_head), h_d(n_head), h_nw(d_inner);
    for (auto & v : h_cw) v = static_cast<float>(dist(rng));
    for (auto & v : h_cb) v = static_cast<float>(dist(rng));
    for (auto & v : h_dtb) v = static_cast<float>(dist(rng));
    for (auto & v : h_a) v = static_cast<float>(a_dist(rng));
    for (auto & v : h_d) v = static_cast<float>(dist(rng));
    for (auto & v : h_nw) v = static_cast<float>(0.5 + std::fabs(dist(rng)));

    std::vector<float> h_cst0(size_t(d_conv_ch) * (d_conv - 1));
    std::vector<float> h_sst0(size_t(n_head) * head_dim * d_state);
    for (auto & v : h_cst0) v = static_cast<float>(dist(rng));
    for (auto & v : h_sst0) v = static_cast<float>(dist(rng));

    DevBuf<bf16> d_in(h_in.size()), d_xbc_seq(d_conv_ch), d_xbc_bat(size_t(n_tok) * d_conv_ch);
    DevBuf<bf16> d_out_seq(size_t(n_tok) * d_inner), d_out_bat(size_t(n_tok) * d_inner);
    DevBuf<float> d_cw(h_cw.size()), d_cb(h_cb.size()), d_dtb(h_dtb.size()), d_a(h_a.size()), d_d(h_d.size()), d_nw(h_nw.size());
    DevBuf<float> d_cst_seq(h_cst0.size()), d_cst_bat(h_cst0.size());
    DevBuf<float> d_sst_seq(h_sst0.size()), d_sst_bat(h_sst0.size());
    DevBuf<float> d_yg_seq(d_inner), d_yg_bat(size_t(n_tok) * d_inner);
    d_in.upload(h_in); d_cw.upload(h_cw); d_cb.upload(h_cb); d_dtb.upload(h_dtb); d_a.upload(h_a); d_d.upload(h_d); d_nw.upload(h_nw);
    d_cst_seq.upload(h_cst0); d_cst_bat.upload(h_cst0);
    d_sst_seq.upload(h_sst0); d_sst_bat.upload(h_sst0);

    // Sequential reference on GPU
    for (int t = 0; t < n_tok; ++t) {
        const bf16 * row = d_in.ptr + size_t(t) * d_in_proj;
        tqllm_nemotron::mamba2_conv1d_step_bf16(row + d_inner, d_cst_seq.ptr, d_cw.ptr, d_cb.ptr, d_xbc_seq.ptr, 1, d_conv_ch, d_conv, d_in_proj, nullptr);
        tqllm_nemotron::mamba2_step_bf16(d_sst_seq.ptr, d_xbc_seq.ptr, row, row + d_inner + d_conv_ch, d_dtb.ptr, d_a.ptr, d_d.ptr, d_yg_seq.ptr,
                                         1, n_head, head_dim, d_state, n_group, d_in_proj, d_in_proj, 0.0f, nullptr);
        tqllm_nemotron::mamba2_group_rmsnorm_bf16(d_yg_seq.ptr, d_nw.ptr, d_out_seq.ptr + size_t(t) * d_inner, 1, d_inner, n_group, eps, nullptr);
    }

    // Batched prefill
    tqllm_nemotron::mamba2_conv1d_prefill_bf16(d_in.ptr + d_inner, d_cst_bat.ptr, d_cw.ptr, d_cb.ptr, d_xbc_bat.ptr, n_tok, d_conv_ch, d_conv, d_in_proj, nullptr);
    tqllm_nemotron::mamba2_scan_prefill_bf16(d_sst_bat.ptr, d_xbc_bat.ptr, d_in.ptr, d_in.ptr + d_inner + d_conv_ch, d_dtb.ptr, d_a.ptr, d_d.ptr, d_yg_bat.ptr,
                                             n_tok, n_head, head_dim, d_state, n_group, d_in_proj, d_in_proj, 0.0f, nullptr);
    tqllm_nemotron::mamba2_group_rmsnorm_bf16(d_yg_bat.ptr, d_nw.ptr, d_out_bat.ptr, n_tok, d_inner, n_group, eps, nullptr);
    ck(cudaDeviceSynchronize(), "mamba2_prefill_parity sync");

    auto to_d = [](const auto & v) {
        std::vector<double> r(v.size());
        for (size_t i = 0; i < v.size(); ++i) r[i] = unpack_val(v[i]);
        return r;
    };
    check_close(d_out_bat.download(), to_d(d_out_seq.download()), 1e-5, 1e-5, "mamba2_prefill_out_bf16");
    check_close(d_cst_bat.download(), to_d(d_cst_seq.download()), 1e-6, 1e-6, "mamba2_prefill_conv_state");
    check_close(d_sst_bat.download(), to_d(d_sst_seq.download()), 1e-5, 1e-5, "mamba2_prefill_ssm_state");
}

void test_nope_gqa_prefill_and_fused_f16(std::mt19937 & rng) {
    std::uniform_real_distribution<double> dist(-0.6, 0.6);
    for (int hd : {128, 256}) {
        const int n_head = (hd == 128) ? 32 : 16;
        const int n_kv = 2;
        const int gqa = n_head / n_kv;
        const int pos0 = (hd == 128) ? 7 : 0;
        const int n_tok = (hd == 128) ? 35 : 19;
        const int total_kv = pos0 + n_tok;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

        std::vector<bf16> h_q(size_t(n_tok) * n_head * hd);
        std::vector<bf16> h_kc(size_t(total_kv) * n_kv * hd);
        std::vector<bf16> h_vc(size_t(total_kv) * n_kv * hd);
        for (auto & v : h_q) v = pack_val<bf16>(dist(rng));
        for (auto & v : h_kc) v = pack_val<bf16>(dist(rng));
        for (auto & v : h_vc) v = pack_val<bf16>(dist(rng));

        std::vector<double> ref(size_t(n_tok) * n_head * hd, 0.0);
        for (int t = 0; t < n_tok; ++t) {
            const int n_keys = pos0 + t + 1;
            for (int h = 0; h < n_head; ++h) {
                const int kvh = h / gqa;
                std::vector<double> scores(n_keys, 0.0);
                double mx = -1e300;
                for (int k = 0; k < n_keys; ++k) {
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d) {
                        dot += unpack_val(h_q[(size_t(t) * n_head + h) * hd + d]) *
                               unpack_val(h_kc[(size_t(k) * n_kv + kvh) * hd + d]);
                    }
                    scores[k] = dot * double(scale);
                    mx = std::max(mx, scores[k]);
                }
                double denom = 0.0;
                for (int k = 0; k < n_keys; ++k) {
                    scores[k] = std::exp(scores[k] - mx);
                    denom += scores[k];
                }
                for (int d = 0; d < hd; ++d) {
                    double acc = 0.0;
                    for (int k = 0; k < n_keys; ++k) {
                        acc += (scores[k] / denom) * unpack_val(h_vc[(size_t(k) * n_kv + kvh) * hd + d]);
                    }
                    ref[(size_t(t) * n_head + h) * hd + d] = acc;
                }
            }
        }

        DevBuf<bf16> d_q(h_q.size()), d_kc(h_kc.size()), d_vc(h_vc.size()), d_out(h_q.size());
        DevBuf<int> d_pos(1);
        d_q.upload(h_q);
        d_kc.upload(h_kc);
        d_vc.upload(h_vc);
        d_pos.upload({pos0});
        tqllm_nemotron::nope_gqa_prefill_bf16(
            d_q.ptr, d_kc.ptr, d_vc.ptr, d_out.ptr,
            d_pos.ptr, n_tok, n_head, n_kv, hd, scale, nullptr);
        ck(cudaDeviceSynchronize(), "nope_gqa_prefill_bf16 sync");
        check_close(d_out.download(), ref, 1.5e-2, 1.5e-2,
                    hd == 128 ? "nope_gqa_prefill_hd128_gqa16" : "nope_gqa_prefill_hd256_gqa8");

        // Also verify fixed-split single-token decode attention at the last position (pos0 + n_tok - 1) and pos = 2 (< 8 splits).
        for (int test_t : {0, n_tok - 1}) {
            DevBuf<bf16> d_dec_out(size_t(n_head) * hd);
            DevBuf<float> d_part(static_cast<size_t>(tqllm_nemotron::nope_gqa_decode_partial_floats(n_head, hd)));
            d_pos.upload({pos0 + test_t});
            tqllm_nemotron::nope_gqa_decode_bf16(
                d_q.ptr + size_t(test_t) * n_head * hd, d_kc.ptr, d_vc.ptr,
                d_dec_out.ptr, d_part.ptr, d_pos.ptr, n_head, n_kv, hd, scale, nullptr);
            ck(cudaDeviceSynchronize(), "nope_gqa_decode_bf16 sync");
            std::vector<double> ref_slice(
                ref.begin() + ptrdiff_t(size_t(test_t) * n_head * hd),
                ref.begin() + ptrdiff_t(size_t(test_t + 1) * n_head * hd));
            check_close(d_dec_out.download(), ref_slice, 1.5e-2, 1.5e-2,
                        hd == 128 ? "nope_gqa_decode_hd128_gqa16" : "nope_gqa_decode_hd256_gqa8");
        }
    }

    // Verify fused FP16 epilogue on rmsnorm_bf16 matches bf16_to_f16 bit-for-bit.
    const int rows = 4, cols = 2688;
    std::vector<bf16> h_x(size_t(rows) * cols);
    std::vector<float> h_w(cols);
    for (auto & v : h_x) v = pack_val<bf16>(dist(rng));
    for (auto & v : h_w) v = static_cast<float>(0.5 + std::fabs(dist(rng)));
    DevBuf<bf16> d_x(h_x.size()), d_y(h_x.size());
    DevBuf<float> d_w(h_w.size());
    DevBuf<f16> d_yh_fused(h_x.size()), d_yh_sep(h_x.size());
    d_x.upload(h_x);
    d_w.upload(h_w);
    tqllm_nemotron::rmsnorm_bf16(d_x.ptr, d_w.ptr, d_y.ptr, rows, cols, 1e-5f, nullptr, d_yh_fused.ptr);
    tqllm_nemotron::bf16_to_f16(d_y.ptr, d_yh_sep.ptr, h_x.size(), nullptr);
    ck(cudaDeviceSynchronize(), "rmsnorm_fused_f16 sync");
    auto hf = d_yh_fused.download();
    auto hs = d_yh_sep.download();
    std::vector<double> hs_d(hs.size());
    for (size_t i = 0; i < hs.size(); ++i) hs_d[i] = unpack_val(hs[i]);
    check_close(hf, hs_d, 0.0, 0.0, "rmsnorm_bf16_fused_f16_exact");

    // Verify fused Q8_1 output of rmsnorm_bf16 matches standalone quantize_q8_1_bf16 bit-for-bit.
    DevBuf<int8_t> d_q8_fused(h_x.size()), d_q8_sep(h_x.size());
    DevBuf<float2> d_ds_fused(size_t(rows) * (cols / 32)), d_ds_sep(size_t(rows) * (cols / 32));
    tqllm_nemotron::rmsnorm_bf16(
        d_x.ptr, d_w.ptr, d_y.ptr, rows, cols, 1e-5f, nullptr,
        d_yh_fused.ptr, d_q8_fused.ptr, d_ds_fused.ptr);
    tqllm_nemotron::quantize_q8_1_bf16(d_y.ptr, d_q8_sep.ptr, d_ds_sep.ptr, rows * cols, nullptr);
    ck(cudaDeviceSynchronize(), "rmsnorm_fused_q8_1 sync");
    auto qf = d_q8_fused.download();
    auto qs = d_q8_sep.download();
    auto df = d_ds_fused.download();
    auto ds = d_ds_sep.download();
    if (qf != qs || std::memcmp(df.data(), ds.data(), df.size() * sizeof(float2)) != 0) {
        std::fprintf(stderr, "FAIL rmsnorm_bf16_fused_q8_1_exact\n");
        std::exit(1);
    }
    std::printf("PASS %-42s exact match (%zu bytes)\n", "rmsnorm_bf16_fused_q8_1_exact", qf.size());
}

void test_dp4a_matvec_kernels(std::mt19937 & rng) {
    std::uniform_real_distribution<double> x_dist(-0.75, 0.75);
    std::uniform_real_distribution<double> sc_dist(0.002, 0.025);
    std::uniform_int_distribution<int> q8_dist(-127, 127);
    std::uniform_int_distribution<int> u5_dist(0, 31);

    for (int fmt : {18, 19, 20}) {
        for (int rows : {72, 544}) {  // exercises RPW=1 (<512) and RPW=2 (>=512)
            const int cols = (rows == 72) ? 1856 : 2688;
            const int nb = cols / 32;
            const int n_exp = 3;
            const int topk = 2;
            const int tot_rows = rows * n_exp;

            std::vector<double> w_ref(size_t(tot_rows) * cols, 0.0);
            std::vector<uint8_t> h_w;
            std::vector<uint8_t> h_aux;
            if (fmt == 18) {
                h_w.resize(size_t(tot_rows) * cols);
                h_aux.resize(size_t(tot_rows) * nb * sizeof(f16));
                for (int r = 0; r < tot_rows; ++r) {
                    for (int b = 0; b < nb; ++b) {
                        const f16 dh = __float2half_rn(static_cast<float>(sc_dist(rng)));
                        const double d = static_cast<double>(__half2float(dh));
                        std::memcpy(h_aux.data() + (size_t(r) * nb + b) * 2, &dh, 2);
                        for (int i = 0; i < 32; ++i) {
                            const int8_t q = static_cast<int8_t>(q8_dist(rng));
                            h_w[size_t(r) * cols + b * 32 + i] = static_cast<uint8_t>(q);
                            w_ref[size_t(r) * cols + b * 32 + i] = d * static_cast<double>(q);
                        }
                    }
                }
            } else if (fmt == 19) {
                h_w.resize(size_t(tot_rows) * nb * 16, 0);
                h_aux.resize(size_t(tot_rows) * nb * sizeof(uint2), 0);
                for (int r = 0; r < tot_rows; ++r) {
                    for (int b = 0; b < nb; ++b) {
                        const f16 dh = __float2half_rn(static_cast<float>(sc_dist(rng)));
                        const f16 mh = __float2half_rn(static_cast<float>(-0.15 + 0.30 * sc_dist(rng)));
                        const double d = static_cast<double>(__half2float(dh));
                        const double m = static_cast<double>(__half2float(mh));
                        uint8_t * qs = h_w.data() + (size_t(r) * nb + b) * 16;
                        uint32_t qh = 0;
                        for (int g = 0; g < 4; ++g) {
                            for (int k = 0; k < 4; ++k) {
                                const int v0 = u5_dist(rng);
                                const int v1 = u5_dist(rng);
                                qs[g * 4 + k] = static_cast<uint8_t>((v0 & 0xF) | ((v1 & 0xF) << 4));
                                if (v0 & 16) qh |= (1u << (8 * g + k));
                                if (v1 & 16) qh |= (1u << (8 * g + 4 + k));
                                w_ref[size_t(r) * cols + b * 32 + g * 8 + k] = d * double(v0) + m;
                                w_ref[size_t(r) * cols + b * 32 + g * 8 + 4 + k] = d * double(v1) + m;
                            }
                        }
                        uint32_t sm_u = 0;
                        const __half2 h2 = __halves2half2(dh, mh);
                        std::memcpy(&sm_u, &h2, 4);
                        const uint2 qa = make_uint2(qh, sm_u);
                        std::memcpy(h_aux.data() + (size_t(r) * nb + b) * sizeof(uint2), &qa, sizeof(uint2));
                    }
                }
            } else {
                h_w.resize(size_t(tot_rows) * nb * 16, 0);
                h_aux.resize(size_t(tot_rows) * nb * 6, 0);
                for (int r = 0; r < tot_rows; ++r) {
                    uint8_t * raux = h_aux.data() + size_t(r) * nb * 6;
                    for (int b = 0; b < nb; ++b) {
                        const f16 dh = __float2half_rn(static_cast<float>(sc_dist(rng)));
                        const double d = static_cast<double>(__half2float(dh));
                        uint8_t * qs = h_w.data() + (size_t(r) * nb + b) * 16;
                        uint32_t qh = 0;
                        for (int g = 0; g < 4; ++g) {
                            for (int k = 0; k < 4; ++k) {
                                const int v0 = u5_dist(rng);
                                const int v1 = u5_dist(rng);
                                qs[g * 4 + k] = static_cast<uint8_t>((v0 & 0xF) | ((v1 & 0xF) << 4));
                                if (v0 & 16) qh |= (1u << (8 * g + k));
                                if (v1 & 16) qh |= (1u << (8 * g + 4 + k));
                                w_ref[size_t(r) * cols + b * 32 + g * 8 + k] = d * double(v0 - 16);
                                w_ref[size_t(r) * cols + b * 32 + g * 8 + 4 + k] = d * double(v1 - 16);
                            }
                        }
                        std::memcpy(raux + b * 4, &qh, 4);
                        std::memcpy(raux + nb * 4 + b * 2, &dh, 2);
                    }
                }
            }

            std::vector<bf16> h_x(size_t(topk) * cols);
            for (auto & v : h_x) v = pack_val<bf16>(x_dist(rng));

            DevBuf<uint8_t> d_w(h_w.size()), d_aux(h_aux.size());
            DevBuf<bf16> d_x(h_x.size()), d_y_bf16(tot_rows), d_y_exp(size_t(topk) * rows);
            DevBuf<float> d_y_f32(tot_rows);
            DevBuf<int8_t> d_xq(h_x.size());
            DevBuf<float2> d_xds(size_t(topk) * nb);
            DevBuf<int> d_ids(topk);
            d_w.upload(h_w);
            d_aux.upload(h_aux);
            d_x.upload(h_x);
            const std::vector<int> h_ids = {2, 0};
            d_ids.upload(h_ids);

            tqllm_nemotron::quantize_q8_1_bf16(d_x.ptr, d_xq.ptr, d_xds.ptr, topk * cols, nullptr);
            tqllm_nemotron::dp4a_matvec_bf16(fmt, d_w.ptr, d_aux.ptr, d_xq.ptr, d_xds.ptr, d_y_bf16.ptr, tot_rows, cols, nullptr);
            tqllm_nemotron::dp4a_matvec_f32(fmt, d_w.ptr, d_aux.ptr, d_xq.ptr, d_xds.ptr, d_y_f32.ptr, tot_rows, cols, nullptr);
            tqllm_nemotron::dp4a_expert_matvec_bf16(fmt, d_w.ptr, d_aux.ptr, d_xq.ptr, d_xds.ptr, d_y_exp.ptr, rows, cols, d_ids.ptr, topk, true, nullptr);
            ck(cudaDeviceSynchronize(), "dp4a_matvec sync");

            auto h_xq = d_xq.download();
            auto h_xds = d_xds.download();
            auto x_q8_val = [&](int k_idx, int c) -> double {
                const int b = c / 32;
                const double d = static_cast<double>(h_xds[size_t(k_idx) * nb + b].x);
                return d * static_cast<double>(h_xq[size_t(k_idx) * cols + c]);
            };

            std::vector<double> ref_dense(tot_rows, 0.0);
            for (int r = 0; r < tot_rows; ++r) {
                double s = 0.0;
                for (int c = 0; c < cols; ++c) {
                    s += w_ref[size_t(r) * cols + c] * x_q8_val(0, c);
                }
                ref_dense[r] = s;
            }
            std::vector<double> ref_exp(size_t(topk) * rows, 0.0);
            for (int k = 0; k < topk; ++k) {
                const int e = h_ids[k];
                for (int r = 0; r < rows; ++r) {
                    double s = 0.0;
                    for (int c = 0; c < cols; ++c) {
                        s += w_ref[size_t(e * rows + r) * cols + c] * x_q8_val(k, c);
                    }
                    ref_exp[size_t(k) * rows + r] = s;
                }
            }

            const std::string pfx = "dp4a_fmt" + std::to_string(fmt) + "_r" + std::to_string(rows);
            check_close(d_y_f32.download(), ref_dense, 2e-3, 1e-3, pfx + "_f32");
            check_close(d_y_bf16.download(), ref_dense, 4e-2, 2e-2, pfx + "_bf16");
            check_close(d_y_exp.download(), ref_exp, 4e-2, 2e-2, pfx + "_expert_bf16");
        }
    }
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("test-nemotron-h-kernels: no CUDA device, skipping\n");
        return 77;
    }
    std::mt19937 rng(20261211);
    run_all_for_dtype<float>(rng);
    run_all_for_dtype<f16>(rng);
    run_all_for_dtype<bf16>(rng);
    test_mamba2_prefill_parity(rng);
    test_nope_gqa_prefill_and_fused_f16(rng);
    test_dp4a_matvec_kernels(rng);
    std::printf("test-nemotron-h-kernels: ALL PASS\n");
    return 0;
}
