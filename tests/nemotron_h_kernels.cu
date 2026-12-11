#include "mamba2_scan.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
    std::printf("test-nemotron-h-kernels: ALL PASS\n");
    return 0;
}
