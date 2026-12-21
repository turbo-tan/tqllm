// Kernels of the CPU backend that have an AVX2 path beside the scalar one. Included twice by cpu_simd_kernels.cpp
// (TQ_VEC 1: AVX2 clone, TQ_VEC 0: baseline clone; TQ_FN names each, TQ_VEC_ATTR is the target attribute or nothing).
// No include guard on purpose.
TQ_VEC_ATTR static void TQ_FN(cpu_softcap_f32)(float * logits, int n, float softcap)  {
    if (softcap <= 0.0f) return;
    const float inv = 1.0f / softcap;
    int i = 0;
#if TQ_VEC
    if (cpu_has_avx2_fma_f16c()) {
        const __m256 vsc = _mm256_set1_ps(softcap);
        const __m256 vinv = _mm256_set1_ps(inv);
        for (; i + 8 <= n; i += 8) {
            const __m256 x = _mm256_mul_ps(_mm256_loadu_ps(logits + i), vinv);
            _mm256_storeu_ps(logits + i, _mm256_mul_ps(vsc, avx2_tanh_ps(x)));
        }
    }
#endif
    for (; i < n; ++i) logits[i] = softcap * std::tanh(logits[i] * inv);
}

TQ_VEC_ATTR static void TQ_FN(cpu_swiglu_f32)(const float * gate, const float * up, float * dst, int n)  {
    int i = 0;
#if TQ_VEC
    if (cpu_has_avx2_fma_f16c()) {
        for (; i + 8 <= n; i += 8) {
            const __m256 g = _mm256_loadu_ps(gate + i);
            const __m256 u = _mm256_loadu_ps(up + i);
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(avx2_silu_ps(g), u));
        }
    }
#endif
    for (; i < n; ++i) {
        const float g = gate[i];
        dst[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
}

TQ_VEC_ATTR static void TQ_FN(cpu_geglu_f32)(const float * gate, const float * up, float * dst, int n, CpuFastPool * pool)  {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCubic = 0.044715f;
    auto run_range = [&](int b0, int b1) TQ_VEC_ATTR {
        int i = b0;
#if TQ_VEC
        if (cpu_has_avx2_fma_f16c()) {
            const __m256 vc0 = _mm256_set1_ps(kSqrt2OverPi);
            const __m256 vc1 = _mm256_set1_ps(kCubic);
            const __m256 vhalf = _mm256_set1_ps(0.5f);
            const __m256 vone = _mm256_set1_ps(1.0f);
            for (; i + 8 <= b1; i += 8) {
                const __m256 g = _mm256_loadu_ps(gate + i);
                const __m256 u = _mm256_loadu_ps(up + i);
                const __m256 g2 = _mm256_mul_ps(g, g);
                const __m256 inner = _mm256_mul_ps(vc0, _mm256_fmadd_ps(vc1, _mm256_mul_ps(g2, g), g));
                const __m256 gelu = _mm256_mul_ps(_mm256_mul_ps(vhalf, g), _mm256_add_ps(vone, avx2_tanh_ps(inner)));
                _mm256_storeu_ps(dst + i, _mm256_mul_ps(gelu, u));
            }
        }
#endif
        for (; i < b1; ++i) {
            const float g = gate[i];
            const float inner = kSqrt2OverPi * (g + kCubic * g * g * g);
            dst[i] = 0.5f * g * (1.0f + std::tanh(inner)) * up[i];
        }
    };
    if (pool && n >= 16384) {
        const int grain = std::max(2048, ((n + pool->threads() - 1) / pool->threads() + 7) & ~7);
        pool->parallel_chunks(n, grain, run_range);
    } else {
        run_range(0, n);
    }
}

TQ_VEC_ATTR static void TQ_FN(cpu_rmsnorm_strided_f32)( const float * src, int in_stride, float * dst, int out_stride, const float * weight, int dim, int n_segs, float eps, float scale, bool l2_mode, CpuFastPool * pool )  {
    auto run_segs = [&](int s0, int s1) TQ_VEC_ATTR {
        for (int s = s0; s < s1; ++s) {
            const float * xi = src + static_cast<size_t>(s) * static_cast<size_t>(in_stride);
            float * xo = dst + static_cast<size_t>(s) * static_cast<size_t>(out_stride);
            float ss = 0.0f;
            int i = 0;
#if TQ_VEC
            if (cpu_has_avx2_fma_f16c()) {
                __m256 vss = _mm256_setzero_ps();
                for (; i + 8 <= dim; i += 8) {
                    const __m256 v = _mm256_loadu_ps(xi + i);
                    vss = _mm256_fmadd_ps(v, v, vss);
                }
                ss = avx2_hsum_ps(vss);
            }
#endif
            for (; i < dim; ++i) ss += xi[i] * xi[i];
            const float denom = l2_mode ? (ss + eps) : (ss / static_cast<float>(dim) + eps);
            const float inv = scale / std::sqrt(denom);

            int j = 0;
#if TQ_VEC
            if (cpu_has_avx2_fma_f16c()) {
                const __m256 vinv = _mm256_set1_ps(inv);
                if (weight) {
                    for (; j + 8 <= dim; j += 8) {
                        const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(xi + j), vinv);
                        _mm256_storeu_ps(xo + j, _mm256_mul_ps(v, _mm256_loadu_ps(weight + j)));
                    }
                } else {
                    for (; j + 8 <= dim; j += 8) {
                        _mm256_storeu_ps(xo + j, _mm256_mul_ps(_mm256_loadu_ps(xi + j), vinv));
                    }
                }
            }
#endif
            if (weight) {
                for (; j < dim; ++j) xo[j] = xi[j] * inv * weight[j];
            } else {
                for (; j < dim; ++j) xo[j] = xi[j] * inv;
            }
        }
    };
    if (pool && n_segs >= 16 && static_cast<size_t>(n_segs) * static_cast<size_t>(dim) >= 16384u) {
        const int grain = std::max(4, (n_segs + pool->threads() - 1) / pool->threads());
        pool->parallel_chunks(n_segs, grain, run_segs);
    } else {
        run_segs(0, n_segs);
    }
}

TQ_VEC_ATTR static void TQ_FN(cpu_post_norm_residual_add_f32)( float * x, const float * sub, const float * weight, int n_tokens, int dim, float eps, float residual_scale, CpuFastPool * pool )  {
    auto run_toks = [&](int t0, int t1) TQ_VEC_ATTR {
        for (int t = t0; t < t1; ++t) {
            float * xt = x + static_cast<size_t>(t) * static_cast<size_t>(dim);
            const float * st = sub + static_cast<size_t>(t) * static_cast<size_t>(dim);
            float ss = 0.0f;
            int i = 0;
#if TQ_VEC
            if (cpu_has_avx2_fma_f16c()) {
                __m256 vss = _mm256_setzero_ps();
                for (; i + 8 <= dim; i += 8) {
                    const __m256 v = _mm256_loadu_ps(st + i);
                    vss = _mm256_fmadd_ps(v, v, vss);
                }
                ss = avx2_hsum_ps(vss);
            }
#endif
            for (; i < dim; ++i) ss += st[i] * st[i];
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
            int j = 0;
#if TQ_VEC
            if (cpu_has_avx2_fma_f16c()) {
                const __m256 vinv = _mm256_set1_ps(inv);
                const __m256 vrsc = _mm256_set1_ps(residual_scale);
                if (weight) {
                    for (; j + 8 <= dim; j += 8) {
                        const __m256 vn = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(st + j), vinv), _mm256_loadu_ps(weight + j));
                        _mm256_storeu_ps(xt + j, _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(xt + j), vn), vrsc));
                    }
                } else {
                    for (; j + 8 <= dim; j += 8) {
                        const __m256 vn = _mm256_mul_ps(_mm256_loadu_ps(st + j), vinv);
                        _mm256_storeu_ps(xt + j, _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(xt + j), vn), vrsc));
                    }
                }
            }
#endif
            for (; j < dim; ++j) {
                xt[j] = (xt[j] + st[j] * inv * (weight ? weight[j] : 1.0f)) * residual_scale;
            }
        }
    };
    if (pool && n_tokens >= 16 && static_cast<size_t>(n_tokens) * static_cast<size_t>(dim) >= 16384u) {
        const int grain = std::max(4, (n_tokens + pool->threads() - 1) / pool->threads());
        pool->parallel_chunks(n_tokens, grain, run_toks);
    } else {
        run_toks(0, n_tokens);
    }
}

TQ_VEC_ATTR static void TQ_FN(cpu_f32_to_f16)(const float * src, uint16_t * dst, size_t n_elems)  {
    size_t i = 0;
#if TQ_VEC
    if (cpu_has_avx2_fma_f16c()) {
        for (; i + 8 <= n_elems; i += 8) {
            const __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), h);
        }
    }
#endif
    for (; i < n_elems; ++i) dst[i] = float_to_half(src[i]);
}

TQ_VEC_ATTR static void TQ_FN(cpu_f16_to_f32)(const uint16_t * src, float * dst, size_t n_elems)  {
    size_t i = 0;
#if TQ_VEC
    if (cpu_has_avx2_fma_f16c()) {
        for (; i + 8 <= n_elems; i += 8) {
            const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
            _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
        }
    }
#endif
    for (; i < n_elems; ++i) dst[i] = half_to_float(src[i]);
}

TQ_VEC_ATTR static void TQ_FN(cpu_bf16_to_f32)(const uint16_t * src, float * dst, size_t n_elems)  {
    size_t i = 0;
#if TQ_VEC
    if (cpu_has_avx2_fma_f16c()) {
        for (; i + 8 <= n_elems; i += 8) {
            const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
            const __m256 f = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
            _mm256_storeu_ps(dst + i, f);
        }
    }
#endif
    for (; i < n_elems; ++i) dst[i] = bf16_bits_to_f32(src[i]);
}

TQ_VEC_ATTR static void TQ_FN(cpu_attention_causal_f16kv)( const float * q, int q_token_stride, int q_head_stride, bool q_has_gate, const uint16_t * k_cache, const uint16_t * v_cache, float * out, int n_tokens, int n_head, int n_head_kv, int head_dim, const uint32_t * positions, int kv_cap, int sliding_window, float scale, CpuFastPool & pool )  {
    const size_t kv_stride = static_cast<size_t>(n_head_kv) * static_cast<size_t>(head_dim);
    const int total_tasks = n_tokens * n_head;

    pool.parallel_for(total_tasks, [&](int task) TQ_VEC_ATTR {
        const int t = task / n_head;
        const int h = task % n_head;
        const int kv_h = (h * n_head_kv) / n_head;
        const int q_pos = static_cast<int>(positions[t]);
        const int k_start = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;

        const float * qh = q + static_cast<size_t>(t) * static_cast<size_t>(q_token_stride) +
                           static_cast<size_t>(h) * static_cast<size_t>(q_head_stride);
        float * yh = out + (static_cast<size_t>(t) * static_cast<size_t>(n_head) + static_cast<size_t>(h)) *
                           static_cast<size_t>(head_dim);

        alignas(64) float acc[512];
        if (head_dim > 512) throw std::invalid_argument("cpu_attention_causal_f16kv: head_dim > 512");
        std::memset(acc, 0, static_cast<size_t>(head_dim) * sizeof(float));

        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        const size_t h_off = static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim);

        for (int kp = k_start; kp <= q_pos; ++kp) {
            const size_t slot = (kv_cap > 0) ? static_cast<size_t>(kp % kv_cap) : static_cast<size_t>(kp);
            const uint16_t * kc = k_cache + slot * kv_stride + h_off;
            const uint16_t * vc = v_cache + slot * kv_stride + h_off;

            float dot = 0.0f;
            int d = 0;
#if TQ_VEC
            if (cpu_has_avx2_fma_f16c()) {
                __m256 d0 = _mm256_setzero_ps();
                __m256 d1 = _mm256_setzero_ps();
                for (; d + 16 <= head_dim; d += 16) {
                    const __m256 k0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kc + d)));
                    const __m256 k1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kc + d + 8)));
                    d0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), k0, d0);
                    d1 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 8), k1, d1);
                }
                for (; d + 8 <= head_dim; d += 8) {
                    const __m256 k0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kc + d)));
                    d0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), k0, d0);
                }
                dot = avx2_hsum_ps(_mm256_add_ps(d0, d1));
            }
#endif
            for (; d < head_dim; ++d) dot += qh[d] * half_to_float(kc[d]);

            const float score = dot * scale;
            if (l > 0.0f && score <= m) {
                const float beta = std::exp(score - m);
                l += beta;
                int j = 0;
#if TQ_VEC
                if (cpu_has_avx2_fma_f16c()) {
                    const __m256 vbeta = _mm256_set1_ps(beta);
                    for (; j + 8 <= head_dim; j += 8) {
                        const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(vc + j)));
                        _mm256_store_ps(acc + j, _mm256_fmadd_ps(vbeta, vv, _mm256_load_ps(acc + j)));
                    }
                }
#endif
                for (; j < head_dim; ++j) acc[j] += beta * half_to_float(vc[j]);
            } else {
                const float m_new = std::max(m, score);
                const float alpha = (l > 0.0f) ? std::exp(m - m_new) : 0.0f;
                const float beta = std::exp(score - m_new);
                l = l * alpha + beta;
                m = m_new;

                int j = 0;
#if TQ_VEC
                if (cpu_has_avx2_fma_f16c()) {
                    const __m256 valpha = _mm256_set1_ps(alpha);
                    const __m256 vbeta = _mm256_set1_ps(beta);
                    for (; j + 8 <= head_dim; j += 8) {
                        const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(vc + j)));
                        const __m256 va = _mm256_mul_ps(_mm256_load_ps(acc + j), valpha);
                        _mm256_store_ps(acc + j, _mm256_fmadd_ps(vbeta, vv, va));
                    }
                }
#endif
                for (; j < head_dim; ++j) acc[j] = acc[j] * alpha + beta * half_to_float(vc[j]);
            }
        }

        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        if (q_has_gate) {
            const float * gh = qh + head_dim;
            for (int d = 0; d < head_dim; ++d) {
                const float sig = 1.0f / (1.0f + std::exp(-gh[d]));
                yh[d] = acc[d] * inv_l * sig;
            }
        } else {
            for (int d = 0; d < head_dim; ++d) yh[d] = acc[d] * inv_l;
        }
    });
}

TQ_VEC_ATTR static void TQ_FN(cpu_attention_bidirectional_packed_f32)( const float * q, const float * k, const float * v, float * out, const int * seq_offsets, int n_seqs, int n_head, int n_head_kv, int head_dim, int sliding_window, float scale, CpuFastPool & pool )  {
    if (n_seqs <= 0 || !seq_offsets) return;
    const int total_tokens = seq_offsets[n_seqs];
    if (total_tokens <= 0) return;

    const size_t q_stride = static_cast<size_t>(n_head) * static_cast<size_t>(head_dim);
    const size_t kv_stride = static_cast<size_t>(n_head_kv) * static_cast<size_t>(head_dim);
    const int total = total_tokens * n_head;

    pool.parallel_for(total, [&](int task) TQ_VEC_ATTR {
        const int t = task / n_head;
        const int h = task % n_head;
        const int kv_h = (h * n_head_kv) / n_head;

        // Locate sequence `b` containing packed token `t`.
        int b = 0;
        while (b + 1 < n_seqs && t >= seq_offsets[b + 1]) ++b;
        const int seq_start = seq_offsets[b];
        const int seq_end = seq_offsets[b + 1];

        const int k_lo = (sliding_window > 0) ? std::max(seq_start, t - sliding_window) : seq_start;
        const int k_hi = (sliding_window > 0) ? std::min(seq_end - 1, t + sliding_window) : (seq_end - 1);

        const float * qh = q + static_cast<size_t>(t) * q_stride + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
        float * yh = out + static_cast<size_t>(t) * q_stride + static_cast<size_t>(h) * static_cast<size_t>(head_dim);

        alignas(64) float acc[512];
        std::memset(acc, 0, static_cast<size_t>(head_dim) * sizeof(float));
        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;

        for (int kp = k_lo; kp <= k_hi; ++kp) {
            const float * kc = k + static_cast<size_t>(kp) * kv_stride + static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim);
            const float * vc = v + static_cast<size_t>(kp) * kv_stride + static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim);

            float dot = 0.0f;
            int d = 0;
#if TQ_VEC
            if (cpu_has_avx2_fma_f16c()) {
                __m256 d0 = _mm256_setzero_ps();
                __m256 d1 = _mm256_setzero_ps();
                for (; d + 16 <= head_dim; d += 16) {
                    d0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), _mm256_loadu_ps(kc + d), d0);
                    d1 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 8), _mm256_loadu_ps(kc + d + 8), d1);
                }
                for (; d + 8 <= head_dim; d += 8) {
                    d0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), _mm256_loadu_ps(kc + d), d0);
                }
                dot = avx2_hsum_ps(_mm256_add_ps(d0, d1));
            }
#endif
            for (; d < head_dim; ++d) dot += qh[d] * kc[d];

            const float score = dot * scale;
            const float m_new = std::max(m, score);
            const float alpha = (l > 0.0f) ? std::exp(m - m_new) : 0.0f;
            const float beta = std::exp(score - m_new);
            l = l * alpha + beta;
            m = m_new;

            int j = 0;
#if TQ_VEC
            if (cpu_has_avx2_fma_f16c()) {
                const __m256 va = _mm256_set1_ps(alpha);
                const __m256 vb = _mm256_set1_ps(beta);
                for (; j + 8 <= head_dim; j += 8) {
                    const __m256 prev = _mm256_mul_ps(_mm256_load_ps(acc + j), va);
                    _mm256_store_ps(acc + j, _mm256_fmadd_ps(vb, _mm256_loadu_ps(vc + j), prev));
                }
            }
#endif
            for (; j < head_dim; ++j) acc[j] = acc[j] * alpha + beta * vc[j];
        }

        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int d = 0; d < head_dim; ++d) yh[d] = acc[d] * inv_l;
    });
}

TQ_VEC_ATTR static void TQ_FN(cpu_gdn_delta_out_batch_f32)( float * qkv_conv, const float * z_gate, const float * alpha_in, const float * beta_in, const float * ssm_a, const float * dt_bias, const float * ssm_norm_w, float * state, float * out, int n_tokens, int kh, int vh, int dk, int dv, float norm_eps, CpuFastPool & pool, float * save_state_steps, const GdnSnapPoint * snaps, int n_snaps )  {
    const int width = 2 * kh * dk + vh * dv;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(dk));

    // L2 normalize Q (scaled by 1/sqrt(dk)) and K (scale 1.0) per key-head across all n_tokens.
    if (n_tokens >= 8) {
        const int gr = std::max(2, (n_tokens + pool.threads() - 1) / pool.threads());
        pool.parallel_chunks(n_tokens, gr, [&](int t0, int t1) TQ_VEC_ATTR {
            for (int t = t0; t < t1; ++t) {
                float * ft = qkv_conv + static_cast<size_t>(t) * static_cast<size_t>(width);
                cpu_rmsnorm_strided_f32(ft, dk, ft, dk, nullptr, dk, kh, 1e-6f, q_scale, true);
                cpu_rmsnorm_strided_f32(ft + kh * dk, dk, ft + kh * dk, dk, nullptr, dk, kh, 1e-6f, 1.0f, true);
            }
        });
    } else {
        for (int t = 0; t < n_tokens; ++t) {
            float * ft = qkv_conv + static_cast<size_t>(t) * static_cast<size_t>(width);
            cpu_rmsnorm_strided_f32(ft, dk, ft, dk, nullptr, dk, kh, 1e-6f, q_scale, true);
            cpu_rmsnorm_strided_f32(ft + kh * dk, dk, ft + kh * dk, dk, nullptr, dk, kh, 1e-6f, 1.0f, true);
        }
    }

    const size_t head_state_elems = static_cast<size_t>(dv) * static_cast<size_t>(dk);
    const size_t full_state_elems = static_cast<size_t>(vh) * head_state_elems;

#if TQ_VEC
    if (dk == 128 && (dv % 16) == 0 && cpu_has_avx2_fma_f16c()) {
        std::vector<float> decay_all(static_cast<size_t>(n_tokens) * static_cast<size_t>(vh));
        std::vector<float> beta_all(static_cast<size_t>(n_tokens) * static_cast<size_t>(vh));
        auto compute_gates = [&](int t0, int t1) TQ_VEC_ATTR {
            for (int t = t0; t < t1; ++t) {
                for (int h = 0; h < vh; ++h) {
                    const int idx = t * vh + h;
                    const float dt = alpha_in[idx] + dt_bias[h];
                    const float softplus = std::max(dt, 0.0f) + std::log1pf(std::exp(-std::fabs(dt)));
                    decay_all[static_cast<size_t>(idx)] = std::exp(softplus * ssm_a[h]);
                    beta_all[static_cast<size_t>(idx)] = 1.0f / (1.0f + std::exp(-beta_in[idx]));
                }
            }
        };
        if (n_tokens >= 8) {
            const int gr = std::max(2, (n_tokens + pool.threads() - 1) / pool.threads());
            pool.parallel_chunks(n_tokens, gr, compute_gates);
        } else {
            compute_gates(0, n_tokens);
        }

        constexpr int kRowTile = 16;
        const int tiles_per_head = dv / kRowTile;
        const int total_tiles = vh * tiles_per_head;
        pool.parallel_for(total_tiles, [&](int tidx) TQ_VEC_ATTR {
            const int h = tidx / tiles_per_head;
            const int r_base = (tidx % tiles_per_head) * kRowTile;
            const int key_h = h % kh;
            float * S = state + static_cast<size_t>(h) * head_state_elems;

            for (int r = r_base; r < r_base + kRowTile; r += 2) {
                float * sr0 = S + static_cast<size_t>(r) * 128u;
                float * sr1 = sr0 + 128u;
                for (int t = 0; t < n_tokens; ++t) {
                    const float * ft = qkv_conv + static_cast<size_t>(t) * static_cast<size_t>(width);
                    const float * q = ft + key_h * 128;
                    const float * k = ft + (kh + key_h) * 128;
                    const float * v = ft + 2 * kh * 128 + h * dv;

                    const float decay = decay_all[static_cast<size_t>(t * vh + h)];
                    const float beta = beta_all[static_cast<size_t>(t * vh + h)];
                    const __m256 vdec = _mm256_set1_ps(decay);

                    __m256 kd00 = _mm256_setzero_ps(), kd01 = _mm256_setzero_ps();
                    __m256 kd10 = _mm256_setzero_ps(), kd11 = _mm256_setzero_ps();
                    for (int c = 0; c < 128; c += 16) {
                        const __m256 k0 = _mm256_loadu_ps(k + c);
                        const __m256 k1 = _mm256_loadu_ps(k + c + 8);
                        kd00 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(sr0 + c), vdec), k0, kd00);
                        kd01 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(sr0 + c + 8), vdec), k1, kd01);
                        kd10 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(sr1 + c), vdec), k0, kd10);
                        kd11 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(sr1 + c + 8), vdec), k1, kd11);
                    }
                    const float kdot0 = avx2_hsum_ps(_mm256_add_ps(kd00, kd01));
                    const float kdot1 = avx2_hsum_ps(_mm256_add_ps(kd10, kd11));
                    const __m256 vdel0 = _mm256_set1_ps((v[r] - kdot0) * beta);
                    const __m256 vdel1 = _mm256_set1_ps((v[r + 1] - kdot1) * beta);

                    __m256 od00 = _mm256_setzero_ps(), od01 = _mm256_setzero_ps();
                    __m256 od10 = _mm256_setzero_ps(), od11 = _mm256_setzero_ps();
                    for (int c = 0; c < 128; c += 16) {
                        const __m256 k0 = _mm256_loadu_ps(k + c);
                        const __m256 k1 = _mm256_loadu_ps(k + c + 8);
                        const __m256 q0 = _mm256_loadu_ps(q + c);
                        const __m256 q1 = _mm256_loadu_ps(q + c + 8);
                        const __m256 s00 = _mm256_fmadd_ps(vdel0, k0, _mm256_mul_ps(_mm256_loadu_ps(sr0 + c), vdec));
                        const __m256 s01 = _mm256_fmadd_ps(vdel0, k1, _mm256_mul_ps(_mm256_loadu_ps(sr0 + c + 8), vdec));
                        _mm256_storeu_ps(sr0 + c, s00);
                        _mm256_storeu_ps(sr0 + c + 8, s01);
                        od00 = _mm256_fmadd_ps(s00, q0, od00);
                        od01 = _mm256_fmadd_ps(s01, q1, od01);

                        const __m256 s10 = _mm256_fmadd_ps(vdel1, k0, _mm256_mul_ps(_mm256_loadu_ps(sr1 + c), vdec));
                        const __m256 s11 = _mm256_fmadd_ps(vdel1, k1, _mm256_mul_ps(_mm256_loadu_ps(sr1 + c + 8), vdec));
                        _mm256_storeu_ps(sr1 + c, s10);
                        _mm256_storeu_ps(sr1 + c + 8, s11);
                        od10 = _mm256_fmadd_ps(s10, q0, od10);
                        od11 = _mm256_fmadd_ps(s11, q1, od11);
                    }
                    float * out_th = out + static_cast<size_t>(t * vh + h) * static_cast<size_t>(dv);
                    out_th[r] = avx2_hsum_ps(_mm256_add_ps(od00, od01));
                    out_th[r + 1] = avx2_hsum_ps(_mm256_add_ps(od10, od11));

                    if (save_state_steps && t + 1 < n_tokens) {
                        float * dst_row = save_state_steps + static_cast<size_t>(t) * full_state_elems +
                                          static_cast<size_t>(h) * head_state_elems + static_cast<size_t>(r) * 128u;
                        std::memcpy(dst_row, sr0, 256u * sizeof(float));
                    }
                    for (int si = 0; si < n_snaps; ++si) {
                        if (t == snaps[si].t && snaps[si].state) {
                            float * dst_row = snaps[si].state + static_cast<size_t>(h) * head_state_elems +
                                              static_cast<size_t>(r) * 128u;
                            std::memcpy(dst_row, sr0, 256u * sizeof(float));
                        }
                    }
                }
            }
        });

        auto norm_gate = [&](int b0, int b1) TQ_VEC_ATTR {
            for (int th = b0; th < b1; ++th) {
                float * oh = out + static_cast<size_t>(th) * static_cast<size_t>(dv);
                const float * zh = z_gate + static_cast<size_t>(th) * static_cast<size_t>(dv);
                __m256 ss0 = _mm256_setzero_ps();
                __m256 ss1 = _mm256_setzero_ps();
                for (int r = 0; r < dv; r += 16) {
                    const __m256 o0 = _mm256_loadu_ps(oh + r);
                    const __m256 o1 = _mm256_loadu_ps(oh + r + 8);
                    ss0 = _mm256_fmadd_ps(o0, o0, ss0);
                    ss1 = _mm256_fmadd_ps(o1, o1, ss1);
                }
                const float ss_norm = avx2_hsum_ps(_mm256_add_ps(ss0, ss1));
                const __m256 vinv = _mm256_set1_ps(1.0f / std::sqrt(ss_norm / static_cast<float>(dv) + norm_eps));
                for (int r = 0; r < dv; r += 8) {
                    const __m256 vo = _mm256_mul_ps(_mm256_loadu_ps(oh + r), vinv);
                    const __m256 vw = _mm256_loadu_ps(ssm_norm_w + r);
                    const __m256 vz = avx2_silu_ps(_mm256_loadu_ps(zh + r));
                    _mm256_storeu_ps(oh + r, _mm256_mul_ps(_mm256_mul_ps(vo, vw), vz));
                }
            }
        };
        const int total_th = n_tokens * vh;
        if (total_th >= 8) {
            const int gr = std::max(1, total_th / (pool.threads() * 2));
            pool.parallel_chunks(total_th, gr, norm_gate);
        } else {
            norm_gate(0, total_th);
        }
        return;
    }
#endif

    // Parallelize across value heads: each value head owns an independent [dv, dk] (64 KB) state matrix!
    pool.parallel_for(vh, [&](int h) TQ_VEC_ATTR {
        float * S = state + static_cast<size_t>(h) * head_state_elems;
        const int key_h = h % kh;

        for (int t = 0; t < n_tokens; ++t) {
            const float * ft = qkv_conv + static_cast<size_t>(t) * static_cast<size_t>(width);
            const float * q = ft + key_h * dk;
            const float * k = ft + (kh + key_h) * dk;
            const float * v = ft + 2 * kh * dk + h * dv;

            const float dt = alpha_in[t * vh + h] + dt_bias[h];
            const float softplus = std::max(dt, 0.0f) + std::log1pf(std::exp(-std::fabs(dt)));
            const float decay = std::exp(softplus * ssm_a[h]);
            const float beta = 1.0f / (1.0f + std::exp(-beta_in[t * vh + h]));

            float * oh = out + static_cast<size_t>(t * vh + h) * static_cast<size_t>(dv);
            float ss_norm = 0.0f;

            for (int r = 0; r < dv; ++r) {
                float * sr = S + static_cast<size_t>(r) * static_cast<size_t>(dk);
                float kdot = 0.0f;
                int c = 0;
#if TQ_VEC
                if (cpu_has_avx2_fma_f16c()) {
                    const __m256 vdec = _mm256_set1_ps(decay);
                    __m256 kd0 = _mm256_setzero_ps();
                    __m256 kd1 = _mm256_setzero_ps();
                    for (; c + 16 <= dk; c += 16) {
                        const __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(sr + c), vdec);
                        const __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(sr + c + 8), vdec);
                        _mm256_storeu_ps(sr + c, s0);
                        _mm256_storeu_ps(sr + c + 8, s1);
                        kd0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(k + c), kd0);
                        kd1 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(k + c + 8), kd1);
                    }
                    kdot = avx2_hsum_ps(_mm256_add_ps(kd0, kd1));
                }
#endif
                for (; c < dk; ++c) {
                    sr[c] *= decay;
                    kdot += sr[c] * k[c];
                }

                const float delta = (v[r] - kdot) * beta;
                float out_r = 0.0f;
                int c2 = 0;
#if TQ_VEC
                if (cpu_has_avx2_fma_f16c()) {
                    const __m256 vdel = _mm256_set1_ps(delta);
                    __m256 od0 = _mm256_setzero_ps();
                    __m256 od1 = _mm256_setzero_ps();
                    for (; c2 + 16 <= dk; c2 += 16) {
                        const __m256 s0 = _mm256_fmadd_ps(vdel, _mm256_loadu_ps(k + c2), _mm256_loadu_ps(sr + c2));
                        const __m256 s1 = _mm256_fmadd_ps(vdel, _mm256_loadu_ps(k + c2 + 8), _mm256_loadu_ps(sr + c2 + 8));
                        _mm256_storeu_ps(sr + c2, s0);
                        _mm256_storeu_ps(sr + c2 + 8, s1);
                        od0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(q + c2), od0);
                        od1 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(q + c2 + 8), od1);
                    }
                    out_r = avx2_hsum_ps(_mm256_add_ps(od0, od1));
                }
#endif
                for (; c2 < dk; ++c2) {
                    sr[c2] += delta * k[c2];
                    out_r += sr[c2] * q[c2];
                }
                oh[r] = out_r;
                ss_norm += out_r * out_r;
            }

            // Fused gdn_out: oh = rmsnorm(oh) * ssm_norm_w * silu(z_gate)
            const float inv = 1.0f / std::sqrt(ss_norm / static_cast<float>(dv) + norm_eps);
            const float * zh = z_gate + static_cast<size_t>(t * vh + h) * static_cast<size_t>(dv);
            int r = 0;
#if TQ_VEC
            if (cpu_has_avx2_fma_f16c()) {
                const __m256 vinv = _mm256_set1_ps(inv);
                for (; r + 8 <= dv; r += 8) {
                    const __m256 vo = _mm256_mul_ps(_mm256_loadu_ps(oh + r), vinv);
                    const __m256 vw = _mm256_loadu_ps(ssm_norm_w + r);
                    const __m256 vz = avx2_silu_ps(_mm256_loadu_ps(zh + r));
                    _mm256_storeu_ps(oh + r, _mm256_mul_ps(_mm256_mul_ps(vo, vw), vz));
                }
            }
#endif
            for (; r < dv; ++r) {
                const float zv = zh[r];
                const float silu_z = zv / (1.0f + std::exp(-zv));
                oh[r] = oh[r] * inv * ssm_norm_w[r] * silu_z;
            }

            if (save_state_steps && t + 1 < n_tokens) {
                float * dst_step = save_state_steps + static_cast<size_t>(t) * full_state_elems +
                                   static_cast<size_t>(h) * head_state_elems;
                std::memcpy(dst_step, S, head_state_elems * sizeof(float));
            }
            for (int si = 0; si < n_snaps; ++si) {
                if (t == snaps[si].t && snaps[si].state) {
                    std::memcpy(snaps[si].state + static_cast<size_t>(h) * head_state_elems,
                                S, head_state_elems * sizeof(float));
                }
            }
        }
    });
}
