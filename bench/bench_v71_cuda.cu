// Standalone SM 12.1 CUDA Accuracy & Latency Microbenchmark for Flat Inference v7.1 on Inkling-2-Mini
// Measures 8-global-visit decode latency (n = 16k..1M) across bf16, planes, full_q4, q43
// + exact accuracy (RelL2, duplicate check, R_star match) vs exact dense BF16 attention.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <set>

// Include kernel source directly for zero-overhead standalone testing
#include "../cuda/tensorfold_inkling2_v71.cu"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA err %d (%s) at %d\n", (int)e, cudaGetErrorString(e), __LINE__); exit(1); } } while(0)

static uint16_t h_f_to_bf(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<uint16_t*>(&b);
}
static float h_bf_to_f(uint16_t u) {
    __nv_bfloat16 b;
    *reinterpret_cast<uint16_t*>(&b) = u;
    return __bfloat162float(b);
}

// Simple deterministic xorshift64* PRNG for synthetic Inkling-2 low-rank+needle KV
struct Rng {
    uint64_t s = 0x123456789abcdef1ULL;
    uint64_t next() {
        uint64_t x = s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; s = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    float uniform() { return (next() >> 40) * (1.0f / 16777216.0f); }
    float normal() {
        float u1 = fmaxf(1e-7f, uniform()), u2 = uniform();
        return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
    }
};

// CPU exact dense attention for 1 row (24 q_heads, 8 kv_heads, D=128)
static void cpu_exact_attention(const std::vector<uint16_t>& q_bf,
                                const std::vector<uint16_t>& k_bf,
                                const std::vector<uint16_t>& v_bf,
                                const std::vector<uint16_t>& sink_bf,
                                const std::vector<uint16_t>& gate_bf,
                                int n, int H_q, int H_kv,
                                std::vector<float>& out_f) {
    const int D = 128;
    const int G = H_q / H_kv;
    out_f.assign(H_q * D, 0.0f);
    for (int qh = 0; qh < H_q; ++qh) {
        int kvh = qh / G;
        std::vector<double> q(D);
        for (int d = 0; d < D; ++d) q[d] = h_bf_to_f(q_bf[qh * D + d]) * (1.0 / sqrt(128.0));
        double max_s = h_bf_to_f(sink_bf[qh]);
        std::vector<double> sc(n);
        for (int t = 0; t < n; ++t) {
            double dot = 0.0;
            size_t off = (static_cast<size_t>(kvh) * n + t) * D;
            for (int d = 0; d < D; ++d) dot += q[d] * h_bf_to_f(k_bf[off + d]);
            sc[t] = dot;
            if (dot > max_s) max_s = dot;
        }
        double denom = exp(h_bf_to_f(sink_bf[qh]) - max_s);
        std::vector<double> acc(D, 0.0);
        for (int t = 0; t < n; ++t) {
            double w = exp(sc[t] - max_s);
            denom += w;
            size_t off = (static_cast<size_t>(kvh) * n + t) * D;
            for (int d = 0; d < D; ++d) acc[d] += w * h_bf_to_f(v_bf[off + d]);
        }
        for (int d = 0; d < D; ++d) {
            double y = acc[d] / denom;
            double gv = h_bf_to_f(gate_bf[qh * D + d]);
            out_f[qh * D + d] = static_cast<float>(y / (1.0 + exp(-gv)));
        }
    }
}

static void run_case(int n, int mode, const char* mode_name, int beta_mille, bool check_acc, FILE* jf, bool first) {
    using namespace ink2_v71;
    const int H_q = 24, H_kv = 8, D = 128, R = 16;
    const int M = std::min(1024, 1 << ((int)ceil(0.5 * log2((double)n))));
    const int hot_min = 1024 + std::max(M, 512);
    const int L = std::max(1, (n - hot_min) / M);
    const int A = M * L;
    const int cap = A;
    const int max_R = std::min(A, 65536);

    // Build orthonormal rank-16 basis + synthetic realistic KV + strong needle
    Rng rng;
    std::vector<float> U(H_kv * R * D, 0.0f);
    for (int h = 0; h < H_kv; ++h) {
        // Simple orthonormal block basis for fast standalone test
        for (int r = 0; r < R; ++r) {
            for (int d = 0; d < D; ++d) {
                U[(h * R + r) * D + d] = (d == r * 8 + (h % 8)) ? 1.0f : 0.0f;
            }
        }
    }

    // Allocate device buffers (for large n, populate K/V on GPU or host if check_acc)
    const bool use_compact_kv = (n > 262144 && !check_acc);
    const int ring = use_compact_kv ? 4096 : n;

    uint16_t *d_q, *d_kc, *d_vc, *d_tab, *d_sink, *d_gate, *d_out;
    int32_t *d_rpos, *d_perm = nullptr;
    float *d_mu, *d_vbar, *d_Uo, *d_B, *d_inv_sc;
    int8_t *d_codes_ord, *d_page_alpha;
    uint8_t *d_page_sigma;
    uint32_t *d_kq0 = nullptr, *d_kq1 = nullptr, *d_vq0 = nullptr, *d_vq1 = nullptr;
    uint16_t *d_kv_scales = nullptr;
    V71Meta *d_meta;
    V71QPrep *d_qprep;
    V71RowState *d_states;
    float *d_psi_open, *d_sel_delta, *d_part_o;
    uint8_t *d_bin_open, *d_sel_eps;
    int32_t *d_sel_pos;
    float2 *d_part_ml;

    CK(cudaMalloc(&d_q, H_q * D * 2));
    CK(cudaMalloc(&d_kc, (size_t)H_kv * ring * D * 2));
    CK(cudaMalloc(&d_vc, (size_t)H_kv * ring * D * 2));
    CK(cudaMalloc(&d_tab, H_q * kExtent * 2));
    CK(cudaMalloc(&d_sink, H_q * 2));
    CK(cudaMalloc(&d_gate, H_q * D * 2));
    CK(cudaMalloc(&d_out, H_q * D * 2));
    CK(cudaMalloc(&d_rpos, sizeof(int32_t)));
    CK(cudaMalloc(&d_mu, H_kv * D * 4));
    CK(cudaMalloc(&d_vbar, H_kv * D * 4));
    CK(cudaMalloc(&d_Uo, H_kv * R * D * 4));
    CK(cudaMalloc(&d_B, H_kv * R * D * 4));
    CK(cudaMalloc(&d_inv_sc, H_kv * R * 4));
    CK(cudaMalloc(&d_codes_ord, (size_t)H_kv * cap * R));
    CK(cudaMalloc(&d_page_alpha, (size_t)H_kv * kMaxPages * R));
    CK(cudaMalloc(&d_page_sigma, (size_t)H_kv * kMaxPages * R));
    if (mode == kModeBF16) {
        CK(cudaMalloc(&d_perm, (size_t)H_kv * cap * 4));
    } else {
        CK(cudaMalloc(&d_kq0, (size_t)H_kv * cap * 64));
        CK(cudaMalloc(&d_vq0, (size_t)H_kv * cap * ((mode == kModeQ43) ? 48 : 64)));
        CK(cudaMalloc(&d_kv_scales, (size_t)H_kv * cap * 16));
        if (mode == kModePlanes) {
            CK(cudaMalloc(&d_kq1, (size_t)H_kv * cap * 64));
            CK(cudaMalloc(&d_vq1, (size_t)H_kv * cap * 64));
        }
    }
    CK(cudaMalloc(&d_meta, sizeof(V71Meta)));
    CK(cudaMalloc(&d_qprep, H_kv * sizeof(V71QPrep)));
    CK(cudaMalloc(&d_states, H_kv * sizeof(V71RowState)));
    CK(cudaMalloc(&d_psi_open, (size_t)H_kv * A * 4));
    CK(cudaMalloc(&d_bin_open, (size_t)H_kv * A));
    CK(cudaMalloc(&d_sel_pos, (size_t)H_kv * max_R * 4));
    CK(cudaMalloc(&d_sel_delta, (size_t)H_kv * max_R * 4));
    CK(cudaMalloc(&d_sel_eps, (size_t)H_kv * max_R));
    CK(cudaMalloc(&d_part_o, (size_t)H_q * kTotalSlots * D * 4));
    CK(cudaMalloc(&d_part_ml, (size_t)H_q * kTotalSlots * sizeof(float2)));

    CK(cudaMemset(d_tab, 0, H_q * kExtent * 2));
    CK(cudaMemset(d_mu, 0, H_kv * D * 4));
    CK(cudaMemset(d_vbar, 0, H_kv * D * 4));

    std::vector<uint16_t> h_q(H_q * D), h_sink(H_q), h_gate(H_q * D);
    std::vector<uint16_t> h_k, h_v;
    for (int i = 0; i < H_q * D; ++i) { h_q[i] = h_f_to_bf(rng.normal() * 0.4f); h_gate[i] = h_f_to_bf(1.5f); }
    for (int i = 0; i < H_q; ++i) h_sink[i] = h_f_to_bf(-2.0f);
    // Strong needle query on head g=0 of every kv_head along dim (h%8)
    for (int h = 0; h < H_kv; ++h) {
        int qh = h * 3;
        h_q[qh * D + (h % 8)] = h_f_to_bf(8.0f);
    }
    CK(cudaMemcpy(d_q, h_q.data(), H_q * D * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sink, h_sink.data(), H_q * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gate, h_gate.data(), H_q * D * 2, cudaMemcpyHostToDevice));

    // Populate KV
    h_k.resize((size_t)H_kv * ring * D);
    h_v.resize((size_t)H_kv * ring * D);
    for (int h = 0; h < H_kv; ++h) {
        for (int t = 0; t < ring; ++t) {
            size_t off = ((size_t)h * ring + t) * D;
            for (int d = 0; d < D; ++d) {
                float kv = ((d % 8) == (h % 8)) ? (rng.normal() * 0.9f) : (rng.normal() * 0.12f);
                h_k[off + d] = h_f_to_bf(kv);
                h_v[off + d] = h_f_to_bf(rng.normal() * 0.4f);
            }
            if (t == 777 % ring) {
                h_k[off + (h % 8)] = h_f_to_bf(9.5f);
                for (int d = 0; d < D; ++d) h_v[off + d] = h_f_to_bf((d == 0) ? 4.0f : ((d == 1) ? -3.0f : 0.2f * rng.normal()));
            }
        }
    }
    CK(cudaMemcpy(d_kc, h_k.data(), (size_t)H_kv * ring * D * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vc, h_v.data(), (size_t)H_kv * ring * D * 2, cudaMemcpyHostToDevice));

    std::vector<float> inv_sc(H_kv * R, 127.0f / 10.0f);
    std::vector<float> B_scaled(H_kv * R * D);
    for (size_t i = 0; i < U.size(); ++i) B_scaled[i] = U[i] * (10.0f / 127.0f);
    CK(cudaMemcpy(d_Uo, U.data(), U.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_B, B_scaled.data(), B_scaled.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_inv_sc, inv_sc.data(), inv_sc.size() * 4, cudaMemcpyHostToDevice));

    int32_t pos0 = n - 1;
    CK(cudaMemcpy(d_rpos, &pos0, 4, cudaMemcpyHostToDevice));

    V71Meta h_meta = {A, M, L, A, n, mode, beta_mille, 1000, 0, 0, 0, 0};
    CK(cudaMemcpy(d_meta, &h_meta, sizeof(V71Meta), cudaMemcpyHostToDevice));

    // Build index (project codes + encode H32 bit-planes + page stats)
    dim3 g_proj((A + 127) / 128, H_kv);
    tf_ink2_v71_project_codes<<<g_proj, 128>>>(d_kc, d_mu, d_Uo, d_inv_sc, d_codes_ord, d_perm, ring, cap, 0, 0, A);
    dim3 g_enc(M, H_kv);
    tf_ink2_v71_encode_pages<<<g_enc, 128>>>(d_kc, d_vc, d_mu, d_vbar, d_B, d_perm, d_codes_ord, d_codes_ord,
                                             d_kq0, d_kq1, d_vq0, d_vq1, d_kv_scales, d_page_alpha, d_page_sigma,
                                             ring, cap, 0, L, mode, 0);
    CK(cudaDeviceSynchronize());

    auto launch_decode = [&]() {
        tf_ink2_v71_hot_window<<<dim3(H_q, kHotSplits), 128>>>(d_q, d_kc, d_vc, d_tab, d_rpos, d_meta, d_part_o, d_part_ml, H_q, H_kv, ring);
        tf_ink2_v71_open_pages<<<H_kv, 256>>>(d_q, d_mu, d_B, d_page_alpha, d_page_sigma, d_part_ml, d_rpos, d_meta, d_qprep, d_states, H_q, H_kv);
        tf_ink2_v71_score_opened<<<dim3(kScoreBlocks, H_kv), 128>>>(d_codes_ord, d_qprep, d_states, d_meta, d_psi_open, H_kv, cap, A);
        tf_ink2_v71_quantize_hist<<<dim3(kScoreBlocks, H_kv), 128>>>(d_psi_open, d_bin_open, d_states, d_meta, A);
        tf_ink2_v71_waterfill_pps_plan<<<H_kv, 256>>>(d_states, d_rpos, d_meta, d_sel_pos, d_sel_delta, d_sel_eps, H_kv, max_R);
        tf_ink2_v71_pps_gather_opened<<<dim3(kScoreBlocks, H_kv), 128>>>(d_bin_open, d_states, d_meta, d_sel_pos, d_sel_delta, d_sel_eps, A, max_R);
        tf_ink2_v71_cold_h32_multi<<<dim3(H_kv, kColdSplits), 128>>>(d_q, d_kc, d_vc, d_perm, d_vbar, d_codes_ord, d_kq0, d_kq1, d_vq0, d_vq1, d_kv_scales,
                                                                     d_qprep, d_states, d_meta, d_sel_pos, d_sel_delta, d_sel_eps,
                                                                     d_part_o, d_part_ml, H_q, H_kv, ring, cap, max_R);
        tf_ink2_v71_merge<<<H_q, 128>>>(d_part_o, d_part_ml, d_sink, d_gate, d_out);
    };

    // Warmup
    for (int i = 0; i < 5; ++i) launch_decode();
    CK(cudaDeviceSynchronize());

    // Inspect state (o, R_star, n_emitted, duplicates!)
    std::vector<V71RowState> h_st(H_kv);
    CK(cudaMemcpy(h_st.data(), d_states, H_kv * sizeof(V71RowState), cudaMemcpyDeviceToHost));
    std::vector<int32_t> h_sel(max_R);
    CK(cudaMemcpy(h_sel.data(), d_sel_pos, max_R * 4, cudaMemcpyDeviceToHost));
    int n_emit0 = std::min(max_R, h_st[0].n_emitted);
    std::set<int32_t> uniq(h_sel.begin(), h_sel.begin() + n_emit0);
    int dup_cnt = n_emit0 - (int)uniq.size();

    // Accuracy check against CPU exact attention
    double rel_l2_needle = -1.0, rel_l2_all = -1.0;
    if (check_acc) {
        std::vector<uint16_t> h_out_bf(H_q * D);
        CK(cudaMemcpy(h_out_bf.data(), d_out, H_q * D * 2, cudaMemcpyDeviceToHost));
        std::vector<float> y_exact;
        cpu_exact_attention(h_q, h_k, h_v, h_sink, h_gate, n, H_q, H_kv, y_exact);
        double sum_all = 0.0, sum_needle = 0.0;
        for (int qh = 0; qh < H_q; ++qh) {
            double num = 0.0, den = 0.0;
            for (int d = 0; d < D; ++d) {
                double diff = h_bf_to_f(h_out_bf[qh * D + d]) - y_exact[qh * D + d];
                num += diff * diff;
                den += y_exact[qh * D + d] * y_exact[qh * D + d];
            }
            double r2 = sqrt(num / (den + 1e-12));
            sum_all += r2;
            if (qh % 3 == 0) sum_needle += r2;
        }
        rel_l2_all = sum_all / H_q;
        rel_l2_needle = sum_needle / H_kv;
    }

    // Timing over 30 iterations (x8 visits)
    const int iters = 30;
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) launch_decode();
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms_total = 0.0f;
    CK(cudaEventElapsedTime(&ms_total, e0, e1));
    float ms_8visit = (ms_total / iters) * 8.0f;
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));

    printf("n=%7d mode=%-7s beta=%.2f M=%4d L=%4d o=%3d R*=%5d emit=%5d dup=%d | 8-visit=%6.3f ms",
           n, mode_name, beta_mille * 1e-3, M, L, h_st[0].o, h_st[0].R_star, n_emit0, dup_cnt, ms_8visit);
    if (check_acc) printf(" | relL2_needle=%.4f relL2_all=%.4f", rel_l2_needle, rel_l2_all);
    printf("\n");

    fprintf(jf, "%s    {\"n\": %d, \"mode\": \"%s\", \"beta\": %.2f, \"M\": %d, \"L\": %d, \"o\": %d, \"R_star\": %d, \"n_emitted\": %d, \"duplicates\": %d, \"total_8visit_ms\": %.4f, \"rel_l2_needle\": %.5f, \"rel_l2_all\": %.5f}\n",
            first ? "" : ",", n, mode_name, beta_mille * 1e-3, M, L, h_st[0].o, h_st[0].R_star, n_emit0, dup_cnt, ms_8visit, rel_l2_needle, rel_l2_all);

    cudaFree(d_q); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_tab); cudaFree(d_sink); cudaFree(d_gate); cudaFree(d_out);
    cudaFree(d_rpos); cudaFree(d_mu); cudaFree(d_vbar); cudaFree(d_Uo); cudaFree(d_B); cudaFree(d_inv_sc);
    cudaFree(d_codes_ord); cudaFree(d_page_alpha); cudaFree(d_page_sigma);
    if (d_perm) cudaFree(d_perm);
    if (d_kq0) cudaFree(d_kq0); if (d_kq1) cudaFree(d_kq1);
    if (d_vq0) cudaFree(d_vq0); if (d_vq1) cudaFree(d_vq1);
    if (d_kv_scales) cudaFree(d_kv_scales);
    cudaFree(d_meta); cudaFree(d_qprep); cudaFree(d_states);
    cudaFree(d_psi_open); cudaFree(d_bin_open);
    cudaFree(d_sel_pos); cudaFree(d_sel_delta); cudaFree(d_sel_eps);
    cudaFree(d_part_o); cudaFree(d_part_ml);
}

int main() {
    FILE* jf = fopen("results/cuda_microbench_inkling2_v71.json", "w");
    fprintf(jf, "{\n  \"device\": \"NVIDIA GB10 SM 12.1\",\n  \"runs\": [\n");
    bool first = true;
    const int modes[] = {ink2_v71::kModeBF16, ink2_v71::kModePlanes, ink2_v71::kModeFullQ4, ink2_v71::kModeQ43};
    const char* names[] = {"bf16", "planes", "full_q4", "q43"};

    // Accuracy + latency at 16k across all 4 modes
    for (int mi = 0; mi < 4; ++mi) {
        run_case(16384, modes[mi], names[mi], 100, true, jf, first);
        first = false;
    }
    // Scaling sweep 32k -> 1M for planes, full_q4, q43 (and bf16 up to 200k)
    const int ns[] = {32768, 65536, 131072, 200000, 524288, 1048576};
    for (int n : ns) {
        for (int mi = 1; mi < 4; ++mi) {
            run_case(n, modes[mi], names[mi], 100, false, jf, first);
            first = false;
        }
    }
    fprintf(jf, "  ]\n}\n");
    fclose(jf);
    return 0;
}
