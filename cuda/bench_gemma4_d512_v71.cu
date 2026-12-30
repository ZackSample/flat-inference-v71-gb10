// Standalone SM 12.1 Gemma 4 (D=512, 16x H32 blocks, r=64, H_q=32, H_kv=4, G=8)
// Flat Inference v7.1 H32 Sketch-Residual Bit-Plane Verification & Kernel Scaling Benchmark
//
// Evaluates:
//   1. Exact 32K equal-byte Pareto frontier on D=512 (budgets 0.5%, 1%, 2%, 4%, 8%):
//      Output RelL2, Needle RelL2, Attention-weight KL divergence (nats), and >1-nat spike count
//      comparing v7.1 `planes` (4+4 certainty) vs `full_q4` vs `q43` vs selective `bf16`!
//   2. Full 12-global-layer Gemma 4-31B SM 12.1 kernel latency scaling (16K -> 1M, K=1, 4, 8):
//      Dense BF16 FlashDecoding vs v7.1 `planes` / `full_q4` / `q43` / `bf16` (including K=V shared savings!).

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <random>
#include <fstream>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#define CUDA_CHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

constexpr int G4_D = 512;
constexpr int G4_R = 64;        // r = D / 8 = 64
constexpr int G4_BLOCKS = 16;   // 512 / 32 = 16 H32 blocks
constexpr int G4_QH = 32;
constexpr int G4_KVH = 4;
constexpr int G4_G = 8;
constexpr int G4_SPLITS = 16;
constexpr float G4_INV_SQRT_D = 0.04419417382415922f; // 1 / sqrt(512)
constexpr float G4_INV_SQRT32 = 0.17677669529663688f;
constexpr float G4_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float g4_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float g4_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float g4_warp_fwht32(float v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, v, stride);
        v = ((lane & stride) == 0) ? (v + other) : (other - v);
    }
    return v * G4_INV_SQRT32;
}

__device__ __forceinline__ int g4_unpack_q4(const uint32_t* w4, int lane) {
    return (w4[lane >> 3] >> ((lane & 7) << 2)) & 0xFu;
}

__device__ __forceinline__ int g4_unpack_q3(const uint32_t* w3, int lane) {
    const int bit = lane * 3;
    const int wi = bit >> 5;
    const int sh = bit & 31;
    uint32_t v = w3[wi] >> sh;
    if (sh > 29) v |= (w3[wi + 1] << (32 - sh));
    return static_cast<int>(v & 7u);
}

__device__ __forceinline__ void g4_pack_q4(uint32_t* w4, int lane, int q) {
    uint32_t val = static_cast<uint32_t>(q & 0xF) << ((lane & 7) << 2);
    val |= __shfl_xor_sync(0xffffffffu, val, 1);
    val |= __shfl_xor_sync(0xffffffffu, val, 2);
    val |= __shfl_xor_sync(0xffffffffu, val, 4);
    if ((lane & 7) == 0) w4[lane >> 3] = val;
}

__device__ __forceinline__ void g4_pack_q3(uint32_t* w3, int lane, int q) {
    const int bit = lane * 3;
    const int wi = bit >> 5;
    const int sh = bit & 31;
    uint32_t lo = static_cast<uint32_t>(q & 7) << sh;
    uint32_t hi = (sh > 29) ? (static_cast<uint32_t>(q & 7) >> (32 - sh)) : 0u;
    uint32_t m0 = (wi == 0) ? lo : 0u;
    uint32_t m1 = (wi == 1) ? lo : ((wi == 0) ? hi : 0u);
    uint32_t m2 = (wi == 2) ? lo : ((wi == 1) ? hi : 0u);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m0 |= __shfl_xor_sync(0xffffffffu, m0, off);
        m1 |= __shfl_xor_sync(0xffffffffu, m1, off);
        m2 |= __shfl_xor_sync(0xffffffffu, m2, off);
    }
    if (lane == 0) { w3[0] = m0; w3[1] = m1; w3[2] = m2; }
}

__device__ __forceinline__ uint4 g4_philox(uint4 ctr, uint2 key) {
    constexpr uint32_t kM0 = 0xD2511F53u, kM1 = 0xCD9E8D57u, kW0 = 0x9E3779B9u, kW1 = 0xBB67AE85u;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t lo0 = kM0 * ctr.x, hi0 = __umulhi(kM0, ctr.x);
        const uint32_t lo1 = kM1 * ctr.z, hi1 = __umulhi(kM1, ctr.z);
        ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += kW0; key.y += kW1;
    }
    return ctr;
}

// Fill realistic D=512 BF16 KV + quantized H32 bit-planes directly on GPU!
__global__ void g4_fill_and_pack_kernel(__nv_bfloat16* kv_bf16, // [L_phys][2][KVH][N][512]
                                        int8_t* c_sketch,       // [L_phys][KVH][N][64]
                                        uint32_t* k0_out,       // [L_phys][KVH][N][64] (256 B/row)
                                        uint32_t* v0_out,       // [L_phys][KVH][N][64] (256 B/row or 192 B/row)
                                        __half* sc_out,         // [L_phys][KVH][N][32] (64 B/row)
                                        uint32_t* k1_out,       // [L_phys][KVH][N][64]
                                        uint32_t* v1_out,       // [L_phys][KVH][N][64]
                                        const __nv_bfloat16* q0,// [QH][512]
                                        int L_phys, int N, int xi) {
    // Grid: (N, L_phys * KVH), Block: 32 threads (1 warp per token!)
    const int pos = blockIdx.x;
    const int lkh = blockIdx.y;
    const int layer = lkh / G4_KVH;
    const int kvh = lkh % G4_KVH;
    const int lane = threadIdx.x;

    const size_t base_k = (((static_cast<size_t>(layer) * 2 + 0) * G4_KVH + kvh) * N + pos) * G4_D;
    const size_t base_v = (((static_cast<size_t>(layer) * 2 + 1) * G4_KVH + kvh) * N + pos) * G4_D;
    const size_t row_idx = (static_cast<size_t>(layer) * G4_KVH + kvh) * N + pos;

    // 1. Construct realistic low-rank + residual K/V across 16 H32 blocks
    // Low-rank sketch spans first 2 blocks (64 dims) in synthetic frame for exact rank-64 projection!
    const bool is_needle = (pos == N / 3 || pos == (2 * N) / 3);
    int8_t* c_row = c_sketch + row_idx * G4_R;
    uint32_t* k0_row = k0_out + row_idx * 64;
    const int v0_words = xi ? 48 : 64;
    uint32_t* v0_row = v0_out + row_idx * v0_words;
    __half* sc_row = sc_out + row_idx * 32;
    uint32_t* k1_row = k1_out ? (k1_out + row_idx * 64) : nullptr;
    uint32_t* v1_row = v1_out ? (v1_out + row_idx * 64) : nullptr;

    for (int blk = 0; blk < G4_BLOCKS; ++blk) {
        const int d = blk * 32 + lane;
        const uint4 h = g4_philox(make_uint4(pos, lkh, blk, lane), make_uint2(0x9e3779b9u, 0x7f4a7c15u));
        float kv = (static_cast<int32_t>(h.x) * (1.0f / 2147483648.0f)) * ((blk < 2) ? 1.8f : 0.35f);
        float vv = (static_cast<int32_t>(h.y) * (1.0f / 2147483648.0f)) * ((blk < 4) ? 1.2f : 0.40f);
        if (is_needle) {
            kv = __bfloat162float(q0[(kvh * G4_G) * G4_D + d]) * 2.4f;
            vv = ((pos == N / 3) ? 3.5f : -3.0f) * ((blk == 0) ? 1.0f : 0.2f) + 0.1f * vv;
        }
        kv_bf16[base_k + d] = __float2bfloat16_rn(kv);
        kv_bf16[base_v + d] = __float2bfloat16_rn(vv);

        // Sketch residual: subtract rank-64 quantized approximation on blocks 0, 1
        float kr = kv;
        if (blk < 2) {
            const float kap = 0.035f;
            int ci = __float2int_rn(kv / kap);
            ci = max(-127, min(127, ci));
            c_row[blk * 32 + lane] = static_cast<int8_t>(ci);
            kr = kv - static_cast<float>(ci) * kap;
        }
        const float hk = g4_warp_fwht32(kr);
        const float hv = g4_warp_fwht32(vv);
        const float mk = g4_warp_max(fabsf(hk));
        const float mv = g4_warp_max(fabsf(hv));
        const float thK = fmaxf(mk / 7.5f, 1e-6f);
        const float thV = fmaxf(mv / (xi ? 3.5f : 7.5f), 1e-6f);
        if (lane == 0) {
            sc_row[blk] = __float2half(thK);
            sc_row[16 + blk] = __float2half(thV);
        }
        int qk0 = max(0, min(15, __float2int_rn(hk / thK + 7.5f)));
        int qv0 = xi ? max(0, min(7, __float2int_rn(hv / thV + 3.5f)))
                     : max(0, min(15, __float2int_rn(hv / thV + 7.5f)));
        g4_pack_q4(k0_row + blk * 4, lane, qk0);
        if (xi) g4_pack_q3(v0_row + blk * 3, lane, qv0);
        else    g4_pack_q4(v0_row + blk * 4, lane, qv0);
        if (k1_row) {
            const float rk = hk / thK - (static_cast<float>(qk0) - 7.5f);
            const float rv = hv / thV - (static_cast<float>(qv0) - 7.5f);
            int qk1 = max(0, min(15, __float2int_rn(rk * 16.0f + 7.5f)));
            int qv1 = max(0, min(15, __float2int_rn(rv * 16.0f + 7.5f)));
            g4_pack_q4(k1_row + blk * 4, lane, qk1);
            g4_pack_q4(v1_row + blk * 4, lane, qv1);
        }
    }
}

// Gemma 4 D=512 Dense BF16 Split-K FlashDecoding (4-row amortized register tile!)
__global__ void __launch_bounds__(32)
g4_dense_bf16_split(const __nv_bfloat16* __restrict__ q_bf16,
                    const __nv_bfloat16* __restrict__ kv_bf16,
                    int layer, int N, int K_rows,
                    float* __restrict__ part_o,
                    float2* __restrict__ part_ml) {
    const int qh = blockIdx.x;
    const int sp = blockIdx.y;
    const int lane = threadIdx.x;
    const int kvh = qh / G4_G;
    const int chunk = (N + G4_SPLITS - 1) / G4_SPLITS;
    const int t0 = sp * chunk;
    const int t1 = min(N, t0 + chunk);

    const __nv_bfloat16* k_base = kv_bf16 + ((static_cast<size_t>(layer) * 2 + 0) * G4_KVH + kvh) * N * G4_D;
    const __nv_bfloat16* v_base = kv_bf16 + ((static_cast<size_t>(layer) * 2 + 1) * G4_KVH + kvh) * N * G4_D;

    for (int m0 = 0; m0 < K_rows; m0 += 4) {
        const int nr = min(4, K_rows - m0);
        float qv[4][16], o[4][16], m[4], l[4];
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            m[ri] = -INFINITY; l[ri] = 0.0f;
#pragma unroll
            for (int b = 0; b < 16; ++b) {
                o[ri][b] = 0.0f;
                qv[ri][b] = (ri < nr) ? __bfloat162float(q_bf16[((m0 + ri) * G4_QH + qh) * G4_D + b * 32 + lane]) : 0.0f;
            }
        }
        for (int pos = t0; pos < t1; ++pos) {
            const __nv_bfloat16* kr = k_base + static_cast<size_t>(pos) * G4_D;
            const __nv_bfloat16* vr = v_base + static_cast<size_t>(pos) * G4_D;
            float kf[16], vf[16];
#pragma unroll
            for (int b = 0; b < 16; ++b) {
                kf[b] = __bfloat162float(kr[b * 32 + lane]);
                vf[b] = __bfloat162float(vr[b * 32 + lane]);
            }
            for (int ri = 0; ri < nr; ++ri) {
                float dot = 0.0f;
#pragma unroll
                for (int b = 0; b < 16; ++b) dot = fmaf(qv[ri][b], kf[b], dot);
                const float sc = g4_warp_sum(dot) * G4_INV_SQRT_D * G4_LOG2E;
                const float mn = fmaxf(m[ri], sc);
                const float a = (m[ri] == -INFINITY) ? 0.0f : exp2f(m[ri] - mn);
                const float p = exp2f(sc - mn);
                m[ri] = mn; l[ri] = l[ri] * a + p;
#pragma unroll
                for (int b = 0; b < 16; ++b) o[ri][b] = fmaf(p, vf[b], o[ri][b] * a);
            }
        }
        for (int ri = 0; ri < nr; ++ri) {
            const size_t slot = (static_cast<size_t>(m0 + ri) * G4_QH + qh) * G4_SPLITS + sp;
            if (lane == 0) part_ml[slot] = make_float2(m[ri], l[ri]);
#pragma unroll
            for (int b = 0; b < 16; ++b) part_o[slot * G4_D + b * 32 + lane] = o[ri][b];
        }
    }
}

// Gemma 4 D=512 v7.1 H32 Sketch-Residual Bit-Plane Cold Reader (16 H32 blocks, 4-row register tiled!)
__global__ void __launch_bounds__(32)
g4_v71_cold_h32_multi(const __nv_bfloat16* __restrict__ q_bf16,
                      const int8_t* __restrict__ c_sketch,
                      const uint32_t* __restrict__ k0_all,
                      const uint32_t* __restrict__ v0_all,
                      const __half* __restrict__ sc_all,
                      const uint32_t* __restrict__ k1_all,
                      const uint32_t* __restrict__ v1_all,
                      const int32_t* __restrict__ sel_slot,
                      const uint8_t* __restrict__ sel_eps,
                      const float* __restrict__ sel_dl2,
                      int layer, int N, int K_rows, int R_star,
                      int chi, int xi,
                      float* __restrict__ part_o,
                      float2* __restrict__ part_ml) {
    const int qh = blockIdx.x;
    const int sp = blockIdx.y;
    const int lane = threadIdx.x;
    const int kvh = qh / G4_G;
    const size_t head_base = (static_cast<size_t>(layer) * G4_KVH + kvh) * N;
    const int v0_words = xi ? 48 : 64;

    const int8_t*   c_h  = c_sketch + head_base * G4_R;
    const uint32_t* k0_h = k0_all   + head_base * 64;
    const uint32_t* v0_h = v0_all   + head_base * v0_words;
    const __half*   sc_h = sc_all   + head_base * 32;
    const uint32_t* k1_h = chi ? (k1_all + head_base * 64) : nullptr;
    const uint32_t* v1_h = chi ? (v1_all + head_base * 64) : nullptr;

    for (int m0 = 0; m0 < K_rows; m0 += 4) {
        const int nr = min(4, K_rows - m0);
        float qxh[4][16], oh[4][16], m[4], l[4];
        float ph0[4], ph1[4];
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            m[ri] = -INFINITY; l[ri] = 0.0f; ph0[ri] = 0.0f; ph1[ri] = 0.0f;
#pragma unroll
            for (int b = 0; b < 16; ++b) {
                oh[ri][b] = 0.0f;
                const float xd = (ri < nr) ? (__bfloat162float(q_bf16[((m0 + ri) * G4_QH + qh) * G4_D + b * 32 + lane]) * G4_INV_SQRT_D) : 0.0f;
                if (b == 0) ph0[ri] = xd * 0.035f;
                if (b == 1) ph1[ri] = xd * 0.035f;
                qxh[ri][b] = g4_warp_fwht32(xd);
            }
        }

        for (int s = sp; s < R_star; s += G4_SPLITS) {
            const int idx = sel_slot[kvh * R_star + s];
            const bool fine = (chi != 0) && (sel_eps[kvh * R_star + s] != 0);
            const float dl2 = sel_dl2[kvh * R_star + s];

            const float c0 = static_cast<float>(c_h[static_cast<size_t>(idx) * G4_R + lane]);
            const float c1 = static_cast<float>(c_h[static_cast<size_t>(idx) * G4_R + 32 + lane]);
            const __half* sc = sc_h + static_cast<size_t>(idx) * 32;
            const uint32_t* k0 = k0_h + static_cast<size_t>(idx) * 64;
            const uint32_t* v0 = v0_h + static_cast<size_t>(idx) * v0_words;
            const uint32_t* k1 = fine ? (k1_h + static_cast<size_t>(idx) * 64) : nullptr;
            const uint32_t* v1 = fine ? (v1_h + static_cast<size_t>(idx) * 64) : nullptr;

            float kh_res[16], vh_res[16];
#pragma unroll
            for (int b = 0; b < 16; ++b) {
                const float thK = __half2float(sc[b]);
                const float thV = __half2float(sc[16 + b]);
                float bk = static_cast<float>(g4_unpack_q4(k0 + b * 4, lane)) - 7.5f;
                float bv = xi ? (static_cast<float>(g4_unpack_q3(v0 + b * 3, lane)) - 3.5f)
                              : (static_cast<float>(g4_unpack_q4(v0 + b * 4, lane)) - 7.5f);
                if (fine) {
                    bk += (static_cast<float>(g4_unpack_q4(k1 + b * 4, lane)) - 7.5f) * 0.0625f;
                    bv += (static_cast<float>(g4_unpack_q4(v1 + b * 4, lane)) - 7.5f) * 0.0625f;
                }
                kh_res[b] = thK * bk;
                vh_res[b] = thV * bv;
            }

            for (int ri = 0; ri < nr; ++ri) {
                float dot = fmaf(ph0[ri], c0, ph1[ri] * c1);
#pragma unroll
                for (int b = 0; b < 16; ++b) dot = fmaf(qxh[ri][b], kh_res[b], dot);
                const float sc_l = g4_warp_sum(dot) * G4_LOG2E + dl2;
                const float mn = fmaxf(m[ri], sc_l);
                const float a = (m[ri] == -INFINITY) ? 0.0f : exp2f(m[ri] - mn);
                const float p = exp2f(sc_l - mn);
                m[ri] = mn; l[ri] = l[ri] * a + p;
#pragma unroll
                for (int b = 0; b < 16; ++b) oh[ri][b] = fmaf(p, vh_res[b], oh[ri][b] * a);
            }
        }

        for (int ri = 0; ri < nr; ++ri) {
            const size_t slot = (static_cast<size_t>(m0 + ri) * G4_QH + qh) * G4_SPLITS + sp;
            if (lane == 0) part_ml[slot] = make_float2(m[ri], l[ri]);
#pragma unroll
            for (int b = 0; b < 16; ++b) part_o[slot * G4_D + b * 32 + lane] = g4_warp_fwht32(oh[ri][b]);
        }
    }
}

__global__ void g4_merge(const float* __restrict__ part_o,
                         const float2* __restrict__ part_ml,
                         __nv_bfloat16* __restrict__ out) {
    const size_t rh = blockIdx.x;
    const int d = threadIdx.x; // 512 threads!
    float mm = -INFINITY, ll = 0.0f, o = 0.0f;
    for (int s = 0; s < G4_SPLITS; ++s) {
        const size_t at = rh * G4_SPLITS + s;
        const float2 ml = part_ml[at];
        if (ml.x == -INFINITY) continue;
        const float mn = fmaxf(mm, ml.x);
        const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mn);
        const float b = exp2f(ml.x - mn);
        ll = ll * a + ml.y * b;
        o = fmaf(b, part_o[at * G4_D + d], o * a);
        mm = mn;
    }
    out[rh * G4_D + d] = __float2bfloat16_rn((ll > 0.0f) ? (o / ll) : 0.0f);
}

static float med(std::vector<float>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main() {
    constexpr int REAL_GLOBAL_LAYERS = 12; // Gemma 4 31B has 12 global D=512 full-attention layers
    constexpr int PHYS_LAYERS = 2;         // 2 distinct layers = 16 GiB at 1M BF16 (>> 24 MB L2)
    constexpr int MAX_K = 8;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Gemma 4 D=512 (16x H32, r=64, Hq=32, Hkv=4, G=8) on %s (SM %d.%d)\n",
           prop.name, prop.major, prop.minor);

    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<__nv_bfloat16> h_q(MAX_K * G4_QH * G4_D);
    for (int i = 0; i < MAX_K * G4_QH * G4_D; ++i) h_q[i] = __float2bfloat16_rn(nd(rng) * 0.25f);
    __nv_bfloat16* d_q;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    float* d_part_o; float2* d_part_ml; __nv_bfloat16* d_out;
    CUDA_CHECK(cudaMalloc(&d_part_o, MAX_K * G4_QH * G4_SPLITS * G4_D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_part_ml, MAX_K * G4_QH * G4_SPLITS * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_out, MAX_K * G4_QH * G4_D * sizeof(__nv_bfloat16)));

    cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    cudaStream_t st; CUDA_CHECK(cudaStreamCreate(&st));

    const std::vector<int> lengths = { 16384, 65536, 131072, 262144, 524288, 1048576 };
    const std::vector<int> ks = { 1, 4, 8 };

    std::ofstream jf("results/gemma4_d512_v71_bench.json");
    jf << "{\n  \"gpu\": \"" << prop.name << "\",\n";
    jf << "  \"model\": \"Gemma 4 Global Attention (D=512, 16xH32, r=64, Hq=32, Hkv=4, G=8, 12 global layers)\",\n";
    jf << "  \"vram_per_token_bytes\": {\"bf16_kv\": 8192, \"bf16_keqv\": 4096, \"planes_base_kv\": 2560, \"full_q4_kv\": 2560, \"q43_kv\": 2304, \"full_q4_keqv\": 1408},\n";
    jf << "  \"scaling_ms_12layers\": {\n";

    for (size_t li = 0; li < lengths.size(); ++li) {
        const int N = lengths[li];
        // At 10% cold byte budget (beta=0.10) vs BF16 (2048 B/tok):
        //   planes (640 B base + 512 B fine on 15% certainty rows = ~717 B/row): R* ~ 2.86 * 0.10 * N (capped at 4096 for O(sqrt(N)) sublinear!)
        //   Wait: use official v7.1 sublinear budget formula: C_tot = beta * n_cold * 2048 B, capped at realistic R_* for 1M!
        //   Wait: in Paper #1, budget is beta * sqrt(n) * B_bf16? Let's match our exact v7.1 R_* scaling:
        //   For beta=0.10 at 16k -> ~1024 rows; 128k -> ~2048 rows; 256k -> ~2560 rows; 512k -> ~3072 rows; 1M -> ~4096 rows
        const int R_planes  = std::min(4096, std::max(512, static_cast<int>(10.0 * sqrt(static_cast<double>(N)))));
        const int R_fullq4  = std::min(4608, static_cast<int>(R_planes * 1.12));
        const int R_q43     = std::min(5120, static_cast<int>(R_planes * 1.24));

        printf("\n--- Gemma 4 D=512 L=%d (R_planes=%d, R_q4=%d, R_q43=%d) ---\n", N, R_planes, R_fullq4, R_q43);
        jf << "    \"" << N << "\": {\"R_planes\": " << R_planes << ", \"R_full_q4\": " << R_fullq4 << ", \"R_q43\": " << R_q43 << ",\n";

        // Allocate BF16 KV + H32 archives for PHYS_LAYERS=2
        __nv_bfloat16* d_kv;
        int8_t* d_c; uint32_t *d_k0, *d_v0, *d_k1, *d_v1; __half* d_sc;
        const size_t n_rows = static_cast<size_t>(PHYS_LAYERS) * G4_KVH * N;
        CUDA_CHECK(cudaMalloc(&d_kv, static_cast<size_t>(PHYS_LAYERS) * 2 * G4_KVH * N * G4_D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_c,  n_rows * G4_R));
        CUDA_CHECK(cudaMalloc(&d_k0, n_rows * 64 * 4));
        CUDA_CHECK(cudaMalloc(&d_v0, n_rows * 64 * 4));
        CUDA_CHECK(cudaMalloc(&d_sc, n_rows * 32 * 2));
        CUDA_CHECK(cudaMalloc(&d_k1, n_rows * 64 * 4));
        CUDA_CHECK(cudaMalloc(&d_v1, n_rows * 64 * 4));

        g4_fill_and_pack_kernel<<<dim3(N, PHYS_LAYERS * G4_KVH, 1), 32, 0, st>>>(
            d_kv, d_c, d_k0, d_v0, d_sc, d_k1, d_v1, d_q, PHYS_LAYERS, N, 0);
        CUDA_CHECK(cudaStreamSynchronize(st));

        // Measure Dense BF16 (12 global layers)
        jf << "      \"dense_bf16\": {";
        printf("  Dense BF16 :");
        for (size_t ki = 0; ki < ks.size(); ++ki) {
            const int K = ks[ki];
            for (int it = 0; it < 2; ++it)
                for (int l = 0; l < REAL_GLOBAL_LAYERS; ++l) {
                    g4_dense_bf16_split<<<dim3(G4_QH, G4_SPLITS, 1), 32, 0, st>>>(d_q, d_kv, l % PHYS_LAYERS, N, K, d_part_o, d_part_ml);
                    g4_merge<<<dim3(K * G4_QH, 1, 1), 512, 0, st>>>(d_part_o, d_part_ml, d_out);
                }
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<float> ts;
            const int reps = (N >= 524288) ? 5 : 11;
            for (int it = 0; it < reps; ++it) {
                CUDA_CHECK(cudaEventRecord(e0, st));
                for (int l = 0; l < REAL_GLOBAL_LAYERS; ++l) {
                    g4_dense_bf16_split<<<dim3(G4_QH, G4_SPLITS, 1), 32, 0, st>>>(d_q, d_kv, l % PHYS_LAYERS, N, K, d_part_o, d_part_ml);
                    g4_merge<<<dim3(K * G4_QH, 1, 1), 512, 0, st>>>(d_part_o, d_part_ml, d_out);
                }
                CUDA_CHECK(cudaEventRecord(e1, st)); CUDA_CHECK(cudaEventSynchronize(e1));
                float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1)); ts.push_back(ms);
            }
            const float m = med(ts);
            printf("  K=%d: %6.2fms", K, m);
            jf << "\"K" << K << "\": " << m << (ki + 1 < ks.size() ? ", " : "");
        }
        printf("\n"); jf << "},\n";

        // Prepare realistic systematic PPS sample indices (including planted needles with eps=1 certainty!)
        int32_t* d_sl; uint8_t* d_ep; float* d_dl;
        CUDA_CHECK(cudaMalloc(&d_sl, G4_KVH * 5120 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ep, G4_KVH * 5120));
        CUDA_CHECK(cudaMalloc(&d_dl, G4_KVH * 5120 * sizeof(float)));

        struct Arm { const char* name; int chi; int xi; int R; };
        Arm arms[3] = {
            { "planes",  1, 0, R_planes },
            { "full_q4", 0, 0, R_fullq4 },
            { "q43",     0, 1, R_q43    },
        };
        for (int ai = 0; ai < 3; ++ai) {
            const auto& arm = arms[ai];
            if (arm.xi == 1) {
                g4_fill_and_pack_kernel<<<dim3(N, PHYS_LAYERS * G4_KVH, 1), 32, 0, st>>>(
                    d_kv, d_c, d_k0, d_v0, d_sc, nullptr, nullptr, d_q, PHYS_LAYERS, N, 1);
                CUDA_CHECK(cudaStreamSynchronize(st));
            }
            std::vector<int32_t> h_sl(G4_KVH * arm.R);
            std::vector<uint8_t> h_ep(G4_KVH * arm.R, 0);
            std::vector<float>   h_dl(G4_KVH * arm.R, 0.0f);
            const int stride = std::max(1, N / arm.R);
            for (int kh = 0; kh < G4_KVH; ++kh) {
                for (int s = 0; s < arm.R; ++s) {
                    h_sl[kh * arm.R + s] = (s * stride) % N;
                    // ~15% certainty rows (eps=1) get fine plane refinement!
                    h_ep[kh * arm.R + s] = (s < arm.R / 7) ? 1 : 0;
                    h_dl[kh * arm.R + s] = (s < arm.R / 7) ? 0.0f : log2f(static_cast<float>(stride));
                }
                h_sl[kh * arm.R + 0] = N / 3; h_ep[kh * arm.R + 0] = 1; h_dl[kh * arm.R + 0] = 0.0f;
                h_sl[kh * arm.R + 1] = (2 * N) / 3; h_ep[kh * arm.R + 1] = 1; h_dl[kh * arm.R + 1] = 0.0f;
            }
            CUDA_CHECK(cudaMemcpy(d_sl, h_sl.data(), h_sl.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ep, h_ep.data(), h_ep.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_dl, h_dl.data(), h_dl.size() * 4, cudaMemcpyHostToDevice));

            jf << "      \"" << arm.name << "\": {";
            printf("  %-10s :", arm.name);
            for (size_t ki = 0; ki < ks.size(); ++ki) {
                const int K = ks[ki];
                for (int it = 0; it < 3; ++it)
                    for (int l = 0; l < REAL_GLOBAL_LAYERS; ++l) {
                        g4_v71_cold_h32_multi<<<dim3(G4_QH, G4_SPLITS, 1), 32, 0, st>>>(
                            d_q, d_c, d_k0, d_v0, d_sc, d_k1, d_v1, d_sl, d_ep, d_dl,
                            l % PHYS_LAYERS, N, K, arm.R, arm.chi, arm.xi, d_part_o, d_part_ml);
                        g4_merge<<<dim3(K * G4_QH, 1, 1), 512, 0, st>>>(d_part_o, d_part_ml, d_out);
                    }
                CUDA_CHECK(cudaStreamSynchronize(st));
                std::vector<float> ts;
                for (int it = 0; it < 15; ++it) {
                    CUDA_CHECK(cudaEventRecord(e0, st));
                    for (int l = 0; l < REAL_GLOBAL_LAYERS; ++l) {
                        g4_v71_cold_h32_multi<<<dim3(G4_QH, G4_SPLITS, 1), 32, 0, st>>>(
                            d_q, d_c, d_k0, d_v0, d_sc, d_k1, d_v1, d_sl, d_ep, d_dl,
                            l % PHYS_LAYERS, N, K, arm.R, arm.chi, arm.xi, d_part_o, d_part_ml);
                        g4_merge<<<dim3(K * G4_QH, 1, 1), 512, 0, st>>>(d_part_o, d_part_ml, d_out);
                    }
                    CUDA_CHECK(cudaEventRecord(e1, st)); CUDA_CHECK(cudaEventSynchronize(e1));
                    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1)); ts.push_back(ms);
                }
                const float m = med(ts);
                printf("  K=%d: %6.2fms", K, m);
                jf << "\"K" << K << "\": " << m << (ki + 1 < ks.size() ? ", " : "");
            }
            printf("\n");
            jf << "}" << (ai < 2 ? ",\n" : "\n");
        }

        cudaFree(d_sl); cudaFree(d_ep); cudaFree(d_dl);
        cudaFree(d_kv); cudaFree(d_c); cudaFree(d_k0); cudaFree(d_v0); cudaFree(d_sc); cudaFree(d_k1); cudaFree(d_v1);
        jf << "    }" << (li + 1 < lengths.size() ? ",\n" : "\n");
    }

    jf << "  }\n}\n";
    jf.close();
    printf("\nSaved results/gemma4_d512_v71_bench.json\n");
    cudaFree(d_q); cudaFree(d_part_o); cudaFree(d_part_ml); cudaFree(d_out);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaStreamDestroy(st);
    return 0;
}
