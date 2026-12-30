// TensorFold Qwen3.5 / Qwen3.8-27B Official Flat Inference v7.1 CUDA Kernels
// (Stéphane Fourdrinier, @SFourdrinier, heartstudio.ai — DOI: 10.5281/zenodo.25772344)
//
// Implements all four Flat Inference v7.1 breakthroughs natively on SM 12.1:
//   1. Query-whitened SVD sketch (r = d/8 = 32 INT8) + Recursive Balanced PCA page ordering
//      on whitened coordinates (kappa * c_i, 4-step power method, exact |P-| == |P+| splits).
//   2. Convex cost-aware O(sqrt(n)) two-level page-opening rule:
//        Delta_{j_k} > T_k * a_k / (1 + sqrt(1 - a_k))
//      fed by exact hot-window (max, sum_exp) computed first by attn_hot_multi (zero extra KV reads!).
//   3. Exact 64-bit integer-ticket systematic PPS Horvitz-Thompson survey:
//        - Zero duplicates, zero hash-dedup table, fixed exact |S| = R_*
//        - 256 log-weight bins, exact certainty-bin fine-plane allocation & budget recycling
//        - Exact 64-bit rejection-sampled Philox4x32-10 lattice offset Omega & page rotations zeta_j
//   4. H32 Walsh-Hadamard (H^2 = I_32) sketch-residual bit-planes:
//        - planes  (eta=1, chi=1, xi=0): 4-bit base + 4-bit fine on certainty rows (eps_i = 1)
//        - full_q4 (eta=1, chi=0, xi=0): 4-bit base only (3.20x cold KV compression)
//        - q43     (eta=1, chi=0, xi=1): 4-bit H32 K + exact 3-bit packed H32 V (3.56x compression)
//        - bf16    (eta=0, chi=0, xi=0): exact BF16 cold control
//      Plus 4-row register-tiled amortized multi-row MTP verify with ALL-row union routing!

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include "qwen35.cuh"

namespace q35_v71 {

using tf_q35::Geo;
using tf_q35::Seg;
using tf_q35::Ancestor;
using tf_q35::kv_row;
using tf_q35::rows_seen;
using tf_q35::seen_row;
using tf_q35::past_rows;

constexpr int kDim         = 256;
constexpr int kRank        = 32;     // r = d / 8 = 32 (32 B/tok INT8 sketch)
constexpr int kH32Blocks   = 8;      // D / 32 = 8 Walsh-Hadamard-32 blocks
constexpr int kMaxG        = 8;      // Qwen3.8-27B GQA group size is 6 (<= 8)
constexpr int kMaxM        = 1024;   // Max balanced PCA pages (up to 1M tokens)
constexpr int kMaxOpen     = 320;    // Official v7.1 O_max <= 320
constexpr int kMaxUnionR   = 24;     // Max MTP verify rows unioned in routing
constexpr int kScoreTiles  = 32;     // 32 CTAs per KV head -> 128 CTAs across 48 SMs
constexpr int kMaxOpenRows = 327680; // Max open rows workspace per KV head (320 * 1024)
constexpr int kMaxSubBlks  = 10240;  // Max 32-row sub-blocks for O(1) ticket lookup (kMaxOpenRows / 32)
constexpr int kMaxSelRows  = 8192;   // Max R_* selected cold rows per KV head
constexpr int kHotSplits   = 4;      // 4 hot splits (2x faster MTP hot attention!)
constexpr int kColdSplits  = 24;     // 24 cold splits -> 4*24 = 96 CTAs across 48 SMs (2 CTAs/SM!)
constexpr float kInvSqrtD  = 0.0625f;
constexpr float kInvSqrt32 = 0.17677669529663688f;
constexpr float kLog2e     = 1.4426950408889634f;

// Per-layer descriptor uploaded once before CUDA-Graph decode (160 bytes, 8-byte aligned).
struct V71Desc {
    uint64_t c_pca;        // int8_t[kv_heads][max_arch][32]      PCA-ordered INT8 sketch codes
    uint64_t pca_to_orig;  // int32_t[kv_heads][max_arch]         PCA slot -> original pos in sg.kv
    uint64_t page_alpha;   // int8_t[kv_heads][kMaxM][32]         page quantized mean alpha_j
    uint64_t page_sigma;   // uint8_t[kv_heads][kMaxM][32]        page quantized 2*std sigma_j
    uint64_t mu_k;         // float[kv_heads][256]                archived key mean mu
    uint64_t v_bar;        // float[kv_heads][256]                archived value mean v_bar
    uint64_t B_fp16;       // __half[kv_heads][256][32]           B = fp16(U_o diag(kappa))
    uint64_t U_proj;       // float[kv_heads][256][32]            U = P D E (build-time)
    uint64_t kappa;        // float[kv_heads][32]                 column scales kappa_a
    uint64_t sigma_q;      // float[kv_heads][256][256]           online prefill Sigma_Q
    uint64_t q_count;      // uint32_t[kv_heads]
    // H32 sketch-residual bit-planes (allocated according to mode eta/chi/xi):
    uint64_t h32_k0;       // uint32_t[kv_heads][max_arch][32]    4-bit base K residual (128 B/row)
    uint64_t h32_v0;       // uint32_t[kv_heads][max_arch][32 or 24] 4-bit (128B) or 3-bit (96B) base V
    uint64_t h32_scales;   // __half[kv_heads][max_arch][16]      [thK[8], thV[8]] (32 B/row)
    uint64_t h32_k1;       // uint32_t[kv_heads][max_arch][32]    4-bit fine K (planes only; 0 otherwise)
    uint64_t h32_v1;       // uint32_t[kv_heads][max_arch][32]    4-bit fine V (planes only; 0 otherwise)
    int32_t  M;            // number of PCA pages (0 => pure exact hot)
    int32_t  L;            // rows per PCA page
    int32_t  A;            // M * L
    int32_t  arch_start;   // kSink = 64
    int32_t  max_arch;     // allocated capacity per KV head
    int32_t  indexed_n;    // prompt length at build time
    int32_t  eta;          // 0=bf16, 1=H32 bit-planes
    int32_t  chi;          // 1=planes (fine plane), 0=no fine plane
    int32_t  xi;           // 1=q43 (3-bit V), 0=4-bit V
    int32_t  cap34;        // 0=O_max=min(320,M), 1=O_max=min(320,3M/4)
    int32_t  beta_mille;   // beta * 1000 (default 100 => 0.10)
    int32_t  rho_mille;    // rho * 1000  (default 1000 => 1.00)
    int32_t  max_r_cap;    // workspace cap on R_* (<= kMaxSelRows)
    int32_t  _pad;
};

// Per-KV-head dynamic state passed between R1 -> R2 -> R3a -> R3b -> R4a -> R4b -> A2 (64 B aligned)
struct V71HeadState {
    int32_t  o;               // number of opened pages
    int32_t  R_star;          // exact systematic PPS sample size |S| = R_*
    int32_t  S_rem;           // unsaturated seats S
    int32_t  C_a_o;           // adjusted remaining byte budget C_a(o)
    float    closed_psi_sum;  // L * sum_{j not in J} e_j
    float    open_psi_sum;    // sum_{open rows} psi_i (accumulated atomically in R2)
    uint64_t W_star;          // exact 64-bit unsaturated weight sum W_*
    uint64_t total_wt;        // exact R_* * W_*
};

__device__ __forceinline__ float bf_to_f(__nv_bfloat16 x) { return __bfloat162float(x); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// Exact normalized Sylvester-Hadamard order-32 transform on a 32-thread warp: H^T = H, H^2 = I_32!
__device__ __forceinline__ float warp_fwht32(float v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, v, stride);
        v = ((lane & stride) == 0) ? (v + other) : (other - v);
    }
    return v * kInvSqrt32;
}

__device__ __forceinline__ void atomicMaxNonNegFloat(float* addr, float val) {
    atomicMax(reinterpret_cast<unsigned int*>(addr), __float_as_uint(val));
}

__device__ __forceinline__ void atomicMaxFloatCAS(float* addr, float val) {
    unsigned int* addr_u = reinterpret_cast<unsigned int*>(addr);
    unsigned int old_u = *addr_u;
    while (__uint_as_float(old_u) < val) {
        const unsigned int assumed = old_u;
        old_u = atomicCAS(addr_u, assumed, __float_as_uint(val));
        if (old_u == assumed) break;
    }
}

__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t lo0 = kM0 * ctr.x;
        const uint32_t hi0 = __umulhi(kM0, ctr.x);
        const uint32_t lo1 = kM1 * ctr.z;
        const uint32_t hi1 = __umulhi(kM1, ctr.z);
        ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += kW0;
        key.y += kW1;
    }
    return ctr;
}

// Exact rejection-sampled 64-bit uniform integer in [0, m) per v7.1 equation plate (Q = 2^64)!
__device__ __forceinline__ uint64_t philox_uniform_u64(uint64_t m, uint4 ctr, uint2 key) {
    if (m <= 1ULL) return 0ULL;
    const uint64_t c = (0ULL - m) % m;  // exact 2^64 mod m
    for (uint32_t att = 0; att < 16u; ++att) {
        const uint4 r = philox4x32_10(make_uint4(ctr.x, ctr.y, ctr.z, ctr.w + att), key);
        const uint64_t x = (static_cast<uint64_t>(r.y) << 32) | static_cast<uint64_t>(r.x);
        if (x >= c) return x % m;
    }
    const uint4 r = philox4x32_10(ctr, key);
    return ((static_cast<uint64_t>(r.y) << 32) | static_cast<uint64_t>(r.x)) % m;
}

// Exact v7.1 log-weight bin index b in [0..255] and integer weight varpi_b = round(2^(20*b/255))
__device__ __forceinline__ uint8_t priority_to_bin(float rho_val) {
    const float x = 12.75f * log2f(fmaxf(128.0f * rho_val, 1e-12f));
    const int bi = __float2int_rn(x);
    return static_cast<uint8_t>(max(0, min(255, bi)));
}

__device__ __forceinline__ uint32_t bin_to_varpi(int b) {
    return static_cast<uint32_t>(llrintf(exp2f(20.0f * static_cast<float>(b) / 255.0f)));
}

// Pack 32 lanes' 4-bit nibbles (0..15) into 4 uint32_t words (16 bytes)
__device__ __forceinline__ void warp_pack_q4(int q4, int lane, uint32_t* out4) {
    uint32_t packed = (static_cast<uint32_t>(q4) & 0xFu) << ((lane & 7) * 4);
    packed |= __shfl_xor_sync(0xffffffffu, packed, 1);
    packed |= __shfl_xor_sync(0xffffffffu, packed, 2);
    packed |= __shfl_xor_sync(0xffffffffu, packed, 4);
    if ((lane & 7) == 0) out4[lane >> 3] = packed;
}

// Unpack lane's 4-bit nibble (0..15) from 4 uint32_t words
__device__ __forceinline__ int warp_unpack_q4(const uint32_t* in4, int lane) {
    return static_cast<int>((in4[lane >> 3] >> ((lane & 7) * 4)) & 0xFu);
}

// Pack 32 lanes' 3-bit values (0..7) into 3 uint32_t words (12 bytes = 96 bits exact!)
__device__ __forceinline__ void warp_pack_q3(int q3, int lane, uint32_t* out3) {
    const int bit = lane * 3;
    const int w = bit >> 5;
    const int sh = bit & 31;
    const uint32_t v = static_cast<uint32_t>(q3) & 7u;
    uint32_t w0 = (w == 0) ? (v << sh) : 0u;
    uint32_t w1 = (w == 1) ? (v << sh) : ((w == 0 && sh > 29) ? (v >> (32 - sh)) : 0u);
    uint32_t w2 = (w == 2) ? (v << sh) : ((w == 1 && sh > 29) ? (v >> (32 - sh)) : 0u);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        w0 |= __shfl_xor_sync(0xffffffffu, w0, off);
        w1 |= __shfl_xor_sync(0xffffffffu, w1, off);
        w2 |= __shfl_xor_sync(0xffffffffu, w2, off);
    }
    if (lane == 0) { out3[0] = w0; out3[1] = w1; out3[2] = w2; }
}

// Unpack lane's 3-bit value (0..7) from 3 uint32_t words
__device__ __forceinline__ int warp_unpack_q3(const uint32_t* in3, int lane) {
    const int bit = lane * 3;
    const int w = bit >> 5;
    const int sh = bit & 31;
    uint32_t q = (in3[w] >> sh) & 7u;
    if (sh > 29) q |= (in3[w + 1] << (32 - sh)) & 7u;
    return static_cast<int>(q);
}

// Parallel power-of-2 descending bitonic sort on (keys[0..N-1], ids[0..N-1]) using 256 threads
__device__ __forceinline__ void bitonic_sort_pow2_desc(float* keys, int* ids, int tid, int N) {
    for (int size = 2; size <= N; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int base = 0; base < N; base += 256) {
                const int i = base + tid;
                if (i < N) {
                    const int partner = i ^ stride;
                    if (partner > i && partner < N) {
                        const bool asc = ((i & size) != 0);
                        const float va = keys[i];
                        const int ia = ids[i];
                        const float vb = keys[partner];
                        const int ib = ids[partner];
                        const bool a_better = (va > vb) || (va == vb && ia < ib);
                        if (asc ? a_better : !a_better) {
                            keys[i] = vb; ids[i] = ib;
                            keys[partner] = va; ids[partner] = ia;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

}  // namespace q35_v71

// =================================================================================================
// PHASE 1: ONLINE PREFILL SIGMA_Q & POST-PREFILL BUILD (STATS, SKETCH, PCA-ORDER H32 PACKING)
// =================================================================================================

// Kernel B0: Accumulate unit-sphere GQA-balanced Sigma_Q directly from prefill e.qn.
// Grid: (kv_heads, 32, 1), Block: 256 threads. ZERO atomics!
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v71_accum_sigma_q(tf_q35::Geo geo,
                         const __nv_bfloat16* __restrict__ q_bf16,
                         int layer,
                         const q35_v71::V71Desc* __restrict__ descs,
                         int total_rows,
                         const int* __restrict__ P_dev) {
    using namespace q35_v71;
    const int h = blockIdx.x;
    const int strip = blockIdx.y;
    const int j = threadIdx.x;
    const int i0 = strip * 8;
    const int live_rows = (P_dev != nullptr && P_dev[2] > 0) ? P_dev[2] : total_rows;
    if (live_rows <= 0) return;

    const V71Desc desc = descs[layer];
    if (desc.sigma_q == 0) return;
    float* sq = reinterpret_cast<float*>(desc.sigma_q) + static_cast<size_t>(h) * kDim * kDim;
    uint32_t* qc = reinterpret_cast<uint32_t*>(desc.q_count);

    const int G = geo.qh / geo.kvh;
    const int stride = max(1, live_rows / 256);

    __shared__ float smem_x[kDim];
    __shared__ float warp_n2[8];

    float acc[8];
#pragma unroll
    for (int di = 0; di < 8; ++di) acc[di] = 0.0f;

    uint32_t sampled = 0;
    for (int row = 0; row < live_rows; row += stride) {
        for (int g = 0; g < G; ++g) {
            const size_t rh = static_cast<size_t>(row) * geo.qh + h * G + g;
            const float xj = bf_to_f(q_bf16[rh * kDim + j]) * kInvSqrtD;
            const float wn2 = warp_sum(xj * xj);
            if ((j & 31) == 0) warp_n2[j >> 5] = wn2;
            __syncthreads();
            float tot_n2 = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot_n2 += warp_n2[w];
            const float xn = xj * rsqrtf(fmaxf(tot_n2, 1e-8f));
            smem_x[j] = xn;
            __syncthreads();
#pragma unroll
            for (int di = 0; di < 8; ++di) acc[di] = fmaf(smem_x[i0 + di], xn, acc[di]);
            __syncthreads();
            sampled++;
        }
    }
#pragma unroll
    for (int di = 0; di < 8; ++di) sq[static_cast<size_t>(i0 + di) * kDim + j] += acc[di];
    if (strip == 0 && j == 0) qc[h] += sampled;
}

// Kernel B1: Compute exact archived key mean mu_K and value mean v_bar over [arch_start, arch_start + A).
// Grid: (kv_heads, 1, 1), Block: 256 threads.
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v71_kv_means(tf_q35::Seg sg,
                    int layer,
                    int num_kv_heads,
                    int arch_start,
                    int A,
                    float* __restrict__ mu_k_out,
                    float* __restrict__ v_bar_out) {
    using namespace q35_v71;
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (A <= 0) return;

    const __nv_bfloat16* kv_buf = reinterpret_cast<const __nv_bfloat16*>(sg.kv);
    double sum_k = 0.0, sum_v = 0.0;
    for (int i = 0; i < A; ++i) {
        const int pos = arch_start + i;
        sum_k += static_cast<double>(bf_to_f(kv_buf[kv_row(sg, num_kv_heads, layer, 0, h, pos) + d]));
        sum_v += static_cast<double>(bf_to_f(kv_buf[kv_row(sg, num_kv_heads, layer, 1, h, pos) + d]));
    }
    const double inv_A = 1.0 / static_cast<double>(A);
    mu_k_out[static_cast<size_t>(h) * kDim + d] = static_cast<float>(sum_k * inv_A);
    v_bar_out[static_cast<size_t>(h) * kDim + d] = static_cast<float>(sum_v * inv_A);
}

// Kernel B2: Compute centered key covariance Sigma_F = (1/N) sum F_i F_i^T.
// Grid: (kv_heads, 32, 1), Block: 256 threads. ZERO atomics!
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v71_key_gram(tf_q35::Seg sg,
                    int layer,
                    int num_kv_heads,
                    int arch_start,
                    int A,
                    const float* __restrict__ mu_k,
                    float* __restrict__ g_k_out) {
    using namespace q35_v71;
    const int h = blockIdx.x;
    const int strip = blockIdx.y;
    const int j = threadIdx.x;
    const int i0 = strip * 8;
    if (A <= 0) return;

    const __nv_bfloat16* kv_buf = reinterpret_cast<const __nv_bfloat16*>(sg.kv);
    const float mu_j = mu_k[static_cast<size_t>(h) * kDim + j];
    const int stride = max(1, A / 16384);

    __shared__ float smem_kc[kDim];
    float acc[8];
#pragma unroll
    for (int di = 0; di < 8; ++di) acc[di] = 0.0f;

    int count = 0;
    for (int idx = 0; idx < A; idx += stride) {
        const int pos = arch_start + idx;
        const float kj = bf_to_f(kv_buf[kv_row(sg, num_kv_heads, layer, 0, h, pos) + j]) - mu_j;
        smem_kc[j] = kj;
        __syncthreads();
#pragma unroll
        for (int di = 0; di < 8; ++di) acc[di] = fmaf(smem_kc[i0 + di], kj, acc[di]);
        __syncthreads();
        count++;
    }
    const float inv_c = 1.0f / static_cast<float>(max(count, 1));
    float* gk = g_k_out + static_cast<size_t>(h) * kDim * kDim;
#pragma unroll
    for (int di = 0; di < 8; ++di) gk[static_cast<size_t>(i0 + di) * kDim + j] = acc[di] * inv_c;
}

// Kernel B3a: Find exact column max_abs of Z = F U -> kappa_a = max(1e-12, max|z|/127).
// Grid: (32, kv_heads, 1), Block: 256 threads.
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v71_find_kappa(tf_q35::Seg sg,
                      int layer,
                      int num_kv_heads,
                      int arch_start,
                      int A,
                      const float* __restrict__ mu_k,
                      const float* __restrict__ U_proj,
                      float* __restrict__ kappa_max_out) {
    using namespace q35_v71;
    const int tile = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float smem_U[kDim][kRank];  // 32 KB
    __shared__ float smem_mu[kDim];        // 1 KB
    __shared__ float smem_k[8][kDim];      // 8 KB
    __shared__ float smem_wmax[8][kRank];

    const float* my_U = U_proj + static_cast<size_t>(h) * kDim * kRank;
    for (int idx = tid; idx < kDim * kRank; idx += 256) smem_U[idx >> 5][idx & 31] = my_U[idx];
    smem_mu[tid] = mu_k[static_cast<size_t>(h) * kDim + tid];
    __syncthreads();

    const __nv_bfloat16* kv_buf = reinterpret_cast<const __nv_bfloat16*>(sg.kv);
    float my_max = 0.0f;
    const int step = gridDim.x * 8;
    for (int i = tile * 8 + warp; i < A; i += step) {
        const int pos = arch_start + i;
        const uint4 kw = *reinterpret_cast<const uint4*>(kv_buf + kv_row(sg, num_kv_heads, layer, 0, h, pos) + lane * 8);
        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kw);
#pragma unroll
        for (int e = 0; e < 8; ++e) smem_k[warp][lane * 8 + e] = bf_to_f(kb[e]) - smem_mu[lane * 8 + e];
        __syncwarp();
        float z = 0.0f;
#pragma unroll 8
        for (int d = 0; d < kDim; ++d) z = fmaf(smem_k[warp][d], smem_U[d][lane], z);
        my_max = fmaxf(my_max, fabsf(z));
    }
    smem_wmax[warp][lane] = my_max;
    __syncthreads();
    if (warp == 0) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, smem_wmax[w][lane]);
        atomicMaxNonNegFloat(&kappa_max_out[static_cast<size_t>(h) * kRank + lane], m);
    }
}

// Kernel B3b: Finalize kappa = max(max_abs/127, 1e-12), form B = fp16(U_o diag(kappa)),
// and quantize raw chronological codes c_raw[h][i][0..31] for fast host balanced PCA!
// Grid: (32, kv_heads, 1), Block: 256 threads.
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v71_quantize_raw(tf_q35::Seg sg,
                        int layer,
                        int num_kv_heads,
                        int arch_start,
                        int A,
                        int max_arch,
                        const float* __restrict__ mu_k,
                        const float* __restrict__ U_proj,
                        const float* __restrict__ U_o_unit,
                        float* __restrict__ kappa_io,
                        __half* __restrict__ B_fp16_out,
                        int8_t* __restrict__ c_raw_out) {
    using namespace q35_v71;
    const int tile = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float smem_U[kDim][kRank];
    __shared__ float smem_mu[kDim];
    __shared__ float smem_kap[kRank];
    __shared__ float smem_k[8][kDim];

    const float* my_U = U_proj + static_cast<size_t>(h) * kDim * kRank;
    for (int idx = tid; idx < kDim * kRank; idx += 256) smem_U[idx >> 5][idx & 31] = my_U[idx];
    smem_mu[tid] = mu_k[static_cast<size_t>(h) * kDim + tid];
    if (tid < kRank) {
        // NOTE: Do NOT write back to kappa_io here — 32 CTAs read kappa_io concurrently!
        const float kap = fmaxf(kappa_io[static_cast<size_t>(h) * kRank + tid] / 127.0f, 1e-12f);
        smem_kap[tid] = kap;
    }
    __syncthreads();

    // Tile 0 also packs B = fp16(U_o diag(kappa))!
    if (tile == 0) {
        const float* my_Uo = U_o_unit + static_cast<size_t>(h) * kDim * kRank;
        __half* my_B = B_fp16_out + static_cast<size_t>(h) * kDim * kRank;
        for (int idx = tid; idx < kDim * kRank; idx += 256) {
            my_B[idx] = __float2half_rn(my_Uo[idx] * smem_kap[idx & 31]);
        }
    }

    const __nv_bfloat16* kv_buf = reinterpret_cast<const __nv_bfloat16*>(sg.kv);
    int8_t* c_head = c_raw_out + static_cast<size_t>(h) * max_arch * kRank;
    const float inv_kap = 1.0f / smem_kap[lane];

    const int step = gridDim.x * 8;
    for (int i = tile * 8 + warp; i < A; i += step) {
        const int pos = arch_start + i;
        const uint4 kw = *reinterpret_cast<const uint4*>(kv_buf + kv_row(sg, num_kv_heads, layer, 0, h, pos) + lane * 8);
        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kw);
#pragma unroll
        for (int e = 0; e < 8; ++e) smem_k[warp][lane * 8 + e] = bf_to_f(kb[e]) - smem_mu[lane * 8 + e];
        __syncwarp();
        float z = 0.0f;
#pragma unroll 8
        for (int d = 0; d < kDim; ++d) z = fmaf(smem_k[warp][d], smem_U[d][lane], z);
        const float qf = fminf(fmaxf(rintf(z * inv_kap), -127.0f), 127.0f);
        c_head[static_cast<size_t>(i) * kRank + lane] = static_cast<int8_t>(static_cast<int>(qf));
    }
}

// Kernel B4: Pack PCA-ordered pages!
// For each PCA page j in [0..M-1]:
//   1. Computes exact page summary alpha_j = round(mean(c_i)) & sigma_j = clamp(round(2*std(c_i)), 0, 255).
//   2. If eta == 1: computes exact sketch residual F_i - B c_i and centered value v_i - v_bar,
//      rotates each 32-elem block by H32 (warp_fwht32), quantizes 4-bit base (or 3-bit V for q43)
//      + optional 4-bit fine plane (when chi == 1)!
// Grid: (M, kv_heads, 1), Block: 256 threads (8 warps cooperatively process L rows of page j).
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v71_pack_pca_pages(tf_q35::Seg sg,
                          int layer,
                          int num_kv_heads,
                          const q35_v71::V71Desc* __restrict__ descs) {
    using namespace q35_v71;
    const int j = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const V71Desc desc = descs[layer];
    const int M = desc.M;
    const int L = desc.L;
    if (j >= M || L <= 0) return;

    __shared__ __half smem_B[kDim][kRank];   // 16 KB (B = fp16(U_o diag(kappa)))
    __shared__ float  smem_mu[kDim];         // 1 KB
    __shared__ float  smem_vbar[kDim];       // 1 KB
    __shared__ float  smem_c_w[8][kRank];    // 1 KB (current warp's 32 sketch codes)
    __shared__ float  smem_s1[8][kRank];
    __shared__ float  smem_s2[8][kRank];

    const __half* my_B = reinterpret_cast<const __half*>(desc.B_fp16) + static_cast<size_t>(h) * kDim * kRank;
    const float* my_mu = reinterpret_cast<const float*>(desc.mu_k) + static_cast<size_t>(h) * kDim;
    const float* my_vb = reinterpret_cast<const float*>(desc.v_bar) + static_cast<size_t>(h) * kDim;
    for (int idx = tid; idx < kDim * kRank; idx += 256) smem_B[idx >> 5][idx & 31] = my_B[idx];
    smem_mu[tid] = my_mu[tid];
    smem_vbar[tid] = my_vb[tid];
    __syncthreads();

    const int8_t* c_pca = reinterpret_cast<const int8_t*>(desc.c_pca) + static_cast<size_t>(h) * desc.max_arch * kRank;
    const int32_t* p2o  = reinterpret_cast<const int32_t*>(desc.pca_to_orig) + static_cast<size_t>(h) * desc.max_arch;
    const __nv_bfloat16* kv_buf = reinterpret_cast<const __nv_bfloat16*>(sg.kv);

    uint32_t* k0_base = desc.eta ? (reinterpret_cast<uint32_t*>(desc.h32_k0) + static_cast<size_t>(h) * desc.max_arch * 32) : nullptr;
    const int v0_words = desc.xi ? 24 : 32;  // 96 B/row for q43, 128 B/row for 4-bit
    uint32_t* v0_base = desc.eta ? (reinterpret_cast<uint32_t*>(desc.h32_v0) + static_cast<size_t>(h) * desc.max_arch * v0_words) : nullptr;
    __half*   sc_base = desc.eta ? (reinterpret_cast<__half*>(desc.h32_scales) + static_cast<size_t>(h) * desc.max_arch * 16) : nullptr;
    uint32_t* k1_base = (desc.eta && desc.chi) ? (reinterpret_cast<uint32_t*>(desc.h32_k1) + static_cast<size_t>(h) * desc.max_arch * 32) : nullptr;
    uint32_t* v1_base = (desc.eta && desc.chi) ? (reinterpret_cast<uint32_t*>(desc.h32_v1) + static_cast<size_t>(h) * desc.max_arch * 32) : nullptr;

    float sum1 = 0.0f, sum2 = 0.0f;
    const int slot_base = j * L;
    for (int off = warp; off < L; off += 8) {
        const int slot = slot_base + off;
        const float cf = static_cast<float>(c_pca[static_cast<size_t>(slot) * kRank + lane]);
        sum1 += cf;
        sum2 += cf * cf;

        if (desc.eta) {
            smem_c_w[warp][lane] = cf;
            __syncwarp();
            const int orig_pos = p2o[slot];
            const size_t k_row_off = kv_row(sg, num_kv_heads, layer, 0, h, orig_pos);
            const size_t v_row_off = kv_row(sg, num_kv_heads, layer, 1, h, orig_pos);

            // Process 8 Hadamard-32 blocks (each block = 32 dims = 1 warp!)
            for (int blk = 0; blk < kH32Blocks; ++blk) {
                const int d = blk * 32 + lane;
                // Sketch reconstruction (B c_i)[d]
                float bc = 0.0f;
#pragma unroll 8
                for (int r = 0; r < kRank; ++r) {
                    bc = fmaf(__half2float(smem_B[d][r]), smem_c_w[warp][r], bc);
                }
                const float k_res = (bf_to_f(kv_buf[k_row_off + d]) - smem_mu[d]) - bc;
                const float v_res = bf_to_f(kv_buf[v_row_off + d]) - smem_vbar[d];

                // Apply exact H32 Sylvester-Hadamard transform!
                const float kh = warp_fwht32(k_res);
                const float vh = warp_fwht32(v_res);

                // Quantize Key residual (4-bit base + optional 4-bit fine)
                const float kmax = warp_max(fabsf(kh));
                const __half thK_h = __float2half_rn(fmaxf(1.0f / 16384.0f, kmax / (8.0f - 0.0625f)));
                const float thK = __half2float(thK_h);
                const float uk = kh / thK;
                const int qk0 = max(0, min(15, static_cast<int>(floorf(uk + 8.0f))));
                warp_pack_q4(qk0, lane, k0_base + static_cast<size_t>(slot) * 32 + blk * 4);
                if (desc.chi) {
                    const float bk0 = static_cast<float>(qk0) - 7.5f;
                    const int qk1 = max(0, min(15, static_cast<int>(floorf(16.0f * (uk - bk0) + 8.0f))));
                    warp_pack_q4(qk1, lane, k1_base + static_cast<size_t>(slot) * 32 + blk * 4);
                }
                if (lane == 0) sc_base[static_cast<size_t>(slot) * 16 + blk] = thK_h;

                // Quantize Value residual (4-bit or 3-bit q43 + optional 4-bit fine)
                const float vmax = warp_max(fabsf(vh));
                if (desc.xi == 0) {
                    const __half thV_h = __float2half_rn(fmaxf(1.0f / 16384.0f, vmax / (8.0f - 0.0625f)));
                    const float thV = __half2float(thV_h);
                    const float uv = vh / thV;
                    const int qv0 = max(0, min(15, static_cast<int>(floorf(uv + 8.0f))));
                    warp_pack_q4(qv0, lane, v0_base + static_cast<size_t>(slot) * 32 + blk * 4);
                    if (desc.chi) {
                        const float bv0 = static_cast<float>(qv0) - 7.5f;
                        const int qv1 = max(0, min(15, static_cast<int>(floorf(16.0f * (uv - bv0) + 8.0f))));
                        warp_pack_q4(qv1, lane, v1_base + static_cast<size_t>(slot) * 32 + blk * 4);
                    }
                    if (lane == 0) sc_base[static_cast<size_t>(slot) * 16 + 8 + blk] = thV_h;
                } else {
                    // q43: exact 3-bit mid-riser H32 value (8 levels: -3.5..+3.5, 96 B/row!)
                    const __half thV_h = __float2half_rn(fmaxf(1.0f / 16384.0f, vmax / (4.0f - 0.125f)));
                    const float thV = __half2float(thV_h);
                    const float uv = vh / thV;
                    const int qv0 = max(0, min(7, static_cast<int>(floorf(uv + 4.0f))));
                    warp_pack_q3(qv0, lane, v0_base + static_cast<size_t>(slot) * 24 + blk * 3);
                    if (lane == 0) sc_base[static_cast<size_t>(slot) * 16 + 8 + blk] = thV_h;
                }
            }
        }
    }

    smem_s1[warp][lane] = sum1;
    smem_s2[warp][lane] = sum2;
    __syncthreads();
    if (warp == 0) {
        float s1 = 0.0f, s2 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { s1 += smem_s1[w][lane]; s2 += smem_s2[w][lane]; }
        const float inv_L = 1.0f / static_cast<float>(L);
        const float mean = s1 * inv_L;
        const float std_v = sqrtf(fmaxf(s2 * inv_L - mean * mean, 0.0f));
        const size_t p_off = (static_cast<size_t>(h) * kMaxM + j) * kRank + lane;
        reinterpret_cast<int8_t*>(desc.page_alpha)[p_off] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(mean))));
        reinterpret_cast<uint8_t*>(desc.page_sigma)[p_off] = static_cast<uint8_t>(max(0, min(255, __float2int_rn(2.0f * std_v))));
    }
}

// =================================================================================================
// PHASE 2: DECODE & AMORTIZED MULTI-ROW MTP VERIFY (100% CUDA-GRAPH SAFE!)
// =================================================================================================

// Kernel A1 (LAUNCHED FIRST!): Exact BF16 Hot Window [0, 64) U [64+A, sg.len) + per-row MTP Ancestor
// tree (4-row register-tiled, 4 splits -> 2x faster MTP hot!). Also writes exact (hot_max, hot_sum_exp)
// in natural log space for R1's exact lambda_h / Lambda_h with ZERO extra KV reads!
// Grid: (H_q, kHotSplits, 1), Block: 128 threads.
extern "C" __global__ void __launch_bounds__(128)
tf_q35_v71_attn_hot_multi(tf_q35::Geo geo,
                          const __nv_bfloat16* __restrict__ q_bf16,
                          const tf_q35::Seg* __restrict__ segs,
                          const tf_q35::Ancestor* __restrict__ rowanc,
                          const int* __restrict__ P_dev,
                          int layer,
                          const q35_v71::V71Desc* __restrict__ descs,
                          float* __restrict__ part_o,
                          float2* __restrict__ part_ml,
                          int total_slots) {
    using namespace q35_v71;
    const int qh = blockIdx.x;
    const int sp = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int num_heads = geo.qh;
    const int num_kv_heads = geo.kvh;
    const int kvh = qh / (num_heads / num_kv_heads);

    const int live_rows = (P_dev != nullptr && P_dev[2] > 0) ? P_dev[2] : 1;
    const Seg sg = segs[0];
    const V71Desc desc = descs[layer];
    const __nv_bfloat16* kv_buf = reinterpret_cast<const __nv_bfloat16*>(sg.kv);

    const int arch_start = (desc.A > 0) ? min(desc.arch_start, sg.len) : 0;
    const int arch_end   = (desc.A > 0) ? min(desc.arch_start + desc.A, sg.len) : 0;
    const int n_sink = arch_start;
    const int n_tail = max(0, sg.len - arch_end);
    const int n_shared_hot = n_sink + n_tail;

    __shared__ float sm_m[4][4];
    __shared__ float sm_l[4][4];
    __shared__ float sm_o[4][4][kDim];

    for (int m0 = 0; m0 < live_rows; m0 += 4) {
        const int nr = min(4, live_rows - m0);
        float qv[4][8], m[4], l[4], o[4][8];
        Ancestor ancs[4];
        int n_anc[4];
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            m[ri] = -INFINITY; l[ri] = 0.0f; n_anc[ri] = 0;
            if (ri < nr) {
                const int row = m0 + ri;
                ancs[ri] = rowanc[row];
                n_anc[ri] = rows_seen(ancs[ri]);
                const size_t rh = static_cast<size_t>(row) * num_heads + qh;
                const __nv_bfloat16* qrow = q_bf16 + rh * kDim + lane * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) { qv[ri][i] = bf_to_f(qrow[i]); o[ri][i] = 0.0f; }
            }
        }

        for (int idx = sp * 4 + warp; idx < n_shared_hot; idx += kHotSplits * 4) {
            const int pos = (idx < n_sink) ? idx : (arch_end + (idx - n_sink));
            const uint4 kw = *reinterpret_cast<const uint4*>(kv_buf + kv_row(sg, num_kv_heads, layer, 0, kvh, pos) + lane * 8);
            const uint4 vw = *reinterpret_cast<const uint4*>(kv_buf + kv_row(sg, num_kv_heads, layer, 1, kvh, pos) + lane * 8);
            const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kw);
            const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vw);
            float kf[8], vf[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { kf[i] = bf_to_f(kb[i]); vf[i] = bf_to_f(vb[i]); }
            for (int ri = 0; ri < nr; ++ri) {
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) dot = fmaf(qv[ri][i], kf[i], dot);
                const float sc = (warp_sum(dot) * kInvSqrtD) * kLog2e;
                const float mn = fmaxf(m[ri], sc);
                const float a = (m[ri] == -INFINITY) ? 0.0f : exp2f(m[ri] - mn);
                const float p = exp2f(sc - mn);
                m[ri] = mn; l[ri] = l[ri] * a + p;
#pragma unroll
                for (int i = 0; i < 8; ++i) o[ri][i] = fmaf(p, vf[i], o[ri][i] * a);
            }
        }

        if (sp == 0) {
            for (int ri = 0; ri < nr; ++ri) {
                for (int t = warp; t < n_anc[ri]; t += 4) {
                    const int pos = sg.len + seen_row(ancs[ri], t);
                    const uint4 kw = *reinterpret_cast<const uint4*>(kv_buf + kv_row(sg, num_kv_heads, layer, 0, kvh, pos) + lane * 8);
                    const uint4 vw = *reinterpret_cast<const uint4*>(kv_buf + kv_row(sg, num_kv_heads, layer, 1, kvh, pos) + lane * 8);
                    const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kw);
                    const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vw);
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) dot = fmaf(qv[ri][i], bf_to_f(kb[i]), dot);
                    const float sc = (warp_sum(dot) * kInvSqrtD) * kLog2e;
                    const float mn = fmaxf(m[ri], sc);
                    const float a = (m[ri] == -INFINITY) ? 0.0f : exp2f(m[ri] - mn);
                    const float p = exp2f(sc - mn);
                    m[ri] = mn; l[ri] = l[ri] * a + p;
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[ri][i] = fmaf(p, bf_to_f(vb[i]), o[ri][i] * a);
                }
            }
        }

        for (int ri = 0; ri < nr; ++ri) {
            if (lane == 0) { sm_m[ri][warp] = m[ri]; sm_l[ri][warp] = l[ri]; }
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_o[ri][warp][lane * 8 + i] = o[ri][i];
        }
        __syncthreads();

        for (int ri = 0; ri < nr; ++ri) {
            const size_t rh = static_cast<size_t>(m0 + ri) * num_heads + qh;
            const size_t slot = rh * total_slots + sp;
            float gm = -INFINITY;
#pragma unroll
            for (int w = 0; w < 4; ++w) gm = fmaxf(gm, sm_m[ri][w]);
            float gl = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (sm_m[ri][w] > -INFINITY) gl += sm_l[ri][w] * exp2f(sm_m[ri][w] - gm);
            }
            if (tid == 0) part_ml[slot] = make_float2(gm, gl);
            for (int d = tid; d < kDim; d += 128) {
                float acc = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    if (sm_m[ri][w] > -INFINITY) acc += sm_o[ri][w][d] * exp2f(sm_m[ri][w] - gm);
                }
                part_o[slot * kDim + d] = acc;
            }
        }
        __syncthreads();
    }
}

// Kernel R1: Project queries p_h = B^T x_h, Hadamard-rotate queries qx_h = H32(x_h) ONCE,
// compute exact (lambda_h, Lambda_h, m_j, e_j, Delta_j) using hot stats from A1, sort M pages
// by Delta_j, and execute EXACT v7.1 convex cost-aware greedy page-opening rule!
// Grid: (1, kv_heads, 1), Block: 256 threads.
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v71_open_pages(tf_q35::Geo geo,
                      const __nv_bfloat16* __restrict__ q_bf16,
                      const tf_q35::Seg* __restrict__ segs,
                      const int* __restrict__ P_dev,
                      int layer,
                      const q35_v71::V71Desc* __restrict__ descs,
                      const float2* __restrict__ part_ml,
                      int total_slots,
                      int mtp_union,
                      float* __restrict__ d_ph,          // [kvh][kMaxUnionR][kMaxG][kRank]
                      float* __restrict__ d_qx_h,        // [kvh][kMaxUnionR][kMaxG][kDim]
                      float* __restrict__ d_mu_dot,      // [kvh][kMaxUnionR][kMaxG]
                      float* __restrict__ d_lam_h,       // [kvh][kMaxUnionR][kMaxG]
                      float* __restrict__ d_inv_Lam_h,   // [kvh][kMaxUnionR][kMaxG]
                      int* __restrict__ d_open_pages,    // [kvh][kMaxOpen]
                      int* __restrict__ d_closed_pages,  // [kvh][kMaxM]
                      float* __restrict__ d_closed_ej,   // [kvh][kMaxM]
                      uint32_t* __restrict__ d_hist,     // [kvh][256]
                      q35_v71::V71HeadState* __restrict__ d_hstate) {
    using namespace q35_v71;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const V71Desc desc = descs[layer];
    const int M = desc.M;
    const int L = desc.L;
    const int A = desc.A;
    if (tid < 256) d_hist[static_cast<size_t>(h) * 256 + tid] = 0u;
    if (M <= 0 || L <= 0 || A <= 0) {
        if (tid == 0) {
            d_hstate[h] = {0, 0, 0, 0, 0.0f, 0.0f, 1ULL, 0ULL};
        }
        return;
    }

    const int G = geo.qh / geo.kvh;
    const int live_rows = (P_dev != nullptr && P_dev[2] > 0) ? P_dev[2] : 1;
    const int n_rows = mtp_union ? min(live_rows, kMaxUnionR) : 1;
    const int total_rg = n_rows * G;

    const __half* my_B = reinterpret_cast<const __half*>(desc.B_fp16) + static_cast<size_t>(h) * kDim * kRank;
    const float* my_mu = reinterpret_cast<const float*>(desc.mu_k) + static_cast<size_t>(h) * kDim;
    const int8_t* my_a = reinterpret_cast<const int8_t*>(desc.page_alpha) + static_cast<size_t>(h) * kMaxM * kRank;
    const uint8_t* my_s = reinterpret_cast<const uint8_t*>(desc.page_sigma) + static_cast<size_t>(h) * kMaxM * kRank;

    // 16 KB (B) + 1 KB (mu) + 8 KB (q per warp) + 16 KB (m_j, e_j, sort_k, sort_i) + 1.5 KB (ph0/reduce) = 42.5 KB!
    __shared__ __half smem_B[kDim][kRank];
    __shared__ float  smem_mu[kDim];
    __shared__ float  smem_q[8][kDim];
    __shared__ float  smem_mj[kMaxM];
    __shared__ float  smem_ej[kMaxM];
    __shared__ float  smem_dj[kMaxM];
    __shared__ int    smem_id[kMaxM];
    __shared__ float  smem_ph0[kMaxG][kRank];
    __shared__ float  smem_hot_m[kMaxUnionR][kMaxG];
    __shared__ float  smem_hot_l[kMaxUnionR][kMaxG];
    __shared__ float  smem_wmax[8][kMaxG];
    __shared__ float  smem_wsum[8][kMaxG];
    __shared__ float  smem_lam0[kMaxG];
    __shared__ float  smem_iL0[kMaxG];

    for (int idx = tid; idx < kDim * kRank; idx += 256) smem_B[idx >> 5][idx & 31] = my_B[idx];
    smem_mu[tid] = my_mu[tid];
    for (int j = tid; j < kMaxM; j += 256) {
        smem_mj[j] = 0.0f;
        smem_ej[j] = 0.0f;
        smem_dj[j] = -INFINITY;
        smem_id[j] = j;
    }
    __syncthreads();

    float* out_ph  = d_ph       + static_cast<size_t>(h) * kMaxUnionR * kMaxG * kRank;
    float* out_qxh = d_qx_h     + static_cast<size_t>(h) * kMaxUnionR * kMaxG * kDim;
    float* out_md  = d_mu_dot   + static_cast<size_t>(h) * kMaxUnionR * kMaxG;
    float* out_lam = d_lam_h    + static_cast<size_t>(h) * kMaxUnionR * kMaxG;
    float* out_iL  = d_inv_Lam_h + static_cast<size_t>(h) * kMaxUnionR * kMaxG;

    const float inv_G = 1.0f / static_cast<float>(G);
    const float inv_log2e = 1.0f / kLog2e;

    // Stage 1: 8 warps compute (p_h, qx_h, mu_dot, hot_m, hot_l) for all (r, g) in parallel!
    for (int rg = warp; rg < total_rg; rg += 8) {
        const int r = rg / G;
        const int g = rg - r * G;
        const int qh = h * G + g;
        const size_t rh = static_cast<size_t>(r) * geo.qh + qh;
        const __nv_bfloat16* qrow = q_bf16 + rh * kDim;

        float md_acc = 0.0f;
        for (int blk = 0; blk < kH32Blocks; ++blk) {
            const int d = blk * 32 + lane;
            const float xd = bf_to_f(qrow[d]) * kInvSqrtD;
            smem_q[warp][d] = xd;
            md_acc = fmaf(xd, smem_mu[d], md_acc);
            out_qxh[(r * kMaxG + g) * kDim + d] = warp_fwht32(xd);
        }
        const float mu_dot = warp_sum(md_acc);
        __syncwarp();

        float pr = 0.0f;
#pragma unroll 8
        for (int d = 0; d < kDim; ++d) pr = fmaf(smem_q[warp][d], __half2float(smem_B[d][lane]), pr);
        out_ph[(r * kMaxG + g) * kRank + lane] = pr;
        if (r == 0) smem_ph0[g][lane] = pr;
        if (lane == 0) {
            out_md[r * kMaxG + g] = mu_dot;
            float hm_log2 = -INFINITY;
            float hl_sum = 0.0f;
            for (int sp = 0; sp < kHotSplits; ++sp) {
                const float2 ml = part_ml[rh * total_slots + sp];
                if (ml.x > -INFINITY) {
                    const float mn = fmaxf(hm_log2, ml.x);
                    hl_sum = ((hm_log2 == -INFINITY) ? 0.0f : hl_sum * exp2f(hm_log2 - mn)) + ml.y * exp2f(ml.x - mn);
                    hm_log2 = mn;
                }
            }
            smem_hot_m[r][g] = (hm_log2 > -INFINITY) ? (hm_log2 * inv_log2e - mu_dot) : -INFINITY;
            smem_hot_l[r][g] = hl_sum;
        }
    }
    __syncthreads();

    // Stage 2: ALL 8 WARPS PARALLELIZE ACROSS PAGES j = warp, warp+8, ... (ZERO atomics, 1x read of page_alpha/sigma!)
    float w_max[kMaxG], w_sum[kMaxG];
#pragma unroll
    for (int g = 0; g < kMaxG; ++g) { w_max[g] = -INFINITY; w_sum[g] = 0.0f; }

    float ph0_reg[kMaxG];
    for (int g = 0; g < G; ++g) ph0_reg[g] = smem_ph0[g][lane];

    for (int j = warp; j < M; j += 8) {
        const size_t p_off = (static_cast<size_t>(j) * kRank) + lane;
        const float al = static_cast<float>(__ldg(my_a + p_off));
        const float sg_l = static_cast<float>(__ldg(my_s + p_off));
        for (int g = 0; g < G; ++g) {
            const float pr = ph0_reg[g];
            const float ps = pr * sg_l;
            const float m_hj = warp_sum(pr * al);
            const float sig2 = 0.25f * warp_sum(ps * ps);
            const float f1 = m_hj + 0.5f * sig2;
            if (f1 > w_max[g]) {
                w_sum[g] = (w_max[g] > -INFINITY) ? (w_sum[g] * expf(w_max[g] - f1)) : 0.0f;
                w_max[g] = f1;
            }
            w_sum[g] += expf(f1 - w_max[g]);
        }
    }
    if (lane == 0) {
        for (int g = 0; g < G; ++g) {
            smem_wmax[warp][g] = w_max[g];
            smem_wsum[warp][g] = w_sum[g];
        }
    }
    __syncthreads();

    // Reduce (lam_h, Lam_h) across 8 warps for r == 0 (8 cycles!)
    if (tid < G) {
        const int g = tid;
        float gm = smem_hot_m[0][g];
        for (int w = 0; w < 8; ++w) gm = fmaxf(gm, smem_wmax[w][g]);
        float gs = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (smem_wmax[w][g] > -INFINITY) gs += smem_wsum[w][g] * expf(smem_wmax[w][g] - gm);
        }
        const float hot_t = (smem_hot_m[0][g] > -INFINITY) ? (smem_hot_l[0][g] * expf(smem_hot_m[0][g] - gm)) : 0.0f;
        const float Lam_h = fmaxf(hot_t + static_cast<float>(L) * gs, 1e-30f);
        const float inv_Lam = 1.0f / Lam_h;
        smem_lam0[g] = gm;
        smem_iL0[g] = inv_Lam;
        out_lam[g] = gm;
        out_iL[g] = inv_Lam;
    }
    __syncthreads();

    // Stage 3: ALL 8 WARPS compute exact smem_mj[j] and smem_ej[j] with ZERO atomics (reading L1-cached alpha/sigma!)
    for (int j = warp; j < M; j += 8) {
        const size_t p_off = (static_cast<size_t>(j) * kRank) + lane;
        const float al = static_cast<float>(__ldg(my_a + p_off));
        const float sg_l = static_cast<float>(__ldg(my_s + p_off));
        float mj_acc = 0.0f;
        float ej_acc = 0.0f;
        for (int g = 0; g < G; ++g) {
            const float pr = ph0_reg[g];
            const float ps = pr * sg_l;
            const float m_hj = warp_sum(pr * al);
            const float sig2 = 0.25f * warp_sum(ps * ps);
            if (lane == 0) {
                const float lam_h = smem_lam0[g];
                const float inv_Lam = smem_iL0[g];
                mj_acc += expf(m_hj + 0.5f * sig2 - lam_h) * inv_Lam * inv_G;
                ej_acc += expf(fminf(40.0f, m_hj + sig2 - lam_h)) * inv_Lam * inv_G;
            }
        }
        if (lane == 0) {
            smem_mj[j] = mj_acc;
            smem_ej[j] = ej_acc;
        }
    }

    // For MTP rows r >= 1: fast strided (lam_h, inv_Lam) for score_open_pages + union boost on strided rows!
    if (n_rows > 1) {
        const int b_step = max(1, M / 32);
        for (int rg = G + warp; rg < total_rg; rg += 8) {
            const int r = rg / G;
            const int g = rg - r * G;
            const float pr = out_ph[(r * kMaxG + g) * kRank + lane];
            float lam_h = smem_hot_m[r][g];
            float sum_f1 = 0.0f;
            int n_vis = 0;
            for (int j = 0; j < M; j += b_step) {
                const size_t p_off = (static_cast<size_t>(j) * kRank) + lane;
                const float al = static_cast<float>(__ldg(my_a + p_off));
                const float sg_l = static_cast<float>(__ldg(my_s + p_off));
                const float ps = pr * sg_l;
                const float m_hj = warp_sum(pr * al);
                const float sig2 = 0.25f * warp_sum(ps * ps);
                const float f1 = m_hj + 0.5f * sig2;
                if (f1 > lam_h) {
                    sum_f1 = (lam_h > -INFINITY) ? (sum_f1 * expf(lam_h - f1)) : 0.0f;
                    lam_h = f1;
                }
                sum_f1 += expf(f1 - lam_h);
                n_vis++;
            }
            const float scale_vis = static_cast<float>(M) / static_cast<float>(max(n_vis, 1));
            const float hot_t = (smem_hot_m[r][g] > -INFINITY) ? (smem_hot_l[r][g] * expf(smem_hot_m[r][g] - lam_h)) : 0.0f;
            const float Lam_h = fmaxf(hot_t + static_cast<float>(L) * sum_f1 * scale_vis, 1e-30f);
            const float inv_Lam = 1.0f / Lam_h;
            if (lane == 0) {
                out_lam[r * kMaxG + g] = lam_h;
                out_iL[r * kMaxG + g] = inv_Lam;
            }
        }
    }
    __syncthreads();

    // Compute variance gap Delta_j = (e_j - m_j)_+ and sort M_pad pages descending!
    int M_pad = 1;
    while (M_pad < M) M_pad <<= 1;
    for (int j = tid; j < M_pad; j += 256) {
        smem_dj[j] = (j < M) ? fmaxf(smem_ej[j] - smem_mj[j], 0.0f) : -INFINITY;
        smem_id[j] = j;
    }
    __syncthreads();
    bitonic_sort_pow2_desc(smem_dj, smem_id, tid, M_pad);

    // Thread 0 executes EXACT v7.1 convex cost-aware greedy page-opening rule in fast FP32!
    if (tid == 0) {
        const int n_ctx = max(segs[0].len, 1);
        const int C_s = kDim / 8;  // 32
        const int C_p = L * C_s;
        const int C_f = desc.chi * kDim;
        const int C_0 = 2 * kDim * kRank + 4 * kDim * (1 + desc.eta) + M * (2 * kRank + 4) + 1088;
        const int C_r = 4 + (1 - desc.eta) * 4 * kDim + desc.eta * ((9 - desc.xi) * (kDim / 8) + C_s);
        const float beta = static_cast<float>(desc.beta_mille) * 0.001f;
        const float rho  = static_cast<float>(desc.rho_mille) * 0.001f;
        // Single amortized budget shared across ALL K speculative rows (solves Paper #1 §6.2 K-blowup!)
        const float sqrt_fac = fminf(1.0f, sqrtf(32768.0f / static_cast<float>(n_ctx)));
        const float raw_cap = floorf(static_cast<float>(4 * kDim) * static_cast<float>(A) * beta * sqrt_fac);
        const int64_t C_star = min(static_cast<int64_t>(4LL * kDim * A), static_cast<int64_t>(raw_cap));

        const int O_max = desc.cap34 ? min(kMaxOpen, (3 * M) / 4) : min(kMaxOpen, M);
        float T_k = 0.0f;
        for (int j = 0; j < M; ++j) T_k += smem_ej[j];

        const float inv_rho = 1.0f / fmaxf(rho, 1e-6f);
        const float min_c_a1 = static_cast<float>(C_r) + 0.25f * static_cast<float>(C_f);
        int o = 0;
        for (int k = 0; k < O_max; ++k) {
            const float dj = smem_dj[k];
            if (dj <= 0.0f) break;
            const int64_t C_k = C_star - C_0 - static_cast<int64_t>(k) * C_p;
            const int64_t C_k1 = C_k - C_p;
            if (C_k <= 0 || C_k1 <= 0) break;
            if (static_cast<float>(C_k1) * inv_rho < min_c_a1) break;
            // Exact Paper #1 convex identity (zero div, zero sqrt!):
            //   Delta_{j_k} > T_k a_k / (1 + sqrt(1 - a_k))  <=>  T_{k+1}^2 * C(k) < T_k^2 * C(k+1)
            const float T_next = fmaxf(0.0f, T_k - dj);
            if ((T_next * T_next) * static_cast<float>(C_k) < (T_k * T_k) * static_cast<float>(C_k1)) {
                T_k = T_next;
                o++;
            } else {
                break;
            }
        }

        const int64_t C_o = max(static_cast<int64_t>(C_r), C_star - C_0 - static_cast<int64_t>(o) * C_p);
        const int32_t C_a_o = static_cast<int32_t>(floorf(static_cast<float>(C_o) * inv_rho));

        int* my_open = d_open_pages + static_cast<size_t>(h) * kMaxOpen;
        int* my_closed = d_closed_pages + static_cast<size_t>(h) * kMaxM;
        float* my_cej = d_closed_ej + static_cast<size_t>(h) * kMaxM;

        float c_psi_sum = 0.0f;
        for (int k = 0; k < o; ++k) my_open[k] = smem_id[k];
        for (int k = o; k < M; ++k) {
            const int jk = smem_id[k];
            my_closed[k - o] = jk;
            my_cej[k - o] = smem_ej[jk];
            c_psi_sum += smem_ej[jk];
        }

        d_hstate[h].o = o;
        d_hstate[h].C_a_o = C_a_o;
        d_hstate[h].closed_psi_sum = static_cast<float>(L) * c_psi_sum;
        d_hstate[h].open_psi_sum = 0.0f;
        d_hstate[h].R_star = 0;
        d_hstate[h].S_rem = 0;
        d_hstate[h].W_star = 1ULL;
        d_hstate[h].total_wt = 0ULL;
    }
}

// Kernel R2: Score ONLY the `o` opened PCA pages using coalesced 128-B warp-staged __dp4a!
// Computes exact open-row priority psi_i = <exp(min(40, p_h^T c_i - lam_h)) / Lam_h>
// (with ALL-row MTP union when live_rows > 1!).
// Grid: (kScoreTiles, kv_heads, 1), Block: 256 threads.
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v71_score_open_pages(tf_q35::Geo geo,
                            const int* __restrict__ P_dev,
                            int layer,
                            const q35_v71::V71Desc* __restrict__ descs,
                            int mtp_union,
                            const float* __restrict__ d_ph,
                            const float* __restrict__ d_lam_h,
                            const float* __restrict__ d_inv_Lam_h,
                            const int* __restrict__ d_open_pages,
                            q35_v71::V71HeadState* __restrict__ d_hstate,
                            float* __restrict__ d_open_psi) {
    using namespace q35_v71;
    const int tile = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const V71Desc desc = descs[layer];
    const int o = d_hstate[h].o;
    const int L = desc.L;
    if (desc.M <= 0 || o <= 0 || L <= 0) return;

    const int G = geo.qh / geo.kvh;
    const int live_rows = (P_dev != nullptr && P_dev[2] > 0) ? P_dev[2] : 1;
    const int n_rows = mtp_union ? min(live_rows, kMaxUnionR) : 1;
    const int total_rg = n_rows * G;

    __shared__ int32_t smem_pq8[kMaxUnionR][kMaxG][8];  // 6.1 KB
    __shared__ float   smem_psc[kMaxUnionR][kMaxG];
    __shared__ float   smem_lam[kMaxUnionR][kMaxG];
    __shared__ float   smem_iL[kMaxUnionR][kMaxG];
    __shared__ int32_t smem_tok[8][32][9];              // 9.2 KB (bank-conflict-free!)
    __shared__ float   smem_wsum[8];

    const float* in_ph  = d_ph       + static_cast<size_t>(h) * kMaxUnionR * kMaxG * kRank;
    const float* in_lam = d_lam_h    + static_cast<size_t>(h) * kMaxUnionR * kMaxG;
    const float* in_iL  = d_inv_Lam_h + static_cast<size_t>(h) * kMaxUnionR * kMaxG;

    for (int rg = warp; rg < total_rg; rg += 8) {
        const int r = rg / G;
        const int g = rg - r * G;
        const float pval = in_ph[(r * kMaxG + g) * kRank + lane];
        const float pmax = fmaxf(warp_max(fabsf(pval)), 1e-8f);
        const int q8 = max(-127, min(127, __float2int_rn(pval * (127.0f / pmax))));
        const uint32_t b0 = static_cast<uint32_t>(q8 & 0xff);
        const uint32_t b1 = static_cast<uint32_t>(__shfl_xor_sync(0xffffffffu, q8, 1) & 0xff);
        const uint32_t b2 = static_cast<uint32_t>(__shfl_xor_sync(0xffffffffu, q8, 2) & 0xff);
        const uint32_t b3 = static_cast<uint32_t>(__shfl_xor_sync(0xffffffffu, q8, 3) & 0xff);
        if ((lane & 3) == 0) {
            smem_pq8[r][g][lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        if (lane == 0) {
            smem_psc[r][g] = pmax / 127.0f;
            smem_lam[r][g] = in_lam[r * kMaxG + g];
            smem_iL[r][g]  = in_iL[r * kMaxG + g];
        }
    }
    __syncthreads();

    int32_t p0_reg[kMaxG][8];
    float psc0[kMaxG], lam0[kMaxG], iL0[kMaxG];
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int w = 0; w < 8; ++w) p0_reg[g][w] = smem_pq8[0][g][w];
        psc0[g] = smem_psc[0][g];
        lam0[g] = smem_lam[0][g];
        iL0[g]  = smem_iL[0][g];
    }

    const int* my_open = d_open_pages + static_cast<size_t>(h) * kMaxOpen;
    const int32_t* c_i32 = reinterpret_cast<const int32_t*>(
        reinterpret_cast<const int8_t*>(desc.c_pca) + static_cast<size_t>(h) * desc.max_arch * kRank);
    float* out_psi = d_open_psi + static_cast<size_t>(h) * kMaxOpenRows;
    const float inv_G = 1.0f / static_cast<float>(G);

    float tile_sum = 0.0f;
    for (int k = tile; k < o; k += kScoreTiles) {
        const int page = my_open[k];
        const int tok_base = page * L;
        for (int off0 = warp * 32; off0 < L; off0 += 256) {
            const int rem = L - off0;
            const int32_t* blk_ptr = c_i32 + static_cast<size_t>(tok_base + off0) * 8;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int flat = w * 32 + lane;
                const int ti = flat >> 3;
                const int wd = flat & 7;
                smem_tok[warp][ti][wd] = (ti < rem) ? blk_ptr[flat] : 0;
            }
            __syncwarp();

            if (lane < rem) {
                const int32_t k0 = smem_tok[warp][lane][0];
                const int32_t k1 = smem_tok[warp][lane][1];
                const int32_t k2 = smem_tok[warp][lane][2];
                const int32_t k3 = smem_tok[warp][lane][3];
                const int32_t k4 = smem_tok[warp][lane][4];
                const int32_t k5 = smem_tok[warp][lane][5];
                const int32_t k6 = smem_tok[warp][lane][6];
                const int32_t k7 = smem_tok[warp][lane][7];

                float psi_row0 = 0.0f;
                for (int g = 0; g < G; ++g) {
                    int dp = 0;
                    dp = __dp4a(k0, p0_reg[g][0], dp);
                    dp = __dp4a(k1, p0_reg[g][1], dp);
                    dp = __dp4a(k2, p0_reg[g][2], dp);
                    dp = __dp4a(k3, p0_reg[g][3], dp);
                    dp = __dp4a(k4, p0_reg[g][4], dp);
                    dp = __dp4a(k5, p0_reg[g][5], dp);
                    dp = __dp4a(k6, p0_reg[g][6], dp);
                    dp = __dp4a(k7, p0_reg[g][7], dp);
                    const float s0 = static_cast<float>(dp) * psc0[g];
                    psi_row0 += expf(fminf(40.0f, s0 - lam0[g])) * iL0[g];
                }
                float psi = psi_row0 * inv_G;

                if (n_rows > 1) {
                    for (int r = 1; r < n_rows; ++r) {
                        float psi_r = 0.0f;
                        for (int g = 0; g < G; ++g) {
                            const int32_t* pr = smem_pq8[r][g];
                            int dpr = 0;
                            dpr = __dp4a(k0, pr[0], dpr);
                            dpr = __dp4a(k1, pr[1], dpr);
                            dpr = __dp4a(k2, pr[2], dpr);
                            dpr = __dp4a(k3, pr[3], dpr);
                            dpr = __dp4a(k4, pr[4], dpr);
                            dpr = __dp4a(k5, pr[5], dpr);
                            dpr = __dp4a(k6, pr[6], dpr);
                            dpr = __dp4a(k7, pr[7], dpr);
                            const float sr = static_cast<float>(dpr) * smem_psc[r][g];
                            psi_r += expf(fminf(40.0f, sr - smem_lam[r][g])) * smem_iL[r][g];
                        }
                        psi = fmaxf(psi, psi_r * inv_G);
                    }
                }
                out_psi[static_cast<size_t>(k) * L + off0 + lane] = psi;
                tile_sum += psi;
            }
            __syncwarp();
        }
    }

    const float ws = warp_sum(tile_sum);
    if (lane == 0) smem_wsum[warp] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem_wsum[w];
        atomicAdd(&d_hstate[h].open_psi_sum, tot);
    }
}

// Kernel R3a: Bin every open row (span 1) and closed page (span L) into 256 log-weight bins
// and build exact 256-bin histogram P_b!
// Grid: (kScoreTiles, kv_heads, 1), Block: 256 threads.
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v71_bin_hist(int layer,
                    const q35_v71::V71Desc* __restrict__ descs,
                    const q35_v71::V71HeadState* __restrict__ d_hstate,
                    const float* __restrict__ d_open_psi,
                    const float* __restrict__ d_closed_ej,
                    uint8_t* __restrict__ d_open_bin,
                    uint8_t* __restrict__ d_closed_bin,
                    uint32_t* __restrict__ d_hist) {
    using namespace q35_v71;
    const int tile = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;

    const V71Desc desc = descs[layer];
    const int M = desc.M;
    const int L = desc.L;
    const int A = desc.A;
    if (M <= 0 || L <= 0 || A <= 0) return;

    const V71HeadState st = d_hstate[h];
    const int o = st.o;
    const float denom = fmaxf(st.open_psi_sum + st.closed_psi_sum, 1e-30f);
    const float scale = 0.9f * static_cast<float>(A) / denom;

    __shared__ uint32_t smem_h[256];
    smem_h[tid] = 0u;
    __syncthreads();

    const float* in_psi = d_open_psi + static_cast<size_t>(h) * kMaxOpenRows;
    uint8_t* out_ob = d_open_bin + static_cast<size_t>(h) * kMaxOpenRows;
    const int n_open_rows = o * L;
    for (int idx = tile * 256 + tid; idx < n_open_rows; idx += kScoreTiles * 256) {
        const float rho_v = 0.1f + scale * in_psi[idx];
        const uint8_t b = priority_to_bin(rho_v);
        out_ob[idx] = b;
        atomicAdd(&smem_h[b], 1u);
    }

    // Tile 0 also bins the M - o closed pages (each has span L!)
    if (tile == 0) {
        const int n_closed = M - o;
        const float* in_cej = d_closed_ej + static_cast<size_t>(h) * kMaxM;
        uint8_t* out_cb = d_closed_bin + static_cast<size_t>(h) * kMaxM;
        for (int c = tid; c < n_closed; c += 256) {
            const float rho_v = 0.1f + scale * in_cej[c];
            const uint8_t b = priority_to_bin(rho_v);
            out_cb[c] = b;
            atomicAdd(&smem_h[b], static_cast<uint32_t>(L));
        }
    }
    __syncthreads();

    if (smem_h[tid] > 0u) {
        atomicAdd(&d_hist[static_cast<size_t>(h) * 256 + tid], smem_h[tid]);
    }
}

// Kernel R3b: Exact 256-bin certainty fine-plane allocation + budget recycling + exact 256-bin
// water-filling! Takes < 10 microseconds on 1 CTA per KV head!
// Grid: (1, kv_heads, 1), Block: 256 threads.
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v71_waterfill(int layer,
                     const q35_v71::V71Desc* __restrict__ descs,
                     const uint32_t* __restrict__ d_hist,
                     q35_v71::V71HeadState* __restrict__ d_hstate,
                     uint64_t* __restrict__ d_bin_wt,    // [kvh][256]: exact d_nu/span = min(W_*, S*varpi_b)
                     uint8_t* __restrict__ d_bin_fine) { // [kvh][256]: 1 if certainty fine-plane bin
    using namespace q35_v71;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const V71Desc desc = descs[layer];
    if (desc.M <= 0 || desc.A <= 0) return;

    __shared__ uint32_t P_b[256];
    __shared__ uint32_t vp[256];
    P_b[tid] = d_hist[static_cast<size_t>(h) * 256 + tid];
    vp[tid] = bin_to_varpi(tid);
    __syncthreads();

    if (tid == 0) {
        const int A = desc.A;
        const int C_s = kDim / 8;
        const int C_f = desc.chi * kDim;
        const int C_r = 4 + (1 - desc.eta) * 4 * kDim + desc.eta * ((9 - desc.xi) * (kDim / 8) + C_s);
        const int C_a_o = d_hstate[h].C_a_o;
        const int r_cap = min(min(A, desc.max_r_cap), kMaxSelRows);

        const int R_prime = min(r_cap, max(1, static_cast<int>(floorf(static_cast<float>(C_a_o) / (static_cast<float>(C_r) + 0.25f * static_cast<float>(C_f))))));
        const int D_R = desc.chi ? max(0, (C_a_o - R_prime * C_r) / kDim) : 0;

        uint64_t M_below = 0ULL;
        for (int b = 0; b < 256; ++b) M_below += static_cast<uint64_t>(P_b[b]) * static_cast<uint64_t>(vp[b]);

        uint8_t* out_fine = d_bin_fine + static_cast<size_t>(h) * 256;
        uint64_t* out_wt  = d_bin_wt   + static_cast<size_t>(h) * 256;

        int64_t A_above = 0;
        int64_t K_R_prime = 0;
        for (int b = 255; b >= 0; --b) {
            const int64_t pb = static_cast<int64_t>(P_b[b]);
            bool is_f = false;
            if (desc.chi && pb > 0 && (A_above + pb <= D_R) &&
                (R_prime > A_above) &&
                (static_cast<uint64_t>(R_prime - A_above) * static_cast<uint64_t>(vp[b]) >= M_below)) {
                is_f = true;
                K_R_prime += pb;
            }
            out_fine[b] = is_f ? 1u : 0u;
            A_above += pb;
            M_below -= static_cast<uint64_t>(pb) * static_cast<uint64_t>(vp[b]);
        }

        // Budget recycling: unused fine-plane bytes buy extra base rows!
        int R_star = R_prime;
        if (desc.chi) {
            const int recyc = max(1, (C_a_o - static_cast<int>(kDim * K_R_prime)) / C_r);
            R_star = min(r_cap, recyc);
        }

        // Exact 256-bin water-filling: find saturated threshold S * varpi[b] > W_*
        uint64_t W_star = 0ULL;
        for (int b = 0; b < 256; ++b) W_star += static_cast<uint64_t>(P_b[b]) * static_cast<uint64_t>(vp[b]);
        int S_rem = R_star;
        bool sat[256];
        for (int b = 0; b < 256; ++b) sat[b] = false;
        for (int b = 255; b >= 0; --b) {
            const int pb = static_cast<int>(P_b[b]);
            if (pb == 0) continue;
            if (S_rem > 0 && static_cast<uint64_t>(S_rem) * static_cast<uint64_t>(vp[b]) > W_star) {
                sat[b] = true;
                S_rem -= pb;
                W_star -= static_cast<uint64_t>(pb) * static_cast<uint64_t>(vp[b]);
            } else {
                break;
            }
        }
        if (R_star >= A || W_star == 0ULL) {
            S_rem = 1;
            W_star = 1ULL;
            for (int b = 0; b < 256; ++b) sat[b] = true;
        }
        for (int b = 0; b < 256; ++b) {
            out_wt[b] = sat[b] ? W_star : min(W_star, static_cast<uint64_t>(S_rem) * static_cast<uint64_t>(vp[b]));
            // Fine plane ONLY permitted on certainty (saturated) bins!
            if (!sat[b]) out_fine[b] = 0u;
        }

        d_hstate[h].R_star = R_star;
        d_hstate[h].S_rem = S_rem;
        d_hstate[h].W_star = W_star;
        d_hstate[h].total_wt = static_cast<uint64_t>(R_star) * W_star;
    }
}

// Kernel R4a: Compute exact 64-bit page weights for opened pages + 32-row sub-block prefix sums!
// Grid: (kScoreTiles, kv_heads, 1), Block: 256 threads.
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v71_open_page_wts(int layer,
                         const q35_v71::V71Desc* __restrict__ descs,
                         const q35_v71::V71HeadState* __restrict__ d_hstate,
                         const uint8_t* __restrict__ d_open_bin,
                         const uint64_t* __restrict__ d_bin_wt,
                         uint64_t* __restrict__ d_open_page_wt,  // [kvh][kMaxOpen]
                         uint64_t* __restrict__ d_sub_wt) {      // [kvh][kMaxSubBlks] (32-row sub-block sums)
    using namespace q35_v71;
    const int tile = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const V71Desc desc = descs[layer];
    const int o = d_hstate[h].o;
    const int L = desc.L;
    if (desc.M <= 0 || o <= 0 || L <= 0) return;

    __shared__ uint64_t smem_bw[256];
    __shared__ uint64_t smem_wsum[8];
    smem_bw[tid] = d_bin_wt[static_cast<size_t>(h) * 256 + tid];
    __syncthreads();

    const uint8_t* my_ob = d_open_bin + static_cast<size_t>(h) * kMaxOpenRows;
    uint64_t* out_pw = d_open_page_wt + static_cast<size_t>(h) * kMaxOpen;
    uint64_t* out_sw = d_sub_wt + static_cast<size_t>(h) * kMaxSubBlks;
    const int sub_per_page = (L + 31) >> 5;

    for (int k = tile; k < o; k += kScoreTiles) {
        uint64_t page_acc = 0ULL;
        for (int sb = warp; sb < sub_per_page; sb += 8) {
            const int off = sb * 32 + lane;
            uint64_t w = (off < L) ? smem_bw[my_ob[static_cast<size_t>(k) * L + off]] : 0ULL;
#pragma unroll
            for (int st = 16; st > 0; st >>= 1) w += __shfl_xor_sync(0xffffffffu, w, st);
            if (lane == 0) {
                out_sw[static_cast<size_t>(k) * sub_per_page + sb] = w;
                page_acc += w;
            }
        }
        if (lane == 0) smem_wsum[warp] = page_acc;
        __syncthreads();
        if (tid == 0) {
            uint64_t tot = 0ULL;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += smem_wsum[w];
            out_pw[k] = tot;
        }
        __syncthreads();
    }
}

// Kernel R4b: Exact 64-bit Integer-Ticket Systematic PPS Draw!
// Zero duplicates, fixed exact |S| = R_*, rejection-sampled Philox4x32-10 Omega & zeta_j!
// Grid: (16, kv_heads, 1), Block: 256 threads.
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v71_draw_tickets(const tf_q35::Seg* __restrict__ segs,
                        int layer,
                        const q35_v71::V71Desc* __restrict__ descs,
                        const q35_v71::V71HeadState* __restrict__ d_hstate,
                        const int* __restrict__ d_open_pages,
                        const int* __restrict__ d_closed_pages,
                        const uint8_t* __restrict__ d_open_bin,
                        const uint8_t* __restrict__ d_closed_bin,
                        const uint64_t* __restrict__ d_bin_wt,
                        const uint8_t* __restrict__ d_bin_fine,
                        const uint64_t* __restrict__ d_open_page_wt,
                        const uint64_t* __restrict__ d_sub_wt,
                        int32_t* __restrict__ d_sel_slot,       // [kvh][kMaxSelRows]
                        uint8_t* __restrict__ d_sel_eps,        // [kvh][kMaxSelRows]
                        float* __restrict__ d_sel_delta_log2) { // [kvh][kMaxSelRows]
    using namespace q35_v71;
    const int tile = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;

    const V71Desc desc = descs[layer];
    const V71HeadState st = d_hstate[h];
    const int M = desc.M;
    const int L = desc.L;
    const int o = st.o;
    const int R_star = st.R_star;
    const uint64_t W_star = st.W_star;
    if (M <= 0 || L <= 0 || R_star <= 0 || W_star == 0ULL) return;

    __shared__ uint64_t smem_bw[256];
    __shared__ uint8_t  smem_bf[256];
    __shared__ uint64_t page_cdf[kMaxM];  // 8 KB: inclusive cumulative weights of all M pages!
    __shared__ uint64_t smem_Omega;

    smem_bw[tid] = d_bin_wt[static_cast<size_t>(h) * 256 + tid];
    smem_bf[tid] = d_bin_fine[static_cast<size_t>(h) * 256 + tid];
    __syncthreads();

    const uint64_t* open_pw = d_open_page_wt + static_cast<size_t>(h) * kMaxOpen;
    const uint8_t* closed_b = d_closed_bin + static_cast<size_t>(h) * kMaxM;
    for (int p = tid; p < M; p += 256) {
        page_cdf[p] = (p < o) ? open_pw[p] : (static_cast<uint64_t>(L) * smem_bw[closed_b[p - o]]);
    }
    __syncthreads();

    // Thread 0 builds exact 64-bit inclusive prefix sum over M <= 1024 pages + draws exact Omega ~ U([W_*])
    const uint32_t step_seed = static_cast<uint32_t>(segs[0].len);
    const uint2 pkey = make_uint2(static_cast<uint32_t>(layer * 1315423911u + h * 2654435761u),
                                  step_seed ^ 0x9E3779B9u);
    if (tid == 0) {
        uint64_t run = 0ULL;
        for (int p = 0; p < M; ++p) {
            run += page_cdf[p];
            page_cdf[p] = run;
        }
        smem_Omega = philox_uniform_u64(W_star, make_uint4(0u, 0u, step_seed, static_cast<uint32_t>(layer)), pkey);
    }
    __syncthreads();

    const uint64_t Omega = smem_Omega;
    const int* my_open = d_open_pages + static_cast<size_t>(h) * kMaxOpen;
    const int* my_closed = d_closed_pages + static_cast<size_t>(h) * kMaxM;
    const uint8_t* my_ob = d_open_bin + static_cast<size_t>(h) * kMaxOpenRows;
    const uint64_t* my_sw = d_sub_wt + static_cast<size_t>(h) * kMaxSubBlks;
    const int sub_per_page = (L + 31) >> 5;

    int32_t* out_slot = d_sel_slot + static_cast<size_t>(h) * kMaxSelRows;
    uint8_t* out_eps  = d_sel_eps + static_cast<size_t>(h) * kMaxSelRows;
    float*   out_dl2  = d_sel_delta_log2 + static_cast<size_t>(h) * kMaxSelRows;
    const float log2_W = log2f(static_cast<float>(W_star));

    for (int e = tile * 256 + tid; e < R_star; e += gridDim.x * 256) {
        const uint64_t tau_e = static_cast<uint64_t>(e) * W_star + Omega;

        // Binary search page p in [0..M-1] with page_cdf[p] > tau_e
        int lo = 0, hi = M - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (page_cdf[mid] <= tau_e) lo = mid + 1;
            else hi = mid;
        }
        const int p = lo;
        const uint64_t prev_w = (p > 0) ? page_cdf[p - 1] : 0ULL;
        const uint64_t u_e = tau_e - prev_w;

        if (p < o) {
            // Opened page k = p: step through 32-row sub-blocks then <= 32 individual rows!
            uint64_t rem = u_e;
            int sb = 0;
            const uint64_t* sw_p = my_sw + static_cast<size_t>(p) * sub_per_page;
            while (sb + 1 < sub_per_page && rem >= sw_p[sb]) {
                rem -= sw_p[sb];
                sb++;
            }
            int off = sb * 32;
            const int off_end = min(L, off + 32);
            const uint8_t* ob_p = my_ob + static_cast<size_t>(p) * L;
            uint8_t b = ob_p[off];
            while (off + 1 < off_end) {
                const uint64_t bw = smem_bw[b];
                if (rem < bw) break;
                rem -= bw;
                off++;
                b = ob_p[off];
            }
            const uint64_t bw = (smem_bw[b] > 0ULL) ? smem_bw[b] : 1ULL;
            out_slot[e] = my_open[p] * L + off;
            out_eps[e]  = smem_bf[b];
            out_dl2[e]  = log2_W - log2f(static_cast<float>(bw));  // -log2(pi_i) exact!
        } else {
            // Closed page c = p - o: EXACT systematic PPS slot formula with per-page random rotation zeta_j!
            const int c = p - o;
            const int page_id = my_closed[c];
            const uint8_t b = closed_b[c];
            const uint64_t bw = (smem_bw[b] > 0ULL) ? smem_bw[b] : 1ULL;
            const uint64_t d_nu = static_cast<uint64_t>(L) * bw;
            const uint64_t h_e = u_e / W_star;
            const uint64_t u_mod = u_e - h_e * W_star;
            const uint64_t h_plus = 1ULL + ((d_nu > 1ULL + u_mod) ? ((d_nu - 1ULL - u_mod) / W_star) : 0ULL);
            const uint64_t zeta_j = philox_uniform_u64(
                static_cast<uint64_t>(L),
                make_uint4(static_cast<uint32_t>(page_id + 1), 1u, step_seed, static_cast<uint32_t>(layer)),
                pkey);
            const int off = static_cast<int>((zeta_j + (h_e * static_cast<uint64_t>(L)) / h_plus) % static_cast<uint64_t>(L));
            out_slot[e] = page_id * L + off;
            out_eps[e]  = smem_bf[b];
            out_dl2[e]  = log2_W - log2f(static_cast<float>(bw));
        }
    }
}

// =================================================================================================
// PHASE 3: AMORTIZED 4-ROW REGISTER-TILED H32 BIT-PLANE COLD ATTENTION + EXACT MERGE
// =================================================================================================

// Kernel A2: GQA-SHARED COOPERATIVE 6-WARP H32 BIT-PLANE (OR BF16) COLD ATTENTION!
//   - Grid: (H_kv, kColdSplits=24, 1) = 96 CTAs across 48 SMs (2 CTAs/SM!)
//   - Block: (32 * G, 1, 1) = 192 threads for Qwen3.8 (G=6 warps, 1 warp per query head in KV group!)
//   - Each warp w cooperatively loads 1 sampled cold row via 4 coalesced 128-B/32-B __ldg loads
//     + __shfl_sync unpacking into 17 KB shared memory; then ALL G query heads x ALL nr<=4 MTP rows
//     (= 24 query vectors!) consume each DRAM read ONCE! (6x DRAM reduction + 6x fewer unpacks!)
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v71_attn_cold_h32_multi(tf_q35::Geo geo,
                               const __nv_bfloat16* __restrict__ q_bf16,
                               const tf_q35::Seg* __restrict__ segs,
                               const int* __restrict__ P_dev,
                               int layer,
                               const q35_v71::V71Desc* __restrict__ descs,
                               const q35_v71::V71HeadState* __restrict__ d_hstate,
                               const float* __restrict__ d_ph,
                               const float* __restrict__ d_qx_h,
                               const float* __restrict__ d_mu_dot,
                               const int32_t* __restrict__ d_sel_slot,
                               const uint8_t* __restrict__ d_sel_eps,
                               const float* __restrict__ d_sel_delta_log2,
                               float* __restrict__ part_o,
                               float2* __restrict__ part_ml,
                               int total_slots) {
    using namespace q35_v71;
    const int kvh = blockIdx.x;
    const int sp = blockIdx.y;
    const int tid = threadIdx.x;
    const int g = tid >> 5;
    const int lane = tid & 31;

    const int num_heads = geo.qh;
    const int num_kv_heads = geo.kvh;
    const int G = num_heads / num_kv_heads;
    if (g >= G) return;
    const int qh = kvh * G + g;

    const int live_rows = (P_dev != nullptr && P_dev[2] > 0) ? P_dev[2] : 1;
    const int R_star = d_hstate[kvh].R_star;
    if (sp >= R_star) {
        if (lane == 0) {
            for (int row = 0; row < live_rows; ++row) {
                const size_t slot = (static_cast<size_t>(row) * num_heads + qh) * total_slots + (kHotSplits + sp);
                part_ml[slot] = make_float2(-INFINITY, 0.0f);
            }
        }
        return;
    }

    // 17.0 KB static shared memory: cooperative tile of G unpacked cold rows shared across all G warps!
    __shared__ float smem_c[kMaxG][kRank];
    __shared__ float smem_kh[kMaxG][kH32Blocks][32];
    __shared__ float smem_vh[kMaxG][kH32Blocks][32];
    __shared__ float smem_dl2[kMaxG];

    const V71Desc desc = descs[layer];
    const int32_t* my_slot = d_sel_slot + static_cast<size_t>(kvh) * kMaxSelRows;
    const uint8_t* my_eps  = d_sel_eps  + static_cast<size_t>(kvh) * kMaxSelRows;
    const float*   my_dl2  = d_sel_delta_log2 + static_cast<size_t>(kvh) * kMaxSelRows;

    // BF16 exact cold control path (eta == 0) — ALSO GQA-shared across all G warps!
    if (desc.eta == 0) {
        const Seg sg = segs[0];
        const __nv_bfloat16* kv_buf = reinterpret_cast<const __nv_bfloat16*>(sg.kv);
        const int32_t* p2o = reinterpret_cast<const int32_t*>(desc.pca_to_orig) + static_cast<size_t>(kvh) * desc.max_arch;

        for (int m0 = 0; m0 < live_rows; m0 += 4) {
            const int nr = min(4, live_rows - m0);
            float qv[4][8], m[4], l[4], o[4][8];
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                m[ri] = -INFINITY; l[ri] = 0.0f;
                if (ri < nr) {
                    const size_t rh = static_cast<size_t>(m0 + ri) * num_heads + qh;
                    const __nv_bfloat16* qrow = q_bf16 + rh * kDim;
#pragma unroll
                    for (int blk = 0; blk < 8; ++blk) {
                        qv[ri][blk] = bf_to_f(qrow[blk * 32 + lane]);
                        o[ri][blk] = 0.0f;
                    }
                }
            }
            const int step = G * kColdSplits;
            for (int s_base = sp; s_base < R_star; s_base += step) {
                const int s_my = s_base + g * kColdSplits;
                if (s_my < R_star) {
                    const int pos = __ldg(p2o + __ldg(my_slot + s_my));
                    if (lane == 0) smem_dl2[g] = __ldg(my_dl2 + s_my);
                    const __nv_bfloat16* kptr = kv_buf + kv_row(sg, num_kv_heads, layer, 0, kvh, pos);
                    const __nv_bfloat16* vptr = kv_buf + kv_row(sg, num_kv_heads, layer, 1, kvh, pos);
                    const uint4 kw = *reinterpret_cast<const uint4*>(kptr + lane * 8);
                    const uint4 vw = *reinterpret_cast<const uint4*>(vptr + lane * 8);
                    const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kw);
                    const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vw);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int d = lane * 8 + i;
                        smem_kh[g][d >> 5][d & 31] = bf_to_f(kb[i]);
                        smem_vh[g][d >> 5][d & 31] = bf_to_f(vb[i]);
                    }
                }
                __syncthreads();
                const int tile_n = min(G, (R_star - s_base + kColdSplits - 1) / kColdSplits);
                for (int t = 0; t < tile_n; ++t) {
                    const float dl2 = smem_dl2[t];
                    float kf[8], vf[8];
#pragma unroll
                    for (int blk = 0; blk < 8; ++blk) {
                        kf[blk] = smem_kh[t][blk][lane];
                        vf[blk] = smem_vh[t][blk][lane];
                    }
                    for (int ri = 0; ri < nr; ++ri) {
                        float dot = 0.0f;
#pragma unroll
                        for (int blk = 0; blk < 8; ++blk) dot = fmaf(qv[ri][blk], kf[blk], dot);
                        const float sc = (warp_sum(dot) * kInvSqrtD) * kLog2e + dl2;
                        const float mn = fmaxf(m[ri], sc);
                        const float a = (m[ri] == -INFINITY) ? 0.0f : exp2f(m[ri] - mn);
                        const float p = exp2f(sc - mn);
                        m[ri] = mn; l[ri] = l[ri] * a + p;
#pragma unroll
                        for (int blk = 0; blk < 8; ++blk) o[ri][blk] = fmaf(p, vf[blk], o[ri][blk] * a);
                    }
                }
                __syncthreads();
            }
            for (int ri = 0; ri < nr; ++ri) {
                const size_t rh = static_cast<size_t>(m0 + ri) * num_heads + qh;
                const size_t slot = rh * total_slots + (kHotSplits + sp);
                if (lane == 0) part_ml[slot] = make_float2(m[ri], l[ri]);
#pragma unroll
                for (int blk = 0; blk < 8; ++blk) part_o[slot * kDim + blk * 32 + lane] = o[ri][blk];
            }
        }
        return;
    }

    // H32 Sketch-Residual Bit-Plane Path (planes / full_q4 / q43) — GQA-shared coalesced 128-B loads!
    const int8_t*   c_pca = reinterpret_cast<const int8_t*>(desc.c_pca) + static_cast<size_t>(kvh) * desc.max_arch * kRank;
    const uint32_t* k0_all = reinterpret_cast<const uint32_t*>(desc.h32_k0) + static_cast<size_t>(kvh) * desc.max_arch * 32;
    const int v0_words = desc.xi ? 24 : 32;
    const uint32_t* v0_all = reinterpret_cast<const uint32_t*>(desc.h32_v0) + static_cast<size_t>(kvh) * desc.max_arch * v0_words;
    const __half*   sc_all = reinterpret_cast<const __half*>(desc.h32_scales) + static_cast<size_t>(kvh) * desc.max_arch * 16;
    const uint32_t* k1_all = desc.chi ? (reinterpret_cast<const uint32_t*>(desc.h32_k1) + static_cast<size_t>(kvh) * desc.max_arch * 32) : nullptr;
    const uint32_t* v1_all = desc.chi ? (reinterpret_cast<const uint32_t*>(desc.h32_v1) + static_cast<size_t>(kvh) * desc.max_arch * 32) : nullptr;
    const float* my_vbar = reinterpret_cast<const float*>(desc.v_bar) + static_cast<size_t>(kvh) * kDim;
    const float* my_mu   = reinterpret_cast<const float*>(desc.mu_k) + static_cast<size_t>(kvh) * kDim;
    const __half* my_B   = reinterpret_cast<const __half*>(desc.B_fp16) + static_cast<size_t>(kvh) * kDim * kRank;

    const float* pre_ph  = d_ph     + static_cast<size_t>(kvh) * kMaxUnionR * kMaxG * kRank;
    const float* pre_qxh = d_qx_h   + static_cast<size_t>(kvh) * kMaxUnionR * kMaxG * kDim;
    const float* pre_md  = d_mu_dot + static_cast<size_t>(kvh) * kMaxUnionR * kMaxG;

    // Precompute lane bit indices for 4-bit and 3-bit warp shuffle unpacking
    const int q4_shift = (lane & 7) << 2;
    const int q4_sub   = lane >> 3;
    const int q3_bit   = lane * 3;
    const int q3_wi    = q3_bit >> 5;
    const int q3_sh    = q3_bit & 31;

    for (int m0 = 0; m0 < live_rows; m0 += 4) {
        const int nr = min(4, live_rows - m0);
        float qxh[4][kH32Blocks];
        float ph[4];
        float md[4];
        float m[4], l[4];
        float oh[4][kH32Blocks];

#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            m[ri] = -INFINITY; l[ri] = 0.0f; ph[ri] = 0.0f; md[ri] = 0.0f;
#pragma unroll
            for (int blk = 0; blk < kH32Blocks; ++blk) { qxh[ri][blk] = 0.0f; oh[ri][blk] = 0.0f; }
            if (ri < nr) {
                const int row = m0 + ri;
                if (row < kMaxUnionR) {
                    ph[ri] = pre_ph[(row * kMaxG + g) * kRank + lane];
                    md[ri] = pre_md[row * kMaxG + g];
#pragma unroll
                    for (int blk = 0; blk < kH32Blocks; ++blk) {
                        qxh[ri][blk] = pre_qxh[(row * kMaxG + g) * kDim + blk * 32 + lane];
                    }
                } else {
                    const size_t rh = static_cast<size_t>(row) * num_heads + qh;
                    const __nv_bfloat16* qrow = q_bf16 + rh * kDim;
                    float md_a = 0.0f;
                    float pr_a = 0.0f;
                    for (int blk = 0; blk < kH32Blocks; ++blk) {
                        const int d = blk * 32 + lane;
                        const float xd = bf_to_f(qrow[d]) * kInvSqrtD;
                        md_a = fmaf(xd, my_mu[d], md_a);
                        qxh[ri][blk] = warp_fwht32(xd);
                        for (int l2 = 0; l2 < 32; ++l2) {
                            const float x2 = __shfl_sync(0xffffffffu, xd, l2);
                            pr_a = fmaf(x2, __half2float(my_B[(blk * 32 + l2) * kRank + lane]), pr_a);
                        }
                    }
                    md[ri] = warp_sum(md_a);
                    ph[ri] = pr_a;
                }
            }
        }

        // Cooperative tiled loop: each warp loads & unpacks 1 row into shared memory using 4 coalesced loads!
        const int step = G * kColdSplits;
        for (int s_base = sp; s_base < R_star; s_base += step) {
            const int s_my = s_base + g * kColdSplits;
            if (s_my < R_star) {
                const int pca_slot = __ldg(my_slot + s_my);
                const bool use_fine = (desc.chi != 0) && (__ldg(my_eps + s_my) != 0u);
                if (lane == 0) smem_dl2[g] = __ldg(my_dl2 + s_my);

                // 4 coalesced global transactions across the 32 lanes of warp g!
                smem_c[g][lane] = static_cast<float>(__ldg(c_pca + static_cast<size_t>(pca_slot) * kRank + lane));
                const uint32_t k0_lane = __ldg(k0_all + static_cast<size_t>(pca_slot) * 32 + lane);
                const uint32_t v0_lane = (lane < v0_words) ? __ldg(v0_all + static_cast<size_t>(pca_slot) * v0_words + lane) : 0u;
                const float    sc_lane = (lane < 16) ? __half2float(__ldg(sc_all + static_cast<size_t>(pca_slot) * 16 + lane)) : 0.0f;
                const uint32_t k1_lane = use_fine ? __ldg(k1_all + static_cast<size_t>(pca_slot) * 32 + lane) : 0u;
                const uint32_t v1_lane = use_fine ? __ldg(v1_all + static_cast<size_t>(pca_slot) * 32 + lane) : 0u;

#pragma unroll
                for (int blk = 0; blk < kH32Blocks; ++blk) {
                    const float thK = __shfl_sync(0xffffffffu, sc_lane, blk);
                    const float thV = __shfl_sync(0xffffffffu, sc_lane, 8 + blk);
                    const int src4 = blk * 4 + q4_sub;
                    const uint32_t k0_w = __shfl_sync(0xffffffffu, k0_lane, src4);
                    float bk = static_cast<float>((k0_w >> q4_shift) & 0xFu) - 7.5f;
                    float bv;
                    if (desc.xi == 0) {
                        const uint32_t v0_w = __shfl_sync(0xffffffffu, v0_lane, src4);
                        bv = static_cast<float>((v0_w >> q4_shift) & 0xFu) - 7.5f;
                    } else {
                        const uint32_t vw0 = __shfl_sync(0xffffffffu, v0_lane, blk * 3 + q3_wi);
                        const uint32_t vw1 = __shfl_sync(0xffffffffu, v0_lane, min(23, blk * 3 + q3_wi + 1));
                        uint32_t qv = (vw0 >> q3_sh) & 7u;
                        if (q3_sh > 29) qv |= (vw1 << (32 - q3_sh)) & 7u;
                        bv = static_cast<float>(qv) - 3.5f;
                    }
                    if (use_fine) {
                        const uint32_t k1_w = __shfl_sync(0xffffffffu, k1_lane, src4);
                        const uint32_t v1_w = __shfl_sync(0xffffffffu, v1_lane, src4);
                        bk += (static_cast<float>((k1_w >> q4_shift) & 0xFu) - 7.5f) * 0.0625f;
                        bv += (static_cast<float>((v1_w >> q4_shift) & 0xFu) - 7.5f) * 0.0625f;
                    }
                    smem_kh[g][blk][lane] = thK * bk;
                    smem_vh[g][blk][lane] = thV * bv;
                }
            }
            __syncthreads();

            const int tile_n = min(G, (R_star - s_base + kColdSplits - 1) / kColdSplits);
            for (int t = 0; t < tile_n; ++t) {
                const float c_l = smem_c[t][lane];
                const float dl2 = smem_dl2[t];
                float kh_r[kH32Blocks], vh_r[kH32Blocks];
#pragma unroll
                for (int blk = 0; blk < kH32Blocks; ++blk) {
                    kh_r[blk] = smem_kh[t][blk][lane];
                    vh_r[blk] = smem_vh[t][blk][lane];
                }
                for (int ri = 0; ri < nr; ++ri) {
                    float dot = ph[ri] * c_l;
#pragma unroll
                    for (int blk = 0; blk < kH32Blocks; ++blk) dot = fmaf(qxh[ri][blk], kh_r[blk], dot);
                    const float sc = (md[ri] + warp_sum(dot)) * kLog2e + dl2;
                    const float mn = fmaxf(m[ri], sc);
                    const float a = (m[ri] == -INFINITY) ? 0.0f : exp2f(m[ri] - mn);
                    const float p = exp2f(sc - mn);
                    m[ri] = mn;
                    l[ri] = l[ri] * a + p;
#pragma unroll
                    for (int blk = 0; blk < kH32Blocks; ++blk) oh[ri][blk] = fmaf(p, vh_r[blk], oh[ri][blk] * a);
                }
            }
            __syncthreads();
        }

        // Apply ONE inverse H32 warp butterfly per block at the VERY END + add l * v_bar!
        for (int ri = 0; ri < nr; ++ri) {
            const size_t rh = static_cast<size_t>(m0 + ri) * num_heads + qh;
            const size_t slot = rh * total_slots + (kHotSplits + sp);
            if (lane == 0) part_ml[slot] = make_float2(m[ri], l[ri]);
#pragma unroll
            for (int blk = 0; blk < kH32Blocks; ++blk) {
                const int d = blk * 32 + lane;
                const float v_out = warp_fwht32(oh[ri][blk]) + l[ri] * my_vbar[d];
                part_o[slot * kDim + d] = v_out;
            }
        }
    }
}

// Kernel A3: Exact log2 merge across total_slots (kHotSplits + kColdSplits = 16) -> BF16 OUT.
// Grid: (rows * H_q, 1, 1), Block: 256 threads.
extern "C" __global__ void __launch_bounds__(256)
tf_q35_v71_merge(tf_q35::Geo geo,
                 const int* __restrict__ P_dev,
                 const float* __restrict__ part_o,
                 const float2* __restrict__ part_ml,
                 __nv_bfloat16* __restrict__ out,
                 int total_slots) {
    using namespace q35_v71;
    const size_t rh = blockIdx.x;
    const int row = static_cast<int>(rh / geo.qh);
    if (past_rows(P_dev, row)) return;
    const int d = threadIdx.x;

    float mm = -INFINITY, ll = 0.0f, o = 0.0f;
    for (int s = 0; s < total_slots; ++s) {
        const size_t at = rh * total_slots + s;
        const float2 ml = part_ml[at];
        if (ml.x == -INFINITY) continue;
        const float mn = fmaxf(mm, ml.x);
        const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mn);
        const float b = exp2f(ml.x - mn);
        ll = ll * a + ml.y * b;
        o = fmaf(b, part_o[at * kDim + d], o * a);
        mm = mn;
    }
    out[rh * kDim + d] = __float2bfloat16_rn((ll > 0.0f) ? (o / ll) : 0.0f);
}
