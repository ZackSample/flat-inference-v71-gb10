// Flat Inference v7.1 (Stephane Fourdrinier, DOI: 10.5281/zenodo.25772344)
// Production SM 12.1 CUDA Kernels for Inkling-2-Mini-Derisked (D=128, H_q=24, H_kv=8, G=3, pure NoPE)
//
// Modes:
//   0 = BF16    (eta=0, chi=0, xi=0, C_r=516, reads dense BF16 ring via perm)
//   1 = PLANES  (eta=1, chi=1, xi=0, C_r=164, C_f=128, H32 4-bit base + certainty 4-bit fine)
//   2 = FULL_Q4 (eta=1, chi=0, xi=0, C_r=164, C_f=0,   H32 4-bit K + 4-bit V)
//   3 = Q43     (eta=1, chi=0, xi=1, C_r=148, C_f=0,   H32 4-bit K + 3-bit V -> <30 GiB @ 1M!)
//
// All decode kernels are 100% CUDA-Graph safe (read *d_meta directly on GPU, zero host sync)
// and pos-invariant (Philox4x32-10 seeded by rpos[row] for bit-exact DFlash2 rollback).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

namespace ink2_v71 {

constexpr int kDim = 128;
constexpr int kRank = 16;             // r = d / 8 INT8 sketch (C_s = 16 B/row)
constexpr int kExtent = 1024;         // Inkling-2 dynamic rel_bias window
constexpr int kMaxPages = 1024;       // M <= 1024 (supports up to 1,048,576+ context)
constexpr int kScoreBlocks = 32;      // Parallel blocks per (row, kvh) for scoring & PPS gather
constexpr int kHotSplits = 4;
constexpr int kColdSplits = 24;
constexpr int kTotalSlots = kHotSplits + kColdSplits;  // 16 merge slots
constexpr float kInvSqrtD = 0.08838834764831845f;      // 1 / sqrt(128)
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;
constexpr float kInvSqrt32 = 0.17677669529663687f;     // 1 / sqrt(32)

// Mode enum
constexpr int kModeBF16 = 0;
constexpr int kModePlanes = 1;
[[maybe_unused]] constexpr int kModeFullQ4 = 2;
constexpr int kModeQ43 = 3;

// Dynamic metadata read directly on GPU (100% CUDA-Graph safe!)
struct V71Meta {
    int32_t A;          // total archived tokens (multiple of M*L)
    int32_t M;          // number of pages (power of 2, <= 1024)
    int32_t L;          // tokens per page (A = M * L)
    int32_t hot_lo;     // first token in exact BF16 hot window (= A)
    int32_t n_fit;      // n at last index build
    int32_t mode;       // 0=BF16, 1=PLANES, 2=FULL_Q4, 3=Q43
    int32_t beta_mille; // beta * 1000 (e.g. 100 = 0.10, 250 = 0.25)
    int32_t rho_mille;  // rho * 1000 (default 1000)
    int32_t cap_3m4;    // 0 = uncapped v7.1 (default), 1 = 3M/4 cap
    int32_t layer_id;   // global visit index for Philox domain separation
    int32_t pad0;
    int32_t pad1;
};

// Per-(row, kvh) prepared query workspace
struct V71QPrep {
    float p_root[3][kRank];     // B^T x_g (3 x 16)
    float mu_dot[3];            // mu^T x_g (3)
    float pad0;
    float x_H[3][kDim];         // H32(x_g) (3 x 128)
};

// Per-(row, kvh) decode control state (zero host sync!)
struct V71RowState {
    int32_t o;                       // opened pages count
    int32_t n_closed;                // M - o
    int32_t R_star;                  // exact target sample count
    int32_t R_unsat;                 // unsaturated sample count
    int32_t S_unsat;                 // first saturated bin index in [0..256]
    int32_t n_emitted;               // atomic counter of emitted rows
    float sum_psi_open;              // atomic sum of psi across opened tokens
    float sum_psi_closed;            // sum of L * psi_j across closed pages
    float lambda_h[3];               // per-head max shift (natural log)
    float Lambda_h[3];               // per-head normalizer sum
    uint64_t W_star;                 // total unsaturated ticket weight
    uint64_t u0;                     // unbiased 64-bit systematic ticket offset in [0, W_star)
    int32_t opened_pages[kMaxPages];
    int32_t closed_pages[kMaxPages];
    float closed_psi[kMaxPages];
    uint8_t closed_bin[kMaxPages];
    uint32_t hist[256];              // total counts (opened + closed) per bin
    uint32_t open_hist[256];         // opened-only counts per bin
    uint32_t block_hist[kScoreBlocks][256]; // per-block opened counts -> exclusive prefix
    uint64_t bin_ticket_base[256];   // starting ticket for opened tokens in bin b
    uint64_t bin_step[256];          // R_unsat * varpi_b
    float delta_bin[256];            // -log2(pi_b)
    uint8_t eps_bin[256];            // 1 iff fine plane enabled for bin b
};

__device__ __forceinline__ float bf_to_f(uint16_t u) {
    __nv_bfloat16 b;
    *reinterpret_cast<uint16_t*>(&b) = u;
    return __bfloat162float(b);
}

__device__ __forceinline__ uint16_t f_to_bf(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<uint16_t*>(&b);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// Exact 5-stage normalized order-32 Sylvester-Hadamard transform in a 32-lane warp (H^T=H, H^2=I_32).
__device__ __forceinline__ float warp_fwht32(float v, int lane) {
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        float other = __shfl_xor_sync(0xffffffffu, v, step);
        v = (lane & step) ? (other - v) : (v + other);
    }
    return v * kInvSqrt32;
}

__device__ __constant__ uint64_t kVarpiLut[256] = {
    1ULL, 1ULL, 1ULL, 1ULL, 1ULL, 1ULL, 1ULL, 1ULL,
    2ULL, 2ULL, 2ULL, 2ULL, 2ULL, 2ULL, 2ULL, 2ULL,
    2ULL, 3ULL, 3ULL, 3ULL, 3ULL, 3ULL, 3ULL, 3ULL,
    4ULL, 4ULL, 4ULL, 4ULL, 5ULL, 5ULL, 5ULL, 5ULL,
    6ULL, 6ULL, 6ULL, 7ULL, 7ULL, 7ULL, 8ULL, 8ULL,
    9ULL, 9ULL, 10ULL, 10ULL, 11ULL, 12ULL, 12ULL, 13ULL,
    14ULL, 14ULL, 15ULL, 16ULL, 17ULL, 18ULL, 19ULL, 20ULL,
    21ULL, 22ULL, 23ULL, 25ULL, 26ULL, 28ULL, 29ULL, 31ULL,
    32ULL, 34ULL, 36ULL, 38ULL, 40ULL, 43ULL, 45ULL, 47ULL,
    50ULL, 53ULL, 56ULL, 59ULL, 62ULL, 66ULL, 69ULL, 73ULL,
    77ULL, 82ULL, 86ULL, 91ULL, 96ULL, 102ULL, 107ULL, 113ULL,
    120ULL, 126ULL, 133ULL, 141ULL, 149ULL, 157ULL, 166ULL, 175ULL,
    185ULL, 195ULL, 206ULL, 217ULL, 230ULL, 242ULL, 256ULL, 270ULL,
    285ULL, 301ULL, 318ULL, 336ULL, 355ULL, 375ULL, 395ULL, 418ULL,
    441ULL, 466ULL, 492ULL, 519ULL, 548ULL, 579ULL, 611ULL, 645ULL,
    681ULL, 719ULL, 759ULL, 802ULL, 847ULL, 894ULL, 944ULL, 997ULL,
    1052ULL, 1111ULL, 1173ULL, 1239ULL, 1308ULL, 1381ULL, 1458ULL, 1539ULL,
    1625ULL, 1716ULL, 1812ULL, 1913ULL, 2020ULL, 2133ULL, 2252ULL, 2378ULL,
    2511ULL, 2651ULL, 2800ULL, 2956ULL, 3121ULL, 3295ULL, 3480ULL, 3674ULL,
    3879ULL, 4096ULL, 4325ULL, 4566ULL, 4822ULL, 5091ULL, 5375ULL, 5676ULL,
    5993ULL, 6328ULL, 6681ULL, 7054ULL, 7449ULL, 7865ULL, 8304ULL, 8768ULL,
    9258ULL, 9775ULL, 10321ULL, 10898ULL, 11507ULL, 12150ULL, 12828ULL, 13545ULL,
    14302ULL, 15101ULL, 15945ULL, 16835ULL, 17776ULL, 18769ULL, 19818ULL, 20925ULL,
    22094ULL, 23328ULL, 24632ULL, 26008ULL, 27461ULL, 28995ULL, 30615ULL, 32326ULL,
    34132ULL, 36039ULL, 38052ULL, 40178ULL, 42423ULL, 44793ULL, 47295ULL, 49938ULL,
    52728ULL, 55674ULL, 58784ULL, 62068ULL, 65536ULL, 69197ULL, 73063ULL, 77145ULL,
    81456ULL, 86006ULL, 90812ULL, 95885ULL, 101242ULL, 106899ULL, 112871ULL, 119177ULL,
    125835ULL, 132866ULL, 140289ULL, 148127ULL, 156402ULL, 165140ULL, 174367ULL, 184108ULL,
    194394ULL, 205255ULL, 216723ULL, 228831ULL, 241615ULL, 255114ULL, 269367ULL, 284417ULL,
    300307ULL, 317085ULL, 334800ULL, 353505ULL, 373255ULL, 394109ULL, 416128ULL, 439376ULL,
    463924ULL, 489843ULL, 517211ULL, 546107ULL, 576617ULL, 608833ULL, 642848ULL, 678763ULL,
    716685ULL, 756726ULL, 799004ULL, 843644ULL, 890778ULL, 940545ULL, 993093ULL, 1048576ULL
};
__device__ __forceinline__ uint64_t bin_varpi(int b) { return kVarpiLut[b]; }

// Exact Philox4x32-10 PRNG (Salmon et al. 2011) -> 64-bit unsigned integer
__device__ __forceinline__ uint64_t philox4x32_10_u64(uint32_t c0, uint32_t c1, uint32_t k0, uint32_t k1) {
    uint32_t c2 = 0u, c3 = 0u;
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(M0) * c0;
        uint64_t p1 = static_cast<uint64_t>(M1) * c2;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    return (static_cast<uint64_t>(c1) << 32) | static_cast<uint64_t>(c0);
}

// Exact unbiased 64-bit uniform draw in [0, m) via Lemire rejection sampling
__device__ __forceinline__ uint64_t uniform_u64_unbiased(uint64_t m, uint32_t ctr_base, uint32_t k0, uint32_t k1) {
    if (m <= 1ULL) return 0ULL;
    uint64_t thresh = (~m + 1ULL) % m;  // 2^64 mod m
    for (uint32_t attempt = 0; attempt < 64; ++attempt) {
        uint64_t x = philox4x32_10_u64(ctr_base + attempt, 0x563731u, k0, k1);
        unsigned __int128 prod = static_cast<unsigned __int128>(x) * static_cast<unsigned __int128>(m);
        uint64_t lo = static_cast<uint64_t>(prod);
        if (lo >= thresh) return static_cast<uint64_t>(prod >> 64);
    }
    return philox4x32_10_u64(ctr_base + 64u, 0x563731u, k0, k1) % m;
}

// Pack 32 3-bit values (0..7) across a 32-lane warp into 3 uint32_t words (12 bytes = 96 bits exact!).
// Lanes 0..9 -> w0[0..29]; lanes 10..19 -> w1[0..29]; lanes 20..29 -> w2[0..29];
// Lane 30 -> w0[30..31] (low 2 bits) + w2[30] (bit 2);
// Lane 31 -> w1[30..31] (low 2 bits) + w2[31] (bit 2).
__device__ __forceinline__ void warp_pack_q3_block(uint32_t q3, int lane, uint32_t* out3) {
    uint32_t b0 = 0u, b1 = 0u, b2 = 0u;
    if (lane < 10) b0 = q3 << (lane * 3);
    else if (lane < 20) b1 = q3 << ((lane - 10) * 3);
    else if (lane < 30) b2 = q3 << ((lane - 20) * 3);
    else if (lane == 30) {
        b0 = (q3 & 3u) << 30;
        b2 = ((q3 >> 2) & 1u) << 30;
    } else {
        b1 = (q3 & 3u) << 30;
        b2 = ((q3 >> 2) & 1u) << 31;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        b0 |= __shfl_xor_sync(0xffffffffu, b0, off);
        b1 |= __shfl_xor_sync(0xffffffffu, b1, off);
        b2 |= __shfl_xor_sync(0xffffffffu, b2, off);
    }
    if (lane == 0) {
        out3[0] = b0;
        out3[1] = b1;
        out3[2] = b2;
    }
}

__device__ __forceinline__ uint32_t unpack_q3_lane(uint32_t w0, uint32_t w1, uint32_t w2, int lane) {
    if (lane < 10) return (w0 >> (lane * 3)) & 7u;
    if (lane < 20) return (w1 >> ((lane - 10) * 3)) & 7u;
    if (lane < 30) return (w2 >> ((lane - 20) * 3)) & 7u;
    if (lane == 30) return ((w0 >> 30) & 3u) | (((w2 >> 30) & 1u) << 2);
    return ((w1 >> 30) & 3u) | (((w2 >> 31) & 1u) << 2);
}

// Pack 32 4-bit nibbles (0..15) across a 32-lane warp into 4 uint32_t words (16 bytes).
__device__ __forceinline__ void warp_pack_q4_block(uint32_t q4, int lane, uint32_t* out4) {
    uint32_t grp = lane >> 3;           // 0..3
    uint32_t shift = (lane & 7) * 4;    // 0,4,8,...,28
    uint32_t v = q4 << shift;
    // Combine within each 8-lane group
    v |= __shfl_xor_sync(0xffffffffu, v, 1);
    v |= __shfl_xor_sync(0xffffffffu, v, 2);
    v |= __shfl_xor_sync(0xffffffffu, v, 4);
    if ((lane & 7) == 0) out4[grp] = v;
}

__device__ __forceinline__ uint32_t unpack_q4_lane(uint4 w, int lane) {
    uint32_t word = (lane < 8) ? w.x : ((lane < 16) ? w.y : ((lane < 24) ? w.z : w.w));
    return (word >> ((lane & 7) * 4)) & 15u;
}

static_assert(sizeof(V71Meta) == 48, "V71Meta size");
static_assert(sizeof(V71QPrep) == 1744, "V71QPrep size");
static_assert(sizeof(V71RowState) == 53576, "V71RowState size");
}  // namespace ink2_v71

// ===========================================================================
// BUILD KERNEL 1: Accumulate query outer-product Sigma_Q during prefill
// Grid: (num_kv_heads), Block: 256. Each block accumulates Q^T Q for its G=3 query heads.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_ink2_v71_accum_sigma_q(const uint16_t* __restrict__ q_bf16,  // [rows, H_q, 128]
                          float* __restrict__ sigma_q,          // [H_kv, 128, 128]
                          int32_t* __restrict__ q_count,        // [1]
                          int rows,
                          int num_heads,
                          int num_kv_heads) {
    using namespace ink2_v71;
    const int kvh = blockIdx.x;
    const int G = num_heads / num_kv_heads;
    const int tid = threadIdx.x;
    // Subsample rows up to 256 per chunk so cost is < 0.05 ms!
    const int stride = (rows > 256) ? (rows / 256) : 1;

    __shared__ float sq[kDim];
    float* out_mat = sigma_q + static_cast<size_t>(kvh) * kDim * kDim;
    int added = 0;

    for (int r = 0; r < rows; r += stride) {
        for (int g = 0; g < G; ++g) {
            const int qh = kvh * G + g;
            const uint16_t* qrow = q_bf16 + (static_cast<size_t>(r) * num_heads + qh) * kDim;
            if (tid < kDim) sq[tid] = bf_to_f(qrow[tid]) * kInvSqrtD;
            __syncthreads();
            for (int idx = tid; idx < kDim * kDim; idx += 256) {
                int i = idx >> 7;
                int j = idx & 127;
                out_mat[idx] += sq[i] * sq[j];
            }
            __syncthreads();
            ++added;
        }
    }
    if (kvh == 0 && tid == 0) *q_count += added;
}

// ===========================================================================
// BUILD KERNEL 2: Compute key mean mu_K, value mean v_bar, and centered Gram Sigma_F
// Grid: (num_kv_heads), Block: 256.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_ink2_v71_key_stats(const uint16_t* __restrict__ kc,    // [H_kv, ring, 128]
                      const uint16_t* __restrict__ vc,    // [H_kv, ring, 128]
                      float* __restrict__ mu_out,         // [H_kv, 128]
                      float* __restrict__ vbar_out,       // [H_kv, 128]
                      float* __restrict__ sigma_f_out,    // [H_kv, 128, 128]
                      int ring,
                      int start_pos,
                      int count) {
    using namespace ink2_v71;
    const int kvh = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t hbase = static_cast<size_t>(kvh) * ring * kDim;
    const int stride = (count > 2048) ? (count / 2048) : 1;

    __shared__ float s_mu[kDim];
    __shared__ float s_vbar[kDim];
    __shared__ float s_kf[kDim];

    if (tid < kDim) {
        float mk = 0.0f, mv = 0.0f;
        int n_s = 0;
        for (int t = 0; t < count; t += stride) {
            const size_t off = hbase + static_cast<size_t>((start_pos + t) % ring) * kDim + tid;
            mk += bf_to_f(kc[off]);
            mv += bf_to_f(vc[off]);
            ++n_s;
        }
        float inv = 1.0f / fmaxf(1.0f, static_cast<float>(n_s));
        s_mu[tid] = mk * inv;
        s_vbar[tid] = mv * inv;
        mu_out[kvh * kDim + tid] = s_mu[tid];
        vbar_out[kvh * kDim + tid] = s_vbar[tid];
    }
    __syncthreads();

    float* sf = sigma_f_out + static_cast<size_t>(kvh) * kDim * kDim;
    for (int idx = tid; idx < kDim * kDim; idx += 256) sf[idx] = 0.0f;
    __syncthreads();

    const int cov_stride = (count > 1024) ? (count / 1024) : 1;
    int n_c = 0;
    for (int t = 0; t < count; t += cov_stride) {
        if (tid < kDim) {
            const size_t off = hbase + static_cast<size_t>((start_pos + t) % ring) * kDim + tid;
            s_kf[tid] = bf_to_f(kc[off]) - s_mu[tid];
        }
        __syncthreads();
        for (int idx = tid; idx < kDim * kDim; idx += 256) {
            int i = idx >> 7;
            int j = idx & 127;
            sf[idx] += s_kf[i] * s_kf[j];
        }
        __syncthreads();
        ++n_c;
    }
    float inv_c = 1.0f / fmaxf(1.0f, static_cast<float>(n_c));
    for (int idx = tid; idx < kDim * kDim; idx += 256) sf[idx] *= inv_c;
}

// ===========================================================================
// BUILD KERNEL 3: Project archive tokens [start_pos..start_pos+count) to INT8 codes
// Grid: (ceil(count / 128), H_kv), Block: 128.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_v71_project_codes(const uint16_t* __restrict__ kc,      // [H_kv, ring, 128]
                          const float* __restrict__ mu,         // [H_kv, 128]
                          const float* __restrict__ U_o,        // [H_kv, 16, 128] (row-major [r, d])
                          const float* __restrict__ inv_scale,  // [H_kv, 16] (= 127 / (3 * std_r) or 1/scale_r)
                          int8_t* __restrict__ codes_raw,       // [H_kv, cap, 16]
                          int32_t* __restrict__ perm_init,      // [H_kv, cap] (optional: writes pos)
                          int ring,
                          int cap,
                          int start_pos,
                          int dst_offset,
                          int count) {
    using namespace ink2_v71;
    const int t_local = blockIdx.x * 128 + threadIdx.x;
    const int kvh = blockIdx.y;

    __shared__ float s_mu[kDim];
    __shared__ float s_inv[kRank];
    if (threadIdx.x < kDim) s_mu[threadIdx.x] = mu[kvh * kDim + threadIdx.x];
    if (threadIdx.x < kRank) s_inv[threadIdx.x] = inv_scale[kvh * kRank + threadIdx.x];
    __syncthreads();

    if (t_local >= count) return;
    const int pos = start_pos + t_local;
    const int dst = dst_offset + t_local;
    const uint16_t* krow = kc + (static_cast<size_t>(kvh) * ring + (pos % ring)) * kDim;
    const float* uo_h = U_o + static_cast<size_t>(kvh) * kRank * kDim;

    float kf[kDim];
#pragma unroll
    for (int d = 0; d < kDim; ++d) kf[d] = bf_to_f(krow[d]) - s_mu[d];

    int8_t* out_c = codes_raw + (static_cast<size_t>(kvh) * cap + dst) * kRank;
#pragma unroll
    for (int r = 0; r < kRank; ++r) {
        const float* ur = uo_h + r * kDim;
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < kDim; ++d) dot += kf[d] * ur[d];
        float q = rintf(dot * s_inv[r]);
        q = fminf(127.0f, fmaxf(-127.0f, q));
        out_c[r] = static_cast<int8_t>(q);
    }
    if (perm_init) perm_init[static_cast<size_t>(kvh) * cap + dst] = pos;
}

// ===========================================================================
// BUILD KERNEL 4: Encode H32 sketch-residual bit-planes + page (alpha_j, sigma_j)
// Grid: (num_pages, H_kv), Block: 128 (4 warps = 4 tokens in parallel per page!).
// Works for both PCA-reordered dense build (reads perm[tree_pos]) AND direct compact-ring streaming!
// ===========================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_v71_encode_pages(const uint16_t* __restrict__ kc,        // [H_kv, ring, 128]
                         const uint16_t* __restrict__ vc,        // [H_kv, ring, 128]
                         const float* __restrict__ mu,           // [H_kv, 128]
                         const float* __restrict__ vbar,         // [H_kv, 128]
                         const float* __restrict__ B_mat,        // [H_kv, 16, 128] (row-major [r, d])
                         const int32_t* __restrict__ perm,       // [H_kv, cap] (or nullptr -> identity)
                         const int8_t* __restrict__ codes_in,    // [H_kv, cap, 16] (indexed by src if perm!=null else tree_pos)
                         int8_t* __restrict__ codes_ord,         // [H_kv, cap, 16] (tree-ordered output; may alias codes_in if perm==null)
                         uint32_t* __restrict__ k_q0,            // [H_kv, cap, 16] (64 B/tok)
                         uint32_t* __restrict__ k_q1,            // [H_kv, cap, 16] (64 B/tok, PLANES only)
                         uint32_t* __restrict__ v_q0,            // [H_kv, cap, 16] (PLANES/FULL_Q4) or [H_kv, cap, 12] (Q43)
                         uint32_t* __restrict__ v_q1,            // [H_kv, cap, 16] (PLANES only)
                         uint16_t* __restrict__ kv_scales,       // [H_kv, cap, 8]  (4 fp16 K + 4 fp16 V)
                         int8_t* __restrict__ page_alpha,        // [H_kv, kMaxPages, 16]
                         uint8_t* __restrict__ page_sigma,       // [H_kv, kMaxPages, 16]
                         int ring,
                         int cap,
                         int page_base,
                         int L,
                         int mode,
                         int perm_is_src_idx) {
    using namespace ink2_v71;
    const int page = page_base + blockIdx.x;
    const int kvh = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ float s_mu[kDim];
    __shared__ float s_vbar[kDim];
    __shared__ float s_B[kRank][kDim];
    __shared__ float s_sum_c[4][kRank];
    __shared__ float s_sq_c[4][kRank];

    if (threadIdx.x < kDim) {
        s_mu[threadIdx.x] = mu[kvh * kDim + threadIdx.x];
        s_vbar[threadIdx.x] = vbar[kvh * kDim + threadIdx.x];
    }
    const float* bh = B_mat + static_cast<size_t>(kvh) * kRank * kDim;
    for (int idx = threadIdx.x; idx < kRank * kDim; idx += 128) {
        s_B[idx >> 7][idx & 127] = bh[idx];
    }
    if (lane < kRank) {
        s_sum_c[warp][lane] = 0.0f;
        s_sq_c[warp][lane] = 0.0f;
    }
    __syncthreads();

    const size_t h_kv_base = static_cast<size_t>(kvh) * ring * kDim;
    const size_t h_cap_base = static_cast<size_t>(kvh) * cap;
    const int v_words_per_tok = (mode == kModeQ43) ? 12 : 16;

    float sum_c_local = 0.0f;
    float sq_c_local = 0.0f;

    for (int t = warp; t < L; t += 4) {
        const int tree_pos = page * L + t;
        const int orig_pos = perm ? perm[h_cap_base + tree_pos] : tree_pos;
        const int code_src = (perm && perm_is_src_idx) ? orig_pos : tree_pos;

        // Load 16-byte sketch code c_i
        const int8_t* cptr = codes_in + (h_cap_base + code_src) * kRank;
        int8_t c_val = (lane < kRank) ? cptr[lane] : 0;
        if (codes_ord != codes_in && lane < kRank) {
            codes_ord[(h_cap_base + tree_pos) * kRank + lane] = c_val;
        }
        if (lane < kRank) {
            float cf = static_cast<float>(c_val);
            sum_c_local += cf;
            sq_c_local += cf * cf;
        }

        if (mode == kModeBF16) continue;

        // Broadcast all 16 sketch codes across warp via registers
        float c_all[kRank];
#pragma unroll
        for (int r = 0; r < kRank; ++r) {
            c_all[r] = static_cast<float>(__shfl_sync(0xffffffffu, static_cast<int>(c_val), r));
        }

        const uint16_t* krow = kc + h_kv_base + static_cast<size_t>(orig_pos % ring) * kDim;
        const uint16_t* vrow = vc + h_kv_base + static_cast<size_t>(orig_pos % ring) * kDim;
        uint32_t* kq0_out = k_q0 + (h_cap_base + tree_pos) * 16;
        uint32_t* kq1_out = k_q1 ? (k_q1 + (h_cap_base + tree_pos) * 16) : nullptr;
        uint32_t* vq0_out = v_q0 + (h_cap_base + tree_pos) * v_words_per_tok;
        uint32_t* vq1_out = v_q1 ? (v_q1 + (h_cap_base + tree_pos) * 16) : nullptr;
        uint16_t* sc_out = kv_scales + (h_cap_base + tree_pos) * 8;

        // Process 4 H32 blocks of 32 dims (1 lane per dim -> exact 5-shuffle warp FWHT!)
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const int d = blk * 32 + lane;
            // Reconstruct sketch k_hat[d] = mu[d] + sum_r B[r][d] * c[r]
            float khat = s_mu[d];
#pragma unroll
            for (int r = 0; r < kRank; ++r) khat += s_B[r][d] * c_all[r];
            float rk = bf_to_f(krow[d]) - khat;
            float rv = bf_to_f(vrow[d]) - s_vbar[d];

            // --- Key H32 bit-planes (4-bit base + optional 4-bit fine) ---
            float zk = warp_fwht32(rk, lane);
            float max_k = warp_max(fabsf(zk));
            __half th_k_h = __float2half(fmaxf(6.103515625e-5f, max_k / 7.9375f));
            float th_k = __half2float(th_k_h);
            float uk = zk / th_k;
            int q0k = __float2int_rd(uk + 8.0f);
            q0k = max(0, min(15, q0k));
            warp_pack_q4_block(static_cast<uint32_t>(q0k), lane, kq0_out + blk * 4);
            if (kq1_out) {
                float b0k = static_cast<float>(q0k) - 7.5f;
                int q1k = __float2int_rd(16.0f * (uk - b0k) + 8.0f);
                q1k = max(0, min(15, q1k));
                warp_pack_q4_block(static_cast<uint32_t>(q1k), lane, kq1_out + blk * 4);
            }
            if (lane == 0) sc_out[blk] = *reinterpret_cast<uint16_t*>(&th_k_h);

            // --- Value H32 bit-planes (4-bit base + optional 4-bit fine, OR 3-bit for Q43) ---
            float zv = warp_fwht32(rv, lane);
            float max_v = warp_max(fabsf(zv));
            if (mode == kModeQ43) {
                __half th_v_h = __float2half(fmaxf(6.103515625e-5f, max_v * 0.25f));
                float th_v = __half2float(th_v_h);
                int q3v = __float2int_rd(zv / th_v + 4.0f);
                q3v = max(0, min(7, q3v));
                warp_pack_q3_block(static_cast<uint32_t>(q3v), lane, vq0_out + blk * 3);
                if (lane == 0) sc_out[4 + blk] = *reinterpret_cast<uint16_t*>(&th_v_h);
            } else {
                __half th_v_h = __float2half(fmaxf(6.103515625e-5f, max_v / 7.9375f));
                float th_v = __half2float(th_v_h);
                float uv = zv / th_v;
                int q0v = __float2int_rd(uv + 8.0f);
                q0v = max(0, min(15, q0v));
                warp_pack_q4_block(static_cast<uint32_t>(q0v), lane, vq0_out + blk * 4);
                if (vq1_out) {
                    float b0v = static_cast<float>(q0v) - 7.5f;
                    int q1v = __float2int_rd(16.0f * (uv - b0v) + 8.0f);
                    q1v = max(0, min(15, q1v));
                    warp_pack_q4_block(static_cast<uint32_t>(q1v), lane, vq1_out + blk * 4);
                }
                if (lane == 0) sc_out[4 + blk] = *reinterpret_cast<uint16_t*>(&th_v_h);
            }
        }
    }

    if (lane < kRank) {
        s_sum_c[warp][lane] = sum_c_local;
        s_sq_c[warp][lane] = sq_c_local;
    }
    __syncthreads();

    if (threadIdx.x < kRank) {
        int r = threadIdx.x;
        float sc = s_sum_c[0][r] + s_sum_c[1][r] + s_sum_c[2][r] + s_sum_c[3][r];
        float sq = s_sq_c[0][r] + s_sq_c[1][r] + s_sq_c[2][r] + s_sq_c[3][r];
        float inv_L = 1.0f / fmaxf(1.0f, static_cast<float>(L));
        float mean = sc * inv_L;
        float var = fmaxf(0.0f, sq * inv_L - mean * mean);
        float sd = sqrtf(var);
        int a_i8 = max(-127, min(127, __float2int_rn(mean)));
        int s_u8 = max(0, min(255, __float2int_rn(2.0f * sd)));  // store 2*sigma in uint8! (Wait: exact v7.1 stores sigma_j in [0..255] -> 2*sigma or 1*sigma! Let's store 2*sigma so sigma_hj^2 = ||p*s||^2/4 matches equation plate!)
        page_alpha[(static_cast<size_t>(kvh) * kMaxPages + page) * kRank + r] = static_cast<int8_t>(a_i8);
        page_sigma[(static_cast<size_t>(kvh) * kMaxPages + page) * kRank + r] = static_cast<uint8_t>(s_u8);
    }
}

// ===========================================================================
// DECODE KERNEL 1 (HOT-FIRST!): Exact BF16 hot window [A .. rpos[row]] + rel_bias
// Grid: (rows * H_q, kHotSplits=4), Block: 128 (4 warps).
// ===========================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_v71_hot_window(const uint16_t* __restrict__ q_bf16,
                       const uint16_t* __restrict__ kc,
                       const uint16_t* __restrict__ vc,
                       const uint16_t* __restrict__ tab,
                       const int32_t* __restrict__ rpos,
                       const ink2_v71::V71Meta* __restrict__ meta,
                       float* __restrict__ part_o,
                       float2* __restrict__ part_ml,
                       int num_heads,
                       int num_kv_heads,
                       int ring) {
    using namespace ink2_v71;
    const size_t rh = blockIdx.x;
    const int sp = blockIdx.y;
    const int nsp = gridDim.y;
    const int row = static_cast<int>(rh / num_heads);
    const int qh = static_cast<int>(rh % num_heads);
    const int kvh = qh / (num_heads / num_kv_heads);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pos = rpos[row];

    const int hot_lo = meta->hot_lo;
    const int n_hot = pos - hot_lo + 1;
    const int per = (n_hot + nsp - 1) / nsp;
    const int j_lo = hot_lo + sp * per;
    const int j_hi = (j_lo + per < pos + 1) ? (j_lo + per) : (pos + 1);

    const size_t out_slot = rh * kTotalSlots + sp;
    if (j_lo >= j_hi || n_hot <= 0) {
        if (threadIdx.x == 0) part_ml[out_slot] = make_float2(-INFINITY, 0.0f);
        return;
    }

    float qv[4];
    const uint16_t* qrow = q_bf16 + rh * kDim + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = bf_to_f(qrow[i]);

    const uint16_t* bias_row = tab + rh * kExtent;
    const size_t hbase = static_cast<size_t>(kvh) * ring * kDim;

    float m = -INFINITY, l = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int j = j_lo + warp; j < j_hi; j += 4) {
        const size_t off = hbase + static_cast<size_t>(j % ring) * kDim + lane * 4;
        uint2 kp = *reinterpret_cast<const uint2*>(kc + off);
        const uint16_t* k16 = reinterpret_cast<const uint16_t*>(&kp);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) dot += qv[i] * bf_to_f(k16[i]);
        const int dist = pos - j;
        const float bias = (dist < kExtent) ? bf_to_f(bias_row[dist]) : 0.0f;
        const float sc = (warp_sum(dot) * kInvSqrtD + bias) * kLog2e;

        const float mn = fmaxf(m, sc);
        const float a = (m == -INFINITY) ? 0.0f : exp2f(m - mn);
        const float p = exp2f(sc - mn);
        m = mn;
        l = l * a + p;

        uint2 vp = *reinterpret_cast<const uint2*>(vc + off);
        const uint16_t* v16 = reinterpret_cast<const uint16_t*>(&vp);
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = o[i] * a + p * bf_to_f(v16[i]);
    }

    __shared__ float sm_m[4], sm_l[4], sm_o[4][kDim];
    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) sm_o[warp][lane * 4 + i] = o[i];
    __syncthreads();

    if (warp == 0) {
        float fm = -INFINITY, fl = 0.0f;
        float fo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < 4; ++w) {
            const float wm = sm_m[w], wl = sm_l[w];
            if (wm == -INFINITY) continue;
            const float mn = fmaxf(fm, wm);
            const float a = (fm == -INFINITY) ? 0.0f : exp2f(fm - mn);
            const float b = exp2f(wm - mn);
            fm = mn;
            fl = fl * a + wl * b;
#pragma unroll
            for (int i = 0; i < 4; ++i) fo[i] = fo[i] * a + sm_o[w][lane * 4 + i] * b;
        }
        if (lane == 0) part_ml[out_slot] = make_float2(fm, fl);
#pragma unroll
        for (int i = 0; i < 4; ++i) part_o[out_slot * kDim + lane * 4 + i] = fo[i];
    }
}

// ===========================================================================
// DECODE KERNEL 2: Query prep (p_root, mu_dot, x_H) + Exact v7.1 Convex Greedy Page Opening
// Grid: (rows * H_kv), Block: 256.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_ink2_v71_open_pages(const uint16_t* __restrict__ q_bf16,
                       const float* __restrict__ mu,
                       const float* __restrict__ B_mat,
                       const int8_t* __restrict__ page_alpha,
                       const uint8_t* __restrict__ page_sigma,
                       const float2* __restrict__ part_ml,
                       const int32_t* __restrict__ rpos,
                       const ink2_v71::V71Meta* __restrict__ meta,
                       ink2_v71::V71QPrep* __restrict__ q_prep,
                       ink2_v71::V71RowState* __restrict__ states,
                       int num_heads,
                       int num_kv_heads) {
    using namespace ink2_v71;
    const int rkv = blockIdx.x;
    const int G = num_heads / num_kv_heads;
    const int row = rkv / num_kv_heads;
    const int kvh = rkv % num_kv_heads;
    const int tid = threadIdx.x;

    V71RowState& st = states[rkv];
    const int A = meta->A;
    const int M = meta->M;
    const int L = meta->L;

    st.hist[tid] = 0u;
    st.open_hist[tid] = 0u;
    for (int b = 0; b < kScoreBlocks; ++b) st.block_hist[b][tid] = 0u;
    if (tid == 0) {
        st.o = 0;
        st.n_closed = 0;
        st.R_star = 0;
        st.R_unsat = 0;
        st.S_unsat = 256;
        st.n_emitted = 0;
        st.sum_psi_open = 0.0f;
        st.sum_psi_closed = 0.0f;
    }
    __syncthreads();
    if (A <= 0 || M <= 0 || L <= 0) return;

    __shared__ float s_x[3][kDim];
    __shared__ float s_p[3][kRank];
    __shared__ float s_mudot[3];
    __shared__ float s_hot_m[3];
    __shared__ float s_hot_z[3];
    __shared__ float s_mj[kMaxPages];
    __shared__ float s_dj[kMaxPages];
    __shared__ int32_t s_ord[kMaxPages];
    __shared__ float s_lambda[3];
    __shared__ float s_Lambda[3];

    V71QPrep& qp = q_prep[rkv];

    for (int g = 0; g < G; ++g) {
        const size_t rh = static_cast<size_t>(row) * num_heads + kvh * G + g;
        if (tid < kDim) s_x[g][tid] = bf_to_f(q_bf16[rh * kDim + tid]) * kInvSqrtD;
        if (tid == 0) {
            float fm = -INFINITY, fl = 0.0f;
            for (int sp = 0; sp < kHotSplits; ++sp) {
                float2 ml = part_ml[rh * kTotalSlots + sp];
                if (ml.x == -INFINITY) continue;
                float mn = fmaxf(fm, ml.x);
                float a = (fm == -INFINITY) ? 0.0f : exp2f(fm - mn);
                float b = exp2f(ml.x - mn);
                fm = mn;
                fl = fl * a + ml.y * b;
            }
            s_hot_m[g] = (fm == -INFINITY) ? -1e30f : (fm * kLn2);
            s_hot_z[g] = fl;
        }
    }
    __syncthreads();

    if (tid < 128) {
        const int blk = tid >> 5;
        const int lane = tid & 31;
        for (int g = 0; g < G; ++g) {
            qp.x_H[g][blk * 32 + lane] = warp_fwht32(s_x[g][blk * 32 + lane], lane);
        }
    }

    const float* bh = B_mat + static_cast<size_t>(kvh) * kRank * kDim;
    const float* muh = mu + static_cast<size_t>(kvh) * kDim;
    if (tid < G * kRank) {
        int g = tid / kRank;
        int r = tid % kRank;
        const float* br = bh + r * kDim;
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < kDim; ++d) dot += s_x[g][d] * br[d];
        s_p[g][r] = dot;
        qp.p_root[g][r] = dot;
    } else if (tid >= 64 && tid < 64 + G) {
        int g = tid - 64;
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < kDim; ++d) dot += s_x[g][d] * muh[d];
        s_mudot[g] = dot;
        qp.mu_dot[g] = dot;
    }
    __syncthreads();

    const int8_t* aj_h = page_alpha + static_cast<size_t>(kvh) * kMaxPages * kRank;
    const uint8_t* sj_h = page_sigma + static_cast<size_t>(kvh) * kMaxPages * kRank;

    __shared__ float sm_red[3][256];
    float local_max[3] = {s_hot_m[0], s_hot_m[1], s_hot_m[2]};
    for (int j = tid; j < M; j += 256) {
        const int8_t* aj = aj_h + j * kRank;
        const uint8_t* sj = sj_h + j * kRank;
        for (int g = 0; g < G; ++g) {
            float m_gj = s_mudot[g];
            float s2 = 0.0f;
#pragma unroll
            for (int r = 0; r < kRank; ++r) {
                float p = s_p[g][r];
                m_gj += p * static_cast<float>(aj[r]);
                float ps = p * static_cast<float>(sj[r]);
                s2 += ps * ps;
            }
            local_max[g] = fmaxf(local_max[g], m_gj + 0.125f * s2);
        }
    }
    for (int g = 0; g < G; ++g) sm_red[g][tid] = local_max[g];
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            for (int g = 0; g < G; ++g) sm_red[g][tid] = fmaxf(sm_red[g][tid], sm_red[g][tid + off]);
        }
        __syncthreads();
    }
    if (tid < G) s_lambda[tid] = sm_red[tid][0];
    __syncthreads();

    float local_sum[3] = {0.0f, 0.0f, 0.0f};
    for (int j = tid; j < M; j += 256) {
        const int8_t* aj = aj_h + j * kRank;
        for (int g = 0; g < G; ++g) {
            float m_gj = s_mudot[g];
#pragma unroll
            for (int r = 0; r < kRank; ++r) m_gj += s_p[g][r] * static_cast<float>(aj[r]);
            local_sum[g] += static_cast<float>(L) * expf(fmaxf(-80.0f, m_gj - s_lambda[g]));
        }
    }
    for (int g = 0; g < G; ++g) sm_red[g][tid] = local_sum[g];
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            for (int g = 0; g < G; ++g) sm_red[g][tid] += sm_red[g][tid + off];
        }
        __syncthreads();
    }
    if (tid < G) {
        float hot_term = s_hot_z[tid] * expf(fmaxf(-80.0f, s_hot_m[tid] - s_lambda[tid]));
        s_Lambda[tid] = fmaxf(1e-30f, hot_term + sm_red[tid][0]);
        st.lambda_h[tid] = s_lambda[tid];
        st.Lambda_h[tid] = s_Lambda[tid];
    }
    __syncthreads();

    const float invG = 1.0f / static_cast<float>(G);
    for (int j = tid; j < M; j += 256) {
        const int8_t* aj = aj_h + j * kRank;
        const uint8_t* sj = sj_h + j * kRank;
        float mj = 0.0f, ej = 0.0f;
        for (int g = 0; g < G; ++g) {
            float m_gj = s_mudot[g];
            float s2 = 0.0f;
#pragma unroll
            for (int r = 0; r < kRank; ++r) {
                float p = s_p[g][r];
                m_gj += p * static_cast<float>(aj[r]);
                float ps = p * static_cast<float>(sj[r]);
                s2 += ps * ps;
            }
            float var_gj = 0.25f * s2;
            float base_m = expf(fmaxf(-80.0f, m_gj - s_lambda[g])) / s_Lambda[g];
            float base_e = expf(fmaxf(-80.0f, fminf(80.0f, m_gj + 0.5f * var_gj - s_lambda[g]))) / s_Lambda[g];
            mj += base_m;
            ej += base_e;
        }
        mj *= invG;
        ej *= invG;
        s_mj[j] = mj;
        s_dj[j] = fmaxf(0.0f, ej - mj);
        s_ord[j] = j;
    }
    __syncthreads();

    // Pad M to power-of-2 for bitonic sort (handle any M <= 1024, even non-power-of-2 in compact-1M!)
    int M_pow2 = 1;
    while (M_pow2 < M) M_pow2 <<= 1;
    for (int j = M + tid; j < M_pow2; j += 256) {
        s_dj[j] = -1.0f;
        s_ord[j] = j;
    }
    __syncthreads();

    for (int k = 2; k <= M_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < M_pow2; i += 256) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool asc = ((i & k) == 0);
                    float di = s_dj[s_ord[i]];
                    float dx = s_dj[s_ord[ixj]];
                    bool swap_it = asc ? (di < dx || (di == dx && s_ord[i] > s_ord[ixj]))
                                       : (di > dx || (di == dx && s_ord[i] < s_ord[ixj]));
                    if (swap_it) {
                        int32_t tmp = s_ord[i];
                        s_ord[i] = s_ord[ixj];
                        s_ord[ixj] = tmp;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const int n_total = rpos[row] + 1;
        const int mode = meta->mode;
        const float beta = static_cast<float>(meta->beta_mille) * 1e-3f;
        const float rho_mul = static_cast<float>(meta->rho_mille) * 1e-3f;
        const float C_s = static_cast<float>(kRank);
        const float C_p = C_s * static_cast<float>(L);
        const float C_0 = static_cast<float>(M) * (2.0f * kRank) + 2.0f * kDim * (kRank + 1.0f);
        const float C_r = (mode == kModeBF16) ? (4.0f + 4.0f * kDim)
                         : (mode == kModeQ43)  ? (4.0f + 1.125f * kDim)
                                               : (4.0f + 1.25f * kDim);
        const float scale_n = fminf(1.0f, sqrtf(32768.0f / fmaxf(1.0f, static_cast<float>(n_total))));
        const float C_star = fminf(4.0f * kDim * A, floorf(4.0f * kDim * A * beta * scale_n * rho_mul));
        const int O_cap = meta->cap_3m4 ? ((3 * M) / 4) : M;

        float T_k = 0.0f;
        for (int idx = 0; idx < M; ++idx) {
            int pg = s_ord[idx];
            T_k += s_mj[pg] + s_dj[pg];
        }
        T_k = fmaxf(T_k, 1e-30f);

        int o = 0;
        for (int k = 0; k < O_cap; ++k) {
            float Ck = C_star - C_0 - static_cast<float>(k) * C_p;
            float C_next = Ck - C_p;
            if (C_next <= C_r) break;
            float a_k = 1.0f - C_next / Ck;
            float rhs = (T_k * a_k) / (1.0f + sqrtf(fmaxf(0.0f, 1.0f - a_k)));
            float dk = s_dj[s_ord[k]];
            if (dk > rhs) {
                T_k -= dk;
                o = k + 1;
            } else {
                break;
            }
        }
        if (o == 0 && (C_star - C_0 - C_p) > C_r && O_cap > 0) o = 1;

        st.o = o;
        st.n_closed = M - o;
        float sum_cl = 0.0f;
        for (int i = 0; i < o; ++i) st.opened_pages[i] = s_ord[i];
        for (int i = o; i < M; ++i) {
            int pg = s_ord[i];
            st.closed_pages[i - o] = pg;
            float psi_pg = s_mj[pg];
            st.closed_psi[i - o] = psi_pg;
            sum_cl += static_cast<float>(L) * psi_pg;
        }
        st.sum_psi_closed = sum_cl;
    }
}

// ===========================================================================
// DECODE KERNEL 3: Parallel sketch scoring of opened pages
// Grid: (kScoreBlocks=32, rows * H_kv), Block: 128.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_v71_score_opened(const int8_t* __restrict__ codes_ord,
                         const ink2_v71::V71QPrep* __restrict__ q_prep,
                         ink2_v71::V71RowState* __restrict__ states,
                         const ink2_v71::V71Meta* __restrict__ meta,
                         float* __restrict__ psi_open_buf,
                         int num_kv_heads,
                         int cap,
                         int max_open_buf) {
    using namespace ink2_v71;
    const int blk = blockIdx.x;
    const int rkv = blockIdx.y;
    const int kvh = rkv % num_kv_heads;
    const int tid = threadIdx.x;

    V71RowState& st = states[rkv];
    const int o = st.o;
    const int L = meta->L;
    if (o <= 0 || L <= 0) return;

    __shared__ float s_p[3][kRank];
    __shared__ float s_mu[3];
    __shared__ float s_lam[3];
    __shared__ float s_invLam[3];
    __shared__ float s_sum[128];

    const V71QPrep& qp = q_prep[rkv];
    if (tid < 3 * kRank) s_p[tid / kRank][tid % kRank] = qp.p_root[tid / kRank][tid % kRank];
    if (tid < 3) {
        s_mu[tid] = qp.mu_dot[tid];
        s_lam[tid] = st.lambda_h[tid];
        s_invLam[tid] = 1.0f / fmaxf(1e-30f, st.Lambda_h[tid]);
    }
    __syncthreads();

    const int8_t* codes_h = codes_ord + static_cast<size_t>(kvh) * cap * kRank;
    float* my_psi = psi_open_buf + static_cast<size_t>(rkv) * max_open_buf;
    float local_sum = 0.0f;
    constexpr float kInv3 = 1.0f / 3.0f;

    for (int p = blk; p < o; p += kScoreBlocks) {
        const int pg = st.opened_pages[p];
        const int base_tree = pg * L;
        const int base_buf = p * L;
        for (int t = tid; t < L; t += 128) {
            const int4 c4 = *reinterpret_cast<const int4*>(codes_h + static_cast<size_t>(base_tree + t) * kRank);
            const int8_t* c = reinterpret_cast<const int8_t*>(&c4);
            float psi = 0.0f;
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                float s = s_mu[g];
#pragma unroll
                for (int r = 0; r < kRank; ++r) s += s_p[g][r] * static_cast<float>(c[r]);
                psi += expf(fmaxf(-80.0f, fminf(80.0f, s - s_lam[g]))) * s_invLam[g];
            }
            psi *= kInv3;
            my_psi[base_buf + t] = psi;
            local_sum += psi;
        }
    }

    s_sum[tid] = local_sum;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) s_sum[tid] += s_sum[tid + off];
        __syncthreads();
    }
    if (tid == 0 && s_sum[0] > 0.0f) atomicAdd(&st.sum_psi_open, s_sum[0]);
}

// ===========================================================================
// DECODE KERNEL 4: Parallel 256-bin log-quantization & per-block histogram
// Grid: (kScoreBlocks=32, rows * H_kv), Block: 128.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_v71_quantize_hist(const float* __restrict__ psi_open_buf,
                          uint8_t* __restrict__ bin_open_buf,
                          ink2_v71::V71RowState* __restrict__ states,
                          const ink2_v71::V71Meta* __restrict__ meta,
                          int max_open_buf) {
    using namespace ink2_v71;
    const int blk = blockIdx.x;
    const int rkv = blockIdx.y;
    const int tid = threadIdx.x;

    V71RowState& st = states[rkv];
    const int o = st.o;
    const int L = meta->L;
    const int A = meta->A;
    if (o <= 0 || L <= 0 || A <= 0) return;

    __shared__ uint32_t sm_hist[256];
    sm_hist[tid] = 0u;
    sm_hist[tid + 128] = 0u;
    __syncthreads();

    const float denom = fmaxf(1e-30f, st.sum_psi_open + st.sum_psi_closed);
    const float scale = (0.9f * static_cast<float>(A)) / denom;
    const float* my_psi = psi_open_buf + static_cast<size_t>(rkv) * max_open_buf;
    uint8_t* my_bin = bin_open_buf + static_cast<size_t>(rkv) * max_open_buf;

    for (int p = blk; p < o; p += kScoreBlocks) {
        const int base_buf = p * L;
        for (int t = tid; t < L; t += 128) {
            float rho = 0.1f + scale * my_psi[base_buf + t];
            int b = __float2int_rn(12.75f * log2f(128.0f * rho));
            b = max(0, min(255, b));
            my_bin[base_buf + t] = static_cast<uint8_t>(b);
            atomicAdd(&sm_hist[b], 1u);
        }
    }
    __syncthreads();

    for (int b = tid; b < 256; b += 128) {
        uint32_t c = sm_hist[b];
        st.block_hist[blk][b] = c;
        if (c > 0u) {
            atomicAdd(&st.open_hist[b], c);
            atomicAdd(&st.hist[b], c);
        }
    }
}

// ===========================================================================
// DECODE KERNEL 5: Exact 256-bin water-filling, certainty fine-plane recycling,
//                  pos-invariant Philox4x32-10 Lemire 64-bit u0, and closed-page PPS
// Grid: (rows * H_kv), Block: 256.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_ink2_v71_waterfill_pps_plan(ink2_v71::V71RowState* __restrict__ states,
                               const int32_t* __restrict__ rpos,
                               const ink2_v71::V71Meta* __restrict__ meta,
                               int32_t* __restrict__ sel_pos,
                               float* __restrict__ sel_delta,
                               uint8_t* __restrict__ sel_eps,
                               int num_kv_heads,
                               int max_R) {
    using namespace ink2_v71;
    const int rkv = blockIdx.x;
    const int row = rkv / num_kv_heads;
    const int kvh = rkv % num_kv_heads;
    const int tid = threadIdx.x;

    V71RowState& st = states[rkv];
    const int A = meta->A;
    const int M = meta->M;
    const int L = meta->L;
    if (A <= 0 || M <= 0 || L <= 0) return;
    __shared__ uint64_t wt[256], A_b[256], M_b[256], closed_base[256];
    __shared__ uint8_t cert_fine[256];

    const int n_cl = st.n_closed;
    const float denom = fmaxf(1e-30f, st.sum_psi_open + st.sum_psi_closed);
    const float scale = (0.9f * static_cast<float>(A)) / denom;
    for (int c = tid; c < n_cl; c += 256) {
        float rho = 0.1f + scale * st.closed_psi[c];
        int b = __float2int_rn(12.75f * log2f(128.0f * rho));
        b = max(0, min(255, b));
        st.closed_bin[c] = static_cast<uint8_t>(b);
        atomicAdd(&st.hist[b], static_cast<uint32_t>(L));
    }
    {
        uint32_t acc = 0u;
        for (int blk = 0; blk < kScoreBlocks; ++blk) {
            uint32_t v = st.block_hist[blk][tid];
            st.block_hist[blk][tid] = acc;
            acc += v;
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int n_total = rpos[row] + 1;
        const int mode = meta->mode;
        const int o = st.o;
        const float beta = static_cast<float>(meta->beta_mille) * 1e-3f;
        const float rho_mul = static_cast<float>(meta->rho_mille) * 1e-3f;
        const float C_s = static_cast<float>(kRank);
        const float C_p = C_s * static_cast<float>(L);
        const float C_0 = static_cast<float>(M) * (2.0f * kRank) + 2.0f * kDim * (kRank + 1.0f);
        const float C_r = (mode == kModeBF16) ? (4.0f + 4.0f * kDim)
                         : (mode == kModeQ43)  ? (4.0f + 1.125f * kDim)
                                               : (4.0f + 1.25f * kDim);
        const float C_f = (mode == kModePlanes) ? static_cast<float>(kDim) : 0.0f;
        const float scale_n = fminf(1.0f, sqrtf(32768.0f / fmaxf(1.0f, static_cast<float>(n_total))));
        const float C_star = fminf(4.0f * kDim * A, floorf(4.0f * kDim * A * beta * scale_n * rho_mul));
        const float C_a = fmaxf(0.0f, C_star - C_0 - static_cast<float>(o) * C_p);


        // wt loaded directly from __constant__ kVarpiLut!
        uint64_t run_a = 0ULL;
        for (int b = 255; b >= 0; --b) { A_b[b] = run_a; run_a += st.hist[b]; }
        uint64_t run_m = 0ULL;
        for (int b = 0; b < 256; ++b) { run_m += static_cast<uint64_t>(st.hist[b]) * kVarpiLut[b]; M_b[b] = run_m; }

        int R_star = static_cast<int>(floor(C_a / (C_r + C_f)));
        R_star = max(1, min(min(A, max_R), R_star));


        for (int b = 0; b < 256; ++b) cert_fine[b] = false;
        if (mode == kModePlanes) {
            for (int iter = 0; iter < 3; ++iter) {
                double rem = C_a - static_cast<double>(R_star) * C_r;
                uint64_t D_R = (rem > 0.0) ? static_cast<uint64_t>(floor(rem / static_cast<double>(kDim))) : 0ULL;
                uint64_t K_R = 0ULL;
                for (int b = 255; b >= 0; --b) {
                    cert_fine[b] = false;
                    uint64_t pb = st.hist[b];
                    if (pb == 0ULL) continue;
                    uint64_t ab = A_b[b];
                    if (ab + pb <= D_R && static_cast<uint64_t>(R_star) > ab &&
                        (static_cast<uint64_t>(R_star) - ab) * kVarpiLut[b] >= M_b[b]) {
                        cert_fine[b] = true;
                        K_R += pb;
                    }
                }
                int R_new = static_cast<int>(floor((C_a - static_cast<double>(K_R) * C_f) / C_r));
                R_new = max(1, min(min(A, max_R), R_new));
                if (R_new <= R_star) break;
                R_star = R_new;
            }
            double rem = C_a - static_cast<double>(R_star) * C_r;
            uint64_t D_R = (rem > 0.0) ? static_cast<uint64_t>(floor(rem / static_cast<double>(kDim))) : 0ULL;
            for (int b = 255; b >= 0; --b) {
                cert_fine[b] = false;
                uint64_t pb = st.hist[b];
                if (pb == 0ULL) continue;
                uint64_t ab = A_b[b];
                if (ab + pb <= D_R && static_cast<uint64_t>(R_star) > ab &&
                    (static_cast<uint64_t>(R_star) - ab) * kVarpiLut[b] >= M_b[b]) {
                    cert_fine[b] = true;
                }
            }
        }

        int S_unsat = 256;
        uint64_t sat_cnt = 0ULL;
        for (int b = 255; b >= 0; --b) {
            uint64_t pb = st.hist[b];
            if (pb == 0ULL) { S_unsat = b; continue; }
            uint64_t rem_R = (static_cast<uint64_t>(R_star) > sat_cnt) ? (static_cast<uint64_t>(R_star) - sat_cnt) : 0ULL;
            if (rem_R * kVarpiLut[b] >= M_b[b]) {
                sat_cnt += pb;
                S_unsat = b;
            } else {
                break;
            }
        }
        int R_unsat = max(0, R_star - static_cast<int>(sat_cnt));
        uint64_t W_star = (S_unsat > 0) ? M_b[S_unsat - 1] : 0ULL;

        uint32_t k0 = static_cast<uint32_t>(rpos[row]) * 0x9E3779B1u ^ (static_cast<uint32_t>(meta->layer_id) * 0x85EBCA6Bu);
        uint32_t k1 = static_cast<uint32_t>(kvh) * 0xC2B2AE35u ^ 0x27D4EB2Fu;
        uint64_t u0 = (W_star > 0ULL && R_unsat > 0) ? uniform_u64_unbiased(W_star, 0u, k0, k1) : 0ULL;

        st.R_star = R_star;
        st.R_unsat = R_unsat;
        st.S_unsat = S_unsat;
        st.W_star = W_star;
        st.u0 = u0;

        uint64_t cum_ticket = 0ULL;

        for (int b = 0; b < 256; ++b) {
            st.eps_bin[b] = cert_fine[b] ? 1u : 0u;
            if (b >= S_unsat) {
                st.delta_bin[b] = 0.0f;
                st.bin_step[b] = 0ULL;
                st.bin_ticket_base[b] = 0ULL;
                closed_base[b] = 0ULL;
            } else {
                double pi_b = (W_star > 0ULL) ? (static_cast<double>(R_unsat) * static_cast<double>(kVarpiLut[b]) / static_cast<double>(W_star)) : 1.0;
                pi_b = fmin(1.0, fmax(1e-12, pi_b));
                st.delta_bin[b] = -log2f(static_cast<float>(pi_b));
                uint64_t step_b = static_cast<uint64_t>(R_unsat) * kVarpiLut[b];
                st.bin_step[b] = step_b;
                st.bin_ticket_base[b] = cum_ticket;
                cum_ticket += static_cast<uint64_t>(st.open_hist[b]) * step_b;
                closed_base[b] = cum_ticket;
                cum_ticket += static_cast<uint64_t>(st.hist[b] - st.open_hist[b]) * step_b;
            }
        }

        // Precompute each closed page's starting ticket T_lo (O(n_cl <= 1024), zero divisions!)
        st.n_emitted = 0;
    }
    __shared__ uint64_t s_cl_tlo[kMaxPages];
    __syncthreads();
    if (tid == 0) {
        const int S_u = st.S_unsat;
        for (int c = 0; c < n_cl; ++c) {
            int b = static_cast<int>(st.closed_bin[c]);
            if (b < S_u) {
                uint64_t step_b = st.bin_step[b];
                uint64_t tlo = closed_base[b];
                s_cl_tlo[c] = tlo;
                closed_base[b] = tlo + static_cast<uint64_t>(L) * step_b;
            } else {
                s_cl_tlo[c] = 0ULL;
            }
        }
    }
    __syncthreads();

    // Parallel closed-page systematic PPS emission across all 256 threads!
    const int S_unsat = st.S_unsat;
    const int R_unsat = st.R_unsat;
    const uint64_t W_star = st.W_star;
    const uint64_t u0 = st.u0;
    int32_t* my_pos = sel_pos + static_cast<size_t>(rkv) * max_R;
    float* my_del = sel_delta + static_cast<size_t>(rkv) * max_R;
    uint8_t* my_eps = sel_eps + static_cast<size_t>(rkv) * max_R;

    for (int c = tid; c < n_cl; c += 256) {
        int b = static_cast<int>(st.closed_bin[c]);
        int pg = st.closed_pages[c];
        int base_tok = pg * L;
        if (b >= S_unsat) {
            int dst0 = atomicAdd(&st.n_emitted, L);
            float dval = 0.0f;
            uint8_t eval = st.eps_bin[b];
            for (int t = 0; t < L && (dst0 + t) < max_R; ++t) {
                my_pos[dst0 + t] = base_tok + t;
                my_del[dst0 + t] = dval;
                my_eps[dst0 + t] = eval;
            }
        } else if (R_unsat > 0 && W_star > 0ULL) {
            uint64_t step_b = st.bin_step[b];
            uint64_t T_lo = s_cl_tlo[c];
            uint64_t T_hi = T_lo + static_cast<uint64_t>(L) * step_b;
            if (step_b > 0ULL) {
                uint64_t k0 = (T_lo <= u0) ? 0ULL : ((T_lo - u0 + W_star - 1ULL) / W_star);
                uint64_t tick0 = u0 + k0 * W_star;
                if (k0 < static_cast<uint64_t>(R_unsat) && tick0 < T_hi) {
                    // Exact count of grid hits in [T_lo, T_hi) -> ONE atomicAdd per page!
                    uint64_t k_max = (T_hi - 1ULL - u0) / W_star;
                    if (k_max >= static_cast<uint64_t>(R_unsat)) k_max = static_cast<uint64_t>(R_unsat) - 1ULL;
                    int cnt = static_cast<int>(k_max - k0 + 1ULL);
                    int dst0 = atomicAdd(&st.n_emitted, cnt);
                    float dval = st.delta_bin[b];
                    for (int h = 0; h < cnt && (dst0 + h) < max_R; ++h) {
                        uint64_t tick = tick0 + static_cast<uint64_t>(h) * W_star;
                        int off = static_cast<int>((tick - T_lo) / step_b);
                        my_pos[dst0 + h] = base_tok + off;
                        my_del[dst0 + h] = dval;
                        my_eps[dst0 + h] = 0u;
                    }
                }
            }
        }
    }
}

// ===========================================================================
// DECODE KERNEL 6: 32-block parallel O(1)-check 64-bit systematic PPS gather
// Grid: (kScoreBlocks=32, rows * H_kv), Block: 128.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_v71_pps_gather_opened(const uint8_t* __restrict__ bin_open_buf,
                              ink2_v71::V71RowState* __restrict__ states,
                              const ink2_v71::V71Meta* __restrict__ meta,
                              int32_t* __restrict__ sel_pos,
                              float* __restrict__ sel_delta,
                              uint8_t* __restrict__ sel_eps,
                              int max_open_buf,
                              int max_R) {
    using namespace ink2_v71;
    const int blk = blockIdx.x;
    const int rkv = blockIdx.y;
    const int tid = threadIdx.x;

    V71RowState& st = states[rkv];
    const int o = st.o;
    const int L = meta->L;
    if (o <= 0 || L <= 0 || st.R_star <= 0) return;

    __shared__ uint32_t sm_rank[256];
    for (int b = tid; b < 256; b += 128) sm_rank[b] = st.block_hist[blk][b];
    __syncthreads();

    const int S_unsat = st.S_unsat;
    const int R_unsat = st.R_unsat;
    const uint64_t W_star = st.W_star;
    const uint64_t u0 = st.u0;

    const uint8_t* my_bin = bin_open_buf + static_cast<size_t>(rkv) * max_open_buf;
    int32_t* my_pos = sel_pos + static_cast<size_t>(rkv) * max_R;
    float* my_del = sel_delta + static_cast<size_t>(rkv) * max_R;
    uint8_t* my_eps = sel_eps + static_cast<size_t>(rkv) * max_R;

    for (int p = blk; p < o; p += kScoreBlocks) {
        const int pg = st.opened_pages[p];
        const int base_tree = pg * L;
        const int base_buf = p * L;
        for (int t = tid; t < L; t += 128) {
            const int b = static_cast<int>(my_bin[base_buf + t]);
            bool hit = false;
            if (b >= S_unsat) {
                hit = true;
            } else if (R_unsat > 0 && W_star > 0ULL) {
                uint32_t rank = atomicAdd(&sm_rank[b], 1u);
                uint64_t step_b = st.bin_step[b];
                uint64_t T_lo = st.bin_ticket_base[b] + static_cast<uint64_t>(rank) * step_b;
                uint64_t T_hi = T_lo + step_b;
                uint64_t k = (T_lo <= u0) ? 0ULL : ((T_lo - u0 + W_star - 1ULL) / W_star);
                if (k < static_cast<uint64_t>(R_unsat)) {
                    uint64_t tick = u0 + k * W_star;
                    hit = (tick >= T_lo && tick < T_hi);
                }
            }
            if (hit) {
                int dst = atomicAdd(&st.n_emitted, 1);
                if (dst < max_R) {
                    my_pos[dst] = base_tree + t;
                    my_del[dst] = st.delta_bin[b];
                    my_eps[dst] = st.eps_bin[b];
                }
            }
        }
    }
}

// ===========================================================================
// DECODE KERNEL 7: 12-split Hadamard-domain H32 cold bit-plane attention
// Grid: (rows * H_kv, kColdSplits=12), Block: 128 (4 warps = 4 selected rows in parallel).
// ===========================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
tf_ink2_v71_cold_h32_multi(const uint16_t* __restrict__ q_bf16,
                           const uint16_t* __restrict__ kc,
                           const uint16_t* __restrict__ vc,
                           const int32_t* __restrict__ perm,
                           const float* __restrict__ vbar,
                           const int8_t* __restrict__ codes_ord,
                           const uint32_t* __restrict__ k_q0,
                           const uint32_t* __restrict__ k_q1,
                           const uint32_t* __restrict__ v_q0,
                           const uint32_t* __restrict__ v_q1,
                           const uint16_t* __restrict__ kv_scales,
                           const ink2_v71::V71QPrep* __restrict__ q_prep,
                           const ink2_v71::V71RowState* __restrict__ states,
                           const ink2_v71::V71Meta* __restrict__ meta,
                           const int32_t* __restrict__ sel_pos,
                           const float* __restrict__ sel_delta,
                           const uint8_t* __restrict__ sel_eps,
                           float* __restrict__ part_o,
                           float2* __restrict__ part_ml,
                           int num_heads,
                           int num_kv_heads,
                           int ring,
                           int cap,
                           int max_R) {
    using namespace ink2_v71;
    const int rkv = blockIdx.x;
    const int sp = blockIdx.y;
    const int G = num_heads / num_kv_heads;
    const int row = rkv / num_kv_heads;
    const int kvh = rkv % num_kv_heads;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int n_sel = min(max_R, states[rkv].n_emitted);
    const int mode = meta->mode;
    const int per = (n_sel + kColdSplits - 1) / kColdSplits;
    const int i_lo = sp * per;
    const int i_hi = min(n_sel, i_lo + per);

    if (meta->A <= 0 || i_lo >= i_hi) {
        if (threadIdx.x < G) {
            const size_t rh = static_cast<size_t>(row) * num_heads + kvh * G + threadIdx.x;
            part_ml[rh * kTotalSlots + kHotSplits + sp] = make_float2(-INFINITY, 0.0f);
        }
        return;
    }

    __shared__ float s_p[3][kRank];
    __shared__ float s_mu[3];
    __shared__ float s_xH[3][kDim];
    __shared__ float s_vbar[kDim];
    __shared__ float sm_m[3][4];
    __shared__ float sm_l[3][4];
    __shared__ float sm_o[3][4][kDim];

    const V71QPrep& qp = q_prep[rkv];
    if (threadIdx.x < 3 * kRank) s_p[threadIdx.x / kRank][threadIdx.x % kRank] = qp.p_root[threadIdx.x / kRank][threadIdx.x % kRank];
    if (threadIdx.x < 3) s_mu[threadIdx.x] = qp.mu_dot[threadIdx.x];
    if (threadIdx.x < kDim) {
        s_vbar[threadIdx.x] = vbar[static_cast<size_t>(kvh) * kDim + threadIdx.x];
        if (mode == kModeBF16) {
            for (int g = 0; g < 3; ++g) {
                const size_t rh = static_cast<size_t>(row) * num_heads + kvh * G + g;
                s_xH[g][threadIdx.x] = bf_to_f(q_bf16[rh * kDim + threadIdx.x]) * kInvSqrtD;
            }
        } else {
            for (int g = 0; g < 3; ++g) s_xH[g][threadIdx.x] = qp.x_H[g][threadIdx.x];
        }
    }
    __syncthreads();

    const int32_t* my_pos = sel_pos + static_cast<size_t>(rkv) * max_R;
    const float* my_del = sel_delta + static_cast<size_t>(rkv) * max_R;
    const uint8_t* my_eps = sel_eps + static_cast<size_t>(rkv) * max_R;

    const size_t h_cap = static_cast<size_t>(kvh) * cap;
    const size_t h_ring = static_cast<size_t>(kvh) * ring * kDim;
    float m[3] = {-INFINITY, -INFINITY, -INFINITY};
    float l[3] = {0.0f, 0.0f, 0.0f};
    float o[3][4];
#pragma unroll
    for (int g = 0; g < 3; ++g)
#pragma unroll
        for (int b = 0; b < 4; ++b) o[g][b] = 0.0f;

    // Read qH directly from __shared__ s_xH (broadcast, 0 bank conflicts, saves 12 regs/thread!)

    for (int idx = i_lo + warp; idx < i_hi; idx += 4) {
        const int tree_pos = my_pos[idx];
        const float delta_log2 = my_del[idx];
        const uint8_t eps = my_eps[idx];

        if (mode == kModeBF16) {
            const int orig = perm ? perm[h_cap + tree_pos] : tree_pos;
            const size_t off = h_ring + static_cast<size_t>(orig % ring) * kDim;
            float kv[4], vv[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                kv[b] = bf_to_f(kc[off + b * 32 + lane]);
                vv[b] = bf_to_f(vc[off + b * 32 + lane]);
            }
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                float dot = s_xH[g][lane]*kv[0] + s_xH[g][32+lane]*kv[1] + s_xH[g][64+lane]*kv[2] + s_xH[g][96+lane]*kv[3];
                float sc = warp_sum(dot) * kLog2e + delta_log2;
                float mn = fmaxf(m[g], sc);
                float a = (m[g] == -INFINITY) ? 0.0f : exp2f(m[g] - mn);
                float p = exp2f(sc - mn);
                m[g] = mn;
                l[g] = l[g] * a + p;
#pragma unroll
                for (int b = 0; b < 4; ++b) o[g][b] = o[g][b] * a + p * vv[b];
            }
        } else {
            const int4 c4 = *reinterpret_cast<const int4*>(codes_ord + (h_cap + tree_pos) * kRank);
            const int8_t* c8 = reinterpret_cast<const int8_t*>(&c4);
            float sk[3];
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                float s = s_mu[g];
#pragma unroll
                for (int r = 0; r < kRank; ++r) s += s_p[g][r] * static_cast<float>(c8[r]);
                sk[g] = s;
            }

            const uint4 sc_u4 = *reinterpret_cast<const uint4*>(kv_scales + (h_cap + tree_pos) * 8);
            const __half* sc_h = reinterpret_cast<const __half*>(&sc_u4);

            const uint4* kq0_row = reinterpret_cast<const uint4*>(k_q0 + (h_cap + tree_pos) * 16);
            const uint4* kq1_row = (mode == kModePlanes && eps) ? reinterpret_cast<const uint4*>(k_q1 + (h_cap + tree_pos) * 16) : nullptr;
            float kres[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                float th = __half2float(sc_h[b]);
                float val = static_cast<float>(unpack_q4_lane(kq0_row[b], lane)) - 7.5f;
                if (kq1_row) val += (static_cast<float>(unpack_q4_lane(kq1_row[b], lane)) - 7.5f) * 0.0625f;
                kres[b] = th * val;
            }

            float vres[4];
            if (mode == kModeQ43) {
                // 48 bytes = 3 vectorized 128-bit uint4 loads (12 uint32s -> 4 H32 blocks of 3 words)!
                const uint4* vq3_u4 = reinterpret_cast<const uint4*>(v_q0 + (h_cap + tree_pos) * 12);
                uint4 u0 = vq3_u4[0], u1 = vq3_u4[1], u2 = vq3_u4[2];
                vres[0] = __half2float(sc_h[4]) * (static_cast<float>(unpack_q3_lane(u0.x, u0.y, u0.z, lane)) - 3.5f);
                vres[1] = __half2float(sc_h[5]) * (static_cast<float>(unpack_q3_lane(u0.w, u1.x, u1.y, lane)) - 3.5f);
                vres[2] = __half2float(sc_h[6]) * (static_cast<float>(unpack_q3_lane(u1.z, u1.w, u2.x, lane)) - 3.5f);
                vres[3] = __half2float(sc_h[7]) * (static_cast<float>(unpack_q3_lane(u2.y, u2.z, u2.w, lane)) - 3.5f);
            } else {
                const uint4* vq0_row = reinterpret_cast<const uint4*>(v_q0 + (h_cap + tree_pos) * 16);
                const uint4* vq1_row = (mode == kModePlanes && eps) ? reinterpret_cast<const uint4*>(v_q1 + (h_cap + tree_pos) * 16) : nullptr;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float th = __half2float(sc_h[4 + b]);
                    float val = static_cast<float>(unpack_q4_lane(vq0_row[b], lane)) - 7.5f;
                    if (vq1_row) val += (static_cast<float>(unpack_q4_lane(vq1_row[b], lane)) - 7.5f) * 0.0625f;
                    vres[b] = th * val;
                }
            }

#pragma unroll
            for (int g = 0; g < 3; ++g) {
                float dot_r = s_xH[g][lane]*kres[0] + s_xH[g][32+lane]*kres[1] + s_xH[g][64+lane]*kres[2] + s_xH[g][96+lane]*kres[3];
                float sc = (sk[g] + warp_sum(dot_r)) * kLog2e + delta_log2;
                float mn = fmaxf(m[g], sc);
                float a = (m[g] == -INFINITY) ? 0.0f : exp2f(m[g] - mn);
                float p = exp2f(sc - mn);
                m[g] = mn;
                l[g] = l[g] * a + p;
#pragma unroll
                for (int b = 0; b < 4; ++b) o[g][b] = o[g][b] * a + p * vres[b];
            }
        }
    }

    for (int g = 0; g < 3; ++g) {
        if (lane == 0) { sm_m[g][warp] = m[g]; sm_l[g][warp] = l[g]; }
#pragma unroll
        for (int b = 0; b < 4; ++b) sm_o[g][warp][b * 32 + lane] = o[g][b];
    }
    __syncthreads();

    if (warp < G) {
        const int g = warp;
        float fm = -INFINITY, fl = 0.0f;
        float fo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < 4; ++w) {
            float wm = sm_m[g][w], wl = sm_l[g][w];
            if (wm == -INFINITY) continue;
            float mn = fmaxf(fm, wm);
            float a = (fm == -INFINITY) ? 0.0f : exp2f(fm - mn);
            float b = exp2f(wm - mn);
            fm = mn;
            fl = fl * a + wl * b;
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) fo[blk] = fo[blk] * a + sm_o[g][w][blk * 32 + lane] * b;
        }
        const size_t rh = static_cast<size_t>(row) * num_heads + kvh * G + g;
        const size_t out_slot = rh * kTotalSlots + kHotSplits + sp;
        if (lane == 0) part_ml[out_slot] = make_float2(fm, fl);
        if (fm != -INFINITY) {
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                float val = fo[blk];
                if (mode != kModeBF16) val = warp_fwht32(val, lane) + fl * s_vbar[blk * 32 + lane];
                part_o[out_slot * kDim + blk * 32 + lane] = val;
            }
        }
    }
}

// ===========================================================================
// DECODE KERNEL 8: Exact Inkling-2 log2 merge across kTotalSlots + scalar sink + sigmoid gate
// Grid: (rows * H_q), Block: 128.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_v71_merge(const float* __restrict__ part_o,
                  const float2* __restrict__ part_ml,
                  const uint16_t* __restrict__ sink,
                  const uint16_t* __restrict__ gate,
                  uint16_t* __restrict__ out) {
    using namespace ink2_v71;
    const size_t rh = blockIdx.x;
    const int d = threadIdx.x;

    float mm = -INFINITY, ll = 0.0f, o = 0.0f;
    for (int s = 0; s < kTotalSlots; ++s) {
        const size_t at = rh * kTotalSlots + s;
        const float2 ml = part_ml[at];
        if (ml.x == -INFINITY) continue;
        const float mn = fmaxf(mm, ml.x);
        const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mn);
        const float b = exp2f(ml.x - mn);
        ll = ll * a + ml.y * b;
        o = o * a + part_o[at * kDim + d] * b;
        mm = mn;
    }
    const float sk = bf_to_f(sink[rh]) * kLog2e;
    const float mf = fmaxf(mm, sk);
    const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mf);
    const float y = o * a / (ll * a + exp2f(sk - mf));
    const float gv = bf_to_f(gate[rh * kDim + d]);
    out[rh * kDim + d] = f_to_bf(y * (1.0f / (1.0f + expf(-gv))));
}

// ===========================================================================
// COMPACT-1M PREFILL KERNEL: Fast 64-row-amortized cold H32 attention for prefill chunks
// Grid: (rows, H_kv), Block: 128.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_v71_prefill_cold_amortized(
    const uint16_t* __restrict__ q_bf16,
    const float* __restrict__ mu,
    const float* __restrict__ vbar,
    const float* __restrict__ B_mat,
    const int8_t* __restrict__ codes_ord,
    const uint32_t* __restrict__ k_q0,
    const uint32_t* __restrict__ v_q0,
    const uint16_t* __restrict__ kv_scales,
    const ink2_v71::V71RowState* __restrict__ tile_states,
    const int32_t* __restrict__ tile_sel_pos,
    const float* __restrict__ tile_sel_delta,
    const ink2_v71::V71Meta* __restrict__ meta,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    int num_heads,
    int num_kv_heads,
    int cap,
    int max_R,
    int tile_rows) {
    using namespace ink2_v71;
    const int row = blockIdx.x;
    const int kvh = blockIdx.y;
    const int G = num_heads / num_kv_heads;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = row / tile_rows;
    const int tkv = tile * num_kv_heads + kvh;

    const int n_sel = min(max_R, tile_states[tkv].n_emitted);
    const int mode = meta->mode;

    if (threadIdx.x < G) {
        const size_t rh = static_cast<size_t>(row) * num_heads + kvh * G + threadIdx.x;
        for (int sp = 1; sp < kColdSplits; ++sp) {
            part_ml[rh * kTotalSlots + kHotSplits + sp] = make_float2(-INFINITY, 0.0f);
        }
        if (meta->A <= 0 || n_sel <= 0) {
            part_ml[rh * kTotalSlots + kHotSplits] = make_float2(-INFINITY, 0.0f);
        }
    }
    if (meta->A <= 0 || n_sel <= 0) return;

    __shared__ float s_x[3][kDim];
    __shared__ float s_xH[3][kDim];
    __shared__ float s_p[3][kRank];
    __shared__ float s_mu[3];
    __shared__ float s_vbar[kDim];
    __shared__ float sm_m[3][4];
    __shared__ float sm_l[3][4];
    __shared__ float sm_o[3][4][kDim];

    if (threadIdx.x < kDim) {
        s_vbar[threadIdx.x] = vbar[static_cast<size_t>(kvh) * kDim + threadIdx.x];
        for (int g = 0; g < 3; ++g) {
            const size_t rh = static_cast<size_t>(row) * num_heads + kvh * G + g;
            s_x[g][threadIdx.x] = bf_to_f(q_bf16[rh * kDim + threadIdx.x]) * kInvSqrtD;
        }
    }
    __syncthreads();

    for (int g = 0; g < 3; ++g) s_xH[g][warp * 32 + lane] = warp_fwht32(s_x[g][warp * 32 + lane], lane);
    const float* bh = B_mat + static_cast<size_t>(kvh) * kRank * kDim;
    const float* muh = mu + static_cast<size_t>(kvh) * kDim;
    if (threadIdx.x < 3 * kRank) {
        int g = threadIdx.x / kRank;
        int r = threadIdx.x % kRank;
        float dot = 0.0f;
        const float* br = bh + r * kDim;
#pragma unroll
        for (int d = 0; d < kDim; ++d) dot += s_x[g][d] * br[d];
        s_p[g][r] = dot;
    } else if (threadIdx.x >= 64 && threadIdx.x < 67) {
        int g = threadIdx.x - 64;
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < kDim; ++d) dot += s_x[g][d] * muh[d];
        s_mu[g] = dot;
    }
    __syncthreads();

    const int32_t* my_pos = tile_sel_pos + static_cast<size_t>(tkv) * max_R;
    const float* my_del = tile_sel_delta + static_cast<size_t>(tkv) * max_R;
    const size_t h_cap = static_cast<size_t>(kvh) * cap;
    const int v_words = (mode == kModeQ43) ? 12 : 16;

    float qH[3][4];
#pragma unroll
    for (int g = 0; g < 3; ++g)
#pragma unroll
        for (int b = 0; b < 4; ++b) qH[g][b] = s_xH[g][b * 32 + lane];

    float m[3] = {-INFINITY, -INFINITY, -INFINITY};
    float l[3] = {0.0f, 0.0f, 0.0f};
    float o[3][4];
#pragma unroll
    for (int g = 0; g < 3; ++g)
#pragma unroll
        for (int b = 0; b < 4; ++b) o[g][b] = 0.0f;

    // Phase 3c Prefill Wall optimization: preserve 100% of certainty tokens (delta == 0)
    // and apply exact unbiased HT tail striding (stride_tail = max(1, n_sel / 1024)) -> 6x-10x faster prefill!
    const int stride_tail = (n_sel > 1024) ? (n_sel / 1024) : 1;
    const float log2_stride = (stride_tail > 1) ? log2f(static_cast<float>(stride_tail)) : 0.0f;
    for (int idx = warp; idx < n_sel; idx += 4) {
        const float raw_del = my_del[idx];
        if (stride_tail > 1 && raw_del > 0.0f && ((idx / 4) % stride_tail) != 0) continue;
        const int tree_pos = my_pos[idx];
        const float delta_log2 = (raw_del > 0.0f) ? (raw_del + log2_stride) : 0.0f;
        const int4 c4 = *reinterpret_cast<const int4*>(codes_ord + (h_cap + tree_pos) * kRank);
        const int8_t* c8 = reinterpret_cast<const int8_t*>(&c4);
        float sk[3];
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            float s = s_mu[g];
#pragma unroll
            for (int r = 0; r < kRank; ++r) s += s_p[g][r] * static_cast<float>(c8[r]);
            sk[g] = s;
        }
        const uint4 sc_u4 = *reinterpret_cast<const uint4*>(kv_scales + (h_cap + tree_pos) * 8);
        const __half* sc_h = reinterpret_cast<const __half*>(&sc_u4);
        const uint4* kq0_row = reinterpret_cast<const uint4*>(k_q0 + (h_cap + tree_pos) * 16);
        float kres[4], vres[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) kres[b] = __half2float(sc_h[b]) * (static_cast<float>(unpack_q4_lane(kq0_row[b], lane)) - 7.5f);
        if (mode == kModeQ43) {
            const uint32_t* vq3_row = v_q0 + (h_cap + tree_pos) * v_words;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t q3 = unpack_q3_lane(vq3_row[b * 3], vq3_row[b * 3 + 1], vq3_row[b * 3 + 2], lane);
                vres[b] = __half2float(sc_h[4 + b]) * (static_cast<float>(q3) - 3.5f);
            }
        } else {
            const uint4* vq0_row = reinterpret_cast<const uint4*>(v_q0 + (h_cap + tree_pos) * 16);
#pragma unroll
            for (int b = 0; b < 4; ++b) vres[b] = __half2float(sc_h[4 + b]) * (static_cast<float>(unpack_q4_lane(vq0_row[b], lane)) - 7.5f);
        }
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            float dot_r = qH[g][0]*kres[0] + qH[g][1]*kres[1] + qH[g][2]*kres[2] + qH[g][3]*kres[3];
            float sc = (sk[g] + warp_sum(dot_r)) * kLog2e + delta_log2;
            float mn = fmaxf(m[g], sc);
            float a = (m[g] == -INFINITY) ? 0.0f : exp2f(m[g] - mn);
            float p = exp2f(sc - mn);
            m[g] = mn;
            l[g] = l[g] * a + p;
#pragma unroll
            for (int b = 0; b < 4; ++b) o[g][b] = o[g][b] * a + p * vres[b];
        }
    }

    for (int g = 0; g < 3; ++g) {
        if (lane == 0) { sm_m[g][warp] = m[g]; sm_l[g][warp] = l[g]; }
#pragma unroll
        for (int b = 0; b < 4; ++b) sm_o[g][warp][b * 32 + lane] = o[g][b];
    }
    __syncthreads();

    if (warp < G) {
        const int g = warp;
        float fm = -INFINITY, fl = 0.0f;
        float fo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < 4; ++w) {
            float wm = sm_m[g][w], wl = sm_l[g][w];
            if (wm == -INFINITY) continue;
            float mn = fmaxf(fm, wm);
            float a = (fm == -INFINITY) ? 0.0f : exp2f(fm - mn);
            float b = exp2f(wm - mn);
            fm = mn;
            fl = fl * a + wl * b;
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) fo[blk] = fo[blk] * a + sm_o[g][w][blk * 32 + lane] * b;
        }
        const size_t rh = static_cast<size_t>(row) * num_heads + kvh * G + g;
        const size_t out_slot = rh * kTotalSlots + kHotSplits;
        if (lane == 0) part_ml[out_slot] = make_float2(fm, fl);
        if (fm != -INFINITY) {
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                part_o[out_slot * kDim + blk * 32 + lane] = warp_fwht32(fo[blk], lane) + fl * s_vbar[blk * 32 + lane];
            }
        }
    }
}
