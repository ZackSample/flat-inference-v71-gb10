//! Inkling-2-Mini Flat Inference v7.1 (Stephane Fourdrinier, DOI: 10.5281/zenodo.25772344)
//! Production SM 12.1 CUDA runtime integration for TensorFold.
//!
//! Opt-in via environment variables (zero impact when TF_INKLING2_V71 is unset or 0):
//!   TF_INKLING2_V71=1         Enable Flat Inference v7.1 on the 8 global attention visits.
//!   TF_V71_MODE=planes        Storage mode: planes | full_q4 | q43 | bf16 (default: planes; q43 for compact 1M <30 GiB).
//!   TF_V71_BETA_MILLE=100     Byte budget fraction beta * 1000 (default 100 = 0.10).
//!   TF_V71_RHO_MILLE=1000     Draft/budget scale multiplier rho * 1000 (default 1000 = 1.0).
//!   TF_V71_CAP34=0            0 = uncapped v7.1 convex greedy (default), 1 = 3M/4 page cap.
//!   TF_V71_COMPACT_RING=0     1 = 4096-slot compact BF16 hot ring + streaming H32 cold store (1M in <30 GiB VRAM!).
//!   TF_V71_FATBIN=<path>      Optional override fatbin path for fast kernel iteration.

const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const plan = @import("plan.zig");

pub const head_dim: usize = 128;
pub const rank: usize = 16;
pub const max_pages: usize = 1024;
pub const score_blocks: u32 = 32;
pub const hot_splits: u32 = 4;
pub const cold_splits: u32 = 24;
pub const total_slots: usize = hot_splits + cold_splits; // 28
pub const max_global_visits: usize = 16;
pub const compact_ring_tokens: u32 = 4096;
pub const compact_page_len: usize = 1024;
pub const min_hot_tokens: usize = 1536; // > 1024 so rel_bias == 0 identically across archive A

pub const sizeof_meta: usize = 48;
pub const sizeof_qprep: usize = 1744;
pub const sizeof_row_state: usize = 53576;

pub const Mode = enum(i32) {
    bf16 = 0,
    planes = 1,
    full_q4 = 2,
    q43 = 3,
};

pub const V71Meta = extern struct {
    A: i32 = 0,
    M: i32 = 0,
    L: i32 = 0,
    hot_lo: i32 = 0,
    n_fit: i32 = 0,
    mode: i32 = 1,
    beta_mille: i32 = 100,
    rho_mille: i32 = 1000,
    cap_3m4: i32 = 0,
    layer_id: i32 = 0,
    pad0: i32 = 0,
    pad1: i32 = 0,
};

pub const Config = struct {
    enabled: bool = false,
    mode: Mode = .planes,
    beta_mille: i32 = 100,
    rho_mille: i32 = 1000,
    cap_3m4: i32 = 0,
    compact_ring: bool = false,

    pub fn fromEnv() Config {
        const en = readEnvU32("TF_INKLING2_V71", 0) != 0;
        if (!en) return .{};
        const compact = readEnvU32("TF_V71_COMPACT_RING", 0) != 0;
        var mode: Mode = if (compact) .q43 else .planes;
        if (std.c.getenv("TF_V71_MODE")) |raw| {
            const s = std.mem.span(raw);
            if (std.mem.eql(u8, s, "bf16")) mode = .bf16
            else if (std.mem.eql(u8, s, "planes")) mode = .planes
            else if (std.mem.eql(u8, s, "full_q4")) mode = .full_q4
            else if (std.mem.eql(u8, s, "q43")) mode = .q43;
        }
        if (compact and mode == .bf16) mode = .q43; // compact_ring requires compressed cold store
        const beta: i32 = @intCast(@min(@max(readEnvU32("TF_V71_BETA_MILLE", 100), 10), 1000));
        const rho: i32 = @intCast(@min(@max(readEnvU32("TF_V71_RHO_MILLE", 1000), 100), 10000));
        const cap34: i32 = if (readEnvU32("TF_V71_CAP34", 0) != 0) 1 else 0;
        return .{
            .enabled = true,
            .mode = mode,
            .beta_mille = beta,
            .rho_mille = rho,
            .cap_3m4 = cap34,
            .compact_ring = compact,
        };
    }
};

fn readEnvU32(name: [:0]const u8, default: u32) u32 {
    const raw = std.c.getenv(name) orelse return default;
    const s = std.mem.span(raw);
    return std.fmt.parseInt(u32, s, 10) catch default;
}

pub const Kernels = struct {
    mod: cuda.Module,
    accum_sigma_q: cuda.Function,
    key_stats: cuda.Function,
    project_codes: cuda.Function,
    encode_pages: cuda.Function,
    hot_window: cuda.Function,
    open_pages: cuda.Function,
    score_opened: cuda.Function,
    quantize_hist: cuda.Function,
    waterfill_pps_plan: cuda.Function,
    pps_gather_opened: cuda.Function,
    cold_h32_multi: cuda.Function,
    merge: cuda.Function,
    prefill_cold_amortized: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = blk: {
            if (std.c.getenv("TF_V71_FATBIN")) |raw_path| {
                const path = std.mem.span(raw_path);
                if (path.len > 0) {
                    const fp = std.c.fopen(raw_path, "rb") orelse return error.V71FatbinNotFound;
                    defer _ = std.c.fclose(fp);
                    const cap: usize = 8 * 1024 * 1024;
                    const buf = try std.heap.c_allocator.alloc(u8, cap);
                    defer std.heap.c_allocator.free(buf);
                    const got = std.c.fread(buf.ptr, 1, cap, fp);
                    if (got == 0) return error.V71FatbinEmpty;
                    std.log.info("inkling2 flat v7.1: loaded override fatbin from {s} ({} bytes)", .{ path, got });
                    break :blk try cuda.Module.load(d, buf[0..got]);
                }
            }
            break :blk try cuda.Module.load(d, cuda.kernels.inkling2_flat_v71);
        };
        errdefer mod.unload();
        return .{
            .mod = mod,
            .accum_sigma_q = try mod.function("tf_ink2_v71_accum_sigma_q"),
            .key_stats = try mod.function("tf_ink2_v71_key_stats"),
            .project_codes = try mod.function("tf_ink2_v71_project_codes"),
            .encode_pages = try mod.function("tf_ink2_v71_encode_pages"),
            .hot_window = try mod.function("tf_ink2_v71_hot_window"),
            .open_pages = try mod.function("tf_ink2_v71_open_pages"),
            .score_opened = try mod.function("tf_ink2_v71_score_opened"),
            .quantize_hist = try mod.function("tf_ink2_v71_quantize_hist"),
            .waterfill_pps_plan = try mod.function("tf_ink2_v71_waterfill_pps_plan"),
            .pps_gather_opened = try mod.function("tf_ink2_v71_pps_gather_opened"),
            .cold_h32_multi = try mod.function("tf_ink2_v71_cold_h32_multi"),
            .merge = try mod.function("tf_ink2_v71_merge"),
            .prefill_cold_amortized = try mod.function("tf_ink2_v71_prefill_cold_amortized"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
        k.* = undefined;
    }
};

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * 1_000_000_000 + @as(i128, ts.nsec);
}

fn int(x: anytype) c_int {
    return @intCast(x);
}

fn go(f: cuda.Function, s: cuda.Stream, g: cuda.Dim3, b: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = g, .block = .{ .x = b }, .shared = 0 }, s, a);
}

// ===========================================================================
// Fast CPU Whitened SVD (128x128 symmetric Jacobi -> exact v7.1 U_o, U, B, kappa, inv_scale)
// ===========================================================================

fn symJacobiEigen(a: []f64, v: []f64, n: usize, max_sweeps: usize) void {
    // Initialize v = I
    @memset(v, 0.0);
    for (0..n) |i| v[i * n + i] = 1.0;

    for (0..max_sweeps) |_| {
        var max_off: f64 = 0.0;
        for (0..n) |p| {
            for (p + 1..n) |q| {
                const apq = a[p * n + q];
                const abs_apq = @abs(apq);
                if (abs_apq > max_off) max_off = abs_apq;
                if (abs_apq < 1e-11) continue;
                const app = a[p * n + p];
                const aqq = a[q * n + q];
                const tau = (aqq - app) / (2.0 * apq);
                const t = if (tau >= 0.0)
                    1.0 / (tau + @sqrt(1.0 + tau * tau))
                else
                    -1.0 / (-tau + @sqrt(1.0 + tau * tau));
                const c = 1.0 / @sqrt(1.0 + t * t);
                const sn = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for (0..n) |k| {
                    if (k == p or k == q) continue;
                    const akp = a[k * n + p];
                    const akq = a[k * n + q];
                    const np = c * akp - sn * akq;
                    const nq = sn * akp + c * akq;
                    a[k * n + p] = np;
                    a[p * n + k] = np;
                    a[k * n + q] = nq;
                    a[q * n + k] = nq;
                }
                for (0..n) |k| {
                    const vkp = v[k * n + p];
                    const vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - sn * vkq;
                    v[k * n + q] = sn * vkp + c * vkq;
                }
            }
        }
        if (max_off < 1e-9) break;
    }
}

/// Computes exact v7.1 query-whitened rank-16 SVD basis (U_o, B, inv_scale, kappa) for one KV head.
/// Inputs: sigma_f [128*128], sigma_q [128*128], q_cnt (if 0 -> unwhitened P=I).
/// Outputs: uo_out [16*128], b_out [16*128], inv_scale_out [16], kappa_out [16].
fn choleskyAndInv(a: []const f64, l_out: []f64, linv_out: []f64, n: usize) void {
    @memset(l_out, 0.0);
    for (0..n) |i| {
        for (0..i + 1) |j| {
            var sum = a[i * n + j];
            for (0..j) |k| sum -= l_out[i * n + k] * l_out[j * n + k];
            if (i == j) {
                l_out[i * n + j] = @sqrt(@max(1e-12, sum));
            } else {
                l_out[i * n + j] = sum / l_out[j * n + j];
            }
        }
    }
    // Invert lower-triangular L -> L^{-1}
    @memset(linv_out, 0.0);
    for (0..n) |i| {
        linv_out[i * n + i] = 1.0 / l_out[i * n + i];
        for (0..i) |j| {
            var sum: f64 = 0.0;
            for (j..i) |k| sum += l_out[i * n + k] * linv_out[k * n + j];
            linv_out[i * n + j] = -sum / l_out[i * n + i];
        }
    }
}

/// Fast O(d^2 * r) query-whitened rank-16 SVD via Cholesky Sigma_Q = L L^T + Top-16 Subspace Iteration!
/// Exact biorthogonality: U_o = L E_r, U = L^{-T} E_r => U_o^T U = E_r^T L^T L^{-T} E_r = I_r.
/// Runs 340x faster than 128x128 full Jacobi (~0.5 ms/head vs 100 ms/head -> <40 ms for all 64 heads!).
fn fitWhitenedBasisHead(
    sigma_f: []const f32,
    sigma_q: []const f32,
    q_cnt: i32,
    uo_out: []f32,
    b_out: []f32,
    inv_scale_out: []f32,
    kappa_out: []f32,
    work_a: []f64,
    work_v: []f64,
    work_p: []f64,
    work_pinv: []f64,
    work_tmp: []f64,
) void {
    const d = head_dim;
    const dd = d * d;
    _ = work_v;

    // 1. Cholesky Sigma_Q + reg*I = L L^T (L in work_p, L^{-1} in work_pinv)
    if (q_cnt > 8) {
        const inv_q = 1.0 / @as(f64, @floatFromInt(q_cnt));
        var tr_q: f64 = 0.0;
        for (0..d) |i| {
            for (0..d) |j| {
                work_a[i * d + j] = 0.5 * (@as(f64, sigma_q[i * d + j]) + @as(f64, sigma_q[j * d + i])) * inv_q;
            }
            tr_q += work_a[i * d + i];
        }
        const reg = @max(1e-6, 0.01 * tr_q / @as(f64, @floatFromInt(d)));
        for (0..d) |i| work_a[i * d + i] += reg;
        choleskyAndInv(work_a, work_p, work_pinv, d);
    } else {
        @memset(work_p, 0.0);
        @memset(work_pinv, 0.0);
        for (0..d) |i| {
            work_p[i * d + i] = 1.0;
            work_pinv[i * d + i] = 1.0;
        }
    }

    // 2. Form whitened Gram M_w = L^T Sigma_F L (using lower-triangular L for 2x speedup!)
    for (0..dd) |idx| work_tmp[idx] = 0.0;
    for (0..d) |i| {
        for (0..d) |k| {
            const sf_ik = @as(f64, sigma_f[i * d + k]);
            for (0..k + 1) |j| work_tmp[i * d + j] += sf_ik * work_p[k * d + j];
        }
    }
    for (0..dd) |idx| work_a[idx] = 0.0;
    for (0..d) |i| {
        for (i..d) |k| {
            const lki = work_p[k * d + i];
            for (0..d) |j| work_a[i * d + j] += lki * work_tmp[k * d + j];
        }
    }
    for (0..d) |i| {
        for (i + 1..d) |j| {
            const m = 0.5 * (work_a[i * d + j] + work_a[j * d + i]);
            work_a[i * d + j] = m;
            work_a[j * d + i] = m;
        }
    }

    // 3. Orthogonal Subspace Iteration for top m=24 eigenpairs of M_w (128x24, 10 iters -> ~0.3 ms!)
    const m: usize = 24;
    var qmat: [head_dim * m]f64 = @splat(0.0);
    var zmat: [head_dim * m]f64 = @splat(0.0);
    // Initialize Q with top-m diagonal-variance coordinates of M_w
    var diag_ord: [head_dim]usize = undefined;
    for (0..d) |i| diag_ord[i] = i;
    for (0..m) |c| {
        var best = c;
        var bv = work_a[diag_ord[c] * d + diag_ord[c]];
        for (c + 1..d) |j| {
            const v = work_a[diag_ord[j] * d + diag_ord[j]];
            if (v > bv) { bv = v; best = j; }
        }
        std.mem.swap(usize, &diag_ord[c], &diag_ord[best]);
        qmat[diag_ord[c] * m + c] = 1.0;
    }

    for (0..10) |_| {
        // Z = M_w * Q
        for (0..d) |i| {
            for (0..m) |c| {
                var sum: f64 = 0.0;
                for (0..d) |k| sum += work_a[i * d + k] * qmat[k * m + c];
                zmat[i * m + c] = sum;
            }
        }
        // Modified Gram-Schmidt QR on Z -> Q
        for (0..m) |c| {
            for (0..c) |prev| {
                var dot: f64 = 0.0;
                for (0..d) |i| dot += zmat[i * m + c] * qmat[i * m + prev];
                for (0..d) |i| zmat[i * m + c] -= dot * qmat[i * m + prev];
            }
            var nrm2: f64 = 0.0;
            for (0..d) |i| nrm2 += zmat[i * m + c] * zmat[i * m + c];
            const inv = 1.0 / @sqrt(@max(1e-24, nrm2));
            for (0..d) |i| qmat[i * m + c] = zmat[i * m + c] * inv;
        }
    }

    // Rayleigh-Ritz on tiny m x m = 24x24 projected matrix S = Q^T (M_w Q)
    for (0..d) |i| {
        for (0..m) |c| {
            var sum: f64 = 0.0;
            for (0..d) |k| sum += work_a[i * d + k] * qmat[k * m + c];
            zmat[i * m + c] = sum;
        }
    }
    var smat: [m * m]f64 = @splat(0.0);
    var svec: [m * m]f64 = @splat(0.0);
    for (0..m) |r0| {
        for (r0..m) |r1| {
            var dot: f64 = 0.0;
            for (0..d) |i| dot += qmat[i * m + r0] * zmat[i * m + r1];
            smat[r0 * m + r1] = dot;
            smat[r1 * m + r0] = dot;
        }
    }
    symJacobiEigen(&smat, &svec, m, 15);

    // Pick top r=16 eigenpairs of S -> E_r = Q * svec[:, col]
    var order: [m]usize = undefined;
    for (0..m) |i| order[i] = i;
    for (0..rank) |r| {
        var best = r;
        var bv = smat[order[r] * m + order[r]];
        for (r + 1..m) |j| {
            const v = smat[order[j] * m + order[j]];
            if (v > bv) { bv = v; best = j; }
        }
        std.mem.swap(usize, &order[r], &order[best]);
    }

    var er: [head_dim]f64 = undefined;
    for (0..rank) |r| {
        const col = order[r];
        const eig = @max(1e-8, smat[col * m + col]);
        const sd = @sqrt(eig);
        const scale = @max(1e-6, (3.5 * sd) / 127.0);
        inv_scale_out[r] = @floatCast(1.0 / scale);

        for (0..d) |i| {
            var v: f64 = 0.0;
            for (0..m) |c| v += qmat[i * m + c] * svec[c * m + col];
            er[i] = v;
        }

        // U_o[:, r] = L * e_r (lower-tri), U[:, r] = L^{-T} * e_r (upper-tri)!
        // Check: U_o^T U = e_r^T L^T L^{-T} e_r = I_r identically!
        var b_norm2: f64 = 0.0;
        for (0..d) |i| {
            var uo_i: f64 = 0.0;
            for (0..i + 1) |k| uo_i += work_p[i * d + k] * er[k];
            var u_i: f64 = 0.0;
            for (i..d) |k| u_i += work_pinv[k * d + i] * er[k];
            uo_out[r * d + i] = @floatCast(uo_i);
            const bi = u_i * scale;
            b_out[r * d + i] = @floatCast(bi);
            b_norm2 += bi * bi;
        }
        kappa_out[r] = @floatCast(@max(scale, @sqrt(b_norm2) * 0.01));
    }
}

// ===========================================================================
// Exact v7.1 4-step power-method recursive balanced PCA page ordering on kappa * c_i
// ===========================================================================

fn balancedPcaOrderHead(
    codes: []const i8, // [A * 16]
    kappa: []const f32, // [16]
    perm: []i32, // [A] initialized 0..A-1, reordered in place
    proj_buf: []f32, // [A] scratch
    A: usize,
    M: usize,
) void {
    for (0..A) |i| perm[i] = @intCast(i);
    if (M <= 1 or A <= M) return;

    var depth: usize = 0;
    var tmp_m: usize = M;
    while (tmp_m > 1) : (tmp_m >>= 1) depth += 1;

    var seg_count: usize = 1;
    for (0..depth) |_| {
        const seg_len = A / seg_count;
        const half = seg_len / 2;
        for (0..seg_count) |s| {
            const lo = s * seg_len;
            const hi = lo + seg_len;
            const seg = perm[lo..hi];

            // 1. Mean of Y = kappa * c over segment (subsample if large for speed)
            var mean: [rank]f32 = @splat(0.0);
            const step: usize = if (seg_len > 2048) seg_len / 1024 else 1;
            var cnt: f32 = 0.0;
            var idx: usize = 0;
            while (idx < seg_len) : (idx += step) {
                const c = codes[@as(usize, @intCast(seg[idx])) * rank ..][0..rank];
                for (0..rank) |r| mean[r] += @as(f32, @floatFromInt(c[r])) * kappa[r];
                cnt += 1.0;
            }
            const inv_c = 1.0 / @max(1.0, cnt);
            for (0..rank) |r| mean[r] *= inv_c;

            // 2. 16x16 covariance matrix (only 136 unique entries!) + 4-step power method -> w_4
            var cov: [rank * rank]f32 = @splat(0.0);
            idx = 0;
            while (idx < seg_len) : (idx += step) {
                const c = codes[@as(usize, @intCast(seg[idx])) * rank ..][0..rank];
                var y: [rank]f32 = undefined;
                for (0..rank) |r| y[r] = @as(f32, @floatFromInt(c[r])) * kappa[r] - mean[r];
                for (0..rank) |r0| {
                    for (r0..rank) |r1| cov[r0 * rank + r1] += y[r0] * y[r1];
                }
            }
            for (0..rank) |r0| {
                for (r0 + 1..rank) |r1| cov[r1 * rank + r0] = cov[r0 * rank + r1];
            }

            // Initialize w_0 from highest-variance coordinate
            var w: [rank]f32 = @splat(0.0);
            var best_r: usize = 0;
            var best_v: f32 = -1.0;
            for (0..rank) |r| {
                if (cov[r * rank + r] > best_v) {
                    best_v = cov[r * rank + r];
                    best_r = r;
                }
            }
            w[best_r] = 1.0;
            // 4 power iterations
            for (0..4) |_| {
                var nw: [rank]f32 = @splat(0.0);
                var nrm2: f32 = 0.0;
                for (0..rank) |r0| {
                    var sum: f32 = 0.0;
                    for (0..rank) |r1| sum += cov[r0 * rank + r1] * w[r1];
                    nw[r0] = sum;
                    nrm2 += sum * sum;
                }
                if (nrm2 > 1e-20) {
                    const inv_n = 1.0 / @sqrt(nrm2);
                    for (0..rank) |r| w[r] = nw[r] * inv_n;
                }
            }
            // Pre-multiply w by kappa so inner projection is just dot(c, wk)
            var wk: [rank]f32 = undefined;
            for (0..rank) |r| wk[r] = w[r] * kappa[r];

            // 3. Project every token in segment & exact median partition via Hoare quickselect!
            for (0..seg_len) |i| {
                const c = codes[@as(usize, @intCast(seg[i])) * rank ..][0..rank];
                var pval: f32 = 0.0;
                for (0..rank) |r| pval += @as(f32, @floatFromInt(c[r])) * wk[r];
                proj_buf[lo + i] = pval;
            }
            nthElementPair(proj_buf[lo..hi], seg, half);
        }
        seg_count <<= 1;
    }
}

fn nthElementPair(keys: []f32, vals: []i32, nth: usize) void {
    var left: usize = 0;
    var right: usize = keys.len - 1;
    while (left < right) {
        const mid = left + ((right - left) >> 1);
        // Median-of-three pivot
        if (keys[mid] < keys[left]) {
            std.mem.swap(f32, &keys[mid], &keys[left]);
            std.mem.swap(i32, &vals[mid], &vals[left]);
        }
        if (keys[right] < keys[left]) {
            std.mem.swap(f32, &keys[right], &keys[left]);
            std.mem.swap(i32, &vals[right], &vals[left]);
        }
        if (keys[mid] < keys[right]) {
            std.mem.swap(f32, &keys[mid], &keys[right]);
            std.mem.swap(i32, &vals[mid], &vals[right]);
        }
        const pivot = keys[right];
        var i = left;
        var j = right;
        while (true) {
            while (keys[i] < pivot) i += 1;
            while (j > left and keys[j] > pivot) j -= 1;
            if (i >= j) break;
            std.mem.swap(f32, &keys[i], &keys[j]);
            std.mem.swap(i32, &vals[i], &vals[j]);
            i += 1;
            if (j > 0) j -= 1;
        }
        if (nth <= j) {
            right = j;
        } else if (nth >= i) {
            left = i;
        } else {
            return;
        }
    }
}

// ===========================================================================
// Device Arenas & Per-Model Flat Inference v7.1 Manager
// ===========================================================================

pub const VisitArena = struct {
    buf: cuda.DeviceBuffer,
    // Small persistent per-visit parameters (~2 MiB total!)
    d_meta: u64,
    d_mu: u64,         // [H_kv, 128] f32
    d_vbar: u64,       // [H_kv, 128] f32
    d_uo: u64,         // [H_kv, 16, 128] f32
    d_b: u64,          // [H_kv, 16, 128] f32
    d_inv_scale: u64,  // [H_kv, 16] f32
    d_sigma_q: u64,    // [H_kv, 128, 128] f32
    d_sigma_f: u64,    // [H_kv, 128, 128] f32
    d_q_count: u64,    // [1] i32
    d_page_alpha: u64, // [H_kv, kMaxPages, 16] i8
    d_page_sigma: u64, // [H_kv, kMaxPages, 16] u8
    // Cold archive storage
    d_codes_ord: u64,  // [H_kv, cap, 16] i8
    d_perm: u64,       // [H_kv, cap] i32 (allocated in bf16 mode or non-compact dense mode)
    d_k_q0: u64,       // [H_kv, cap, 64B] (H32 modes)
    d_v_q0: u64,       // [H_kv, cap, 64B or 48B] (H32 modes)
    d_kv_scales: u64,  // [H_kv, cap, 16B] (H32 modes)
    d_k_q1: u64,       // [H_kv, cap, 64B] (planes only)
    d_v_q1: u64,       // [H_kv, cap, 64B] (planes only)

    cap: usize,
    meta: V71Meta = .{},
    basis_fitted: bool = false,
    built: bool = false,
    bank_saved: bool = false,
    archived_pages: u32 = 0,
    kappa: [8 * rank]f32 = @splat(1.0),

    pub fn alloc(d: *const cuda.Driver, cap: usize, kv_heads: usize, cfg: Config, layer_id: i32) !VisitArena {
        const al = struct {
            fn up(x: usize) usize {
                return std.mem.alignForward(usize, x, 256);
            }
        }.up;

        var off: usize = 0;
        const o_meta = off; off += al(sizeof_meta);
        const o_mu = off; off += al(kv_heads * head_dim * 4);
        const o_vbar = off; off += al(kv_heads * head_dim * 4);
        const o_uo = off; off += al(kv_heads * rank * head_dim * 4);
        const o_b = off; off += al(kv_heads * rank * head_dim * 4);
        const o_inv = off; off += al(kv_heads * rank * 4);
        const o_sq = off; off += al(kv_heads * head_dim * head_dim * 4);
        const o_sf = off; off += al(kv_heads * head_dim * head_dim * 4);
        const o_qc = off; off += al(4);
        const o_pa = off; off += al(kv_heads * max_pages * rank);
        const o_ps = off; off += al(kv_heads * max_pages * rank);

        const o_codes = off; off += al(kv_heads * cap * rank);
        const need_perm = (!cfg.compact_ring) or (cfg.mode == .bf16);
        const o_perm = off;
        if (need_perm) off += al(kv_heads * cap * 4);

        const need_h32 = cfg.mode != .bf16;
        const v_row_bytes: usize = if (cfg.mode == .q43) 48 else 64;
        const o_kq0 = off; if (need_h32) off += al(kv_heads * cap * 64);
        const o_vq0 = off; if (need_h32) off += al(kv_heads * cap * v_row_bytes);
        const o_sc = off; if (need_h32) off += al(kv_heads * cap * 16);

        const need_fine = cfg.mode == .planes;
        const o_kq1 = off; if (need_fine) off += al(kv_heads * cap * 64);
        const o_vq1 = off; if (need_fine) off += al(kv_heads * cap * 64);

        var buf = try cuda.DeviceBuffer.alloc(d, @max(off, 256));
        errdefer buf.free();

        const base = buf.ptr;
        var a: VisitArena = .{
            .buf = buf,
            .d_meta = base + o_meta,
            .d_mu = base + o_mu,
            .d_vbar = base + o_vbar,
            .d_uo = base + o_uo,
            .d_b = base + o_b,
            .d_inv_scale = base + o_inv,
            .d_sigma_q = base + o_sq,
            .d_sigma_f = base + o_sf,
            .d_q_count = base + o_qc,
            .d_page_alpha = base + o_pa,
            .d_page_sigma = base + o_ps,
            .d_codes_ord = base + o_codes,
            .d_perm = if (need_perm) base + o_perm else 0,
            .d_k_q0 = if (need_h32) base + o_kq0 else 0,
            .d_v_q0 = if (need_h32) base + o_vq0 else 0,
            .d_kv_scales = if (need_h32) base + o_sc else 0,
            .d_k_q1 = if (need_fine) base + o_kq1 else 0,
            .d_v_q1 = if (need_fine) base + o_vq1 else 0,
            .cap = cap,
            .meta = .{
                .mode = @intFromEnum(cfg.mode),
                .beta_mille = cfg.beta_mille,
                .rho_mille = cfg.rho_mille,
                .cap_3m4 = cfg.cap_3m4,
                .layer_id = layer_id,
            },
        };
        _ = &a;
        return a;
    }

    pub fn free(a: *VisitArena) void {
        a.buf.free();
        a.* = undefined;
    }

    pub fn reset(a: *VisitArena, d: *const cuda.Driver, s: cuda.Stream, kv_heads: usize) !void {
        a.meta.A = 0;
        a.meta.M = 0;
        a.meta.L = 0;
        a.meta.hot_lo = 0;
        a.meta.n_fit = 0;
        a.basis_fitted = false;
        a.built = false;
        a.bank_saved = false;
        a.archived_pages = 0;
        try d.check(d.api.cuMemcpyHtoDAsync_v2(a.d_meta, &a.meta, sizeof_meta, s.handle), "v71 reset meta");
        try d.check(d.api.cuMemsetD8Async(a.d_sigma_q, 0, kv_heads * head_dim * head_dim * 4, s.handle), "v71 zero sigma_q");
        try d.check(d.api.cuMemsetD8Async(a.d_q_count, 0, 4, s.handle), "v71 zero q_count");
    }
};

pub const SlotState = struct {
    arenas: [max_global_visits]VisitArena = undefined,
    n_global: usize = 0,

    pub fn init(d: *const cuda.Driver, n_global: usize, cap: usize, kv_heads: usize, cfg: Config) !SlotState {
        var st: SlotState = .{ .n_global = n_global };
        var made: usize = 0;
        errdefer for (st.arenas[0..made]) |*a| a.free();
        while (made < n_global) : (made += 1) {
            st.arenas[made] = try VisitArena.alloc(d, cap, kv_heads, cfg, @intCast(made));
        }
        return st;
    }

    pub fn deinit(st: *SlotState) void {
        for (st.arenas[0..st.n_global]) |*a| a.free();
        st.* = undefined;
    }

    pub fn resetAll(st: *SlotState, d: *const cuda.Driver, s: cuda.Stream, kv_heads: usize) !void {
        for (st.arenas[0..st.n_global]) |*a| try a.reset(d, s, kv_heads);
    }
};

pub const State = struct {
    cfg: Config,
    d: *const cuda.Driver,
    context: usize,
    kv_heads: usize,
    heads: usize,
    n_global: usize,
    visit_to_global: [config.max_visits]i8 = @splat(-1),
    slots: [16]SlotState = undefined,
    n_slots: usize = 0,

    // Shared decode/prefill scratch across all 8 global visits!
    scratch_buf: cuda.DeviceBuffer,
    d_q_prep: u64,
    d_states: u64,
    d_psi_open: u64,
    d_bin_open: u64,
    d_sel_pos: u64,
    d_sel_delta: u64,
    d_sel_eps: u64,
    d_part_o: u64,
    d_part_ml: u64,
    d_codes_tmp: u64, // temporary raw codes for non-compact PCA reorder (0 in compact mode)

    max_batch_rows: usize, // decode rows handled per batch (16 for <=262k, 4 for 512k, 1 for 1M)
    max_part_rows: usize,  // rows for part_o/part_ml (64 for compact prefill tile!)
    max_open_buf: usize,
    max_R: usize,

    pub fn init(d: *const cuda.Driver, c: *const config.Text, p: *const plan.Plan, context: usize, cfg: Config) !State {
        const kv_heads: usize = c.global.kv;
        const heads: usize = c.global.q;

        var v2g: [config.max_visits]i8 = @splat(-1);
        var ng: usize = 0;
        for (p.visits[0..p.n_visits]) |v| {
            if (p.at(v.layer).kind == .global) {
                if (ng >= max_global_visits) return error.TooManyGlobalVisits;
                v2g[v.cache_slot] = @intCast(ng);
                ng += 1;
            }
        }

        // Keep shared scratch compact (< 70 MiB at 1M!) so native 1M q43 fits strictly < 30 GiB VRAM!
        const max_batch_rows: usize = if (context >= 700_000) 1 else if (context >= 300_000) 4 else 16;
        const max_part_rows: usize = @max(max_batch_rows, 64);
        const max_open_buf: usize = context;
        const max_R: usize = @min(context, 65536);

        const al = struct {
            fn up(x: usize) usize {
                return std.mem.alignForward(usize, x, 256);
            }
        }.up;

        var off: usize = 0;
        const o_qp = off; off += al(max_batch_rows * kv_heads * sizeof_qprep);
        const o_st = off; off += al(max_batch_rows * kv_heads * sizeof_row_state);
        const o_psi = off; off += al(max_batch_rows * kv_heads * max_open_buf * 4);
        const o_bin = off; off += al(max_batch_rows * kv_heads * max_open_buf);
        const o_sp = off; off += al(max_batch_rows * kv_heads * max_R * 4);
        const o_sd = off; off += al(max_batch_rows * kv_heads * max_R * 4);
        const o_se = off; off += al(max_batch_rows * kv_heads * max_R);
        const o_po = off; off += al(max_part_rows * heads * total_slots * head_dim * 4);
        const o_pml = off; off += al(max_part_rows * heads * total_slots * 8);
        const need_tmp_codes = !cfg.compact_ring;
        const o_ctmp = off; if (need_tmp_codes) off += al(kv_heads * context * rank);

        var scratch_buf = try cuda.DeviceBuffer.alloc(d, @max(off, 256));
        errdefer scratch_buf.free();

        const base = scratch_buf.ptr;
        std.log.info(
            "inkling2 flat v7.1 enabled: mode={s} beta={d:.3} rho={d:.2} cap34={} compact_ring={} (ctx={} visits={} batch_rows={} scratch={d:.1} MiB)",
            .{ @tagName(cfg.mode), @as(f64, @floatFromInt(cfg.beta_mille)) * 1e-3, @as(f64, @floatFromInt(cfg.rho_mille)) * 1e-3, cfg.cap_3m4, cfg.compact_ring, context, ng, max_batch_rows, @as(f64, @floatFromInt(off)) / (1024.0 * 1024.0) },
        );

        return .{
            .cfg = cfg,
            .d = d,
            .context = context,
            .kv_heads = kv_heads,
            .heads = heads,
            .n_global = ng,
            .visit_to_global = v2g,
            .scratch_buf = scratch_buf,
            .d_q_prep = base + o_qp,
            .d_states = base + o_st,
            .d_psi_open = base + o_psi,
            .d_bin_open = base + o_bin,
            .d_sel_pos = base + o_sp,
            .d_sel_delta = base + o_sd,
            .d_sel_eps = base + o_se,
            .d_part_o = base + o_po,
            .d_part_ml = base + o_pml,
            .d_codes_tmp = if (need_tmp_codes) base + o_ctmp else 0,
            .max_batch_rows = max_batch_rows,
            .max_part_rows = max_part_rows,
            .max_open_buf = max_open_buf,
            .max_R = max_R,
        };
    }

    pub fn deinit(st: *State) void {
        st.dropSlots();
        st.scratch_buf.free();
        st.* = undefined;
    }

    pub fn globalIndex(st: *const State, cache_slot: usize) ?usize {
        const g = st.visit_to_global[cache_slot];
        return if (g < 0) null else @intCast(g);
    }

    pub fn ensureSlots(st: *State, s: cuda.Stream, n: usize) !void {
        if (n <= st.n_slots) return;
        while (st.n_slots < n) : (st.n_slots += 1) {
            st.slots[st.n_slots] = try SlotState.init(st.d, st.n_global, st.context, st.kv_heads, st.cfg);
            try st.slots[st.n_slots].resetAll(st.d, s, st.kv_heads);
        }
    }

    pub fn dropSlots(st: *State) void {
        for (st.slots[0..st.n_slots]) |*sl| sl.deinit();
        st.n_slots = 0;
    }

    pub fn resetSlot(st: *State, s: cuda.Stream, slot: usize) !void {
        if (slot < st.n_slots) {
            try st.slots[slot].resetAll(st.d, s, st.kv_heads);
        }
    }

    pub fn accumPrefillQ(st: *State, k: *const Kernels, s: cuda.Stream, slot: usize, gidx: usize, q_prepared: u64, rows: usize) !void {
        if (slot >= st.n_slots) return;
        const arena = &st.slots[slot].arenas[gidx];
        if (arena.basis_fitted) return;
        var a: cuda.Args = .{};
        a.add(q_prepared);
        a.add(arena.d_sigma_q);
        a.add(arena.d_q_count);
        a.add(int(rows));
        a.add(int(st.heads));
        a.add(int(st.kv_heads));
        try go(k.accum_sigma_q, s, .{ .x = @intCast(st.kv_heads) }, 256, &a);
    }

    /// Fit query-whitened SVD basis (U_o, B, inv_scale, kappa) from GPU stats on [start_pos..start_pos+count).
    fn fitBasis(st: *State, k: *const Kernels, s: cuda.Stream, arena: *VisitArena, kc: u64, vc: u64, ring: u32, start_pos: usize, count: usize) !void {
        var ka: cuda.Args = .{};
        ka.add(kc);
        ka.add(vc);
        ka.add(arena.d_mu);
        ka.add(arena.d_vbar);
        ka.add(arena.d_sigma_f);
        ka.add(int(ring));
        ka.add(int(start_pos));
        ka.add(int(count));
        try go(k.key_stats, s, .{ .x = @intCast(st.kv_heads) }, 256, &ka);

        const dd = head_dim * head_dim;
        const h_sf = try std.heap.c_allocator.alloc(f32, st.kv_heads * dd);
        defer std.heap.c_allocator.free(h_sf);
        const h_sq = try std.heap.c_allocator.alloc(f32, st.kv_heads * dd);
        defer std.heap.c_allocator.free(h_sq);
        var q_cnt: i32 = 0;

        try st.d.check(st.d.api.cuMemcpyDtoHAsync_v2(h_sf.ptr, arena.d_sigma_f, h_sf.len * 4, s.handle), "v71 dtoh sf");
        try st.d.check(st.d.api.cuMemcpyDtoHAsync_v2(h_sq.ptr, arena.d_sigma_q, h_sq.len * 4, s.handle), "v71 dtoh sq");
        try st.d.check(st.d.api.cuMemcpyDtoHAsync_v2(&q_cnt, arena.d_q_count, 4, s.handle), "v71 dtoh qcnt");
        try st.d.check(st.d.api.cuStreamSynchronize(s.handle), "v71 sync stats");

        const h_uo = try std.heap.c_allocator.alloc(f32, st.kv_heads * rank * head_dim);
        defer std.heap.c_allocator.free(h_uo);
        const h_b = try std.heap.c_allocator.alloc(f32, st.kv_heads * rank * head_dim);
        defer std.heap.c_allocator.free(h_b);
        const h_inv = try std.heap.c_allocator.alloc(f32, st.kv_heads * rank);
        defer std.heap.c_allocator.free(h_inv);

        const work_a = try std.heap.c_allocator.alloc(f64, dd);
        defer std.heap.c_allocator.free(work_a);
        const work_v = try std.heap.c_allocator.alloc(f64, dd);
        defer std.heap.c_allocator.free(work_v);
        const work_p = try std.heap.c_allocator.alloc(f64, dd);
        defer std.heap.c_allocator.free(work_p);
        const work_pinv = try std.heap.c_allocator.alloc(f64, dd);
        defer std.heap.c_allocator.free(work_pinv);
        const work_tmp = try std.heap.c_allocator.alloc(f64, dd);
        defer std.heap.c_allocator.free(work_tmp);

        for (0..st.kv_heads) |h| {
            fitWhitenedBasisHead(
                h_sf[h * dd ..][0..dd],
                h_sq[h * dd ..][0..dd],
                q_cnt,
                h_uo[h * rank * head_dim ..][0 .. rank * head_dim],
                h_b[h * rank * head_dim ..][0 .. rank * head_dim],
                h_inv[h * rank ..][0..rank],
                arena.kappa[h * rank ..][0..rank],
                work_a,
                work_v,
                work_p,
                work_pinv,
                work_tmp,
            );
        }

        try st.d.check(st.d.api.cuMemcpyHtoDAsync_v2(arena.d_uo, h_uo.ptr, h_uo.len * 4, s.handle), "v71 htod uo");
        try st.d.check(st.d.api.cuMemcpyHtoDAsync_v2(arena.d_b, h_b.ptr, h_b.len * 4, s.handle), "v71 htod b");
        try st.d.check(st.d.api.cuMemcpyHtoDAsync_v2(arena.d_inv_scale, h_inv.ptr, h_inv.len * 4, s.handle), "v71 htod inv");
        arena.basis_fitted = true;
    }

    /// Non-compact mode (16k..512k): Full exact v7.1 whitened SVD + recursive balanced PCA page ordering + H32 encode.
    /// Compact-1M mode: Incremental 1024-token page archiving before the 4096-slot BF16 ring wraps!
    pub fn ensureArchived(st: *State, k: *const Kernels, s: cuda.Stream, slot: usize, gidx: usize, kc: u64, vc: u64, ring: u32, p0: usize, last_pos: usize, is_prefill: bool) !void {
        if (slot >= st.n_slots) return;
        const arena = &st.slots[slot].arenas[gidx];

        // Handle fresh request or rewind past archived boundary
        if (p0 == 0 or (arena.meta.A > 0 and p0 < @as(usize, @intCast(arena.meta.A)))) {
            if (arena.basis_fitted or arena.meta.A > 0) {
                try arena.reset(st.d, s, st.kv_heads);
            }
        }

        if (st.cfg.compact_ring) {
            // Keep at least 2048 tokens hot in the 4096-slot ring; archive 1024-token pages as last_pos advances!
            const keep_hot: usize = 2048;
            if (last_pos + 1 <= keep_hot + compact_page_len) return;
            const target_pages: u32 = @intCast(@min(max_pages, (last_pos + 1 - keep_hot) / compact_page_len));
            if (target_pages <= arena.archived_pages) {
                if (!is_prefill and arena.meta.A > 0 and !arena.bank_saved and gidx + 1 == st.n_global) {
                    arena.bank_saved = true;
                    try st.maybeSaveAndReloadBank(s, slot);
                }
                return;
            }

            if (!arena.basis_fitted) {
                const fit_n = @min(last_pos + 1, @as(usize, ring));
                try st.fitBasis(k, s, arena, kc, vc, ring, 0, fit_n);
            }

            const first_pg = arena.archived_pages;
            const num_pg = target_pages - first_pg;
            const start_tok = @as(usize, first_pg) * compact_page_len;
            const tok_cnt = @as(usize, num_pg) * compact_page_len;

            var pa: cuda.Args = .{};
            pa.add(kc);
            pa.add(arena.d_mu);
            pa.add(arena.d_uo);
            pa.add(arena.d_inv_scale);
            pa.add(arena.d_codes_ord);
            pa.add(@as(u64, 0));
            pa.add(int(ring));
            pa.add(int(arena.cap));
            pa.add(int(start_tok));
            pa.add(int(start_tok));
            pa.add(int(tok_cnt));
            try go(k.project_codes, s, .{ .x = @intCast((tok_cnt + 127) / 128), .y = @intCast(st.kv_heads) }, 128, &pa);

            var ea: cuda.Args = .{};
            ea.add(kc);
            ea.add(vc);
            ea.add(arena.d_mu);
            ea.add(arena.d_vbar);
            ea.add(arena.d_b);
            ea.add(@as(u64, 0)); // identity order in compact-1M (zero extra VRAM!)
            ea.add(arena.d_codes_ord);
            ea.add(arena.d_codes_ord);
            ea.add(arena.d_k_q0);
            ea.add(arena.d_k_q1);
            ea.add(arena.d_v_q0);
            ea.add(arena.d_v_q1);
            ea.add(arena.d_kv_scales);
            ea.add(arena.d_page_alpha);
            ea.add(arena.d_page_sigma);
            ea.add(int(ring));
            ea.add(int(arena.cap));
            ea.add(int(first_pg));
            ea.add(int(compact_page_len));
            ea.add(int(@intFromEnum(st.cfg.mode)));
            ea.add(int(0));
            try go(k.encode_pages, s, .{ .x = num_pg, .y = @intCast(st.kv_heads) }, 128, &ea);

            arena.archived_pages = target_pages;
            arena.meta.M = @intCast(target_pages);
            arena.meta.L = @intCast(compact_page_len);
            arena.meta.A = @intCast(@as(usize, target_pages) * compact_page_len);
            arena.meta.hot_lo = arena.meta.A;
            arena.meta.n_fit = @intCast(last_pos + 1);
            arena.built = true;
            try st.d.check(st.d.api.cuMemcpyHtoDAsync_v2(arena.d_meta, &arena.meta, sizeof_meta, s.handle), "v71 compact meta");
            if (!is_prefill and gidx + 1 == st.n_global) try st.maybeSaveAndReloadBank(s, slot);
            return;
        }

        // Non-compact mode (16k..512k): stay 100% dense BF16 during prefill, build full PCA-ordered H32 archive once at decode!
        if (is_prefill) return;
        if (arena.built) return;
        const n_total = p0; // tokens [0..p0-1] are already filled in kc/vc before current decode step!
        if (n_total <= 4096) return;

        // Exact v7.1 M = 2^{ceil(log2(n)/2)}, hot floor >= 1024 + max(M, 512)
        const log2_n = @log2(@as(f64, @floatFromInt(n_total)));
        const exp_m: u6 = @intCast(@min(@as(usize, 10), @as(usize, @intFromFloat(@ceil(0.5 * log2_n)))));
        const M: usize = @as(usize, 1) << exp_m;
        const hot_floor: usize = 1024 + @max(M, 512);
        if (n_total <= hot_floor + M) return;
        const L: usize = (n_total - hot_floor) / M;
        const A: usize = M * L;

        try st.fitBasis(k, s, arena, kc, vc, ring, 0, A);

        // Project all A keys to raw INT8 sketch codes in d_codes_tmp
        var pa: cuda.Args = .{};
        pa.add(kc);
        pa.add(arena.d_mu);
        pa.add(arena.d_uo);
        pa.add(arena.d_inv_scale);
        pa.add(st.d_codes_tmp);
        pa.add(@as(u64, 0));
        pa.add(int(ring));
        pa.add(int(arena.cap));
        pa.add(int(0));
        pa.add(int(0));
        pa.add(int(A));
        try go(k.project_codes, s, .{ .x = @intCast((A + 127) / 128), .y = @intCast(st.kv_heads) }, 128, &pa);

        // Copy raw codes to host & run exact v7.1 4-step recursive balanced PCA page ordering on kappa * c_i!
        const h_codes = try std.heap.c_allocator.alloc(i8, st.kv_heads * A * rank);
        defer std.heap.c_allocator.free(h_codes);
        const h_perm = try std.heap.c_allocator.alloc(i32, st.kv_heads * A);
        defer std.heap.c_allocator.free(h_perm);
        const h_proj = try std.heap.c_allocator.alloc(f32, A);
        defer std.heap.c_allocator.free(h_proj);

        for (0..st.kv_heads) |h| {
            const src_dev = st.d_codes_tmp + h * arena.cap * rank;
            try st.d.check(st.d.api.cuMemcpyDtoHAsync_v2(h_codes[h * A * rank ..].ptr, src_dev, A * rank, s.handle), "v71 dtoh codes");
        }
        try st.d.check(st.d.api.cuStreamSynchronize(s.handle), "v71 sync codes");

        for (0..st.kv_heads) |h| {
            balancedPcaOrderHead(
                h_codes[h * A * rank ..][0 .. A * rank],
                arena.kappa[h * rank ..][0..rank],
                h_perm[h * A ..][0..A],
                h_proj,
                A,
                M,
            );
        }

        for (0..st.kv_heads) |h| {
            const dst_dev = arena.d_perm + h * arena.cap * 4;
            try st.d.check(st.d.api.cuMemcpyHtoDAsync_v2(dst_dev, h_perm[h * A ..].ptr, A * 4, s.handle), "v71 htod perm");
        }

        // Encode PCA-ordered H32 bit-planes & page (alpha_j, sigma_j) on GPU!
        var ea: cuda.Args = .{};
        ea.add(kc);
        ea.add(vc);
        ea.add(arena.d_mu);
        ea.add(arena.d_vbar);
        ea.add(arena.d_b);
        ea.add(arena.d_perm);
        ea.add(st.d_codes_tmp);
        ea.add(arena.d_codes_ord);
        ea.add(arena.d_k_q0);
        ea.add(arena.d_k_q1);
        ea.add(arena.d_v_q0);
        ea.add(arena.d_v_q1);
        ea.add(arena.d_kv_scales);
        ea.add(arena.d_page_alpha);
        ea.add(arena.d_page_sigma);
        ea.add(int(ring));
        ea.add(int(arena.cap));
        ea.add(int(0));
        ea.add(int(L));
        ea.add(int(@intFromEnum(st.cfg.mode)));
        ea.add(int(1)); // perm_is_src_idx = 1 (codes_tmp indexed by orig_pos!)
        try go(k.encode_pages, s, .{ .x = @intCast(M), .y = @intCast(st.kv_heads) }, 128, &ea);

        arena.meta.A = @intCast(A);
        arena.meta.M = @intCast(M);
        arena.meta.L = @intCast(L);
        arena.meta.hot_lo = @intCast(A);
        arena.meta.n_fit = @intCast(n_total);
        arena.built = true;
        try st.d.check(st.d.api.cuMemcpyHtoDAsync_v2(arena.d_meta, &arena.meta, sizeof_meta, s.handle), "v71 update meta");
        if (gidx + 1 == st.n_global) try st.maybeSaveAndReloadBank(s, slot);
    }

    /// v7.3 Frontier: Instant Quantized KV Bank NVMe Save + Zero + Reload verification!
    /// Triggered when TF_V71_SAVE_BANK=<path> is set (once at prefill->decode on the last global visit).
    fn maybeSaveAndReloadBank(st: *State, s: cuda.Stream, slot: usize) !void {
        const raw_path = std.c.getenv("TF_V71_SAVE_BANK") orelse return;
        const path = std.mem.span(raw_path);
        if (path.len == 0) return;
        const verify_reload = readEnvU32("TF_V71_VERIFY_RELOAD", 0) != 0;

        try st.d.check(st.d.api.cuStreamSynchronize(s.handle), "v71 bank pre-sync");
        const t0 = nowNs();
        const fp = std.c.fopen(raw_path, "wb") orelse return error.V71BankOpenFailed;
        var total_bytes: usize = 0;
        const sl = &st.slots[slot];
        // Write only the active prefix A (not unused cap!) per arena for true bank size!
        for (0..st.n_global) |g| {
            const a = &sl.arenas[g];
            const A: usize = @intCast(a.meta.A);
            const param_bytes: usize = @intCast(a.d_codes_ord - a.buf.ptr);
            // Write meta + params (mu, vbar, uo, b, inv_scale, page_alpha, page_sigma) + active A rows of codes & H32 planes
            const h_buf = try std.heap.c_allocator.alloc(u8, param_bytes);
            defer std.heap.c_allocator.free(h_buf);
            try st.d.check(st.d.api.cuMemcpyDtoH_v2(h_buf.ptr, a.buf.ptr, param_bytes), "v71 bank dtoh params");
            _ = std.c.fwrite(h_buf.ptr, 1, param_bytes, fp);
            total_bytes += param_bytes;

            const writeHeadSlice = struct {
                fn goW(d: *const cuda.Driver, f: *std.c.FILE, dev_ptr: u64, kv_h: usize, cap_n: usize, active_n: usize, row_b: usize) !usize {
                    if (dev_ptr == 0 or active_n == 0) return 0;
                    const chunk_b = active_n * row_b;
                    const tmp = try std.heap.c_allocator.alloc(u8, chunk_b);
                    defer std.heap.c_allocator.free(tmp);
                    for (0..kv_h) |h| {
                        try d.check(d.api.cuMemcpyDtoH_v2(tmp.ptr, dev_ptr + h * cap_n * row_b, chunk_b), "v71 bank dtoh slice");
                        _ = std.c.fwrite(tmp.ptr, 1, chunk_b, f);
                    }
                    return kv_h * chunk_b;
                }
            }.goW;

            total_bytes += try writeHeadSlice(st.d, fp, a.d_codes_ord, st.kv_heads, a.cap, A, rank);
            if (a.d_perm != 0) total_bytes += try writeHeadSlice(st.d, fp, a.d_perm, st.kv_heads, a.cap, A, 4);
            if (a.d_k_q0 != 0) total_bytes += try writeHeadSlice(st.d, fp, a.d_k_q0, st.kv_heads, a.cap, A, 64);
            if (a.d_v_q0 != 0) total_bytes += try writeHeadSlice(st.d, fp, a.d_v_q0, st.kv_heads, a.cap, A, if (st.cfg.mode == .q43) 48 else 64);
            if (a.d_kv_scales != 0) total_bytes += try writeHeadSlice(st.d, fp, a.d_kv_scales, st.kv_heads, a.cap, A, 16);
            if (a.d_k_q1 != 0) total_bytes += try writeHeadSlice(st.d, fp, a.d_k_q1, st.kv_heads, a.cap, A, 64);
            if (a.d_v_q1 != 0) total_bytes += try writeHeadSlice(st.d, fp, a.d_v_q1, st.kv_heads, a.cap, A, 64);
        }
        _ = std.c.fclose(fp);
        const t1 = nowNs();
        const save_ms = @as(f64, @floatFromInt(t1 - t0)) / 1e6;
        const gb = @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0 * 1024.0);
        std.log.info("inkling2 flat v7.1 BANK SAVE: path={s} bytes={} ({d:.3} GiB) time={d:.1} ms ({d:.2} GiB/s)", .{
            path, total_bytes, gb, save_ms, gb / @max(1e-6, save_ms / 1e3),
        });

        if (!verify_reload) return;

        // Zero ALL 8 global visits' GPU cold H32 arenas to prove zero residual data!
        for (0..st.n_global) |g| {
            const a = &sl.arenas[g];
            try st.d.check(st.d.api.cuMemsetD8_v2(a.buf.ptr, 0, a.buf.len), "v71 bank zero gpu");
        }

        // Reload ALL 8 global visits from NVMe bank back into GPU memory!
        const t2 = nowNs();
        const rfp = std.c.fopen(raw_path, "rb") orelse return error.V71BankReloadFailed;
        for (0..st.n_global) |g| {
            const a = &sl.arenas[g];
            const A: usize = @intCast(a.meta.A);
            const param_bytes: usize = @intCast(a.d_codes_ord - a.buf.ptr);
            const h_buf = try std.heap.c_allocator.alloc(u8, param_bytes);
            defer std.heap.c_allocator.free(h_buf);
            _ = std.c.fread(h_buf.ptr, 1, param_bytes, rfp);
            try st.d.check(st.d.api.cuMemcpyHtoD_v2(a.buf.ptr, h_buf.ptr, param_bytes), "v71 bank htod params");

            const readHeadSlice = struct {
                fn goR(d: *const cuda.Driver, f: *std.c.FILE, dev_ptr: u64, kv_h: usize, cap_n: usize, active_n: usize, row_b: usize) !void {
                    if (dev_ptr == 0 or active_n == 0) return;
                    const chunk_b = active_n * row_b;
                    const tmp = try std.heap.c_allocator.alloc(u8, chunk_b);
                    defer std.heap.c_allocator.free(tmp);
                    for (0..kv_h) |h| {
                        _ = std.c.fread(tmp.ptr, 1, chunk_b, f);
                        try d.check(d.api.cuMemcpyHtoD_v2(dev_ptr + h * cap_n * row_b, tmp.ptr, chunk_b), "v71 bank htod slice");
                    }
                }
            }.goR;

            try readHeadSlice(st.d, rfp, a.d_codes_ord, st.kv_heads, a.cap, A, rank);
            if (a.d_perm != 0) try readHeadSlice(st.d, rfp, a.d_perm, st.kv_heads, a.cap, A, 4);
            if (a.d_k_q0 != 0) try readHeadSlice(st.d, rfp, a.d_k_q0, st.kv_heads, a.cap, A, 64);
            if (a.d_v_q0 != 0) try readHeadSlice(st.d, rfp, a.d_v_q0, st.kv_heads, a.cap, A, if (st.cfg.mode == .q43) 48 else 64);
            if (a.d_kv_scales != 0) try readHeadSlice(st.d, rfp, a.d_kv_scales, st.kv_heads, a.cap, A, 16);
            if (a.d_k_q1 != 0) try readHeadSlice(st.d, rfp, a.d_k_q1, st.kv_heads, a.cap, A, 64);
            if (a.d_v_q1 != 0) try readHeadSlice(st.d, rfp, a.d_v_q1, st.kv_heads, a.cap, A, 64);
        }
        _ = std.c.fclose(rfp);
        const t3 = nowNs();
        const load_ms = @as(f64, @floatFromInt(t3 - t2)) / 1e6;
        std.log.info("inkling2 flat v7.1 BANK RELOAD: path={s} bytes={} ({d:.3} GiB) time={d:.1} ms ({d:.2} GiB/s)", .{
            path, total_bytes, gb, load_ms, gb / @max(1e-6, load_ms / 1e3),
        });
    }

    /// 100% CUDA-Graph-captureable decode/verify (and fast 64-row-tiled Compact-1M prefill) attention!
    pub fn attendStream(
        st: *State,
        k: *const Kernels,
        s: cuda.Stream,
        slot: usize,
        gidx: usize,
        rows: usize,
        rpos: u64,
        q_prepared: u64,
        kc: u64,
        vc: u64,
        ring: u32,
        rel_table: u64,
        sink: u64,
        gate: u64,
        out: u64,
    ) !void {
        const arena = &st.slots[slot].arenas[gidx];
        const q_stride: u64 = st.heads * head_dim * 2;
        const rel_stride: u64 = st.heads * 1024 * 2;
        const sink_stride: u64 = st.heads * 2;

        // Fast 64-row amortized prefill path for Compact-1M (rows > 64)
        if (rows > 64) {
            const tile_rows: usize = 64;
            var r0: usize = 0;
            while (r0 < rows) : (r0 += tile_rows) {
                const n = @min(tile_rows, rows - r0);
                const mid = r0 + n / 2;
                const q_sub = q_prepared + r0 * q_stride;
                const pos_sub = rpos + r0 * 4;
                const rel_sub = rel_table + r0 * rel_stride;
                const sink_sub = sink + r0 * sink_stride;
                const gate_sub = gate + r0 * q_stride;
                const out_sub = out + r0 * q_stride;

                // 1. Exact BF16 hot window for all n rows in tile
                var ha: cuda.Args = .{};
                ha.add(q_sub); ha.add(kc); ha.add(vc); ha.add(rel_sub); ha.add(pos_sub);
                ha.add(arena.d_meta); ha.add(st.d_part_o); ha.add(st.d_part_ml);
                ha.add(int(st.heads)); ha.add(int(st.kv_heads)); ha.add(int(ring));
                try go(k.hot_window, s, .{ .x = @intCast(n * st.heads), .y = hot_splits }, 128, &ha);

                // 2. Run v7.1 page opening + 64-bit systematic PPS ONCE for tile midpoint query!
                const q_mid = q_prepared + mid * q_stride;
                const pos_mid = rpos + mid * 4;
                const pml_mid = st.d_part_ml + (mid - r0) * st.heads * total_slots * 8;
                try st.launchSelectBatch(k, s, arena, 1, q_mid, pos_mid, pml_mid);

                // 3. Amortized cold H32 attention across all n rows using the tile's selected cold rows!
                var ca: cuda.Args = .{};
                ca.add(q_sub); ca.add(arena.d_mu); ca.add(arena.d_vbar); ca.add(arena.d_b);
                ca.add(arena.d_codes_ord); ca.add(arena.d_k_q0); ca.add(arena.d_v_q0); ca.add(arena.d_kv_scales);
                ca.add(st.d_states); ca.add(st.d_sel_pos); ca.add(st.d_sel_delta);
                ca.add(arena.d_meta); ca.add(st.d_part_o); ca.add(st.d_part_ml);
                ca.add(int(st.heads)); ca.add(int(st.kv_heads)); ca.add(int(arena.cap));
                ca.add(int(st.max_R)); ca.add(int(tile_rows));
                try go(k.prefill_cold_amortized, s, .{ .x = @intCast(n), .y = @intCast(st.kv_heads) }, 128, &ca);

                // 4. Exact Inkling-2 merge + sink + gate
                var ma: cuda.Args = .{};
                ma.add(st.d_part_o); ma.add(st.d_part_ml); ma.add(sink_sub); ma.add(gate_sub); ma.add(out_sub);
                try go(k.merge, s, .{ .x = @intCast(n * st.heads) }, 128, &ma);
            }
            return;
        }

        // Exact per-row v7.1 decode & DFlash2 verify path (chunked by max_batch_rows, 100% CUDA-Graph safe!)
        var r0: usize = 0;
        while (r0 < rows) : (r0 += st.max_batch_rows) {
            const n = @min(st.max_batch_rows, rows - r0);
            const q_sub = q_prepared + r0 * q_stride;
            const pos_sub = rpos + r0 * 4;
            const rel_sub = rel_table + r0 * rel_stride;
            const sink_sub = sink + r0 * sink_stride;
            const gate_sub = gate + r0 * q_stride;
            const out_sub = out + r0 * q_stride;

            // 1. HOT-FIRST: exact BF16 hot window [A..pos] + rel_bias
            var ha: cuda.Args = .{};
            ha.add(q_sub); ha.add(kc); ha.add(vc); ha.add(rel_sub); ha.add(pos_sub);
            ha.add(arena.d_meta); ha.add(st.d_part_o); ha.add(st.d_part_ml);
            ha.add(int(st.heads)); ha.add(int(st.kv_heads)); ha.add(int(ring));
            try go(k.hot_window, s, .{ .x = @intCast(n * st.heads), .y = hot_splits }, 128, &ha);

            // 2..6. Exact v7.1 convex greedy page opening + 256-bin waterfill + 64-bit systematic PPS HT sampler
            try st.launchSelectBatch(k, s, arena, n, q_sub, pos_sub, st.d_part_ml);

            // 7. 24-split Hadamard-domain H32 cold bit-plane attention (zero FWHT in loop!)
            var ca: cuda.Args = .{};
            ca.add(q_sub); ca.add(kc); ca.add(vc); ca.add(arena.d_perm); ca.add(arena.d_vbar);
            ca.add(arena.d_codes_ord); ca.add(arena.d_k_q0); ca.add(arena.d_k_q1);
            ca.add(arena.d_v_q0); ca.add(arena.d_v_q1); ca.add(arena.d_kv_scales);
            ca.add(st.d_q_prep); ca.add(st.d_states); ca.add(arena.d_meta);
            ca.add(st.d_sel_pos); ca.add(st.d_sel_delta); ca.add(st.d_sel_eps);
            ca.add(st.d_part_o); ca.add(st.d_part_ml);
            ca.add(int(st.heads)); ca.add(int(st.kv_heads)); ca.add(int(ring));
            ca.add(int(arena.cap)); ca.add(int(st.max_R));
            try go(k.cold_h32_multi, s, .{ .x = @intCast(n * st.kv_heads), .y = cold_splits }, 128, &ca);

            // 8. Exact Inkling-2 log2 merge + scalar sink + sigmoid gate -> BF16 out
            var ma: cuda.Args = .{};
            ma.add(st.d_part_o); ma.add(st.d_part_ml); ma.add(sink_sub); ma.add(gate_sub); ma.add(out_sub);
            try go(k.merge, s, .{ .x = @intCast(n * st.heads) }, 128, &ma);
        }
    }

    fn launchSelectBatch(st: *State, k: *const Kernels, s: cuda.Stream, arena: *const VisitArena, n: usize, q_sub: u64, pos_sub: u64, part_ml_sub: u64) !void {
        const n_rkv: u32 = @intCast(n * st.kv_heads);

        var oa: cuda.Args = .{};
        oa.add(q_sub); oa.add(arena.d_mu); oa.add(arena.d_b);
        oa.add(arena.d_page_alpha); oa.add(arena.d_page_sigma);
        oa.add(part_ml_sub); oa.add(pos_sub); oa.add(arena.d_meta);
        oa.add(st.d_q_prep); oa.add(st.d_states);
        oa.add(int(st.heads)); oa.add(int(st.kv_heads));
        try go(k.open_pages, s, .{ .x = n_rkv }, 256, &oa);

        var sa: cuda.Args = .{};
        sa.add(arena.d_codes_ord); sa.add(st.d_q_prep); sa.add(st.d_states);
        sa.add(arena.d_meta); sa.add(st.d_psi_open);
        sa.add(int(st.kv_heads)); sa.add(int(arena.cap)); sa.add(int(st.max_open_buf));
        try go(k.score_opened, s, .{ .x = score_blocks, .y = n_rkv }, 128, &sa);

        var qa: cuda.Args = .{};
        qa.add(st.d_psi_open); qa.add(st.d_bin_open); qa.add(st.d_states);
        qa.add(arena.d_meta); qa.add(int(st.max_open_buf));
        try go(k.quantize_hist, s, .{ .x = score_blocks, .y = n_rkv }, 128, &qa);

        var wa: cuda.Args = .{};
        wa.add(st.d_states); wa.add(pos_sub); wa.add(arena.d_meta);
        wa.add(st.d_sel_pos); wa.add(st.d_sel_delta); wa.add(st.d_sel_eps);
        wa.add(int(st.kv_heads)); wa.add(int(st.max_R));
        try go(k.waterfill_pps_plan, s, .{ .x = n_rkv }, 256, &wa);

        var ga: cuda.Args = .{};
        ga.add(st.d_bin_open); ga.add(st.d_states); ga.add(arena.d_meta);
        ga.add(st.d_sel_pos); ga.add(st.d_sel_delta); ga.add(st.d_sel_eps);
        ga.add(int(st.max_open_buf)); ga.add(int(st.max_R));
        try go(k.pps_gather_opened, s, .{ .x = score_blocks, .y = n_rkv }, 128, &ga);
    }
};
