//! Qwen3.5 / Qwen3.8-27B Official Flat Inference v7.1 CUDA Runtime Integration for TensorFold.
//!
//! Algorithm by Stéphane Fourdrinier (@SFourdrinier, heartstudio.ai — DOI: 10.5281/zenodo.25772344):
//!   1. Query-whitened SVD sketch (r = d/8 = 32 INT8) + Recursive Balanced PCA page ordering
//!      on whitened coordinates (kappa * c_i, 4-step power method, exact |P-| == |P+| splits).
//!   2. Convex cost-aware O(sqrt(n)) two-level page opening: Delta_{j_k} > T_k a_k / (1 + sqrt(1 - a_k)).
//!   3. Exact 64-bit integer-ticket systematic PPS Horvitz-Thompson survey (zero duplicates, |S| = R_*).
//!   4. H32 Walsh-Hadamard (H^2 = I_32) sketch-residual bit-planes (planes / full_q4 / q43 / bf16)
//!      + Amortized 4-row register-tiled multi-row MTP verify with ALL-row union routing.
//!
//! Opt-in via environment variables (zero impact when TF_QWEN35_V71 is unset or 0):
//!   TF_QWEN35_V71=1             Enable Flat Inference v7.1 on full_attention layers (BF16 KV).
//!   TF_QWEN35_V71_MODE=planes   Mode: planes (4+4 certainty) | full_q4 (4-bit) | q43 (4K/3V) | bf16.
//!   TF_QWEN35_V71_BETA_MILLE=100 Budget factor beta * 1000 (default 100 => beta = 0.10).
//!   TF_QWEN35_V71_RHO_MILLE=1000 Budget safety factor rho * 1000 (default 1000 => rho = 1.00).
//!   TF_QWEN35_V71_CAP34=0       0 = O_max = min(320, M) (v7.1 default), 1 = cap at 3M/4.
//!   TF_QWEN35_V71_PROPE=1       1 = Pi-damp fast RoPE (m<8) in Sigma_Q, 0 = full-256.
//!   TF_QWEN35_V71_MTP_UNION=1   1 = union all MTP verify rows in page opening & scoring.
//!   TF_QWEN35_V71_MAX_ROWS=4096 Max R_* workspace cap (<= 8192).

const std = @import("std");
const cuda = @import("cuda");
const E = @import("cuda_engine.zig");

pub const head_dim: usize = 256;
pub const rank: usize = 32;
pub const sink_tokens: usize = 64;
pub const max_m: usize = 1024;
pub const max_open: usize = 320;
pub const max_g: usize = 8;
pub const max_union_rows: usize = 24;
pub const max_decode_rows: usize = 64;
pub const score_tiles: usize = 32;
pub const max_open_rows: usize = 327680;
pub const max_sub_blks: usize = 10240;
pub const max_sel_rows: usize = 8192;
pub const hot_splits: u32 = 4;
pub const cold_splits: u32 = 24;

pub const V71Desc = extern struct {
    c_pca: u64 = 0,
    pca_to_orig: u64 = 0,
    page_alpha: u64 = 0,
    page_sigma: u64 = 0,
    mu_k: u64 = 0,
    v_bar: u64 = 0,
    B_fp16: u64 = 0,
    U_proj: u64 = 0,
    kappa: u64 = 0,
    sigma_q: u64 = 0,
    q_count: u64 = 0,
    h32_k0: u64 = 0,
    h32_v0: u64 = 0,
    h32_scales: u64 = 0,
    h32_k1: u64 = 0,
    h32_v1: u64 = 0,
    M: i32 = 0,
    L: i32 = 0,
    A: i32 = 0,
    arch_start: i32 = 0,
    max_arch: i32 = 0,
    indexed_n: i32 = 0,
    eta: i32 = 1,
    chi: i32 = 1,
    xi: i32 = 0,
    cap34: i32 = 0,
    beta_mille: i32 = 100,
    rho_mille: i32 = 1000,
    max_r_cap: i32 = 4096,
    _pad: i32 = 0,
};

pub const V71HeadState = extern struct {
    o: i32 = 0,
    R_star: i32 = 0,
    S_rem: i32 = 0,
    C_a_o: i32 = 0,
    closed_psi_sum: f32 = 0,
    open_psi_sum: f32 = 0,
    W_star: u64 = 1,
    total_wt: u64 = 0,
};

pub const Mode = enum {
    planes,
    full_q4,
    q43,
    bf16,

    pub fn eta(self: Mode) i32 {
        return if (self == .bf16) 0 else 1;
    }
    pub fn chi(self: Mode) i32 {
        return if (self == .planes) 1 else 0;
    }
    pub fn xi(self: Mode) i32 {
        return if (self == .q43) 1 else 0;
    }
};

pub const Config = struct {
    enabled: bool = false,
    mode: Mode = .planes,
    beta_mille: u32 = 100,
    rho_mille: u32 = 1000,
    cap34: bool = false,
    prope_mode: u32 = 1,
    mtp_union: bool = true,
    max_r_cap: u32 = 4096,

    pub fn fromEnv() Config {
        const en = readEnvU32("TF_QWEN35_V71", 0) != 0;
        if (!en) return .{};
        var mode: Mode = .planes;
        if (std.c.getenv("TF_QWEN35_V71_MODE")) |raw| {
            const s = std.mem.span(raw);
            if (std.mem.eql(u8, s, "full_q4")) mode = .full_q4
            else if (std.mem.eql(u8, s, "q43")) mode = .q43
            else if (std.mem.eql(u8, s, "bf16")) mode = .bf16
            else mode = .planes;
        }
        return .{
            .enabled = true,
            .mode = mode,
            .beta_mille = @max(readEnvU32("TF_QWEN35_V71_BETA_MILLE", 100), 10),
            .rho_mille = @max(readEnvU32("TF_QWEN35_V71_RHO_MILLE", 1000), 500),
            .cap34 = readEnvU32("TF_QWEN35_V71_CAP34", 0) != 0,
            .prope_mode = readEnvU32("TF_QWEN35_V71_PROPE", 1),
            .mtp_union = readEnvU32("TF_QWEN35_V71_MTP_UNION", 1) != 0,
            .max_r_cap = @min(@max(readEnvU32("TF_QWEN35_V71_MAX_ROWS", 4096), 256), max_sel_rows),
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
    kv_means: cuda.Function,
    key_gram: cuda.Function,
    find_kappa: cuda.Function,
    quantize_raw: cuda.Function,
    pack_pca_pages: cuda.Function,
    attn_hot_multi: cuda.Function,
    open_pages: cuda.Function,
    score_open_pages: cuda.Function,
    bin_hist: cuda.Function,
    waterfill: cuda.Function,
    open_page_wts: cuda.Function,
    draw_tickets: cuda.Function,
    attn_cold_h32_multi: cuda.Function,
    merge: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = blk: {
            if (std.c.getenv("TF_QWEN35_V71_FATBIN")) |raw_path| {
                const path = std.mem.span(raw_path);
                if (path.len > 0) {
                    const fp = std.c.fopen(raw_path, "rb") orelse return error.V71FatbinNotFound;
                    defer _ = std.c.fclose(fp);
                    const cap: usize = 8 * 1024 * 1024;
                    const buf = try std.heap.c_allocator.alloc(u8, cap);
                    defer std.heap.c_allocator.free(buf);
                    const got = std.c.fread(buf.ptr, 1, cap, fp);
                    if (got == 0) return error.V71FatbinEmpty;
                    std.log.info("qwen3_5 v71: loaded override fatbin from {s} ({} bytes)", .{ path, got });
                    break :blk try cuda.Module.load(d, buf[0..got]);
                }
            }
            break :blk try cuda.Module.load(d, cuda.kernels.qwen35_v71);
        };
        errdefer mod.unload();
        return .{
            .mod = mod,
            .accum_sigma_q = try mod.function("tf_q35_v71_accum_sigma_q"),
            .kv_means = try mod.function("tf_q35_v71_kv_means"),
            .key_gram = try mod.function("tf_q35_v71_key_gram"),
            .find_kappa = try mod.function("tf_q35_v71_find_kappa"),
            .quantize_raw = try mod.function("tf_q35_v71_quantize_raw"),
            .pack_pca_pages = try mod.function("tf_q35_v71_pack_pca_pages"),
            .attn_hot_multi = try mod.function("tf_q35_v71_attn_hot_multi"),
            .open_pages = try mod.function("tf_q35_v71_open_pages"),
            .score_open_pages = try mod.function("tf_q35_v71_score_open_pages"),
            .bin_hist = try mod.function("tf_q35_v71_bin_hist"),
            .waterfill = try mod.function("tf_q35_v71_waterfill"),
            .open_page_wts = try mod.function("tf_q35_v71_open_page_wts"),
            .draw_tickets = try mod.function("tf_q35_v71_draw_tickets"),
            .attn_cold_h32_multi = try mod.function("tf_q35_v71_attn_cold_h32_multi"),
            .merge = try mod.function("tf_q35_v71_merge"),
        };
    }

    pub fn deinit(self: *Kernels) void {
        self.mod.unload();
    }
};

pub const LayerArena = struct {
    c_pca: cuda.DeviceBuffer,
    pca_to_orig: cuda.DeviceBuffer,
    page_alpha: cuda.DeviceBuffer,
    page_sigma: cuda.DeviceBuffer,
    mu_k: cuda.DeviceBuffer,
    v_bar: cuda.DeviceBuffer,
    B_fp16: cuda.DeviceBuffer,
    U_proj: cuda.DeviceBuffer,
    kappa: cuda.DeviceBuffer,
    sigma_q: cuda.DeviceBuffer,
    q_count: cuda.DeviceBuffer,
    h32_k0: ?cuda.DeviceBuffer = null,
    h32_v0: ?cuda.DeviceBuffer = null,
    h32_scales: ?cuda.DeviceBuffer = null,
    h32_k1: ?cuda.DeviceBuffer = null,
    h32_v1: ?cuda.DeviceBuffer = null,
    M: i32 = 0,
    L: i32 = 0,
    A: i32 = 0,
    indexed_n: i32 = 0,

    pub fn init(d: *const cuda.Driver, s: cuda.Stream, max_arch: usize, kv_heads: usize, mode: Mode) !LayerArena {
        var c_pca = try cuda.DeviceBuffer.alloc(d, kv_heads * max_arch * rank);
        errdefer c_pca.free();
        var pca_to_orig = try cuda.DeviceBuffer.alloc(d, kv_heads * max_arch * 4);
        errdefer pca_to_orig.free();
        var page_alpha = try cuda.DeviceBuffer.alloc(d, kv_heads * max_m * rank);
        errdefer page_alpha.free();
        var page_sigma = try cuda.DeviceBuffer.alloc(d, kv_heads * max_m * rank);
        errdefer page_sigma.free();
        var mu_k = try cuda.DeviceBuffer.alloc(d, kv_heads * head_dim * 4);
        errdefer mu_k.free();
        var v_bar = try cuda.DeviceBuffer.alloc(d, kv_heads * head_dim * 4);
        errdefer v_bar.free();
        var B_fp16 = try cuda.DeviceBuffer.alloc(d, kv_heads * head_dim * rank * 2);
        errdefer B_fp16.free();
        var U_proj = try cuda.DeviceBuffer.alloc(d, kv_heads * head_dim * rank * 4);
        errdefer U_proj.free();
        var kappa = try cuda.DeviceBuffer.alloc(d, kv_heads * rank * 4);
        errdefer kappa.free();
        var sigma_q = try cuda.DeviceBuffer.alloc(d, kv_heads * head_dim * head_dim * 4);
        errdefer sigma_q.free();
        var q_count = try cuda.DeviceBuffer.alloc(d, kv_heads * 4);
        errdefer q_count.free();

        var h32_k0: ?cuda.DeviceBuffer = null;
        var h32_v0: ?cuda.DeviceBuffer = null;
        var h32_scales: ?cuda.DeviceBuffer = null;
        var h32_k1: ?cuda.DeviceBuffer = null;
        var h32_v1: ?cuda.DeviceBuffer = null;
        errdefer if (h32_k0) |*b| b.free();
        errdefer if (h32_v0) |*b| b.free();
        errdefer if (h32_scales) |*b| b.free();
        errdefer if (h32_k1) |*b| b.free();
        errdefer if (h32_v1) |*b| b.free();

        if (mode.eta() != 0) {
            h32_k0 = try cuda.DeviceBuffer.alloc(d, kv_heads * max_arch * 128);
            const v0_bytes: usize = if (mode.xi() != 0) 96 else 128;
            h32_v0 = try cuda.DeviceBuffer.alloc(d, kv_heads * max_arch * v0_bytes);
            h32_scales = try cuda.DeviceBuffer.alloc(d, kv_heads * max_arch * 32);
            if (mode.chi() != 0) {
                h32_k1 = try cuda.DeviceBuffer.alloc(d, kv_heads * max_arch * 128);
                h32_v1 = try cuda.DeviceBuffer.alloc(d, kv_heads * max_arch * 128);
            }
        }

        try sigma_q.fill8(0, s.handle);
        try q_count.fill8(0, s.handle);
        return .{
            .c_pca = c_pca,
            .pca_to_orig = pca_to_orig,
            .page_alpha = page_alpha,
            .page_sigma = page_sigma,
            .mu_k = mu_k,
            .v_bar = v_bar,
            .B_fp16 = B_fp16,
            .U_proj = U_proj,
            .kappa = kappa,
            .sigma_q = sigma_q,
            .q_count = q_count,
            .h32_k0 = h32_k0,
            .h32_v0 = h32_v0,
            .h32_scales = h32_scales,
            .h32_k1 = h32_k1,
            .h32_v1 = h32_v1,
        };
    }

    pub fn deinit(self: *LayerArena) void {
        self.c_pca.free();
        self.pca_to_orig.free();
        self.page_alpha.free();
        self.page_sigma.free();
        self.mu_k.free();
        self.v_bar.free();
        self.B_fp16.free();
        self.U_proj.free();
        self.kappa.free();
        self.sigma_q.free();
        self.q_count.free();
        if (self.h32_k0) |*b| b.free();
        if (self.h32_v0) |*b| b.free();
        if (self.h32_scales) |*b| b.free();
        if (self.h32_k1) |*b| b.free();
        if (self.h32_v1) |*b| b.free();
    }

    pub fn reset(self: *LayerArena, s: cuda.Stream) !void {
        try self.sigma_q.fill8(0, s.handle);
        try self.q_count.fill8(0, s.handle);
        self.M = 0;
        self.L = 0;
        self.A = 0;
        self.indexed_n = 0;
    }
};

pub const CacheState = struct {
    arenas: []LayerArena,
    max_arch: usize,
    built_n: usize = 0,
    sigma_reset_done: bool = true,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, cap: usize, n_attn: usize, kv_heads: usize, mode: Mode) !*CacheState {
        const max_arch = @max(cap, 4096);
        const st = try gpa.create(CacheState);
        errdefer gpa.destroy(st);
        const arenas = try gpa.alloc(LayerArena, n_attn);
        errdefer gpa.free(arenas);
        var built: usize = 0;
        errdefer for (arenas[0..built]) |*a| a.deinit();
        for (arenas) |*a| {
            a.* = try LayerArena.init(d, s, max_arch, kv_heads, mode);
            built += 1;
        }
        st.* = .{ .arenas = arenas, .max_arch = max_arch };
        if (cap >= 4096) {
            const h32_row: usize = if (mode.eta() == 0) 0 else (128 + (if (mode.xi() != 0) @as(usize, 96) else 128) + 32 + (if (mode.chi() != 0) @as(usize, 256) else 0));
            const per_layer = kv_heads * (max_arch * (rank + 4 + h32_row) + 2 * max_m * rank + head_dim * head_dim * 4);
            std.log.info("qwen3_5 v71: arena mode={s} cap={} layers={} h32_B/row={} total={d:.2} MiB", .{
                @tagName(mode),
                cap,
                n_attn,
                h32_row,
                @as(f64, @floatFromInt(per_layer * n_attn)) / (1024.0 * 1024.0),
            });
        }
        return st;
    }

    pub fn deinit(self: *CacheState, gpa: std.mem.Allocator) void {
        for (self.arenas) |*a| a.deinit();
        gpa.free(self.arenas);
        gpa.destroy(self);
    }
};

// =================================================================================================
// EXACT F64 SYMMETRIC EIGENSOLVER + RECURSIVE BALANCED PCA PAGE ORDERING
// =================================================================================================

fn hypot2(a: f64, b: f64) f64 {
    const aa = @abs(a);
    const bb = @abs(b);
    if (aa > bb) {
        const r = bb / aa;
        return aa * @sqrt(1.0 + r * r);
    }
    if (bb == 0.0) return 0.0;
    const r = aa / bb;
    return bb * @sqrt(1.0 + r * r);
}

fn eighSymmetric(comptime N: usize, z: *[N * N]f64, d: *[N]f64, e: *[N]f64) void {
    var i: usize = N - 1;
    while (i > 0) : (i -= 1) {
        const l = i - 1;
        var h: f64 = 0.0;
        var scale: f64 = 0.0;
        if (l > 0) {
            for (0..l + 1) |k| scale += @abs(z[i * N + k]);
            if (scale == 0.0) {
                e[i] = z[i * N + l];
            } else {
                for (0..l + 1) |k| {
                    z[i * N + k] /= scale;
                    h += z[i * N + k] * z[i * N + k];
                }
                const f = z[i * N + l];
                const g = if (f >= 0.0) -@sqrt(h) else @sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                z[i * N + l] = f - g;
                var f_acc: f64 = 0.0;
                for (0..l + 1) |j| {
                    z[j * N + i] = z[i * N + j] / h;
                    var g_acc: f64 = 0.0;
                    for (0..j + 1) |k| g_acc += z[j * N + k] * z[i * N + k];
                    for (j + 1..l + 1) |k| g_acc += z[k * N + j] * z[i * N + k];
                    e[j] = g_acc / h;
                    f_acc += e[j] * z[i * N + j];
                }
                const hh = f_acc / (h + h);
                for (0..l + 1) |j| {
                    const fj = z[i * N + j];
                    const gj = e[j] - hh * fj;
                    e[j] = gj;
                    for (0..j + 1) |k| z[j * N + k] -= fj * e[k] + gj * z[i * N + k];
                }
            }
        } else {
            e[i] = z[i * N + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;

    for (0..N) |ii| {
        if (d[ii] != 0.0) {
            for (0..ii) |j| {
                var g: f64 = 0.0;
                for (0..ii) |k| g += z[ii * N + k] * z[k * N + j];
                for (0..ii) |k| z[k * N + j] -= g * z[k * N + ii];
            }
        }
        d[ii] = z[ii * N + ii];
        z[ii * N + ii] = 1.0;
        for (0..ii) |j| {
            z[j * N + ii] = 0.0;
            z[ii * N + j] = 0.0;
        }
    }

    for (1..N) |ii| e[ii - 1] = e[ii];
    e[N - 1] = 0.0;

    for (0..N) |l| {
        var iter: usize = 0;
        while (true) {
            var m: usize = l;
            while (m < N - 1) : (m += 1) {
                const dd = @abs(d[m]) + @abs(d[m + 1]);
                if (@abs(e[m]) <= 1e-15 * dd) break;
            }
            if (m == l) break;
            iter += 1;
            if (iter > 60) break;

            var g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            var r = hypot2(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + (if (g >= 0.0) r else -r));
            var s: f64 = 1.0;
            var c: f64 = 1.0;
            var p: f64 = 0.0;

            var ii: usize = m;
            while (ii > l) {
                ii -= 1;
                const f = s * e[ii];
                const b = c * e[ii];
                r = hypot2(f, g);
                e[ii + 1] = r;
                if (r == 0.0) {
                    d[ii + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[ii + 1] - p;
                const t = (d[ii] - g) * s + 2.0 * c * b;
                p = s * t;
                d[ii + 1] = g + p;
                g = c * t - b;
                for (0..N) |k| {
                    const fk = z[k * N + ii + 1];
                    z[k * N + ii + 1] = s * z[k * N + ii] + c * fk;
                    z[k * N + ii] = c * z[k * N + ii] - s * fk;
                }
            }
            if (r == 0.0 and ii >= l) continue;
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
}

fn solveWhitenedSvdHead(
    sq_raw: []const f32,
    q_count: u32,
    gk_raw: []const f32,
    prope_mode: u32,
    U_out: []f32,
    Uo_out: []f32,
) f64 {
    const D = head_dim;
    var A: [D * D]f64 = undefined;
    var d_ev: [D]f64 = undefined;
    var e_ev: [D]f64 = undefined;

    var mask: [D]f64 = @splat(1.0);
    if (prope_mode == 1) {
        for (0..8) |m| {
            mask[m] = 0.0;
            mask[m + 32] = 0.0;
        }
    } else if (prope_mode == 2) {
        for (0..12) |m| {
            mask[m] = 0.0;
            mask[m + 32] = 0.0;
        }
    }

    const inv_qc: f64 = if (q_count > 0) 1.0 / @as(f64, @floatFromInt(q_count)) else 0.0;
    if (q_count > 0) {
        for (0..D) |i| {
            for (0..D) |j| {
                A[i * D + j] = 0.5 * (@as(f64, sq_raw[i * D + j]) + @as(f64, sq_raw[j * D + i])) * inv_qc * mask[i] * mask[j];
            }
        }
    } else {
        @memset(&A, 0.0);
        for (0..D) |i| A[i * D + i] = mask[i];
    }

    eighSymmetric(D, &A, &d_ev, &e_ev);
    var max_om: f64 = 0.0;
    for (0..D) |k| {
        if (d_ev[k] > max_om) max_om = d_ev[k];
    }
    const floor_om = 1e-3 * max_om + 1e-12;

    // P_mat = P diag(D_vec) where D_vec = sqrt(max(omega, 1e-3*max(omega) + 1e-12))
    // Form D P^T Sigma_F P D directly!
    var D_vec: [D]f64 = undefined;
    var D_inv: [D]f64 = undefined;
    for (0..D) |k| {
        D_vec[k] = @sqrt(@max(d_ev[k], floor_om));
        D_inv[k] = 1.0 / D_vec[k];
    }

    // PD[i, k] = P[i, k] * D_vec[k]
    var PD: [D * D]f64 = undefined;
    for (0..D) |i| {
        for (0..D) |k| PD[i * D + k] = A[i * D + k] * D_vec[k];
    }
    var T_mat: [D * D]f64 = undefined;
    for (0..D) |i| {
        for (0..D) |j| {
            var acc: f64 = 0.0;
            for (0..D) |k| {
                const gk_ik = 0.5 * (@as(f64, gk_raw[i * D + k]) + @as(f64, gk_raw[k * D + i]));
                acc += gk_ik * PD[k * D + j];
            }
            T_mat[i * D + j] = acc;
        }
    }
    var MW: [D * D]f64 = undefined;
    for (0..D) |i| {
        for (i..D) |j| {
            var acc: f64 = 0.0;
            for (0..D) |k| acc += PD[k * D + i] * T_mat[k * D + j];
            MW[i * D + j] = acc;
            MW[j * D + i] = acc;
        }
    }
    var ev_w: [D]f64 = undefined;
    var e_w: [D]f64 = undefined;
    eighSymmetric(D, &MW, &ev_w, &e_w);

    var top_idx: [rank]usize = undefined;
    var used: [D]bool = @splat(false);
    var total_ev: f64 = 0.0;
    for (0..D) |k| total_ev += @max(ev_w[k], 0.0);
    var top_ev: f64 = 0.0;
    for (0..rank) |r_i| {
        var best_k: usize = 0;
        var best_v: f64 = -1e300;
        for (0..D) |k| {
            if (!used[k] and ev_w[k] > best_v) {
                best_v = ev_w[k];
                best_k = k;
            }
        }
        used[best_k] = true;
        top_idx[r_i] = best_k;
        top_ev += @max(best_v, 0.0);
    }

    // U = P D E, U_o = P D^{-1} E (U_o^T U = I_r exact!)
    for (0..D) |i| {
        for (0..rank) |r_i| {
            const col = top_idx[r_i];
            var u_acc: f64 = 0.0;
            var uo_acc: f64 = 0.0;
            for (0..D) |k| {
                const ek = MW[k * D + col];
                const pik = A[i * D + k];
                u_acc += pik * D_vec[k] * ek;
                uo_acc += pik * D_inv[k] * ek;
            }
            U_out[i * rank + r_i] = @floatCast(u_acc);
            Uo_out[i * rank + r_i] = @floatCast(uo_acc);
        }
    }
    return if (total_ev > 0.0) top_ev / total_ev else 1.0;
}

const SvdJob = struct {
    sq_all: []const f32,
    qc_all: []const u32,
    gk_all: []const f32,
    u_all: []f32,
    uo_all: []f32,
    energy_out: []f64,
    prope_mode: u32,
    n_heads_total: usize,
    next_idx: std.atomic.Value(usize),

    fn worker(self: *SvdJob) void {
        const mat_len = head_dim * head_dim;
        const proj_len = head_dim * rank;
        while (true) {
            const idx = self.next_idx.fetchAdd(1, .monotonic);
            if (idx >= self.n_heads_total) break;
            self.energy_out[idx] = solveWhitenedSvdHead(
                self.sq_all[idx * mat_len ..][0..mat_len],
                self.qc_all[idx],
                self.gk_all[idx * mat_len ..][0..mat_len],
                self.prope_mode,
                self.u_all[idx * proj_len ..][0..proj_len],
                self.uo_all[idx * proj_len ..][0..proj_len],
            );
        }
    }
};

// Linear-time Quickselect median partition on (scores[], ids[]) so [0..k) <= [k] <= [k+1..n)
fn quickselectMedian(scores: []f32, ids: []i32, k: usize) void {
    var left: usize = 0;
    var right: usize = scores.len - 1;
    while (left < right) {
        const mid = left + ((right - left) >> 1);
        // Median-of-three pivot
        if (scores[mid] < scores[left]) {
            std.mem.swap(f32, &scores[left], &scores[mid]);
            std.mem.swap(i32, &ids[left], &ids[mid]);
        }
        if (scores[right] < scores[left]) {
            std.mem.swap(f32, &scores[left], &scores[right]);
            std.mem.swap(i32, &ids[left], &ids[right]);
        }
        if (scores[mid] < scores[right]) {
            std.mem.swap(f32, &scores[mid], &scores[right]);
            std.mem.swap(i32, &ids[mid], &ids[right]);
        }
        const pivot = scores[right];
        var store: usize = left;
        var j: usize = left;
        while (j < right) : (j += 1) {
            if (scores[j] < pivot) {
                std.mem.swap(f32, &scores[store], &scores[j]);
                std.mem.swap(i32, &ids[store], &ids[j]);
                store += 1;
            }
        }
        std.mem.swap(f32, &scores[store], &scores[right]);
        std.mem.swap(i32, &ids[store], &ids[right]);
        if (store == k) return;
        if (k < store) {
            if (store == 0) return;
            right = store - 1;
        } else {
            left = store + 1;
        }
    }
}

/// Exact v7.1 recursive balanced PCA page ordering on whitened coordinates (kappa * c_i):
/// 4-step power method per node, exact median split |P-| == |P+|!
fn buildBalancedPcaHead(
    c_raw: []const i8, // [A * rank]
    kappa: []const f32, // [rank]
    A: usize,
    M: usize,
    arch_start: i32,
    c_pca_out: []i8, // [A * rank]
    pca_to_orig_out: []i32, // [A]
    scores_scratch: []f32, // [A]
) void {
    for (0..A) |i| pca_to_orig_out[i] = @intCast(i);
    const depth: usize = @intCast(std.math.log2_int(usize, M));

    for (0..depth) |lvl| {
        const n_parts: usize = @as(usize, 1) << @intCast(lvl);
        const part_len: usize = A / n_parts;
        const half: usize = part_len / 2;
        for (0..n_parts) |p| {
            const lo = p * part_len;
            const part_ids = pca_to_orig_out[lo .. lo + part_len];
            const part_sc = scores_scratch[lo .. lo + part_len];

            // Compute mean of whitened coords (kappa * c_i) over partition
            var mean: [rank]f32 = @splat(0.0);
            for (part_ids) |id| {
                const row = c_raw[@as(usize, @intCast(id)) * rank ..][0..rank];
                for (0..rank) |r| mean[r] += @as(f32, @floatFromInt(row[r])) * kappa[r];
            }
            const inv_n = 1.0 / @as(f32, @floatFromInt(part_len));
            for (0..rank) |r| mean[r] *= inv_n;

            // 4-step power method: w_{u+1} = (Y^T Y w_u) / max(1e-20, ||Y^T Y w_u||_2)
            var w: [rank]f32 = @splat(1.0 / @sqrt(@as(f32, rank)));
            for (0..4) |_| {
                var wn: [rank]f32 = @splat(0.0);
                for (part_ids) |id| {
                    const row = c_raw[@as(usize, @intCast(id)) * rank ..][0..rank];
                    var proj: f32 = 0.0;
                    for (0..rank) |r| {
                        const y = @as(f32, @floatFromInt(row[r])) * kappa[r] - mean[r];
                        proj += y * w[r];
                    }
                    for (0..rank) |r| {
                        const y = @as(f32, @floatFromInt(row[r])) * kappa[r] - mean[r];
                        wn[r] += y * proj;
                    }
                }
                var nrm2: f32 = 0.0;
                for (0..rank) |r| nrm2 += wn[r] * wn[r];
                const inv_nrm = 1.0 / @max(@sqrt(nrm2), 1e-20);
                for (0..rank) |r| w[r] = wn[r] * inv_nrm;
            }

            // Project & exact median split |P-| == |P+|!
            for (part_ids, 0..) |id, idx| {
                const row = c_raw[@as(usize, @intCast(id)) * rank ..][0..rank];
                var s: f32 = 0.0;
                for (0..rank) |r| s += (@as(f32, @floatFromInt(row[r])) * kappa[r] - mean[r]) * w[r];
                part_sc[idx] = s;
            }
            quickselectMedian(part_sc, part_ids, half);
        }
    }

    // Reorder c_pca_out & shift pca_to_orig_out to absolute KV positions (arch_start + orig_idx)
    for (0..A) |slot| {
        const orig_i: usize = @intCast(pca_to_orig_out[slot]);
        @memcpy(c_pca_out[slot * rank ..][0..rank], c_raw[orig_i * rank ..][0..rank]);
        pca_to_orig_out[slot] = arch_start + @as(i32, @intCast(orig_i));
    }
}

const PcaJob = struct {
    c_raw_all: []const i8,
    kap_all: []const f32,
    c_pca_all: []i8,
    p2o_all: []i32,
    scores_all: []f32,
    A: usize,
    M: usize,
    arch_start: i32,
    n_heads_total: usize,
    next_idx: std.atomic.Value(usize),

    fn worker(self: *PcaJob) void {
        while (true) {
            const idx = self.next_idx.fetchAdd(1, .monotonic);
            if (idx >= self.n_heads_total) break;
            buildBalancedPcaHead(
                self.c_raw_all[idx * self.A * rank ..][0 .. self.A * rank],
                self.kap_all[idx * rank ..][0..rank],
                self.A,
                self.M,
                self.arch_start,
                self.c_pca_all[idx * self.A * rank ..][0 .. self.A * rank],
                self.p2o_all[idx * self.A ..][0..self.A],
                self.scores_all[idx * self.A ..][0..self.A],
            );
        }
    }
};

pub const EngineState = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    cfg: Config,
    k: Kernels,
    n_attn: usize,
    q_heads: usize,
    kv_heads: usize,
    descs_dev: cuda.DeviceBuffer,
    descs_host: []V71Desc,
    g_k_scratch: cuda.DeviceBuffer,
    u_o_scratch: cuda.DeviceBuffer,
    // Decode routing & PPS ticket workspace (fixed size, 100% CUDA-Graph safe!)
    d_ph: cuda.DeviceBuffer,
    d_qx_h: cuda.DeviceBuffer,
    d_mu_dot: cuda.DeviceBuffer,
    d_lam_h: cuda.DeviceBuffer,
    d_inv_Lam_h: cuda.DeviceBuffer,
    d_open_pages: cuda.DeviceBuffer,
    d_closed_pages: cuda.DeviceBuffer,
    d_closed_ej: cuda.DeviceBuffer,
    d_hist: cuda.DeviceBuffer,
    d_hstate: cuda.DeviceBuffer,
    d_open_psi: cuda.DeviceBuffer,
    d_open_bin: cuda.DeviceBuffer,
    d_closed_bin: cuda.DeviceBuffer,
    d_bin_wt: cuda.DeviceBuffer,
    d_bin_fine: cuda.DeviceBuffer,
    d_open_page_wt: cuda.DeviceBuffer,
    d_sub_wt: cuda.DeviceBuffer,
    d_sel_slot: cuda.DeviceBuffer,
    d_sel_eps: cuda.DeviceBuffer,
    d_sel_delta_log2: cuda.DeviceBuffer,
    part_o: cuda.DeviceBuffer,
    part_ml: cuda.DeviceBuffer,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, n_attn: usize, q_heads: usize, kv_heads: usize) !?*EngineState {
        const cfg = Config.fromEnv();
        if (!cfg.enabled or n_attn == 0) return null;
        if (q_heads / kv_heads > max_g) return error.V71UnsupportedGqa;

        var k = try Kernels.load(d);
        errdefer k.deinit();

        var descs_dev = try cuda.DeviceBuffer.alloc(d, n_attn * @sizeOf(V71Desc));
        errdefer descs_dev.free();
        const descs_host = try gpa.alloc(V71Desc, n_attn);
        errdefer gpa.free(descs_host);
        @memset(descs_host, .{});

        var g_k_scratch = try cuda.DeviceBuffer.alloc(d, n_attn * kv_heads * head_dim * head_dim * 4);
        errdefer g_k_scratch.free();
        var u_o_scratch = try cuda.DeviceBuffer.alloc(d, n_attn * kv_heads * head_dim * rank * 4);
        errdefer u_o_scratch.free();

        var d_ph = try cuda.DeviceBuffer.alloc(d, kv_heads * max_union_rows * max_g * rank * 4);
        errdefer d_ph.free();
        var d_qx_h = try cuda.DeviceBuffer.alloc(d, kv_heads * max_union_rows * max_g * head_dim * 4);
        errdefer d_qx_h.free();
        var d_mu_dot = try cuda.DeviceBuffer.alloc(d, kv_heads * max_union_rows * max_g * 4);
        errdefer d_mu_dot.free();
        var d_lam_h = try cuda.DeviceBuffer.alloc(d, kv_heads * max_union_rows * max_g * 4);
        errdefer d_lam_h.free();
        var d_inv_Lam_h = try cuda.DeviceBuffer.alloc(d, kv_heads * max_union_rows * max_g * 4);
        errdefer d_inv_Lam_h.free();
        var d_open_pages = try cuda.DeviceBuffer.alloc(d, kv_heads * max_open * 4);
        errdefer d_open_pages.free();
        var d_closed_pages = try cuda.DeviceBuffer.alloc(d, kv_heads * max_m * 4);
        errdefer d_closed_pages.free();
        var d_closed_ej = try cuda.DeviceBuffer.alloc(d, kv_heads * max_m * 4);
        errdefer d_closed_ej.free();
        var d_hist = try cuda.DeviceBuffer.alloc(d, kv_heads * 256 * 4);
        errdefer d_hist.free();
        var d_hstate = try cuda.DeviceBuffer.alloc(d, kv_heads * @sizeOf(V71HeadState));
        errdefer d_hstate.free();
        var d_open_psi = try cuda.DeviceBuffer.alloc(d, kv_heads * max_open_rows * 4);
        errdefer d_open_psi.free();
        var d_open_bin = try cuda.DeviceBuffer.alloc(d, kv_heads * max_open_rows);
        errdefer d_open_bin.free();
        var d_closed_bin = try cuda.DeviceBuffer.alloc(d, kv_heads * max_m);
        errdefer d_closed_bin.free();
        var d_bin_wt = try cuda.DeviceBuffer.alloc(d, kv_heads * 256 * 8);
        errdefer d_bin_wt.free();
        var d_bin_fine = try cuda.DeviceBuffer.alloc(d, kv_heads * 256);
        errdefer d_bin_fine.free();
        var d_open_page_wt = try cuda.DeviceBuffer.alloc(d, kv_heads * max_open * 8);
        errdefer d_open_page_wt.free();
        var d_sub_wt = try cuda.DeviceBuffer.alloc(d, kv_heads * max_sub_blks * 8);
        errdefer d_sub_wt.free();
        var d_sel_slot = try cuda.DeviceBuffer.alloc(d, kv_heads * max_sel_rows * 4);
        errdefer d_sel_slot.free();
        var d_sel_eps = try cuda.DeviceBuffer.alloc(d, kv_heads * max_sel_rows);
        errdefer d_sel_eps.free();
        var d_sel_delta_log2 = try cuda.DeviceBuffer.alloc(d, kv_heads * max_sel_rows * 4);
        errdefer d_sel_delta_log2.free();

        const total_slots: usize = hot_splits + cold_splits;
        var part_o = try cuda.DeviceBuffer.alloc(d, max_decode_rows * q_heads * total_slots * head_dim * 4);
        errdefer part_o.free();
        var part_ml = try cuda.DeviceBuffer.alloc(d, max_decode_rows * q_heads * total_slots * 8);
        errdefer part_ml.free();

        const st = try gpa.create(EngineState);
        st.* = .{
            .gpa = gpa,
            .d = d,
            .cfg = cfg,
            .k = k,
            .n_attn = n_attn,
            .q_heads = q_heads,
            .kv_heads = kv_heads,
            .descs_dev = descs_dev,
            .descs_host = descs_host,
            .g_k_scratch = g_k_scratch,
            .u_o_scratch = u_o_scratch,
            .d_ph = d_ph,
            .d_qx_h = d_qx_h,
            .d_mu_dot = d_mu_dot,
            .d_lam_h = d_lam_h,
            .d_inv_Lam_h = d_inv_Lam_h,
            .d_open_pages = d_open_pages,
            .d_closed_pages = d_closed_pages,
            .d_closed_ej = d_closed_ej,
            .d_hist = d_hist,
            .d_hstate = d_hstate,
            .d_open_psi = d_open_psi,
            .d_open_bin = d_open_bin,
            .d_closed_bin = d_closed_bin,
            .d_bin_wt = d_bin_wt,
            .d_bin_fine = d_bin_fine,
            .d_open_page_wt = d_open_page_wt,
            .d_sub_wt = d_sub_wt,
            .d_sel_slot = d_sel_slot,
            .d_sel_eps = d_sel_eps,
            .d_sel_delta_log2 = d_sel_delta_log2,
            .part_o = part_o,
            .part_ml = part_ml,
        };
        std.log.info("qwen3_5 v71: ENABLED Official Flat Inference v7.1 (mode={s} layers={} H_q={} H_kv={} beta={d:.3} rho={d:.2} cap34={} prope={} union={} max_r={})", .{
            @tagName(cfg.mode),
            n_attn,
            q_heads,
            kv_heads,
            @as(f64, @floatFromInt(cfg.beta_mille)) / 1000.0,
            @as(f64, @floatFromInt(cfg.rho_mille)) / 1000.0,
            @intFromBool(cfg.cap34),
            cfg.prope_mode,
            @intFromBool(cfg.mtp_union),
            cfg.max_r_cap,
        });
        return st;
    }

    pub fn deinit(self: *EngineState) void {
        self.k.deinit();
        self.descs_dev.free();
        self.gpa.free(self.descs_host);
        self.g_k_scratch.free();
        self.u_o_scratch.free();
        self.d_ph.free();
        self.d_qx_h.free();
        self.d_mu_dot.free();
        self.d_lam_h.free();
        self.d_inv_Lam_h.free();
        self.d_open_pages.free();
        self.d_closed_pages.free();
        self.d_closed_ej.free();
        self.d_hist.free();
        self.d_hstate.free();
        self.d_open_psi.free();
        self.d_open_bin.free();
        self.d_closed_bin.free();
        self.d_bin_wt.free();
        self.d_bin_fine.free();
        self.d_open_page_wt.free();
        self.d_sub_wt.free();
        self.d_sel_slot.free();
        self.d_sel_eps.free();
        self.d_sel_delta_log2.free();
        self.part_o.free();
        self.part_ml.free();
        self.gpa.destroy(self);
    }

    fn uploadDescs(self: *EngineState, cs: *CacheState, stream: cuda.Stream) !void {
        for (0..self.n_attn) |ai| {
            const a = &cs.arenas[ai];
            self.descs_host[ai] = .{
                .c_pca = a.c_pca.ptr,
                .pca_to_orig = a.pca_to_orig.ptr,
                .page_alpha = a.page_alpha.ptr,
                .page_sigma = a.page_sigma.ptr,
                .mu_k = a.mu_k.ptr,
                .v_bar = a.v_bar.ptr,
                .B_fp16 = a.B_fp16.ptr,
                .U_proj = a.U_proj.ptr,
                .kappa = a.kappa.ptr,
                .sigma_q = a.sigma_q.ptr,
                .q_count = a.q_count.ptr,
                .h32_k0 = if (a.h32_k0) |b| b.ptr else 0,
                .h32_v0 = if (a.h32_v0) |b| b.ptr else 0,
                .h32_scales = if (a.h32_scales) |b| b.ptr else 0,
                .h32_k1 = if (a.h32_k1) |b| b.ptr else 0,
                .h32_v1 = if (a.h32_v1) |b| b.ptr else 0,
                .M = a.M,
                .L = a.L,
                .A = a.A,
                .arch_start = @intCast(sink_tokens),
                .max_arch = @intCast(cs.max_arch),
                .indexed_n = a.indexed_n,
                .eta = self.cfg.mode.eta(),
                .chi = self.cfg.mode.chi(),
                .xi = self.cfg.mode.xi(),
                .cap34 = @intFromBool(self.cfg.cap34),
                .beta_mille = @intCast(self.cfg.beta_mille),
                .rho_mille = @intCast(self.cfg.rho_mille),
                .max_r_cap = @intCast(self.cfg.max_r_cap),
            };
        }
        try self.descs_dev.uploadAsync(0, std.mem.sliceAsBytes(self.descs_host), stream.handle);
    }

    pub fn prepareForward(self: *EngineState, e: *E.Engine, parts: []const E.Part, record: bool) !void {
        if (e.kv8 or parts.len != 1) return;
        const c = parts[0].cache;
        if (c.v71 == null) {
            c.v71 = try CacheState.init(self.gpa, self.d, e.stream, c.cap, self.n_attn, self.kv_heads, self.cfg.mode);
        }
        const cs = c.v71.?;
        const p0 = c.len;

        if (p0 == 0 or (cs.built_n > 0 and p0 < cs.built_n)) {
            if (!cs.sigma_reset_done or cs.built_n > 0) {
                for (cs.arenas) |*a| try a.reset(e.stream);
                cs.built_n = 0;
                cs.sigma_reset_done = true;
            }
            try self.uploadDescs(cs, e.stream);
            return;
        }

        if (!record) {
            cs.sigma_reset_done = false;
            try self.uploadDescs(cs, e.stream);
            return;
        }

        if (cs.built_n == 0 and p0 >= 1024) {
            try self.buildIndex(e, c, cs, p0);
        }
    }

    pub fn postPrefill(self: *EngineState, e: *E.Engine, parts: []const E.Part, record: bool, keep: E.Keep) !void {
        if (e.kv8 or record or keep == .none or parts.len != 1) return;
        const c = parts[0].cache;
        const cs = c.v71 orelse return;
        const p0 = c.len;
        if (cs.built_n == 0 and p0 >= 1024) {
            try self.buildIndex(e, c, cs, p0);
        }
    }

    fn buildIndex(self: *EngineState, e: *E.Engine, c: *const @import("cuda_cache.zig").Cache, cs: *CacheState, p0: usize) !void {
        // Exact v7.1 M = 2^ceil(log2(n) / 2)
        const log2_f = @log2(@as(f64, @floatFromInt(p0)));
        const exp_m: u32 = @intFromFloat(@ceil(log2_f * 0.5));
        const M: usize = @min(@max(@as(usize, 1) << @intCast(exp_m), 16), max_m);
        const hot_min: usize = sink_tokens + (if (p0 <= 4096) @as(usize, 128) else @max(@as(usize, 512), M));
        if (p0 <= hot_min + M * 4) {
            cs.built_n = p0;
            try self.uploadDescs(cs, e.stream);
            return;
        }
        const L: usize = (p0 - hot_min) / M;
        const A: usize = M * L;
        if (A > cs.max_arch or L < 4) {
            cs.built_n = p0;
            try self.uploadDescs(cs, e.stream);
            return;
        }

        const sg = c.seg(e, p0, 0, 0);
        const mat_elems = head_dim * head_dim;
        const proj_elems = head_dim * rank;
        const n_total_heads = self.n_attn * self.kv_heads;

        // 1. GPU kv_means + key_gram across all 16 layers
        for (0..self.n_attn) |ai| {
            const arena = &cs.arenas[ai];
            const gk_ptr = self.g_k_scratch.ptr + ai * self.kv_heads * mat_elems * 4;
            try e.run(self.k.kv_means, .{ self.kv_heads, 1, 1 }, .{ 256, 1, 1 }, .{
                sg,
                @as(c_int, @intCast(ai)),
                @as(c_int, @intCast(self.kv_heads)),
                @as(c_int, @intCast(sink_tokens)),
                @as(c_int, @intCast(A)),
                arena.mu_k.ptr,
                arena.v_bar.ptr,
            });
            try e.run(self.k.key_gram, .{ self.kv_heads, 32, 1 }, .{ 256, 1, 1 }, .{
                sg,
                @as(c_int, @intCast(ai)),
                @as(c_int, @intCast(self.kv_heads)),
                @as(c_int, @intCast(sink_tokens)),
                @as(c_int, @intCast(A)),
                arena.mu_k.ptr,
                gk_ptr,
            });
        }

        // 2. Download Sigma_Q, q_count, Sigma_F -> 16-thread exact f64 whitened SVD!
        const sq_host = try self.gpa.alloc(f32, n_total_heads * mat_elems);
        defer self.gpa.free(sq_host);
        const qc_host = try self.gpa.alloc(u32, n_total_heads);
        defer self.gpa.free(qc_host);
        const gk_host = try self.gpa.alloc(f32, n_total_heads * mat_elems);
        defer self.gpa.free(gk_host);
        const u_host = try self.gpa.alloc(f32, n_total_heads * proj_elems);
        defer self.gpa.free(u_host);
        const uo_host = try self.gpa.alloc(f32, n_total_heads * proj_elems);
        defer self.gpa.free(uo_host);
        const energy_host = try self.gpa.alloc(f64, n_total_heads);
        defer self.gpa.free(energy_host);

        for (0..self.n_attn) |ai| {
            const arena = &cs.arenas[ai];
            const h_off = ai * self.kv_heads;
            try arena.sigma_q.downloadAsync(0, std.mem.sliceAsBytes(sq_host[h_off * mat_elems ..][0 .. self.kv_heads * mat_elems]), e.stream.handle);
            try arena.q_count.downloadAsync(0, std.mem.sliceAsBytes(qc_host[h_off..][0..self.kv_heads]), e.stream.handle);
        }
        try self.g_k_scratch.downloadAsync(0, std.mem.sliceAsBytes(gk_host), e.stream.handle);
        try e.stream.synchronize();

        var svd_job = SvdJob{
            .sq_all = sq_host,
            .qc_all = qc_host,
            .gk_all = gk_host,
            .u_all = u_host,
            .uo_all = uo_host,
            .energy_out = energy_host,
            .prope_mode = self.cfg.prope_mode,
            .n_heads_total = n_total_heads,
            .next_idx = std.atomic.Value(usize).init(0),
        };
        const n_workers: usize = @min(@as(usize, 16), n_total_heads);
        var threads: [16]std.Thread = undefined;
        for (0..n_workers) |t| threads[t] = try std.Thread.spawn(.{}, SvdJob.worker, .{&svd_job});
        for (0..n_workers) |t| threads[t].join();

        var mean_energy: f64 = 0.0;
        var min_energy: f64 = 1.0;
        for (energy_host) |ev| {
            mean_energy += ev;
            if (ev < min_energy) min_energy = ev;
        }
        mean_energy /= @as(f64, @floatFromInt(n_total_heads));

        // 3. Upload U & U_o, compute exact kappa, form B = fp16(U_o diag(kappa)), quantize raw codes c_raw!
        for (0..self.n_attn) |ai| {
            const arena = &cs.arenas[ai];
            const h_off = ai * self.kv_heads;
            const uo_ptr = self.u_o_scratch.ptr + h_off * proj_elems * 4;
            try arena.U_proj.uploadAsync(0, std.mem.sliceAsBytes(u_host[h_off * proj_elems ..][0 .. self.kv_heads * proj_elems]), e.stream.handle);
            try self.u_o_scratch.uploadAsync(h_off * proj_elems * 4, std.mem.sliceAsBytes(uo_host[h_off * proj_elems ..][0 .. self.kv_heads * proj_elems]), e.stream.handle);
            try arena.kappa.fill8(0, e.stream.handle);

            try e.run(self.k.find_kappa, .{ 32, self.kv_heads, 1 }, .{ 256, 1, 1 }, .{
                sg,
                @as(c_int, @intCast(ai)),
                @as(c_int, @intCast(self.kv_heads)),
                @as(c_int, @intCast(sink_tokens)),
                @as(c_int, @intCast(A)),
                arena.mu_k.ptr,
                arena.U_proj.ptr,
                arena.kappa.ptr,
            });
            try e.run(self.k.quantize_raw, .{ 32, self.kv_heads, 1 }, .{ 256, 1, 1 }, .{
                sg,
                @as(c_int, @intCast(ai)),
                @as(c_int, @intCast(self.kv_heads)),
                @as(c_int, @intCast(sink_tokens)),
                @as(c_int, @intCast(A)),
                @as(c_int, @intCast(cs.max_arch)),
                arena.mu_k.ptr,
                arena.U_proj.ptr,
                uo_ptr,
                arena.kappa.ptr,
                arena.B_fp16.ptr,
                arena.c_pca.ptr, // temporarily holds chronological c_raw
            });
        }

        // 4. Download c_raw & kappa -> 16-thread exact Recursive Balanced PCA Page Ordering!
        const c_raw_host = try self.gpa.alloc(i8, n_total_heads * A * rank);
        defer self.gpa.free(c_raw_host);
        const c_pca_host = try self.gpa.alloc(i8, n_total_heads * A * rank);
        defer self.gpa.free(c_pca_host);
        const p2o_host = try self.gpa.alloc(i32, n_total_heads * A);
        defer self.gpa.free(p2o_host);
        const kap_host = try self.gpa.alloc(f32, n_total_heads * rank);
        defer self.gpa.free(kap_host);
        const sc_host = try self.gpa.alloc(f32, n_total_heads * A);
        defer self.gpa.free(sc_host);

        for (0..self.n_attn) |ai| {
            const arena = &cs.arenas[ai];
            const h_off = ai * self.kv_heads;
            try arena.kappa.downloadAsync(0, std.mem.sliceAsBytes(kap_host[h_off * rank ..][0 .. self.kv_heads * rank]), e.stream.handle);
            for (0..self.kv_heads) |kh| {
                const dev_off = kh * cs.max_arch * rank;
                const host_off = (h_off + kh) * A * rank;
                try arena.c_pca.downloadAsync(dev_off, std.mem.sliceAsBytes(c_raw_host[host_off..][0 .. A * rank]), e.stream.handle);
            }
        }
        try e.stream.synchronize();

        var pca_job = PcaJob{
            .c_raw_all = c_raw_host,
            .kap_all = kap_host,
            .c_pca_all = c_pca_host,
            .p2o_all = p2o_host,
            .scores_all = sc_host,
            .A = A,
            .M = M,
            .arch_start = @intCast(sink_tokens),
            .n_heads_total = n_total_heads,
            .next_idx = std.atomic.Value(usize).init(0),
        };
        for (0..n_workers) |t| threads[t] = try std.Thread.spawn(.{}, PcaJob.worker, .{&pca_job});
        for (0..n_workers) |t| threads[t].join();

        // 5. Upload PCA-ordered c_pca & pca_to_orig, update descs, and pack H32 Bit-Planes + Page Summaries on GPU!
        for (0..self.n_attn) |ai| {
            const arena = &cs.arenas[ai];
            const h_off = ai * self.kv_heads;
            for (0..self.kv_heads) |kh| {
                const dev_c_off = kh * cs.max_arch * rank;
                const host_c_off = (h_off + kh) * A * rank;
                try arena.c_pca.uploadAsync(dev_c_off, std.mem.sliceAsBytes(c_pca_host[host_c_off..][0 .. A * rank]), e.stream.handle);
                const dev_p_off = kh * cs.max_arch * 4;
                const host_p_off = (h_off + kh) * A;
                try arena.pca_to_orig.uploadAsync(dev_p_off, std.mem.sliceAsBytes(p2o_host[host_p_off..][0..A]), e.stream.handle);
            }
            arena.M = @intCast(M);
            arena.L = @intCast(L);
            arena.A = @intCast(A);
            arena.indexed_n = @intCast(p0);
        }
        cs.built_n = p0;
        try self.uploadDescs(cs, e.stream);

        for (0..self.n_attn) |ai| {
            try e.run(self.k.pack_pca_pages, .{ M, self.kv_heads, 1 }, .{ 256, 1, 1 }, .{
                sg,
                @as(c_int, @intCast(ai)),
                @as(c_int, @intCast(self.kv_heads)),
                self.descs_dev.ptr,
            });
        }

        std.log.info("qwen3_5 v71: built PCA+H32 index mode={s} n={} M={} L={} A={} H={} (q_cnt0={} prope={} r32_energy_mean={d:.1}% min={d:.1}%)", .{
            @tagName(self.cfg.mode),
            p0,
            M,
            L,
            A,
            p0 - A,
            qc_host[0],
            self.cfg.prope_mode,
            mean_energy * 100.0,
            min_energy * 100.0,
        });
    }

    pub fn accumSigmaQ(self: *EngineState, e: *E.Engine, ai: c_int, total: usize, t_params: u64) !void {
        try e.run(self.k.accum_sigma_q, .{ self.kv_heads, 32, 1 }, .{ 256, 1, 1 }, .{
            e.geo,
            e.qn,
            ai,
            self.descs_dev.ptr,
            @as(c_int, @intCast(total)),
            t_params,
        });
    }

    pub fn attend(
        self: *EngineState,
        e: *E.Engine,
        ai: c_int,
        total: usize,
        t_segs: u64,
        t_anc: u64,
        t_params: u64,
    ) !void {
        const total_slots: c_int = @intCast(hot_splits + cold_splits);
        const rh_total: usize = total * self.q_heads;
        const mtp_u: c_int = @intFromBool(self.cfg.mtp_union);

        // 1. A1 FIRST: Exact BF16 hot window [0,64) U [64+A, sg.len) + MTP ancestors -> gives exact hot (m, l) for R1!
        try e.run(self.k.attn_hot_multi, .{ self.q_heads, hot_splits, 1 }, .{ 128, 1, 1 }, .{
            e.geo,
            e.qn,
            t_segs,
            t_anc,
            t_params,
            ai,
            self.descs_dev.ptr,
            self.part_o.ptr,
            self.part_ml.ptr,
            total_slots,
        });

        // 2. R1: Project p_h, H32-rotate qx_h ONCE, exact convex cost-aware greedy page opening!
        try e.run(self.k.open_pages, .{ 1, self.kv_heads, 1 }, .{ 256, 1, 1 }, .{
            e.geo,
            e.qn,
            t_segs,
            t_params,
            ai,
            self.descs_dev.ptr,
            self.part_ml.ptr,
            total_slots,
            mtp_u,
            self.d_ph.ptr,
            self.d_qx_h.ptr,
            self.d_mu_dot.ptr,
            self.d_lam_h.ptr,
            self.d_inv_Lam_h.ptr,
            self.d_open_pages.ptr,
            self.d_closed_pages.ptr,
            self.d_closed_ej.ptr,
            self.d_hist.ptr,
            self.d_hstate.ptr,
        });

        // 3. R2: Coalesced __dp4a score ONLY the `o` opened PCA pages (ALL-row MTP union)!
        try e.run(self.k.score_open_pages, .{ score_tiles, self.kv_heads, 1 }, .{ 256, 1, 1 }, .{
            e.geo,
            t_params,
            ai,
            self.descs_dev.ptr,
            mtp_u,
            self.d_ph.ptr,
            self.d_lam_h.ptr,
            self.d_inv_Lam_h.ptr,
            self.d_open_pages.ptr,
            self.d_hstate.ptr,
            self.d_open_psi.ptr,
        });

        // 4. R3a: 256-bin log-weight histogram over open rows + closed pages!
        try e.run(self.k.bin_hist, .{ score_tiles, self.kv_heads, 1 }, .{ 256, 1, 1 }, .{
            ai,
            self.descs_dev.ptr,
            self.d_hstate.ptr,
            self.d_open_psi.ptr,
            self.d_closed_ej.ptr,
            self.d_open_bin.ptr,
            self.d_closed_bin.ptr,
            self.d_hist.ptr,
        });

        // 5. R3b: Exact 256-bin certainty fine-plane allocation + budget recycling + water-filling!
        try e.run(self.k.waterfill, .{ 1, self.kv_heads, 1 }, .{ 256, 1, 1 }, .{
            ai,
            self.descs_dev.ptr,
            self.d_hist.ptr,
            self.d_hstate.ptr,
            self.d_bin_wt.ptr,
            self.d_bin_fine.ptr,
        });

        // 6. R4a: Exact 64-bit opened-page & 32-row sub-block weights!
        try e.run(self.k.open_page_wts, .{ score_tiles, self.kv_heads, 1 }, .{ 256, 1, 1 }, .{
            ai,
            self.descs_dev.ptr,
            self.d_hstate.ptr,
            self.d_open_bin.ptr,
            self.d_bin_wt.ptr,
            self.d_open_page_wt.ptr,
            self.d_sub_wt.ptr,
        });

        // 7. R4b: Exact 64-bit integer-ticket systematic PPS draw (zero duplicates, |S| = R_*)!
        try e.run(self.k.draw_tickets, .{ 16, self.kv_heads, 1 }, .{ 256, 1, 1 }, .{
            t_segs,
            ai,
            self.descs_dev.ptr,
            self.d_hstate.ptr,
            self.d_open_pages.ptr,
            self.d_closed_pages.ptr,
            self.d_open_bin.ptr,
            self.d_closed_bin.ptr,
            self.d_bin_wt.ptr,
            self.d_bin_fine.ptr,
            self.d_open_page_wt.ptr,
            self.d_sub_wt.ptr,
            self.d_sel_slot.ptr,
            self.d_sel_eps.ptr,
            self.d_sel_delta_log2.ptr,
        });

        // 8. A2: GQA-shared cooperative 6-warp amortized 4-row H32 bit-plane cold attention!
        const g_warps: u32 = @intCast(self.q_heads / self.kv_heads);
        try e.run(self.k.attn_cold_h32_multi, .{ self.kv_heads, cold_splits, 1 }, .{ g_warps * 32, 1, 1 }, .{
            e.geo,
            e.qn,
            t_segs,
            t_params,
            ai,
            self.descs_dev.ptr,
            self.d_hstate.ptr,
            self.d_ph.ptr,
            self.d_qx_h.ptr,
            self.d_mu_dot.ptr,
            self.d_sel_slot.ptr,
            self.d_sel_eps.ptr,
            self.d_sel_delta_log2.ptr,
            self.part_o.ptr,
            self.part_ml.ptr,
            total_slots,
        });

        // 9. A3: Exact log2 merge across 16 partial slots -> BF16 e.y!
        try e.run(self.k.merge, .{ rh_total, 1, 1 }, .{ 256, 1, 1 }, .{
            e.geo,
            t_params,
            self.part_o.ptr,
            self.part_ml.ptr,
            e.y,
            total_slots,
        });
    }
};
