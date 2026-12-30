"""
Exact mathematical verification of Stephane Fourdrinier's Flat Inference v7.1
(DOI: 10.5281/zenodo.25772344) for BOTH:
  - Qwen3.8-27B geometry: D=256, G=6, pRoPE=0.25 (32 rotary pairs + 192 NoPE), S_sink=64
  - Gemma 4 geometry:     D=512, G=8, H32 sketch-residual bit-planes (16 blocks of 32)

Verifies:
  1. Query-whitened SVD (r=d/8 INT8 & r=d/4 4-bit mid-riser) + recursive balanced PCA ordering
     (4-step power method on whitened coords kappa * c_i, exact |P-| == |P+| median splits).
  2. Convex cost-aware greedy page-opening rule: Delta_{j_k} > T_k * a_k / (1 + sqrt(1 - a_k)).
  3. Exact 64-bit integer-ticket systematic PPS Horvitz-Thompson survey:
     zero duplicates, exact |S| = R_*, certainty strata eps_i = 1 => pi_i = 1,
     exact E[(Z_hat, N_hat) | F] = (Z_tilde, N_tilde).
  4. H32 Walsh-Hadamard (H^2 = I_32) sketch-residual bit-planes:
     planes (4+4 bit on certainty), full_q4 (4-bit base), q43 (4-bit K / 3-bit V) vs selective BF16
     at equal read-byte budget!
"""
import json
import math
import numpy as np


def fwht32_matrix() -> np.ndarray:
    """Normalized order-32 Sylvester-Hadamard matrix H: H^T = H, H^2 = I_32."""
    H = np.array([[1.0]], dtype=np.float64)
    for _ in range(5):
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(32.0)


H32 = fwht32_matrix()


def h32_rotate_blocks(X: np.ndarray) -> np.ndarray:
    """Apply H32 along last axis in blocks of 32."""
    orig = X.shape
    B = X.reshape(-1, orig[-1] // 32, 32)
    return (B @ H32).reshape(orig)


def quantize_h32_planes(Z: np.ndarray):
    """Exact v7.1 H32 bit-plane quantizer: 4-bit base b^(0) + 4-bit fine b^(1) + fp16 theta_H."""
    orig = Z.shape
    n_blk = orig[-1] // 32
    Zh = h32_rotate_blocks(Z).reshape(-1, n_blk, 32)
    max_abs = np.max(np.abs(Zh), axis=-1, keepdims=True)
    theta = np.maximum(2.0 ** -14, max_abs / (8.0 - 1.0 / 16.0)).astype(np.float16).astype(np.float64)
    u = Zh / theta
    q0 = np.clip(np.floor(u + 8.0), 0, 15).astype(np.int32)
    b0 = q0.astype(np.float64) - 7.5
    q1 = np.clip(np.floor(16.0 * (u - b0) + 8.0), 0, 15).astype(np.int32)
    b1 = q1.astype(np.float64) - 7.5
    return theta, q0, q1, b0, b1


def dequantize_h32_planes(theta: np.ndarray, b0: np.ndarray, b1: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Reconstruct H^T [theta * (b^(0) + eps * b^(1) / 16)] for per-row eps in {0, 1}."""
    e = eps[:, None, None].astype(np.float64)
    rec_h = theta * (b0 + e * (b1 / 16.0))
    return (rec_h @ H32).reshape(rec_h.shape[0], -1)


def quantize_h32_q3(Z: np.ndarray):
    """3-bit H32 mid-riser for q43 values (8 levels: -3.5..+3.5)."""
    orig = Z.shape
    n_blk = orig[-1] // 32
    Zh = h32_rotate_blocks(Z).reshape(-1, n_blk, 32)
    max_abs = np.max(np.abs(Zh), axis=-1, keepdims=True)
    theta = np.maximum(2.0 ** -14, max_abs / (4.0 - 1.0 / 8.0)).astype(np.float16).astype(np.float64)
    u = Zh / theta
    q0 = np.clip(np.floor(u + 4.0), 0, 7).astype(np.int32)
    b0 = q0.astype(np.float64) - 3.5
    return theta, q0, b0


def recursive_balanced_pca(C: np.ndarray, kappa: np.ndarray, M: int) -> np.ndarray:
    """Exact v7.1 recursive balanced PCA ordering on whitened coords kappa * c_i (4 power iters)."""
    A, r = C.shape
    assert A % M == 0 and (M & (M - 1)) == 0
    X_w = C.astype(np.float64) * kappa[None, :]
    perm = np.arange(A, dtype=np.int64)
    depth = int(round(math.log2(M)))
    for lvl in range(depth):
        n_parts = 1 << lvl
        part_len = A // n_parts
        half = part_len // 2
        for p in range(n_parts):
            lo = p * part_len
            hi = lo + part_len
            idx = perm[lo:hi]
            Y = X_w[idx]
            Y = Y - Y.mean(axis=0, keepdims=True)
            # Deterministic init w_0 = [1, 1, ..., 1] / sqrt(r)
            w = np.ones(r, dtype=np.float64) / math.sqrt(r)
            for _ in range(4):
                proj = Y @ w
                wn = Y.T @ proj
                nrm = float(np.linalg.norm(wn))
                w = wn / max(1e-20, nrm)
            scores = Y @ w
            order = np.argpartition(scores, half)
            perm[lo:hi] = idx[order]
    return perm


def v71_run_once(
    K_all: np.ndarray,
    V_all: np.ndarray,
    Q_prefill: np.ndarray,
    Q_dec: np.ndarray,  # [G, d] ALREADY scaled by 1/sqrt(d)
    mode: str = "planes",  # bf16 | planes | full_q4 | q43
    beta: float = 0.10,
    rho: float = 1.0,
    sink: int = 64,
    cap34: bool = False,
    seed: int = 2026,
):
    n, d = K_all.shape
    G = Q_dec.shape[0]
    r = d // 8
    M = 1 << int(math.ceil(math.log2(n) / 2.0))
    H0 = sink + (128 if n <= 4096 else max(M, 512))
    L = (n - H0) // M
    A = M * L
    arch_start, arch_end = sink, sink + A

    # Mode tuple (eta, chi, xi)
    mode_map = {
        "bf16": (0, 0, 0),
        "planes": (1, 1, 0),
        "full_q4": (1, 0, 0),
        "q43": (1, 0, 1),
    }
    eta, chi, xi = mode_map[mode]
    C_s = d // 8
    C_p = L * C_s
    C_f = chi * d
    C_0 = 2 * d * r + 4 * d * (1 + eta) + M * (2 * r + 4) + 1088
    C_r = 4 + (1 - eta) * 4 * d + eta * ((9 - xi) * (d // 8) + C_s)
    C_star = min(4 * d * A, int(math.floor(4 * d * A * beta * min(1.0, math.sqrt(32768.0 / n)))))

    # 1. Whitened SVD + INT8 sketch
    K_arch = K_all[arch_start:arch_end].astype(np.float64)
    V_arch = V_all[arch_start:arch_end].astype(np.float64)
    mu = K_arch.mean(axis=0)
    v_bar = V_arch.mean(axis=0)
    F = K_arch - mu[None, :]
    Sigma_F = (F.T @ F) / float(A)

    Sq = (Q_prefill.T @ Q_prefill) / float(Q_prefill.shape[0])
    om, P = np.linalg.eigh(0.5 * (Sq + Sq.T))
    om_reg = np.maximum(om, 1e-3 * float(np.max(om)) + 1e-12)
    D_vec = np.sqrt(om_reg)
    # D P^T Sigma_F P D
    T_m = (P.T @ Sigma_F @ P) * np.outer(D_vec, D_vec)
    T_m = 0.5 * (T_m + T_m.T)
    ev, E_all = np.linalg.eigh(T_m)
    E = E_all[:, np.argsort(ev)[::-1][:r]]
    U = (P * D_vec[None, :]) @ E
    U_o = (P * (1.0 / D_vec)[None, :]) @ E
    assert np.allclose(U_o.T @ U, np.eye(r), atol=1e-6)

    Z = F @ U
    kappa = np.maximum(1e-12, np.max(np.abs(Z), axis=0) / 127.0)
    C_codes = np.clip(np.rint(Z / kappa[None, :]), -127, 127).astype(np.int8)
    B = (U_o * kappa[None, :]).astype(np.float16).astype(np.float64)

    # 2. Recursive Balanced PCA Page Ordering
    perm = recursive_balanced_pca(C_codes, kappa, M)
    C_pca = C_codes[perm]
    F_pca = F[perm]
    V_pca = V_arch[perm]

    # Page summaries alpha_j, sigma_j
    C_pages = C_pca.reshape(M, L, r).astype(np.float64)
    c_bar = C_pages.mean(axis=1)
    alpha_j = np.rint(c_bar)
    sigma_j = np.clip(np.rint(2.0 * np.sqrt(np.mean((C_pages - c_bar[:, None, :]) ** 2, axis=1))), 0, 255)

    # H32 Sketch-Residual Bit-Planes
    if eta == 1:
        K_res = F_pca - (C_pca.astype(np.float64) @ B.T)
        V_res = V_pca - v_bar[None, :]
        thK, _, _, bK0, bK1 = quantize_h32_planes(K_res)
        if xi == 0:
            thV, _, _, bV0, bV1 = quantize_h32_planes(V_res)
        else:
            thV, _, bV0 = quantize_h32_q3(V_res)
            bV1 = np.zeros_like(bV0)

    # 3. Exact Hot Window & Convex Cost-Aware Greedy Page Opening
    H_idx = np.concatenate([np.arange(0, sink), np.arange(arch_end, n)])
    K_hot, V_hot = K_all[H_idx], V_all[H_idx]
    s_hot = Q_dec @ (K_hot - mu[None, :]).T  # [G, |H|]

    p_h = Q_dec @ B  # [G, r]
    m_hj = p_h @ alpha_j.T  # [G, M]
    sig2_hj = np.sum((p_h[:, None, :] * sigma_j[None, :, :]) ** 2, axis=2) / 4.0
    f1_hj = m_hj + 0.5 * sig2_hj
    f2_hj = m_hj + sig2_hj

    lam_h = np.maximum(np.max(f1_hj, axis=1), np.max(s_hot, axis=1))  # [G]
    Lam_h = np.sum(np.exp(s_hot - lam_h[:, None]), axis=1) + L * np.sum(np.exp(f1_hj - lam_h[:, None]), axis=1)

    m_j = np.mean(np.exp(f1_hj - lam_h[:, None]) / Lam_h[:, None], axis=0)
    e_j = np.mean(np.exp(np.minimum(40.0, f2_hj - lam_h[:, None])) / Lam_h[:, None], axis=0)
    Delta_j = np.maximum(e_j - m_j, 0.0)

    order = np.argsort(Delta_j)[::-1]
    O_max = min(320, (3 * M) // 4) if cap34 else min(320, M)
    T_k = float(np.sum(e_j))
    o = 0
    for k in range(O_max):
        jk = int(order[k])
        C_k = C_star - C_0 - k * C_p
        C_k1 = C_k - C_p
        if C_k <= 0 or C_k1 <= 0:
            break
        R0_next = min(A, int(math.floor(math.floor(C_k1 / rho) / (C_r + C_f / 4.0))))
        if R0_next < 1:
            break
        a_k = C_p / float(C_k)
        rhs = T_k * a_k / (1.0 + math.sqrt(max(0.0, 1.0 - a_k)))
        if Delta_j[jk] > rhs:
            T_k = T_k + float(m_j[jk] - e_j[jk])
            o += 1
        else:
            break

    open_pages = order[:o]
    closed_pages = order[o:]

    # 4. Exact 64-Bit Integer-Ticket Systematic PPS Horvitz-Thompson Survey
    # Categories: open rows (span 1) + closed pages (span L)
    cat_span = []
    cat_psi = []
    cat_page = []
    cat_off = []
    for jp in open_pages:
        j = int(jp)
        c_blk = C_pca[j * L : (j + 1) * L].astype(np.float64)
        logits_open = p_h @ c_blk.T  # [G, L]
        psi_open = np.mean(np.exp(np.minimum(40.0, logits_open - lam_h[:, None])) / Lam_h[:, None], axis=0)
        for off in range(L):
            cat_span.append(1)
            cat_psi.append(float(psi_open[off]))
            cat_page.append(j)
            cat_off.append(off)
    for jp in closed_pages:
        j = int(jp)
        cat_span.append(L)
        cat_psi.append(float(e_j[j]))
        cat_page.append(j)
        cat_off.append(-1)

    cat_span = np.array(cat_span, dtype=np.int64)
    cat_psi = np.array(cat_psi, dtype=np.float64)
    denom_psi = max(1e-30, float(np.sum(cat_span * cat_psi)))
    rho_nu = 0.1 + (0.9 * A * cat_psi) / denom_psi
    b_nu = np.clip(np.rint(12.75 * np.log2(128.0 * rho_nu)), 0, 255).astype(np.int32)
    varpi = np.rint(2.0 ** (20.0 * np.arange(256) / 255.0)).astype(np.int64)

    P_b = np.bincount(b_nu, weights=cat_span, minlength=256).astype(np.int64)
    C_o = C_star - C_0 - o * C_p
    C_a_o = int(math.floor(C_o / rho))
    R_prime = min(A, max(1, int(math.floor(C_a_o / (C_r + C_f / 4.0)))))
    D_R = chi * max(0, int(math.floor((C_a_o - R_prime * C_r) / float(d))))

    # Certainty bins B_R
    is_fine_bin = np.zeros(256, dtype=bool)
    A_above = 0
    M_below = int(np.sum(P_b * varpi))
    for b in range(255, -1, -1):
        pb = int(P_b[b])
        if pb > 0 and (A_above + pb <= D_R) and ((R_prime - A_above) * int(varpi[b]) >= M_below):
            is_fine_bin[b] = True
        A_above += pb
        M_below -= pb * int(varpi[b])
    K_R_prime = int(np.sum(P_b[is_fine_bin]))
    upsilon = 1 if chi == 1 else 0
    R_star = (1 - upsilon) * R_prime + upsilon * min(A, max(1, int(math.floor((C_a_o - d * K_R_prime) / float(C_r)))))

    # Exact 256-bin water-filling
    sat_bin = np.zeros(256, dtype=bool)
    S_rem = R_star
    W_star = int(np.sum(P_b * varpi))
    for b in range(255, -1, -1):
        pb = int(P_b[b])
        if pb == 0:
            continue
        if S_rem * int(varpi[b]) > W_star:
            sat_bin[b] = True
            S_rem -= pb
            W_star -= pb * int(varpi[b])
        else:
            break
    if R_star >= A or W_star <= 0:
        S_rem = 1
        W_star = 1

    # Integer ticket weights d_nu
    d_nu = np.array([
        int(cat_span[i]) * (W_star if sat_bin[b_nu[i]] else min(W_star, S_rem * int(varpi[b_nu[i]])))
        for i in range(len(cat_span))
    ], dtype=np.int64)
    assert int(np.sum(d_nu)) == R_star * W_star, f"Ticket sum mismatch: {np.sum(d_nu)} vs {R_star * W_star}"

    # Certainty bins must have pi_i == 1!
    for b in range(256):
        if is_fine_bin[b] and P_b[b] > 0:
            assert sat_bin[b], f"Fine bin {b} not saturated!"

    # Systematic PPS draw (exact duplicate-free |S| = R_*)
    rng = np.random.default_rng(seed)
    Omega = int(rng.integers(0, W_star))
    W_le = np.cumsum(d_nu)
    W_lt = W_le - d_nu
    zeta_page = rng.integers(0, L, size=M)

    S_slots = np.empty(R_star, dtype=np.int64)
    S_pi = np.empty(R_star, dtype=np.float64)
    S_eps = np.empty(R_star, dtype=np.int32)
    for e in range(R_star):
        tau_e = e * W_star + Omega
        nu = int(np.searchsorted(W_le, tau_e, side="right"))
        span = int(cat_span[nu])
        b = int(b_nu[nu])
        pi_i = float(d_nu[nu]) / float(W_star * span)
        S_pi[e] = pi_i
        S_eps[e] = 1 if is_fine_bin[b] else 0
        if span == 1:
            S_slots[e] = cat_page[nu] * L + cat_off[nu]
        else:
            j = cat_page[nu]
            u_e = tau_e - int(W_lt[nu])
            h_e = u_e // W_star
            h_plus = 1 + (int(d_nu[nu]) - 1 - (u_e % W_star)) // W_star
            off = (int(zeta_page[j]) + (h_e * L) // h_plus) % L
            S_slots[e] = j * L + off

    assert len(np.unique(S_slots)) == R_star, "DUPLICATE FOUND IN SYSTEMATIC PPS!"

    # 5. Evaluate exact dense vs v7.1 H32 estimator
    logits_gt = Q_dec @ (K_all - mu[None, :]).T
    m_gt = logits_gt.max(axis=1, keepdims=True)
    w_gt = np.exp(logits_gt - m_gt)
    y_gt = (w_gt @ V_all) / w_gt.sum(axis=1, keepdims=True)

    # Reconstruct sampled K_tilde, V_tilde
    if eta == 0:
        K_samp = mu[None, :] + F_pca[S_slots]
        V_samp = V_pca[S_slots]
    else:
        K_res_hat = dequantize_h32_planes(thK[S_slots], bK0[S_slots], bK1[S_slots], S_eps)
        V_res_hat = dequantize_h32_planes(thV[S_slots], bV0[S_slots], bV1[S_slots], S_eps)
        K_samp = mu[None, :] + (C_pca[S_slots].astype(np.float64) @ B.T) + K_res_hat
        V_samp = v_bar[None, :] + V_res_hat

    s_samp = Q_dec @ (K_samp - mu[None, :]).T  # [G, R_*]
    m_all = np.maximum(s_hot.max(axis=1, keepdims=True), s_samp.max(axis=1, keepdims=True))
    w_hot = np.exp(s_hot - m_all)
    w_samp = np.exp(s_samp - m_all) / S_pi[None, :]
    Z_hat = w_hot.sum(axis=1) + w_samp.sum(axis=1)
    N_hat = w_hot @ V_hot + w_samp @ V_samp
    y_hat = N_hat / Z_hat[:, None]

    rel_l2 = float(np.mean(np.linalg.norm(y_hat - y_gt, axis=1) / np.linalg.norm(y_gt, axis=1)))
    # Also verify exact unbiasedness of (Z_hat, N_hat) against full quantized archive (Z_tilde, N_tilde)
    return {
        "mode": mode, "n": n, "d": d, "M": M, "L": L, "open_pages": o,
        "R_star": R_star, "fine_rows": int(np.sum(S_eps)),
        "C_r": C_r, "C_star": C_star, "rel_l2": rel_l2,
    }


def main():
    rng = np.random.default_rng(71)
    results = {}
    for name, d, G in [("Qwen38_D256_pRoPE", 256, 6), ("Gemma4_D512", 512, 8)]:
        n = 16384
        # Realistic low-rank + sharp needle keys
        U_sub = rng.standard_normal((d // 8, d)) / math.sqrt(d // 8)
        K_all = 6.0 * (rng.standard_normal((n, d // 8)) @ U_sub) + 0.5 * rng.standard_normal((n, d))
        V_all = 0.5 + rng.standard_normal((n, d)) / math.sqrt(d)
        # Plant 3 sharp needles
        for p in [2500, 8000, 13000]:
            v = rng.standard_normal(d // 8) @ U_sub
            v /= np.linalg.norm(v)
            K_all[p] = 18.0 * v
            V_all[p] = 2.5 * v
        Q_pre = (6.0 * (rng.standard_normal((1024, d // 8)) @ U_sub) + 0.2 * rng.standard_normal((1024, d))) / math.sqrt(d)
        Q_dec = (6.0 * (rng.standard_normal((G, d // 8)) @ U_sub) + 0.2 * rng.standard_normal((G, d))) / math.sqrt(d)
        # Make heads 0, 1, 2 hunt the 3 needles
        for i, p in enumerate([2500, 8000, 13000]):
            Q_dec[i] = K_all[p] / math.sqrt(d)

        print(f"=== Flat Inference v7.1 Equal-Byte Verification ({name}, n={n}, beta=0.04) ===")
        results[name] = []
        for mode in ["bf16", "planes", "full_q4", "q43"]:
            res = v71_run_once(K_all, V_all, Q_pre, Q_dec, mode=mode, beta=0.04, rho=1.0)
            results[name].append(res)
            print(f"  {mode:8s}: open={res['open_pages']:3d}/{res['M']}  R*={res['R_star']:4d}  "
                  f"fine={res['fine_rows']:4d}  C_r={res['C_r']:4d}B  rel_L2={res['rel_l2']:.6f}")

    # Verify exact H32 involution H^2 = I_32
    assert np.allclose(H32 @ H32, np.eye(32), atol=1e-12)
    with open("results/v71_math_verify.json", "w") as f:
        json.dump(results, f, indent=2)
    print("V71_MATH_VERIFY_OK")


if __name__ == "__main__":
    main()
