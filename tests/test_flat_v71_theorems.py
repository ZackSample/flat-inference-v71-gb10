"""Theorem & implementation verification suite for Flat Inference v7.1."""
from __future__ import annotations

import math
import numpy as np
import pytest

from flat_v71 import (
    H32_MATRIX,
    H32PlaneCodec,
    MODE_FLAGS,
    build_v71_index,
    build_whitened_sketch_and_pages,
    compute_byte_budget,
    exact_attention,
    fwht32,
    greedy_open_pages,
    pack_h32_planes,
    pack_h32_q3,
    pack_signed_planes,
    philox4x32_10_u64,
    quantize_priorities,
    systematic_pps_sample,
    unpack_h32_planes,
    unpack_h32_q3,
    unpack_signed_planes,
    v71_attend,
)


# ---------------------------------------------------------------------------
# 1. Whitened SVD sketch & recursive balanced PCA page ordering
# ---------------------------------------------------------------------------

def test_whitened_svd_orthogonality_and_modes():
    rng = np.random.default_rng(42)
    A, d, M = 1024, 128, 32
    # Anisotropic queries to exercise query whitening strongly
    scale_q = np.exp(np.linspace(-2.0, 2.0, d))
    X_prefix = rng.standard_normal((256, d)) * scale_q
    # Keys have low-rank structure aligned with strong query directions + noise
    U_true = np.linalg.qr(rng.standard_normal((d, 16)))[0]
    K_A = (rng.standard_normal((A, 16)) @ U_true.T) + 0.15 * rng.standard_normal((A, d))

    for mode in ("int8", "q4_midriser"):
        sk = build_whitened_sketch_and_pages(K_A, M=M, X_prefix=X_prefix, sketch_mode=mode)
        r = d // 8 if mode == "int8" else d // 4
        assert sk.U.shape == (d, r)
        assert sk.U_o.shape == (d, r)
        assert sk.B.shape == (d, r)
        assert sk.codes.shape == (A, r)
        # Biorthogonality U_o^T U == I_r
        np.testing.assert_allclose(sk.U_o.T @ sk.U, np.eye(r), atol=1e-5)
        assert np.all(sk.kappa > 0.0)
        if mode == "q4_midriser":
            uvals = set(np.unique(sk.codes).tolist())
            assert uvals.issubset(set(range(-15, 16, 2)))
        else:
            assert sk.codes.dtype == np.int8

        # Sketch score accuracy vs true centered key logits
        q_test = rng.standard_normal((4, d)) * scale_q
        K_ord = K_A[sk.perm]
        s_true = K_ord @ q_test.T
        p_root = q_test @ sk.B  # (G, r)
        s_tilde = (sk.codes.astype(np.float64) @ p_root.T) + (sk.mu @ q_test.T)[None, :]
        corr = np.corrcoef(s_true.ravel(), s_tilde.ravel())[0, 1]
        assert corr > 0.93, f"mode={mode} corr={corr:.4f}"


def test_whitened_svd_beats_unwhitened_on_anisotropic_queries():
    rng = np.random.default_rng(77)
    A, d, M = 1024, 128, 32
    # Keys have large variance on dims [0..15] (ignored by queries) and moderate variance on dims [16..31] (queried!)
    K_A = rng.standard_normal((A, d)) * 0.1
    K_A[:, :16] += rng.standard_normal((A, 16)) * 5.0
    K_A[:, 16:32] += rng.standard_normal((A, 16)) * 1.0
    X_prefix = rng.standard_normal((256, d)) * 0.02
    X_prefix[:, 16:32] += rng.standard_normal((256, 16)) * 3.0

    sk_w = build_whitened_sketch_and_pages(K_A, M=M, X_prefix=X_prefix, sketch_mode="int8")
    sk_u = build_whitened_sketch_and_pages(K_A, M=M, X_prefix=None, sketch_mode="int8")

    q = X_prefix[:8]
    def logit_rmse(sk):
        K_ord = K_A[sk.perm]
        s_true = K_ord @ q.T
        s_hat = sk.codes.astype(np.float64) @ (q @ sk.B).T + (sk.mu @ q.T)[None, :]
        return float(np.sqrt(np.mean((s_true - s_hat) ** 2)))

    rmse_w = logit_rmse(sk_w)
    rmse_u = logit_rmse(sk_u)
    assert rmse_w < 0.25 * rmse_u, f"whitened={rmse_w:.4f} vs unwhitened={rmse_u:.4f}"


def test_recursive_balanced_pca_page_ordering_tightens_spread():
    rng = np.random.default_rng(7)
    A, d, M = 2048, 128, 64
    centers = rng.standard_normal((16, d)) * 2.5
    labels = rng.integers(0, 16, size=A)
    K_A = centers[labels] + 0.3 * rng.standard_normal((A, d))

    sk = build_whitened_sketch_and_pages(K_A, M=M, X_prefix=None, sketch_mode="int8")
    assert sk.L == A // M
    assert len(sk.perm) == A
    assert np.array_equal(np.sort(sk.perm), np.arange(A))

    inv_perm = np.argsort(sk.perm)
    codes_chrono = sk.codes[inv_perm].astype(np.float64).reshape(M, sk.L, -1)
    codes_pca = sk.codes.astype(np.float64).reshape(M, sk.L, -1)
    std_chrono = codes_chrono.std(axis=1).mean()
    std_pca = codes_pca.std(axis=1).mean()
    assert std_pca < 0.65 * std_chrono, f"PCA spread {std_pca:.3f} vs chrono {std_chrono:.3f}"


# ---------------------------------------------------------------------------
# 2. Convex cost-aware greedy page opening (with and without 3M/4 cap)
# ---------------------------------------------------------------------------

def test_greedy_page_opening_exact_convex_equivalence():
    rng = np.random.default_rng(123)
    d, r, M, L = 128, 16, 64, 64
    A = M * L
    n = A + 1024
    # p_root shape is (G, r)
    p_root = rng.standard_normal((3, r)) * 0.04
    alpha_j = rng.standard_normal((M, r)) * 15.0
    alpha_j[:4] += 1800.0 * p_root.mean(axis=0)[None, :]
    sigma_j = np.full((M, r), 24.0, dtype=np.float64)
    hot_logits = rng.standard_normal((3, 512)) * 1.0

    for cap in (False, True):
        budget = compute_byte_budget(n=n, d=d, r=r, M=M, L=L, mode="planes", beta=0.25, cap_3m4=cap)
        res = greedy_open_pages(p_root, alpha_j, sigma_j, hot_logits, budget)
        assert 1 <= res.o <= M
        if cap:
            assert res.o <= (3 * M) // 4

        # Verify strict decrease of T_k^2 / C(k) along every opened step
        for k in range(len(res.obj_trace) - 1):
            assert res.obj_trace[k + 1] < res.obj_trace[k] + 1e-12

        # Exact algebraic equivalence at stopping boundary:
        # Delta_{j_k} > T_k * a_k / (1 + sqrt(1 - a_k))  <=>  T_{k+1}^2 / C(k+1) < T_k^2 / C(k)
        order = np.argsort(-res.delta_j, kind="stable")
        T_k = float(res.T_trace[-1])
        k_stop = res.o
        if k_stop < M and not (cap and k_stop >= (3 * M) // 4):
            Ck = budget.C_star - budget.C_0 - k_stop * budget.C_p
            C_next = budget.C_star - budget.C_0 - (k_stop + 1) * budget.C_p
            a_k = 1.0 - C_next / Ck
            rhs = T_k * a_k / (1.0 + math.sqrt(max(0.0, 1.0 - a_k)))
            d_next = float(res.delta_j[order[k_stop]])
            assert d_next <= rhs + 1e-12
            obj_k = (T_k * T_k) / Ck
            obj_next = ((T_k - d_next) ** 2) / C_next
            assert obj_next >= obj_k - 1e-12


def test_greedy_page_opening_cap_3m4_difference():
    d, r, M, L = 128, 16, 32, 32
    A = M * L
    n = A + 512
    p_root = np.ones((1, r), dtype=np.float64) * 0.06
    alpha_j = np.zeros((M, r), dtype=np.float64)
    sigma_j = np.full((M, r), 25.0, dtype=np.float64)
    hot_logits = np.full((1, 256), -5.0, dtype=np.float64)

    b_uncap = compute_byte_budget(n=n, d=d, r=r, M=M, L=L, mode="q43", beta=0.80, cap_3m4=False)
    b_cap = compute_byte_budget(n=n, d=d, r=r, M=M, L=L, mode="q43", beta=0.80, cap_3m4=True)
    r_uncap = greedy_open_pages(p_root, alpha_j, sigma_j, hot_logits, b_uncap)
    r_cap = greedy_open_pages(p_root, alpha_j, sigma_j, hot_logits, b_cap)
    assert r_cap.o <= (3 * M) // 4
    assert r_uncap.o > r_cap.o


# ---------------------------------------------------------------------------
# 3. Exact 64-bit integer-ticket systematic PPS HT sampler
# ---------------------------------------------------------------------------

def test_systematic_pps_exact_invariants_unbiasedness_and_mse():
    rng = np.random.default_rng(99)
    n, d, r, M, L = 4096, 128, 16, 32, 64
    A = M * L
    o = 12
    opened_len = o * L
    n_unopened = M - o

    # Categories: opened_len singletons (span=1) + n_unopened page spans (span=L)
    psi_open = np.exp(rng.normal(loc=-4.0, scale=2.2, size=opened_len))
    psi_open[:10] = 50.0  # guaranteed certainty strata
    psi_closed = np.full(n_unopened, 1e-4, dtype=np.float64)

    spans = np.concatenate([np.ones(opened_len, dtype=np.int64), np.full(n_unopened, L, dtype=np.int64)])
    base_idx = np.concatenate([
        np.arange(opened_len, dtype=np.int64),
        opened_len + np.arange(n_unopened, dtype=np.int64) * L,
    ])
    psi_cats = np.concatenate([psi_open, psi_closed])

    cats = quantize_priorities(spans, base_idx, psi_cats, A=A)
    budget = compute_byte_budget(n=n, d=d, r=r, M=M, L=L, mode="planes", beta=0.18)

    res0 = systematic_pps_sample(cats, budget, o=o, seed_key0=101, seed_key1=202, return_pi_all=True)
    R_star = res0.R_star
    assert len(res0.selected_pos) == R_star
    # Zero replacement: strictly unique rows!
    assert len(np.unique(res0.selected_pos)) == R_star
    pi_all = res0.pi_all
    assert pi_all is not None
    np.testing.assert_allclose(pi_all.sum(), float(R_star), rtol=1e-12, atol=1e-9)
    assert np.all(pi_all > 0.0)
    assert np.all(pi_all <= 1.0 + 1e-12)
    # Certainty strata have pi == 1 and eps_flag == 1
    cert_mask = pi_all >= 1.0 - 1e-12
    assert cert_mask[:10].all()

    # Monte Carlo check: E[I_i | F] == pi_i, E[(Z_hat, N_hat) | F] == (Z_tilde, N_tilde),
    # and exact MSE decomposition (bias^2 + HT variance).
    n_trials = 5000
    counts = np.zeros(A, dtype=np.float64)
    w_true = np.empty(A, dtype=np.float64)
    w_true[:opened_len] = psi_open
    w_true[opened_len:] = 1e-4
    v_true = rng.standard_normal((A, 8))
    # Inject a small deterministic quantization bias E_v to test bias^2 + var decomposition
    v_quant = v_true + 0.05 * rng.standard_normal((A, 8))

    true_N = w_true.sum()
    tilde_Z = (w_true[:, None] * v_quant).sum(axis=0)
    true_Z = (w_true[:, None] * v_true).sum(axis=0)
    bias_sq = float(np.sum((tilde_Z - true_Z) ** 2))

    est_N = np.empty(n_trials, dtype=np.float64)
    est_Z = np.empty((n_trials, 8), dtype=np.float64)
    for t in range(n_trials):
        s = systematic_pps_sample(cats, budget, o=o, seed_key0=1000 + t, seed_key1=7777)
        assert len(s.selected_pos) == R_star
        assert len(np.unique(s.selected_pos)) == R_star
        counts[s.selected_pos] += 1.0
        inv_pi = 1.0 / s.pi
        est_N[t] = np.sum(w_true[s.selected_pos] * inv_pi)
        est_Z[t] = (w_true[s.selected_pos] * inv_pi) @ v_quant[s.selected_pos]

    emp_pi = counts / n_trials
    assert np.max(np.abs(emp_pi - pi_all)) < 0.025
    assert np.all(counts[cert_mask] == n_trials)

    se_N = est_N.std(ddof=1) / math.sqrt(n_trials)
    assert abs(est_N.mean() - true_N) <= 3.5 * se_N + 1e-9

    se_Z = est_Z.std(axis=0, ddof=1) / math.sqrt(n_trials)
    assert np.all(np.abs(est_Z.mean(axis=0) - tilde_Z) <= 3.8 * se_Z + 1e-9)

    # Exact MSE decomposition: E[||Z_hat - Z_true||^2] == ||Z_tilde - Z_true||^2 + Tr(Cov(Z_hat))
    emp_mse = float(np.mean(np.sum((est_Z - true_Z[None, :]) ** 2, axis=1)))
    emp_var = float(np.sum(np.var(est_Z, axis=0, ddof=1)))
    np.testing.assert_allclose(emp_mse, bias_sq + emp_var, rtol=0.05)


def test_minimum_pi_floor_exact_bound():
    n, d, r, M, L = 8192, 128, 16, 32, 128
    A = M * L
    o = 4
    opened_len = o * L
    n_unopened = M - o
    spans = np.concatenate([np.ones(opened_len, dtype=np.int64), np.full(n_unopened, L, dtype=np.int64)])
    base_idx = np.concatenate([
        np.arange(opened_len, dtype=np.int64),
        opened_len + np.arange(n_unopened, dtype=np.int64) * L,
    ])
    psi_cats = np.full(len(spans), 1e-3, dtype=np.float64)
    cats = quantize_priorities(spans, base_idx, psi_cats, A=A)
    budget = compute_byte_budget(n=n, d=d, r=r, M=M, L=L, mode="full_q4", beta=0.10)
    res = systematic_pps_sample(cats, budget, o=o, return_pi_all=True)
    min_floor = (13.0 * res.R_star) / (A * (128.0 * (2.0 ** (10.0 / 255.0)) + 0.5))
    assert res.pi_all is not None
    assert float(res.pi_all.min()) >= min_floor - 1e-12


# ---------------------------------------------------------------------------
# 4. H32 Walsh-Hadamard sketch-residual bit-planes
# ---------------------------------------------------------------------------

def test_h32_orthogonality_and_hadamard_domain_dot_product():
    np.testing.assert_allclose(H32_MATRIX.T, H32_MATRIX, atol=1e-14)
    np.testing.assert_allclose(H32_MATRIX @ H32_MATRIX, np.eye(32), atol=1e-13)

    rng = np.random.default_rng(11)
    X = rng.standard_normal((16, 128))
    Y = rng.standard_normal((16, 128))
    np.testing.assert_allclose(fwht32(fwht32(X)), X, atol=1e-13)
    dot_spatial = np.sum(X * Y, axis=-1)
    dot_hadamard = np.sum(fwht32(X) * fwht32(Y), axis=-1)
    np.testing.assert_allclose(dot_hadamard, dot_spatial, atol=1e-12)


def test_h32_fine_plane_16x_rmse_reduction_and_signed_plane():
    rng = np.random.default_rng(22)
    X = rng.standard_normal((256, 128)) * 1.5
    X[:, 0] += rng.choice([-15.0, 15.0], size=256)

    theta, q0, q1 = pack_h32_planes(X)
    rec_base = unpack_h32_planes(theta, q0, q1=q1, eps=0)
    rec_fine = unpack_h32_planes(theta, q0, q1=q1, eps=1)
    rmse_base = float(np.sqrt(np.mean((X - rec_base) ** 2)))
    rmse_fine = float(np.sqrt(np.mean((X - rec_fine) ** 2)))
    # 4-bit refinement plane cuts quantization step by 16x -> ~16x lower RMSE
    assert rmse_fine < rmse_base / 14.0, f"base={rmse_base:.5f}, fine={rmse_fine:.5f}"

    theta3, q3 = pack_h32_q3(X)
    rec_q3 = unpack_h32_q3(theta3, q3)
    assert np.sqrt(np.mean((X - rec_q3) ** 2)) < 0.35 * np.std(X)

    th_s, s0, s1 = pack_signed_planes(X, iota=0)
    rec_s0 = unpack_signed_planes(th_s, s0, s1, eps=0, iota=0)
    rec_s1 = unpack_signed_planes(th_s, s0, s1, eps=1, iota=0)
    err_s0 = float(np.sqrt(np.mean((X - rec_s0) ** 2)))
    err_s1 = float(np.sqrt(np.mean((X - rec_s1) ** 2)))
    assert err_s1 < err_s0 / 12.0


# ---------------------------------------------------------------------------
# 5. End-to-end needle retrieval across all 4 modes & NoPE (d=128) + pRoPE (d=256)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("mode", ["bf16", "planes", "full_q4", "q43"])
def test_end_to_end_needle_retrieval_all_modes(d: int, mode: str):
    rng = np.random.default_rng(2026 + d)
    n_total = 4096
    H_len = 512
    A = n_total - H_len
    G = 3

    # Realistic low-rank + residual keys (subspace rank = d//8 so whitened SVD sees the query space)
    r_sub = d // 8
    U_k = np.linalg.qr(rng.standard_normal((d, r_sub)))[0]
    K_A = (rng.standard_normal((A, r_sub)) @ U_k.T) * 0.7 + 0.12 * rng.standard_normal((A, d))
    V_A = rng.standard_normal((A, d)) * 0.5
    K_H = (rng.standard_normal((H_len, r_sub)) @ U_k.T) * 0.7 + 0.12 * rng.standard_normal((H_len, d))
    V_H = rng.standard_normal((H_len, d)) * 0.5

    # Plant two strong needles aligned with active subspace directions + rich dense value vectors
    q_dir = U_k[:, 0]
    needle_v1 = rng.standard_normal(d) * 2.0
    needle_v2 = rng.standard_normal(d) * 2.0
    K_A[777] = 5.5 * q_dir
    V_A[777] = needle_v1
    K_A[2500] = 5.2 * q_dir
    V_A[2500] = needle_v2

    X_prefix = rng.standard_normal((128, d)) * 0.35
    X_prefix[:16] += 2.0 * q_dir[None, :]

    X = rng.standard_normal((G, d)) * 0.35
    X[0] = 3.0 * q_dir

    idx = build_v71_index(K_A, V_A, n_total=n_total, X_prefix=X_prefix, mode=mode, sketch_mode="int8")
    out = v71_attend(idx, K_H, V_H, X, beta=0.20, cap_3m4=False)

    K_full = np.vstack([K_A, K_H])
    V_full = np.vstack([V_A, V_H])
    y_exact = exact_attention(K_full, V_full, X)

    rel_l2_needle = np.linalg.norm(out.y_hat[0] - y_exact[0]) / (np.linalg.norm(y_exact[0]) + 1e-12)
    thresh = {"bf16": 0.015, "planes": 0.015, "full_q4": 0.10, "q43": 0.20}[mode]
    assert rel_l2_needle < thresh, f"d={d} mode={mode} needle rel_l2={rel_l2_needle:.4f}"
    assert np.all(np.isfinite(out.y_hat))
