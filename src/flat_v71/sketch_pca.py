"""v7.1 Query-Whitened SVD Sketch (r=d/8 INT8 or r=d/4 4-bit mid-riser)
& Recursive Balanced PCA Page Ordering on Whitened Coordinates (kappa * c_i).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class V71SketchAndPages:
    mu: np.ndarray            # (d,) float64 archive key mean
    U: np.ndarray             # (d, r) float64 = P D E
    U_o: np.ndarray           # (d, r) float64 = P D^{-1} E  (U_o^T U == I_r)
    kappa: np.ndarray         # (r,) float64 per-coord scale
    B: np.ndarray             # (d, r) float32/float64 = fp16(U_o diag(kappa))
    sketch_mode: str          # "int8" (r=d/8) or "q4_midriser" (r=d/4)
    # Tree-ordered archive: perm[pos] = original archive index in [0, A)
    perm: np.ndarray          # (A,) int64
    codes: np.ndarray         # (A, r) int16 (values in [-127,127] or {-15,-13,...,15}) in page order
    M: int                    # number of pages (power of 2)
    L: int                    # rows per page (A == M * L)
    alpha_j: np.ndarray       # (M, r) int16 = round(c_bar_j)
    sigma_j: np.ndarray       # (M, r) uint8 = clip(round(2 * std_j(c)), 0, 255)


def _balanced_pca_order(Y: np.ndarray, M: int) -> np.ndarray:
    """Recursive balanced PCA bisection on whitened coordinates Y = kappa * c.

    4-step power method per split: w_{u+1} = Y^T Y w_u / max(1e-20, ||Y^T Y w_u||_2),
    exact median split |P-| == |P+| with max_{P-} (Y w_4) <= min_{P+} (Y w_4).
    """
    A, r = Y.shape
    if M <= 1:
        return np.arange(A, dtype=np.int64)
    if (M & (M - 1)) != 0:
        raise ValueError(f"M must be a power of 2 for balanced bisection, got {M}")
    if A % M != 0:
        raise ValueError(f"A={A} must be divisible by M={M}")

    levels = int(round(math.log2(M)))
    perm = np.arange(A, dtype=np.int64)
    chunk_size = A
    for _ in range(levels):
        half = chunk_size // 2
        n_groups = A // chunk_size
        for g in range(n_groups):
            lo = g * chunk_size
            hi = lo + chunk_size
            idx = perm[lo:hi]
            Yg = Y[idx]
            Yc = Yg - Yg.mean(axis=0, keepdims=True)
            # Deterministic unit init vector w_0
            w = np.ones(r, dtype=np.float64) / math.sqrt(r)
            # 4-step power iteration on Yc^T Yc
            YtY = Yc.T @ Yc
            for _u in range(4):
                w_next = YtY @ w
                nrm = float(np.linalg.norm(w_next))
                w = w_next / max(1e-20, nrm)
            proj = Yc @ w
            order = np.argsort(proj, kind="mergesort")
            perm[lo:hi] = idx[order]
        chunk_size = half
    return perm


def build_whitened_sketch_and_pages(
    K_A: np.ndarray,
    M: int,
    X_prefix: np.ndarray | None = None,
    sketch_mode: str = "int8",
    use_fp16_B: bool = True,
) -> V71SketchAndPages:
    """Build v7.1 query-whitened SVD sketch and recursive balanced PCA pages.

    Args:
        K_A: (A, d) archived cold keys (A must be divisible by power-of-2 M).
        M: number of pages (power of 2).
        X_prefix: optional (m0, d) prefix queries (scaled x_h = gamma q_h) for X_0^T X_0 / m_0.
        sketch_mode: 'int8' (r = d/8) or 'q4_midriser' (r = d/4, 4-bit mid-riser 0.3352*std).
    """
    K = np.asarray(K_A, dtype=np.float64)
    A, d = K.shape
    if A % M != 0:
        raise ValueError(f"A={A} must be a multiple of M={M}")
    L = A // M

    if sketch_mode == "int8":
        r = max(1, d // 8)
    elif sketch_mode == "q4_midriser":
        r = max(1, d // 4)
    else:
        raise ValueError(f"Unknown sketch_mode: {sketch_mode}")

    mu = K.mean(axis=0)
    F = K - mu[None, :]
    Sigma_F = (F.T @ F) / max(A, 1)
    Sigma_F = 0.5 * (Sigma_F + Sigma_F.T)

    # Prefix query covariance eigendecomposition: X_0^T X_0 / m_0 = P diag(omega) P^T
    if X_prefix is not None and len(X_prefix) > 0:
        X0 = np.asarray(X_prefix, dtype=np.float64)
        Sq = (X0.T @ X0) / max(X0.shape[0], 1)
        Sq = 0.5 * (Sq + Sq.T)
        omega, P = np.linalg.eigh(Sq)
        omega = np.maximum(omega, 0.0)
    else:
        omega = np.ones(d, dtype=np.float64)
        P = np.eye(d, dtype=np.float64)

    w_max = float(np.max(omega)) if omega.size > 0 else 1.0
    d_diag = np.sqrt(np.maximum(omega, 1e-3 * w_max + 1e-12))

    # E = eig_r^down(D P^T Sigma_F P D)
    M_white = (P.T @ Sigma_F @ P) * (d_diag[:, None] * d_diag[None, :])
    M_white = 0.5 * (M_white + M_white.T)
    evals, evecs = np.linalg.eigh(M_white)
    top_idx = np.argsort(evals)[::-1][:r]
    E = evecs[:, top_idx]
    # Deterministic sign convention
    for j in range(r):
        mx_i = int(np.argmax(np.abs(E[:, j])))
        if E[mx_i, j] < 0.0:
            E[:, j] = -E[:, j]

    # U = P D E, U_o = P D^{-1} E => U_o^T U == I_r
    U = P @ (d_diag[:, None] * E)
    U_o = P @ ((1.0 / d_diag)[:, None] * E)

    # z_i = U^T F_i -> (A, r)
    Z = F @ U

    if sketch_mode == "int8":
        kappa = np.maximum(1e-12, np.max(np.abs(Z), axis=0) / 127.0)
        codes_raw = np.clip(np.rint(Z / kappa[None, :]), -127, 127).astype(np.int8)
    else:
        # r = d/4, 4-bit mid-riser: u_a = 0.3352 * std(z_a), kappa_a = u_a / 2
        sig = np.std(Z, axis=0, ddof=0)
        u_a = 0.3352 * sig
        kappa = 0.5 * u_a
        u_plus = np.where(u_a > 0.0, u_a, 1.0)
        q_idx = np.clip(np.floor(Z / u_plus[None, :]), -8, 7).astype(np.int8)
        codes_raw = (2 * q_idx + 1).astype(np.int8)  # odd levels {-15, -13, ..., 13, 15}

    B_exact = U_o * kappa[None, :]
    B = B_exact.astype(np.float16).astype(np.float64) if use_fp16_B else B_exact

    # Recursive balanced PCA page ordering on whitened coordinates Y_i = kappa * c_i
    Y_white = codes_raw.astype(np.float64) * kappa[None, :]
    perm = _balanced_pca_order(Y_white, M)
    codes = codes_raw[perm]

    # Per-page quantized mean alpha_j = round(c_bar_j) and spread sigma_j = clip(round(2*std), 0, 255)
    c_pages = codes.astype(np.float64).reshape(M, L, r)
    c_bar = c_pages.mean(axis=1)
    alpha_j = np.rint(c_bar).astype(np.int8)
    c_std = np.sqrt(np.mean((c_pages - c_bar[:, None, :]) ** 2, axis=1))
    sigma_j = np.clip(np.rint(2.0 * c_std), 0, 255).astype(np.uint8)

    return V71SketchAndPages(
        mu=mu, U=U, U_o=U_o, kappa=kappa, B=B, sketch_mode=sketch_mode,
        perm=perm, codes=codes, M=M, L=L, alpha_j=alpha_j, sigma_j=sigma_j,
    )
