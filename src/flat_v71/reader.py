"""End-to-end Flat Inference v7.1 Reader (bf16, planes, full_q4, q43)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from flat_v71.h32_planes import H32PlaneCodec, fwht32, unpack_h32_planes, unpack_h32_q3
from flat_v71.page_open import MODE_FLAGS, PageOpenResult, compute_byte_budget, greedy_open_pages
from flat_v71.pps_sampler import PPSSampleResult, quantize_priorities, systematic_pps_sample
from flat_v71.sketch_pca import V71SketchAndPages, build_whitened_sketch_and_pages


@dataclass(frozen=True)
class FlatV71Index:
    mode: str
    sketch: V71SketchAndPages
    K_ord: np.ndarray              # (A, d) float64 exact keys in tree order
    V_ord: np.ndarray              # (A, d) float64 exact values in tree order
    codec: H32PlaneCodec | None    # H32 bit-plane archive when eta=1
    H_len: int
    n: int


@dataclass(frozen=True)
class FlatV71Output:
    y_hat: np.ndarray              # (G, d)
    Z_hat_s: np.ndarray            # (G,) log-shifted Z_hat
    N_hat_s: np.ndarray            # (G, d) log-shifted N_hat
    shift: np.ndarray              # (G,) log-shift per head
    page_open: PageOpenResult
    sample: PPSSampleResult


def exact_attention(K: np.ndarray, V: np.ndarray, X: np.ndarray) -> np.ndarray:
    K64 = np.asarray(K, dtype=np.float64)
    V64 = np.asarray(V, dtype=np.float64)
    X64 = np.asarray(X, dtype=np.float64)
    single = X64.ndim == 1
    if single:
        X64 = X64[None, :]
    logits = X64 @ K64.T
    m = np.max(logits, axis=1, keepdims=True)
    w = np.exp(logits - m)
    y = (w @ V64) / np.sum(w, axis=1, keepdims=True)
    return y[0] if single else y


def build_v71_index(
    K_archive: np.ndarray,
    V_archive: np.ndarray,
    n_total: int,
    X_prefix: np.ndarray | None = None,
    mode: str = "planes",
    sketch_mode: str = "int8",
    M_override: int | None = None,
) -> FlatV71Index:
    """Build complete v7.1 index (whitened SVD + balanced PCA pages + H32 planes)."""
    K_A = np.asarray(K_archive, dtype=np.float64)
    V_A = np.asarray(V_archive, dtype=np.float64)
    A, d = K_A.shape
    M = (1 << int(math.ceil(math.log2(n_total) / 2.0))) if M_override is None else M_override
    while M > 1 and (A % M != 0 or A < M):
        M //= 2
    sk = build_whitened_sketch_and_pages(K_A, M=M, X_prefix=X_prefix, sketch_mode=sketch_mode)
    K_ord = K_A[sk.perm]
    V_ord = V_A[sk.perm]
    F_ord = K_ord - sk.mu[None, :]
    eta, _, _ = MODE_FLAGS[mode]
    codec = H32PlaneCodec.encode(F_ord, V_ord, sk.codes, sk.B, mode=mode) if eta == 1 else None
    return FlatV71Index(
        mode=mode, sketch=sk, K_ord=K_ord, V_ord=V_ord, codec=codec,
        H_len=n_total - A, n=n_total,
    )


def v71_attend(
    index: FlatV71Index,
    K_hot: np.ndarray,
    V_hot: np.ndarray,
    X: np.ndarray,
    beta: float = 0.25,
    K_drafts: int = 1,
    rho: int = 1,
    cap_3m4: bool = False,
    seed_key0: int = 0x12345678,
    seed_key1: int = 0x9ABCDEF0,
    return_pi_all: bool = False,
) -> FlatV71Output:
    """Execute one complete Flat Inference v7.1 decode attention pass."""
    sk = index.sketch
    X64 = np.asarray(X, dtype=np.float64)
    if X64.ndim == 1:
        X64 = X64[None, :]
    G, d = X64.shape
    r = sk.B.shape[1]

    KH = np.asarray(K_hot, dtype=np.float64)
    VH = np.asarray(V_hot, dtype=np.float64)

    # Shifted logits s_{hi} = x_h^T (k_i - mu) for hot window
    hot_logits = X64 @ (KH - sk.mu[None, :]).T if KH.shape[0] > 0 else np.zeros((G, 0))
    p_h = X64 @ sk.B  # (G, r)

    budget = compute_byte_budget(
        n=index.n, d=d, r=r, M=sk.M, L=sk.L,
        mode=index.mode, beta=beta, K=K_drafts, rho=rho, cap_3m4=cap_3m4,
    )
    po = greedy_open_pages(p_h, sk.alpha_j, sk.sigma_j, hot_logits, budget)

    # Build ordered categories: opened rows (span 1) + closed pages (span L)
    opened_set = set(int(j) for j in po.opened_pages)
    spans_list: list[np.ndarray] = []
    base_list: list[np.ndarray] = []
    psi_list: list[np.ndarray] = []

    for j in range(sk.M):
        lo = j * sk.L
        if j in opened_set:
            c_blk = sk.codes[lo : lo + sk.L].astype(np.float64)  # (L, r)
            sc = p_h @ c_blk.T  # (G, L)
            psi_rows = np.mean(
                np.exp(np.minimum(40.0, sc - po.lambda_h[:, None])) / po.Lambda_h[:, None],
                axis=0,
            )
            spans_list.append(np.ones(sk.L, dtype=np.int64))
            base_list.append(np.arange(lo, lo + sk.L, dtype=np.int64))
            psi_list.append(psi_rows)
        else:
            spans_list.append(np.array([sk.L], dtype=np.int64))
            base_list.append(np.array([lo], dtype=np.int64))
            psi_list.append(np.array([po.e_j[j]], dtype=np.float64))

    spans = np.concatenate(spans_list)
    base_idx = np.concatenate(base_list)
    psi = np.concatenate(psi_list)

    cats = quantize_priorities(spans, base_idx, psi, A=sk.M * sk.L)
    samp = systematic_pps_sample(
        cats, budget, po.o,
        seed_key0=seed_key0, seed_key1=seed_key1,
        recycle_fine=True, return_pi_all=return_pi_all,
    )

    # Compute cold logits & values using either BF16 or fast Hadamard-rotated H32 bit-planes!
    pos = samp.selected_pos
    if index.codec is None:
        # bf16 mode
        s_cold = X64 @ (index.K_ord[pos] - sk.mu[None, :]).T  # (G, R_*)
        v_cold = index.V_ord[pos]                             # (R_*, d)
        shift = np.maximum(
            np.max(hot_logits, axis=1) if hot_logits.shape[1] > 0 else np.full(G, -np.inf),
            np.max(s_cold + samp.delta[None, :], axis=1),
        )
        w_hot = np.exp(hot_logits - shift[:, None]) if hot_logits.shape[1] > 0 else np.zeros((G, 0))
        Z_hot = np.sum(w_hot, axis=1)
        N_hot = w_hot @ VH if hot_logits.shape[1] > 0 else np.zeros((G, d))

        w_cold = np.exp(s_cold + samp.delta[None, :] - shift[:, None])
        Z_hat = Z_hot + np.sum(w_cold, axis=1)
        N_hat = N_hot + w_cold @ v_cold
    else:
        # Fast Hadamard-domain evaluation: rotate X_h ONCE, inverse FWHT output ONCE!
        X_H = fwht32(X64)  # (G, d)
        k_res_H = unpack_h32_planes(
            index.codec.k_theta[pos],
            index.codec.k_q0[pos],
            None if index.codec.k_q1 is None else index.codec.k_q1[pos],
            eps=samp.eps_flag,
            apply_inverse_h32=False,
        )
        s_sketch = p_h @ sk.codes[pos].astype(np.float64).T
        s_cold = s_sketch + (X_H @ k_res_H.T)

        if index.mode == "q43":
            v_res_H = unpack_h32_q3(index.codec.v_theta[pos], index.codec.v_q0[pos], apply_inverse_h32=False)
        else:
            v_res_H = unpack_h32_planes(
                index.codec.v_theta[pos],
                index.codec.v_q0[pos],
                None if index.codec.v_q1 is None else index.codec.v_q1[pos],
                eps=samp.eps_flag,
                apply_inverse_h32=False,
            )

        shift = np.maximum(
            np.max(hot_logits, axis=1) if hot_logits.shape[1] > 0 else np.full(G, -np.inf),
            np.max(s_cold + samp.delta[None, :], axis=1),
        )
        w_hot = np.exp(hot_logits - shift[:, None]) if hot_logits.shape[1] > 0 else np.zeros((G, 0))
        Z_hot = np.sum(w_hot, axis=1)
        N_hot = w_hot @ VH if hot_logits.shape[1] > 0 else np.zeros((G, d))

        w_cold = np.exp(s_cold + samp.delta[None, :] - shift[:, None])
        Z_cold = np.sum(w_cold, axis=1)
        N_cold_res_H = w_cold @ v_res_H
        N_cold = Z_cold[:, None] * index.codec.v_bar[None, :] + fwht32(N_cold_res_H)

        Z_hat = Z_hot + Z_cold
        N_hat = N_hot + N_cold

    y_hat = N_hat / Z_hat[:, None]
    return FlatV71Output(
        y_hat=y_hat, Z_hat_s=Z_hat, N_hat_s=N_hat, shift=shift,
        page_open=po, sample=samp,
    )
