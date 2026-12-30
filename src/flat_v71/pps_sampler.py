"""v7.1 Exact 64-Bit Integer-Ticket Systematic PPS Horvitz-Thompson Sampler.

Zero replacement, fixed sample size |S| = R_*, guaranteed pi_i > 0 for every cold row,
exact marginal inclusion E[I_i | F] = pi_i, certainty-bin fine-plane allocation epsilon_i,
and deterministic Philox4x32-10 with unbiased 64-bit rejection sampling.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from flat_v71.page_open import ByteBudget


# Precomputed 256-entry integer weight table: wt_b = round(2^(20 * b / 255)) in [1, 2^20]
WT_TABLE = np.rint(np.power(2.0, (20.0 * np.arange(256, dtype=np.float64)) / 255.0)).astype(np.int64)


def _philox4x32_10(c0: int, c1: int, c2: int, c3: int, k0: int, k1: int) -> tuple[int, int, int, int]:
    """Exact Salmon et al. SC11 Philox4x32-10 PRNG."""
    M0 = 0xD2511F53
    M1 = 0xCD9E8D57
    W0 = 0x9E3779B9
    W1 = 0xBB67AE85
    mask = 0xFFFFFFFF
    c0 &= mask; c1 &= mask; c2 &= mask; c3 &= mask
    k0 &= mask; k1 &= mask
    for _ in range(10):
        p0 = M0 * c0
        p1 = M1 * c2
        hi0, lo0 = (p0 >> 32) & mask, p0 & mask
        hi1, lo1 = (p1 >> 32) & mask, p1 & mask
        c0, c1, c2, c3 = (hi1 ^ c1 ^ k0) & mask, lo1, (hi0 ^ c3 ^ k1) & mask, lo0
        k0 = (k0 + W0) & mask
        k1 = (k1 + W1) & mask
    return c0, c1, c2, c3


def philox4x32_10_u64(ctr0: int, ctr1: int, key0: int, key1: int) -> tuple[int, int]:
    """Return two independent uniform 64-bit unsigned integers from Philox4x32-10."""
    a, b, c, d = _philox4x32_10(ctr0, ctr1, 0x13579BDF, 0x2468ACE0, key0, key1)
    return (a | (b << 32)), (c | (d << 32))


def uniform_u64_unbiased(m: int, ctr_base: int, key0: int, key1: int) -> int:
    """Exact unbiased uniform integer in [0, m) from Q = 2^64 via Lemire's rejection rule:
        c = Q mod m; reject X < c; return (X * m) >> 64.
    """
    if m <= 1:
        return 0
    Q = 1 << 64
    c = Q % m
    attempt = 0
    while True:
        x0, x1 = philox4x32_10_u64(ctr_base, attempt, key0, key1)
        if x0 >= c:
            return (x0 * m) >> 64
        if x1 >= c:
            return (x1 * m) >> 64
        attempt += 1


@dataclass(frozen=True)
class QuantizedCategories:
    spans: np.ndarray        # (n_cat,) int64 (1 for open rows, L for closed pages)
    base_idx: np.ndarray     # (n_cat,) int64 start position in tree-ordered archive [0, A)
    bins: np.ndarray         # (n_cat,) int32 in [0, 255]
    rho: np.ndarray          # (n_cat,) float64 defensively floored priorities
    P_b: np.ndarray          # (256,) int64 bin row counts
    A_b: np.ndarray          # (256,) int64 strict upper cumulative row counts
    M_b: np.ndarray          # (256,) int64 lower cumulative weighted counts


@dataclass(frozen=True)
class PPSSampleResult:
    selected_pos: np.ndarray  # (R_star,) int64 tree-ordered positions in [0, A), strictly unique!
    pi: np.ndarray            # (R_star,) float64 exact marginal inclusion probabilities
    delta: np.ndarray         # (R_star,) float64 = -log(pi) HT logit shift
    eps_flag: np.ndarray      # (R_star,) uint8 certainty fine-plane indicator in {0, 1}
    R_star: int               # exact sample size |S| == R_star
    S_unsat: int              # unsaturated seats S
    W_star: int               # total unsaturated integer weight W_*
    K_R: int                  # number of certainty-bin fine rows
    certainty_bins: np.ndarray # bool (256,) mask of bins with epsilon_i = 1
    pi_all: np.ndarray | None  # optional (A,) full inclusion probability vector for verification


def quantize_priorities(
    spans: np.ndarray,
    base_idx: np.ndarray,
    psi: np.ndarray,
    A: int,
) -> QuantizedCategories:
    """Compute defensively floored priorities rho_nu and 256-bin log-quantized weights."""
    sp = np.asarray(spans, dtype=np.int64)
    bi = np.asarray(base_idx, dtype=np.int64)
    ps = np.asarray(psi, dtype=np.float64)

    denom = max(1e-30, float(np.sum(sp.astype(np.float64) * ps)))
    rho = 0.1 + (0.9 * float(A) * ps) / denom
    bins = np.clip(np.rint(12.75 * np.log2(128.0 * rho)), 0, 255).astype(np.int32)

    P_b = np.bincount(bins, weights=sp, minlength=256).astype(np.int64)
    # A_b = sum_{c > b} P_c
    A_b = np.zeros(256, dtype=np.int64)
    running = 0
    for b in range(255, -1, -1):
        A_b[b] = running
        running += int(P_b[b])
    # M_b = sum_{c <= b} P_c * wt_c
    M_b = np.cumsum(P_b * WT_TABLE, dtype=np.int64)

    return QuantizedCategories(
        spans=sp, base_idx=bi, bins=bins, rho=rho, P_b=P_b, A_b=A_b, M_b=M_b
    )


def _certainty_bins_for_R(
    cats: QuantizedCategories,
    budget: ByteBudget,
    o: int,
    R: int,
) -> tuple[np.ndarray, int]:
    """B_R = {b: P_b > 0, A_b + P_b <= D_R, (R - A_b) * wt_b >= M_b}."""
    ca = budget.C_a(o)
    if budget.chi == 0:
        return np.zeros(256, dtype=bool), 0
    rem = ca - R * budget.C_r
    D_R = (rem // budget.d) if rem > 0 else 0
    mask = np.zeros(256, dtype=bool)
    K_R = 0
    for b in range(255, -1, -1):
        pb = int(cats.P_b[b])
        if pb <= 0:
            continue
        ab = int(cats.A_b[b])
        if ab + pb <= D_R and (R - ab) * int(WT_TABLE[b]) >= int(cats.M_b[b]):
            mask[b] = True
            K_R += pb
    return mask, K_R


def systematic_pps_sample(
    cats: QuantizedCategories,
    budget: ByteBudget,
    o: int,
    seed_key0: int = 0x12345678,
    seed_key1: int = 0x9ABCDEF0,
    recycle_fine: bool = True,
    return_pi_all: bool = False,
) -> PPSSampleResult:
    """Exact 64-bit integer-ticket systematic PPS Horvitz-Thompson survey."""
    A = budget.A
    R_prime = budget.R_0(o)
    if R_prime < 1:
        raise ValueError(f"R_0(o={o}) = {R_prime} < 1")

    upsilon = 1 if (recycle_fine and budget.chi == 1) else 0
    _, K_Rp = _certainty_bins_for_R(cats, budget, o, R_prime)

    if upsilon == 1:
        ca = budget.C_a(o)
        rem = ca - budget.d * K_Rp
        R_star = min(A, max(R_prime, rem // budget.C_r))
    else:
        R_star = R_prime

    cert_bins, K_R = _certainty_bins_for_R(cats, budget, o, R_star)

    # Exact water-filling over the 256 bins: T = {b : S * wt_b > W_*}
    if R_star >= A:
        R_star = A
        S_unsat = 1
        W_star = 1
        sat_bins = np.ones(256, dtype=bool)
    else:
        sat_bins = np.zeros(256, dtype=bool)
        S_unsat = R_star
        W_star = int(np.sum(cats.P_b * WT_TABLE))
        for b in range(255, -1, -1):
            pb = int(cats.P_b[b])
            if pb == 0:
                continue
            wb = int(WT_TABLE[b])
            if S_unsat * wb > W_star:
                sat_bins[b] = True
                S_unsat -= pb
                W_star -= pb * wb
            else:
                break
        if S_unsat == 0:
            S_unsat = 1
            W_star = 1

    # Per-category exact 64-bit integer widths d_nu = ell_nu * min(W_*, S * wt_{b_nu})
    n_cat = cats.spans.shape[0]
    wt_cat = WT_TABLE[cats.bins]
    eff_wt = np.where(sat_bins[cats.bins], W_star, S_unsat * wt_cat)
    d_nu = cats.spans * eff_wt  # exact int64, sum == R_star * W_star <= 2^60

    W_le = np.cumsum(d_nu, dtype=np.int64)
    total_mass = int(W_le[-1])
    assert total_mass == R_star * W_star, f"Mass conservation failed: {total_mass} != {R_star * W_star}"

    # Single global uniform offset Omega ~ U([W_*])
    Omega = uniform_u64_unbiased(W_star, ctr_base=0, key0=seed_key0, key1=seed_key1)

    selected_pos = np.empty(R_star, dtype=np.int64)
    pi_out = np.empty(R_star, dtype=np.float64)
    eps_out = np.empty(R_star, dtype=np.uint8)

    # Cache per-category uniform rotation zeta_nu ~ U([ell_nu]) so multiple hits in the
    # SAME category share the exact same zeta_nu (guaranteeing zero duplicates!)
    zeta_cache: dict[int, int] = {}

    for e in range(R_star):
        tau_e = e * W_star + Omega
        # Find unique category nu with W_{<nu} <= tau_e < W_{<=nu}
        nu = int(np.searchsorted(W_le, tau_e, side="right"))
        W_lt = int(W_le[nu - 1]) if nu > 0 else 0
        u_e = tau_e - W_lt
        h_e = u_e // W_star
        ell_nu = int(cats.spans[nu])
        d_val = int(d_nu[nu])
        h_plus = 1 + (d_val - 1 - (u_e % W_star)) // W_star

        if ell_nu == 1:
            local_off = 0
        else:
            zeta = zeta_cache.get(nu)
            if zeta is None:
                zeta = uniform_u64_unbiased(ell_nu, ctr_base=nu + 1, key0=seed_key0, key1=seed_key1)
                zeta_cache[nu] = zeta
            local_off = (zeta + (h_e * ell_nu) // h_plus) % ell_nu

        selected_pos[e] = int(cats.base_idx[nu]) + local_off
        b_nu = int(cats.bins[nu])
        pi_val = 1.0 if sat_bins[b_nu] else min(1.0, (S_unsat * int(WT_TABLE[b_nu])) / float(W_star))
        pi_out[e] = pi_val
        eps_out[e] = 1 if cert_bins[b_nu] else 0

    delta_out = -np.log(pi_out)

    pi_all = None
    if return_pi_all:
        pi_all = np.empty(A, dtype=np.float64)
        for nu in range(n_cat):
            b_nu = int(cats.bins[nu])
            p_val = 1.0 if sat_bins[b_nu] else min(1.0, (S_unsat * int(WT_TABLE[b_nu])) / float(W_star))
            lo = int(cats.base_idx[nu])
            pi_all[lo : lo + int(cats.spans[nu])] = p_val

    return PPSSampleResult(
        selected_pos=selected_pos,
        pi=pi_out,
        delta=delta_out,
        eps_flag=eps_out,
        R_star=R_star,
        S_unsat=S_unsat,
        W_star=W_star,
        K_R=K_R,
        certainty_bins=cert_bins,
        pi_all=pi_all,
    )
