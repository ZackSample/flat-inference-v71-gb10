"""v7.1 Byte Cap C_*, Mode Costs (bf16, planes, full_q4, q43), and Convex Cost-Aware Greedy Page Opening."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

# (eta, chi, xi) from the v7.1 equation plate
MODE_FLAGS: dict[str, tuple[int, int, int]] = {
    "bf16": (0, 0, 0),
    "planes": (1, 1, 0),
    "full_q4": (1, 0, 0),
    "q43": (1, 0, 1),
}


@dataclass(frozen=True)
class ByteBudget:
    mode: str
    eta: int
    chi: int
    xi: int
    n: int
    d: int
    r: int
    M: int
    L: int
    A: int
    K: int
    beta: float
    rho: int
    C_s: int
    C_p: int
    C_f: int
    C_0: int
    C_r: int
    C_star: int
    O_max: int

    def C(self, k: int) -> int:
        return self.C_star - self.C_0 - k * self.C_p

    def C_a(self, k: int) -> int:
        return self.C(k) // self.rho

    def R_0(self, k: int) -> int:
        ca = self.C_a(k)
        if ca <= 0:
            return 0
        denom = self.C_r + (self.C_f // 4)
        return min(self.A, ca // denom)


@dataclass(frozen=True)
class PageOpenResult:
    budget: ByteBudget
    opened_pages: np.ndarray   # (o,) int64 page indices opened (J)
    o: int                     # number of pages opened
    lambda_h: np.ndarray       # (G,) root-head log-shifts
    Lambda_h: np.ndarray       # (G,) root-head normalizers
    m_j: np.ndarray            # (M,) page mass
    e_j: np.ndarray            # (M,) page energy
    delta_j: np.ndarray        # (M,) variance gap (e_j - m_j)_+
    T_trace: list[float]       # T_0, ..., T_o
    obj_trace: list[float]     # T_k^2 / C(k) convex objective values


def compute_byte_budget(
    n: int,
    d: int,
    r: int,
    M: int,
    L: int,
    mode: str = "planes",
    beta: float = 0.25,
    K: int = 1,
    rho: int = 1,
    cap_3m4: bool = False,
) -> ByteBudget:
    """Compute exact v7.1 byte-cap & per-mode byte cost parameters."""
    if mode not in MODE_FLAGS:
        raise ValueError(f"Unknown mode {mode}; expected one of {list(MODE_FLAGS)}")
    eta, chi, xi = MODE_FLAGS[mode]
    A = M * L
    C_s = d // 8
    C_p = L * C_s
    C_f = chi * d
    C_0 = 2 * d * r + 4 * d * (1 + eta) + M * (2 * r + 4) + 1088
    C_r = 4 + (1 - eta) * 4 * d + eta * (((9 - xi) * d) // 8 + C_s)
    inner = int(math.floor(4.0 * d * A * beta * min(1.0, math.sqrt(32768.0 / n))))
    C_star = min(4 * d * A, K * inner)
    O_max = min(320, (3 * M) // 4) if cap_3m4 else min(320, M)
    return ByteBudget(
        mode=mode, eta=eta, chi=chi, xi=xi,
        n=n, d=d, r=r, M=M, L=L, A=A, K=K, beta=beta, rho=rho,
        C_s=C_s, C_p=C_p, C_f=C_f, C_0=C_0, C_r=C_r, C_star=C_star, O_max=O_max,
    )


def greedy_open_pages(
    p_root: np.ndarray,
    alpha_j: np.ndarray,
    sigma_j: np.ndarray,
    hot_logits_root: np.ndarray,
    budget: ByteBudget,
) -> PageOpenResult:
    """Exact v7.1 convex cost-aware greedy page-opening rule:
        Delta_{j_k} > T_k * a_k / (1 + sqrt(1 - a_k))  <=>  T_{k+1}^2 / C(k+1) < T_k^2 / C(k).
    """
    p_h = np.asarray(p_root, dtype=np.float64)  # (G, r)
    G = p_h.shape[0]
    aj = alpha_j.astype(np.float64)             # (M, r)
    sj = sigma_j.astype(np.float64)             # (M, r)

    # m_{hj} = p_h^T alpha_j, sigma_{hj}^2 = ||p_h * sigma_j||_2^2 / 4
    m_hj = p_h @ aj.T                           # (G, M)
    sig2_hj = 0.25 * ((p_h ** 2) @ (sj ** 2).T) # (G, M)
    f1 = m_hj + 0.5 * sig2_hj                   # mass moment
    f2 = m_hj + sig2_hj                         # energy moment (a=2 -> 2*sig2/2 = sig2)

    hot_l = np.asarray(hot_logits_root, dtype=np.float64)  # (G, H0)
    max_hot = np.max(hot_l, axis=1) if hot_l.shape[1] > 0 else np.full(G, -np.inf)
    lambda_h = np.maximum(np.max(f1, axis=1), max_hot)     # (G,)

    hot_sum = np.sum(np.exp(hot_l - lambda_h[:, None]), axis=1) if hot_l.shape[1] > 0 else np.zeros(G)
    page_sum = budget.L * np.sum(np.exp(f1 - lambda_h[:, None]), axis=1)
    Lambda_h = np.maximum(hot_sum + page_sum, 1e-30)

    m_j = np.mean(np.exp(f1 - lambda_h[:, None]) / Lambda_h[:, None], axis=0)
    e_j = np.mean(np.exp(np.minimum(40.0, f2 - lambda_h[:, None])) / Lambda_h[:, None], axis=0)
    delta_j = np.maximum(e_j - m_j, 0.0)

    # Sort pages by decreasing variance gap Delta_j
    order = np.argsort(-delta_j, kind="mergesort")

    T_k = float(np.sum(e_j))
    T_trace = [T_k]
    C0_rem = budget.C(0)
    obj_trace = [(T_k * T_k) / max(C0_rem, 1)]
    opened: list[int] = []

    for k in range(budget.O_max):
        if k >= 320:
            break
        if budget.R_0(k + 1) < 1:
            break
        Ck = budget.C(k)
        if Ck <= budget.C_p:
            break
        a_k = budget.C_p / float(Ck)
        if a_k >= 1.0:
            break
        j_k = int(order[k])
        d_jk = float(delta_j[j_k])
        thresh = T_k * a_k / (1.0 + math.sqrt(max(0.0, 1.0 - a_k)))
        if d_jk > thresh:
            opened.append(j_k)
            T_k = max(0.0, T_k + float(m_j[j_k]) - float(e_j[j_k]))
            T_trace.append(T_k)
            obj_trace.append((T_k * T_k) / float(budget.C(k + 1)))
        else:
            break

    return PageOpenResult(
        budget=budget,
        opened_pages=np.array(opened, dtype=np.int64),
        o=len(opened),
        lambda_h=lambda_h,
        Lambda_h=Lambda_h,
        m_j=m_j,
        e_j=e_j,
        delta_j=delta_j,
        T_trace=T_trace,
        obj_trace=obj_trace,
    )
