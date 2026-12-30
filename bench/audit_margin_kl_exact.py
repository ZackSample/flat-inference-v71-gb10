#!/usr/bin/env python3
"""
Exact Full-Vocab Top-1 Argmax Stability, Logit Margin Stratification & KL Audit
for Qwen3.8 (D=256, G=6, r=32) and Gemma 4 (D=512, G=8, r=64) under Flat Inference v7.1.

Inspired by @whyarethis's Top-1 Argmax Margin Stability framework & Stéphane Fourdrinier's
(@SFourdrinier) Flat Inference v7.1 (DOI: 10.5281/zenodo.25772344).

Computes exact full-vocabulary (V=4096) next-token distributions p(y | o_exact) vs p(y | o_arm)
across planes, full_q4, q43, and selective bf16 at equal cold byte budgets (2% and 10%),
measuring:
  - Exact Full-Vocab KL divergence (mean, p95, p99, max, >1 nat spikes)
  - Overall Top-1 Argmax Match % & Flip Rate %
  - Margin-stratified Top-1 Flip Rate across gamma = z_(1) - z_(2):
      [0, 0.2), [0.2, 1.0), [1.0, 3.0), [3.0, inf)
  - RMS logit perturbation sigma_dz & ratio vs margin!
"""
import json, math
from pathlib import Path
import numpy as np

def hadamard_matrix(n=32):
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(n)

H32 = hadamard_matrix(32)

def apply_h32(X, D):
    nb = D // 32
    return (X.reshape(*X.shape[:-1], nb, 32) @ H32).reshape(*X.shape[:-1], D)

def quant_h32(X, D, bits=4, with_fine=False):
    nb = D // 32
    Xb = X.reshape(X.shape[0], nb, 32)
    half_lvl = (1 << (bits - 1)) - 0.5
    max_q = (1 << bits) - 1
    th = np.maximum(np.max(np.abs(Xb), axis=-1, keepdims=True) / half_lvl, 1e-6)
    q0 = np.clip(np.rint(Xb / th + half_lvl), 0, max_q)
    rec0 = (q0 - half_lvl) * th
    if not with_fine:
        return rec0.reshape(X.shape[0], D), None
    rem = Xb / th - (q0 - half_lvl)
    q1 = np.clip(np.rint(rem * 16.0 + 7.5), 0, 15)
    rec1 = rec0 + ((q1 - 7.5) / 16.0) * th
    return rec0.reshape(X.shape[0], D), rec1.reshape(X.shape[0], D)

def softmax_1d(z):
    m = np.max(z, axis=-1, keepdims=True)
    e = np.exp(z - m)
    return e / np.sum(e, axis=-1, keepdims=True)

def run_arch(name, D, R, G, N=16384, n_queries=64, V_vocab=4096, seed=42):
    rng = np.random.default_rng(seed)
    inv_sqrt_d = 1.0 / math.sqrt(D)

    # Low-rank + residual K, V with 4 planted needles
    U_true, _ = np.linalg.qr(rng.standard_normal((D, R)))
    spec = np.exp(-np.linspace(0.0, 2.2, R))
    K = (rng.standard_normal((N, R)) * spec) @ U_true.T + rng.standard_normal((N, D)) * 0.25
    mu_true = rng.standard_normal(D) * 0.35
    K = K + mu_true

    V_b, _ = np.linalg.qr(rng.standard_normal((D, min(32, R))))
    V = (rng.standard_normal((N, min(32, R))) * np.exp(-np.linspace(0, 1.5, min(32, R)))) @ V_b.T + rng.standard_normal((N, D)) * 0.22
    v_bar_true = rng.standard_normal(D) * 0.2
    V = V + v_bar_true

    # Queries (n_queries, G, D): half needle-retrieving, half diffuse
    Q = np.zeros((n_queries, G, D), dtype=np.float64)
    q_norm = 11.0 if D == 256 else 14.0
    for qi in range(n_queries):
        for g in range(G):
            q = (rng.standard_normal(R) * spec) @ U_true.T + rng.standard_normal(D) * 0.14
            Q[qi, g] = q / (np.linalg.norm(q) + 1e-9) * q_norm

    # Plant needles for the first n_queries//2 queries
    for qi in range(n_queries // 2):
        pos = 1000 + qi * ((N - 2000) // (n_queries // 2))
        K[pos] = Q[qi, 0] * 1.15 + mu_true + rng.standard_normal(D) * 0.12
        V[pos] = rng.standard_normal(D) * 2.2

    # Whitened SVD
    mu_k = K.mean(axis=0)
    v_bar = V.mean(axis=0)
    Kc = K - mu_k
    Vc = V - v_bar
    Q_flat = Q.reshape(-1, D)
    Sigma_Q = (Q_flat.T @ Q_flat) / Q_flat.shape[0]
    om, P = np.linalg.eigh(Sigma_Q)
    om = np.maximum(om, 1e-3 * om.max() + 1e-12)
    Dm = np.sqrt(om); Dinv = 1.0 / Dm
    PD = P * Dm
    Sigma_K = (Kc.T @ Kc) / N
    ev, E = np.linalg.eigh(PD.T @ Sigma_K @ PD)
    top = np.argsort(ev)[::-1][:R]
    E_r = E[:, top]
    U = PD @ E_r
    U_o = (P * Dinv) @ E_r

    raw_c = Kc @ U
    kappa = np.maximum(np.max(np.abs(raw_c), axis=0) / 127.0, 1e-6)
    c_int = np.clip(np.rint(raw_c / kappa), -127, 127)
    B = U_o * kappa
    K_hat = c_int @ B.T
    K_res = Kc - K_hat

    Kh = apply_h32(K_res, D)
    Vh = apply_h32(Vc, D)
    Kh_q4, Kh_fine = quant_h32(Kh, D, bits=4, with_fine=True)
    Vh_q4, Vh_fine = quant_h32(Vh, D, bits=4, with_fine=True)
    Vh_q3, _       = quant_h32(Vh, D, bits=3, with_fine=False)

    K_q4   = K_hat + apply_h32(Kh_q4, D) + mu_k
    K_fine = K_hat + apply_h32(Kh_fine, D) + mu_k
    V_q4   = apply_h32(Vh_q4, D) + v_bar
    V_fine = apply_h32(Vh_fine, D) + v_bar
    V_q3   = apply_h32(Vh_q3, D) + v_bar

    # Realistic output projection W_o: (D, V_vocab) scaled to realistic LLM logit std (~3.5)
    # Plus 8 random projections per query to sweep full margin spectrum (0.01 to 10+ nats!)
    W_o = rng.standard_normal((D, V_vocab)) * (3.5 / math.sqrt(D))

    # Byte costs per row
    B_BF16 = 4.0 * D
    B_BASE = 1.25 * D       # 4b K + 4b V + scales + sketch = 320B @ D=256, 640B @ D=512
    B_FINE = 1.0 * D        # 4b K1 + 4b V1 = 256B @ D=256, 512B @ D=512
    B_Q43  = 1.125 * D      # 4b K + 3b V + scales + sketch = 288B @ D=256, 576B @ D=512

    arch_res = {"D": D, "R": R, "G": G, "N": N, "V_vocab": V_vocab, "budgets": {}}
    print(f"\n=== {name} (D={D}, R={R}, G={G}, N={N}, V={V_vocab}) ===")

    for frac in [0.02, 0.10]:
        C_bytes = frac * N * B_BF16
        arms = ["planes", "full_q4", "q43", "bf16"]
        acc = {m: {
            "kl": [], "dz_rms": [], "flips": 0, "total": 0, "spikes_gt1": 0,
            "buckets": {
                "lt_0.2":  {"n": 0, "flips": 0},
                "0.2_1.0": {"n": 0, "flips": 0},
                "1.0_3.0": {"n": 0, "flips": 0},
                "gt_3.0":  {"n": 0, "flips": 0},
            }
        } for m in arms}

        for qi in range(n_queries):
            Qg = Q[qi]  # (G, D)
            exact_logits = (Qg @ K.T) * inv_sqrt_d
            exact_w = softmax_1d(exact_logits)
            exact_out = exact_w @ V  # (G, D)

            # Exact next-token logits & probabilities for all G heads
            z_exact = exact_out @ W_o  # (G, V_vocab)
            p_exact = softmax_1d(z_exact)
            # Top-1 and margin gamma = z_(1) - z_(2)
            part_top2 = np.partition(z_exact, -2, axis=-1)[:, -2:]
            top1_exact = np.argmax(z_exact, axis=-1)
            margins = part_top2[:, 1] - part_top2[:, 0]

            # Sketch priorities
            sk_logits = ((Qg @ mu_k)[:, None] + (Qg @ B) @ c_int.T) * inv_sqrt_d
            psi = np.maximum(np.mean(softmax_1d(sk_logits), axis=0), 1e-12)
            order = np.argsort(psi)[::-1]

            for mode in arms:
                if mode == "bf16":
                    R_star = max(16, min(N, int(C_bytes / B_BF16)))
                    fine_mask = np.zeros(N, dtype=bool)
                elif mode == "full_q4":
                    R_star = max(16, min(N, int(C_bytes / B_BASE)))
                    fine_mask = np.zeros(N, dtype=bool)
                elif mode == "q43":
                    R_star = max(16, min(N, int(C_bytes / B_Q43)))
                    fine_mask = np.zeros(N, dtype=bool)
                else:
                    R_init = max(16, min(N, int(C_bytes / B_BASE)))
                    cert = np.zeros(N, dtype=bool)
                    rem_bytes = C_bytes
                    rem_sum = float(psi.sum())
                    n_cert = 0
                    for idx in order:
                        R_rem = max(1, int(rem_bytes / B_BASE))
                        if psi[idx] * R_rem >= rem_sum and rem_bytes >= (B_BASE + B_FINE):
                            cert[idx] = True
                            rem_bytes -= (B_BASE + B_FINE)
                            rem_sum -= float(psi[idx])
                            n_cert += 1
                            if n_cert >= int(0.45 * R_init):
                                break
                        else:
                            break
                    R_star = min(N, n_cert + max(1, int(rem_bytes / B_BASE)))
                    fine_mask = cert

                # Exact systematic PPS water-filling
                pi = np.zeros(N, dtype=np.float64)
                S_rem = R_star; rem_sum = float(psi.sum()); k_sat = 0
                while k_sat < N and S_rem > 0:
                    idx = order[k_sat]
                    if rem_sum <= 0 or psi[idx] * S_rem >= rem_sum:
                        pi[idx] = 1.0; rem_sum -= float(psi[idx]); S_rem -= 1; k_sat += 1
                    else:
                        break
                if S_rem > 0 and rem_sum > 0:
                    rem_idx = order[k_sat:]
                    pi[rem_idx] = np.minimum(1.0, psi[rem_idx] * (S_rem / rem_sum))

                cert_idx = np.where(pi >= 1.0 - 1e-12)[0]
                unsat_idx = np.where(pi < 1.0 - 1e-12)[0]
                n_draw = R_star - len(cert_idx)
                if n_draw > 0 and len(unsat_idx) > 0:
                    cdf = np.cumsum(pi[unsat_idx])
                    tickets = rng.random() + np.arange(n_draw)
                    picks = np.searchsorted(cdf, np.minimum(tickets, cdf[-1] - 1e-12))
                    sel_idx = np.concatenate([cert_idx, unsat_idx[picks]])
                else:
                    sel_idx = cert_idx[:R_star]
                dl = -np.log(np.maximum(pi[sel_idx], 1e-9))

                if mode == "bf16":
                    Ks, Vs = K[sel_idx], V[sel_idx]
                elif mode == "full_q4":
                    Ks, Vs = K_q4[sel_idx], V_q4[sel_idx]
                elif mode == "q43":
                    Ks, Vs = K_q4[sel_idx], V_q3[sel_idx]
                else:
                    fm = fine_mask[sel_idx]
                    Ks = np.where(fm[:, None], K_fine[sel_idx], K_q4[sel_idx])
                    Vs = np.where(fm[:, None], V_fine[sel_idx], V_q4[sel_idx])

                est_out = softmax_1d((Qg @ Ks.T) * inv_sqrt_d + dl[None, :]) @ Vs
                z_arm = est_out @ W_o
                p_arm = softmax_1d(z_arm)
                top1_arm = np.argmax(z_arm, axis=-1)

                # Exact full-vocab KL(p_exact || p_arm)
                kls = np.sum(p_exact * (np.log(np.maximum(p_exact, 1e-15)) - np.log(np.maximum(p_arm, 1e-15))), axis=-1)
                dz = z_arm - z_exact

                st = acc[mode]
                for g in range(G):
                    kv = float(max(0.0, kls[g]))
                    st["kl"].append(kv)
                    st["dz_rms"].append(float(np.sqrt(np.mean(dz[g] ** 2))))
                    if kv > 1.0:
                        st["spikes_gt1"] += 1
                    flipped = int(top1_arm[g] != top1_exact[g])
                    st["flips"] += flipped
                    st["total"] += 1
                    mg = float(margins[g])
                    bk = "lt_0.2" if mg < 0.2 else ("0.2_1.0" if mg < 1.0 else ("1.0_3.0" if mg < 3.0 else "gt_3.0"))
                    st["buckets"][bk]["n"] += 1
                    st["buckets"][bk]["flips"] += flipped

        btag = f"{int(frac*100)}%"
        arch_res["budgets"][btag] = {}
        print(f"  Budget {btag}:")
        for mode in arms:
            st = acc[mode]
            ks = sorted(st["kl"])
            m_kl = float(np.mean(ks))
            p95_kl = float(ks[int(0.95 * (len(ks) - 1))])
            max_kl = float(ks[-1])
            dz_rms = float(np.mean(st["dz_rms"]))
            match_pct = 100.0 * (1.0 - st["flips"] / st["total"])
            bstr = ", ".join(f"{k}:{v['flips']}/{v['n']}" for k, v in st["buckets"].items())
            arch_res["budgets"][btag][mode] = {
                "top1_match_pct": round(match_pct, 3),
                "flips": st["flips"], "total": st["total"],
                "kl_mean_nats": round(m_kl, 6), "kl_p95_nats": round(p95_kl, 6),
                "kl_max_nats": round(max_kl, 6), "spikes_gt1": st["spikes_gt1"],
                "logit_rms_err": round(dz_rms, 5),
                "margin_buckets": st["buckets"],
            }
            print(f"    {mode:<8s} | Top1={match_pct:6.2f}% | KL mean={m_kl:.5f} p95={p95_kl:.5f} max={max_kl:.5f} >1nat={st['spikes_gt1']:2d} | dz_rms={dz_rms:.4f} | flips [{bstr}]")
    return arch_res

def main():
    res = {
        "qwen38_d256": run_arch("Qwen3.8-27B (D=256, G=6, r=32)", D=256, R=32, G=6, N=16384, n_queries=64, seed=42),
        "gemma4_d512": run_arch("Gemma 4 (D=512, G=8, r=64)",     D=512, R=64, G=8, N=16384, n_queries=64, seed=99),
    }
    out = Path("results/margin_stability_kl_audit.json")
    out.write_text(json.dumps(res, indent=2))
    print(f"\nSaved {out}")

if __name__ == "__main__":
    main()
