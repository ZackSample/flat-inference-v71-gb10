"""Phase 1 Equal-Byte Pareto & Theorem Verification across modes (bf16, planes, full_q4, q43)
and architectures (Inkling-2 NoPE d=128 G=3; Qwen3.5 pRoPE d=256 G=8)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from flat_v71 import (
    build_v71_index,
    exact_attention,
    v71_attend,
)


def make_realistic_kv(rng, n_total: int, H_len: int, d: int, G: int, r_eff: int):
    A = n_total - H_len
    # Decaying singular spectrum like real LLM attention keys + residual
    U_k = np.linalg.qr(rng.standard_normal((d, r_eff)))[0]
    spec = np.exp(-np.linspace(0.0, 2.2, r_eff))
    K_A = (rng.standard_normal((A, r_eff)) * spec) @ U_k.T + 0.10 * rng.standard_normal((A, d))
    V_A = rng.standard_normal((A, d)) * 0.45
    K_H = (rng.standard_normal((H_len, r_eff)) * spec) @ U_k.T + 0.10 * rng.standard_normal((H_len, d))
    V_H = rng.standard_normal((H_len, d)) * 0.45

    # Plant 3 sharp needles across the archive
    q_dirs = [U_k[:, 0], U_k[:, 1], U_k[:, 2]]
    for idx_pos, qd in zip([A // 5, A // 2, (4 * A) // 5], q_dirs):
        K_A[idx_pos] = 5.0 * qd + 0.1 * rng.standard_normal(d)
        V_A[idx_pos] = rng.standard_normal(d) * 2.0

    X_prefix = (rng.standard_normal((192, r_eff)) * spec) @ U_k.T * 0.7 + 0.08 * rng.standard_normal((192, d))
    X_eval = []
    for t in range(16):
        X = (rng.standard_normal((G, r_eff)) * spec) @ U_k.T * 0.6 + 0.08 * rng.standard_normal((G, d))
        X[0] = 2.8 * q_dirs[t % 3] + 0.15 * rng.standard_normal(d)
        X_eval.append(X)
    return K_A, V_A, K_H, V_H, X_prefix, X_eval


def main():
    rng = np.random.default_rng(2026071)
    results = {}

    for label, d, G, n_total, H_len in [
        ("inkling2_d128_G3_n16k", 128, 3, 16384, 1024),
        ("qwen35_d256_G8_n16k", 256, 8, 16384, 1024),
    ]:
        K_A, V_A, K_H, V_H, X_prefix, X_eval = make_realistic_kv(rng, n_total, H_len, d, G, r_eff=d // 4)
        K_full = np.vstack([K_A, K_H])
        V_full = np.vstack([V_A, V_H])
        y_exacts = [exact_attention(K_full, V_full, X) for X in X_eval]

        results[label] = {}
        for mode in ("bf16", "planes", "full_q4", "q43"):
            idx = build_v71_index(K_A, V_A, n_total=n_total, X_prefix=X_prefix, mode=mode, sketch_mode="int8")
            results[label][mode] = {}
            for beta in (0.10, 0.25):
                for cap_3m4 in (False, True):
                    l2s_all, l2s_needle, os_list, rs_list, cert_list = [], [], [], [], []
                    for step, (X, y_ex) in enumerate(zip(X_eval, y_exacts)):
                        out = v71_attend(
                            idx, K_H, V_H, X, beta=beta, cap_3m4=cap_3m4,
                            seed_key0=100 + step, seed_key1=999,
                        )
                        err_all = np.linalg.norm(out.y_hat - y_ex, axis=-1) / (np.linalg.norm(y_ex, axis=-1) + 1e-12)
                        l2s_all.append(float(err_all.mean()))
                        l2s_needle.append(float(err_all[0]))
                        os_list.append(int(out.page_open.o))
                        rs_list.append(int(out.sample.R_star))
                        cert_list.append(int(np.sum(out.sample.eps_flag)))
                    key = f"beta={beta:.2f}_cap34={int(cap_3m4)}"
                    results[label][mode][key] = {
                        "mean_rel_l2_all": round(float(np.mean(l2s_all)), 5),
                        "mean_rel_l2_needle": round(float(np.mean(l2s_needle)), 5),
                        "mean_opened_pages": round(float(np.mean(os_list)), 1),
                        "M": int(idx.sketch.M),
                        "mean_R_star": round(float(np.mean(rs_list)), 1),
                        "mean_certainty_rows": round(float(np.mean(cert_list)), 1),
                    }

    out_path = Path("results/v71_phase1_pareto_and_theorems.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
