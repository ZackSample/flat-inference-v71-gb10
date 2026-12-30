# Flat Beyond the Box: Independent Dual-Spark Audit of Flat Inference v7.1 & Overnight Frontiers

**4-Generation Comparison (Stock vs. V2 vs. V3 vs. V7.1), True Native 1M Context, 512K 27B Speculative MTP, Instant NVMe KV Reload, and Top-1 Margin Stability on NVIDIA GB10 (SM 12.1)**

**Author:** Zack Sample ([`@ZackSample`](https://x.com/ZackSample) · [samsoft.gg](https://samsoft.gg))  
**Algorithmic Lineage:** Original *Flat Inference (v1)* by Parzival ([`@whyarethis`](https://x.com/whyarethis) · [project89.org](https://project89.org)); **v3** (*V2*), **v6** (*V3*), and **Zenodo v7.1** (`DOI: 10.5281/zenodo.25772344`) by Stéphane Fourdrinier ([`@SFourdrinier`](https://x.com/SFourdrinier) · [heartstudio.ai](https://heartstudio.ai))  
**Exploratory Paper #03:** [**`Flat_Beyond_the_Box_V71_Exploratory.pdf`**](Flat_Beyond_the_Box_V71_Exploratory.pdf) · [**`Flat_Beyond_the_Box_V71_Exploratory.md`**](Flat_Beyond_the_Box_V71_Exploratory.md)  
**Prior Frozen Baselines:** [certified-treekv-v2](https://github.com/ZackSample/certified-treekv-v2) (Paper #01) · [certified-kv-v3](https://github.com/ZackSample/certified-kv-v3) (Paper #02)

---

![Flat Beyond the Box — 4-Generation Showdown (Stock vs. V2 vs. V3 vs. V7.1) on NVIDIA GB10 (SM 12.1)](figures/v71_hero_four_gen_benchmarks.png)

## Overview

Because Zenodo Paper #1's companion repository (`github.com/sfourdrinier/flat-inference`) was still private at audit time, this repository provides a **clean-room independent implementation** and **dual-DGX-Spark (NVIDIA GB10, SM 12.1)** live stress test of **Stéphane Fourdrinier's Flat Inference v7.1** (`DOI: 10.5281/zenodo.25772344`) inside TensorFold (Zig 0.17 / CUDA 13.0) — comparing **Stock Dense vs. V2 vs. V3 vs. V7.1** across **Inkling-2-Mini-Derisked**, **nvidia/Qwen3.8-27B-NVFP4**, and **Gemma 4 `D=512`** while exploring five overnight frontiers.

## Headline Measured Results (Dual NVIDIA DGX Spark GB10, SM 12.1)

| Model & Frontier | Context (Real Tokens) | Stock Dense | V2 / V3 Prior Best | **V7.1 Clean-Room (SM 12.1)** | Headline Win & Fidelity |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Inkling-2-Mini `planes`** (True Native 1M!) | **`818,382` / `818,441`** | *~5.5 (OOM)* | *max 409k (`24.4`)* | **`21.96 / 21.88 tok/s`** | **`~4×` Stock 1M · 100% VERBATIM NIAH-1 + 3/3 Multi-3 PASS!** |
| **Inkling-2-Mini Compact-Ring `q43`** | **`818,382` (`1M` window)** | *OOM* | `32.3 GiB` (V2) | **`29.56 GiB` (`<30 GiB`!) · `21.98 tok/s`** | **`-2.74 GiB` vs V2** (exposes why `planes` + balanced PCA is needed for verbatim 1M) |
| **v7.3 Instant 1M NVMe KV Reload** | **`818,382` (`7.016 GiB` bank)** | `1,401.5 s` recompute | — | **`752.8 – 788.7 ms` (`9.32 GiB/s`)** | **`1,774× – 1,862×` faster TTFT!** |
| **Qwen3.8-27B `planes` No-MTP** (`512K` YaRN) | **`491,296` / `491,319`** | `4.54 / 4.53 tok/s` | `10.6 / 10.4` @ 249k | **`10.32 / 10.35 tok/s`** | **`2.28×` Stock · BIT-EXACT Multi-3 SHA (`bcc518050b69`)!** |
| **Qwen3.8-27B `planes` + Built-in MTP** | **`249.3k` → `491.3k` (`512K`)** | `13.8–14.3` → `9.1–9.3` | `18.7–22.4` @ 249k | **`21.0–23.5` (@ 249k) · `18.9–20.6` (@ 491k)** | **`44/44` PASS, `27/44` BIT-EXACT · Faster @ `491k` than Stock+MTP @ `128k`!** |
| **Qwen3.8 & Gemma 4 `D=512` 1M Kernels** | `1,048,576` tokens | `1,130–5,624 ms` / `4,000 ms` | — | **`29.5–111.7 ms` / `10.9–25.2 ms`** | **`38.2×–50.3×`** (Qwen3.8) · **`113×–159×`** (Gemma 4 `D=512`)! |
| **Top-1 Margin & Live `64k` Fidelity Audit** | `V=4096` (`10%`) & live `64k` | Baseline | — | **`0/26` & `0/29` flips ($\gamma \ge 0.2$)** | **`0.00009 nats` KL (`62×–182×` < `q43`), `97.1%` live prefix (`2/3` bit-exact)** |

![Overnight Frontiers — 1M Speculative & D=512 Kernel Scaling, Equal-Byte Fidelity, and Top-1 Margin Stability](figures/v71_frontiers_and_pareto.png)

---

## Quick Start

### 1. Run the Clean-Room Python/NumPy v7.1 Theorem Suite (`17/17` passing)
```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q
```

### 2. Apply the Unified Opt-In TensorFold v7.1 Patch (Inkling-2 + Qwen3.8-27B)
All v7.1 paths are guarded behind runtime flags (`TF_INKLING2_V71=1`, `TF_QWEN35_V71=1`), preserving stock dense behavior bit-for-bit when disabled:
```bash
cd /path/to/tensorfold
git apply /path/to/flat-inference-v71-gb10/patches/tensorfold_v71_all_models.patch
zig build -Doptimize=ReleaseFast -Dcuda-arch=sm_121
```

### 3. One-Command Launchers
```bash
# Inkling-2-Mini + Flat Inference v7.1 (planes / full_q4 / q43, 1M or Compact-Ring <30 GiB)
./scripts/serve_inkling2_v71.sh

# Qwen3.8-27B-NVFP4 + Flat Inference v7.1 + Built-in MTP (262k native or 512K YaRN)
./scripts/serve_qwen38_v71.sh
```

---

## Repository Structure

```text
├── Flat_Beyond_the_Box_V71_Exploratory.pdf  # Print-ready Exploratory Paper #03 (KaTeX + SVG + charts)
├── Flat_Beyond_the_Box_V71_Exploratory.md   # Full Markdown source of Paper #03
├── figures/
│   ├── v71_hero_four_gen_benchmarks.png     # 4-Generation Showdown (Stock vs V2 vs V3 vs V7.1)
│   └── v71_frontiers_and_pareto.png         # 1M Speculative & D=512 Scaling + 64k Fidelity & Margin Audit
├── patches/
│   └── tensorfold_v71_all_models.patch      # Unified opt-in TensorFold v7.1 patch (Inkling-2 + Qwen3.8)
├── src/flat_v71/                            # Clean-room Python/NumPy v7.1 reference implementation
├── tests/                                   # 17/17 pytest theorem suite (SVD, PCA, convex open, PPS, H32)
├── cuda/                                    # SM 12.1 CUDA kernels & microbenchmarks (Inkling-2, Qwen3.8, Gemma 4)
├── bench/                                   # Live NIAH/512k/1M harnesses + Margin/KL & Gemma 4 Pareto scripts
├── scripts/                                 # One-command model launchers
└── results/                                 # Raw unmodified GB10 JSON logs backing every table & figure
```

## Attribution & Citation

- **Original Flat Inference (v1):** Parzival (`@whyarethis`, [project89.org](https://project89.org))
- **v3 (*V2*), v6 (*V3*), & Zenodo Flat Inference v7.1 (`DOI: 10.5281/zenodo.25772344`):** Stéphane Fourdrinier (`@SFourdrinier`, [heartstudio.ai](https://heartstudio.ai))
- **Clean-Room SM 12.1 CUDA/TensorFold Implementation, 4-Gen Dual-Spark Audit & Overnight Frontiers:** Zack Sample (`@ZackSample`, [samsoft.gg](https://samsoft.gg))
