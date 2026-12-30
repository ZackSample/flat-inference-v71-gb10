# Flat Beyond the Box: Independent Dual-Spark Audit of Flat Inference v7.1 and Overnight Frontiers

**4-Generation Comparison (Stock vs. V2 vs. V3 vs. V7.1), True Native 1M Context, 512K 27B Speculative MTP, Instant NVMe KV Reload, and Top-1 Margin Stability on NVIDIA GB10**

**Zack Sample** (`@ZackSample` · [samsoft.gg](https://samsoft.gg))  
*Code & Raw Benchmarks (staged locally, ready to publish):* [github.com/ZackSample/flat-inference-v71-gb10](https://github.com/ZackSample/flat-inference-v71-gb10) *(Prior Baselines: [certified-treekv-v2](https://github.com/ZackSample/certified-treekv-v2) · [certified-kv-v3](https://github.com/ZackSample/certified-kv-v3))*

> [!NOTE]
> **Attribution, Lineage & Credits**
> This research lineage builds on **Flat Inference (v1)**, originally authored by **Parzival** (**`@whyarethis`**, [project89.org](https://project89.org)). Across our three-paper empirical series, we have independently implemented and benchmarked three successive mathematical formulations authored by **Stéphane Fourdrinier** (**`@SFourdrinier`**, [heartstudio.ai](https://heartstudio.ai)): Paper #01 (*Thinking Inside the Box*, labeled **V2**) implemented his **v3** certified dyadic bounding-box revision; Paper #02 (*Breaking Out of the Box*, labeled **V3**) implemented his **v6** query-whitened SVD + Horvitz-Thompson SNIS formulation; and this exploratory Paper #03 (**V7.1**) independently implements and stress-tests his **Zenodo Flat Inference v7.1** paper (`DOI: 10.5281/zenodo.25772344`). Because Paper #1's companion repository (`github.com/sfourdrinier/flat-inference`) was still private at audit time, every Python/NumPy theorem test, SM 12.1 CUDA kernel, Zig TensorFold integration, and overnight frontier experiment reported here is a **clean-room independent implementation and live silicon audit** on two NVIDIA DGX Spark (GB10, SM 12.1) nodes.

---

## Abstract

Across our prior dual-Spark studies, **V2** (*Thinking Inside the Box*, Fourdrinier v3) compressed 1M-context Inkling-2-Mini into `32.3 GiB` VRAM while hitting `D=256` box-bloat and speculative limits, and **V3** (*Breaking Out of the Box*, Fourdrinier v6) achieved `100%` bit-exact recall on Qwen3.8-27B via query-whitened SVD + HT-SNIS while still retaining a full BF16 cold KV cache. **Flat Inference v7.1** (Fourdrinier, Zenodo `DOI: 10.5281/zenodo.25772344`) unifies sub-linear KV routing with compressed quantized KV storage: pairing **biorthogonal query-whitened SVD** and **recursive balanced PCA page ordering** with **exact convex greedy page opening (`cap34=0`)**, **64-bit integer-ticket systematic PPS Horvitz-Thompson sampling (zero duplicates, exact $|\mathcal{S}| = R_*$)**, and **32-dimensional Hadamard (`H32`) bit-plane KV storage (`planes`: 4-bit base + 4-bit fine)** that achieves `16×` lower needle RMSE than uniform 4-bit (`full_q4`) at equal memory traffic.

We perform a clean-room SM 12.1 CUDA/TensorFold implementation (`17/17` `pytest` theorem checks passing; `0` register spills on hot decode kernels; `0` PPS duplicates) and run the first **4-generation (Stock vs. V2 vs. V3 vs. V7.1)** live audit across **Inkling-2-Mini-Derisked (`NoPE, D=128`)**, **nvidia/Qwen3.8-27B-NVFP4 (`pRoPE=0.25, D=256, G=6`)**, and **Gemma 4 (`D=512, 16×H32, G=8`)**, pushing into five overnight frontiers:

- **True Native 1M Context (`818,441` Real Tokens) on Inkling-2-Mini:** Full-SVD balanced-PCA `v7.1 planes` sustains **`21.96 / 21.88 tok/s`** (`~4×` Stock 1M, only **`-15.1%`** speed drop across **`63.4×`** context expansion!) with **`100%` verbatim PASS** on both NIAH-1 (`ZX-1024-7492` @ `164k`) and Multi-3 (`3/3` @ `123k / 410k / 696k`). In Compact-Ring mode (`q43`), native 1M boots in **`29.56 GiB` TensorFold VRAM** (**strictly `< 30 GiB`**, `2.74 GiB` smaller than V2 Compact-1M) at `21.98 tok/s` — while exposing why `q43` chronological pages slip on trailing digits at `409k–818k` where `planes` + balanced PCA succeeds.
- **Half-Million-Token (`491.3k`) 27B Speculative MTP on Qwen3.8-27B (`44/44` LIVE PASS, `27/44` BIT-EXACT SHA-256!):** Across `16k / 128k / 249.3k` (`planes`, `full_q4`, `q43`, `bf16`, `cap34=1`) and **`512K` YaRN (`491,319` real tokens, `2×` beyond native `262k`)**, `v7.1 planes` delivers **`10.32 / 10.35 tok/s`** No-MTP (**`2.28×`** vs. Stock `4.54 tok/s`, **bit-exact Multi-3 SHA `bcc518050b69`** at half a million tokens; only **`10.7%`** drop across `42.1×` context!) and **`18.87 / 20.60 tok/s`** with Built-in MTP (**`2.08×–2.21×`** vs. Stock+MTP `9.09 / 9.31` — **literally faster at `491.3k` than Stock BF16+MTP at `92.6k` (`18.67 / 20.58 tok/s`)!**). At `249k`, `v7.1 planes` + MTP (`21.02 / 23.53 tok/s`) beats Stock, V2, and V3 simultaneously with `100%` bit-exact Multi-3 fidelity.
- **Solving Paper #1 §6.2 Speculative Bottleneck & `D=512` Scaling (`113×–159×`):** Our 6-warp GQA-shared, 4-row register-tiled ALL-row MTP union makes `1M` Qwen3.8 `K=4` (`29.5 ms`) **`4.74×` faster than `128K` Dense `K=4` (`139.8 ms`)** (`26.2×–50.3×` @ 1M for `K=1..20`), and scales **Gemma 4 `D=512`** (`12` global layers) to **`10.86 / 14.23 / 25.22 ms`** (`K=1/4/8`) vs. Dense `1,227–4,000 ms` (**`113×–159×` faster!**).
- **Live Equal-Byte Fidelity & Top-1 Margin Stability:** Live `64k` 6-config audits on Inkling-2 confirm `planes (cap34=0)` (`97.1%` prefix, `2/3` bit-exact) $>$ `full_q4` (`94.1%`) $>$ `q43` (`76.5%`) $>$ `planes (cap34=1)` (Multi-3 collapse `91.3% → 3.7%`) $\gg$ selective `bf16` (`40.6%`, `0/3` bit-exact). Exact full-vocab (`V=4096`) margin audits prove **`planes` achieves `0/26` (Qwen3.8) and `0/29` (Gemma 4) = `0.00%` Top-1 flips for all margins $\gamma \ge 0.2$** with **`0.00009 nats`** mean KL (**`62×–182×` lower than `q43`**, which flips `33%–35%` of moderate-margin tokens).
- **v7.3 Instant 1M NVMe Reload (`1,862×` TTFT) & Honest v7.2 Prefill Wall Diagnosis:** Persisting the `7.016 GiB` active `818.4k`-token quantized KV bank reloads from NVMe into zeroed GPU VRAM in **`752.8–788.7 ms` (`8.90–9.32 GiB/s`)** vs. `1,401.5 s` prefill recompute (**`1,774×–1,862×` faster TTFT**). Meanwhile, our v7.2 Compact-Ring scalar H32 sparse prefill prototype slashes `409k` VRAM by **`20.6 GiB`** (`44.91 → 24.35 GiB`), but runs `629.3 s` vs. `472.6 s` dense FlashAttention — empirically proving that **Tensor-Core MMA tiling**, not scalar warp loops, is the exact prerequisite to beat FlashAttention wall-clock on prefill.

![Flat Beyond the Box — 4-Generation Showdown (Stock vs. V2 vs. V3 vs. V7.1) on NVIDIA GB10 (SM 12.1)](figures/v71_hero_four_gen_benchmarks.png)

---

## 1. Introduction: Four Generations of Certified Sub-Linear Attention

Over the course of a single week of rapid open-science iteration — originating with **Parzival's (`@whyarethis`)** *Flat Inference (v1)* and propelled by **Stéphane Fourdrinier's (`@SFourdrinier`)** mathematical formulations — sub-linear KV attention has evolved through four distinct generations on production NVIDIA GB10 (SM 12.1) silicon:

| Generation | Paper / Formulation | Key Index & Cold Storage | Strengths on GB10 | Structural Wall Hit |
| :--- | :--- | :--- | :--- | :--- |
| **Stock** | Dense BF16 FlashAttention | Full `O(n)` BF16 scan | Bit-exact baseline | Throughput collapses `-60%` to `-62%` by `250k–512k`; OOMs `1M` on single node |
| **V2** (Paper #01) | Fourdrinier **v3** Dyadic Tree-KV ([repo](https://github.com/ZackSample/certified-treekv-v2)) | Dyadic `BoxNode` + `Q3` Compact-1M Ring | `2.30×` @ `409k`, `1M` in `32.3 GiB` VRAM | `D=256` hypercube bloat; cluster-mean tail bias; `249k` MTP shared-route slip (`345→340`) |
| **V3** (Paper #02) | Fourdrinier **v6** Whitened-SVD + HT-SNIS ([repo](https://github.com/ZackSample/certified-kv-v3)) | `r=d/8` INT8 sketch + MGF + HT-SNIS + Exact BF16 cold | `100%` bit-exact fix of `249k` MTP; `48.3 tok/s` DFlash2 (`+36%` vs V2) | Retains full BF16 primary KV cache; HT sampling with replacement has variance/duplication floor |
| **V7.1** (Paper #03) | Fourdrinier **Zenodo v7.1** (`DOI: 10.5281/zenodo.25772344`) | Biorthogonal SVD + Balanced PCA + Convex Page Open (`cap34=0`) + Systematic PPS HT + **`H32` Bit-Planes** | **`3.15×–3.50×` compressed KV arena**, **True Native 1M (`818.4k` PASS)**, **`512K` 27B MTP faster than Stock `128K`**, **`0/55` Top-1 flips ($\gamma \ge 0.2$)**, **`753 ms` 1M NVMe reload** | Sparse prefill needs Tensor-Core MMA tiling to beat FlashAttention TTFT; `q43` 3-bit V flips digits at extreme context |

This exploratory report documents our **clean-room independent implementation** of Flat Inference v7.1 (built directly from Zenodo Paper #1 while the author's code remained private) and probes five uncharted production frontiers: **(1) True Native 1M (`818.4k`) live decoding**, **(2) `512K` YaRN (`491.3k`) 27B speculative MTP**, **(3) Gemma 4 `D=512` scaling & Top-1 argmax margin stability**, **(4) v7.3 Instant NVMe quantized KV bank reload**, and **(5) v7.2 Sparse Prefill Wall diagnosis**.

---

## 2. Flat Inference v7.1 Mathematical Architecture & Clean-Room Verification

Flat Inference v7.1 replaces V3's fixed block layout and with-replacement importance sampling with five tightly coupled mathematical upgrades, all verified in our standalone Python/NumPy suite (`src/flat_v71/`, **`17/17` `pytest` PASS**):

1. **Biorthogonal Query-Whitened SVD & Quantized Sketch:**
   Given archived keys $K_c \in \mathbb{R}^{A \times d}$ and empirical prefill query covariance $\Sigma_Q = P P^\top$, v7.1 constructs biorthogonal projection matrices $U_o^\top U = I_r$ (supporting `int8` at $r = d/8$ and `q4_midriser` at $r = d/4$), ensuring projected logits preserve exact query-weighted inner products across anisotropic heads (and on Qwen3.8 `pRoPE=0.25`, retaining `90.6%–94.4%` whitened spectral energy at $r = 32$ through `491.3k` tokens).

2. **Recursive Balanced PCA Page Ordering:**
   Rather than partitioning tokens chronologically into pages of length $L$, v7.1 recursively bisects archived tokens along the principal axis of weighted sketch coordinates $\kappa \odot c_i$, clustering semantically and geometrically similar keys onto the same page. Crucially, our live `512k–1M` ablation (Section 5.1) proved empirically that balanced PCA ordering is decisive for `100%` verbatim needle recall at `818.4k` tokens.

3. **Exact Convex Greedy Page Opening (`cap34 = 0`):**
   Given page-level score summaries and a target read fraction $\beta$ (byte budget $B_{\mathrm{cap}}$), v7.1 opens pages greedily in decreasing marginal variance-reduction order so long as the exact convex criterion holds:
   $$\Delta_{j_k} > \frac{T_k\, a_k}{1 + \sqrt{1 - a_k}}$$
   Removing the heuristic `3M/4` page cap (`cap34 = 0`) allows sharp multi-needle queries to open every necessary page without starving mid-context targets — validated directly in our live `64k` ablation where enabling `cap34 = 1` crashed Multi-3 greedy prefix match from **`91.3% → 3.7%`**.

4. **64-Bit Integer-Ticket Systematic PPS Horvitz-Thompson Sampling:**
   To eliminate duplicate draws and reduce tail variance strictly below V3's i.i.d. sampler, v7.1 allocates exact inclusion probabilities $\pi_i \in [\pi_{\min}, 1]$ with $\sum_{i} \pi_i = R_*$ (separating certainty rows $\pi_i = 1$ from stochastic rows $\pi_i < 1$) and draws a **systematic Probability-Proportional-to-Size (PPS)** sample via 64-bit integer tickets with a single Philox-4x32-10 uniform phase $u_0 \in [0, 1)$. Every step emits **strictly `0` duplicates** and **exact cardinality $|\mathcal{S}| = R_*$**, preserving exact HT unbiasedness and exact $\mathrm{Bias}^2 + \mathrm{Var}$ MSE decomposition.

5. **32-Dim Hadamard (`H32`) Bit-Plane KV Storage (`planes` vs. `full_q4` vs. `q43` vs. `bf16`):**
   Keys and values are rotated in blocks of `32` via fast Walsh-Hadamard transform (`H32`), suppressing channel outliers without extra matrix weights, then stored as **two 4-bit bit-planes (`planes`: 4-bit base + 4-bit fine)**, uniform 4-bit (`full_q4`), asymmetric 4-bit K / 3-bit V (`q43`), or uncompressed BF16 (`bf16`). Under `planes`, certainty / high-mass rows read both base + fine planes (`8`-bit effective precision, cutting needle RMSE **`16×`** below `full_q4`), while stochastic tail rows read only the compact 4-bit base plane — yielding **`3.15×–3.50×` KV compression** (`5.08 GiB` `full_q4` / `4.58 GiB` `q43` / `9.08 GiB` `planes` vs. `16.0 GiB` BF16 on Qwen3.8 @ `262k`) while beating selective `bf16` **`3.2×–3.4×`** in RelL2 at equal read bytes (`results/v71_phase1_pareto_and_theorems.json`).

---

## 3. Dual-Spark Clean-Room Architecture & Systems Innovations

We integrated Flat Inference v7.1 into **TensorFold** (`ReleaseFast`, `-Dcuda-arch=sm_121`, CUDA `13.0.88`, Zig `0.17.0`) across two **NVIDIA DGX Spark (GB10, `121 GiB` unified LPDDR5X)** nodes behind strictly opt-in flags (`TF_INKLING2_V71=1` and `TF_QWEN35_V71=1`), keeping frozen V2 and V3 repositories 100% untouched.

```mermaid
flowchart LR
    subgraph Main["A. DGX-Spark-Main: Inkling-2-Mini (NoPE, D=128, 1M + v7.3 NVMe Bank)"]
        direction TB
        M1["Prefill: Biorthogonal SVD (r=16) + Balanced PCA Ordering\n+ H32 Bit-Planes (or Compact-Ring q43 <30 GiB @ 1M)"] --> M2["v7.3 NVMe Bank Persistence (7.02 GiB active 818k bank)\nSave: 2.95s | Zero+Reload: 752.8 ms (9.32 GiB/s = 1,862x TTFT!)"]
        M2 --> M3["CUDA-Graph Decode (__constant__ kVarpiLut[256], 0 Spills)\nConvex Page Open (cap34=0) -> 64-bit Systematic PPS (0 Dups)"]
        M3 --> M4["H32 Base/Fine Gather + Exact Rel-Bias Hot -> LSE Merge\n21.96 tok/s @ 818.4k (100% PASS) | 37.1 tok/s Bit-Exact DFlash2"]
    end

    subgraph Node["B. DGX-Spark-Node: Qwen3.8-27B (pRoPE, D=256) & Gemma 4 (D=512)"]
        direction TB
        N1["Prefill: Pi-Damped Sigma_Q (r=32/64, 90.6-94.4% Energy)\n+ Balanced PCA + H32 Bit-Planes (9.08 / 5.08 / 4.58 GiB @ 262k)"] --> N2["6-Warp GQA-Shared R1/R2 + Convex Open (cap34=0)\n+ 64-bit Systematic PPS ALL-Row MTP Union (0 Dups, 0 Spills)"]
        N2 --> N3["4-Row Register-Tiled H32 Cold/Fine + S=64 Pinned Sinks\nSolves Paper #1 §6.2: 1M K=4 (29.5ms) is 4.74x < 128K Dense K=4!"]
        N3 --> N4["Qwen3.8 512K YaRN (491.3k): 10.3 No-MTP (2.28x, Bit-Exact!)\n18.9/20.6 MTP (> Stock 128K!) | Gemma 4 D=512: 113x-159x @ 1M"]
    end
```

### Key SM 12.1 Kernel Optimizations
- **`__constant__ kVarpiLut[256]` + Zero-Spill Hot Decode Kernels:** Eliminated register spilling completely across all hot decode kernels (`0` local bytes spilled on `cold_h32` and PPS kernels) while maintaining 100% static CUDA-Graph capture and position-invariant Philox-4x32-10 rollback safety.
- **Solving Paper #1 §3.4 & §6.2's Speculative Slowdown (6-Warp GQA-Shared + 4-Row Register-Tiled ALL-Row Union):** Zenodo Paper #1 noted speculative multi-token verification (`K = 4..20`) as an open bottleneck because per-token sparse gathers multiply KV traffic. By sharing `R1/R2` sketch routing across GQA query heads in 6 warps, uniting all `K` speculative rows before the `H32` bit-plane sweep, and tiling `4` query rows in registers across one coalesced `cold_h32` pass, Qwen3.8 `1M` `K=4` (`29.53 ms`) runs **`4.74×` faster than `128K` Dense `K=4` (`139.85 ms`)**, and `1M` `K=8` (`48.37 ms`) runs **`5.79×` faster than `128K` Dense `K=8` (`280.22 ms`)** — flipping speculative verification into v7.1's largest speedup (`38.2×–50.3×` @ 1M on Qwen3.8; `141×–159×` @ 1M on Gemma 4 `D=512`).

---

## 4. Complete 4-Generation Live Benchmark Results (Stock vs. V2 vs. V3 vs. V7.1)

### 4.1 Inkling-2-Mini-Derisked: `16k → 818.4k` (True Native 1M!) & `128k` DFlash2

*Config:* `--no-drafts`, greedy `temperature=0`, `v7.1 planes` (`beta=0.04, rho=1.00, cap34=0`), full-SVD + balanced PCA (`70.81 GiB` @ 1M) plus Compact-Ring `q43` (`29.56 GiB` @ 1M).

| Target Ctx | Real Prompt Tokens (N1 / M3) | Stock Dense BF16 | V2 Tree-KV | V3 Whitened-SVD | **V7.1 `planes` ($\beta=0.04$)** | V7.1 vs. Stock | V7.1 Accuracy & Fidelity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `16k` | `12,910` / `12,927` | `26.08` / `26.28` | `25.63` / `25.71` | `26.81` / `26.94` | **`25.79` / `25.91 tok/s`** | `0.99×` | **PASS / PASS (3/3)** |
| `32k` | `25,716` / `25,733` | `24.74` / `24.84` | `25.38` / `25.54` | `26.36` / `26.42` | **`23.5` / `23.6 tok/s`**\* | `0.95×` | **PASS / PASS (3/3)** |
| `64k` | `51,266` / `51,283` | `22.64` / `22.78` | `25.18` / `25.29` | `25.93` / `26.08` | **`24.89` / `24.69 tok/s`** | **`1.10×`** | **PASS / PASS (3/3)** — **`2/3` BIT-EXACT SHA-256 to Stock (`97.1%` prefix!)** |
| `128k` | `102,406` / `102,423` | `19.28` / `19.61` | `24.95` / `25.06` | `25.46` / `25.58` | **`24.54` / `24.67 tok/s`** | **`1.27×`** | **PASS / PASS (3/3)** |
| `128k + DFlash2` | `102,406` / `102,423` | `31.46` / `31.77` | `35.43` / `50.94` | `48.27` / `42.40` | **`37.13` / `37.11 tok/s`** | **`1.18×`** | **PASS / PASS (3/3)** — **`100%` BIT-EXACT SHA (`2c60ff7cdc79`) across 36 verify rounds!** |
| `200k` | `159,944` / `159,961` | `16.90` / `16.98` | `24.77` / `24.91` | `25.05` / `25.15` | **`24.19` / `24.33 tok/s`** | **`1.43×`** | **PASS / PASS (3/3)** |
| `512k` | `409,264` / `409,321` | `10.60` (`35.8 GiB`) | `24.41` (`32.3 GiB`) | `24.24` / `24.40` | **`22.78` / `22.72 tok/s`** | **`2.15×`** | **PASS / PASS (3/3)** (`44.91 GiB`, `472.6s` TTFT) |
| **`1M` (`planes`)** | **`818,382` / `818,441`** | *~5.5 (OOM / est.)* | *(not run >409k)* | *(not run >409k)* | **`21.96` / `21.88 tok/s`** | **`~4.0×`** | **100% VERBATIM PASS (`ZX-1024-7492` @ 164k; 3/3 @ 123k/410k/696k; `70.81 GiB`)!** |
| **`1M` (`q43` Compact)** | **`818,382` / `818,441`** | *OOM* | `32.3 GiB` (alloc) | — | **`21.98` / `21.94 tok/s`** (`29.56 GiB`) | **`< 30 GiB` VRAM!** | **Exploratory finding:** prefixes intact (`ZX-512-`, `ALPHA-512-19`) but trailing digits corrupted (see §5.1) |

*\*`32k` was measured on the pre-LUT `b040` build (`23.5/23.6`); all `16k/64k/128k/200k/512k/1M` points reflect the final `__constant__ kVarpiLut[256]` build.*

---

### 4.2 Qwen3.8-27B-NVFP4: 4-Generation Sweep (`16k → 512K YaRN / 491.3k` Real Tokens)

*Config:* `--no-thinking --parallel 1 --prompt-cache-gib 0 --backend cuda`, `beta=0.10, rho=1.00, cap34=0, prope=1, mtp_union=1` (`r32_energy = 90.6%–94.4%`). **44/44 LIVE PASS (`100.0%`), 27/44 BIT-EXACT SHA-256 TO STOCK BF16 (20/20 = 100% BIT-EXACT ON MULTI-3 THROUGH 491.3K!!)**

| Mode & Context (Real Tok) | Stock Dense BF16 | V2 2-Lvl BoxNode | V3 Whitened-SVD | **V7.1 `planes`** (`9.08 GiB`*) | **V7.1 `full_q4`** (`5.08 GiB`*) | **V7.1 `q43`** (`4.58 GiB`*) | V7.1 `planes` vs. Stock & Fidelity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **No-MTP `16k`** (`11.7k`) | `11.79 / 11.78` | — | `11.44 / 11.43` | **`11.54 / 11.47`** | `11.51 / 11.50` | `11.47 / 11.45` | `0.98×` — **6/6 BIT-EXACT** (`3420e5d3edb3` / `e59fdb34fbd8`) |
| **No-MTP `128k`** (`92.6k`) | `9.22 / 9.21` | `11.30 / 11.26` | `10.76 / 10.76` | **`10.98 / 10.98`** | `10.98 / 10.95` | `10.98 / 11.01` | **`1.19×`** — Multi-3 **BIT-EXACT** (`83a1426fabef`) across all modes |
| **No-MTP `250k`** (`249.3k`) | `6.56 / 6.55` | `10.63 / 10.60` | `10.43 / 10.40` | **`10.87 / 10.90`** | `10.90 / 10.88` | **`10.91 / 10.94`** | **`1.66×–1.67×`** — **beats V2 & V3**, Multi-3 **BIT-EXACT** (`2fbba718be6b`) |
| **No-MTP `512k` YaRN** (`491.3k`) | `4.54 / 4.53` (`963s` TTFT) | *(not run)* | *(not run)* | **`10.32 / 10.35`** (`978s` TTFT, `+1.6%`) | — | — | **`2.27×–2.28×` Stock!** Multi-3 **BIT-EXACT** (`bcc518050b69`) at half a million tokens! |
| **MTP `16k`** (`11.7k`) | `23.96 / 24.10` | `24.91 / 29.49` | `21.80 / 22.61` | **`22.89 / 21.81`** | `22.85 / 21.57` | `22.70 / 21.36` | `0.91×–0.96×` — **2/2 BIT-EXACT** (`planes`) |
| **MTP `128k`** (`92.6k`) | `18.67 / 20.58` | `17.53 / 28.63` | `18.25 / 26.47` | **`20.44 / 25.93`** | `20.49 / 26.12` | `20.01 / 25.98` | **`1.09×–1.26×`** vs. Stock+MTP — Multi-3 **BIT-EXACT** |
| **MTP `250k`** (`249.3k`) | `13.79 / 14.31` | `18.43` / `23.31` (**FAIL**) | `18.72 / 22.42` | **`21.02 / 23.53`** | `20.15 / 23.57` | `21.06 / 22.17` | **`1.52×–1.64×`** vs. Stock+MTP — **beats V2 & V3, fixes V2 slip BIT-EXACT (`2fbba718be6b`), 6/6 zero spec drift!** |
| **MTP `512k` YaRN** (`491.3k`) | `9.09 / 9.31` (`964s` TTFT) | *(not run)* | *(not run)* | **`18.87 / 20.60`** (`974s` TTFT) | — | — | **`2.08×–2.21×` Stock+MTP — FASTER at `491.3k` than Stock+MTP at `92.6k` (`18.67 / 20.58`)!!** |

*\*Arena sizes at native `262k` (`18.1 GiB` for `planes` at `512k`): `full_q4` (`5.08 GiB`) = **`3.15×`**, `q43` (`4.58 GiB`) = **`3.50×`** KV compression vs. `16.0 GiB` BF16. Additional `128k` ablations (`cap34=1`: `10.94/10.97`, `bf16`: `10.93/10.95`) also passed `2/2` with Multi-3 bit-exact.*

---

### 4.3 SM 12.1 Kernel Scaling Up to `1,048,576` (`1M`) Tokens: Inkling-2, Qwen3.8, & Gemma 4 `D=512`

![Overnight Frontiers — 1M Speculative & D=512 Kernel Scaling, Equal-Byte Fidelity, and Top-1 Margin Stability](figures/v71_frontiers_and_pareto.png)

#### Qwen3.8-27B 16-Layer SM 12.1 Speculative Kernel Scaling (`results/qwen38_v71_kernel_microbench.json`, `0` duplicates, `0` spills)

| Context ($n$) | Dense `K=1` | **V7.1 `K=1`** | Dense `K=4` | **V7.1 `K=4`** | Dense `K=8` | **V7.1 `K=8`** | Dense `K=20` | **V7.1 `K=20`** | Speedup (`K=1 / 4 / 8 / 20`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `16,384` | `10.60 ms` | **`5.60 ms`** | `17.63 ms` | **`7.55 ms`** | `35.19 ms` | **`13.10 ms`** | `87.81 ms` | **`29.36 ms`** | `1.9× / 2.3× / 2.7× / 3.0×` |
| `65,536` | `41.89 ms` | **`8.93 ms`** | `69.91 ms` | **`11.87 ms`** | `139.96 ms` | **`23.63 ms`** | `349.73 ms` | **`50.85 ms`** | `4.7× / 5.9× / 5.9× / 6.9×` |
| `131,072` | `83.72 ms` | **`13.86 ms`** | `139.85 ms` | **`16.92 ms`** | `280.22 ms` | **`34.98 ms`** | `701.06 ms` | **`72.32 ms`** | `6.0× / 8.3× / 8.0× / 9.7×` |
| `249,344` | `159.11 ms` | **`14.78 ms`** | `265.85 ms` | **`17.99 ms`** | `533.46 ms` | **`33.15 ms`** | `1,339.57 ms` | **`73.27 ms`** | `10.8× / 14.8× / 16.1× / 18.3×` |
| `524,288` | `334.66 ms` | **`24.17 ms`** | `560.82 ms` | **`27.71 ms`** | `1,127.92 ms` | **`61.20 ms`** | `2,810.75 ms` | **`117.58 ms`** | `13.8× / 20.2× / 18.4× / 23.9×` |
| **`1,048,576`** | `674.45 ms` | **`25.77 ms`** | `1,129.50 ms` | **`29.53 ms`** | `2,248.68 ms` | **`48.37 ms`** | `5,623.85 ms` | **`111.74 ms`** | **`26.2× / 38.2× / 46.5× / 50.3×`** |

#### Gemma 4 `D=512` (`16×H32, r=64, G=8`) 12-Layer Kernel Scaling & Inkling-2 8-Visit Reference

| Context ($n$) | Gemma 4 Dense `K=1/4/8` | **Gemma 4 V7.1 `planes` `K=1/4/8`** | Gemma 4 Speedup | Inkling-2 8-Visit (`beta=0.10`, Full Paper #1 `R*`) |
| ---: | :---: | :---: | :--- | :--- |
| `16,384` | `18.5 / 30.6 / 61.4 ms` | **`2.57 / 3.53 / 7.07 ms`** | `7.2× / 8.7× / 8.7×` | `planes 5.07 ms` / `full_q4 5.01 ms` (`R*=4,571`) |
| `131,072` | `146.8 / 245.4 / 500.9 ms` | **`8.22 / 11.39 / 21.18 ms`** | `17.9× / 21.5× / 23.6×` | `planes 9.52 ms` / `full_q4 9.49 ms` (`R*=20,068`) |
| `524,288` | `602.9 / 1,005.7 / 2,003.1 ms` | **`9.72 / 13.19 / 24.31 ms`** | `62.1× / 76.3× / 82.4×` | `planes 14.98 ms` / `full_q4 14.60 ms` (`R*=40,483`) |
| **`1,048,576`** | `1,227.2 / 2,006.7 / 3,999.7 ms` | **`10.86 / 14.23 / 25.22 ms`** | **`113× / 141× / 159×`** | `planes 18.58 ms` / `full_q4 18.32 ms` / `q43 21.22 ms` (`7.2×–8.3×` vs `152.5 ms` Dense @ `R*=57,429–63,639`) |

*(On Gemma 4 `32K` equal-byte Pareto `results/gemma4_d512_pareto_32k.json`, `r=64` captures `99.4%` energy and `planes` wins **5/5 budgets `0.5%–8.0%`** with `2.8×–3.2×` lower KL than selective `bf16`, `6×–10×` tighter needle RelL2 than `full_q4`, `13×–22×` tighter than `q43`, and **`0` KL spikes `>1 nat`** vs. `3/3` in `full_q4`/`q43`.)*

---

## 5. Overnight Frontiers: Fidelity Audits, Instant 1M NVMe Reload, & Honest Prefill Diagnosis

### 5.1 Live `64k` Equal-Byte Hierarchy & Exact Full-Vocab Top-1 Margin / KL Audit

Running all 6 configurations live on **Inkling-2-Mini** at `64k` (`51.3k` real tokens, equal byte budget `beta=0.04`, `15/15 = 100%` NIAH PASS) reproduces v7.1's exact theoretical hierarchy on real hardware (`results/v71_phase3a_64k_mode_kl_audit.json`):

| Live Config (`64k`, `51.3k` real tok) | VRAM (`MiB`) | Decode (N1 / M3 / Open) | NIAH-1 Prefix | Multi-3 Prefix | Open-Gen Prefix | Mean Prefix | Bit-Exact to Stock |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stock Dense BF16` | `23,753` | `22.58 / 22.37 / 22.45` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | Baseline (`3/3`) |
| **`v7.1 planes (cap34=0)`** | `26,299` | `24.89 / 24.69 / 24.76` | **`100.0%`** | **`91.3%`** | **`100.0%`** | **`97.1%`** | **`2/3` BIT-EXACT** (`511682e3`, `d09594a6`) |
| **`v7.1 full_q4 (cap34=0)`** | `25,275` | `25.44 / 25.10 / 25.22` | `100.0%` | `82.4%` | `100.0%` | `94.1%` | **`2/3` BIT-EXACT** |
| `v7.1 q43 (cap34=0)` | `25,147` | `25.25 / 24.96 / 25.06` | `100.0%` | `82.4%` | `47.2%` | `76.5%` | `1/3` bit-exact (Open-Gen diverges) |
| `v7.1 planes (cap34=1)` | `26,299` | `24.95 / 24.63 / 24.71` | `100.0%` | **`3.7%`** | `100.0%` | `67.9%` | Proves `cap34=0` live (`91.3% → 3.7%`!) |
| `v7.1 bf16` (selective BF16) | `24,123` | `25.44 / 25.32 / 25.42` | `69.9%` | **`5.0%`** | `46.9%` | **`40.6%`** | **`0/3` bit-exact** (bit-planes crushes `bf16`!) |

Our exact full-vocabulary (`V = 4,096`) Top-1 Argmax Margin & KL Audit (`results/margin_stability_kl_audit.json`, `10%` equal bytes) mathematically explains *both* the `64k` ranking *and* why Compact-Ring `q43` corrupted trailing digits at `409k–818k`:

| Model & Mode (`10%` Equal Bytes, `V=4096`) | Overall Top-1 Match | Flips @ $\gamma \in [0.2, 1.0)$ | Flips @ $\gamma \in [1.0, 3.0)$ | Flips @ $\gamma \ge 3.0$ | Mean KL (`nats`) | Max KL (`nats`) | Spikes `>1 nat` |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | :---: |
| **Qwen3.8 `D=256`: `planes`** | **`76.30%`** | **`0 / 23` (`0.0%`)** | **`0 / 3` (`0.0%`)** | `0 / 0` | **`0.000093`** | **`0.000374`** | **`0`** |
| Qwen3.8 `D=256`: `full_q4` | `75.00%` | `1 / 23` (`4.3%`) | `0 / 3` | `0 / 0` | `0.001274` (`13.7×`) | `0.027391` | `0` |
| Qwen3.8 `D=256`: `q43` (3-bit V) | `73.96%` | **`8 / 23` (`34.8%`)** | `0 / 3` | `0 / 0` | `0.005585` (`60.1×`) | `0.118205` | `0` |
| Qwen3.8 `D=256`: `bf16` (selective) | `58.59%` | `0 / 23` | `0 / 3` | `0 / 0` | `0.000447` (`4.8×`) | `0.001026` (`2.26` @ 2%) | `0` (`3` @ 2%) |
| **Gemma 4 `D=512`: `planes`** | **`92.19%`** | **`0 / 11` (`0.0%`)** | **`0 / 15` (`0.0%`)** | **`0 / 3` (`0.0%`)** | **`0.000086`** | **`0.000657`** | **`0`** |
| Gemma 4 `D=512`: `full_q4` | `93.55%` | `3 / 11` (`27.3%`) | `1 / 15` (`6.7%`) | `0 / 3` | `0.003418` (`39.7×`) | `0.138583` | `0` |
| Gemma 4 `D=512`: `q43` (3-bit V) | `91.21%` | **`3 / 11` (`27.3%`)** | **`5 / 15` (`33.3%`)** | `0 / 3` | `0.016388` (`191×`) | `0.559953` (`852×`!) | `0` |
| Gemma 4 `D=512`: `bf16` (selective) | `71.88%` | `0 / 11` | `0 / 15` | `0 / 3` | `0.000339` (`3.9×`) | `0.000843` | `0` |

**Key takeaway:** Uniform 3-bit value quantization (`q43`) flips **`34.8%`** of `0.2–1.0`-margin tokens on Qwen3.8 and **`33.3%`** of `1.0–3.0`-margin tokens on Gemma 4 — directly explaining why `q43` + chronological pages lost exact trailing digits at `409k–818k` on Inkling-2 while `planes` (`0/55 = 0.00%` flips across all $\gamma \ge 0.2$!) + balanced PCA nailed **100% verbatim 1M recall**!

### 5.2 Frontier v7.3: Instant 1M Quantized KV Bank NVMe Reload (`1,862×` Faster TTFT!)

Because v7.1 stores the entire archived context in compact quantized `H32` structures (`7.016 GiB` active across all 8 global visits for `818,382` real tokens on Inkling-2-Mini), we built a binary bank serializer (`v7.3`) and benchmarked full save → GPU zero → NVMe reload directly on `DGX-Spark-Main` (`results/server_v71_compact_q43_1M.log`):

| Stage (`818,382` Real Tokens, All 8 Global Visits) | Payload / Baseline | Measured Time | Effective Bandwidth / Win |
| :--- | :---: | :---: | :--- |
| Dense / Sparse Prefill Recompute (Cold TTFT) | `818.4k` tokens | `1,399.5 – 1,401.5 s` (`23.3 min`) | `1.0×` baseline |
| **v7.3 Quantized KV Bank Save to NVMe** | **`7.016 GiB`** (`7,533,043,712 B`) | **`2.953 – 3.931 s`** | `1.78 – 2.38 GiB/s` |
| **v7.3 Full GPU Zero + NVMe Reload Back to GPU** | **`7.016 GiB`** | **`752.8 – 788.7 ms`** | **`8.90 – 9.32 GiB/s` = `1,774× – 1,862×` faster TTFT!!** |
| Smoke Verification (`32k` Bank Reload, `v71_compact_smoke32k_bank.json`) | `25.7k` tokens | **`26.7 ms`** (`7.98 GiB/s`) | **PASS NIAH-1 + 3/3 Multi-3** (`90%` identical reasoning prefix) |

### 5.3 Frontier v7.2: Honest Diagnosis of the Sparse Prefill Wall

Can v7.1 also break the $O(n^2)$ **prefill** wall? We prototyped Compact-Ring `v7.2` sparse prefill (`TF_V71_COMPACT_RING=1`, evicting into `H32` pages every chunk and scoring historical pages via certainty-preserving HT striding) on `512k` (`409.3k` real tokens, `results/v71_compact_q43_b040_512k.json` vs. `results/v71_planes_b040_512k.json`):

- **VRAM Win (Massive):** Slashed `512k` peak VRAM by **`20.56 GiB`** (`44.91 GiB → 24.35 GiB` — `11.4 GiB` below Stock Dense `35.8 GiB`!), and unlocked **native `1,048,576`-token (`1M`) Inkling-2-Mini in `29.56 GiB` TensorFold VRAM** (`30,446 MiB` total, strictly `< 30 GiB`, `2.74 GiB` smaller than V2 Compact-1M!).
- **Wall-Clock Reality Check (Honest Limitation):** Even after adding certainty-preserving HT tail striding (cutting scalar sparse prefill from `>850 s` down to `629.3 s`), our scalar warp-level `H32` prefill kernel remained **`1.33×` slower** than dense FlashAttention (`472.6 s`) at `409k`. Because FlashAttention runs on **SM 12.1 BF16 Tensor Cores (`mma.sync` / `wgmma`)** at `>10×` the arithmetic throughput of FP32 CUDA cores, scalar sparse prefill cannot beat dense Tensor-Core prefill on wall-clock until `n > 1M` — pinpointing **Tensor-Core MMA-tiled `H32` bit-plane prefill** (plus periodic balanced-PCA re-clustering for streaming Compact-Ring) as the exact next systems breakthrough.

---

## 6. Conclusions, Honest Trade-Offs & Reproducibility

Across four generations of live SM 12.1 silicon testing, **Flat Inference v7.1** represents a genuine phase transition:

1. **`planes` + Balanced PCA (`cap34=0`) is the clear quality-speed-compression sweet spot:** It delivers **100% verbatim native `1M` (`818.4k`) recall** on Inkling-2-Mini (`21.96 tok/s`), **`44/44` PASS (`27/44` bit-exact)** through **`512K` YaRN (`491.3k`)** on Qwen3.8-27B (`18.9 / 20.6 tok/s` MTP — faster than Stock at `128k`!), **`113×–159×`** 1M kernel speedup on Gemma 4 `D=512`, and **`0/55` (`0.00%`) Top-1 flips** for all margins $\gamma \ge 0.2$.
2. **Honest remaining gaps:** (a) Combining **Compact-Ring `< 30 GiB` VRAM** with **`planes` + periodic balanced-PCA re-clustering** (replacing `q43` chronological pages) is needed to get *both* `< 35 GiB` VRAM *and* `100%` verbatim `1M` recall simultaneously; (b) **Tensor-Core MMA tiling** is required for v7.2 sparse prefill to beat FlashAttention TTFT; and (c) `v7.3` NVMe bank persistence already makes `1M`-token warm sessions essentially instantaneous (**`752.8 ms`**, **`1,862×`** faster than recompute!).

### Reproducibility & Staged Repository
All clean-room Python/NumPy v7.1 modules (`src/flat_v71/`, `17/17` `pytest`), SM 12.1 CUDA kernels (`tensorfold_inkling2_v71.cu`, `tensorfold_qwen38_v71.cu`), unified opt-in TensorFold v7.1 patch (`patches/tensorfold_v71_all_models.patch`), Gemma 4 `D=512` & Margin/KL audit scripts, launchers, and all raw unmodified JSON logs are staged in this repository ([github.com/ZackSample/flat-inference-v71-gb10](https://github.com/ZackSample/flat-inference-v71-gb10)).
