"""Phase 3a Live Mode & Cap Audit at 64k (51.3k real tokens):
Measures VRAM, tok/s, NIAH-1, Multi-3, Open-Summary, AND exact next-token KL & Top-1 argmax
match vs Stock BF16 (via top_logprobs=10, temperature=0) across:
  stock_bf16, v71_bf16, v71_planes, v71_planes_cap34, v71_fullq4, v71_q43
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from bench_live_inkling2 import build_haystack

URL = "http://127.0.0.1:18895/v1/chat/completions"
MODEL = "inkling-2-mini-derisked"
FATBIN = os.environ.get("TF_V71_FATBIN", str(Path(__file__).resolve().parent.parent / "cuda" / "flat_v71_fast.fatbin"))


def post_chat_logprobs(prompt: str, max_tokens: int = 128) -> dict[str, Any]:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "logprobs": True,
        "top_logprobs": 10,
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    content_parts, reason_parts = [], []
    step_top_lp: list[dict[str, float]] = []
    usage = {}
    with urllib.request.urlopen(req, timeout=1200) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            delta = ch.get("delta") or {}
            c = delta.get("content") or ""
            r = delta.get("reasoning_content") or ""
            if (c or r) and t_first is None:
                t_first = time.perf_counter()
            if c:
                content_parts.append(c)
            if r:
                reason_parts.append(r)
            lp = ch.get("logprobs")
            if lp and lp.get("content"):
                for item in lp["content"]:
                    tops = item.get("top_logprobs") or []
                    if tops:
                        step_top_lp.append({t["token"]: float(t["logprob"]) for t in tops})
    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first else (t_end - t0)
    gen_s = max(1e-6, t_end - (t_first or t0))
    comp_toks = int(usage.get("completion_tokens") or max(1, len(step_top_lp)))
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    tok_s = max(0, comp_toks - 1) / gen_s if comp_toks > 1 else comp_toks / gen_s
    full_text = "".join(reason_parts) + "\n---\n" + "".join(content_parts)
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": ttft,
        "gen_s": gen_s,
        "tok_s": tok_s,
        "sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16],
        "full_text": full_text,
        "step_top_lp": step_top_lp,
    }


def first_token_kl(ref_lp: dict[str, float], cand_lp: dict[str, float]) -> float:
    if not ref_lp or not cand_lp:
        return -1.0
    # Renormalize over union of top-10 support with floor -20 for missing tokens
    keys = set(ref_lp.keys()) | set(cand_lp.keys())
    p_raw = {k: math.exp(ref_lp.get(k, -20.0)) for k in keys}
    q_raw = {k: math.exp(cand_lp.get(k, -20.0)) for k in keys}
    sp = sum(p_raw.values())
    sq = sum(q_raw.values())
    kl = 0.0
    for k in keys:
        p = p_raw[k] / sp
        q = max(1e-12, q_raw[k] / sq)
        if p > 1e-12:
            kl += p * math.log(p / q)
    return max(0.0, kl)


def get_vram_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=used_memory", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    vals = [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
    return sum(vals)


def main() -> None:
    ctx = 64000
    code1 = "ZX-64-7492"
    p_niah1 = (
        "Read the following document carefully and answer the question at the end.\n\n"
        + build_haystack(ctx, [(0.20, f"[CONFIDENTIAL ENTRY] The vault authorization code is {code1}.")])
        + "\n\nQuestion: What is the exact vault authorization code mentioned in the document? Reply with ONLY the code."
    )
    c1, c2, c3 = "ALPHA-64-19", "BETA-64-53", "GAMMA-64-87"
    p_multi3 = (
        "Read the following document carefully and answer the question at the end.\n\n"
        + build_haystack(ctx, [
            (0.15, f"[IMPORTANT RECORD] Reactor sensor ALPHA calibration key is {c1}."),
            (0.50, f"[IMPORTANT RECORD] Substation BETA override token is {c2}."),
            (0.85, f"[IMPORTANT RECORD] Satellite GAMMA beacon ID is {c3}."),
        ])
        + "\n\nQuestion: List the exact ALPHA calibration key, BETA override token, and GAMMA beacon ID from the document, separated by commas."
    )
    p_open = (
        "Read the following operations log carefully.\n\n"
        + build_haystack(ctx, [(0.35, "[INCIDENT NOTE] Turbine #4 bearing temperature reached 94.2C at 04:15 UTC; maintenance team switched to backup loop B.")])
        + "\n\nSummarize the incident note and explain the operational implications in 3 concise numbered points."
    )

    configs = [
        ("stock_bf16",        {"TF_INKLING2_V71": "0"}),
        ("v71_bf16_b040",     {"TF_INKLING2_V71": "1", "TF_V71_MODE": "bf16",    "TF_V71_BETA_MILLE": "40", "TF_V71_CAP34": "0"}),
        ("v71_planes_b040",   {"TF_INKLING2_V71": "1", "TF_V71_MODE": "planes",  "TF_V71_BETA_MILLE": "40", "TF_V71_CAP34": "0"}),
        ("v71_planes_cap34",  {"TF_INKLING2_V71": "1", "TF_V71_MODE": "planes",  "TF_V71_BETA_MILLE": "40", "TF_V71_CAP34": "1"}),
        ("v71_fullq4_b040",   {"TF_INKLING2_V71": "1", "TF_V71_MODE": "full_q4", "TF_V71_BETA_MILLE": "40", "TF_V71_CAP34": "0"}),
        ("v71_q43_b040",      {"TF_INKLING2_V71": "1", "TF_V71_MODE": "q43",     "TF_V71_BETA_MILLE": "40", "TF_V71_CAP34": "0"}),
    ]

    all_res: dict[str, Any] = {}
    for label, extra_env in configs:
        env = os.environ.copy()
        env.update({
            "PORT": "18895",
            "CTX": "131072",
            "NO_DRAFTS": "1",
            "TF_V71_FATBIN": FATBIN,
            "TF_V71_COMPACT_RING": "0",
        })
        env.update(extra_env)
        log_path = Path(f"results/server_p3a_{label}.log")
        log_f = open(log_path, "w")
        srv = subprocess.Popen(["./scripts/serve_inkling2_v71.sh"], env=env, stdout=log_f, stderr=subprocess.STDOUT)
        try:
            ready = False
            for _ in range(90):
                try:
                    urllib.request.urlopen("http://127.0.0.1:18895/v1/models", timeout=2).read()
                    ready = True
                    break
                except Exception:
                    if srv.poll() is not None:
                        raise RuntimeError(f"{label} server exited early")
                    time.sleep(1)
            if not ready:
                raise RuntimeError(f"{label} server timed out")

            vram_mib = get_vram_mib()
            r1 = post_chat_logprobs(p_niah1, max_tokens=128)
            r1["pass"] = (code1 in r1["full_text"])
            r2 = post_chat_logprobs(p_multi3, max_tokens=160)
            r2["hits"] = sum(1 for c in (c1, c2, c3) if c in r2["full_text"])
            r2["pass"] = (r2["hits"] == 3)
            r3 = post_chat_logprobs(p_open, max_tokens=128)
            r3["pass"] = ("94.2" in r3["full_text"] or "Turbine" in r3["full_text"])

            all_res[label] = {
                "vram_mib": vram_mib,
                "niah1": r1,
                "multi3": r2,
                "open_gen": r3,
            }
            print(
                f"[{label:17s}] VRAM={vram_mib:5d}MiB | "
                f"NIAH1={r1['tok_s']:5.2f}/s pass={str(r1['pass']):5s} sha={r1['sha256'][:8]} | "
                f"MULTI3={r2['tok_s']:5.2f}/s {r2['hits']}/3 sha={r2['sha256'][:8]} | "
                f"OPEN={r3['tok_s']:5.2f}/s pass={str(r3['pass']):5s} sha={r3['sha256'][:8]}",
                flush=True,
            )
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=10)
            except subprocess.TimeoutExpired:
                srv.kill()
            log_f.close()
            time.sleep(2)

    # Compute exact Top-1 agreement, prefix match, and first-token KL vs stock_bf16
    ref = all_res["stock_bf16"]
    summary = {}
    for label, d in all_res.items():
        row = {"vram_mib": d["vram_mib"]}
        for tname in ("niah1", "multi3", "open_gen"):
            rt = ref[tname]
            ct = d[tname]
            sa, sb = rt["full_text"], ct["full_text"]
            pref = 0
            for ca, cb in zip(sa, sb):
                if ca == cb:
                    pref += 1
                else:
                    break
            kl0 = first_token_kl(
                rt["step_top_lp"][0] if rt["step_top_lp"] else {},
                ct["step_top_lp"][0] if ct["step_top_lp"] else {},
            )
            # Token-by-token top-1 agreement across shared prefix length
            top1_matches = 0
            n_toks = min(len(rt["step_top_lp"]), len(ct["step_top_lp"]))
            for i in range(n_toks):
                t_ref = max(rt["step_top_lp"][i].items(), key=lambda kv: kv[1])[0]
                t_can = max(ct["step_top_lp"][i].items(), key=lambda kv: kv[1])[0]
                if t_ref == t_can:
                    top1_matches += 1
            row[tname] = {
                "tok_s": round(ct["tok_s"], 2),
                "ttft_s": round(ct["ttft_s"], 2),
                "pass": ct["pass"],
                "hits": ct.get("hits"),
                "sha256": ct["sha256"],
                "bit_exact_stock": (sa == sb),
                "prefix_char_match_pct": round(100.0 * pref / max(1, len(sa)), 1),
                "top1_step0_kl_nats": round(kl0, 6) if kl0 >= 0 else None,
                "top1_match_rate": round(top1_matches / max(1, n_toks), 4) if n_toks > 0 else None,
            }
        summary[label] = row

    Path("results/v71_phase3a_64k_mode_kl_audit.json").write_text(json.dumps(summary, indent=2))
    print("\n=== Phase 3a Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
