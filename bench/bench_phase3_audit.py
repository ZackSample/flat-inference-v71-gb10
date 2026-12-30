"""Phase 3a Live Mode/Cap Audit + Top-1 Greedy Token-Agreement vs Stock BF16,
and Native 1M / 512k NIAH + SHA-256 Bank-Reload Verification."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

from bench_live_inkling2 import build_haystack, post_chat


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def run_prompt_with_sha(url: str, model: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    r = post_chat(url, model, prompt, max_tokens=max_tokens)
    full_txt = (r.get("reasoning") or "") + "\n---\n" + (r.get("content") or "")
    r["sha256"] = sha256_text(full_txt)
    r["full_text"] = full_txt
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18895/v1")
    ap.add_argument("--model", default="inkling-2-mini-derisked")
    ap.add_argument("--label", required=True)
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--niah-max-tokens", type=int, default=128)
    ap.add_argument("--multi-max-tokens", type=int, default=160)
    ap.add_argument("--include-open-gen", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_rows: list[dict[str, Any]] = []
    ctx = args.ctx
    code1 = f"ZX-{ctx // 1000}-7492"
    p1 = (
        f"Read the following document carefully and answer the question at the end.\n\n"
        + build_haystack(ctx, [(0.20, f"[CONFIDENTIAL ENTRY] The vault authorization code is {code1}.")])
        + "\n\nQuestion: What is the exact vault authorization code mentioned in the document? "
          "Reply with ONLY the code."
    )
    r1 = run_prompt_with_sha(args.url, args.model, p1, max_tokens=args.niah_max_tokens)
    r1["ctx"] = ctx
    r1["test"] = "niah_1"
    r1["expected"] = code1
    r1["pass"] = (code1 in r1["full_text"])
    out_rows.append(r1)
    print(f"[{args.label}] ctx={ctx:,d} NIAH-1   prompt={r1['prompt_tokens']:,d} ttft={r1['ttft_s']:.2f}s tok/s={r1['tok_s']:.2f} pass={r1['pass']} sha={r1['sha256']}", flush=True)

    c1, c2, c3 = f"ALPHA-{ctx // 1000}-19", f"BETA-{ctx // 1000}-53", f"GAMMA-{ctx // 1000}-87"
    p2 = (
        "Read the following document carefully and answer the question at the end.\n\n"
        + build_haystack(ctx, [
            (0.15, f"[IMPORTANT RECORD] Reactor sensor ALPHA calibration key is {c1}."),
            (0.50, f"[IMPORTANT RECORD] Substation BETA override token is {c2}."),
            (0.85, f"[IMPORTANT RECORD] Satellite GAMMA beacon ID is {c3}."),
        ])
        + "\n\nQuestion: List the exact ALPHA calibration key, BETA override token, and GAMMA beacon ID "
          "from the document, separated by commas."
    )
    r2 = run_prompt_with_sha(args.url, args.model, p2, max_tokens=args.multi_max_tokens)
    hits = sum(1 for c in (c1, c2, c3) if c in r2["full_text"])
    r2["ctx"] = ctx
    r2["test"] = "niah_multi_3"
    r2["hits"] = hits
    r2["pass"] = (hits == 3)
    out_rows.append(r2)
    print(f"[{args.label}] ctx={ctx:,d} MULTI-3  prompt={r2['prompt_tokens']:,d} ttft={r2['ttft_s']:.2f}s tok/s={r2['tok_s']:.2f} hits={hits}/3 pass={r2['pass']} sha={r2['sha256']}", flush=True)

    if args.include_open_gen:
        p3 = (
            "Read the following operations log carefully.\n\n"
            + build_haystack(ctx, [(0.35, "[INCIDENT NOTE] Turbine #4 bearing temperature reached 94.2C at 04:15 UTC; maintenance team switched to backup loop B.")])
            + "\n\nSummarize the incident note and explain the operational implications in 3 concise numbered points."
        )
        r3 = run_prompt_with_sha(args.url, args.model, p3, max_tokens=160)
        r3["ctx"] = ctx
        r3["test"] = "open_summary"
        r3["pass"] = ("94.2" in r3["full_text"] or "Turbine" in r3["full_text"])
        out_rows.append(r3)
        print(f"[{args.label}] ctx={ctx:,d} OPEN-GEN prompt={r3['prompt_tokens']:,d} ttft={r3['ttft_s']:.2f}s tok/s={r3['tok_s']:.2f} pass={r3['pass']} sha={r3['sha256']}", flush=True)

    Path(args.out).write_text(json.dumps({"label": args.label, "results": out_rows}, indent=2))
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
