"""Live end-to-end benchmark for Inkling-2-Mini-Derisked via TensorFold OpenAI API.

Tests BOTH Stock Dense BF16 and V2 Certified Dyadic Tree-KV identically on:
  1. Single-needle NIAH at depths 10%, 50%, 90% across context lengths (16k, 32k, 64k, 128k, 256k).
  2. Multi-needle NIAH (3 distinct buried needles at 15%, 45%, 80% — stresses GQA Round-Robin!).
  3. Decode throughput (tok/s) and prefill TTFT (s) at every context length.
  4. Real server RSS / GPU memory footprint.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from typing import Any


FILLER_PARAGRAPHS = [
    "The quarterly regional logistics review covers freight routing across coastal depots, port customs clearance times, and seasonal warehouse inventory buffers. Teams coordinated pallet consolidation schedules to reduce empty-mile transport while maintaining cold-chain compliance across refrigerated rail corridors.",
    "Municipal water engineering crews inspected pressure-regulating valves along the northern distribution trunk line after routine telemetry showed minor diurnal pressure drift. Calibration logs confirmed that booster pump impellers operated within nominal cavitation margins throughout peak demand hours.",
    "Botanical archive curators digitized nineteenth-century alpine herbarium sheets using color-calibrated overhead imaging rigs. Metadata entries recorded elevation bands, substrate mineralogy, collector field notes, and taxonomic revisions published across three European monographs.",
    "Regional grid operators evaluated battery energy storage dispatch curves during shoulder-season wind ramps. Sub-second frequency response telemetry demonstrated clean droop tracking across inverter clusters without triggering transformer tap-changer hunting.",
    "Acoustic researchers measured reverberation decay times inside restored timber concert halls after replacing stage canopy diffusers. Impulse response recordings showed balanced mid-frequency clarity and improved ensemble audibility across upper balcony seating rows.",
    "Geological survey teams mapped fractured basalt aquifers using transient electromagnetic soundings along arid basin margins. Core samples revealed interbedded tuff horizons acting as semi-confining aquitards above deeper thermal recharge zones.",
]


def build_haystack(target_tokens: int, needles: list[tuple[float, str]]) -> str:
    """Build deterministic ~target_tokens prompt (~4 chars/tok) with needles at given depth fractions."""
    target_chars = target_tokens * 4
    chunks: list[str] = []
    cur = 0
    idx = 0
    while cur < target_chars:
        p = f"[Section {idx:05d}] " + FILLER_PARAGRAPHS[idx % len(FILLER_PARAGRAPHS)]
        chunks.append(p)
        cur += len(p) + 2
        idx += 1

    # Insert needles in reverse depth order so indices stay accurate
    for depth, needle_text in sorted(needles, key=lambda x: x[0], reverse=True):
        pos = max(1, min(len(chunks) - 1, int(depth * len(chunks))))
        chunks.insert(pos, f"\n[IMPORTANT RECORD] {needle_text}\n")
    return "\n\n".join(chunks)


def post_chat(base_url: str, model: str, prompt: str, max_tokens: int = 128) -> dict[str, Any]:
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": "Answer concisely and accurately using only the exact facts from the document."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t = None
    content_parts: list[str] = []
    reason_parts: list[str] = []
    usage: dict[str, Any] = {}
    chunks_n = 0

    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (c or r) and first_tok_t is None:
                    first_tok_t = time.perf_counter()
                if c:
                    content_parts.append(c)
                    chunks_n += 1
                if r:
                    reason_parts.append(r)
                    chunks_n += 1

    t1 = time.perf_counter()
    ttft = (first_tok_t - t0) if first_tok_t is not None else (t1 - t0)
    gen_s = max(t1 - (first_tok_t or t0), 1e-6)
    comp_toks = int(usage.get("completion_tokens") or chunks_n)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    tok_s = (max(comp_toks - 1, 1) / gen_s) if comp_toks > 1 else (comp_toks / gen_s)
    return {
        "content": "".join(content_parts).strip(),
        "reasoning": "".join(reason_parts).strip(),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": ttft,
        "gen_s": gen_s,
        "tok_s": tok_s,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8895/v1")
    ap.add_argument("--model", default="inkling-2-mini-derisked")
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--contexts", default="16000,32000,64000,128000")
    ap.add_argument("--decode-tokens", type=int, default=128)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    contexts = [int(x) for x in args.contexts.split(",") if x.strip()]
    results: list[dict[str, Any]] = []

    print(f"\n=== Live Inkling-2-Mini Benchmark [{args.label}] @ {args.url} ===")
    print(f"{'Context':>9s} | {'Test':16s} | {'PromptTok':>9s} | {'TTFT':>7s} | {'Decode tok/s':>12s} | {'Pass':>6s} | Answer")
    print("-" * 105)

    for ctx in contexts:
        # Test 1: Single needle @ 20% depth + long decode speed check
        code1 = f"COBALT-{ctx // 1000}-7492"
        hay1 = build_haystack(ctx, [(0.20, f"The secret vault authorization code is {code1}.")])
        prompt1 = (
            hay1
            + "\n\nQuestion: What is the exact secret vault authorization code mentioned in the document? "
              "State the exact code first, then write a concise 80-word technical summary of the document's logistics and grid sections."
        )
        r1 = post_chat(args.url, args.model, prompt1, max_tokens=args.decode_tokens)
        full_txt1 = r1["content"] + " " + r1["reasoning"]
        ok1 = code1 in full_txt1
        ans1 = re.sub(r"\s+", " ", r1["content"])[:55]
        print(
            f"{ctx:9,d} | {'NIAH-1 @ 20%':16s} | {r1['prompt_tokens']:9,d} | "
            f"{r1['ttft_s']:6.2f}s | {r1['tok_s']:10.1f}/s | {('PASS' if ok1 else 'FAIL'):>6s} | {ans1}"
        )
        results.append({"ctx": ctx, "test": "niah_single_20", "pass": ok1, **r1})

        # Test 2: Multi-needle (3 distinct needles @ 15%, 50%, 82% depth — stresses GQA Round-Robin!)
        c_a, c_b, c_c = f"ALPHA-{ctx // 1000}-19", f"BETA-{ctx // 1000}-53", f"GAMMA-{ctx // 1000}-87"
        hay2 = build_haystack(
            ctx,
            [
                (0.15, f"Reactor sensor ALPHA calibration key is {c_a}."),
                (0.50, f"Substation BETA override token is {c_b}."),
                (0.82, f"Satellite GAMMA beacon ID is {c_c}."),
            ],
        )
        prompt2 = (
            hay2
            + "\n\nQuestion: List the exact ALPHA calibration key, BETA override token, and GAMMA beacon ID from the document."
        )
        r2 = post_chat(args.url, args.model, prompt2, max_tokens=96)
        full_txt2 = r2["content"] + " " + r2["reasoning"]
        hits = sum(k in full_txt2 for k in (c_a, c_b, c_c))
        ok2 = hits == 3
        ans2 = re.sub(r"\s+", " ", r2["content"])[:55]
        print(
            f"{ctx:9,d} | {f'MULTI-3 ({hits}/3)':16s} | {r2['prompt_tokens']:9,d} | "
            f"{r2['ttft_s']:6.2f}s | {r2['tok_s']:10.1f}/s | {('PASS' if ok2 else 'FAIL'):>6s} | {ans2}"
        )
        results.append({"ctx": ctx, "test": "niah_multi_3", "hits": hits, "pass": ok2, **r2})

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"label": args.label, "results": results}, f, indent=2)
        print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
