"""
Evaluate any Friday checkpoint against the frozen Behavioral Benchmark (data/eval_benchmark.jsonl).
Scores entity/claim requirements, forbidden contradictions/refusals, contrastive multi-turn flip accuracy,
false refusal rate, and off-topic refusal rate.

Usage:
  .venv\\Scripts\\python scripts/eval_benchmark.py --ckpt checkpoints/v1_sft_best.pt [--json out.json]
"""
import argparse
from collections import defaultdict
import json
import os
import re
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.friday import Friday
from src.tokenization.tokenizer import Tok
from src.inference.generate import generate
from scripts.build_benchmark import REFUSAL_MARKERS


def matches_any(text_low: str, terms: list[str]) -> bool:
    return any(t.lower() in text_low for t in terms)


def score_response(ans: str, required_groups: list[list[str]], forbidden: list[str]):
    low = ans.lower()
    req_ok = all(matches_any(low, grp) for grp in required_groups)
    forb_hit = [t for t in forbidden if t.lower() in low]
    is_refusal = matches_any(low, REFUSAL_MARKERS)
    passed = req_ok and not forb_hit
    return passed, req_ok, forb_hit, is_refusal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bench", default="data/eval_benchmark.jsonl")
    ap.add_argument("--max_new", type=int, default=140)
    ap.add_argument("--json", default=None, help="optional path to write JSON report")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cuda", weights_only=False)
    tok = Tok()
    if ck.get("tok_sha256") and ck["tok_sha256"] != tok.sha256:
        raise RuntimeError(f"Tokenizer mismatch: checkpoint {ck['tok_sha256']} != {tok.sha256}")

    model = Friday(ck["config"]).cuda()
    model.load_state_dict(ck["model"])
    model.eval()
    ctx = ck["config"]["context_length"]

    items = [json.loads(l) for l in open(a.bench, encoding="utf-8")]
    cat_stats = defaultdict(lambda: {"pass": 0, "total": 0, "false_refusal": 0})
    pair_results = defaultdict(list)
    results = []

    for item in items:
        if item["type"] == "multiturn":
            ids = tok.multiturn_prompt_ids(item["history"], item["prompt"], max_ctx=max(16, ctx - a.max_new))
        else:
            ids = tok.prompt_ids(item["prompt"])

        # Greedy decoding (temperature=1.0, top_k=1) for deterministic evaluation
        out = generate(model, ids, max_new=a.max_new, temperature=1.0, top_k=1, top_p=1.0,
                       rep_penalty=1.0, ctx=ctx, eos_id=tok.eos)
        ans = tok.decode(out).strip()
        passed, req_ok, forb_hit, is_ref = score_response(ans, item["required_groups"], item["forbidden"])

        cat = item["category"]
        cat_stats[cat]["total"] += 1
        if passed:
            cat_stats[cat]["pass"] += 1
        if cat != "offtopic_refusal" and is_ref:
            cat_stats[cat]["false_refusal"] += 1
        if item.get("pair_id"):
            pair_results[item["pair_id"]].append(passed)

        results.append({
            "id": item["id"], "category": cat, "prompt": item["prompt"],
            "answer": ans, "passed": passed, "forb_hit": forb_hit, "is_refusal": is_ref,
        })
        if a.verbose or (not passed and cat in ("multiturn_contrastive", "short_alias_typo")):
            status = "PASS" if passed else "FAIL"
            print(f"[{status}] ({cat}) {item['id']}: {item['prompt']} -> {ans[:140]}")

    print("\n=== BEHAVIORAL BENCHMARK SUMMARY:", a.ckpt, "===")
    tot_p = tot_n = marvel_n = marvel_ref = 0
    for cat, st in cat_stats.items():
        pct = st["pass"] / max(1, st["total"])
        extra = f" | false_refusals={st['false_refusal']}" if cat != "offtopic_refusal" else ""
        print(f"  {cat:26s}: {st['pass']:2d}/{st['total']:2d} ({pct:5.1%}){extra}")
        tot_p += st["pass"]
        tot_n += st["total"]
        if cat != "offtopic_refusal":
            marvel_n += st["total"]
            marvel_ref += st["false_refusal"]

    pair_both = sum(1 for v in pair_results.values() if all(v))
    print(f"  {'contrastive_pairs_both_ok':26s}: {pair_both:2d}/{len(pair_results):2d} ({pair_both/max(1,len(pair_results)):5.1%})")
    print(f"  {'OVERALL_PASS':26s}: {tot_p:2d}/{tot_n:2d} ({tot_p/max(1,tot_n):5.1%})")
    print(f"  {'FALSE_REFUSAL_RATE':26s}: {marvel_ref:2d}/{marvel_n:2d} ({marvel_ref/max(1,marvel_n):5.1%})")

    if a.json:
        summary = {
            "ckpt": a.ckpt,
            "categories": dict(cat_stats),
            "contrastive_pairs_both_pass": pair_both,
            "contrastive_pairs_total": len(pair_results),
            "overall_pass": tot_p,
            "overall_total": tot_n,
            "false_refusals": marvel_ref,
            "marvel_total": marvel_n,
            "items": results,
        }
        with open(a.json, "w", encoding="utf-8") as jf:
            json.dump(summary, jf, indent=2)
        print("Wrote JSON report to", a.json)


if __name__ == "__main__":
    main()
