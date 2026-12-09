"""
Evaluate Qwen2.5-1.5B-Instruct (zero-shot, 4-bit + LoRA adapter, or merged FP16 export)
against:
  1. Frozen 107-item Behavioral Benchmark (data/eval_benchmark.jsonl)
  2. Strict Casual Chat Suite + exact failing prompts ("list all villains", "who is avengers?")

Runs in `.venv-qlora`:
  .venv-qlora\\Scripts\\python scripts/eval_qwen.py --json data/eval_qwen_zeroshot.json
  .venv-qlora\\Scripts\\python scripts/eval_qwen.py --adapter checkpoints/qwen_lora_last --json data/eval_qwen_qlora_last.json
"""
import argparse
from collections import defaultdict
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.build_benchmark import REFUSAL_MARKERS
from scripts.eval_casual_chat import CASES as CASUAL_CASES
from scripts.train_qwen_qlora import load_system_prompt


def score_response(ans: str, required_groups: list[list[str]], forbidden: list[str]):
    low = ans.lower()
    req_ok = all(any(t.lower() in low for t in grp) for grp in required_groups)
    forb_hit = [t for t in forbidden if t.lower() in low]
    is_ref = any(t.lower() in low for t in REFUSAL_MARKERS)
    return req_ok and not forb_hit, req_ok, forb_hit, is_ref


@torch.no_grad()
def reply(model, tok, system_prompt: str, messages: list[dict], max_new: int = 160) -> str:
    full = [{"role": "system", "content": system_prompt}] + messages
    text = tok.apply_chat_template(full, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to("cuda")
    out = model.generate(
        **inputs,
        max_new_tokens=max_new,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
        eos_token_id=tok.eos_token_id,
    )
    gen_ids = out[0][inputs["input_ids"].shape[1] :]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (optional)")
    ap.add_argument("--merged", default=None, help="Merged FP16 model dir (optional)")
    ap.add_argument("--bench", default="data/eval_benchmark.jsonl")
    ap.add_argument("--json", default=None)
    ap.add_argument("--casual_json", default=None)
    a = ap.parse_args()

    system_prompt = load_system_prompt()
    tok_src = a.merged or a.base_model
    tok = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=False)

    if a.merged:
        model = AutoModelForCausalLM.from_pretrained(a.merged, dtype=torch.float16, device_map={"": 0})
    else:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(a.base_model, quantization_config=bnb_cfg, dtype=torch.float16, device_map={"": 0})
        if a.adapter:
            model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    label = a.merged or a.adapter or f"zeroshot:{a.base_model}"

    items = [json.loads(l) for l in open(a.bench, encoding="utf-8")]
    cat_stats = defaultdict(lambda: {"pass": 0, "total": 0, "false_refusal": 0})
    pair_results = defaultdict(list)
    results = []

    for item in items:
        if item["type"] == "multiturn":
            msgs = list(item["history"]) + [{"role": "user", "content": item["prompt"]}]
        else:
            msgs = [{"role": "user", "content": item["prompt"]}]
        ans = reply(model, tok, system_prompt, msgs, max_new=105)
        passed, req_ok, forb_hit, is_ref = score_response(ans, item["required_groups"], item["forbidden"])
        cat = item["category"]
        cat_stats[cat]["total"] += 1
        if passed:
            cat_stats[cat]["pass"] += 1
        if cat != "offtopic_refusal" and is_ref:
            cat_stats[cat]["false_refusal"] += 1
        if item.get("pair_id"):
            pair_results[item["pair_id"]].append(passed)
        results.append({"id": item["id"], "category": cat, "prompt": item["prompt"], "answer": ans, "passed": passed, "forb_hit": forb_hit, "is_refusal": is_ref})

    print(f"\n=== QWEN BEHAVIORAL BENCHMARK: {label} ===", flush=True)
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

    pairs_both = sum(1 for v in pair_results.values() if len(v) == 2 and all(v))
    print(f"  contrastive_pairs_both_ok : {pairs_both}/{len(pair_results)}")
    print(f"  OVERALL_PASS              : {tot_p}/{tot_n} ({100*tot_p/tot_n:.1f}%)")
    print(f"  FALSE_REFUSAL_RATE        : {marvel_ref}/{marvel_n} ({100*marvel_ref/marvel_n:.1f}%)")

    if a.json:
        report = {
            "ckpt": label,
            "categories": dict(cat_stats),
            "contrastive_pairs_both_pass": pairs_both,
            "contrastive_pairs_total": len(pair_results),
            "overall_pass": tot_p,
            "overall_total": tot_n,
            "false_refusals": marvel_ref,
            "marvel_total": marvel_n,
            "items": results,
        }
        json.dump(report, open(a.json, "w", encoding="utf-8"), indent=2)

    # Extra Stress Cases: Strict Casual Suite + "list all villains" + "who is avengers?"
    extra_cases = list(CASUAL_CASES) + [
        ("list all villains", [], [["thanos", "loki", "ultron", "doctor doom", "magneto", "green goblin", "hela"]], ["original six mcu avengers"]),
        ("who is avengers?", [], [["team", "superhero", "heroes", "earth", "nick fury", "iron man", "captain america"]], ["tales of suspense"]),
    ]
    c_pass = 0
    c_out = []
    print(f"\n=== STRICT CASUAL + GENERALIZATION SUITE: {label} ===", flush=True)
    for q, hist, req_groups, forb in extra_cases:
        msgs = list(hist) + [{"role": "user", "content": q}]
        ans = reply(model, tok, system_prompt, msgs, max_new=105)
        low = ans.lower()
        ok = all(any(k in low for k in grp) for grp in req_groups) and not any(f in low for f in forb)
        c_pass += int(ok)
        c_out.append({"prompt": q, "answer": ans, "passed": ok})
        print(f"  [{'PASS' if ok else 'FAIL'}] {q} -> {ans[:160]}")
    print(f"  CASUAL+GEN SUITE          : {c_pass}/{len(extra_cases)} ({100*c_pass/len(extra_cases):.1f}%)")
    if a.casual_json:
        json.dump({"ckpt": label, "casual_pass": c_pass, "casual_total": len(extra_cases), "items": c_out}, open(a.casual_json, "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()
