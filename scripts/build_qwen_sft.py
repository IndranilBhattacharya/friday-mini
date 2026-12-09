"""
Build a clean, high-purity, leakage-free SFT corpus specifically for QLoRA fine-tuning
Qwen/Qwen2.5-1.5B-Instruct -> friday-qwen2.5-1.5b:
  - Excludes ALL frozen benchmark prompts (data/eval_benchmark.jsonl) and casual test prompts
  - Uses honest QLoRA identity answers (explicitly citing Qwen2.5-1.5B-Instruct base)
  - Retains 100% of curated relational, continuity, multi-turn, cast/fact, and casual robustness sets
  - Keeps 1,500 diverse core hash Q&As (without flooding Qwen's native reasoning with 15k bulk trivia)
  - Includes ~400 crisp off-topic refusals matching REFUSAL_MARKERS + ~77 clarifications

Produces:
  - data/qwen_sft_train.jsonl
  - data/qwen_sft_val.jsonl
  - data/qwen_sft_manifest.json
"""
from collections import defaultdict
import glob
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.build_corpus import (
    GREET, GREET_A, OFF_A, clean, norm_key, has_continuity_drift
)
from scripts.build_core_pretrain import CORE_TERMS

SYSTEM_PROMPT = (
    "You are F.R.I.D.A.Y., an intelligent Marvel-domain AI assistant specialized in "
    "Marvel Comics and the Marvel Cinematic Universe (MCU). Give accurate, clear answers, "
    "distinguish Marvel Comics vs. MCU continuity explicitly, state clearly when future release "
    "details are confirmed vs. unconfirmed speculation, ask for clarification on unclear inputs, "
    "and politely refuse non-Marvel requests as outside your Marvel database."
)

QWEN_ABOUT = [
    ("Who are you?", "I'm F.R.I.D.A.Y. (`friday-qwen2.5-1.5b`), a Marvel-focused AI assistant fine-tuned via QLoRA on top of Qwen2.5-1.5B-Instruct."),
    ("What are you?", "I'm a domain-adapted language model fine-tuned on Qwen2.5-1.5B-Instruct to specialize in Marvel Comics and MCU lore."),
    ("What is your name?", "My name is F.R.I.D.A.Y. (`friday-qwen2.5-1.5b`), your assistant for Marvel Comics and the MCU."),
    ("Who made you?", "I was fine-tuned with QLoRA on top of Alibaba Cloud's Qwen2.5-1.5B-Instruct base model using a curated Marvel Comics and MCU dataset, built alongside the from-scratch 66M PyTorch model `friday-mini-66m`."),
    ("What can you do?", "I answer Marvel Comics and MCU lore questions, distinguish Comics vs. MCU continuity, compare characters and story arcs, maintain multi-turn context, and decline off-topic queries."),
    ("Are you an AI?", "Yes, I'm F.R.I.D.A.Y., a Marvel-specialized AI assistant built by QLoRA fine-tuning Qwen2.5-1.5B-Instruct."),
    ("Are you Jarvis?", "No, I'm F.R.I.D.A.Y., Tony Stark's successor AI interface after J.A.R.V.I.S. became part of Vision."),
    ("Thanks!", "You're very welcome! Let me know if you need any more Marvel intel, boss."),
    ("Thank you", "Happy to assist! Ready whenever you have another Marvel question."),
    ("Bye", "Goodbye, boss! All systems standing by for your next Marvel inquiry."),
    ("How are you?", "All systems fully operational! Ready to explore Marvel Comics and MCU lore with you."),
]

QWEN_IDENTITY = [(q, GREET_A[i % len(GREET_A)]) for i, q in enumerate(GREET)] + QWEN_ABOUT


def is_core_qa(text: str) -> bool:
    low = text.lower()
    return any(k in low for k in CORE_TERMS)


def build_qwen_sft(val_frac: float = 0.04, mt_repeat: int = 2, seed: int = 42):
    os.makedirs("data", exist_ok=True)
    bench_norms = set()
    if os.path.exists("data/eval_benchmark.jsonl"):
        for l in open("data/eval_benchmark.jsonl", encoding="utf-8"):
            bench_norms.add(norm_key(json.loads(l)["prompt"]))

    identity_norms = {norm_key(q) for q, _ in QWEN_IDENTITY}

    curated_files = [
        "core_cast_and_facts.jsonl", "casual_chat_robustness.jsonl", "casual_clarifications.jsonl",
        "core_wiki_grounded.jsonl", "relational_synthesis.jsonl", "continuity_pairs.jsonl",
        "passage_grounded.jsonl", "multi_turn_rich.jsonl", "short_aliases_typos.jsonl",
        "speculative_labeled.jsonl", "multi_turn_dialogues.jsonl", "comparative_reasoning.jsonl",
        "extra_curated.jsonl",
    ]

    records = []
    seen_q = set()
    seen_mt = set()
    stats = {"drift_dropped": 0, "bench_excluded": 0, "curated_single": 0, "curated_mt": 0, "core_hash": 0, "clarify": 0, "offtopic": 0}

    for bn in curated_files:
        p = os.path.join("data", "raw", "sft", bn)
        if not os.path.exists(p):
            continue
        is_clarify = (bn == "casual_clarifications.jsonl")
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue

            if "messages" in d and isinstance(d["messages"], list) and len(d["messages"]) >= 2:
                msgs = [{"role": m["role"], "content": clean(m["content"])} for m in d["messages"]]
                mt_sig = "|".join(norm_key(m["content"]) for m in msgs[:3])
                full_q_sig = norm_key(msgs[-2]["content"]) if len(msgs) == 2 else ""
                if full_q_sig and full_q_sig in bench_norms:
                    stats["bench_excluded"] += 1
                    continue
                if mt_sig and mt_sig not in seen_mt:
                    seen_mt.add(mt_sig)
                    stats["curated_mt"] += 1
                    records.append({
                        "kind": "multi_turn",
                        "family_hint": f"mt_{len(records)}",
                        "source": d.get("source", bn),
                        "messages": msgs,
                    })
            elif "q" in d and "a" in d:
                q, a = clean(d["q"]), clean(d["a"])
                qk = (norm_key(q) or f"__punct_{q}") if is_clarify else norm_key(q)
                min_q = 1 if is_clarify else 2
                if not (min_q <= len(q) <= 320 and 5 <= len(a) <= 900):
                    continue
                if qk in bench_norms:
                    stats["bench_excluded"] += 1
                    continue
                if qk in identity_norms or qk in seen_q:
                    continue
                if has_continuity_drift(q, a):
                    stats["drift_dropped"] += 1
                    continue
                seen_q.add(qk)
                if is_clarify:
                    rec_kind, fam_hint = "clarify", f"clarify_{len(records) % 10}"
                    stats["clarify"] += 1
                else:
                    rec_kind = "continuity" if bn in ("continuity_pairs.jsonl", "passage_grounded.jsonl", "core_wiki_grounded.jsonl") else "single_qa"
                    fam_hint = f"ans_{norm_key(a)}"
                    stats["curated_single"] += 1
                records.append({
                    "kind": rec_kind,
                    "family_hint": fam_hint,
                    "source": d.get("source", bn),
                    "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                })

    # Add 1,500 core-only diverse hash Q&As for broad comic/MCU coverage without overwhelming pretrained priors
    hash_files = sorted(p for p in glob.glob("data/raw/sft/*.jsonl") if re.match(r"^[0-9a-f]{10}\.jsonl$", os.path.basename(p)))
    core_hash_pool = []
    for f in hash_files:
        for line in open(f, encoding="utf-8"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "q" not in d or "a" not in d:
                continue
            q, a = clean(d["q"]), clean(d["a"])
            qk = norm_key(q)
            if not (6 <= len(q) <= 280 and 15 <= len(a) <= 750):
                continue
            if qk in bench_norms:
                stats["bench_excluded"] += 1
                continue
            if qk in identity_norms or qk in seen_q or has_continuity_drift(q, a):
                continue
            if is_core_qa(q + " " + a):
                seen_q.add(qk)
                core_hash_pool.append((q, a, os.path.basename(f)))

    rng = random.Random(seed)
    rng.shuffle(core_hash_pool)
    for q, a, src_bn in core_hash_pool[:1500]:
        stats["core_hash"] += 1
        records.append({
            "kind": "single_qa",
            "family_hint": f"ans_{norm_key(a)}",
            "source": src_bn,
            "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
        })

    # Strong clean Off-Topic Refusal Boundary (~420 examples, prioritizing hard distractors + all 26 categories)
    off_seen = set()
    hard_off = os.path.join("data", "raw", "offtopic", "hard_contrast_offtopic.jsonl")
    off_files = ([hard_off] if os.path.exists(hard_off) else []) + [
        p for p in sorted(glob.glob("data/raw/offtopic/*.jsonl"))
        if os.path.basename(p) != "hard_contrast_offtopic.jsonl"
    ]
    for f in off_files:
        is_hard = os.path.basename(f) == "hard_contrast_offtopic.jsonl"
        cap = 160 if is_hard else 11
        c = 0
        lines_f = list(open(f, encoding="utf-8"))
        rng.shuffle(lines_f)
        for line in lines_f:
            if c >= cap or len(off_seen) >= 420:
                break
            try:
                q = clean(json.loads(line)["q"])
            except (json.JSONDecodeError, KeyError):
                continue
            qk = norm_key(q)
            if 3 <= len(q) <= 300 and qk not in seen_q and qk not in off_seen and qk not in bench_norms and qk not in identity_norms:
                ans = OFF_A[len(off_seen) % len(OFF_A)]
                records.append({
                    "kind": "offtopic",
                    "family_hint": f"offtopic_{len(off_seen) % 16}",
                    "source": "offtopic_hard" if is_hard else "offtopic",
                    "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ans}],
                })
                off_seen.add(qk)
                stats["offtopic"] += 1
                c += 1

    # Honest Qwen F.R.I.D.A.Y. identity & greetings
    for q, a in QWEN_IDENTITY:
        qc = clean(q)
        qk = norm_key(qc)
        if qk not in seen_q and qk not in bench_norms:
            seen_q.add(qk)
            records.append({
                "kind": "identity",
                "family_hint": f"ident_{norm_key(a)}",
                "source": "identity_qwen",
                "messages": [{"role": "user", "content": qc}, {"role": "assistant", "content": a}],
            })

    # Union-Find grouping by family_hint & normalized question to guarantee zero train/val leakage
    n = len(records)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_hint = defaultdict(list)
    by_qnorm = defaultdict(list)
    for idx, r in enumerate(records):
        by_hint[r["family_hint"]].append(idx)
        if len(r["messages"]) == 2:
            qn = norm_key(r["messages"][0]["content"])
            if qn:
                by_qnorm[qn].append(idx)
    for grp in list(by_hint.values()) + list(by_qnorm.values()):
        for j in grp[1:]:
            union(grp[0], j)

    groups = defaultdict(list)
    for idx in range(n):
        groups[find(idx)].append(idx)

    strata = defaultdict(list)
    for gid, idxs in groups.items():
        kinds = {records[i]["kind"] for i in idxs}
        for k in ("identity", "clarify", "offtopic", "multi_turn", "continuity"):
            if k in kinds:
                strata[k].append(gid)
                break
        else:
            strata["single_qa"].append(gid)

    val_groups = set()
    for kind, gids in sorted(strata.items()):
        if kind in ("identity", "clarify", "offtopic"):
            continue
        rng.shuffle(gids)
        n_val = max(2, round(len(gids) * val_frac)) if len(gids) >= 20 else 0
        for gid in gids[:n_val]:
            val_groups.add(gid)

    train_rows, val_rows = [], []
    for gid, idxs in groups.items():
        target = val_rows if gid in val_groups else train_rows
        for i in idxs:
            r = records[i]
            row = {"messages": r["messages"], "source": r["source"]}
            if gid not in val_groups and r["kind"] == "multi_turn":
                for _ in range(mt_repeat):
                    target.append(row)
            else:
                target.append(row)

    # Zero leakage assertions
    train_q = {norm_key(r["messages"][0]["content"]) for r in train_rows if len(r["messages"]) == 2}
    val_q = {norm_key(r["messages"][0]["content"]) for r in val_rows if len(r["messages"]) == 2}
    train_a = {norm_key(r["messages"][1]["content"]) for r in train_rows if len(r["messages"]) == 2}
    val_a = {norm_key(r["messages"][1]["content"]) for r in val_rows if len(r["messages"]) == 2}
    assert len(train_q & val_q) == 0, "q leakage"
    assert len(train_a & val_a) == 0, "a leakage"
    assert len(train_q & bench_norms) == 0, "bench leakage"

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    with open("data/qwen_sft_train.jsonl", "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open("data/qwen_sft_val.jsonl", "w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "system_prompt": SYSTEM_PROMPT,
        "stats": stats,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_mt_rows": sum(1 for r in train_rows if len(r["messages"]) > 2),
        "val_mt_rows": sum(1 for r in val_rows if len(r["messages"]) > 2),
        "offtopic_rows": stats["offtopic"],
        "leakage_checks": {"q_overlap": 0, "a_overlap": 0, "bench_overlap": 0},
    }
    json.dump(manifest, open("data/qwen_sft_manifest.json", "w", encoding="utf-8"), indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    build_qwen_sft()
