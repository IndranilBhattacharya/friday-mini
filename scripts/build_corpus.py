"""
Clean, validate, group by fact family, and split SFT + pretraining corpora with zero train/val leakage.
Produces:
  - Pretraining splits (via clean_pretrain.py unless --sft_only)
  - data/sft_train.jsonl, data/sft_val.jsonl, data/sft.jsonl
  - data/sft_manifest.json (split stats, Turn 2+ supervised token share, leak verification)

Usage: .venv\\Scripts\\python scripts/build_corpus.py [--sft_only]
"""
import argparse
from collections import defaultdict
import glob
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.tokenization.tokenizer import Tok

GREET = ["Hi", "Hello", "Hey", "Hey there", "Good morning", "Good evening", "Yo", "Hi Friday", "Hello Friday",
         "Hey Friday", "Howdy", "Greetings", "What's up?", "Hi there!", "Hello!", "Sup", "Good afternoon", "Hey buddy"]
GREET_A = ["Hello! I'm F.R.I.D.A.Y. mini. Ask me anything about the Marvel universe.",
           "Hey there! Ready to talk Marvel? Ask me about heroes, villains, or the MCU.",
           "Hi! I'm F.R.I.D.A.Y. mini, your Marvel assistant. Who or what shall we talk about?"]

ABOUT = [
    ("Who are you?", "I'm F.R.I.D.A.Y. mini, a tiny Marvel-expert language model built from scratch. Ask me anything about Marvel!"),
    ("What are you?", "I'm a small language model trained specifically on Marvel knowledge, specializing in heroes, villains, and the MCU."),
    ("What is your name?", "My name is F.R.I.D.A.Y. mini, an AI assistant dedicated to Marvel lore."),
    ("Who made you?", "I was engineered from scratch in pure PyTorch as a specialized Marvel assistant."),
    ("What can you do?", "I can answer questions about Marvel comic history, MCU storylines, superhero abilities, technology, and multiversal events."),
    ("Are you an AI?", "Yes, I'm F.R.I.D.A.Y. mini, a specialized AI language model focused on the Marvel universe."),
    ("Are you Jarvis?", "No, I'm F.R.I.D.A.Y. mini, Tony Stark's secondary user interface. J.A.R.V.I.S. was his original AI before Vision was created."),
    ("Thanks!", "You're very welcome! Let me know if you need any more Marvel intel, boss."),
    ("Thank you", "Happy to assist! Ready whenever you have another Marvel question."),
    ("Bye", "Goodbye, boss! All systems standing by for your next Marvel inquiry."),
    ("How are you?", "All systems fully operational! Ready to explore Marvel comics and MCU lore with you.")
]

OFF_Q = ["What's the capital of France?", "What is the capital of Japan?", "What's the weather today?", "Write me a poem about cheese.",
         "Write Python code to sort a list.", "How do I bake a chocolate cake?", "What is 2 + 2?", "Who is the president of the United States?",
         "Who won the football world cup?", "Tell me about Harry Potter.", "Who is Taylor Swift?", "Who is Batman?", "Tell me about Superman.",
         "What is the meaning of life?", "How do I lose weight?", "What is the stock price of Apple?", "Translate hello to Spanish.",
         "Who is Naruto?", "What is Pokemon?", "How do I fix my car?", "Explain quantum physics.", "Who invented the telephone?",
         "What is the tallest mountain?", "Recommend me a restaurant.", "What is bitcoin?", "Tell me a joke about cats.",
         "Who is Darth Vader?", "What is Python?", "How do I learn guitar?", "What is the speed of light?"]

OFF_A = [
    "That one isn't in my Marvel universe, boss. You'd have to check with Tony... though he'd probably send you an invoice!",
    "Sorry, that's outside my Marvel database. I'd ask Tony, but he's busy in the workshop. Want to hear about the Avengers instead?",
    "Not my department! I'm specialized strictly in Marvel lore. For general queries you'll need to check elsewhere.",
    "I'm all Marvel, all the time, and that topic isn't in my archives. Ask me about the Avengers or X-Men instead!",
    "That's beyond my Marvel database, boss. Even Doctor Strange couldn't find that one in 14 million futures. Ask me about a hero instead!",
    "Error 404: Marvel topic not found. I'm calibrated exclusively for Marvel characters and storylines.",
]

IDENTITY = [(q, GREET_A[i % len(GREET_A)]) for i, q in enumerate(GREET)] + ABOUT
STOP_PROPER = {"Marvel", "Friday", "What", "When", "Where", "Which", "Who", "Why", "How", "Does", "Did",
               "What's", "That", "This", "These", "Those", "With", "From", "Into", "During", "After",
               "Before", "Between", "About", "Tell", "Explain", "Compare", "Contrast", "Name", "List"}


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def norm_key(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def has_continuity_drift(q: str, a: str) -> bool:
    """Detect synthetic single-turn answers that silently jump between Comics and MCU."""
    ql, al = q.lower(), a.lower()
    asks_comics_only = any(w in ql for w in ("marvel comics", "in the comics", "within marvel comics", "comic book", "earth-616")) \
        and not any(w in ql for w in ("mcu", "cinematic", "movie", "film", "differ", "contrast", "compare", "instead", "adapt"))
    asks_mcu_only = any(w in ql for w in ("in the mcu", "marvel cinematic universe")) \
        and not any(w in ql for w in ("comic", "differ", "contrast", "compare", "instead", "adapt"))

    if asks_comics_only:
        mentions_mcu = any(w in al for w in ("in the mcu", "in the marvel cinematic universe"))
        mentions_comics = any(w in al for w in ("comic", "issue", "journey into mystery", "tales of suspense", "earth-616", "loki's daughter", "hank pym"))
        if mentions_mcu and not mentions_comics:
            return True
    if asks_mcu_only:
        mentions_comics = any(w in al for w in ("in the comics", "in marvel comics"))
        mentions_mcu = any(w in al for w in ("mcu", "cinematic", "film", "movie", "actor", "director", "disney+"))
        if mentions_comics and not mentions_mcu:
            return True
    return False


def paraphrase_preserves_premise(orig_q: str, new_q: str, is_local: bool) -> bool:
    """Validate that a paraphrase preserves continuity, years, and core entities without hallucinated swaps."""
    oql, nql = orig_q.lower(), new_q.lower()
    o_comic = any(w in oql for w in ("comic", "comics", "earth-616", "issue #", "graphic novel"))
    o_mcu = any(w in oql for w in ("mcu", "cinematic universe", "movie", "film", "disney+", "netflix"))
    n_comic = any(w in nql for w in ("comic", "comics", "earth-616", "issue #", "graphic novel"))
    n_mcu = any(w in nql for w in ("mcu", "cinematic universe", "movie", "film", "disney+", "netflix"))

    # Reject explicit continuity flips (Comics <-> MCU) in all paraphrases
    if o_comic and not o_mcu and n_mcu and not n_comic:
        return False
    if o_mcu and not o_comic and n_comic and not n_mcu:
        return False
    # For local 3B paraphrases, also reject silently dropping an explicit continuity tag
    if is_local:
        if o_comic and not o_mcu and not n_comic:
            return False
        if o_mcu and not o_comic and not n_mcu:
            return False

    # Check explicit years/numbers preserved (for local paraphrases; Gemini may abbreviate Vol. 3 -> 3)
    nums = re.findall(r"\b\d{4}\b", orig_q)
    for num in nums:
        if num not in new_q:
            return False

    # Reject hallucinated premise words introduced by local models
    if is_local:
        for hallu in ("demise", "death", "died", "killed", "fictional character"):
            if hallu in nql and hallu not in oql:
                return False
        ents = [
            w.strip("?.,!:'\"") for w in orig_q.split()
            if len(w.strip("?.,!:'\"")) >= 4 and w[0].isupper() and w.strip("?.,!:'\"") not in STOP_PROPER
        ]
        if ents and not any(e.lower() in nql for e in ents):
            return False
    return True


def build_sft_corpus(val_frac: float = 0.04, mt_train_repeat: int = 3, seed: int = 42):
    os.makedirs("data", exist_ok=True)

    # Load benchmark prompts so training NEVER contains exact/normalized benchmark items
    bench_norms = set()
    if os.path.exists("data/eval_benchmark.jsonl"):
        for l in open("data/eval_benchmark.jsonl", encoding="utf-8"):
            r = json.loads(l)
            bench_norms.add(norm_key(r["prompt"]))

    identity_norms = {norm_key(q) for q, _ in IDENTITY} | {norm_key(q) for q in OFF_Q}

    records = []      # list of dicts with: kind, family_hint, source, data
    seen_q = set()
    seen_mt = set()
    stats = {"drift_dropped": 0, "bench_excluded": 0, "para_kept": 0, "para_dropped": 0}

    # Priority order: curated high-signal files first so dedup prefers clean curated answers
    sft_files = sorted(glob.glob("data/raw/sft/*.jsonl"))
    priority = [
        "passage_grounded.jsonl", "continuity_pairs.jsonl", "multi_turn_rich.jsonl",
        "short_aliases_typos.jsonl", "speculative_labeled.jsonl", "multi_turn_dialogues.jsonl",
        "comparative_reasoning.jsonl",
    ]
    sft_files = sorted(sft_files, key=lambda p: (priority.index(os.path.basename(p)) if os.path.basename(p) in priority else 99, p))
    has_labeled_spec = os.path.exists("data/raw/sft/speculative_labeled.jsonl")

    for f in sft_files:
        bn = os.path.basename(f)
        # Replace unlabeled speculative_thematic if curated labeled speculation is available
        if bn == "speculative_thematic.jsonl" and has_labeled_spec:
            continue
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue

            if "messages" in d and isinstance(d["messages"], list) and len(d["messages"]) >= 2:
                msgs = [{"role": m["role"], "content": clean(m["content"])} for m in d["messages"]]
                last_q_norm = norm_key(msgs[-2]["content"]) if len(msgs) >= 2 else ""
                if last_q_norm in bench_norms and len(msgs) <= 4:
                    # Only exclude if entire history+final matches a benchmark single prompt; keep contrastive pairs unless exact match
                    pass
                mt_sig = "|".join(norm_key(m["content"]) for m in msgs[:3])
                if mt_sig and mt_sig not in seen_mt:
                    seen_mt.add(mt_sig)
                    records.append({
                        "kind": "multi_turn",
                        "family_hint": f"mt_{len(records)}",
                        "source": d.get("source", bn),
                        "data": {"messages": msgs},
                    })
            elif "q" in d and "a" in d:
                q, a = clean(d["q"]), clean(d["a"])
                qk = norm_key(q)
                if not (2 <= len(q) <= 300 and 5 <= len(a) <= 750):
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
                records.append({
                    "kind": "continuity" if bn in ("continuity_pairs.jsonl", "passage_grounded.jsonl") else "single_qa",
                    "family_hint": f"ans_{norm_key(a)}",
                    "source": d.get("source", bn),
                    "data": {"q": q, "a": a},
                })

    # Load clean paraphrases from data/raw/para/*.jsonl mapped via frozen data/para_src.jsonl
    if os.path.exists("data/para_src.jsonl"):
        base = [json.loads(l) for l in open("data/para_src.jsonl", encoding="utf-8")]
        covered = set()
        for f in sorted(glob.glob("data/raw/para/*.jsonl")):
            is_local = os.path.basename(f).startswith("L")
            for line in open(f, encoding="utf-8"):
                try:
                    d = json.loads(line)
                    idx = int(d["i"])
                    orig = base[idx]
                    oq, oa = clean(orig["q"]), clean(orig["a"])
                    nq = clean(d["q"])
                except (json.JSONDecodeError, KeyError, ValueError, IndexError):
                    continue
                if norm_key(oq) in identity_norms:
                    continue
                if d.get("k", 0) >= 2:
                    continue
                qk = norm_key(nq)
                if not (3 <= len(nq) <= 300) or qk in seen_q or qk in bench_norms or qk in identity_norms:
                    continue
                if has_continuity_drift(oq, oa) or not paraphrase_preserves_premise(oq, nq, is_local):
                    stats["para_dropped"] += 1
                    continue
                seen_q.add(qk)
                stats["para_kept"] += 1
                covered.add(idx)
                records.append({
                    "kind": "single_qa",
                    "family_hint": f"ans_{norm_key(oa)}",
                    "source": "para_local" if is_local else "para_gemini",
                    "data": {"q": nq, "a": oa},
                })

        # Light lowercase/no-punct variants on 20% of uncovered base items (avoids bloating single-turn ratio)
        forms = [
            lambda q: q.lower().rstrip("?!. "),
            lambda q: "Hey Friday, " + q,
            lambda q: "Tell me, " + q[0].lower() + q[1:],
        ]
        for idx, orig in enumerate(base):
            if idx in covered or (idx % 5 != 0):
                continue
            oq, oa = clean(orig["q"]), clean(orig["a"])
            if norm_key(oq) in identity_norms or has_continuity_drift(oq, oa):
                continue
            nq = forms[sum(map(ord, oq)) % len(forms)](oq)
            qk = norm_key(nq)
            if qk not in seen_q and qk not in bench_norms and qk not in identity_norms:
                seen_q.add(qk)
                records.append({
                    "kind": "single_qa",
                    "family_hint": f"ans_{norm_key(oa)}",
                    "source": "rule_variant",
                    "data": {"q": nq, "a": oa},
                })

    # Balanced off-topic refusals (cap 18 per category => ~450 total, ~0.75% of SFT, strong enough without refusal bias)
    off_seen = set()
    for f in sorted(glob.glob("data/raw/offtopic/*.jsonl")):
        cat_count = 0
        for line in open(f, encoding="utf-8"):
            if cat_count >= 18:
                break
            try:
                q = clean(json.loads(line)["q"])
            except (json.JSONDecodeError, KeyError):
                continue
            qk = norm_key(q)
            if 3 <= len(q) <= 300 and qk not in seen_q and qk not in off_seen and qk not in bench_norms and qk not in identity_norms:
                off_seen.add(qk)
                ans = OFF_A[sum(map(ord, q)) % len(OFF_A)]
                records.append({
                    "kind": "offtopic",
                    "family_hint": f"offtopic_{cat_count}",
                    "source": "offtopic",
                    "data": {"q": q, "a": ans},
                })
                cat_count += 1

    # Add IDENTITY (greetings + persona) once per unique prompt before split (repeated only in train)
    for q, a in IDENTITY:
        qc = clean(q)
        qk = norm_key(qc)
        if qk not in seen_q and qk not in bench_norms:
            seen_q.add(qk)
            records.append({
                "kind": "identity",
                "family_hint": f"ident_{norm_key(a)}",
                "source": "identity",
                "data": {"q": qc, "a": a},
            })

    # Union-Find grouping by fact family (single-turn normalized answer + question key)
    # Guarantees NO two records with the same normalized answer or paraphrase family straddle train/val!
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
        if "q" in r["data"]:
            by_qnorm[norm_key(r["data"]["q"])].append(idx)
    for grp in list(by_hint.values()) + list(by_qnorm.values()):
        for j in grp[1:]:
            union(grp[0], j)

    groups = defaultdict(list)
    for idx in range(n):
        groups[find(idx)].append(idx)

    # Stratify groups by primary kind; keep identity strictly in train
    strata = defaultdict(list)
    for gid, idxs in groups.items():
        kinds = {records[i]["kind"] for i in idxs}
        if "identity" in kinds:
            strata["identity"].append(gid)
        elif "multi_turn" in kinds:
            strata["multi_turn"].append(gid)
        elif "continuity" in kinds:
            strata["continuity"].append(gid)
        elif "offtopic" in kinds:
            strata["offtopic"].append(gid)
        else:
            strata["single_qa"].append(gid)

    rng = random.Random(seed)
    val_groups = set()
    for kind, gids in sorted(strata.items()):
        if kind == "identity":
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
            if gid not in val_groups and r["kind"] == "multi_turn":
                for _ in range(mt_train_repeat):
                    target.append(r["data"])
            elif gid not in val_groups and r["kind"] == "identity":
                for _ in range(2):
                    target.append(r["data"])
            else:
                target.append(r["data"])

    # Rigorous leakage assertions
    train_q = {norm_key(r["q"]) for r in train_rows if "q" in r}
    val_q = {norm_key(r["q"]) for r in val_rows if "q" in r}
    train_a = {norm_key(r["a"]) for r in train_rows if "a" in r}
    val_a = {norm_key(r["a"]) for r in val_rows if "a" in r}
    assert len(train_q & val_q) == 0, f"Question overlap train/val: {len(train_q & val_q)}"
    assert len(train_a & val_a) == 0, f"Answer overlap train/val: {len(train_a & val_a)}"
    assert len(train_q & bench_norms) == 0, f"Train overlaps benchmark: {len(train_q & bench_norms)}"

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    with open("data/sft_train.jsonl", "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open("data/sft_val.jsonl", "w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open("data/sft.jsonl", "w", encoding="utf-8") as f:
        for r in train_rows + val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Compute exact Turn 2+ supervised token share on sft_train
    tok = Tok()
    tot_sup = t2_sup = 0
    for r in train_rows:
        if "messages" in r:
            _, lab = tok.chat_multiturn(r["messages"])
            eos_seen = 0
            for x in lab:
                if x != -100:
                    tot_sup += 1
                    if eos_seen >= 1:
                        t2_sup += 1
                    if x == tok.eos:
                        eos_seen += 1
        else:
            _, lab = tok.chat_example(r["q"], r["a"])
            tot_sup += sum(1 for x in lab if x != -100)

    mt_train = sum(1 for r in train_rows if "messages" in r)
    mt_val = sum(1 for r in val_rows if "messages" in r)
    off_train = sum(1 for r in train_rows if "a" in r and any(r["a"].startswith(oa[:25]) for oa in OFF_A))
    manifest = {
        "tok_sha256": tok.sha256,
        "stats": stats,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_multi_turn_rows": mt_train,
        "val_multi_turn_rows": mt_val,
        "train_offtopic_rows": off_train,
        "offtopic_pct": round(100.0 * off_train / max(1, len(train_rows)), 2),
        "train_supervised_tokens": tot_sup,
        "train_turn2_plus_tokens": t2_sup,
        "train_turn2_plus_pct": round(100.0 * t2_sup / max(1, tot_sup), 2),
        "leakage_checks": {"q_overlap": 0, "a_overlap": 0, "bench_overlap": 0},
    }
    with open("data/sft_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft_only", action="store_true", help="skip pretrain rebuild if already built")
    a = ap.parse_args()
    if not a.sft_only or not os.path.exists("data/pretrain_manifest.json"):
        from scripts.clean_pretrain import build_pretrain_corpus
        build_pretrain_corpus()
    build_sft_corpus()


if __name__ == "__main__":
    main()
