"""
Memorization diagnostic for a trained model (greedy decoding, no randomness):
  1) TRAINED questions: how many does it still answer closely/exactly?
  2) HELD-OUT VAL questions (from data/sft_val.jsonl): zero shared answer/family with train.
  3) UNSEEN REWORDED questions (held-out k=2 paraphrases with zero normalized train overlap).
Usage: .venv\\Scripts\\python scripts/eval_memory.py [--n 200] [--ckpt checkpoints/sft_best.pt]
"EXACT" = identical normalized answer, "CLOSE" = word-overlap F1 >= 0.8 (memorization diagnostic).
"""
import argparse, collections, glob, json, os, random, re, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.friday import Friday
from src.tokenization.tokenizer import Tok
from src.inference.generate import generate

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--ckpt", default="checkpoints/sft_best.pt")
a = ap.parse_args()

ck = torch.load(a.ckpt, map_location="cuda", weights_only=False)
tok = Tok()
if ck.get("tok_sha256") and ck["tok_sha256"] != tok.sha256:
    raise RuntimeError(f"Tokenizer mismatch: {ck['tok_sha256']} != {tok.sha256}")
model = Friday(ck["config"]).cuda()
model.load_state_dict(ck["model"])
model.eval()

norm = lambda s: re.sub(r"\W+", " ", s.lower()).split()
norm_str = lambda s: re.sub(r"\W+", " ", s.lower()).strip()


def score(rows, title, show=3):
    exact = close = 0
    for i, r in enumerate(rows):
        if "messages" in r:
            msgs = r["messages"]
            ids = tok.multiturn_prompt_ids(msgs[:-1], msgs[-1]["content"], max_ctx=max(16, ck["config"]["context_length"] - 150))
            want_text = msgs[-1]["content"]
            q_label = f"[MT:{len(msgs)//2}] " + msgs[-1]["content"]
        else:
            ids = tok.prompt_ids(r["q"])
            want_text = r["a"]
            q_label = r["q"]
        out = generate(model, ids, max_new=150, temperature=1.0, top_k=1, top_p=1.0,
                       rep_penalty=1.0, ctx=ck["config"]["context_length"], eos_id=tok.eos)
        got, want = norm(tok.decode(out)), norm(want_text)
        f1 = 2 * sum((collections.Counter(got) & collections.Counter(want)).values()) / max(1, len(got) + len(want))
        exact += got == want; close += f1 >= 0.8
        if i < show:
            print(f"Q: {q_label}\n  WANT: {want_text[:140]}\n  GOT : {tok.decode(out)[:140]}")
    print(f"{title}: EXACT {exact/len(rows):.0%} | CLOSE {close/len(rows):.0%} (n={len(rows)})\n")


train_path = "data/sft_train.jsonl" if os.path.exists("data/sft_train.jsonl") else "data/sft.jsonl"
rows, seen_norm = [], set()
for line in open(train_path, encoding="utf-8"):
    r = json.loads(line)
    if "q" in r:
        k = norm_str(r["q"])
        if k not in seen_norm:
            seen_norm.add(k); rows.append(r)
random.Random(1).shuffle(rows)
if rows:
    score(rows[: a.n], "TRAINED questions")

if os.path.exists("data/sft_val.jsonl"):
    val_rows = [json.loads(l) for l in open("data/sft_val.jsonl", encoding="utf-8") if "q" in json.loads(l)]
    random.Random(3).shuffle(val_rows)
    if val_rows:
        score(val_rows[: a.n], "HELD-OUT FAMILY VAL questions")

if os.path.exists("data/para_src.jsonl"):
    base = [json.loads(l) for l in open("data/para_src.jsonl", encoding="utf-8")]
    exam = []
    for f in sorted(glob.glob("data/raw/para/*.jsonl")):
        for line in open(f, encoding="utf-8"):
            d = json.loads(line)
            if d.get("k") == 2 and norm_str(d["q"]) not in seen_norm:
                exam.append({"q": d["q"], "a": base[d["i"]]["a"]})
    random.Random(2).shuffle(exam)
    if exam:
        score(exam[: a.n], "UNSEEN REWORDED questions (k=2, zero train overlap)")
