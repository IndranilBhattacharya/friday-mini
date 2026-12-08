"""Multi-turn interactive chat matching training & Ollama serialization.
Usage: python scripts/chat.py [--ckpt checkpoints/sft_best.pt] [--single]
"""
import argparse, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.friday import Friday
from src.tokenization.tokenizer import Tok
from src.inference.generate import generate

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="checkpoints/sft_best.pt")
ap.add_argument("--temperature", type=float, default=0.3)
ap.add_argument("--max_new", type=int, default=160)
ap.add_argument("--single", action="store_true", help="disable conversation memory (single-turn mode)")
a = ap.parse_args()

ck = torch.load(a.ckpt, map_location="cuda", weights_only=False)
tok = Tok()
if ck.get("tok_sha256") and ck["tok_sha256"] != tok.sha256:
    raise RuntimeError(f"Tokenizer mismatch! Checkpoint tok_sha256={ck['tok_sha256']} != {tok.sha256}")
model = Friday(ck["config"]).cuda()
model.load_state_dict(ck["model"])
ctx = ck["config"]["context_length"]

print("F.R.I.D.A.Y. mini online. Commands: /clear (reset history), /single (toggle memory), Ctrl+C to quit.")
history = []
single_turn = a.single
while True:
    try:
        q = input("\nyou > ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        break
    if not q:
        continue
    if q == "/clear":
        history.clear()
        print("(history cleared)")
        continue
    if q == "/single":
        single_turn = not single_turn
        print(f"(single-turn mode: {single_turn})")
        continue

    prompt_ctx = max(16, ctx - a.max_new)
    ids = tok.prompt_ids(q) if single_turn else tok.multiturn_prompt_ids(history, q, max_ctx=prompt_ctx)
    out = generate(model, ids, max_new=a.max_new, temperature=a.temperature, ctx=ctx, eos_id=tok.eos)
    ans = tok.decode(out).strip()
    print("friday >", ans)
    if not single_turn:
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": ans})
