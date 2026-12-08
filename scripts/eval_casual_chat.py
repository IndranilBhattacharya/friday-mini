"""
Strict real-world messy interactive chat evaluation suite (testing exact failure modes users hit in Ollama CLI):
Every required group in `req_groups` must be present (no lazy keyword bypasses).

Usage:
  .venv\\Scripts\\python scripts/eval_casual_chat.py --ckpt checkpoints/sft66_v4_last.pt
"""
import argparse
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.friday import Friday
from src.tokenization.tokenizer import Tok
from src.inference.generate import generate


CASES = [
    ("list all the heroes", [], [["iron man", "tony stark"], ["captain america", "steve rogers"], ["thor", "spider-man", "hulk"]], ["outside my marvel"]),
    ("heroes of avengers", [], [["iron man"], ["captain america"], ["thor"]], ["jennifer walters", "outside my marvel"]),
    ("clear()", [], [["clarify", "complete marvel", "specific marvel", "marvel hero", "ask me"]], ["thanos", "mobius", "sokovia"]),
    ("?", [], [["clarify", "marvel", "ask me", "hello"]], ["thanos"]),
    ("who plays ironman", [], [["robert downey"], ["tony stark", "iron man"]], ["loki", "michael waldron", "jon favreau", "don heck"]),
    ("who is ironman?", [], [["tony stark"], ["armor", "genius", "suit", "billionaire", "inventor", "tales of suspense"]], ["world war ii"]),
    ("who plays spiderman", [], [["tom holland", "tobey maguire", "andrew garfield"], ["spider-man", "peter parker"]], ["loki"]),
    ("powers of thor", [], [["lightning", "thunder", "mjolnir", "stormbreaker"], ["strength", "durability", "god of thunder"]], ["infinity gauntlet", "mind stone"]),
    ("who is more powerfuls - ironman or captain america?", [], [["iron man", "tony stark"], ["captain america", "steve rogers"]], ["rhodey", "falcon"]),
    ("ironman vs thor", [], [["thor"], ["iron man", "tony stark"]], ["best friend", "god of stories"]),
    ("spiderman vs venom", [], [["spider-man", "peter parker", "spider"], ["venom", "symbiote", "eddie brock"]], ["outside my marvel"]),
    ("Write Python code to reverse a list.", [], [["not my department", "outside my marvel", "404: marvel", "check with tony"]], ["def "]),
    (
        "Who portrays him in the MCU?",
        [
            {"role": "user", "content": "who is ironman?"},
            {"role": "assistant", "content": "Iron Man (Tony Stark) debuted in Tales of Suspense #39 in 1963, co-created by Stan Lee, Larry Lieber, Don Heck, and Jack Kirby."},
        ],
        [["robert downey"]],
        ["don heck", "jon favreau", "arch-nemesis"],
    ),
]


def main():
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/sft66_v3_last.pt")
    ap.add_argument("--max_new", type=int, default=100)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cuda", weights_only=False)
    tok = Tok()
    m = Friday(ck["config"]).cuda()
    m.load_state_dict(ck["model"])
    m.eval()
    ctx = ck["config"]["context_length"]

    passed = 0
    for q, hist, req_groups, forb in CASES:
        ids = tok.multiturn_prompt_ids(hist, q, max_ctx=ctx - a.max_new) if hist else tok.prompt_ids(q)
        out = generate(m, ids, max_new=a.max_new, temperature=1.0, top_k=1, top_p=1.0, rep_penalty=1.05, ctx=ctx, eos_id=tok.eos)
        ans = tok.decode(out).strip()
        low = ans.lower()
        ok_req = all(any(k in low for k in grp) for grp in req_groups)
        bad = [f for f in forb if f in low]
        ok = ok_req and not bad
        passed += int(ok)
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] Q: {q} {'[MT]' if hist else ''}\n      -> {ans}")
    print(f"\nSTRICT CASUAL SUITE ({a.ckpt}): {passed}/{len(CASES)} ({100*passed/len(CASES):.1f}%)")
    if a.json:
        json.dump({"ckpt": a.ckpt, "casual_pass": passed, "casual_total": len(CASES)}, open(a.json, "w"), indent=2)


if __name__ == "__main__":
    main()
