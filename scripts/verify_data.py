"""
Gate before training: verifies pretraining + SFT manifests, leakage-free splits, and token balance.
Exit code 0 = ready, 1 = not ready.   python scripts/verify_data.py [--min_tokens 18e6] [--min_pairs 20000]
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.tokenization.tokenizer import Tok

ap = argparse.ArgumentParser()
ap.add_argument("--min_tokens", type=float, default=18e6)
ap.add_argument("--min_pairs", type=int, default=20000)
a = ap.parse_args()

tok = Tok()
pt = json.load(open("data/pretrain_manifest.json", encoding="utf-8"))
sf = json.load(open("data/sft_manifest.json", encoding="utf-8"))

problems = []
if pt.get("tok_sha256") != tok.sha256 or sf.get("tok_sha256") != tok.sha256:
    problems.append("tokenizer SHA256 mismatch in manifest")
if pt["train_tokens"] < a.min_tokens:
    problems.append(f"pretrain train_tokens too small: {pt['train_tokens']/1e6:.1f}M < {a.min_tokens/1e6:.0f}M")
if sf["train_rows"] < a.min_pairs:
    problems.append(f"too few SFT train rows: {sf['train_rows']} < {a.min_pairs}")
if sf["offtopic_pct"] > 1.5:
    problems.append(f"refusal attractor risk: {sf['offtopic_pct']}% > 1.5%")
if sf["train_turn2_plus_pct"] < 2.0:
    problems.append(f"turn 2+ supervised share too low: {sf['train_turn2_plus_pct']}% < 2.0%")
if any(v != 0 for v in sf["leakage_checks"].values()):
    problems.append(f"leakage check failed: {sf['leakage_checks']}")

print(f"VERIFY pretrain: train={pt['train_tokens']/1e6:.2f}M toks ({pt['split_docs']['train']} docs), val={pt['val_tokens']/1e6:.2f}M toks ({pt['split_docs']['val']} docs)")
print(f"VERIFY sft: train={sf['train_rows']} (MT={sf['train_multi_turn_rows']}, turn2+={sf['train_turn2_plus_pct']}%, offtopic={sf['offtopic_pct']}%), val={sf['val_rows']} (MT={sf['val_multi_turn_rows']})")
print("VERIFY " + ("OK: Corpora clean, stratified, and leak-free!" if not problems else "NOT READY: " + "; ".join(problems)))
sys.exit(1 if problems else 0)
