"""
Option 1 + Option 2 Upgrade Orchestrator (~26 min SFT + ~7 min dual eval + GGUF export):
  - Starts from clean pre-overfit checkpoints/sft66_v2_best.pt (val 2.7731)
  - Trains sft66_v4 for 900 steps (lr=1.0e-4) with casual spelling, X-vs-Y, comic->actor MT pivot, and clarification data
  - Evaluates sft66_v4_best & sft66_v4_last on frozen 107-item benchmark + casual chat suite
  - Compares against sft66_v3_winner_72.pt, promotes overall winner, exports fixed Modelfile + GGUF
"""
import ctypes
import json
import os
import shutil
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
PY_GGUF = os.path.join(ROOT, ".venv-gguf", "Scripts", "python.exe")
LOG = open(os.path.join(ROOT, "data", "autonomous_pipeline.log"), "a", encoding="utf-8", buffering=1)

try:
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
except Exception:
    pass


def say(msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")


def run(cmd: list[str]) -> int:
    say("RUN: " + " ".join(cmd))
    rc = subprocess.run(cmd, stdout=LOG, stderr=subprocess.STDOUT).returncode
    say(f"EXIT {rc}: {cmd[1] if len(cmd) > 1 else cmd[0]}")
    return rc


def score_key(json_path: str, casual_json: str):
    d = json.load(open(json_path, encoding="utf-8"))
    c = json.load(open(casual_json, encoding="utf-8"))
    return (d["overall_pass"] + c["casual_pass"], -d["false_refusals"], d["contrastive_pairs_both_pass"])


def export_winner(ckpt: str, out_dir: str):
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir, ignore_errors=True)
    rc = run([PY, "-m", "src.export.to_hf", "--ckpt", ckpt, "--out", out_dir])
    if rc != 0:
        raise RuntimeError(f"HF export failed for {ckpt}")
    name = os.path.basename(out_dir.rstrip("/\\"))
    gguf_out = os.path.join(out_dir, f"{name}-f16.gguf")
    if os.path.exists(PY_GGUF):
        rc = run([PY_GGUF, "tools/gguf_converter/convert_hf_to_gguf.py", out_dir, "--outfile", gguf_out, "--outtype", "f16"])
        if rc != 0:
            raise RuntimeError(f"GGUF export failed for {out_dir}")


def write_summary(winner_label: str):
    files = [
        ("36M Baseline v1 (old)", "data/baseline_v1_36m.json"),
        ("36M Baseline v2 (old)", "data/baseline_v2_36m.json"),
        ("36M Clean SFT (best val)", "data/eval_36m_clean.json"),
        ("36M Clean SFT (step 3250)", "data/eval_36m_clean_last.json"),
        ("66M v1 SFT (best val)", "data/eval_66m_clean_best.json"),
        ("66M v1 SFT (3 epochs)", "data/eval_66m_clean_last.json"),
        ("66M v2 Upgrade (best val)", "data/eval_66m_v2_best.json"),
        ("66M v2 Upgrade (4 epochs)", "data/eval_66m_v2_last.json"),
        ("66M v3 Polish (best val)", "data/eval_66m_v3_best.json"),
        ("66M v3 Polish (700 steps)", "data/eval_66m_v3_last.json"),
        ("66M v4 Casual+MT (best val)", "data/eval_66m_v4_best.json"),
        ("66M v4 Casual+MT (900 steps)", "data/eval_66m_v4_last.json"),
    ]
    lines = ["# F.R.I.D.A.Y. Mini — Autonomous Experiment Comparison\n"]
    lines.append(f"**Promoted Winner:** `{winner_label}`\n")
    lines.append("| Model | Overall | Factual | Continuity | Compare | Multi-Turn (Both) | Short/Typo | False Refusals | Off-Topic |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, path in files:
        if not os.path.exists(path):
            continue
        d = json.load(open(path, encoding="utf-8"))
        c = d["categories"]
        fmt = lambda k: f"{c[k]['pass']}/{c[k]['total']}" if k in c else "-"
        mt_str = f"{fmt('multiturn_contrastive')} ({d['contrastive_pairs_both_pass']}/{d['contrastive_pairs_total']})"
        ov = f"{d['overall_pass']}/{d['overall_total']} ({100*d['overall_pass']/d['overall_total']:.1f}%)"
        fr = f"{d['false_refusals']}/{d['marvel_total']} ({100*d['false_refusals']/d['marvel_total']:.1f}%)"
        lines.append(
            f"| {label} | {ov} | {fmt('factual_paraphrase')} | {fmt('continuity_distinction')} | "
            f"{fmt('synthesis_compare')} | {mt_str} | {fmt('short_alias_typo')} | {fr} | {fmt('offtopic_refusal')} |"
        )
    summary = "\n".join(lines) + "\n"
    open("data/pipeline_summary.md", "w", encoding="utf-8").write(summary)
    say("Wrote data/pipeline_summary.md:\n" + summary)


def main():
    say("=== V4 OPTION 1+2 ROBUSTNESS PASS STARTED ===")
    rc = run([
        PY, "-m", "src.training.train",
        "--stage", "sft", "--config", "configs/model_config.yaml",
        "--init", "checkpoints/sft66_v2_best.pt",
        "--out_prefix", "sft66_v4",
        "--context_length", "1024", "--batch_size", "1", "--grad_accum", "12",
        "--lr", "0.00010", "--max_steps", "900", "--eval_every", "225", "--save_every", "225", "--patience", "0",
    ])
    if rc != 0:
        raise RuntimeError(f"sft66_v4 failed with code {rc}")

    run([PY, "scripts/eval_benchmark.py", "--ckpt", "checkpoints/sft66_v4_best.pt", "--json", "data/eval_66m_v4_best.json"])
    run([PY, "scripts/eval_benchmark.py", "--ckpt", "checkpoints/sft66_v4_last.pt", "--json", "data/eval_66m_v4_last.json"])
    if not os.path.exists("data/casual_66m_v3_last.json"):
        run([PY, "scripts/eval_casual_chat.py", "--ckpt", "checkpoints/sft66_v3_winner_72.pt", "--json", "data/casual_66m_v3_last.json"])
    run([PY, "scripts/eval_casual_chat.py", "--ckpt", "checkpoints/sft66_v4_best.pt", "--json", "data/casual_66m_v4_best.json"])
    run([PY, "scripts/eval_casual_chat.py", "--ckpt", "checkpoints/sft66_v4_last.pt", "--json", "data/casual_66m_v4_last.json"])

    candidates = [
        ("checkpoints/sft66_v3_winner_72.pt", "data/eval_66m_v3_last.json", "data/casual_66m_v3_last.json", "sft66_v3_last.pt"),
        ("checkpoints/sft66_v4_best.pt", "data/eval_66m_v4_best.json", "data/casual_66m_v4_best.json", "sft66_v4_best.pt"),
        ("checkpoints/sft66_v4_last.pt", "data/eval_66m_v4_last.json", "data/casual_66m_v4_last.json", "sft66_v4_last.pt"),
    ]
    win_ckpt, win_json, win_cas, win_label = max(candidates, key=lambda item: score_key(item[1], item[2]))
    say(f"FINAL WINNER: {win_label} (ckpt={win_ckpt}, combined_score={score_key(win_json, win_cas)})")

    if win_ckpt != "checkpoints/sft66_v3_winner_72.pt":
        run([PY, "scripts/eval_memory.py", "--ckpt", win_ckpt, "--n", "150"])
    export_winner(win_ckpt, "export/friday-mini-66m")
    write_summary(win_label)
    say("=== V4 OPTION 1+2 ALL DONE ===")


if __name__ == "__main__":
    main()
