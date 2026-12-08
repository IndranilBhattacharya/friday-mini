"""
Resumable, unattended Option-A Upgrade Pipeline (Windows-awake safe):
  Phase 1: Verify v1 36M & 66M baselines exist in summary table
  Phase 2: Resume 66M Pretraining on core-weighted corpus (2x512, grad_accum=32, 1950->4050 steps ~6.6h)
  Phase 3: 66M Clean Core + Relational + Multi-Turn SFT (sft66_v2, ctx 1024, lr 1.5e-4, 4 epochs ~1.0h)
  Phase 4: Evaluate BOTH sft66_v2_best & sft66_v2_last, promote overall winner, run eval_memory, export HF & GGUF
  Phase 5: Update comparison summary in data/pipeline_summary.md

Usage:
  .venv\\Scripts\\python scripts/run_autonomous_pipeline.py
"""
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
PY_GGUF = os.path.join(ROOT, ".venv-gguf", "Scripts", "python.exe")
LOG_PATH = os.path.join(ROOT, "data", "autonomous_pipeline.log")
LOG = open(LOG_PATH, "a", encoding="utf-8", buffering=1)

# Keep Windows awake (ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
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


def run_train_resumable(args: list[str], prefix: str, retries: int = 5):
    best_pt = f"checkpoints/{prefix}_best.pt"
    last_pt = f"checkpoints/{prefix}_last.pt"
    done_flag = f"data/.done_{prefix}"
    if os.path.exists(done_flag) and (os.path.exists(best_pt) or os.path.exists(last_pt)):
        say(f"SKIP {prefix} (already completed)")
        return
    for attempt in range(1, retries + 1):
        resume = ["--resume"] if os.path.exists(last_pt) else []
        rc = run([PY, "-m", "src.training.train", *args, "--out_prefix", prefix, *resume])
        if rc == 0 and (os.path.exists(best_pt) or os.path.exists(last_pt)):
            open(done_flag, "w").write("ok\n")
            return
        say(f"Retry {attempt}/{retries} for {prefix} after 30s...")
        time.sleep(30)
    raise RuntimeError(f"Training {prefix} failed after {retries} attempts")


def export_and_gguf(ckpt: str, out_dir: str, force: bool = False):
    name = os.path.basename(out_dir.rstrip("/\\"))
    gguf_out = os.path.join(out_dir, f"{name}-f16.gguf")
    if force and os.path.exists(out_dir):
        shutil.rmtree(out_dir, ignore_errors=True)
    if not os.path.exists(os.path.join(out_dir, "model.safetensors")):
        rc = run([PY, "-m", "src.export.to_hf", "--ckpt", ckpt, "--out", out_dir])
        if rc != 0:
            raise RuntimeError(f"HF export failed for {ckpt}")
    if os.path.exists(PY_GGUF) and not os.path.exists(gguf_out):
        rc = run([PY_GGUF, "tools/gguf_converter/convert_hf_to_gguf.py", out_dir, "--outfile", gguf_out, "--outtype", "f16"])
        if rc != 0:
            say(f"WARNING: GGUF conversion returned {rc} for {out_dir}")


def pick_pretrain_init() -> str:
    """Use pretrain66_best if core-weighted pretraining improved val beyond ep3, else pretrain66_last."""
    import torch
    best_p, last_p = "checkpoints/pretrain66_best.pt", "checkpoints/pretrain66_last.pt"
    b = torch.load(best_p, map_location="cpu", weights_only=False)
    l = torch.load(last_p, map_location="cpu", weights_only=False)
    say(f"Pretrain check: best step={b.get('step')} val={b.get('best', 99):.4f} | last step={l.get('step')} best_seen={l.get('best', 99):.4f}")
    if b.get("step", 0) > 1950:
        return best_p
    return last_p


def score_key(json_path: str):
    d = json.load(open(json_path, encoding="utf-8"))
    return (d["overall_pass"], -d["false_refusals"], d["contrastive_pairs_both_pass"])


def write_summary(winner_label: str = ""):
    files = [
        ("36M Baseline v1 (old)", "data/baseline_v1_36m.json"),
        ("36M Baseline v2 (old)", "data/baseline_v2_36m.json"),
        ("36M Clean SFT (best val)", "data/eval_36m_clean.json"),
        ("36M Clean SFT (step 3250)", "data/eval_36m_clean_last.json"),
        ("66M v1 SFT (best val)", "data/eval_66m_clean_best.json"),
        ("66M v1 SFT (3 epochs)", "data/eval_66m_clean_last.json"),
        ("66M v2 Upgrade (best val)", "data/eval_66m_v2_best.json"),
        ("66M v2 Upgrade (4 epochs)", "data/eval_66m_v2_last.json"),
    ]
    lines = ["# F.R.I.D.A.Y. Mini — Autonomous Experiment Comparison\n"]
    if winner_label:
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
    say("=== AUTONOMOUS OPTION-A UPGRADE PIPELINE STARTED ===")
    write_summary()

    # Phase 2: Resume 66M Pretraining on core-weighted pretrain_train.bin (step 1950 -> 4050, ~6.6h)
    run_train_resumable([
        "--stage", "pretrain", "--config", "configs/model_config.yaml",
        "--batch_size", "2", "--grad_accum", "32", "--context_length", "512",
        "--max_steps", "4050", "--eval_every", "200", "--save_every", "200", "--patience", "0",
    ], "pretrain66")

    # Phase 3: 66M Upgraded Clean Core + Relational + Multi-Turn SFT
    pretrain_init = pick_pretrain_init()
    say(f"Selected SFT init checkpoint: {pretrain_init}")
    run_train_resumable([
        "--stage", "sft", "--config", "configs/model_config.yaml",
        "--init", pretrain_init,
        "--context_length", "1024", "--batch_size", "1", "--grad_accum", "12",
        "--lr", "0.00015", "--epochs", "4", "--eval_every", "150", "--save_every", "150", "--patience", "0",
    ], "sft66_v2")

    # Phase 4: Evaluate BOTH best-val and final-epoch 66M v2 SFT checkpoints, promote winner
    if not os.path.exists("data/eval_66m_v2_best.json"):
        run([PY, "scripts/eval_benchmark.py", "--ckpt", "checkpoints/sft66_v2_best.pt", "--json", "data/eval_66m_v2_best.json"])
    if not os.path.exists("data/eval_66m_v2_last.json"):
        run([PY, "scripts/eval_benchmark.py", "--ckpt", "checkpoints/sft66_v2_last.pt", "--json", "data/eval_66m_v2_last.json"])

    win_ckpt, win_json, win_label = max(
        [
            ("checkpoints/sft66_v2_best.pt", "data/eval_66m_v2_best.json", "sft66_v2_best.pt"),
            ("checkpoints/sft66_v2_last.pt", "data/eval_66m_v2_last.json", "sft66_v2_last.pt"),
        ],
        key=lambda item: score_key(item[1]),
    )
    say(f"Promoted 66M v2 checkpoint: {win_label} (score={score_key(win_json)})")

    if not os.path.exists("data/.done_mem_66m_v2"):
        rc = run([PY, "scripts/eval_memory.py", "--ckpt", win_ckpt, "--n", "150"])
        if rc == 0:
            open("data/.done_mem_66m_v2", "w").write("ok\n")

    export_and_gguf(win_ckpt, "export/friday-mini-66m", force=True)

    # Phase 5: Final comparison report
    write_summary(win_label)
    say("=== ALL DONE ===")


if __name__ == "__main__":
    main()
