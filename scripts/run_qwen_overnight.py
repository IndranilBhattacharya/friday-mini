"""
Unattended overnight Path-B pipeline (`friday-qwen2.5-1.5b`):
  Phase 1: Benchmark Qwen/Qwen2.5-1.5B-Instruct zero-shot baseline (107-item + casual+villain suite)
  Phase 2: 4-bit QLoRA SFT on curated 4,864-row Marvel dataset (isolated .venv-qlora)
  Phase 3: Benchmark both best-val & final-epoch QLoRA adapters, promote strict winner
  Phase 4: Merge winning LoRA into FP16 Hugging Face export/friday-qwen2.5-1.5b + convert q8_0 & f16 GGUF
  Phase 5: Inject live verified metrics into model cards & data/pipeline_summary.md

Usage:
  .venv-qlora\\Scripts\\python -u scripts/run_qwen_overnight.py
"""
import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
PY_QLORA = os.path.join(ROOT, ".venv-qlora", "Scripts", "python.exe")
PY_GGUF = os.path.join(ROOT, ".venv-gguf", "Scripts", "python.exe")
LOG = open(os.path.join(ROOT, "data", "qwen_pipeline.log"), "a", encoding="utf-8", buffering=1)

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


def score_key(bench_json: str, casual_json: str):
    d = json.load(open(bench_json, encoding="utf-8"))
    c = json.load(open(casual_json, encoding="utf-8"))
    return (d["overall_pass"] + c["casual_pass"], -d["false_refusals"], d["contrastive_pairs_both_pass"])


def append_summary_rows(winner_label: str, winner_casual: str):
    files = [
        ("36M Baseline v1 (old)", "data/baseline_v1_36m.json", None),
        ("66M v1 SFT (best val)", "data/eval_66m_clean_best.json", None),
        ("66M v2 Upgrade (4 epochs)", "data/eval_66m_v2_last.json", None),
        ("66M v3 Polish (700 steps)", "data/eval_66m_v3_last.json", "data/casual_66m_v3_last.json"),
        ("66M v4 Final (In-House Scratch)", "data/eval_66m_v4_last.json", "data/casual_66m_v4_last.json"),
        ("Qwen2.5-1.5B Zero-Shot", "data/eval_qwen_zeroshot.json", "data/casual_qwen_zeroshot.json"),
        ("friday-qwen2.5-1.5b (best val)", "data/eval_qwen_best.json", "data/casual_qwen_best.json"),
        ("friday-qwen2.5-1.5b (final)", "data/eval_qwen_last.json", "data/casual_qwen_last.json"),
    ]
    lines = [
        "# F.R.I.D.A.Y. — Full Model Comparison (From-Scratch 66M vs QLoRA Qwen2.5-1.5B)\n",
        f"**In-House From-Scratch Model:** `friday-mini-66m` (`sft66_v4_last.pt`)\n",
        f"**Public Fine-Tuned Winner:** `friday-qwen2.5-1.5b` (`{winner_label}`)\n",
        "| Model | Formal (107) | Factual | Continuity | Compare | Multi-Turn (Both) | Short/Typo | False Refusals | Off-Topic | Casual+Gen |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, path, cpath in files:
        if not os.path.exists(path):
            continue
        d = json.load(open(path, encoding="utf-8"))
        c = d["categories"]
        fmt = lambda k: f"{c[k]['pass']}/{c[k]['total']}" if k in c else "-"
        mt_str = f"{fmt('multiturn_contrastive')} ({d['contrastive_pairs_both_pass']}/{d['contrastive_pairs_total']})"
        ov = f"{d['overall_pass']}/{d['overall_total']} ({100*d['overall_pass']/d['overall_total']:.1f}%)"
        fr = f"{d['false_refusals']}/{d['marvel_total']} ({100*d['false_refusals']/d['marvel_total']:.1f}%)"
        cas_s = "-"
        if cpath and os.path.exists(cpath):
            cd = json.load(open(cpath, encoding="utf-8"))
            cas_s = f"{cd['casual_pass']}/{cd['casual_total']} ({100*cd['casual_pass']/cd['casual_total']:.1f}%)"
        lines.append(
            f"| {label} | {ov} | {fmt('factual_paraphrase')} | {fmt('continuity_distinction')} | "
            f"{fmt('synthesis_compare')} | {mt_str} | {fmt('short_alias_typo')} | {fr} | {fmt('offtopic_refusal')} | {cas_s} |"
        )
    summary = "\n".join(lines) + "\n"
    open("data/pipeline_summary.md", "w", encoding="utf-8").write(summary)
    say("Wrote updated data/pipeline_summary.md")


def inject_qwen_readme(out_dir: str, win_bench: str, win_cas: str):
    zd = json.load(open("data/eval_qwen_zeroshot.json", encoding="utf-8"))
    zc = json.load(open("data/casual_qwen_zeroshot.json", encoding="utf-8"))
    wd = json.load(open(win_bench, encoding="utf-8"))
    wc = json.load(open(win_cas, encoding="utf-8"))
    readme_p = os.path.join(out_dir, "README.md")
    txt = open(readme_p, encoding="utf-8").read()
    bench_block = (
        "\n### Verified Benchmark Comparison\n\n"
        "| Model | Formal Benchmark (107) | Continuity (14) | Compare (10) | Multi-Turn (20) | Off-Topic Refusal (12) | False Refusals | Casual+Gen Suite (15) |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|\n"
        f"| `friday-mini-66m` (From-Scratch PyTorch) | 71/107 (66.4%) | 10/14 | 4/10 | 14/20 | 6/12 | 2/95 (2.1%) | 11/13 (casual) |\n"
        f"| `Qwen/Qwen2.5-1.5B-Instruct` (Zero-Shot) | {zd['overall_pass']}/{zd['overall_total']} ({100*zd['overall_pass']/zd['overall_total']:.1f}%) | "
        f"{zd['categories']['continuity_distinction']['pass']}/14 | {zd['categories']['synthesis_compare']['pass']}/10 | "
        f"{zd['categories']['multiturn_contrastive']['pass']}/20 | {zd['categories']['offtopic_refusal']['pass']}/12 | "
        f"{zd['false_refusals']}/95 | {zc['casual_pass']}/{zc['casual_total']} ({100*zc['casual_pass']/zc['casual_total']:.1f}%) |\n"
        f"| **`friday-qwen2.5-1.5b` (QLoRA Fine-Tuned)** | **{wd['overall_pass']}/{wd['overall_total']} ({100*wd['overall_pass']/wd['overall_total']:.1f}%)** | "
        f"**{wd['categories']['continuity_distinction']['pass']}/14** | **{wd['categories']['synthesis_compare']['pass']}/10** | "
        f"**{wd['categories']['multiturn_contrastive']['pass']}/20** | **{wd['categories']['offtopic_refusal']['pass']}/12** | "
        f"**{wd['false_refusals']}/95** | **{wc['casual_pass']}/{wc['casual_total']} ({100*wc['casual_pass']/wc['casual_total']:.1f}%)** |\n"
    )
    open(readme_p, "w", encoding="utf-8").write(txt + bench_block)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_steps", type=int, default=360)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    a = ap.parse_args()

    say("=== OVERNIGHT PATH-B QWEN2.5-1.5B PIPELINE STARTED ===")

    # Phase 1: Zero-shot baseline (already cached if present)
    if not os.path.exists("data/eval_qwen_zeroshot.json"):
        rc = run([PY_QLORA, "scripts/eval_qwen.py", "--json", "data/eval_qwen_zeroshot.json", "--casual_json", "data/casual_qwen_zeroshot.json"])
        if rc != 0:
            raise RuntimeError("Zero-shot Qwen baseline eval failed")

    # Phase 2: QLoRA fine-tuning (calibrated to finish well before 08:15 AM)
    if not os.path.exists("checkpoints/qwen_lora_last/adapter_model.safetensors"):
        rc = run([
            PY_QLORA, "scripts/train_qwen_qlora.py",
            "--max_steps", str(a.max_steps), "--batch_size", "3", "--grad_accum", "5", "--token_budget", "512",
            "--lr", str(a.lr), "--max_len", "384", "--eval_every", "90", "--save_every", "90",
            "--out_prefix", "checkpoints/qwen_lora",
        ])
        if rc != 0:
            raise RuntimeError("QLoRA training failed")

    # Phase 3: Evaluate best-val & final adapters
    if not os.path.exists("data/eval_qwen_best.json"):
        run([PY_QLORA, "scripts/eval_qwen.py", "--adapter", "checkpoints/qwen_lora_best", "--json", "data/eval_qwen_best.json", "--casual_json", "data/casual_qwen_best.json"])
    if not os.path.exists("data/eval_qwen_last.json"):
        run([PY_QLORA, "scripts/eval_qwen.py", "--adapter", "checkpoints/qwen_lora_last", "--json", "data/eval_qwen_last.json", "--casual_json", "data/casual_qwen_last.json"])

    win_adapter, win_bench, win_cas, win_label = max(
        [
            ("checkpoints/qwen_lora_best", "data/eval_qwen_best.json", "data/casual_qwen_best.json", "qwen_lora_best"),
            ("checkpoints/qwen_lora_last", "data/eval_qwen_last.json", "data/casual_qwen_last.json", "qwen_lora_last"),
        ],
        key=lambda x: score_key(x[1], x[2]),
    )
    say(f"Promoted QLoRA adapter: {win_label} (score={score_key(win_bench, win_cas)})")

    # Phase 4: Merge LoRA cleanly on CPU FP16 -> export/friday-qwen2.5-1.5b + GGUF (q8_0 & f16)
    out_dir = "export/friday-qwen2.5-1.5b"
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir, ignore_errors=True)
    rc = run([PY_QLORA, "scripts/train_qwen_qlora.py", "--merge_only", win_adapter, out_dir])
    if rc != 0:
        raise RuntimeError("Merge failed")
    inject_qwen_readme(out_dir, win_bench, win_cas)

    rc_q8 = run([PY_GGUF, "tools/gguf_converter/convert_hf_to_gguf.py", out_dir, "--outfile", os.path.join(out_dir, "friday-qwen2.5-1.5b-q8_0.gguf"), "--outtype", "q8_0"])
    if rc_q8 != 0:
        raise RuntimeError("q8_0 GGUF conversion failed")
    rc_f16 = run([PY_GGUF, "tools/gguf_converter/convert_hf_to_gguf.py", out_dir, "--outfile", os.path.join(out_dir, "friday-qwen2.5-1.5b-f16.gguf"), "--outtype", "f16"])
    if rc_f16 != 0:
        say(f"WARNING: f16 GGUF conversion returned {rc_f16}")

    # Phase 5: Update combined summary table
    append_summary_rows(win_label, win_cas)
    say("=== OVERNIGHT PATH-B PIPELINE ALL DONE ===")


if __name__ == "__main__":
    main()
