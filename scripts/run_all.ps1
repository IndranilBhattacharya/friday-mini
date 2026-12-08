# One command for the whole pipeline. Each step is resumable/skip-safe.
# Usage (from repo root):  powershell -File scripts\run_all.ps1
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python"

# 1) DATA (resumable; already-made files are skipped).
& $py scripts\fetch_wiki.py
& $py scripts\gen_data.py --kind prose --workers 4
& $py scripts\gen_data.py --kind qa --workers 4
& $py scripts\gen_curated_sft.py --workers 6
& $py scripts\build_benchmark.py
& $py scripts\build_corpus.py
& $py scripts\verify_data.py

# 2) TESTS (keeps tokenizer pinned unless explicitly retrained)
& $py -m pytest tests -q

# 3) TRAIN  (add --resume to either line if interrupted)
& $py -m src.training.train --stage pretrain --patience 6
& $py -m src.training.train --stage sft --init checkpoints\pretrain_best.pt --patience 6

# 4) BENCHMARK + EXPORT
& $py scripts\eval_benchmark.py --ckpt checkpoints\sft_best.pt
& $py -m src.export.to_hf --ckpt checkpoints\sft_best.pt --out export\friday-mini-66m
Write-Host "Chat now:  .\.venv\Scripts\python scripts\chat.py"
Write-Host "GGUF/Ollama next:  powershell -File scripts\make_gguf.ps1"
