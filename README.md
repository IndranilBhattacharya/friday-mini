<div align="center">
  <a href="#quick-start"><img src=".github/assets/friday-mini-banner.png" alt="FRIDAY MINI" width="100%"></a>

  <p><strong>A Marvel-themed small language model built from scratch in pure PyTorch — alongside a public 4-bit QLoRA Qwen2.5-1.5B companion model.</strong></p>

  <p>
    <a href="requirements.txt"><img src="https://img.shields.io/badge/Python-PyTorch-B01830?style=flat-square" alt="Python and PyTorch"></a>
    <a href="configs/model_config.yaml"><img src="https://img.shields.io/badge/From%20Scratch-66.1M-B01830?style=flat-square" alt="66.1 million parameters"></a>
    <a href="https://huggingface.co/indranildev/friday-mini-66m"><img src="https://img.shields.io/badge/HF-friday--mini--66m-B01830?style=flat-square" alt="Hugging Face 66M"></a>
    <a href="https://huggingface.co/indranildev/friday-qwen2.5-1.5b"><img src="https://img.shields.io/badge/HF-friday--qwen2.5--1.5b-B01830?style=flat-square" alt="Hugging Face Qwen 1.5B"></a>
  </p>

  <p>
    <a href="#quick-start"><strong>Quick start</strong></a> &nbsp;·&nbsp;
    <a href="#model"><strong>Model</strong></a> &nbsp;·&nbsp;
    <a href="#qwen25-15b-companion-qlora"><strong>Qwen2.5-1.5B QLoRA</strong></a> &nbsp;·&nbsp;
    <a href="#evaluation--gguf-export"><strong>Evaluation &amp; GGUF</strong></a> &nbsp;·&nbsp;
    <a href="notebooks/friday_walkthrough.ipynb"><strong>Notebook</strong></a>
  </p>
</div>

---

Friday Mini implements the complete LLM pipeline from raw corpus assembly to terminal chat and Ollama GGUF deployment. The core model implements causal self-attention, RoPE, RMSNorm, SwiGLU, cross-entropy, decoupled AdamW, and sampling directly in pure PyTorch (`src/`) so every tensor operation can be traced and tested against PyTorch references.

## Pre-Built Models on Hugging Face

- **In-house from-scratch model**: [`indranildev/friday-mini-66m`](https://huggingface.co/indranildev/friday-mini-66m) (`66.08M` pure-PyTorch Llama trained from random initialization)
- **Public companion assistant**: [`indranildev/friday-qwen2.5-1.5b`](https://huggingface.co/indranildev/friday-qwen2.5-1.5b) (`Qwen/Qwen2.5-1.5B-Instruct` adapted via 4-bit QLoRA on the curated Marvel dataset)

## Quick start

### 1. Set up and test

Run these PowerShell commands from the repository root. Training and terminal chat require an NVIDIA GPU and a CUDA-enabled PyTorch build. Use the [PyTorch install selector](https://pytorch.org/get-started/locally/) to choose the CUDA wheel index.

```powershell
py -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cu124
& $py -m pip install -r requirements.txt pytest
& $py -m pytest tests -q
```

### 2. Prepare data and train from scratch (`66M`)

```powershell
& $py scripts\fetch_wiki.py
& $py scripts\fetch_fandom.py
& $py scripts\gen_data.py --kind prose --workers 4
& $py scripts\gen_data.py --kind qa --workers 4
& $py scripts\gen_curated_sft.py --workers 6
& $py scripts\build_benchmark.py
& $py scripts\build_corpus.py
& $py scripts\build_core_pretrain.py
& $py scripts\verify_data.py
& $py -m src.training.train --stage pretrain
& $py -m src.training.train --stage sft --init checkpoints/pretrain_best.pt
```

### 3. Chat in terminal

```powershell
& $py scripts\chat.py --ckpt checkpoints\sft_best.pt
```

## Model

| Setting | Default |
| :--- | ---: |
| Architecture | Llama-style decoder-only transformer |
| Parameters | 66.08M |
| Transformer blocks | 12 |
| Attention heads | 10 |
| Hidden width | 640 |
| Feed-forward width | 1,792 (SwiGLU) |
| Context window | 1,024 tokens |
| SentencePiece BPE vocabulary | 8,000 tokens |

Input embeddings are weight-tied to the output head. Pretraining uses next-token prediction over deduplicated, stratified prose (`clean_pretrain.py` + `build_core_pretrain.py`), followed by supervised fine-tuning with assistant-only (`-100`) loss masking (`configs/model_config.yaml`).

## Qwen2.5-1.5B Companion (QLoRA)

To compare a from-scratch 66M model against adapting a pretrained foundation model on the same curated corpus (`4 GB` VRAM compatible via supervised-only `lm_head` slicing):

```powershell
# Use an isolated environment for bitsandbytes / peft / accelerate
.\.venv\Scripts\python scripts\build_qwen_sft.py
.\.venv-qlora\Scripts\python scripts\train_qwen_qlora.py --epochs 2
.\.venv-qlora\Scripts\python scripts\train_qwen_qlora.py --merge_only checkpoints\qwen_lora_best export\friday-qwen2.5-1.5b
.\.venv-qlora\Scripts\python scripts\eval_qwen.py --merged export\friday-qwen2.5-1.5b
```

## Evaluation & GGUF Export

```powershell
# Behavioral 107-item benchmark, casual robustness check, and memorization audit
.\.venv\Scripts\python scripts\eval_benchmark.py --ckpt checkpoints\sft_best.pt
.\.venv\Scripts\python scripts\eval_casual_chat.py --ckpt checkpoints\sft_best.pt
.\.venv\Scripts\python scripts\eval_memory.py --ckpt checkpoints\sft_best.pt

# Export Hugging Face Llama weights + Ollama Modelfile and convert to GGUF
.\.venv\Scripts\python -m src.export.to_hf --ckpt checkpoints\sft_best.pt --out export\friday-mini-66m
powershell -File scripts\make_gguf.ps1
```

## Read the code

Start with the [walkthrough notebook](notebooks/friday_walkthrough.ipynb) and follow the same path a batch takes through the project.

| Area | Where to look |
| :--- | :--- |
| Tokenization | [Toy BPE](src/tokenization/bpe_toy.py), [wrapper](src/tokenization/tokenizer.py), and [SentencePiece training](src/tokenization/train_tokenizer.py) |
| Transformer building blocks | [Math primitives](src/core/functional.py), [layers](src/core/layers.py), and [causal attention](src/core/attention.py) |
| Model assembly | [Friday decoder](src/models/friday.py) |
| Training | [Optimizer and schedule](src/training/optim.py) and [training loop](src/training/train.py) |
| Inference & export | [Sampling](src/inference/generate.py), [HF exporter](src/export/to_hf.py), and [terminal chat](scripts/chat.py) |

*Friday Mini is an independent educational project inspired by Marvel.*
