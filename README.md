<div align="center">
  <a href="#quick-start"><img src=".github/assets/friday-mini-banner.png" alt="FRIDAY MINI" width="100%"></a>

  <p><strong>A Marvel-themed small language model built from scratch in PyTorch.</strong></p>

  <p>
    <a href="requirements.txt"><img src="https://img.shields.io/badge/Python-PyTorch-B01830?style=flat-square" alt="Python and PyTorch"></a>
    <a href="configs/model_config.yaml"><img src="https://img.shields.io/badge/Parameters-66M-B01830?style=flat-square" alt="Approximately 66 million parameters"></a>
    <a href="configs/model_config.yaml"><img src="https://img.shields.io/badge/Context-1%2C024%20tokens-B01830?style=flat-square" alt="1,024-token context window"></a>
  </p>

  <p>
    <a href="#quick-start"><strong>Quick start</strong></a> &nbsp;·&nbsp;
    <a href="#model"><strong>Model</strong></a> &nbsp;·&nbsp;
    <a href="notebooks/friday_walkthrough.ipynb"><strong>Notebook</strong></a>
  </p>
</div>

---

Friday Mini follows the full path from Marvel lore to a terminal chat session. The code implements causal attention, RoPE, RMSNorm, SwiGLU, cross-entropy, AdamW, and sampling so you can trace how a decoder-only transformer learns and generates text.

## Quick start

### 1. Set up and test

Run these PowerShell commands from the repository root. Training and terminal chat require an NVIDIA GPU and a CUDA-enabled PyTorch build. Use the [PyTorch install selector](https://pytorch.org/get-started/locally/) to choose the CUDA wheel index.

```powershell
py -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt pytest
& $py -m pytest tests -q
```

The example uses CUDA 12.8. Replace `cu128` with the wheel index for your system.

### 2. Prepare data and train

The data pipeline fetches Wikipedia articles and uses the `agy` CLI for synthetic Marvel prose and question-answer pairs. Set up and authenticate `agy` before running the generation commands.

```powershell
& $py scripts/fetch_wiki.py
& $py scripts/gen_data.py --kind prose --workers 4
& $py scripts/gen_data.py --kind qa --workers 4
& $py scripts/build_corpus.py
& $py -m src.tokenization.train_tokenizer
& $py -m src.training.train --stage pretrain
& $py -m src.training.train --stage sft --init checkpoints/pretrain_best.pt
```

### 3. Chat with the trained model

```powershell
& $py scripts/chat.py --ckpt checkpoints/sft_best.pt
```

## Model

| Setting | Default |
| :--- | ---: |
| Architecture | Llama-style decoder-only transformer |
| Parameters | 66.1M |
| Transformer blocks | 12 |
| Attention heads | 10 |
| Hidden width | 640 |
| Context window | 1,024 tokens |
| SentencePiece BPE vocabulary | 8,000 tokens |

The model ties its input embeddings to its output weights. Training starts with next-token prediction on prose, then uses supervised fine-tuning with loss masking to train on assistant responses. Model and training settings live in [`configs/model_config.yaml`](configs/model_config.yaml).

## Read the code

Start with the [walkthrough notebook](notebooks/friday_walkthrough.ipynb) and follow the same path a batch takes through the project.

| Area | Where to look |
| :--- | :--- |
| Tokenization | [Toy BPE](src/tokenization/bpe_toy.py) and [SentencePiece training](src/tokenization/train_tokenizer.py) |
| Transformer building blocks | [Math primitives](src/core/functional.py), [layers](src/core/layers.py), and [causal attention](src/core/attention.py) |
| Model assembly | [Friday decoder](src/models/friday.py) |
| Training | [Optimizer and schedule](src/training/optim.py) and [training loop](src/training/train.py) |
| Inference | [Sampling](src/inference/generate.py) and [terminal chat](scripts/chat.py) |

*Friday Mini is an independent educational project inspired by Marvel.*
