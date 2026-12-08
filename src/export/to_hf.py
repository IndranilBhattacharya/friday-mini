"""
Export trained weights in Hugging Face Llama format (so llama.cpp -> GGUF -> Ollama / LM Studio works).
  python -m src.export.to_hf --ckpt checkpoints/sft_best.pt --out export/friday-mini-17m
Our parameter names already equal Hugging Face's, so exporting = save the dict as safetensors.
"""
import argparse, json, os, shutil
import torch
from safetensors.torch import save_file

NAME = "friday-mini-66m"

CARD = """---
license: cc-by-sa-4.0
language:
- en
tags:
- marvel
- llama
- from-scratch
- pure-pytorch
- small-language-model
---
# {name}

**F.R.I.D.A.Y. mini (`~{params}M` parameters)** is a Marvel-domain small language model built and trained **100% from scratch in pure PyTorch** on a single 4 GB laptop GPU (GTX 1650 Ti, `fp32`).

- **Hand-written architecture (Llama-style)**: custom RMSNorm, RoPE (`theta=10000`), causal multi-head self-attention, SwiGLU MLP, tied embeddings, and custom decoupled AdamW (`src/core/`, `src/models/friday.py`, `src/training/optim.py`) without `nn.Linear`, `F.cross_entropy`, or `torch.optim`.
- **Training recipe**:
  - `66.08M` params (`dim=640`, `num_layers=12`, `num_heads=10`, `ffn_dim=1792`, `vocab_size=8000` custom SentencePiece, `ctx=1024`).
  - Core-weighted `32.08M`-token Marvel pretraining (`4,050` steps, `val loss 2.9830`) blending clean Wikipedia/Gemini encyclopedic prose and Fandom MCU/Comics wikis, with deduplicated & stratified train/val splits.
  - Leakage-free multi-turn SFT (`ctx=1024`) covering MCU vs. Comics continuity distinctions, multi-entity comparisons, casual entity aliases/typos, off-topic refusals, and multi-turn coreference.
- **Data attribution**: Trained on Wikipedia and Fandom (Marvel Database / MCU Wiki) text licensed CC BY-SA 4.0, plus synthetic Q&A dialogues generated with Google Gemini. Not affiliated with or endorsed by Marvel or Disney.

### Recommended Decoding
For best factual consistency on a `66M` from-scratch model, use **near-greedy decoding** (`temperature 0.0`–`0.05`, `top_k 1`). Higher temperatures cause first-token drift into unrelated lore.

```bash
ollama create friday-mini-66m -f Modelfile
ollama run friday-mini-66m
```

### Prompt Format
Single-turn & multi-turn use plain ASCII tags so SentencePiece tokenization matches PyTorch training token-for-token:
`Question: Who plays Iron Man? Answer:` (with `<s>` prepended automatically and `</s>` as stop token).

### Honest Scope & Limitations
This is a **from-scratch 66M educational research model**, not an encyclopedia or general-purpose assistant. It performs best on core Marvel heroes, actors, origins, Continuity (Comics vs. MCU), and short multi-turn follow-ups, and will still hallucinate secondary details on obscure topics or open-ended prompts outside Marvel lore.
"""

MODELFILE = """FROM ./{name}-f16.gguf
TEMPLATE \"\"\"{{- if .Messages -}}
{{- range .Messages -}}
{{- if eq .Role "user" -}}Question: {{ .Content }} Answer:
{{- else if eq .Role "assistant" }} {{ .Content }}</s>
{{- end -}}
{{- end -}}
{{- else -}}Question: {{ .Prompt }} Answer:{{- end -}}\"\"\"
PARAMETER stop "</s>"
PARAMETER num_ctx 1024
PARAMETER temperature 0.0
PARAMETER top_k 1
PARAMETER repeat_penalty 1.05
"""


def export(ckpt: str, out: str, dtype=torch.float16, tokenizer: str = "data/tokenizer.model"):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    c = ck["config"]
    sd = {k: v.to(dtype).contiguous() for k, v in ck["model"].items() if k != "lm_head.weight"}  # tied => skip
    os.makedirs(out, exist_ok=True)
    save_file(sd, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    cfg = dict(architectures=["LlamaForCausalLM"], model_type="llama", hidden_size=c["dim"],
               intermediate_size=c["ffn_dim"], num_hidden_layers=c["num_layers"],
               num_attention_heads=c["num_heads"], num_key_value_heads=c["num_heads"],
               max_position_embeddings=c["context_length"], rms_norm_eps=c["norm_eps"],
               rope_theta=c["rope_theta"], vocab_size=c["vocab_size"], hidden_act="silu",
               tie_word_embeddings=True, attention_bias=False, mlp_bias=False,
               bos_token_id=1, eos_token_id=2, torch_dtype="float16" if dtype == torch.float16 else "float32")
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
    json.dump({"bos_token_id": 1, "eos_token_id": 2, "do_sample": False, "temperature": 0.0, "top_k": 1, "repetition_penalty": 1.05},
              open(os.path.join(out, "generation_config.json"), "w"), indent=2)
    if os.path.exists(tokenizer):
        shutil.copy(tokenizer, os.path.join(out, "tokenizer.model"))
        json.dump({"tokenizer_class": "LlamaTokenizer", "add_bos_token": True, "add_eos_token": False,
                   "bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "legacy": True,
                   "add_prefix_space": False},
                  open(os.path.join(out, "tokenizer_config.json"), "w"), indent=2)
    n = sum(v.numel() for v in sd.values()) / 1e6
    name = os.path.basename(out.rstrip("/\\"))
    open(os.path.join(out, "README.md"), "w", encoding="utf-8").write(CARD.format(name=name, params=round(n)))
    open(os.path.join(out, "Modelfile"), "w", encoding="utf-8").write(MODELFILE.replace("{name}", name))
    print(f"exported {n:.2f}M params to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/sft_best.pt")
    ap.add_argument("--out", default=f"export/{NAME}")
    a = ap.parse_args()
    export(a.ckpt, a.out)
