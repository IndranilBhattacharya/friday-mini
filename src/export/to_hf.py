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
language: [en]
tags: [marvel, llama, from-scratch, small-language-model]
---
# {name}
A tiny (~{params}M parameters) Marvel-expert language model, **written from scratch in pure PyTorch**
(hand-written attention, RoPE, RMSNorm, SwiGLU, AdamW) to learn how LLMs work. Llama architecture.

Prompt format: `Question: Who is Thor? Answer:`  (BOS added automatically).
Training data: Wikipedia and Fandom (Marvel Database, MCU Wiki) text, licensed CC BY-SA 4.0 (thanks to their contributors),
plus Q&A pairs generated with Google Gemini. Not affiliated with or endorsed by Marvel/Disney.
Limits: tiny model, it will make up rare facts. Fun, not an encyclopedia.
Run with Ollama: `ollama create friday-mini -f Modelfile` then `ollama run friday-mini`.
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
PARAMETER temperature 0.3
PARAMETER top_k 30
PARAMETER top_p 0.85
PARAMETER repeat_penalty 1.1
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
    json.dump({"bos_token_id": 1, "eos_token_id": 2, "do_sample": True, "temperature": 0.3, "top_k": 30, "top_p": 0.85},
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
