"""
QLoRA fine-tuning pipeline for public companion model `friday-qwen2.5-1.5b`
(4-bit NF4 base Qwen/Qwen2.5-1.5B-Instruct on 4 GB GTX 1650 Ti + CPU FP16 LoRA merge).

Runs in isolated `.venv-qlora`:
  .venv-qlora\\Scripts\\python scripts/train_qwen_qlora.py --epochs 2 --out_dir checkpoints/qwen_lora
  .venv-qlora\\Scripts\\python scripts/train_qwen_qlora.py --merge_only checkpoints/qwen_lora_best export/friday-qwen2.5-1.5b
"""
import argparse
import ctypes
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, PeftModel, get_peft_model

try:
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
except Exception:
    pass

MODELFILE_QWEN = """FROM ./friday-qwen2.5-1.5b-q8_0.gguf
TEMPLATE \"\"\"{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{- range .Messages }}{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
{{ .Content }}<|im_end|>
{{ end }}{{- end }}<|im_start|>assistant
\"\"\"
SYSTEM \"\"\"{system}\"\"\"
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
PARAMETER num_ctx 2048
PARAMETER temperature 0.2
PARAMETER top_k 25
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.05
"""

CARD_QWEN = """---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
language:
- en
tags:
- marvel
- qwen2.5
- qlora
- fine-tuned
- friday
---
# friday-qwen2.5-1.5b

**F.R.I.D.A.Y. (`friday-qwen2.5-1.5b`)** is a public-facing Marvel-domain AI assistant fine-tuned with **4-bit QLoRA (`r=16, alpha=32`)** on top of Alibaba Cloud's **`Qwen/Qwen2.5-1.5B-Instruct`** base model using a curated, leakage-free Marvel Comics & MCU dataset.

> Built as the companion model to **`friday-mini-66m`** (our `66M` pure-PyTorch Llama trained 100% from scratch) — demonstrating both **from-scratch systems architecture** and **practical parameter-efficient domain adaptation** on a single 4 GB laptop GPU (NVIDIA GTX 1650 Ti).

### Training Details
- **Base model**: `Qwen/Qwen2.5-1.5B-Instruct` (honest weights attribution; LoRA merged cleanly back into FP16 weights)
- **Adapters**: `r=16`, `lora_alpha=32`, `lora_dropout=0.05` across all attention & MLP linear projections (`q/k/v/o/gate/up/down_proj`)
- **Dataset**: Curated `data/qwen_sft_train.jsonl` (`4,864` high-purity examples: Comics vs. MCU continuity distinctions, multi-entity relational reasoning, casual aliases, multi-turn history resolution, confirmed vs. speculation labeling, vague-input clarification, and Marvel-only off-topic refusal boundary) with zero train/val/benchmark overlap
- **Hardware**: Trained in 4-bit NF4 (`fp16` compute, assistant-only `-100` loss masking, length-bucketed batching) on a 4 GB GTX 1650 Ti

### Run Locally in Ollama
```bash
cd export/friday-qwen2.5-1.5b
ollama create friday-qwen2.5-1.5b -f Modelfile
ollama run friday-qwen2.5-1.5b
```
Includes both quantized **`friday-qwen2.5-1.5b-q8_0.gguf`** (~1.65 GB, fast 4 GB GPU inference) and full **`friday-qwen2.5-1.5b-f16.gguf`** / Hugging Face `safetensors`.

### Data Attribution & Disclaimer
Not affiliated with or endorsed by Marvel or Disney. Domain Q&A curation uses Wikipedia and Fandom (Marvel Database / MCU Wiki) text licensed CC BY-SA 4.0 and synthetic Q&A data generated with Google Gemini. Base model licensed under Apache 2.0 (`Qwen/Qwen2.5-1.5B-Instruct`).
"""


def load_system_prompt() -> str:
    mf = json.load(open("data/qwen_sft_manifest.json", encoding="utf-8"))
    return mf["system_prompt"]


def encode_row(tok, system_prompt: str, messages: list[dict], max_len: int):
    full_msgs = [{"role": "system", "content": system_prompt}] + messages
    ids = []
    labels = []
    # Walk turn by turn: pre up to assistant prompt is masked (-100); assistant response + <|im_end|> supervised
    prev_len = 0
    for i, m in enumerate(full_msgs):
        if m["role"] == "assistant":
            prompt_prefix = tok.apply_chat_template(full_msgs[:i], tokenize=True, add_generation_prompt=True)
            full_prefix = tok.apply_chat_template(full_msgs[: i + 1], tokenize=True, add_generation_prompt=False)
            assert full_prefix[: len(prompt_prefix)] == prompt_prefix, "ChatML prefix mismatch"
            assert len(prompt_prefix) >= prev_len
            if len(ids) == 0:
                ids = list(full_prefix)
                labels = [-100] * len(prompt_prefix) + list(full_prefix[len(prompt_prefix) :])
            else:
                # Subsequent turns append delta from prev_len
                delta_prompt = prompt_prefix[prev_len:]
                delta_ans = full_prefix[len(prompt_prefix) :]
                ids.extend(delta_prompt)
                labels.extend([-100] * len(delta_prompt))
                ids.extend(delta_ans)
                labels.extend(delta_ans)
            prev_len = len(full_prefix)

    if len(ids) > max_len:
        ids = ids[:max_len]
        labels = labels[:max_len]
    if not any(x != -100 for x in labels):
        return None
    return ids, labels


def load_encoded_split(tok, system_prompt: str, path: str, max_len: int):
    out = []
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        item = encode_row(tok, system_prompt, d["messages"], max_len)
        if item is not None:
            out.append(item)
    return out


def make_buckets(examples, batch_size: int, shuffle_noise: int = 16, seed: int = 42, token_budget: int = 640):
    """Dynamic token-budget length bucketing: packs up to B=4 short examples or B=1 long 448-tok example."""
    rng = random.Random(seed)
    indexed = [(len(ids), rng.randint(0, shuffle_noise), ids, lab) for ids, lab in examples]
    indexed.sort(key=lambda t: t[0] + t[1])
    batches, cur, cur_max = [], [], 0
    for _, _, ids, lab in indexed:
        nxt_max = max(cur_max, len(ids))
        if cur and (len(cur) >= batch_size or nxt_max * (len(cur) + 1) > token_budget):
            batches.append(cur)
            cur, cur_max = [(ids, lab)], len(ids)
        else:
            cur.append((ids, lab))
            cur_max = nxt_max
    if cur:
        batches.append(cur)
    if shuffle_noise > 0:
        rng.shuffle(batches)
    return batches


def collate_batch(batch, pad_id: int, dev: str = "cuda"):
    B = len(batch)
    T = max(len(x) for x, _ in batch)
    input_ids = torch.full((B, T), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, T), dtype=torch.long)
    labels = torch.full((B, T), -100, dtype=torch.long)
    for idx, (x, y) in enumerate(batch):
        L = len(x)
        input_ids[idx, :L] = torch.tensor(x, dtype=torch.long)
        attention_mask[idx, :L] = 1
        labels[idx, :L] = torch.tensor(y, dtype=torch.long)
    return input_ids.to(dev), attention_mask.to(dev), labels.to(dev)


def forward_sup_loss(model, inp, mask, lab):
    """Compute LM head + cross-entropy ONLY on supervised assistant positions (saves ~1.2 GB VRAM on 151k vocab)."""
    base = model.get_base_model()
    hidden = base.model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
    shift_h = hidden[:, :-1, :].contiguous()
    shift_y = lab[:, 1:].contiguous()
    valid = shift_y != -100
    n_sup = int(valid.sum().item())
    if n_sup == 0:
        return hidden.sum() * 0.0, 0
    logits = base.lm_head(shift_h[valid]).float()
    loss = F.cross_entropy(logits, shift_y[valid], reduction="mean")
    return loss, n_sup


@torch.no_grad()
def evaluate_val(model, val_batches, pad_id: int):
    model.eval()
    tot_nll = 0.0
    tot_toks = 0
    for b in val_batches:
        inp, mask, lab = collate_batch(b, pad_id, "cuda")
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss, n_sup = forward_sup_loss(model, inp, mask, lab)
        if n_sup == 0:
            continue
        tot_nll += float(loss.item()) * n_sup
        tot_toks += n_sup
    torch.cuda.empty_cache()
    model.train()
    return tot_nll / max(1, tot_toks)


def cosine_lr(step: int, total: int, peak: float, warmup: int, min_ratio: float = 0.1):
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return peak * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def merge_and_export(base_model: str, adapter_dir: str, out_dir: str, system_prompt: str):
    print(f"Merging LoRA adapter {adapter_dir} into FP16 CPU {base_model} -> {out_dir} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)
    base_cpu = AutoModelForCausalLM.from_pretrained(
        base_model, dtype=torch.float16, low_cpu_mem_usage=False
    )
    peft_m = PeftModel.from_pretrained(base_cpu, adapter_dir)
    merged = peft_m.merge_and_unload()
    os.makedirs(out_dir, exist_ok=True)
    merged.save_pretrained(out_dir, safe_serialization=True, max_shard_size="4GB")
    tok.save_pretrained(out_dir)
    open(os.path.join(out_dir, "Modelfile"), "w", encoding="utf-8").write(MODELFILE_QWEN.replace("{system}", system_prompt))
    open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8").write(CARD_QWEN)
    print(f"Merged HF model saved to {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--token_budget", type=int, default=640)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=448)
    ap.add_argument("--eval_every", type=int, default=60)
    ap.add_argument("--save_every", type=int, default=60)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--out_prefix", default="checkpoints/qwen_lora")
    ap.add_argument("--merge_only", nargs=2, metavar=("ADAPTER_DIR", "OUT_DIR"), default=None)
    a = ap.parse_args()

    system_prompt = load_system_prompt()
    if a.merge_only:
        merge_and_export(a.base_model, a.merge_only[0], a.merge_only[1], system_prompt)
        return

    torch.manual_seed(42)
    random.seed(42)

    tok = AutoTokenizer.from_pretrained(a.base_model, trust_remote_code=False)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    train_ex = load_encoded_split(tok, system_prompt, "data/qwen_sft_train.jsonl", a.max_len)
    val_ex = load_encoded_split(tok, system_prompt, "data/qwen_sft_val.jsonl", a.max_len)
    val_batches = make_buckets(val_ex, a.batch_size, shuffle_noise=0, seed=42, token_budget=a.token_budget)
    train_buckets = make_buckets(train_ex, a.batch_size, shuffle_noise=16, seed=42, token_budget=a.token_budget)
    steps_per_epoch = max(1, len(train_buckets) // a.grad_accum)
    total_steps = a.max_steps or (steps_per_epoch * a.epochs)
    warmup = max(10, total_steps // 16)

    print(f"Qwen QLoRA data: train={len(train_ex)} ({len(train_buckets)} mb, B<={a.batch_size}, budget={a.token_budget}, G={a.grad_accum}) | val={len(val_ex)} ({len(val_batches)} mb) | total_steps={total_steps}", flush=True)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(a.base_model, quantization_config=bnb_cfg, dtype=torch.float16, device_map={"": 0})
    model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=a.lora_r,
        lora_alpha=a.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)

    best_val = float("inf")
    best_dir = f"{a.out_prefix}_best"
    last_dir = f"{a.out_prefix}_last"
    os.makedirs("checkpoints", exist_ok=True)

    init_val = evaluate_val(model, val_batches, pad_id)
    print(f">>> step 0 VAL loss {init_val:.4f} (zero-shot baseline)", flush=True)

    b_idx = 0
    step = 0
    epoch_seed = 42
    t0 = time.time()
    sup_toks = 0
    model.train()

    while step < total_steps:
        lr = cosine_lr(step, total_steps, a.lr, warmup, 0.1)
        for g in opt.param_groups:
            g["lr"] = lr

        accum_batches = []
        for _ in range(a.grad_accum):
            if b_idx >= len(train_buckets):
                epoch_seed += 1
                train_buckets = make_buckets(train_ex, a.batch_size, shuffle_noise=16, seed=epoch_seed, token_budget=a.token_budget)
                b_idx = 0
            accum_batches.append(train_buckets[b_idx])
            b_idx += 1

        total_sup = sum(int((torch.tensor(y) != -100).sum()) for b in accum_batches for _, y in b)
        if total_sup == 0:
            continue

        loss_log = 0.0
        for b in accum_batches:
            inp, mask, lab = collate_batch(b, pad_id, "cuda")
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss, n_sup = forward_sup_loss(model, inp, mask, lab)
            if n_sup == 0:
                continue
            scaled = loss * (n_sup / total_sup)
            scaled.backward()
            loss_log += float(scaled.item())

        sup_toks += total_sup
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 15 == 0:
            torch.cuda.empty_cache()

        if step % 5 == 0 or step == total_steps:
            dt = time.time() - t0
            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"step {step}/{total_steps} | loss {loss_log:.4f} | lr {lr:.2e} | {dt/step:.2f}s/step | {sup_toks/max(1e-6,dt):.0f} sup_tok/s | peak_vram {vram_gb:.2f}GB", flush=True)

        if step % a.eval_every == 0 or step == total_steps:
            v = evaluate_val(model, val_batches, pad_id)
            print(f">>> step {step} VAL loss {v:.4f}", flush=True)
            if v < best_val:
                best_val = v
                model.save_pretrained(best_dir)
                print(f"    *** Saved new best LoRA -> {best_dir} (val {best_val:.4f})", flush=True)

        if step % a.save_every == 0 or step == total_steps:
            model.save_pretrained(last_dir)

    print(f"DONE QLoRA training. Best val={best_val:.4f} | best={best_dir} | last={last_dir}", flush=True)


if __name__ == "__main__":
    main()
