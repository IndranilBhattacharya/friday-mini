"""
Training loop for both stages (Pretraining & SFT).
  python -m src.training.train --stage pretrain
  python -m src.training.train --stage sft --init checkpoints/pretrain_best.pt

Features:
  - Tokenizer & data SHA256 fingerprinting (saved in checkpoints, checked on load/resume)
  - Stratified, deduplicated pretraining binary splits with fixed deterministic val windows
  - Family-grouped SFT splits (data/sft_train.jsonl, data/sft_val.jsonl) with zero answer leakage
  - Length-bucketed SFT microbatches + supervised-only lm_head logit projection
  - Validation-driven checkpointing + optional early stopping (--patience)
"""
import argparse, json, os, random, time
import numpy as np
import torch
from src.utils.config import load_config
from src.core.functional import cross_entropy
from src.models.friday import Friday
from src.tokenization.tokenizer import Tok
from src.training.optim import AdamW, lr_at
from src.inference.generate import generate


# ---------------------------------------------------------------- data
def load_pretrain_splits(tok: Tok):
    """Load deduplicated, stratified train/val binaries and verify tokenizer fingerprint."""
    manifest_path = "data/pretrain_manifest.json"
    train_bin = "data/pretrain_train.bin"
    val_bin = "data/pretrain_val.bin"
    if not (os.path.exists(manifest_path) and os.path.exists(train_bin) and os.path.exists(val_bin)):
        raise FileNotFoundError("Pretraining splits missing. Run: python scripts/build_corpus.py")
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    if manifest.get("tok_sha256") != tok.sha256:
        raise RuntimeError(
            f"Tokenizer mismatch! pretrain_manifest tok_sha256={manifest.get('tok_sha256')} != {tok.sha256}. "
            "Rebuild pretraining binaries before training."
        )
    train_d = np.fromfile(train_bin, dtype=np.uint16)
    val_d = np.fromfile(val_bin, dtype=np.uint16)
    return train_d, val_d, manifest


def pretrain_batch(data, B, T, device):
    """Random windows. x = tokens[i : i+T], y = tokens[i+1 : i+T+1]."""
    ix = np.random.randint(0, len(data) - T - 1, size=B)
    x = np.stack([data[i:i + T] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + T + 1] for i in ix]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def make_fixed_pretrain_val_batches(val_d, B, T, n_batches=40):
    """Evenly spaced deterministic windows across val_d so every eval sees identical passages."""
    max_start = len(val_d) - T - 1
    if max_start <= 0:
        raise ValueError(f"val_d too short ({len(val_d)}) for context length {T}")
    total_seqs = n_batches * B
    starts = np.linspace(0, max_start, num=total_seqs, dtype=np.int64)
    batches = []
    for i in range(0, len(starts), B):
        chunk = starts[i:i + B]
        x = np.stack([val_d[s:s + T] for s in chunk]).astype(np.int64)
        y = np.stack([val_d[s + 1:s + T + 1] for s in chunk]).astype(np.int64)
        batches.append((torch.from_numpy(x), torch.from_numpy(y)))
    return batches


def load_sft_split(tok: Tok, T: int, path: str):
    """Load pre-split SFT JSONL supporting both {'q','a'} and {'messages'} rows."""
    ex = []
    with open(path, encoding="utf-8") as fh:
        for row in fh:
            row = row.strip()
            if not row:
                continue
            r = json.loads(row)
            if "messages" in r:
                ids, labels = tok.chat_multiturn(r["messages"])
            else:
                ids, labels = tok.chat_example(r["q"], r["a"])
            if len(ids) > T + 1:
                ids, labels = ids[:T + 1], labels[:T + 1]
            # Keep only examples with at least 1 supervised token
            if any(lab != -100 for lab in labels[1:]):
                ex.append((ids, labels))
    return ex


def sft_batch(examples, device):
    """Pad a list of (ids, labels) to the batch's longest sequence. Padding label = -100."""
    L = max(len(i) for i, _ in examples)
    x = torch.zeros(len(examples), L - 1, dtype=torch.long)
    y = torch.full((len(examples), L - 1), -100, dtype=torch.long)
    for r, (ids, lab) in enumerate(examples):
        x[r, :len(ids) - 1] = torch.tensor(ids[:-1])
        y[r, :len(ids) - 1] = torch.tensor(lab[1:])
    return x.to(device), y.to(device)


def make_length_bucketed_batches(examples, B: int, token_budget: int, shuffle_noise: int = 12, seed: int | None = None):
    """
    Group similar-length SFT examples into microbatches capped by both B and token_budget,
    minimizing padding waste and guaranteeing safe peak VRAM even on long multi-turn dialogues.
    """
    rng = random.Random(seed) if seed is not None else random
    ordered = sorted(examples, key=lambda ex: len(ex[0]) + (rng.randint(0, shuffle_noise) if shuffle_noise else 0))
    batches, cur, cur_max = [], [], 0
    for ex in ordered:
        ex_len = len(ex[0]) - 1
        new_max = max(cur_max, ex_len)
        if cur and (len(cur) >= B or (len(cur) + 1) * new_max > token_budget):
            batches.append(cur)
            cur, cur_max = [ex], ex_len
        else:
            cur.append(ex)
            cur_max = new_max
    if cur:
        batches.append(cur)
    if shuffle_noise:
        rng.shuffle(batches)
    return batches


# ---------------------------------------------------------------- helpers
def loss_and_sup_count(model, x, y):
    """
    Compute mean cross-entropy loss and count of supervised tokens.
    During SFT (when -100 masks exist), projects lm_head ONLY at supervised positions.
    """
    h = model.forward_hidden(x)                                    # (B, T, dim)
    y_flat = y.view(-1)
    if (y_flat == -100).any():
        keep = y_flat != -100
        n_sup = int(keep.sum().item())
        if n_sup == 0:
            return h.sum() * 0.0, 0
        h_sup = h.view(-1, h.size(-1))[keep]                       # (N_sup, dim)
        logits = model.lm_head(h_sup)                              # (N_sup, V)
        return cross_entropy(logits, y_flat[keep]), n_sup
    logits = model.lm_head(h.view(-1, h.size(-1)))                 # (B*T, V)
    return cross_entropy(logits, y_flat), y_flat.numel()


@torch.no_grad()
def evaluate_fixed(model, val_batches, device):
    """Evaluate token-weighted mean cross-entropy across a fixed deterministic list of (x, y) batches."""
    model.eval()
    total_nll = 0.0
    total_toks = 0
    for x, y in val_batches:
        x_dev, y_dev = x.to(device), y.to(device)
        loss, n_sup = loss_and_sup_count(model, x_dev, y_dev)
        if n_sup > 0:
            total_nll += loss.item() * n_sup
            total_toks += n_sup
    model.train()
    return total_nll / max(1, total_toks)


def make_optimizer(model, lr, wd):
    """Weight decay only on 2-D matrices (not on norm scales)."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    return AdamW([{"params": decay, "weight_decay": wd}, {"params": nodecay, "weight_decay": 0.0}], lr=lr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pretrain", "sft"], required=True)
    ap.add_argument("--config", default="configs/model_config.yaml")
    ap.add_argument("--init", default=None, help="start from these weights (used for sft)")
    ap.add_argument("--out_prefix", default=None, help="checkpoint filename prefix (default: stage name)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override epochs from config")
    ap.add_argument("--batch_size", type=int, default=None, help="override microbatch size")
    ap.add_argument("--grad_accum", type=int, default=None, help="override gradient accumulation steps")
    ap.add_argument("--context_length", type=int, default=None, help="override context length")
    ap.add_argument("--lr", type=float, default=None, help="override peak learning rate")
    ap.add_argument("--eval_every", type=int, default=None)
    ap.add_argument("--save_every", type=int, default=None)
    ap.add_argument("--patience", type=int, default=0, help="early stopping patience in eval intervals (0=disabled)")
    a = ap.parse_args()

    c = load_config(a.config)
    if a.batch_size is not None:
        c["batch_size"] = a.batch_size
    if a.grad_accum is not None:
        c["grad_accum"] = a.grad_accum
    if a.context_length is not None:
        c["context_length"] = a.context_length
    if a.eval_every is not None:
        c["eval_every"] = a.eval_every
    if a.save_every is not None:
        c["save_every"] = a.save_every

    dev = "cuda"
    torch.manual_seed(1337); np.random.seed(1337); random.seed(1337)
    tok = Tok()
    assert tok.vocab_size == c["vocab_size"], f"tokenizer has {tok.vocab_size} pieces, config says {c['vocab_size']}"

    # When initializing from a checkpoint (e.g., 36M v1_pretrain_best.pt), respect model shape from ckpt if present
    init_ck = None
    if a.init:
        init_ck = torch.load(a.init, map_location=dev, weights_only=False)
        if init_ck.get("tok_sha256") and init_ck["tok_sha256"] != tok.sha256:
            raise RuntimeError(f"Tokenizer mismatch with --init checkpoint: {init_ck['tok_sha256']} != {tok.sha256}")
        for k in ("vocab_size", "dim", "num_layers", "num_heads", "ffn_dim", "rope_theta", "norm_eps"):
            if k in init_ck.get("config", {}):
                c[k] = init_ck["config"][k]
        if a.context_length is None and "context_length" in init_ck.get("config", {}):
            c["context_length"] = init_ck["config"]["context_length"]

    T, B, G = c["context_length"], c["batch_size"], c["grad_accum"]
    model = Friday(c).to(dev)
    print(f"model parameters: {model.num_params()/1e6:.2f}M | T={T} B={B} G={G} | dropout={c.get('dropout', 0.0)}", flush=True)
    if init_ck is not None:
        model.load_state_dict(init_ck["model"])
        print("loaded", a.init, flush=True)

    # ---- data + schedule
    if a.stage == "pretrain":
        train_d, val_d, manifest = load_pretrain_splits(tok)
        steps_per_epoch = max(1, len(train_d) // (B * G * T))
        get_train = lambda: [pretrain_batch(train_d, B, T, dev) for _ in range(G)]
        val_batches = make_fixed_pretrain_val_batches(val_d, B, T, n_batches=max(20, 40 // max(1, B)))
        epochs = a.epochs or c["pretrain_epochs"]
        peak = a.lr or c["pretrain_lr"]
        probe = [tok.bos] + tok.encode("Iron Man is")
        print(f"pretrain tokens: train={len(train_d)/1e6:.2f}M val={len(val_d)/1e6:.2f}M | steps/epoch={steps_per_epoch} | fixed_val_batches={len(val_batches)}", flush=True)
    else:
        sft_manifest = json.load(open("data/sft_manifest.json", encoding="utf-8"))
        if sft_manifest.get("tok_sha256") != tok.sha256:
            raise RuntimeError("Tokenizer mismatch with data/sft_manifest.json! Rebuild SFT corpus.")
        train_ex = load_sft_split(tok, T, "data/sft_train.jsonl")
        val_ex = load_sft_split(tok, T, "data/sft_val.jsonl")
        # In SFT, sequences are short (~80-350 tokens), so B>=4 with token_budget=max(T, B*256) packs efficiently
        sft_B = max(B, 4)
        token_budget = max(T, B * T)
        val_buckets = make_length_bucketed_batches(val_ex, sft_B, token_budget, shuffle_noise=0, seed=42)
        val_batches = [sft_batch(b, "cpu") for b in val_buckets]
        train_buckets = make_length_bucketed_batches(train_ex, sft_B, token_budget, shuffle_noise=12)
        steps_per_epoch = max(1, len(train_buckets) // G)
        bucket_state = {"batches": train_buckets, "idx": 0}

        def get_train():
            out = []
            for _ in range(G):
                if bucket_state["idx"] >= len(bucket_state["batches"]):
                    bucket_state["batches"] = make_length_bucketed_batches(train_ex, sft_B, token_budget, shuffle_noise=12)
                    bucket_state["idx"] = 0
                out.append(sft_batch(bucket_state["batches"][bucket_state["idx"]], dev))
                bucket_state["idx"] += 1
            return out

        epochs = a.epochs or c["sft_epochs"]
        peak = a.lr or c["sft_lr"]
        probe = None
        print(f"sft examples: train={len(train_ex)} ({len(train_buckets)} microbatches, sft_B={sft_B}) | val={len(val_ex)} ({len(val_batches)} fixed batches) | steps/epoch={steps_per_epoch}", flush=True)

    total = a.max_steps or steps_per_epoch * epochs
    opt = make_optimizer(model, peak, c["weight_decay"])
    # NOTE: plain fp32 on purpose. GTX 1650 Ti has no tensor cores and fp16 measured 4x SLOWER than fp32.
    prefix = a.out_prefix or a.stage
    last_path = f"checkpoints/{prefix}_last.pt"
    best_path = f"checkpoints/{prefix}_best.pt"
    os.makedirs("checkpoints", exist_ok=True)

    step, best, bad_evals = 0, float("inf"), 0
    if a.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=dev, weights_only=False)
        if ck.get("tok_sha256") and ck["tok_sha256"] != tok.sha256:
            raise RuntimeError("Tokenizer mismatch on --resume!")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
        bad_evals = ck.get("bad_evals", 0)
        print(f"resumed {prefix} at step {step} (best val {best:.4f})", flush=True)

    model.train()
    t0 = time.time()
    start_step = step
    toks_processed = 0
    while step < total:
        lr = lr_at(step, total, peak, min(c["warmup_steps"], max(1, total // 10)), c["min_lr_ratio"])
        for g in opt.param_groups:
            g["lr"] = lr

        accum_batches = get_train()
        total_sup = sum(int((y != -100).sum().item()) for _, y in accum_batches)
        if total_sup == 0:
            continue

        loss_sum = 0.0
        for x, y in accum_batches:
            nll_mean, n_sup = loss_and_sup_count(model, x, y)
            if n_sup > 0:
                scaled_loss = nll_mean * (n_sup / total_sup)
                scaled_loss.backward()
                loss_sum += scaled_loss.item()
        toks_processed += total_sup

        torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        if step % 20 == 0 or step == total:
            dt = time.time() - t0
            tok_s = toks_processed / max(1e-6, dt)
            print(f"step {step}/{total} | loss {loss_sum:.4f} | lr {lr:.2e} | {dt/max(1, step-start_step):.2f}s/step | {tok_s:.0f} sup_tok/s", flush=True)

        if step % c["eval_every"] == 0 or step == total:
            v = evaluate_fixed(model, val_batches, dev)
            print(f">>> step {step} VAL loss {v:.4f}", flush=True)
            if probe:
                out = generate(model, probe, max_new=40, ctx=T, eos_id=tok.eos)
                print("    sample:", tok.decode(probe + out), flush=True)
            model.train()
            if v < best:
                best = v
                bad_evals = 0
                torch.save({"model": model.state_dict(), "config": c, "step": step, "best": best, "tok_sha256": tok.sha256}, best_path)
                print(f"    *** Saved new best {best_path} (val loss: {best:.4f})", flush=True)
            else:
                bad_evals += 1
                if a.patience > 0 and bad_evals >= a.patience:
                    print(f"    !!! Early stopping triggered at step {step} (patience {a.patience} exhausted; best val {best:.4f})", flush=True)
                    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best,
                                "bad_evals": bad_evals, "config": c, "tok_sha256": tok.sha256}, last_path)
                    break

        if step % c["save_every"] == 0 or step == total:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best,
                        "bad_evals": bad_evals, "config": c, "tok_sha256": tok.sha256}, last_path)

    print(f"done. best val loss: {best:.4f} | saved: {best_path}", flush=True)


if __name__ == "__main__":
    main()
