"""Checks every hand-written piece against PyTorch's trusted version.  Run: python -m pytest tests -q"""
import math
import torch
import torch.nn.functional as F
from src.core.functional import softmax, silu, cross_entropy
from src.core.layers import RMSNorm, rope_cos_sin, apply_rope
from src.core.attention import CausalSelfAttention
from src.training.optim import AdamW, lr_at
from src.models.friday import Friday
from src.tokenization.bpe_toy import train_bpe, encode_word

CFG = dict(vocab_size=100, dim=64, num_layers=2, num_heads=4, ffn_dim=128, context_length=32,
           rope_theta=10000.0, norm_eps=1e-5)


def test_softmax_silu():
    x = torch.randn(3, 7) * 5
    assert torch.allclose(softmax(x), F.softmax(x, -1), atol=1e-6)
    assert torch.allclose(silu(x), F.silu(x), atol=1e-6)


def test_cross_entropy_with_ignore():
    lg, tg = torch.randn(10, 50), torch.randint(0, 50, (10,))
    tg[3] = -100
    assert torch.allclose(cross_entropy(lg, tg), F.cross_entropy(lg, tg, ignore_index=-100), atol=1e-5)


def test_rmsnorm():
    x = torch.randn(2, 5, 16)
    ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
    assert torch.allclose(RMSNorm(16, 1e-5)(x), ref, atol=1e-5)


def test_rope_keeps_length_and_position0_unchanged():
    cos, sin = rope_cos_sin(8, 16, 10000.0)
    x = torch.randn(1, 2, 8, 16)
    y = apply_rope(x, cos, sin)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)   # rotation never changes length
    assert torch.allclose(x[:, :, 0], y[:, :, 0])                      # angle 0 at position 0


def test_attention_matches_torch_and_is_causal():
    att = CausalSelfAttention(64, 4)
    x = torch.randn(2, 10, 64)
    cos, sin = rope_cos_sin(10, 16, 10000.0)
    out = att(x, cos, sin)
    q = apply_rope(att.q_proj(x).view(2, 10, 4, 16).transpose(1, 2), cos, sin)
    k = apply_rope(att.k_proj(x).view(2, 10, 4, 16).transpose(1, 2), cos, sin)
    v = att.v_proj(x).view(2, 10, 4, 16).transpose(1, 2)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(2, 10, 64)
    assert torch.allclose(out, att.o_proj(ref), atol=1e-5)
    x2 = x.clone(); x2[:, 9] += 1                                       # change the LAST token...
    assert torch.allclose(att(x2, cos, sin)[:, :9], out[:, :9], atol=1e-6)   # ...earlier outputs unchanged


def test_adamw_matches_torch():
    torch.manual_seed(0)
    w1 = torch.nn.Parameter(torch.randn(5, 5)); w2 = torch.nn.Parameter(w1.detach().clone())
    o1 = AdamW([w1], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.1)
    o2 = torch.optim.AdamW([w2], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.1)
    for _ in range(5):
        g = torch.randn(5, 5)
        w1.grad, w2.grad = g.clone(), g.clone()
        o1.step(); o2.step()
    assert torch.allclose(w1, w2, atol=1e-6)


def test_lr_schedule():
    assert lr_at(0, 100, 1.0, 10, 0.1) < 0.2
    assert abs(lr_at(10, 100, 1.0, 10, 0.1) - 1.0) < 1e-6
    assert abs(lr_at(100, 100, 1.0, 10, 0.1) - 0.1) < 1e-6


def test_model_shapes_and_learns():
    torch.manual_seed(0)
    m = Friday(CFG)
    ids = torch.randint(0, 100, (4, 16))
    assert m(ids).shape == (4, 16, 100)
    opt = AdamW(m.parameters(), lr=3e-3, weight_decay=0.0)
    first = None
    for _ in range(60):                                       # can it memorise one tiny batch?
        loss = cross_entropy(m(ids[:, :-1]).reshape(-1, 100), ids[:, 1:].reshape(-1))
        first = first or loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < first * 0.5


def test_matches_huggingface_llama(tmp_path):
    """The big one: our hand-written model == Hugging Face Llama with our exported weights."""
    from transformers import LlamaForCausalLM
    from src.export.to_hf import export
    torch.manual_seed(0)
    m = Friday(CFG).eval()
    torch.save({"model": m.state_dict(), "config": CFG}, tmp_path / "c.pt")
    export(str(tmp_path / "c.pt"), str(tmp_path / "hf"), dtype=torch.float32, tokenizer="none")
    hf = LlamaForCausalLM.from_pretrained(tmp_path / "hf").eval()
    ids = torch.randint(0, 100, (2, 20))
    with torch.no_grad():
        assert torch.allclose(m(ids), hf(ids).logits, atol=1e-4)


def test_bpe_toy():
    merges = train_bpe("low low low lower lowest", 3)
    assert encode_word("low", merges) == ["low"]


def test_chat_multiturn():
    from src.tokenization.tokenizer import Tok
    tok = Tok()
    msgs = [
        {"role": "user", "content": "Who is Thor?"},
        {"role": "assistant", "content": "Thor is the God of Thunder."},
        {"role": "user", "content": "What is his weapon?"},
        {"role": "assistant", "content": "He wields the enchanted hammer Mjolnir."}
    ]
    ids, labels = tok.chat_multiturn(msgs)
    assert len(ids) == len(labels)
    assert labels[0] == -100
    assert labels[-1] == tok.eos
    unmasked = [ids[i] for i in range(len(ids)) if labels[i] != -100]
    assert len(unmasked) > 0
    assert tok.eos in unmasked
    # Verify multiturn_prompt_ids matches prefix of chat_multiturn up to second answer
    pref = tok.multiturn_prompt_ids(msgs[:2], "What is his weapon?")
    assert ids[:len(pref)] == pref


def test_cached_rope_mask_and_supervised_slicing():
    """Caching RoPE/mask and projecting logits only at supervised positions must preserve exact outputs & grads."""
    torch.manual_seed(0)
    m = Friday(CFG).eval()
    ids = torch.randint(0, 100, (2, 16))
    logits_full = m(ids)
    # Run shorter sequence after longer sequence to verify slice caching
    logits_short = m(ids[:, :7])
    assert torch.allclose(logits_full[:, :7], logits_short, atol=1e-5)

    # Verify supervised-only slicing matches full cross_entropy loss & gradients
    m.train()
    for blk in m.model.layers:
        blk.attn_dropout.p = 0.0
        blk.mlp_dropout.p = 0.0
    x = torch.randint(0, 100, (2, 12))
    y = torch.randint(0, 100, (2, 12))
    y[0, :5] = -100
    y[1, 8:] = -100

    m.zero_grad()
    loss_ref = cross_entropy(m(x).view(-1, 100), y.view(-1))
    loss_ref.backward()
    grads_ref = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}

    m.zero_grad()
    h = m.forward_hidden(x)
    keep = y.view(-1) != -100
    loss_sliced = cross_entropy(m.lm_head(h.view(-1, CFG["dim"])[keep]), y.view(-1)[keep])
    loss_sliced.backward()
    assert torch.allclose(loss_ref, loss_sliced, atol=1e-6)
    for n, p in m.named_parameters():
        if p.grad is not None:
            assert torch.allclose(grads_ref[n], p.grad, atol=1e-5), f"grad mismatch on {n}"


def test_train_tokenizer_mixed_sft(tmp_path):
    from src.tokenization.train_tokenizer import extract_sft_texts
    p = tmp_path / "sft.jsonl"
    p.write_text(
        '{"q": "Who is Thor?", "a": "God of Thunder."}\n'
        '{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]}\n',
        encoding="utf-8",
    )
    texts = extract_sft_texts(str(p))
    assert texts == ["Who is Thor?", "God of Thunder.", "Hi", "Hello!"]


def test_continuity_and_paraphrase_filters():
    from scripts.build_corpus import has_continuity_drift, paraphrase_preserves_premise
    assert has_continuity_drift(
        "Who is Hela within Marvel Comics lore?",
        "Hela is the Goddess of Death. In the Marvel Cinematic Universe, she is Odin's firstborn.",
    )
    assert not has_continuity_drift(
        "How does Hela's parentage differ between Marvel Comics and the MCU?",
        "In Marvel Comics she is Loki's daughter, whereas in the MCU she is Odin's firstborn.",
    )
    assert not paraphrase_preserves_premise(
        "Is Blade part of the Marvel Cinematic Universe?",
        "Does Blade belong to Marvel Comics?",
        is_local=True,
    )
    assert paraphrase_preserves_premise(
        "Who plays Daredevil in the MCU?",
        "Who portrays Matt Murdock in the MCU?",
        is_local=False,
    )


def test_length_bucketed_batches_and_fixed_val():
    import numpy as np
    from src.training.train import make_length_bucketed_batches, make_fixed_pretrain_val_batches, sft_batch
    exs = [([1, 2, 3, 4], [-100, -100, 3, 4]), ([1, 2, 3, 4, 5], [-100, -100, 3, 4, 5]),
           ([1] * 20, [-100] * 10 + [2] * 10), ([1] * 21, [-100] * 10 + [2] * 11)]
    batches = make_length_bucketed_batches(exs, B=2, token_budget=50, shuffle_noise=0)
    assert len(batches) == 2
    x, y = sft_batch(batches[0], "cpu")
    assert x.shape[0] == 2 and y.shape == x.shape

    val_d = np.arange(500, dtype=np.uint16)
    vb1 = make_fixed_pretrain_val_batches(val_d, B=2, T=16, n_batches=4)
    vb2 = make_fixed_pretrain_val_batches(val_d, B=2, T=16, n_batches=4)
    assert len(vb1) == 4
    assert torch.equal(vb1[0][0], vb2[0][0]) and torch.equal(vb1[-1][1], vb2[-1][1])



