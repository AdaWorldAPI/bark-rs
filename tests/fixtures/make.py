"""Makes the expected values of the unit tests from the original Python code.

    PYTHONPATH=<suno-ai/bark>:<facebookresearch/encodec> python tests/fixtures/make.py

Weights and inputs are drawn, by the same rule as `noise` in src/tests.rs.
"""
import collections
import pathlib

import numpy as np
import torch
from bark.model import GPT, GPTConfig
from bark.model_fine import FineGPT, FineGPTConfig
from encodec.modules import SLSTM, SConv1d, SConvTranspose1d
from transformers import BertTokenizer

HERE = pathlib.Path(__file__).parent


def noise(seed, *shape):
    x, out = (seed * 2654435761) & 0xFFFFFFFF | 1, []
    for _ in range(int(np.prod(shape))):
        x ^= x << 13 & 0xFFFFFFFF
        x ^= x >> 17
        x ^= x << 5 & 0xFFFFFFFF
        out.append((x >> 16) / 32768 - 1)
    return torch.tensor(out, dtype=torch.float32).reshape(shape)


def write(name, values):
    text = ", ".join(np.format_float_positional(np.float32(v), trim="0") for v in values.detach().flatten())
    (HERE / name).write_text(f"[{text}]\n")


def conv(layer, seed, outputs):
    c = getattr(layer, "conv", None) or layer.convtr
    c = getattr(c, "conv", None) or c.convtr
    c.weight_v.data = noise(seed, *c.weight_v.shape)
    c.weight_g.data = noise(seed + 1, *c.weight_g.shape)
    c.bias.data = noise(seed + 2, outputs)
    return layer


torch.set_grad_enabled(False)
c = conv(SConv1d(2, 3, 7, causal=True, norm="weight_norm"), 21, 3)
write("conv.in", c(noise(20, 1, 2, 9)))
write("conv_short.in", c(noise(20, 1, 2, 2)))
write("widen.in", conv(SConvTranspose1d(2, 3, 8, 4, causal=True, norm="weight_norm"), 24, 3)(noise(20, 1, 2, 9)))

lstm = SLSTM(3, num_layers=2)
for l, seed in ((0, 40), (1, 44)):
    for k, n in enumerate(("weight_ih", "weight_hh", "bias_ih", "bias_hh")):
        p = getattr(lstm.lstm, f"{n}_l{l}")
        p.data = noise(seed + k, *p.shape)
write("lstm.in", lstm(noise(48, 1, 3, 5)))

W, WORDS = 128, 11
size = dict(n_layer=2, n_head=2, n_embd=W, block_size=16, dropout=0.0, input_vocab_size=WORDS, output_vocab_size=WORDS)
weights, seed = {}, 60


def put(name, *shape, scale=1.0):
    global seed
    weights[name] = noise(seed, *shape) * scale
    seed += 1


put("transformer.wpe.weight", 16, W)
for l in range(2):
    p = f"transformer.h.{l}"
    put(f"{p}.ln_1.weight", W)
    put(f"{p}.attn.c_attn.weight", 3 * W, W, scale=0.2)
    put(f"{p}.attn.c_proj.weight", W, W, scale=0.2)
    put(f"{p}.ln_2.weight", W)
    put(f"{p}.mlp.c_fc.weight", 4 * W, W, scale=0.2)
    put(f"{p}.mlp.c_proj.weight", W, 4 * W, scale=0.2)
put("transformer.ln_f.weight", W)
words = noise(99, WORDS, W)
steps = torch.arange(16) * 7 % WORDS

gpt = GPT(GPTConfig(bias=False, **size)).eval()
gpt.load_state_dict(weights | {"transformer.wte.weight": words, "lm_head.weight": words}, strict=False)
write("causal.in", gpt(steps[None])[0])

fine = FineGPT(FineGPTConfig(bias=False, n_codes_total=2, n_codes_given=1, **size)).eval()
fine.load_state_dict(weights, strict=False)
for m in fine.modules():  # its layer norms have a bias, Bark's checkpoints hold zeros there
    if isinstance(m, torch.nn.LayerNorm):
        m.bias.data.zero_()
fine.transformer.wtes[0].weight.data = words
fine.transformer.wtes[1].weight.data = torch.zeros(WORDS, W)
seen = []
fine.transformer.ln_f.register_forward_hook(lambda _m, _i, out: seen.append(out))
fine(1, torch.stack([steps, steps], -1)[None])
write("open.in", seen[0][0, -1] @ words.T)

base = torch.arange(6.0).reshape(2, 3)
model = collections.OrderedDict(
    {
        "_orig_mod.plain": base,
        "_orig_mod.turned": base.T,
        "column": base[:, 1],
        "parameter": torch.nn.Parameter(torch.tensor([7.5])),
        "skipped": base,
        "whole": torch.arange(3),
    }
)
torch.save({"model": model, "step": 1234567890123, "rate": 0.5, "optimizer": {"on": True, "groups": [1, 300, 70000]}}, HERE / "tiny.pt")

vocab = HERE / "vocab.tmp"
vocab.write_text("[PAD]\n[UNK]\nhel\nhello\n##lo\n,\nwo\n##rl\n##d\n!\n\u4f60\n\u00fcber\n##s\n[CLS]\n[SEP]\n[MASK]\n", encoding="utf-8")
t = BertTokenizer(str(vocab), do_lower_case=False)
for text in ("hello, world!", "  hello\n\u4f60hello ", "\u00fcbers xyz worldx", "", "hello" * 30):
    print(repr(text[:20]), t.encode(text, add_special_tokens=False))
vocab.unlink()
