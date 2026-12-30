"""Says one sentence with the original Python code and writes down its tokens.

    XDG_CACHE_HOME=<cache> SUNO_USE_SMALL_MODELS=True PYTHONPATH=<suno-ai/bark> \
        python tests/fixtures/speak.py

Only the random numbers are replaced, by the same stream as `Draw` in src/tokens.rs.
"""
import pathlib

import bark.generation as g
import numpy as np
import torch

TEXT, SEED = "Hello there.", 2
MASK = (1 << 64) - 1
state = SEED


def draw():
    global state
    state = state + 0x9E3779B97F4A7C15 & MASK
    z = (state ^ state >> 30) * 0xBF58476D1CE4E5B9 & MASK
    z = (z ^ z >> 27) * 0x94D049BB133111EB & MASK
    return ((z ^ z >> 31) >> 11) / (1 << 53)


def multinomial(p, num_samples=1):
    rows = p.double().reshape(-1, p.shape[-1]).numpy()
    sums = np.cumsum(rows, axis=1)
    out = [min(int(np.searchsorted(s, draw() * s[-1], side="right")), len(s) - 1) for s in sums]
    return torch.tensor(out).reshape(*p.shape[:-1], 1)


torch.multinomial = multinomial
torch.serialization.add_safe_globals(
    [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype, np.dtypes.Float32DType, np.dtypes.Float64DType]
)
for name in ("text", "coarse", "fine"):
    g.models[name] = g.load_model(use_gpu=False, model_type=name)
g.models["codec"] = g.load_codec_model(use_gpu=False)
words = g.generate_text_semantic(TEXT, temp=0.7, silent=True, use_kv_caching=True)
codes = g.generate_fine(g.generate_coarse(words, temp=0.7, silent=True, use_kv_caching=True), temp=0.5)
sound = g.codec_decode(codes)
here = pathlib.Path(__file__).parent
(here / "words.txt").write_text(" ".join(map(str, words)) + "\n")
(here / "codes.txt").write_text("\n".join(" ".join(map(str, c)) for c in codes.T) + "\n")
(here / "sound.txt").write_text(" ".join(f"{v:.6g}" for v in sound[::97]) + "\n")
print(len(words), codes.shape, len(sound))
