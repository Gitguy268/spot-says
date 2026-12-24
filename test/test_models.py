"""Self-check without the datasets: python test/test_models.py"""
import json, sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from data import activity, face_signs, groups, windows
from models import ACTIVITY, HEADS, LOOKS, SR, WIN, LogMel, sign_index
from train import mix

assert activity(" Playing with  Toy ") == ACTIVITY.index("playing with toy")
for n in (1, WIN - 1, WIN, WIN + 1, 3 * WIN + 7):
    x = np.arange(n) % 1000 + 1
    w = windows(x)
    assert w.shape[1] == WIN and w[-1].max() > 0
    if n >= WIN:
        assert w[0][0] == x[0] and w[-1][-1] == x[-1], "the windows must cover both ends"
e = np.eye(4)[[0, 0, 1, 2]]
assert len(set(groups(e, 0.9))) == 3

face = np.full((46, 2), 50.0)
face[[14, 15]] = 50, 20; face[32] = 50, 60; face[[16, 18, 20, 22]] = 40, 40; face[[17, 19, 21, 23]] = 60, 40  # forehead, nose, eyes
face[[0, 1]] = 50, 20; face[[6, 7]] = 50, 2; face[38] = 50, 70; face[45] = 50, 80  # ear bases and tips, lips
assert face_signs(face, (100, 100)) == {"mouth": "open", "ears": "up"}
face[[6, 7]] = 50, 60; face[45] = 50, 71
assert face_signs(face, (100, 100)) == {"mouth": "closed", "ears": "hanging"}
assert face_signs(face, (30, 100)) is None, "a face outside the square has no labels"

assert [sign_index("mouth", w) for w in ("closed", "open", "teeth", "", None)] == [0, 1, 1, -1, -1]
assert sign_index("ears", "flat") == -1

new = {"head": torch.zeros(3, 2), "norm": torch.zeros(2)}
mix(new, {"head": torch.ones(2, 2), "norm": torch.ones(2)}, 0.3)
assert torch.allclose(new["head"][:, 0], torch.tensor([0.3, 0.3, 0])) and torch.allclose(new["norm"], torch.tensor([0.3, 0.3]))

mel, x = LogMel(), torch.randn(2, WIN) * 0.1
a = mel(x); mel.export = True
assert (a - mel(x)).abs().max() < 1e-3, "export and training spectrograms differ"

models = ROOT / "site/models"
meta = json.load(open(models / "meta.json"))
assert meta["labels"] == {**HEADS, **LOOKS}
x, sr = sf.read(ROOT / "test/fixtures/bark.wav", dtype="float32")
assert sr == SR
x = (windows(x)[:1] * 0.7 / np.abs(x).max()).astype(np.float32)
run = lambda name, v: ort.InferenceSession(str(models / f"{name}.onnx")).run(None, {"input": v})
assert run("dogsound", x)[0][0, 0] > meta["dogThreshold"], "the bark is not heard"
assert run("dogsound", np.random.default_rng(0).normal(0, 0.1, (1, WIN)).astype(np.float32))[0][0, 0] < meta["dogThreshold"], "noise is heard as a dog"
assert [o.shape for o in run("bark", x)] == [(1, 8), (1, 3), (1, 3)]
assert [o.shape[1] for o in run("mood", np.zeros((1, 3, 224, 224), np.float32))] == [len(v) for v in LOOKS.values()]
print("ok")
