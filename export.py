"""Write site/models/{bark,dogsound,mood}.onnx and meta.json, and check them against PyTorch."""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from models import HEADS, LOOKS, WIN, BarkNet, DogSound, MoodNet

OUT = Path("site/models")
SOUNDS = ["dog", "bark", "yip", "howl", "bow-wow", "growl", "whimper"]
DOG_THRESHOLD = 0.05  # on ESC-50: keeps 97% of dog clips, lets through 2% of other sounds


class Tuple(nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net

    def forward(self, input):
        o = self.net(input)
        return tuple(o.values()) if isinstance(o, dict) else o


def export(name, net, x, outputs):
    if hasattr(net, "mel"):
        net.mel.export = True
    net = Tuple(net).eval()  # the exporter restores the mode of the outermost module, so that one must be in eval too
    path = OUT / f"{name}.onnx"
    torch.onnx.export(net, (x,), path, input_names=["input"], output_names=outputs, opset_version=17, dynamo=False)
    onnx.checker.check_model(str(path))
    got = ort.InferenceSession(str(path)).run(None, {"input": x.numpy()})
    with torch.no_grad():
        want = net(x)
    want = want if isinstance(want, tuple) else (want,)
    diff = max(float(np.abs(g - w.numpy()).max()) for g, w in zip(got, want))
    print(name, f"{path.stat().st_size / 1e6:.1f} MB, largest difference {diff:.6f}")
    assert diff < 2e-3


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    wav = torch.randn(1, WIN) * 0.1
    bark = BarkNet(); bark.load_state_dict(torch.load("runs/bark/best.pt", map_location="cpu", weights_only=True))
    export("bark", bark, wav, list(HEADS))
    export("dogsound", DogSound("raw/mn10_as.pt"), wav, ["output"])
    if Path("runs/mood/best.pt").exists():
        mood = MoodNet(); mood.load_state_dict(torch.load("runs/mood/best.pt", map_location="cpu", weights_only=True))
        export("mood", mood, torch.rand(1, 3, 224, 224), list(LOOKS))
    res = json.load(open("results.json"))
    shown = [h for h, s in res["signs"].items() if s["balanced_accuracy"] >= 0.7]
    json.dump({"labels": {**HEADS, **LOOKS}, "sounds": SOUNDS, "dogThreshold": DOG_THRESHOLD, "shownSigns": shown, "temperature": res["temperature"]}, open(OUT / "meta.json", "w"), indent=1)
