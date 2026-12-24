"""Network definitions. The audio backbone is EfficientAT mn10 (MIT, Florian Schmid), rewritten without its config
options; parameter names match its checkpoints so mn10_as_mAP_471.pt loads strictly."""
import math
from functools import partial

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torchvision.ops.misc import ConvNormActivation

import label_signs

ACTIVITY = ["rest", "alerting to sounds", "seeking attention", "playing with human", "playing with other animals",
            "playing with toy", "begging for food", "taking shower"]
AROUSAL = ["low", "medium", "high"]
VALENCE = ["negative", "neutral", "positive"]
MOOD = ["sad", "angry", "relaxed", "happy"]  # dataset order
# Qwen took nearly all bared teeth for an open mouth and almost never saw flat ears, so the model doesn't answer those
SIGNS = {k: [w for w in v if w not in ("teeth", "flat")] for k, v in label_signs.SIGNS.items()}
LOOKS = {"mood": MOOD, **SIGNS}  # what the photo model answers


def sign_index(sign, word):
    """-1 = no label. Bared teeth count as an open mouth."""
    word = "open" if word == "teeth" else word
    return SIGNS[sign].index(word) if word in SIGNS[sign] else -1
HEADS = {"activity": ACTIVITY, "arousal": AROUSAL, "valence": VALENCE}
SR = 16000
WIN = 5 * SR  # mn10 was trained on 10 s; below 5 s its outputs saturate

norm = partial(nn.BatchNorm2d, eps=0.001, momentum=0.01)


def divisible(v, d=8):
    n = max(d, int(v + d / 2) // d * d)
    return n + d if n < 0.9 * v else n


class SE(nn.Module):
    def __init__(self, c):
        super().__init__()
        inner = nn.Module()
        inner.fc1, inner.fc2 = nn.Linear(c, divisible(c // 4)), nn.Linear(divisible(c // 4), c)
        self.conc_se_layers = nn.ModuleList([inner])

    def forward(self, x):
        se = self.conc_se_layers[0]
        return x * torch.sigmoid(se.fc2(F.relu(se.fc1(x.mean((2, 3))))))[:, :, None, None]


class Block(nn.Module):
    def __init__(self, cin, k, exp, cout, se, hs, stride):
        super().__init__()
        act = nn.Hardswish if hs else nn.ReLU
        layers = [] if exp == cin else [ConvNormActivation(cin, exp, 1, norm_layer=norm, activation_layer=act)]
        layers.append(ConvNormActivation(exp, exp, k, stride, groups=exp, norm_layer=norm, activation_layer=act))
        if se:
            layers.append(SE(exp))
        layers.append(ConvNormActivation(exp, cout, 1, norm_layer=norm, activation_layer=None))
        self.block = nn.Sequential(*layers)
        self.res = stride == 1 and cin == cout

    def forward(self, x):
        y = self.block(x)
        return x + y if self.res else y


CONF = [(16, 3, 16, 16, 0, 0, 1), (16, 3, 64, 24, 0, 0, 2), (24, 3, 72, 24, 0, 0, 1), (24, 5, 72, 40, 1, 0, 2),
        (40, 5, 120, 40, 1, 0, 1), (40, 5, 120, 40, 1, 0, 1), (40, 3, 240, 80, 0, 1, 2), (80, 3, 200, 80, 0, 1, 1),
        (80, 3, 184, 80, 0, 1, 1), (80, 3, 184, 80, 0, 1, 1), (80, 3, 480, 112, 1, 1, 1), (112, 3, 672, 112, 1, 1, 1),
        (112, 5, 672, 160, 1, 1, 2), (160, 5, 960, 160, 1, 1, 1), (160, 5, 960, 160, 1, 1, 1)]


class MN10(nn.Module):
    def __init__(self, classes=527):
        super().__init__()
        self.features = nn.Sequential(
            ConvNormActivation(1, 16, 3, 2, norm_layer=norm, activation_layer=nn.Hardswish), *[Block(*c) for c in CONF],
            ConvNormActivation(160, 960, 1, norm_layer=norm, activation_layer=nn.Hardswish))
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(960, 1280), nn.Hardswish(),
                                        nn.Dropout(0.2), nn.Linear(1280, classes))

    def embed(self, mel):
        return self.features(mel).mean((2, 3))

    def forward(self, mel):
        return self.classifier[2:](self.embed(mel))


class LogMel(nn.Module):
    """16 kHz waveform -> EfficientAT's 32 kHz log-mel. For export the STFT is a fixed convolution, so ONNX needs no
    STFT op; on the GPU that is 100x slower, so everything else uses torch.stft.
    Training clips are 16 kHz; taking 16 kHz input means a 48 kHz phone recording loses what the model never saw."""

    def __init__(self, n_fft=1024, win=800, hop=320, mels=128):
        super().__init__()
        t = torch.arange(-32, 33) / 2
        self.register_buffer("up", (torch.sinc(t) * torch.hann_window(65, periodic=False))[None, None], False)
        w = F.pad(torch.hann_window(win, periodic=False), ((n_fft - win) // 2,) * 2)
        k = torch.arange(n_fft // 2 + 1)[:, None] * torch.arange(n_fft)[None] % n_fft * (2 * math.pi / n_fft)
        self.register_buffer("dft", torch.cat([k.cos() * w, k.sin() * w])[:, None].float(), False)
        fb, _ = torchaudio.compliance.kaldi.get_mel_banks(mels, n_fft, 32000, 0.0, 15000.0, 100.0, -500.0, 1.0)
        self.register_buffer("fb", F.pad(fb, (0, 1))[None], False)
        self.register_buffer("window", torch.hann_window(win, periodic=False), False)
        self.n_fft, self.win, self.hop, self.pad, self.export = n_fft, win, hop, n_fft // 2, False

    def forward(self, x):  # [B, N]
        x = torch.stack([x, torch.zeros_like(x)], 2).flatten(1)[:, None]
        x = F.conv1d(x, self.up, padding=32)
        x = x[:, :, 1:] - 0.97 * x[:, :, :-1]
        if self.export:
            re, im = F.conv1d(F.pad(x, (self.pad, self.pad), mode="reflect"), self.dft, stride=self.hop).chunk(2, 1)
        else:
            s = torch.stft(x[:, 0], self.n_fft, self.hop, self.win, self.window, center=True, return_complex=True)
            re, im = s.real, s.imag
        return ((torch.matmul(self.fb, re * re + im * im) + 1e-5).log()[:, None] + 4.5) / 5


class BarkNet(nn.Module):
    """[B, 80000] -> activity [B, 8], arousal [B, 3], valence [B, 3] logits."""

    def __init__(self, base=None):
        super().__init__()
        self.mel, self.net = LogMel(), MN10()
        if base:
            self.net.load_state_dict(torch.load(base, map_location="cpu", weights_only=True))
        self.net.classifier[5] = nn.Identity()
        self.heads = nn.ModuleDict({k: nn.Linear(1280, len(v)) for k, v in HEADS.items()})

    def forward(self, wav, augment=None):
        mel = self.mel(wav)
        h = self.net(augment(mel) if augment else mel)
        return {k: head(h) for k, head in self.heads.items()}


class DogSound(nn.Module):
    """[B, 80000] -> AudioSet probabilities for: dog, bark, yip, howl, bow-wow, growl, whimper."""
    IDX = [74, 75, 76, 77, 78, 79, 80]

    def __init__(self, base):
        super().__init__()
        self.mel, self.net = LogMel(), MN10()
        self.net.load_state_dict(torch.load(base, map_location="cpu", weights_only=True))

    def forward(self, wav):
        return torch.sigmoid(self.net(self.mel(wav)))[:, self.IDX]


class MoodNet(nn.Module):
    """[B, 3, 224, 224] in 0..1 -> logits for the mood [B, 4] and for each sign."""

    def __init__(self, pretrained=False):
        super().__init__()
        self.net = timm.create_model("convnext_atto.d2_in1k", pretrained=pretrained, num_classes=sum(map(len, LOOKS.values())), drop_path_rate=0.1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None], False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None], False)

    def forward(self, x):
        return dict(zip(LOOKS, self.net((x - self.mean) / self.std).split([len(v) for v in LOOKS.values()], 1)))
