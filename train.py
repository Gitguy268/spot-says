"""Train one of the two models on the Mac GPU.

python train.py bark --out runs/bark --steps 2000 --lr 1.5e-4 [--resume]
python train.py mood --out runs/mood --steps 1500
Model selection uses held-back training data only; eval.py scores the official test sets.
"""
import argparse, json, os, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from data import groups, windows
from models import HEADS, WIN, BarkNet, MoodNet


class Barks:
    heads = list(HEADS)

    def __init__(self, seed=0):
        d = np.load("data/audio.npz")
        self.pcm, self.y = d["pcm"], d["y"]
        self.off = np.r_[0, np.cumsum(d["length"])]
        split, act = d["split"].copy(), self.y[:, 0] >= 0
        # activity has no official dev set: hold back 10% of the groups of near-identical clips
        tr = np.where((split == "train") & act)[0]
        g = groups(d["emb"][tr], 0.9)
        held = np.random.default_rng(seed).permutation(g.max() + 1)[: (g.max() + 1) // 10]
        split[tr[np.isin(g, held)]] = "dev"
        self.split = split
        self.tr = [np.where((split == "train") & act)[0], np.where((split == "train") & ~act)[0]]

    def clip(self, i):
        x = self.pcm[self.off[i]:self.off[i + 1]].astype(np.float32) / 32768
        return x * min(100, 0.7 / (np.abs(x).max() + 1e-6))  # same peak level as app.js, so phone volume does not matter

    def batch(self, rng, n):
        """3 activity clips for each emotion clip, at a random place in 5 s with gain change and a noise floor."""
        idx = np.r_[rng.choice(self.tr[0], n * 3 // 4), rng.choice(self.tr[1], n // 4)]
        x = np.zeros((n, WIN), np.float32)
        for row, i in zip(x, idx):
            c = self.clip(i)
            if len(c) > WIN:
                s = rng.integers(len(c) - WIN + 1); c = c[s:s + WIN]
            s = rng.integers(WIN - len(c) + 1)
            row[s:s + len(c)] = c
            if rng.random() < 0.5:  # real recordings have a noise floor where the padding is
                row += rng.standard_normal(WIN, np.float32) * (np.abs(c).max() + 1e-4) * 10 ** rng.uniform(-3.5, -1.5)
            row *= 10 ** rng.uniform(-0.6, 0.15)
        return torch.from_numpy(x.clip(-1, 1)), torch.from_numpy(self.y[idx])

    @staticmethod
    def spec_mask(mel):
        mel = mel.clone()
        for m in mel:
            f, t = np.random.randint(0, 16), np.random.randint(0, 50)
            a, b = np.random.randint(0, 128 - f), np.random.randint(0, mel.shape[3] - t)
            m[:, a:a + f] = 0; m[:, :, b:b + t] = 0
        return mel

    def loss(self, model, x, y, weights):
        lam = float(np.random.beta(0.3, 0.3)); perm = torch.randperm(len(x), device=x.device)
        out = model(lam * x + (1 - lam) * x[perm], self.spec_mask)
        total = 0
        for k, h in enumerate(self.heads):
            for t, w in ((y[:, k], lam), (y[perm, k], 1 - lam)):
                if (t >= 0).any():
                    total = total + w * F.cross_entropy(out[h], t, weight=weights[k], ignore_index=-1, label_smoothing=0.1)
        return total

    @torch.no_grad()
    def predict(self, model, split, device):
        """Mean window logits per clip -> {head: (logits, labels)}"""
        idx = np.where(self.split == split)[0]
        ws = [windows(self.clip(i)) for i in idx]
        own = np.repeat(np.arange(len(idx)), [len(w) for w in ws]); x = np.concatenate(ws)
        out = [model(torch.from_numpy(x[i:i + 64]).to(device)) for i in range(0, len(x), 64)]
        res = {}
        for k, h in enumerate(self.heads):
            l = torch.cat([o[h].float().cpu() for o in out]).numpy()
            m = np.stack([np.bincount(own, l[:, c]) for c in range(l.shape[1])], 1) / np.bincount(own)[:, None]
            keep = self.y[idx, k] >= 0
            res[h] = (m[keep], self.y[idx, k][keep], idx[keep])
        return res

    def counts(self):
        return [np.bincount(self.y[self.split == "train", k][self.y[self.split == "train", k] >= 0]) for k in range(3)]


class Moods:
    heads = ["mood"]

    def __init__(self, seed=0):
        a, b = np.load("data/mood_train.npz"), np.load("data/mood_test.npz")
        p = np.random.default_rng(seed).permutation(len(a["y"])); n = len(p) // 10
        ax, ay = a["x"], a["y"]
        self.sets = {"dev": (ax[p[:n]], ay[p[:n]]), "train": (ax[p[n:]], ay[p[n:]]), "test": (b["x"], b["y"])}

    def batch(self, rng, n):
        x, y = self.sets["train"]
        idx = rng.integers(len(y), size=n)
        return torch.from_numpy(x[idx]).permute(0, 3, 1, 2), torch.from_numpy(y[idx])

    def loss(self, model, x, y, weights):
        n = len(x); x = x.float() / 255
        s = torch.empty(n, device=x.device).uniform_(0.6, 1.0); flip = torch.randint(0, 2, (n,), device=x.device) * 2 - 1
        rot = torch.empty(n, device=x.device).uniform_(-0.2, 0.2)
        tx, ty = ((torch.rand(2, n, device=x.device) * 2 - 1) * (1 - s))
        theta = torch.stack([torch.stack([s * rot.cos() * flip, -s * rot.sin(), tx], 1),
                             torch.stack([s * rot.sin() * flip, s * rot.cos(), ty], 1)], 1)
        x = F.grid_sample(x, F.affine_grid(theta, (n, 3, 224, 224), align_corners=False), align_corners=False, padding_mode="reflection")
        # brightness, contrast and saturation: dark coats must not decide the mood
        b, c, g = (torch.empty(3, n, 1, 1, 1, device=x.device).uniform_(-0.4, 0.4)).exp()
        x = x * b
        x = (x - x.mean((1, 2, 3), keepdim=True)) * c + x.mean((1, 2, 3), keepdim=True)
        x = ((x - x.mean(1, keepdim=True)) * g + x.mean(1, keepdim=True)).clamp(0, 1)
        lam = float(np.random.beta(0.2, 0.2)); perm = torch.randperm(n, device=x.device)
        out = model(lam * x + (1 - lam) * x[perm])
        ce = lambda t: F.cross_entropy(out, t, label_smoothing=0.1)
        return lam * ce(y) + (1 - lam) * ce(y[perm])

    @torch.no_grad()
    def predict(self, model, split, device):
        x, y = self.sets[split]
        x = torch.from_numpy(x[:, 16:240, 16:240]).permute(0, 3, 1, 2)
        l = torch.cat([model(b.to(device).float() / 255).float().cpu() for b in x.split(64)]).numpy()
        return {"mood": (l, y, np.arange(len(y)))}

    def counts(self):
        return [np.bincount(self.sets["train"][1])]


def make(kind, pretrained=True):
    if kind == "bark":
        return BarkNet("raw/mn10_as.pt" if pretrained else None)
    return MoodNet(pretrained)


def scores(pred):
    return {h: round(float(f1_score(y, l.argmax(1), average="macro")), 4) for h, (l, y, _) in pred.items()}


def save(path, obj):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["bark", "mood"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--max-hours", type=float, default=6)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0); np.random.seed(0)
    data = Barks() if a.kind == "bark" else Moods()
    model = make(a.kind).to(a.device)
    weights = [torch.tensor((c.sum() / len(c) / c) ** 0.5, dtype=torch.float32, device=a.device) for c in data.counts()]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + np.cos(np.pi * min(1, s / a.steps))))
    # averaged weights: the emotion heads have 1,000 clips and jump around between checkpoints
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.995), use_buffers=True)
    step, best = 0, -1.0
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)  # our own file; scheduler state holds numpy numbers
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, best = ck["step"], ck["best"]
    rng = np.random.default_rng(step)
    start = mark = time.time(); running = []
    model.train()
    while step < a.steps and time.time() - start < a.max_hours * 3600:
        x, y = data.batch(rng, a.batch)
        loss = data.loss(model, x.to(a.device), y.to(a.device), weights)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); ema.update_parameters(model); step += 1
        running.append(loss.detach())
        if step == 100:
            float(loss); r = (time.time() - start) / 100
            print(f"{r:.3f} s/step, about {r * a.steps / 60:.0f} min for {a.steps} steps", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            ema.eval(); s = scores(data.predict(ema.module, "dev", a.device))
            mean = float(np.mean(list(s.values())))
            row = {"step": step, "loss": round(torch.stack(running).mean().item(), 4), "dev": s, "mean": round(mean, 4), "s": round(time.time() - mark)}
            print(json.dumps(row), flush=True)
            open(out / "log.jsonl", "a").write(json.dumps(row) + "\n")
            running, mark = [], time.time()
            if mean > best:
                best = mean; save(out / "best.pt", ema.module.state_dict())
            save(out / "last.pt", {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "best": best})
    print("best dev", round(best, 4))


if __name__ == "__main__":
    main()
