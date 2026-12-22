"""Score both models on the official test sets and write results.json.

python eval.py [--split dev]   (dev = held-back training data, for choosing settings)
Temperatures are always fitted on dev.
"""
import argparse, json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import confusion_matrix, f1_score

from models import HEADS, MOOD
from train import Barks, Moods, make

LABELS = {**HEADS, "mood": MOOD}


def softmax(l, t=1.0):
    e = np.exp((l - l.max(1, keepdims=True)) / t)
    return e / e.sum(1, keepdims=True)


def temperature(l, y):
    return float(minimize_scalar(lambda t: -np.log(softmax(l, t)[np.arange(len(y)), y] + 1e-9).mean(), bounds=(0.2, 5), method="bounded").x)


def ece(p, y, bins=10):
    c, ok = p.max(1), p.argmax(1) == y
    b = np.minimum((c * bins).astype(int), bins - 1)
    return float(sum(abs(c[b == i].mean() - ok[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()))


def interval(y, pred, n=1000):
    """95% bootstrap interval of macro-F1"""
    r = np.random.default_rng(0)
    s = [f1_score(y[i], pred[i], average="macro") for i in (r.integers(len(y), size=len(y)) for _ in range(n))]
    return [round(float(v), 3) for v in np.percentile(s, [2.5, 97.5])]


def report(l, y, t):
    p = softmax(l, t); pred = p.argmax(1)
    return {"n": len(y), "macro_f1": round(float(f1_score(y, pred, average="macro")), 3), "ci95": interval(y, pred),
            "accuracy": round(float((pred == y).mean()), 3), "most_common_class": round(float(np.bincount(y).max() / len(y)), 3),
            "ece": round(ece(p, y), 3), "confusion": confusion_matrix(y, pred, labels=range(l.shape[1])).tolist()}


def photo_copies(train, test, device):
    """True for test photos that are an edited copy (rotated, mirrored, recoloured) of a training photo: the ten most
    similar training photos are compared on matching key points that fit one rotation, scale and shift."""
    net = make("mood")  # ImageNet weights, before any mood training
    net.net.reset_classifier(0); net.eval().to(device)

    @torch.no_grad()
    def embed(x):
        x = torch.from_numpy(x[:, 16:240, 16:240]).permute(0, 3, 1, 2)
        return torch.nn.functional.normalize(torch.cat([net(b.to(device).float() / 255).cpu() for b in x.split(64)]), dim=1)

    near = (embed(test) @ embed(train).T).topk(10).indices.numpy()

    def copied(i):
        sift, match = cv2.SIFT_create(300), cv2.BFMatcher()
        views = [sift.detectAndCompute(cv2.cvtColor(v, cv2.COLOR_RGB2GRAY), None) for v in (test[i], test[i][:, ::-1].copy())]
        for j in near[i]:
            kt, dt = sift.detectAndCompute(cv2.cvtColor(train[j], cv2.COLOR_RGB2GRAY), None)
            for kv, dv in views:
                if dt is None or dv is None or len(dt) < 2 or len(dv) < 2:
                    continue
                m = [p[0] for p in match.knnMatch(dv, dt, k=2) if p[0].distance < 0.75 * p[1].distance]
                if len(m) >= 12:
                    src, dst = np.float32([kv[p.queryIdx].pt for p in m]), np.float32([kt[p.trainIdx].pt for p in m])
                    _, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=4)
                    if inliers is not None and inliers.sum() >= 12:
                        return True
        return False

    with ThreadPoolExecutor(6) as pool:
        return np.array(list(pool.map(copied, range(len(test)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    res = {"temperature": {}, "scores": {}}
    for kind, data in (("bark", Barks()), ("mood", Moods())):
        model = make(kind, pretrained=False)
        model.load_state_dict(torch.load(f"runs/{kind}/best.pt", map_location="cpu", weights_only=True))
        model.eval().to(a.device)
        dev, pred = data.predict(model, "dev", a.device), data.predict(model, a.split, a.device)
        for h, (l, y, idx) in pred.items():
            t = res["temperature"][h] = round(temperature(*dev[h][:2]), 3)
            res["scores"][h] = report(l, y, t)
            if h == "activity" and a.split == "test":
                d = np.load("data/audio.npz"); emb = d["emb"]
                near = (emb[idx] @ emb[(d["split"] == "train") & (data.y[:, 0] >= 0)].T).max(1) > 0.9
                res["scores"]["activity_without_near_duplicates"] = report(l[~near], y[~near], t)
            if h == "mood" and a.split == "test":
                copy = photo_copies(data.sets["train"][0], data.sets["test"][0], a.device)
                res["scores"]["mood_without_copies"] = report(l[~copy], y[~copy], t)
    if a.split == "test":
        json.dump(res, open("results.json", "w"), indent=1)
    for h, s in res["scores"].items():
        print(h, {k: v for k, v in s.items() if k != "confusion"}, "T", res["temperature"].get(h))
        print(np.array(s["confusion"]))


if __name__ == "__main__":
    main()
