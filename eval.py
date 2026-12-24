"""Score both models on the official test sets and write results.json.

python eval.py [--split dev]   (dev = held-back training data, for choosing settings)
Temperatures are always fitted on dev.
"""
import argparse, json

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import confusion_matrix, f1_score

from data import photo_copies
from models import HEADS, LOOKS
from train import Barks, Moods, make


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


def signs_by_eye(pred):
    """Scores on the photos in test/signs.csv. A sign goes on the page from 0.70 balanced accuracy, and only the answers
    that occur at least 10 times there count, because fewer say nothing."""
    out = {}
    for h, (l, y, _) in pred.items():
        n = np.bincount(y, minlength=l.shape[1]); use = np.where(n >= 10)[0]; keep = np.isin(y, use)
        recall = [float((l[y == c].argmax(1) == c).mean()) for c in use]
        out[h] = {"n": int(keep.sum()), "recall": {LOOKS[h][c]: round(r, 2) for c, r in zip(use, recall)},
                  "balanced_accuracy": round(float(np.mean(recall)), 3), "too_few": [LOOKS[h][c] for c in range(l.shape[1]) if n[c] < 10]}
    return out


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
                x, _, i, _ = data.parts[0]
                copy = photo_copies(x[i], data.sets["test"][0][0])
                res["scores"]["mood_without_copies"] = report(l[~copy], y[~copy], t)
                res["scores"]["mood_other_source"] = report(*data.predict(model, "test2", a.device)["mood"][:2], t)
        if kind == "mood":
            for h, d in dev.items():
                res["temperature"][h] = round(temperature(*d[:2]), 3)
            res["signs"] = signs_by_eye(data.predict(model, "check", a.device))
    if a.split == "test":
        json.dump(res, open("results.json", "w"), indent=1)
    for h, s in res["scores"].items():
        print(h, {k: v for k, v in s.items() if k != "confusion"}, "T", res["temperature"].get(h))
        print(np.array(s["confusion"]))
    print(json.dumps(res["signs"], indent=1))


if __name__ == "__main__":
    main()
