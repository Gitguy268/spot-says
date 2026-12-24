"""Turn the downloads in raw/ into data/*.npz. python data.py"""
import csv, io, json, re, zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from models import ACTIVITY, AROUSAL, MOOD, SIGNS, VALENCE, SR, WIN, DogSound

RAW, OUT = Path("raw"), Path("data")


def activity(name):
    n = re.sub(r"\s+", " ", name.strip().lower())
    if n not in ACTIVITY:
        raise ValueError(f"unknown activity {name!r}")
    return ACTIVITY.index(n)


def rows(path):
    return list(csv.DictReader(open(path, newline="")))


def pcm(data):
    x, sr = sf.read(data, dtype="int16", always_2d=True)
    x = x.mean(1).astype(np.int16)
    if sr != SR:
        import torchaudio.functional as AF
        x = (AF.resample(torch.from_numpy(x / 32768.0).float(), sr, SR).clamp(-1, 1) * 32767).short().numpy()
    return x


def load_audio():
    clips, meta = [], []  # meta: source split, activity, arousal, valence (-1 = no label)
    for split, zips, labels in (("train", ("split1", "split2"), "train_label"), ("test", ("valid_audios",), "valid_labels")):
        want = {r["audio_id"]: activity(r["activity"]) for r in rows(RAW / f"act/{labels}.csv")}
        for z in zips:
            zf = zipfile.ZipFile(RAW / f"act/{z}.zip")
            for n in zf.namelist():
                if n.endswith(".wav") and not n.startswith("__MACOSX"):
                    clips.append(pcm(io.BytesIO(zf.read(n))))
                    meta.append((split, want.pop(Path(n).stem), -1, -1))
        assert not want, f"{len(want)} labels without audio"
    for dog in ("husky", "shiba"):
        for part, split in (("train", "train"), ("validation", "dev"), ("test", "test")):
            f = RAW / "emo" / (f"gh_{dog}_test_labels.csv" if part == "test" else f"{dog}_{part}_labels.csv")
            for r in rows(f):
                clips.append(pcm(str(RAW / f"emo/{part}/{dog}/{r['audio_id']}.wav")))
                meta.append((split, -1, AROUSAL.index(r["arousal"].lower()), VALENCE.index(r["valence"].lower())))
    return clips, meta


def windows(x):
    """5 s windows, 2.5 s apart; a short clip is centred in silence. app.js does the same."""
    if len(x) <= WIN:
        pad = WIN - len(x)
        return np.pad(x, (pad // 2, pad - pad // 2))[None]
    starts = list(range(0, len(x) - WIN, WIN // 2)) + [len(x) - WIN]
    return np.stack([x[s:s + WIN] for s in starts])


@torch.no_grad()
def embeddings(clips, device="mps"):
    net = DogSound(RAW / "mn10_as.pt").eval().to(device)
    out = []
    for i in range(0, len(clips), 64):
        x = np.stack([windows(c)[0] for c in clips[i:i + 64]]).astype(np.float32) / 32768
        out.append(net.net.embed(net.mel(torch.from_numpy(x).to(device))).cpu())
    e = torch.cat(out)
    return torch.nn.functional.normalize(e - e.mean(0), dim=1).numpy()


def groups(emb, threshold):
    """Clips connected by near-identical embeddings get the same group number."""
    a, b = [], []
    for i in range(0, len(emb), 1000):
        r, c = np.nonzero(emb[i:i + 1000] @ emb.T > threshold)
        a.append(r + i); b.append(c)
    a, b = np.concatenate(a), np.concatenate(b)
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(emb),) * 2))[1]


def square(src):
    """Centre square at 256 px of an image file or its bytes."""
    im = Image.open(io.BytesIO(src) if isinstance(src, bytes) else src).convert("RGB")
    s = min(im.size); l, u = (im.width - s) // 2, (im.height - s) // 2
    return np.asarray(im.crop((l, u, l + s, u + s)).resize((256, 256), Image.BICUBIC))


def images(split):
    t = pq.read_table(RAW / f"mood/{split}.parquet").to_pydict()
    return np.stack([square(im["bytes"]) for im in t["image"]]), np.array(t["label"])


def face_signs(points, size):
    """DogFLW's 46 points -> {mouth, ears}, or None when part of the face falls outside the centre square."""
    p = np.array(points, float); s = min(size); lo = (np.array(size) - s) / 2
    if ((p < lo) | (p > lo + s)).any(1).mean() > 0.1:
        return None
    up = p[[14, 15]].mean(0) - p[32]; up /= np.linalg.norm(up) + 1e-6  # from the nose to the forehead
    eyes = np.linalg.norm(p[[16, 18, 20, 22]].mean(0) - p[[17, 19, 21, 23]].mean(0)) + 1e-6
    gap = np.linalg.norm(p[45] - p[38]) / eyes; tips = (p[[6, 7]] - p[[0, 1]]) @ up / eyes
    return {"mouth": "closed" if gap < 0.15 else "open" if gap > 0.3 else None,
            "ears": "up" if (tips > 0.2).all() else "hanging" if (tips < -0.2).all() else None}


def more_photos():
    """(name, file, mood or None, signs) from the three extra photo sets"""
    from random import Random
    out = []
    for f in sorted((RAW / "five/train_images_5_class").glob("*/[!.]*")):
        mood = {"angry": "angry", "frown": "sad", "happy": "happy", "relax": "relaxed"}.get(f.parent.name)  # "alert" is no mood
        out.append((f"five/{f.parent.name}/{f.name}", f, mood, {}))
    for f in sorted((RAW / "flw/DogFLW").glob("*/labels/[!.]*.json")):
        im = f.parent.parent / "images" / f"{f.stem}.png"
        if signs := face_signs(json.load(open(f))["landmarks"], Image.open(im).size):
            out.append((f"flw/{f.stem}", im, None, signs))
    pose = {}
    for f in sorted((RAW / "pose/labels").glob("[!.]*.csv")):
        for r in rows(f):
            pose.setdefault(r["label"], []).append((f"pose/{Path(r['id']).stem}", RAW / "pose/images" / f.stem / r["id"], None, {"posture": r["label"]}))
    for k in SIGNS["posture"]:
        out += Random(0).sample(pose[k], 3000)  # as many of each
    return out


def save_more_photos():
    items = more_photos()
    x = np.lib.format.open_memmap(OUT / "more.npy", "w+", np.uint8, (len(items), 256, 256, 3))
    with ProcessPoolExecutor(8) as pool:
        for i, im in enumerate(pool.map(square, [f for _, f, _, _ in items], chunksize=32)):
            x[i] = im
    signs = [[SIGNS[k].index(s[k]) if s.get(k) else -1 for k in SIGNS] for *_, s in items]
    np.savez(OUT / "more.npz", name=np.array([n for n, *_ in items]), mood=np.array([MOOD.index(m) if m else -1 for _, _, m, _ in items]), signs=np.array(signs))
    print(len(items), "more photos", {k: np.bincount(np.array(signs)[:, i] + 1) for i, k in enumerate(SIGNS)}, "(first number: no label)")


@torch.no_grad()
def photo_embeddings(x, device="mps"):
    import timm
    from timm.data import IMAGENET_DEFAULT_MEAN as M, IMAGENET_DEFAULT_STD as S
    net = timm.create_model("convnext_atto.d2_in1k", pretrained=True, num_classes=0).eval().to(device)
    m, s = (torch.tensor(v, device=device)[None, :, None, None] for v in (M, S))
    out = [net((torch.from_numpy(np.ascontiguousarray(x[i:i + 64, 16:240, 16:240])).to(device).permute(0, 3, 1, 2).float() / 255 - m) / s).cpu()
           for i in range(0, len(x), 64)]
    return torch.nn.functional.normalize(torch.cat(out), dim=1).numpy()


def photo_copies(train, test):
    """True for test photos that are an edited copy (rotated, mirrored, recoloured) of a training photo: the ten most
    similar training photos are compared on matching key points that fit one rotation, scale and shift."""
    import cv2
    sim = photo_embeddings(test) @ photo_embeddings(train).T
    near = np.argpartition(-sim, 10, axis=1)[:, :10]
    sift = lambda x: cv2.SIFT_create(300).detectAndCompute(cv2.cvtColor(np.ascontiguousarray(x), cv2.COLOR_RGB2GRAY), None)

    def copied(i):
        match = cv2.BFMatcher()
        views = [sift(test[i]), sift(test[i][:, ::-1])]
        for j in near[i]:
            kt, dt = keys[j]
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
        used = np.unique(near); keys = dict(zip(used, pool.map(lambda j: sift(train[j]), used)))
        return np.array(list(pool.map(copied, range(len(test)))))


def split_more_photos(seed=0):
    """Adds a split to more.npz. Photos that look alike stay together, and copies of the mood test photos are left out."""
    m = dict(np.load(OUT / "more.npz")); x = np.load(OUT / "more.npy", mmap_mode="r")
    name, rng = m["name"], np.random.default_rng(seed)
    g = groups(photo_embeddings(x), 0.9)
    r = rng.permutation(g.max() + 1)[g] / (g.max() + 1)  # one random number for each group
    five = np.char.startswith(name, "five/"); split = np.where(r < 0.1, "dev", "train").astype("U5")
    split[five & (r > 0.85)] = "test"
    checked = np.isin(name, [row["photo"] for row in rows(Path("test/signs.csv"))])
    split[np.isin(g, g[checked])] = "none"; split[checked] = "check"
    old, test = (np.load(OUT / f"mood_{s}.npz")["x"] for s in ("train", "test"))

    def drop(where, seen):
        i = np.where(five & where)[0]; split[i[photo_copies(seen, x[i])]] = "none"

    drop(split == "test", old)  # 1.0 was trained on these
    drop((split == "train") | (split == "dev"), np.concatenate([test, x[(split == "test") | (split == "check")]]))
    np.savez(OUT / "more.npz", **{**m, "split": split})
    print(len(np.unique(g)), "groups", {str(s): int((split == s).sum()) for s in np.unique(split)})


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    save_more_photos()
    clips, meta = load_audio()
    emb = embeddings(clips)
    np.savez(OUT / "audio.npz", pcm=np.concatenate(clips), length=np.array([len(c) for c in clips]), emb=emb,
             split=np.array([m[0] for m in meta]), y=np.array([m[1:] for m in meta]))
    for s in ("train", "test"):
        x, y = images(s)
        np.savez(OUT / f"mood_{s}.npz", x=x, y=y)
        print(s, x.shape, np.bincount(y))
    split_more_photos()
    print(len(clips), "clips")
