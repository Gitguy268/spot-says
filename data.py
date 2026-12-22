"""Turn the downloads in raw/ into data/*.npz. python data.py"""
import csv, io, re, zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from models import ACTIVITY, AROUSAL, VALENCE, SR, WIN, DogSound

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


def images(split):
    t = pq.read_table(RAW / f"mood/{split}.parquet").to_pydict()
    x = np.empty((len(t["label"]), 256, 256, 3), np.uint8)
    for i, im in enumerate(t["image"]):
        im = Image.open(io.BytesIO(im["bytes"])).convert("RGB")
        s = min(im.size); l, u = (im.width - s) // 2, (im.height - s) // 2
        x[i] = im.crop((l, u, l + s, u + s)).resize((256, 256), Image.BICUBIC)
    return x, np.array(t["label"])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    clips, meta = load_audio()
    emb = embeddings(clips)
    np.savez(OUT / "audio.npz", pcm=np.concatenate(clips), length=np.array([len(c) for c in clips]), emb=emb,
             split=np.array([m[0] for m in meta]), y=np.array([m[1:] for m in meta]))
    for s in ("train", "test"):
        x, y = images(s)
        np.savez(OUT / f"mood_{s}.npz", x=x, y=y)
        print(s, x.shape, np.bincount(y))
    print(len(clips), "clips")
