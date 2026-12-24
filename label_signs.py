"""Let Qwen3.5-4B write down the visible signs of each mood photo. Runs on Kaggle (2x T4), see README.

Nobody has labelled teeth, flat ears or the tail by hand, so these answers are used as training labels. They are
checked against photos labelled by eye: eval.py --signs. Output: signs.jsonl, one line per photo.
"""
import glob, io, json, os, subprocess, sys, time

MODEL, BATCH, MAX_HOURS = "Qwen/Qwen3.5-4B", 12, 2.5
SIGNS = {"mouth": ["closed", "open", "teeth"], "ears": ["up", "hanging", "flat"], "tail": ["high", "low", "hidden"],
         "posture": ["standing", "sitting", "lying"]}
ASK = """Look only at the dog's body, not at the mood or the surroundings. Choose one word for each line.
mouth: closed, open (jaw open or tongue out), teeth (lips pulled up in a snarl)
ears: up (standing up or pointing forward), hanging (loose, floppy, relaxed), flat (pressed back against the head), unclear
tail: high (above the back), low (hanging down or between the legs), hidden (not in the picture)
posture: standing, sitting, lying, unclear
Answer with exactly four lines like "mouth: closed"."""


def parse(text):
    got = dict(l.lower().split(":", 1) for l in text.splitlines() if ":" in l)
    return {k: v for k in SIGNS if (v := got.get(k, "").strip(" .*")) in SIGNS[k]}


def photos():
    """(name, bytes) of the 5-class photos and of the Dewa photos, in a mixed order so that a time limit cuts evenly"""
    import random
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    out = [("five/" + "/".join(p.split("/")[-2:]), p) for p in glob.glob("/kaggle/input/**/train_images_5_class/*/*", recursive=True)]
    root = snapshot_download("Dewa/Dog_Emotion_Dataset_v2", repo_type="dataset")
    for split in ("train", "test"):
        files = sorted(glob.glob(f"{root}/data/{split}-*"))
        ims = [im for f in files for im in pq.read_table(f, columns=["image"]).to_pydict()["image"]]
        out += [(f"{split}/{i}", im["bytes"]) for i, im in enumerate(ims)]
    random.Random(0).shuffle(out)
    return out


def worker(rank, n):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    todo = photos()[rank::n]
    proc = AutoProcessor.from_pretrained(MODEL); proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.float16, device_map="cuda").eval()
    text = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ASK}]}],
                                    add_generation_prompt=True, enable_thinking=False, tokenize=False)
    start = time.time()
    with open(f"signs_{rank}.jsonl", "w") as f:
        for i in range(0, len(todo), BATCH):
            if time.time() - start > MAX_HOURS * 3600:
                break
            names, ims = [], []
            for name, src in todo[i:i + BATCH]:
                try:
                    im = Image.open(io.BytesIO(src) if isinstance(src, bytes) else src).convert("RGB")
                except OSError:
                    continue
                im.thumbnail((448, 448)); names.append(name); ims.append(im)
            if not ims:
                continue
            x = proc(text=[text] * len(ims), images=ims, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                y = model.generate(**x, max_new_tokens=32, do_sample=False)
            for name, t in zip(names, proc.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)):
                f.write(json.dumps({"photo": name, **parse(t), "raw": t}) + "\n")
            f.flush()
            if i // BATCH in (4, 50) or i // BATCH % 200 == 0:
                s = (time.time() - start) / (i + BATCH)
                print(f"gpu {rank}: {i + BATCH}/{len(todo)}, {s:.2f} s per photo, {s * len(todo) / 60:.0f} min in total", repr(t), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1].isdigit():
        worker(int(sys.argv[1]), int(sys.argv[2]))
    else:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "accelerate"], check=True)
        # a Kaggle script has no file name to start again, so write it out first
        src = open(__file__).read() if "__file__" in globals() else In[-1]  # noqa: F821
        open("worker.py", "w").write(src)
        ps = [subprocess.Popen([sys.executable, "worker.py", str(r), "2"], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(r)}) for r in range(2)]
        codes = [p.wait() for p in ps]
        with open("signs.jsonl", "w") as f:
            for r in range(2):
                f.write(open(f"signs_{r}.jsonl").read())
        assert not any(codes), codes
