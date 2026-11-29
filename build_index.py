"""Build the visual search index: a fingerprint of every card's picture.

Downloads each card's TCGplayer image (cached in cache/img), runs it through the
MobileNetV2 feature model (model/features.onnx) and stores the raw fingerprints in
cache/emb.npz. Only new cards are processed on later runs.

Then it packs a compact index for the app into data/:
    data/index.bin   uint8 fingerprints (after PCA), one row per card
    data/index.json  card ids for each row, PCA mean/scale info
    data/pca.bin     float32 PCA matrix used by the app

    py build_index.py            (needs: onnxruntime numpy pillow)
"""
import hashlib
import io
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnxruntime as ort
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
IMG_DIR = os.path.join(CACHE, "img")
EMB = os.path.join(CACHE, "emb.npz")
MODEL = os.path.join(HERE, "model", "features.onnx")
DATA = os.path.join(HERE, "data")

# Card regions (fractions of the card) - the app uses the same numbers
REGIONS = {
    "full": (0.0, 0.0, 1.0, 1.0),
    "art": (0.07, 0.09, 0.86, 0.44),
}
CARD_W, CARD_H = 252, 352           # every card is first resized to this (63:88)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
PCA_DIMS = 128


def fetch(cid):
    path = os.path.join(IMG_DIR, f"{cid}.jpg")
    if os.path.exists(path):
        return cid, True
    url = f"https://tcgplayer-cdn.tcgplayer.com/product/{cid}_200w.jpg"
    for i in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "card-scanner/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                data = r.read()
            Image.open(io.BytesIO(data)).verify()
            with open(path, "wb") as f:
                f.write(data)
            return cid, True
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return cid, False
        except Exception:  # noqa: BLE001
            time.sleep(1 + i)
    return cid, False


def region_tensor(img, box):
    x, y, w, h = box
    W, H = img.size
    crop = img.crop((round(x * W), round(y * H), round((x + w) * W), round((y + h) * H)))
    crop = crop.resize((224, 224), Image.BILINEAR, reducing_gap=None)
    a = (np.asarray(crop, np.float32) / 255.0 - MEAN) / STD
    return a.transpose(2, 0, 1)


def card_image(path):
    img = Image.open(path).convert("RGB")
    return img.resize((CARD_W, CARD_H), Image.BILINEAR)


def main():
    os.makedirs(IMG_DIR, exist_ok=True)
    cards = json.load(open(os.path.join(DATA, "cards.json"), encoding="utf-8"))["cards"]
    ids = [c["id"] for c in cards]

    old = {}
    if os.path.exists(EMB):
        z = np.load(EMB)
        arrs = {r: z[r] for r in REGIONS}   # read each array once (z[r] re-reads the file every time)
        for i, cid in enumerate(z["ids"]):
            old[int(cid)] = {r: arrs[r][i] for r in REGIONS}
    todo = [cid for cid in ids if cid not in old]
    print(f"{len(ids)} cards, {len(old)} fingerprints cached, {len(todo)} to do")

    t0 = time.time()
    ok = []
    with ThreadPoolExecutor(max_workers=24) as ex:
        for n, (cid, good) in enumerate(ex.map(fetch, todo), 1):
            if good:
                ok.append(cid)
            if n % 2000 == 0:
                print(f"  downloaded {n}/{len(todo)} ({time.time() - t0:.0f}s)")
    print(f"images ready: {len(ok)} new ({len(todo) - len(ok)} have no image)")

    sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    B = 64
    for s in range(0, len(ok), B):
        batch = ok[s:s + B]
        imgs = [card_image(os.path.join(IMG_DIR, f"{c}.jpg")) for c in batch]
        for r, box in REGIONS.items():
            x = np.stack([region_tensor(im, box) for im in imgs])
            out = sess.run(None, {"input": x})[0]
            for c, v in zip(batch, out):
                old.setdefault(c, {})[r] = v.astype(np.float16)
        if (s // B) % 50 == 0:
            print(f"  fingerprinted {s + len(batch)}/{len(ok)} ({time.time() - t0:.0f}s)")

    keep = [c for c in ids if c in old and all(r in old[c] for r in REGIONS)]
    np.savez(EMB, ids=np.array(keep, np.int64), **{r: np.stack([old[c][r] for c in keep]) for r in REGIONS})
    print(f"saved {len(keep)} fingerprints -> {EMB}")
    pack(keep, {r: np.stack([old[c][r] for c in keep]).astype(np.float32) for r in REGIONS})


def l2n(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)


def pack(keep, emb):
    """PCA-reduce each region's fingerprints, concatenate, quantise to uint8."""
    mats, means, parts = [], [], []
    for r in REGIONS:
        x = l2n(emb[r])
        mu = x.mean(0)
        u, sv, vt = np.linalg.svd(x - mu, full_matrices=False)
        P = vt[:PCA_DIMS].T.astype(np.float32)            # 1280 x 128
        y = l2n((x - mu) @ P)
        mats.append(P); means.append(mu.astype(np.float32)); parts.append(y)
    y = np.concatenate(parts, 1) / np.sqrt(len(REGIONS))     # unit length overall
    scale = 127.0 / np.abs(y).max()
    q = np.clip(np.round(y * scale), -127, 127).astype(np.int8)
    q.tofile(os.path.join(DATA, "index.bin"))
    with open(os.path.join(DATA, "pca.bin"), "wb") as f:
        for P, mu in zip(mats, means):
            f.write(mu.tobytes()); f.write(P.tobytes())
    json.dump({"ids": keep, "dims": PCA_DIMS, "regions": list(REGIONS), "boxes": REGIONS,
               "feat": 1280, "scale": float(scale), "card": [CARD_W, CARD_H]},
              open(os.path.join(DATA, "index.json"), "w"), separators=(",", ":"))
    print(f"packed index: {len(keep)} x {q.shape[1]} int8 = {q.nbytes / 1e6:.1f} MB")
    write_version()


def write_version():
    """data/version.json: short content hashes, so the app can cache big files until they change."""
    def h(path):
        return hashlib.sha1(open(path, "rb").read()).hexdigest()[:12]
    v = {k: h(os.path.join(HERE, f)) for k, f in [("cards", "data/cards.json"), ("index", "data/index.bin"),
                                                  ("ids", "data/index.json"), ("pca", "data/pca.bin"),
                                                  ("model", "model/features.onnx")]}
    v["built"] = time.strftime("%Y-%m-%d")
    json.dump(v, open(os.path.join(DATA, "version.json"), "w"))
    print("version:", v)


if __name__ == "__main__":
    main()
