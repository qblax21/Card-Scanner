"""Measure how often the visual index finds the exact card from a realistic, messy photo.

Queries are higher-resolution TCGplayer images (400w, a different file from the
200w ones in the index) put through phone-photo damage: tilt/perspective, off-centre
placement in a binder pocket, blur, colour cast, glare blobs, sleeve haze, noise and
JPEG compression. Then the same steps the app uses: crop the card from the padded
pocket image, fingerprint, search all cards.

    .venv/Scripts/python tools/eval_index.py [n_queries] [seed] [level]
"""
import io
import json
import os
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import build_index as bi  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1
LEVEL = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0   # damage strength
QDIR = os.path.join(bi.CACHE, "q")
PAD = 0.035
VARIANT = ("Miscellaneous", "Prize Pack", "World Championship", "Trainer Kit", "Deck Exclusives",
           "Blister Exclusives", "League", "Championship", "Battle Academy", "Jumbo")


def get_q(cid):
    p = os.path.join(QDIR, f"{cid}.jpg")
    if not os.path.exists(p):
        try:
            with urllib.request.urlopen(f"https://tcgplayer-cdn.tcgplayer.com/product/{cid}_400w.jpg", timeout=20) as r:
                open(p, "wb").write(r.read())
        except Exception:  # noqa: BLE001
            return None
    return p


def find_coeffs(src, dst):
    """Perspective coefficients mapping dst quad -> src quad (PIL convention)."""
    A, B = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); B.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); B.append(v)
    return np.linalg.solve(np.array(A, float), np.array(B, float)).tolist()


def damage(card, rnd, L):
    """Return a padded pocket image (like the app's warped page cell) with the card inside."""
    card = card.convert("RGB")
    CW, CH = 630, 880                                   # cell size used by the app
    W, H = round(CW * (1 + 2 * PAD)), round(CH * (1 + 2 * PAD))
    bg = tuple(int(v) for v in rnd.choice([(40, 40, 46), (220, 220, 225), (25, 25, 25), (180, 170, 150)]))
    cell = Image.new("RGB", (W, H), bg)
    # card slightly smaller/larger than the pocket, shifted, rotated, perspective
    s = 1 + rnd.uniform(-0.05, 0.02) * L
    cw, ch = CW * s, CH * s
    cx, cy = W / 2 + rnd.uniform(-0.03, 0.03) * CW * L, H / 2 + rnd.uniform(-0.03, 0.03) * CH * L
    ang = np.radians(rnd.uniform(-3, 3) * L)
    corners = []
    for dx, dy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
        x, y = dx * cw / 2, dy * ch / 2
        x, y = x * np.cos(ang) - y * np.sin(ang), x * np.sin(ang) + y * np.cos(ang)
        x += rnd.uniform(-0.02, 0.02) * CW * L; y += rnd.uniform(-0.02, 0.02) * CH * L
        corners.append((cx + x, cy + y))
    big = card.resize((CW, CH), Image.BICUBIC)
    coeffs = find_coeffs([(0, 0), (CW, 0), (CW, CH), (0, CH)], corners)
    warped = big.transform((W, H), Image.PERSPECTIVE, coeffs, Image.BICUBIC)
    mask = Image.new("L", (CW, CH), 255).transform((W, H), Image.PERSPECTIVE, coeffs, Image.BICUBIC)
    cell.paste(warped, (0, 0), mask)
    # lighting: brightness, contrast, colour cast
    cell = ImageEnhance.Brightness(cell).enhance(1 + rnd.uniform(-0.3, 0.25) * L)
    cell = ImageEnhance.Contrast(cell).enhance(1 + rnd.uniform(-0.3, 0.2) * L)
    a = np.asarray(cell, np.float32)
    a *= np.array([1 + rnd.uniform(-0.12, 0.12) * L for _ in range(3)], np.float32)
    # sleeve haze
    haze = rnd.uniform(0, 0.15) * L
    a = a * (1 - haze) + 255 * haze
    # glare blobs
    for _ in range(rnd.choice([0, 1, 1, 2])):
        gx, gy = rnd.uniform(0, W), rnd.uniform(0, H)
        r = rnd.uniform(0.08, 0.25) * W
        yy, xx = np.mgrid[0:H, 0:W]
        g = np.exp(-(((xx - gx) / r) ** 2 + ((yy - gy) / (r * rnd.uniform(0.4, 1.5))) ** 2))
        a = a + (255 - a) * (g * rnd.uniform(0.3, 0.75) * L)[..., None]
    a += np.random.default_rng(rnd.randint(0, 1 << 30)).normal(0, 6 * L, a.shape)
    cell = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    cell = cell.filter(ImageFilter.GaussianBlur(rnd.uniform(0, 1.6) * L))
    # phone resolution: a card in a 3x3 page shot is ~350-750px tall
    k = rnd.uniform(350, 750) / H
    cell = cell.resize((round(W * k), round(H * k)), Image.BILINEAR)
    buf = io.BytesIO(); cell.save(buf, "JPEG", quality=rnd.randint(45, 85))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB").resize((W, H), Image.BILINEAR)


def load_index():
    meta = json.load(open(os.path.join(bi.DATA, "index.json")))
    q = np.fromfile(os.path.join(bi.DATA, "index.bin"), np.int8).reshape(len(meta["ids"]), -1).astype(np.float32)
    raw = np.fromfile(os.path.join(bi.DATA, "pca.bin"), np.float32)
    mats, off, F, D = [], 0, meta["feat"], meta["dims"]
    for _ in meta["regions"]:
        mu = raw[off:off + F]; off += F
        P = raw[off:off + F * D].reshape(F, D); off += F * D
        mats.append((mu, P))
    return meta, q / np.linalg.norm(q, axis=1, keepdims=True), mats


def query_vec(sess, cell, mats, meta):
    W, H = cell.size
    ix, iy = W * PAD / (1 + 2 * PAD), H * PAD / (1 + 2 * PAD)
    card = cell.crop((round(ix), round(iy), round(W - ix), round(H - iy))).resize(tuple(meta["card"]), Image.BILINEAR)
    parts = []
    for r, (mu, P) in zip(meta["regions"], mats):
        x = sess.run(None, {"input": bi.region_tensor(card, meta["boxes"][r])[None]})[0][0]
        x = x / np.linalg.norm(x)
        y = (x - mu) @ P
        parts.append(y / np.linalg.norm(y))
    v = np.concatenate(parts)
    return v / np.linalg.norm(v)


def main():
    os.makedirs(QDIR, exist_ok=True)
    cards = json.load(open(os.path.join(bi.DATA, "cards.json"), encoding="utf-8"))
    sets = cards["sets"]
    byid = {c["id"]: c for c in cards["cards"]}
    meta, X, mats = load_index()
    ids = np.array(meta["ids"])
    # same rule as the app: 4*sim - penalty  ->  sim - penalty/4
    def penalty(c):
        n = c["n"].split(" - ")[0] if " - " in c["n"] and "/" in c["n"].split(" - ")[-1] else c["n"]
        p = 0.15 if ("(" in n or "[" in n) else 0
        sn = sets[str(c["g"])]["name"]
        p += 0.35 if any(v in sn for v in VARIANT) else (0.1 if ("Promo" in sn or "Deck" in sn) else 0)
        return p / 4
    pen = np.array([penalty(byid[i]) for i in ids], np.float32)
    rnd = random.Random(SEED)
    pool = [i for i in meta["ids"] if not any(v in sets[str(byid[i]["g"])]["name"] for v in VARIANT) and "(" not in byid[i]["n"]]
    sample = rnd.sample(pool, N)
    with ThreadPoolExecutor(16) as ex:
        paths = dict(zip(sample, ex.map(get_q, sample)))
    sess = ort.InferenceSession(bi.MODEL, providers=["CPUExecutionProvider"])
    # "same artwork" groups: identical-picture reprints can't be told apart by eye
    top1 = art1 = top5 = n = 0
    fails = []
    for cid in sample:
        if not paths[cid]:
            continue
        cell = damage(Image.open(paths[cid]), rnd, LEVEL)
        v = query_vec(sess, cell, mats, meta)
        sims = X @ v - pen
        order = np.argsort(-sims)[:5]
        got = ids[order]
        n += 1
        top1 += got[0] == cid
        top5 += cid in got
        same_art = byid[int(got[0])]["n"].split(" - ")[0].split(" (")[0] == byid[cid]["n"].split(" - ")[0].split(" (")[0] and \
            (X[order[0]] @ X[list(ids).index(cid)]) > 0.97
        art1 += (got[0] == cid) or same_art
        if got[0] != cid and len(fails) < 12:
            g = byid[int(got[0])]
            fails.append(f"{byid[cid]['n']} {byid[cid]['num']} ({sets[str(byid[cid]['g'])]['name']}) -> {g['n']} {g['num']} ({sets[str(g['g'])]['name']}) sim={sims[order[0]]:.3f} vs {sims[list(ids).index(cid)]:.3f}")
    print(f"queries={n} level={LEVEL}  exact top1={top1 / n:.1%}  same-art top1={art1 / n:.1%}  in top5={top5 / n:.1%}")
    for f in fails:
        print("  miss:", f)


if __name__ == "__main__":
    main()
