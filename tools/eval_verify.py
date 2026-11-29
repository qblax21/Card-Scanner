"""Picture search + keypoint check: does geometric verification of the top candidates fix the misses?

For each damaged query: fingerprint search (packed index), then for the top K candidates with
*different artwork* compare ORB keypoints between the query card and the candidate's 400w image and
count RANSAC homography inliers. Reports accuracy before/after and time.

    .venv/Scripts/python tools/eval_verify.py [n] [seed]
"""
import os, random, sys, time, json, urllib.request
import numpy as np, onnxruntime as ort, cv2
from PIL import Image
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1
sys.argv = sys.argv[:1]
import build_index as bi, eval_index as ev

K = int(os.environ.get("K", 6)); SIZE = os.environ.get("SIZE", "400")
orb = cv2.ORB_create(nfeatures=1500, scaleFactor=1.2, nlevels=8, fastThreshold=10)
bf = cv2.BFMatcher(cv2.NORM_HAMMING)


def feats(img):  # PIL RGB card -> keypoints at a fixed size
    g = cv2.cvtColor(np.asarray(img.resize((420, 588), Image.BILINEAR)), cv2.COLOR_RGB2GRAY)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    return orb.detectAndCompute(g, None)


def inliers(fa, fb):
    ka, da = fa; kb, db = fb
    if da is None or db is None or len(ka) < 8 or len(kb) < 8: return 0
    m = bf.knnMatch(da, db, k=2)
    good = [p[0] for p in m if len(p) == 2 and p[0].distance < .78 * p[1].distance]
    if len(good) < 8: return len(good) // 2
    A = np.float32([ka[g.queryIdx].pt for g in good]); B = np.float32([kb[g.trainIdx].pt for g in good])
    H, mask = cv2.findHomography(A, B, cv2.RANSAC, 6.0)
    return int(mask.sum()) if mask is not None else 0


cache = {}
def cand_feats(cid):
    if cid not in cache:
        if SIZE == "400": p = ev.get_q(cid)
        else: p = os.path.join(bi.IMG_DIR, f"{cid}.jpg"); p = p if os.path.exists(p) else None
        cache[cid] = feats(Image.open(p).convert("RGB")) if p else (None, None)
    return cache[cid]


def main():
    cards = json.load(open(os.path.join(bi.DATA, "cards.json"), encoding="utf-8")); sets = cards["sets"]; byid = {c["id"]: c for c in cards["cards"]}
    meta, X, mats = ev.load_index(); ids = np.array(meta["ids"]); row = {int(c): i for i, c in enumerate(ids)}
    def penalty(c):
        n = c["n"].split(" - ")[0] if " - " in c["n"] and "/" in c["n"].split(" - ")[-1] else c["n"]
        p = 0.15 if ("(" in n or "[" in n) else 0
        sn = sets[str(c["g"])]["name"]
        p += 0.35 if any(v in sn for v in ev.VARIANT) else (0.1 if ("Promo" in sn or "Deck" in sn) else 0)
        return p / 4
    pen = np.array([penalty(byid[int(i)]) for i in ids], np.float32)
    rnd = random.Random(SEED)
    pool = [int(i) for i in ids if not any(v in sets[str(byid[int(i)]["g"])]["name"] for v in ev.VARIANT) and "(" not in byid[int(i)]["n"]]
    sample = rnd.sample(pool, N)
    sess = ort.InferenceSession(bi.MODEL, providers=["CPUExecutionProvider"])
    base = ver = art_base = art_ver = n = 0; t_ver = 0; fails = []; decN = decOK = 0
    SURE = float(os.environ.get("SURE", .80)); GAP = float(os.environ.get("GAP", .045))
    for cid in sample:
        p = ev.get_q(cid)
        if not p: continue
        cell = ev.damage(Image.open(p), rnd, 1.0); W, H = cell.size
        ix, iy = W * ev.PAD / (1 + 2 * ev.PAD), H * ev.PAD / (1 + 2 * ev.PAD)
        card = cell.crop((round(ix), round(iy), round(W - ix), round(H - iy)))
        q = ev.query_vec(sess, cell, mats, meta)
        s = X @ q - pen
        order = list(np.argsort(-s)[:40])
        # distinct-artwork groups among the top: keep the best-scored card of each
        groups = []
        for o in order:
            if all(X[o] @ X[g[0]] < .93 for g in groups): groups.append([o])
            else: next(g for g in groups if X[o] @ X[g[0]] >= .93).append(o)
            if len(groups) >= K: break
        top = ids[order[0]]
        sims = X @ q
        other = next((o for o in order if X[o] @ X[order[0]] < .93), None)
        dec = sims[order[0]] >= SURE and (other is None or sims[order[0]] - sims[other] >= GAP)
        decN += dec; decOK += dec and (top == cid or X[row[int(top)]] @ X[row[cid]] > .97)
        n += 1; base += top == cid
        same_art = lambda a: a == cid or (X[row[int(a)]] @ X[row[cid]] > .97)
        art_base += same_art(top)
        t0 = time.time()
        fq = feats(card)
        scores = [(inliers(fq, cand_feats(int(ids[g[0]]))), gi) for gi, g in enumerate(groups)]
        t_ver += time.time() - t0
        best_inl, gi = max(scores)
        second = sorted([x[0] for x in scores])[-2] if len(scores) > 1 else 0
        pick = ids[groups[gi][0]] if best_inl >= 12 and best_inl >= 1.5 * second else top
        ver += pick == cid; art_ver += same_art(pick)
        if not same_art(pick) and len(fails) < 10:
            fails.append(f"{byid[cid]['n']} -> {byid[int(pick)]['n']}  inliers={sorted([x[0] for x in scores], reverse=True)[:4]}")
    print(f"n={n}  picture only: exact {base / n:.1%}, same-art {art_base / n:.1%}   + keypoint check: exact {ver / n:.1%}, same-art {art_ver / n:.1%}   ({t_ver / n * 1000:.0f} ms/card)")
    print(f"decisive by picture alone (sim>={SURE}, gap>={GAP}): {decN / n:.0%} of cards, right artwork in {decOK / max(1, decN):.1%} of those")
    for f in fails: print("  miss:", f)


main()
