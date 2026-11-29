// Card Scanner - picture matching and card detection.
//  * fingerprint(): runs a card image through MobileNetV2 (onnxruntime-web) and turns it into
//    the same compact fingerprint build_index.py made for every card on TCGplayer.
//  * visualSearch(): compares a fingerprint against all cards.
//  * detectCards(): finds card-shaped rectangles in a photo/frame (OpenCV.js).
//  * fitGrid(): turns the cards found on a binder page into a full rows x cols grid.
"use strict";

const ORT_VER = "1.20.1";
const CV_URL = "https://cdn.jsdelivr.net/npm/@techstark/opencv-js@4.10.0-release.1/dist/opencv.js";

function loadScript(src) {
  return new Promise((ok, bad) => {
    const s = document.createElement("script"); s.src = src; s.async = true;
    s.onload = ok; s.onerror = () => bad(new Error("could not load " + src));
    document.head.appendChild(s);
  });
}

// ---------------- fingerprints ----------------
let visionP = null;
function getVision() {
  if (!visionP) visionP = (async () => {
    if (!window.ort) await loadScript(`https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VER}/dist/ort.min.js`);
    ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VER}/dist/`;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    const url = (k, p) => typeof dataUrl === "function" ? dataUrl(k, p) : p;
    const [modelBuf, meta, idx, pca] = await Promise.all([
      fetch(await url("model", "model/features.onnx")).then(r => r.arrayBuffer()),
      fetch(await url("ids", "data/index.json")).then(r => r.json()),
      fetch(await url("index", "data/index.bin")).then(r => r.arrayBuffer()),
      fetch(await url("pca", "data/pca.bin")).then(r => r.arrayBuffer())]);
    const sess = await ort.InferenceSession.create(modelBuf, {executionProviders: ["wasm"], graphOptimizationLevel: "all"});
    const F = meta.feat, D = meta.dims, raw = new Float32Array(pca), mats = [];
    let off = 0;
    for (const _ of meta.regions) { mats.push({mu: raw.subarray(off, off + F), P: raw.subarray(off + F, off + F + F * D)}); off += F + F * D; }
    const X = new Int8Array(idx), dim = D * meta.regions.length, n = meta.ids.length;
    const inv = new Float32Array(n);
    for (let i = 0; i < n; i++) { let s = 0; for (let j = i * dim, e = j + dim; j < e; j++) s += X[j] * X[j]; inv[i] = 1 / (Math.sqrt(s) || 1); }
    const row = new Map(meta.ids.map((id, i) => [id, i]));
    return {sess, meta, mats, X, dim, n, inv, row};
  })();
  return visionP;
}

let runChain = Promise.resolve();
function runModel(V, t) {   // one inference at a time on the shared session
  const p = runChain.then(() => V.sess.run({input: new ort.Tensor("float32", t, [1, 3, 224, 224])}));
  runChain = p.catch(() => {});
  return p;
}

// card: a canvas/image containing just the card (any size)
async function fingerprint(card, cw, ch) {
  const V = await getVision();
  const [CW, CH] = V.meta.card;
  const base = document.createElement("canvas"); base.width = CW; base.height = CH;
  const bg = base.getContext("2d"); bg.imageSmoothingQuality = "high";
  bg.drawImage(card, 0, 0, cw, ch, 0, 0, CW, CH);
  const parts = [];
  for (let ri = 0; ri < V.meta.regions.length; ri++) {
    const [x, y, w, h] = V.meta.boxes[V.meta.regions[ri]];
    const x0 = Math.round(x * CW), y0 = Math.round(y * CH), x1 = Math.round((x + w) * CW), y1 = Math.round((y + h) * CH);
    const c = document.createElement("canvas"); c.width = c.height = 224;
    const g = c.getContext("2d", {willReadFrequently: true}); g.imageSmoothingQuality = "high";
    g.drawImage(base, x0, y0, x1 - x0, y1 - y0, 0, 0, 224, 224);
    const d = g.getImageData(0, 0, 224, 224).data, A = 224 * 224, t = new Float32Array(3 * A);
    for (let i = 0; i < A; i++) {
      t[i] = (d[i * 4] / 255 - .485) / .229;
      t[A + i] = (d[i * 4 + 1] / 255 - .456) / .224;
      t[2 * A + i] = (d[i * 4 + 2] / 255 - .406) / .225;
    }
    const out = await runModel(V, t);
    const f = out[Object.keys(out)[0]].data;
    let s = 0; for (let i = 0; i < f.length; i++) s += f[i] * f[i];
    const fn = 1 / (Math.sqrt(s) || 1), {mu, P} = V.mats[ri], D = V.meta.dims, y2 = new Float32Array(D);
    for (let i = 0; i < f.length; i++) {
      const v = f[i] * fn - mu[i]; if (!v) continue;
      const r = i * D; for (let j = 0; j < D; j++) y2[j] += v * P[r + j];
    }
    let s2 = 0; for (const v of y2) s2 += v * v; const n2 = 1 / (Math.sqrt(s2) || 1);
    for (let j = 0; j < D; j++) parts.push(y2[j] * n2);
  }
  const q = Float32Array.from(parts); let s = 0; for (const v of q) s += v * v; s = 1 / Math.sqrt(s);
  for (let i = 0; i < q.length; i++) q[i] *= s;
  return q;
}

// cosine similarity of q against every card
async function visualSearch(q) {
  const V = await getVision(), {X, dim, n, inv} = V, sims = new Float32Array(n);
  for (let i = 0; i < n; i++) { let s = 0; for (let j = 0, o = i * dim; j < dim; j++) s += X[o + j] * q[j]; sims[i] = s * inv[i]; }
  return sims;
}
// similarity between two indexed cards (to spot identical-art reprints)
function pairSim(V, a, b) {
  const {X, dim, inv} = V; let s = 0; for (let j = 0; j < dim; j++) s += X[a * dim + j] * X[b * dim + j];
  return s * inv[a] * inv[b];
}

// ---------------- card detection ----------------
let cvP = null;
function getCV() {
  if (!cvP) cvP = (async () => {
    if (!window.cv || !window.cv.Mat) {
      await loadScript(CV_URL);
      // Never `await` the Emscripten module: it has a then() that resolves to itself (infinite loop).
      await new Promise((ok, bad) => {
        const t0 = Date.now();
        (function check() {
          if (window.cv && window.cv.Mat) return ok();
          if (Date.now() - t0 > 60000) return bad(new Error("OpenCV did not start"));
          setTimeout(check, 50);
        })();
      });
    }
    const cv = window.cv;
    return {cv};   // wrapped so callers can await it safely
  })();
  return cvP;
}

const CARD_RATIO = 63 / 88;
function orderQuad(pts) {   // -> TL, TR, BR, BL
  const c = pts.reduce((a, p) => [a[0] + p[0] / 4, a[1] + p[1] / 4], [0, 0]);
  const s = [...pts].sort((a, b) => Math.atan2(a[1] - c[1], a[0] - c[0]) - Math.atan2(b[1] - c[1], b[0] - c[0]));
  // s is clockwise from the left (angle -pi..pi); rotate so the top-left (min x+y) is first
  let k = 0; s.forEach((p, i) => { if (p[0] + p[1] < s[k][0] + s[k][1]) k = i; });
  return [...s.slice(k), ...s.slice(0, k)];
}
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const quadCenter = q => [q.reduce((a, p) => a + p[0], 0) / 4, q.reduce((a, p) => a + p[1], 0) / 4];
function quadArea(q) { let s = 0; for (let i = 0; i < 4; i++) { const a = q[i], b = q[(i + 1) % 4]; s += a[0] * b[1] - b[0] * a[1]; } return Math.abs(s) / 2; }

// Find card-shaped quads. src: canvas/video, sw/sh its size. Returns quads in src pixels.
async function detectCards(src, sw, sh, maxSide = 720) {
  const {cv} = await getCV();
  const k = Math.min(1, maxSide / Math.max(sw, sh));
  const w = Math.round(sw * k), h = Math.round(sh * k);
  const can = document.createElement("canvas"); can.width = w; can.height = h;
  can.getContext("2d", {willReadFrequently: true}).drawImage(src, 0, 0, sw, sh, 0, 0, w, h);
  const img = cv.imread(can), gray = new cv.Mat(), edges = new cv.Mat(), tmp = new cv.Mat();
  const found = [], extra = [];
  try {
    cv.cvtColor(img, gray, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(gray, gray, new cv.Size(5, 5), 0);
    const frameArea = w * h;
    // two edge maps: Canny catches crisp borders, adaptive threshold catches low-contrast ones
    const maps = [];
    cv.Canny(gray, edges, 30, 90); const kern = cv.Mat.ones(3, 3, cv.CV_8U);
    cv.dilate(edges, edges, kern); maps.push(edges);
    // colour edges: card borders (yellow, silver, blue...) vs a white or black sheet differ in saturation
    const hsv = new cv.Mat(), ch = new cv.MatVector(), satEdges = new cv.Mat();
    cv.cvtColor(img, hsv, cv.COLOR_RGBA2RGB); cv.cvtColor(hsv, hsv, cv.COLOR_RGB2HSV); cv.split(hsv, ch);
    const sat = ch.get(1); cv.GaussianBlur(sat, sat, new cv.Size(5, 5), 0); cv.Canny(sat, satEdges, 25, 75); cv.dilate(satEdges, satEdges, kern);
    maps.push(satEdges); extra.push(hsv, ch, sat, satEdges);
    cv.adaptiveThreshold(gray, tmp, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV, 21, 6);
    cv.morphologyEx(tmp, tmp, cv.MORPH_CLOSE, kern); maps.push(tmp);
    kern.delete();
    for (const m of maps) {
      const contours = new cv.MatVector(), hier = new cv.Mat();
      cv.findContours(m, contours, hier, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);
      for (let i = 0; i < contours.size(); i++) {
        const c = contours.get(i), area = cv.contourArea(c);
        if (area < frameArea / 250 || area > frameArea * .97) { c.delete(); continue; }
        const approx = new cv.Mat();
        cv.approxPolyDP(c, approx, .03 * cv.arcLength(c, true), true);
        if (approx.rows === 4 && cv.isContourConvex(approx)) {
          const pts = []; for (let j = 0; j < 4; j++) pts.push([approx.data32S[j * 2] / k, approx.data32S[j * 2 + 1] / k]);
          const q = orderQuad(pts);
          const wTop = dist(q[0], q[1]), wBot = dist(q[3], q[2]), hL = dist(q[0], q[3]), hR = dist(q[1], q[2]);
          const ww = (wTop + wBot) / 2, hh = (hL + hR) / 2;
          const ratio = Math.min(ww, hh) / Math.max(ww, hh);
          const skew = Math.max(wTop, wBot) / Math.min(wTop, wBot) + Math.max(hL, hR) / Math.min(hL, hR);
          if (Math.abs(ratio - CARD_RATIO) < .085 && skew < 2.5) {
            // landscape-detected card (rotated 90deg) -> keep portrait order
            found.push({q: ww > hh ? [q[3], q[0], q[1], q[2]] : q, area: quadArea(q)});
          }
        }
        approx.delete(); c.delete();
      }
      contours.delete(); hier.delete();
    }
  } finally { img.delete(); gray.delete(); edges.delete(); tmp.delete(); extra.forEach(m => m.delete()); }
  return pickCards(found);
}

// Remove duplicates/nested shapes and things that aren't one card (e.g. a whole page)
function pickCards(found) {
  if (!found.length) return [];
  found.sort((a, b) => b.area - a.area);
  // the typical card size: the area the most quads agree on (within 25%)
  let bestArea = found[0].area, bestVotes = 0;
  for (const f of found) {
    const votes = found.filter(g => Math.abs(g.area / f.area - 1) < .25).length;
    if (votes > bestVotes || (votes === bestVotes && f.area > bestArea)) { bestVotes = votes; bestArea = f.area; }
  }
  const cards = [];
  for (const f of found) {
    if (f.area < bestArea * .6 || f.area > bestArea * 1.45) continue;
    const c = quadCenter(f.q), size = Math.sqrt(f.area);
    const dup = cards.find(g => dist(quadCenter(g.q), c) < size * .35);
    if (dup) { if (f.area > dup.area) { dup.q = f.q; dup.area = f.area; } continue; }   // keep the outer edge
    cards.push(f);
  }
  return cards.map(c => c.q);
}

// Place found cards into a rows x cols grid; predict the missing pockets.
// Returns {cells: [quad|null x rows*cols], found: n} or null.
function fitGrid(quads, cols, rows, imgW = 0, imgH = 0) {
  if (!quads.length) return null;
  const cs = quads.map(quadCenter);
  // card axes from the average card
  const ux = [0, 0], vy = [0, 0];
  for (const q of quads) {
    ux[0] += (q[1][0] - q[0][0] + q[2][0] - q[3][0]) / 2; ux[1] += (q[1][1] - q[0][1] + q[2][1] - q[3][1]) / 2;
    vy[0] += (q[3][0] - q[0][0] + q[2][0] - q[1][0]) / 2; vy[1] += (q[3][1] - q[0][1] + q[2][1] - q[1][1]) / 2;
  }
  ux[0] /= quads.length; ux[1] /= quads.length; vy[0] /= quads.length; vy[1] /= quads.length;
  // pitch between pockets: nearest neighbour spacing along each axis, else card size + 5%
  const proj = (c, a) => (c[0] * a[0] + c[1] * a[1]) / Math.hypot(...a);
  const pitch = (axis, len) => {
    let best = Infinity;
    for (let i = 0; i < cs.length; i++) for (let j = 0; j < cs.length; j++) if (i !== j) {
      const along = Math.abs(proj([cs[j][0] - cs[i][0], cs[j][1] - cs[i][1]], axis));
      const other = Math.abs(proj([cs[j][0] - cs[i][0], cs[j][1] - cs[i][1]], axis === ux ? vy : ux));
      if (along > len * .8 && along < len * 1.5 && other < len * .4) best = Math.min(best, along);
    }
    return best < Infinity ? best : len * 1.05;
  };
  const lu = Math.hypot(...ux), lv = Math.hypot(...vy);
  const pu = pitch(ux, lu), pv = pitch(vy, lv);
  const U = [ux[0] / lu * pu, ux[1] / lu * pu], Vv = [vy[0] / lv * pv, vy[1] / lv * pv];
  // grid coordinates of every found card
  const det = U[0] * Vv[1] - U[1] * Vv[0];
  const gc = cs.map(c => [(c[0] * Vv[1] - c[1] * Vv[0]) / det, (U[0] * c[1] - U[1] * c[0]) / det]);
  // choose the cols x rows window that holds the most cards
  const gx = gc.map(g => g[0]), gy = gc.map(g => g[1]);
  let best = null;
  for (const ax of gx) for (const ay of gy) for (let dc = 0; dc < cols; dc++) for (let dr = 0; dr < rows; dr++) {
    const ox = ax - dc, oy = ay - dr;
    const inside = gc.filter(g => { const cx = Math.round(g[0] - ox), cy = Math.round(g[1] - oy); return cx >= 0 && cy >= 0 && cx < cols && cy < rows && Math.abs(g[0] - ox - cx) < .35 && Math.abs(g[1] - oy - cy) < .35; }).length;
    // tie-break: the placement that keeps the most pockets inside the photo (a page is normally fully in view)
    let inFrame = 0;
    if (imgW) for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const gx0 = ox + c, gy0 = oy + r, px = gx0 * U[0] + gy0 * Vv[0], py = gx0 * U[1] + gy0 * Vv[1];
      if (px > 0 && py > 0 && px < imgW && py < imgH) inFrame++;
    }
    if (!best || inside > best.inside || (inside === best.inside && inFrame > best.inFrame)) best = {inside, inFrame, ox, oy};
  }
  // least-squares fit of origin given U,V from the cards inside the window
  const cells = new Array(cols * rows).fill(null);
  let ox = 0, oy = 0, m = 0;
  gc.forEach((g, i) => {
    const cx = Math.round(g[0] - best.ox), cy = Math.round(g[1] - best.oy);
    if (cx < 0 || cy < 0 || cx >= cols || cy >= rows) return;
    if (!cells[cy * cols + cx]) { cells[cy * cols + cx] = quads[i]; ox += cs[i][0] - cx * U[0] - cy * Vv[0]; oy += cs[i][1] - cx * U[1] - cy * Vv[1]; m++; }
  });
  ox /= m; oy /= m;
  const shape = [[-ux[0] / 2 - vy[0] / 2, -ux[1] / 2 - vy[1] / 2], [ux[0] / 2 - vy[0] / 2, ux[1] / 2 - vy[1] / 2],
                 [ux[0] / 2 + vy[0] / 2, ux[1] / 2 + vy[1] / 2], [-ux[0] / 2 + vy[0] / 2, -ux[1] / 2 + vy[1] / 2]];
  // With 2+ cards found, fit a perspective (homography) grid through all their corners, so pockets we
  // missed are placed correctly even when the phone was tilted. Card size in pocket units is fitted too.
  let H = null;
  const known = cells.map((q, i) => q ? {q, c: i % cols, r: Math.floor(i / cols)} : null).filter(Boolean);
  if (known.length >= 2) {
    const su = Math.hypot(...ux) / Math.hypot(...U), sv = Math.hypot(...vy) / Math.hypot(...Vv);
    const src = [], dst = [];
    for (const k of known) [[-1, -1], [1, -1], [1, 1], [-1, 1]].forEach(([dx, dy], j) => {
      src.push([k.c + .5 + dx * su / 2, k.r + .5 + dy * sv / 2]); dst.push(k.q[j]);
    });
    H = fitHomography(src, dst);
    if (H) {   // reject a wild fit: it must reproduce the cards we did find
      const err = known.reduce((a, k) => a + [[-1, -1], [1, -1], [1, 1], [-1, 1]].reduce((b, [dx, dy], j) =>
        b + dist(applyH(H, k.c + .5 + dx * su / 2, k.r + .5 + dy * sv / 2), k.q[j]), 0), 0) / (known.length * 4);
      if (err > Math.hypot(...ux) * .06) H = null;
    }
    if (H) H.su = su, H.sv = sv;
  }
  const affine = i => { const cc = i % cols, rr = Math.floor(i / cols), c = [ox + cc * U[0] + rr * Vv[0], oy + cc * U[1] + rr * Vv[1]]; return shape.map(s => [c[0] + s[0], c[1] + s[1]]); };
  const viaH = i => { const cc = i % cols, rr = Math.floor(i / cols); return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([dx, dy]) => applyH(H, cc + .5 + dx * H.su / 2, rr + .5 + dy * H.sv / 2)); };
  // a filled-in pocket must look like a card: right shape, similar size to the cards we found
  const meanArea = known.reduce((a, k) => a + quadArea(k.q), 0) / known.length;
  const cardLike = q => {
    const ww = (dist(q[0], q[1]) + dist(q[3], q[2])) / 2, hh = (dist(q[0], q[3]) + dist(q[1], q[2])) / 2, a = quadArea(q);
    return Math.abs(Math.min(ww, hh) / Math.max(ww, hh) - CARD_RATIO) < .12 && a > meanArea * .55 && a < meanArea * 1.8;
  };
  if (H && !cells.every((q, i) => q || cardLike(viaH(i)))) H = null;
  const predicted = cells.map((q, i) => q || (H ? viaH(i) : affine(i)));
  return {cells: predicted, found: m, guessed: cells.map(q => !q)};
}

// Least-squares homography from point pairs (DLT with h33 = 1)
function fitHomography(src, dst) {
  const A = Array.from({length: 8}, () => new Float64Array(9));
  for (let i = 0; i < src.length; i++) {
    const [x, y] = src[i], [u, v] = dst[i];
    const rows = [[x, y, 1, 0, 0, 0, -u * x, -u * y, u], [0, 0, 0, x, y, 1, -v * x, -v * y, v]];
    for (const r of rows) for (let a = 0; a < 8; a++) { if (!r[a]) continue; for (let b = 0; b < 9; b++) A[a][b] += r[a] * r[b]; }
  }
  // Gaussian elimination on the 8x8 normal equations
  for (let c = 0; c < 8; c++) {
    let p = c; for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    if (Math.abs(A[p][c]) < 1e-12) return null;
    [A[c], A[p]] = [A[p], A[c]];
    for (let r = 0; r < 8; r++) if (r !== c) { const f = A[r][c] / A[c][c]; for (let b = c; b < 9; b++) A[r][b] -= f * A[c][b]; }
  }
  const h = A.map((r, i) => r[8] / r[i]);
  return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]];
}
function applyH(H, x, y) { const w = H[2][0] * x + H[2][1] * y + 1; return [(H[0][0] * x + H[0][1] * y + H[0][2]) / w, (H[1][0] * x + H[1][1] * y + H[1][2]) / w]; }

// Straighten one card quad (TL,TR,BR,BL in src pixels) into a w x h canvas, with a margin `pad`
function warpQuad(srcCanvas, quad, w = 630, h = 880, pad = 0) {
  const W = srcCanvas.width, H = srcCanvas.height;
  const sp = srcCanvas.getContext("2d", {willReadFrequently: true}).getImageData(0, 0, W, H).data;
  return warpQuadData(sp, W, H, quad, w, h, pad);
}
function warpQuadData(sp, W, H, quad, w, h, pad) {
  const map = quadMap(quad), cv = document.createElement("canvas"); cv.width = w; cv.height = h;
  const g = cv.getContext("2d"), out = g.createImageData(w, h), o = out.data;
  for (let y = 0; y < h; y++) {
    const v = -pad + (1 + 2 * pad) * (y + .5) / h;
    for (let x = 0; x < w; x++) {
      let [sx, sy] = map(-pad + (1 + 2 * pad) * (x + .5) / w, v);
      sx = Math.min(W - 1.001, Math.max(0, sx - .5)); sy = Math.min(H - 1.001, Math.max(0, sy - .5));
      const ix = sx | 0, iy = sy | 0, fx = sx - ix, fy = sy - iy, i00 = (iy * W + ix) * 4, i10 = i00 + 4, i01 = i00 + W * 4, i11 = i01 + 4, k = (y * w + x) * 4;
      for (let ch = 0; ch < 3; ch++) o[k + ch] = (sp[i00 + ch] * (1 - fx) + sp[i10 + ch] * fx) * (1 - fy) + (sp[i01 + ch] * (1 - fx) + sp[i11 + ch] * fx) * fy;
      o[k + 3] = 255;
    }
  }
  g.putImageData(out, 0, 0); return cv;
}

// ---------------- keypoint check (geometric verification) ----------------
// ORB keypoints matched between the photo and a candidate's TCGplayer image; the number of matches
// that agree on one perspective transform (RANSAC inliers) is a very reliable "same picture" test.
const KP_W = 420, KP_H = 588;
let orbTools = null;
function orbKit(cv) {
  if (!orbTools) orbTools = {
    // this OpenCV.js build can't take the score-type argument in the constructor, so set options one by one
    orb: (() => { const o = new cv.ORB(1500); o.setScaleFactor(1.2); o.setNLevels(8); o.setFastThreshold(10); return o; })(),
    clahe: new cv.CLAHE(2.0, new cv.Size(8, 8)),
    bf: new cv.BFMatcher(cv.NORM_HAMMING, false)
  };
  return orbTools;
}
function kpOf(cv, source) {   // canvas/image -> {pts: Float32Array, des: Mat, n}
  const c = document.createElement("canvas"); c.width = KP_W; c.height = KP_H;
  const g = c.getContext("2d", {willReadFrequently: true}); g.imageSmoothingQuality = "high";
  g.drawImage(source, 0, 0, KP_W, KP_H);
  const {orb, clahe} = orbKit(cv);
  const img = cv.imread(c), gray = new cv.Mat(), kp = new cv.KeyPointVector(), des = new cv.Mat(), none = new cv.Mat();
  try {
    cv.cvtColor(img, gray, cv.COLOR_RGBA2GRAY); clahe.apply(gray, gray);
    orb.detectAndCompute(gray, none, kp, des);
    const n = kp.size(), pts = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) { const p = kp.get(i).pt; pts[i * 2] = p.x; pts[i * 2 + 1] = p.y; }
    return {pts, des, n};
  } finally { img.delete(); gray.delete(); kp.delete(); none.delete(); }
}
function inlierCount(cv, a, b) {
  if (a.n < 8 || b.n < 8 || a.des.rows === 0 || b.des.rows === 0) return 0;
  const {bf} = orbKit(cv), mv = new cv.DMatchVectorVector();
  let A = null, B = null, H = null, mask = null;
  try {
    bf.knnMatch(a.des, b.des, mv, 2);
    const qa = [], qb = [];
    for (let i = 0; i < mv.size(); i++) {
      const m = mv.get(i);
      if (m.size() === 2) { const x = m.get(0), y = m.get(1); if (x.distance < .78 * y.distance) { qa.push(a.pts[x.queryIdx * 2], a.pts[x.queryIdx * 2 + 1]); qb.push(b.pts[x.trainIdx * 2], b.pts[x.trainIdx * 2 + 1]); } }
      m.delete();
    }
    const n = qa.length / 2;
    if (n < 8) return n >> 1;
    A = cv.matFromArray(n, 1, cv.CV_32FC2, qa); B = cv.matFromArray(n, 1, cv.CV_32FC2, qb); mask = new cv.Mat();
    H = cv.findHomography(A, B, cv.RANSAC, 6.0, mask);
    let c = 0; for (let i = 0; i < mask.rows; i++) c += mask.data[i] ? 1 : 0;
    return H.empty() ? 0 : c;
  } finally { mv.delete(); A && A.delete(); B && B.delete(); H && H.delete(); mask && mask.delete(); }
}
const kpCache = new Map();   // card id -> Promise<kp>
function candidateKp(cv, id) {
  if (!kpCache.has(id)) {
    if (kpCache.size > 400) { const [old, p] = kpCache.entries().next().value; kpCache.delete(old); p.then(k => k && k.des.delete()).catch(() => {}); }
    kpCache.set(id, new Promise((ok, bad) => {
      const im = new Image(); im.crossOrigin = "anonymous";
      im.onload = () => { try { ok(kpOf(cv, im)); } catch (e) { bad(e); } };
      im.onerror = () => bad(new Error("image " + id));
      im.src = `https://tcgplayer-cdn.tcgplayer.com/product/${id}_200w.jpg?cors=1`;
    }).catch(() => null));
  }
  return kpCache.get(id);
}
// card: canvas holding just the card. ids: candidate card ids. -> Map id -> inliers
async function keypointCheck(card, ids) {
  const {cv} = await getCV();
  const q = kpOf(cv, card), out = new Map();
  try {
    const kps = await Promise.all(ids.map(id => candidateKp(cv, id)));
    ids.forEach((id, i) => out.set(id, kps[i] ? inlierCount(cv, q, kps[i]) : 0));
  } finally { q.des.delete(); }
  return out;
}
