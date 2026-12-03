// TEST ONLY (not deployed): synthetic phone photos of binder pages with ground truth, plus benchmarks.
// Load in the running app: await new Promise(ok => { const s = document.createElement("script"); s.src = "tools/testphoto.js"; s.onload = ok; document.head.appendChild(s); });
// then e.g. runJob(() => e2eBench(20, 600)) and read window.__res
window.TP = (() => {
  const mulberry = s => () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const imgCache = new Map();
  const loadImg = id => { if (!imgCache.has(id)) imgCache.set(id, new Promise((ok, bad) => { const i = new Image(); i.crossOrigin = "anonymous"; i.onload = () => ok(i); i.onerror = bad; i.src = `https://tcgplayer-cdn.tcgplayer.com/product/${id}_in_1000x1000.jpg?t=1`; })); return imgCache.get(id); };
  // 3x3 homography helpers
  function homog(q) { // unit square -> quad, as matrix
    const [[x0, y0], [x1, y1], [x2, y2], [x3, y3]] = q;
    const dx1 = x1 - x2, dx2 = x3 - x2, dx3 = x0 - x1 + x2 - x3, dy1 = y1 - y2, dy2 = y3 - y2, dy3 = y0 - y1 + y2 - y3;
    const det = dx1 * dy2 - dx2 * dy1, g = (dx3 * dy2 - dx2 * dy3) / det, h = (dx1 * dy3 - dx3 * dy1) / det;
    return [[x1 - x0 + g * x1, x3 - x0 + h * x3, x0], [y1 - y0 + g * y1, y3 - y0 + h * y3, y0], [g, h, 1]];
  }
  function inv3(m) {
    const [[a, b, c], [d, e, f], [g, h, i]] = m, A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g, det = a * A + b * B + c * C;
    return [[A / det, -(b * i - c * h) / det, (b * f - c * e) / det], [B / det, (a * i - c * g) / det, -(a * f - c * d) / det], [C / det, -(a * h - b * g) / det, (a * e - b * d) / det]];
  }
  const ap = (m, x, y) => { const w = m[2][0] * x + m[2][1] * y + m[2][2]; return [(m[0][0] * x + m[0][1] * y + m[0][2]) / w, (m[1][0] * x + m[1][1] * y + m[1][2]) / w]; };

  async function make(seed, opts = {}) {
    const R = mulberry(seed), cols = opts.cols || 3, rows = opts.rows || 3, L = opts.level ?? 1;
    const pool = opts.pool || DB.cards.filter(c => !/Miscellaneous|Prize Pack|World Championship|Deck Exclusives|Blister|Trainer Kit|League|Championship|Jumbo|Battle Academy|BOOster|Trick or Trade/.test(c.set.name) && !/\(/.test(c.n));
    const pick = []; while (pick.length < cols * rows) { const c = pool[Math.floor(R() * pool.length)]; if (!pick.includes(c)) pick.push(c); }
    const empty = new Set(); for (let i = 0; i < (opts.empty || 0); i++) empty.add(Math.floor(R() * cols * rows));
    const imgs = await Promise.all(pick.map(c => loadImg(c.id)));
    // flat page: pockets 66x91mm, cards 63x88mm, sheet margins
    const S = 12, pw = 66 * S, ph = 91 * S, mx = 10 * S, my = 12 * S;
    const FW = cols * pw + 2 * mx, FH = rows * ph + 2 * my;
    const flat = document.createElement("canvas"); flat.width = FW; flat.height = FH;
    const g = flat.getContext("2d");
    g.fillStyle = opts.sheet || ["#111", "#1d1d22", "#2b2b30", "#e9e9ec"][Math.floor(R() * 4)]; g.fillRect(0, 0, FW, FH);
    const truth = [];
    for (let i = 0; i < cols * rows; i++) {
      const r = Math.floor(i / cols), c = i % cols, x = mx + c * pw, y = my + r * ph;
      g.strokeStyle = "rgba(255,255,255,.25)"; g.lineWidth = 3; g.strokeRect(x + 2, y + 2, pw - 4, ph - 4);
      const cw = 63 * S, ch = 88 * S, cx = x + pw / 2 + (R() - .5) * 2.5 * S * L, cy = y + ph / 2 + (R() - .5) * 2.5 * S * L, ang = (R() - .5) * .035 * L;
      const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([dx, dy]) => { const px = dx * cw / 2, py = dy * ch / 2; return [cx + px * Math.cos(ang) - py * Math.sin(ang), cy + px * Math.sin(ang) + py * Math.cos(ang)]; });
      if (empty.has(i)) { truth.push(null); continue; }
      g.save(); g.translate(cx, cy); g.rotate(ang); g.drawImage(imgs[i], -cw / 2, -ch / 2, cw, ch); g.restore();
      truth.push({id: pick[i].id, flat: corners});
    }
    // pocket plastic haze + glare stripe
    g.fillStyle = `rgba(255,255,255,${(.04 + R() * .08) * L})`; g.fillRect(0, 0, FW, FH);
    // photo: page under perspective on a table
    const PW = opts.photoW || 3024, PH = opts.photoH || 4032;
    const fill = opts.fill ?? (.78 + R() * .17);
    const sc = Math.min(PW / FW, PH / FH) * fill, cxp = PW / 2 + (R() - .5) * .08 * PW * L, cyp = PH / 2 + (R() - .5) * .08 * PH * L;
    const tilt = () => (R() - .5) * .09 * L;
    const P = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([dx, dy]) => [cxp + dx * FW * sc / 2 + tilt() * PW, cyp + dy * FH * sc / 2 + tilt() * PH]);
    const rot = (R() - .5) * .12 * L;
    const Pr = P.map(([x, y]) => [cxp + (x - cxp) * Math.cos(rot) - (y - cyp) * Math.sin(rot), cyp + (x - cxp) * Math.sin(rot) + (y - cyp) * Math.cos(rot)]);
    const Hm = homog(Pr), Hi = inv3(Hm);
    // render at reduced size for speed, then upscale
    const RS = opts.renderScale || .5, rw = Math.round(PW * RS), rh = Math.round(PH * RS);
    const fd = g.getImageData(0, 0, FW, FH).data;
    const out = new ImageData(rw, rh), o = out.data;
    const tc = [[120, 95, 70], [200, 200, 205], [60, 62, 70], [150, 130, 110]][Math.floor(R() * 4)];
    for (let y = 0; y < rh; y++) for (let x = 0; x < rw; x++) {
      const [u, v] = ap(Hi, x / RS, y / RS), k = (y * rw + x) * 4;
      if (u >= 0 && u < 1 && v >= 0 && v < 1) {
        const fx = Math.min(FW - 1, u * FW | 0), fy = Math.min(FH - 1, v * FH | 0), j = (fy * FW + fx) * 4;
        o[k] = fd[j]; o[k + 1] = fd[j + 1]; o[k + 2] = fd[j + 2];
      } else { const n = (Math.sin(x * .02 + y * .005) * 10); o[k] = tc[0] + n; o[k + 1] = tc[1] + n; o[k + 2] = tc[2] + n; }
      o[k + 3] = 255;
    }
    const photo = document.createElement("canvas"); photo.width = rw; photo.height = rh;
    const pg = photo.getContext("2d"); pg.putImageData(out, 0, 0);
    // lighting: vignette / colour cast / glare
    const cast = [1 + (R() - .5) * .2 * L, 1 + (R() - .5) * .2 * L, 1 + (R() - .5) * .2 * L];
    pg.globalCompositeOperation = "multiply"; pg.fillStyle = `rgb(${255 * Math.min(1, cast[0])},${255 * Math.min(1, cast[1])},${255 * Math.min(1, cast[2])})`; pg.fillRect(0, 0, rw, rh);
    pg.globalCompositeOperation = "source-over";
    const vg = pg.createRadialGradient(rw / 2, rh / 2, rw * .3, rw / 2, rh / 2, rw * .8); vg.addColorStop(0, "rgba(0,0,0,0)"); vg.addColorStop(1, `rgba(0,0,0,${.35 * L})`);
    pg.fillStyle = vg; pg.fillRect(0, 0, rw, rh);
    for (let i = 0; i < (R() < .7 ? 1 : 2); i++) {
      const gx = R() * rw, gy = R() * rh, gr = (.08 + R() * .2) * rw;
      const gl = pg.createRadialGradient(gx, gy, 0, gx, gy, gr); gl.addColorStop(0, `rgba(255,255,255,${(.35 + R() * .45) * L})`); gl.addColorStop(1, "rgba(255,255,255,0)");
      pg.fillStyle = gl; pg.fillRect(0, 0, rw, rh);
    }
    if (L) { pg.filter = `blur(${(R() * 1.4 * L * RS).toFixed(2)}px)`; pg.drawImage(photo, 0, 0); pg.filter = "none"; }
    const blob = await new Promise(r => photo.toBlob(r, "image/jpeg", .6 + R() * .3));
    const bmp = await createImageBitmap(blob);
    const final = document.createElement("canvas"); final.width = PW; final.height = PH;
    final.getContext("2d").drawImage(bmp, 0, 0, PW, PH);
    // ground-truth card quads in photo pixels
    for (const t of truth) if (t) t.quad = t.flat.map(([x, y]) => ap(Hm, x / FW, y / FH));
    return {canvas: final, blob, truth, cols, rows};
  }
  return {make};
})();
window.gridErr=(p,grid)=>{ const t0=p.truth.find(Boolean); const cw = Math.hypot(t0.quad[1][0]-t0.quad[0][0], t0.quad[1][1]-t0.quad[0][1]);
 return grid ? grid.cells.map((q,i)=> p.truth[i] ? Math.max(...q.map((pt,j)=>Math.hypot(pt[0]-p.truth[i].quad[j][0], pt[1]-p.truth[i].quad[j][1])))/cw : null) : null;};
window.detBench = async (n, seed0=100, opts={}) => { let good=0, cells=0, det=0; const worst=[];
  for (let s=seed0; s<seed0+n; s++) { const p=await TP.make(s, opts); const quads=await detectCards(p.canvas,p.canvas.width,p.canvas.height); const grid=fitGrid(quads,p.cols,p.rows,p.canvas.width,p.canvas.height); const e=gridErr(p,grid)||p.truth.map(()=>9);
    e.forEach((v,i)=>{ if(v==null) return; cells++; if(v<.04) good++; else worst.push(s+':'+i+'='+v.toFixed(2)); }); det+=quads.length; }
  return {cells, within4pct: good, pct:(100*good/cells).toFixed(1), avgDetected:(det/n).toFixed(1), worst:worst.slice(0,15)}; };
window.runJob = (fn) => { window.__res = 'running'; fn().then(r => window.__res = r, e => window.__res = 'ERR ' + e.stack); return 'started'; };
// End-to-end: photo -> detect -> grid -> warp -> identify. Ground truth from TP.make.
window.e2eBench = async (nPages, seed0 = 500, opts = {}) => {
  let n = 0, ok = 0, sure = 0, sureWrong = 0, artOk = 0, t = 0; const miss = [], vias = {};
  const V = await getVision();
  for (let s = seed0; s < seed0 + nPages; s++) {
    const p = await TP.make(s, opts), t0 = performance.now();
    const grid = fitGrid(await detectCards(p.canvas, p.canvas.width, p.canvas.height, 1000), p.cols, p.rows, p.canvas.width, p.canvas.height);
    if (!grid) { n += p.truth.filter(Boolean).length; miss.push(s + ': no grid'); continue; }
    const sp = p.canvas.getContext('2d', {willReadFrequently: true}).getImageData(0, 0, p.canvas.width, p.canvas.height).data;
    const res = await Promise.all(grid.cells.map(q => { const c = warpQuadData(sp, p.canvas.width, p.canvas.height, q, 630, 880, PAD); return identify(c, c.width, c.height, PAD / (1 + 2 * PAD)); }));
    t += performance.now() - t0;
    res.forEach((r, i) => { const tr = p.truth[i]; if (!tr) return; n++; const got = r.list[0]?.c;
      const good = got?.id === tr.id; ok += good; vias[r.via] = (vias[r.via] || 0) + 1;
      const rowA = V.row.get(tr.id), rowB = got ? V.row.get(got.id) : null;
      const sameArt = good || (rowA != null && rowB != null && pairSim(V, rowA, rowB) > .97); artOk += sameArt;
      if (r.confident) { sure++; if (!good) sureWrong++; }
      if (!good) miss.push(`${s}:${i} ${byId.get(tr.id).n} ${byId.get(tr.id).num} (${byId.get(tr.id).set.name}) -> ${got ? got.n + ' ' + got.num + ' (' + got.set.name + ')' : 'none'} [${r.confident ? 'SURE' : 'unsure'}, ${r.via}${sameArt ? ', same art' : ''}]`); });
  }
  return {cards: n, exact: (100 * ok / n).toFixed(1) + '%', rightArt: (100 * artOk / n).toFixed(1) + '%', markedSure: (100 * sure / n).toFixed(0) + '%', sureButWrong: sureWrong, secPerPage: (t / nPages / 1000).toFixed(1), vias, miss: miss.slice(0, 20)};
};
// Animated "tilting phone" view of a page photo with simulated foil. kinds[i] = "holo" | "reverse" | "normal"
// Returns a canvas to feed into captureStream(). Sleeve glare (opts.glare) moves over every card.
window.foilStream = (p, kinds, opts = {}) => {
  const W = opts.w || 1440, H = opts.h || 1920, c = document.createElement("canvas"); c.width = W; c.height = H;
  const g = c.getContext("2d"), sx = W / p.canvas.width, sy = H / p.canvas.height, t0 = performance.now();
  const poly = (q, map, pts) => { g.beginPath(); pts.forEach(([u, v], k) => { const [x, y] = map(u, v); (k ? g.lineTo : g.moveTo).call(g, x * sx, y * sy); }); g.closePath(); };
  const art = [[.08, .1], [.92, .1], [.92, .52], [.08, .52]];
  function frame() {
    const now = performance.now(), start = opts.waitForPrompt ? window.__tiltAt : t0 + (opts.steadyMs || 0);
    if (opts.waitForPrompt && !window.__tiltAt && /Tilt/.test(document.getElementById("liveMsg").textContent)) window.__tiltAt = now;
    const tilt = start && now > start ? Math.sin((now - start) / 1000 * 2.2) : 0;   // hold still until told to tilt
    g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = "#333"; g.fillRect(0, 0, W, H);
    // camera drift while tilting (moves the page ~4% of the frame)
    g.setTransform(1 + tilt * .01, tilt * .006, -tilt * .004, 1 + tilt * .01, tilt * W * .025, tilt * H * .012);
    g.drawImage(p.canvas, 0, 0, W, H);
    p.truth.forEach((tr, i) => {
      if (!tr || !kinds[i] || kinds[i] === "normal") return;
      const map = quadMap(tr.quad);
      const [ax, ay] = map(.5 + tilt * .9, .3), [bx, by] = map(.5 - tilt * .9, .8);
      const gr = g.createLinearGradient(ax * sx, ay * sy, bx * sx, by * sy);
      ["#ff3c3c", "#ffd23c", "#3cff6e", "#3cc8ff", "#b43cff", "#ff3c3c"].forEach((col, k) => gr.addColorStop(k / 5, col));
      g.save(); g.globalCompositeOperation = "screen"; g.globalAlpha = opts.foilAlpha ?? .32;
      if (kinds[i] === "holo") poly(tr.quad, map, art);
      else { g.beginPath(); [[0, 0], [1, 0], [1, 1], [0, 1]].forEach(([u, v], k) => { const [x, y] = map(u, v); (k ? g.lineTo : g.moveTo).call(g, x * sx, y * sy); }); g.closePath();
             [[.08, .1], [.08, .52], [.92, .52], [.92, .1]].forEach(([u, v], k) => { const [x, y] = map(u, v); (k ? g.lineTo : g.moveTo).call(g, x * sx, y * sy); }); g.closePath(); }
      g.fillStyle = gr; g.fill("evenodd"); g.restore();
    });
    if (opts.glare !== false) {   // sleeve glare sweeping across the page
      const gx = (.5 + tilt * .45) * W, gy = (.4 - tilt * .2) * H, gl = g.createRadialGradient(gx, gy, 0, gx, gy, W * .25);
      gl.addColorStop(0, `rgba(255,255,255,${opts.glareAlpha ?? .35})`); gl.addColorStop(1, "rgba(255,255,255,0)");
      g.fillStyle = gl; g.fillRect(-W, -H, 3 * W, 3 * H);
    }
  }
  frame(); c.timer = setInterval(frame, 50);
  return c;
};
// Run the foil burst against a simulated stream; returns per-card {want, got, art, text}
window.foilTest = async (seed, kinds, opts = {}) => {
  const p = await TP.make(seed, {photoW: 1440, photoH: 1920, renderScale: 1});
  const c = foilStream(p, kinds, opts), v = $("video");
  v.srcObject = c.captureStream(20); stream = v.srcObject; await new Promise(r => setTimeout(r, 600));
  const res = await foilBurst(true); clearInterval(c.timer);
  const st = res.stats || [];
  return {why: res.why, frames: res.frames, ok: kinds.filter((k, i) => res.results && res.results[i] === k).length + "/" + kinds.length,
    cells: kinds.map((k, i) => `${k}->${res.results ? res.results[i] : "-"} art=${st[i]?.art?.toFixed(3)} text=${st[i]?.text?.toFixed(3)}`)};
};
// Whole app pipeline (detect -> refine/snap -> orientation/backs -> identify) on a synthetic page, optionally
// turned by rot x 90 degrees. Order-free scoring: the picks are compared with the true cards as a multiset.
window.e2ePipe = async (nPages, seed0 = 500, rot = 0, opts = {}) => {
  let n = 0, ok = 0, sure = 0, sureWrong = 0, t = 0, flips = 0; const miss = [];
  for (let s = seed0; s < seed0 + nPages; s++) {
    const p = await TP.make(s, opts), src = p.canvas;
    const cv = document.createElement('canvas'), odd = rot % 2;
    cv.width = odd ? src.height : src.width; cv.height = odd ? src.width : src.height;
    const g = cv.getContext('2d'); g.translate(cv.width / 2, cv.height / 2); g.rotate(rot * Math.PI / 2); g.drawImage(src, -src.width / 2, -src.height / 2);
    const t0 = performance.now(); page = null;
    await pageFromImage(cv, [[0, 0], [cv.width, 0], [cv.width, cv.height], [0, cv.height]]);
    if (!page) { $("pageEdit").hidden = true; n += p.truth.filter(Boolean).length; miss.push(s + ': editor'); continue; }
    while (page.cells.some(c => c.state === 'reading')) await new Promise(r => setTimeout(r, 200));
    t += performance.now() - t0; flips += !!page.flipped;
    const want = p.truth.filter(Boolean).map(x => x.id);
    n += want.length;
    const left = [...want];
    for (const c of page.cells) {
      if (!c.pick) continue;
      const k = left.indexOf(c.pick.id);
      if (k >= 0) { ok++; left.splice(k, 1); if (c.state === 'sure') sure++; }
      else { if (c.state === 'sure') { sure++; sureWrong++; } miss.push(`${s}: got ${c.pick.n} ${c.pick.num} [${c.state}]`); }
    }
    left.forEach(id => miss.push(`${s}: missed ${byId.get(id).n} ${byId.get(id).num}`));
    $("pageReview").hidden = true;
  }
  return {rot, cards: n, exact: (100 * ok / n).toFixed(1) + '%', sure: (100 * sure / n).toFixed(0) + '%', sureButWrong: sureWrong, flippedPages: flips, secPerPage: (t / nPages / 1000).toFixed(1), miss: miss.slice(0, 12)};
};
// Live lock-on test: a real page photo shown as video frames with hand shake (random drift + jitter),
// running the same detect -> fitGrid -> steadiness check as liveTick. Returns per-frame found counts and
// how many frames it took to lock on (steady for `need` ticks).
window.lockBench = async (url, opts = {}) => {
  let img = url; if (typeof url === 'string') { img = new Image(); img.src = url; await img.decode(); }
  else img = {naturalWidth: url.width, naturalHeight: url.height, src: url}, img = Object.assign(url, {naturalWidth: url.width, naturalHeight: url.height});
  const W = opts.w || 1440, H = opts.h || 1080, frames = opts.frames || 40, R = TP.rng ? TP.rng(opts.seed || 1) : Math.random;
  const c = document.createElement('canvas'); c.width = W; c.height = H; const g = c.getContext('2d');
  const rnd = () => (opts.seed ? (Math.sin(opts.seed * 9301 + (lockBench.k = (lockBench.k || 0) + 1) * 49297) * 233280 % 1 + 1) % 1 : Math.random()) - .5;
  let dx = 0, dy = 0, found = [], lockAt = -1, st = {prev: null, steady: 0};
  for (let f = 0; f < frames; f++) {
    dx = dx * .8 + rnd() * W * (opts.shake ?? .006); dy = dy * .8 + rnd() * H * (opts.shake ?? .006);   // slow drift + jitter
    const sc = (opts.fill || .92) * Math.min(W / img.naturalWidth, H / img.naturalHeight);
    g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = '#222'; g.fillRect(0, 0, W, H);
    g.filter = opts.blur ? `blur(${(Math.abs(rnd()) * opts.blur).toFixed(1)}px)` : 'none';
    g.drawImage(img, W / 2 - img.naturalWidth * sc / 2 + dx, H / 2 - img.naturalHeight * sc / 2 + dy, img.naturalWidth * sc, img.naturalHeight * sc);
    g.filter = 'none';
    const r = await liveStep(c, W, H, st);
    found.push(r.found);
    if (r.capture && lockAt < 0) { lockAt = f; if (!opts.all) break; }
  }
  return {lockAt, found: found.join(',')};
};
