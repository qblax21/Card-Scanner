// Offline support: the app shell is cached on install; the card list is network-first
// (so daily updates show up) and falls back to the cache; OCR files and card images
// are cached the first time they are used.
const VERSION = "v12";
const P = "cardscanner-";  // the github.io origin is shared with other apps, so cache names are prefixed
const SHELL = ["./", "index.html", "vision.js", "back.jpg", "manifest.json", "icons/icon-192.png", "icons/icon-512.png", "icons/apple-touch-icon.png"];

self.addEventListener("install", e => {
  e.waitUntil(caches.open(P + "shell-" + VERSION).then(c => c.addAll(SHELL.map(u => new Request(u, {cache: "reload"})))).then(() => self.skipWaiting()));
});
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(keys => Promise.all(
    keys.filter(k => (k.startsWith(P + "shell-") && k !== P + "shell-" + VERSION) ||
      ["shell-v1", "shell-v2", "ocr", "data", "images"].includes(k))   // unprefixed names used by the first two versions
      .map(k => caches.delete(k))
  )).then(() => self.clients.claim()));
});

async function networkFirst(req, cacheName) {
  const cache = await caches.open(cacheName);
  try {
    const res = await fetch(req);
    if (res.ok) cache.put(req, res.clone());
    return res;
  } catch {
    const hit = await cache.match(req, {ignoreSearch: true});
    if (hit) return hit;
    throw new Error("offline and not cached");
  }
}
// Big files are requested as name?v=<content hash>: keep them until the hash changes, then drop the old copy.
async function versioned(req, cacheName) {
  const cache = await caches.open(cacheName);
  const hit = await cache.match(req);
  if (hit) return hit;
  const res = await fetch(req);
  if (res.ok) {
    await cache.put(req, res.clone());
    const path = new URL(req.url).pathname;
    for (const k of await cache.keys()) { const u = new URL(k.url); if (u.pathname === path && u.search !== new URL(req.url).search) cache.delete(k); }
  }
  return res;
}
async function cacheFirst(req, cacheName) {
  const cache = await caches.open(cacheName);
  const hit = await cache.match(req);
  if (hit) return hit;
  const res = await fetch(req);
  if (res.ok || res.type === "opaque") cache.put(req, res.clone());
  return res;
}

self.addEventListener("fetch", e => {
  const req = e.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin === location.origin) {
    if (url.searchParams.has("v")) return e.respondWith(versioned(req, P + "data"));
    if (url.pathname.includes("/data/")) return e.respondWith(networkFirst(req, P + "data"));
    return e.respondWith(networkFirst(req, P + "shell-" + VERSION));
  }
  // Tesseract (jsdelivr / tessdata) and TCGplayer card images
  if (/jsdelivr\.net|tessdata|tcgplayer-cdn/.test(url.host + url.pathname)) {
    return e.respondWith(cacheFirst(req, P + (url.host.includes("tcgplayer") ? "images" : "ocr")));
  }
});
