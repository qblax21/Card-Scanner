"""Download every Pokemon card (with its TCGplayer Product ID) from tcgcsv.com
into data/cards.json for the scanner. Re-run any time to pick up new sets.

    py build_db.py            # English cards
    py build_db.py --jp       # also include Japanese cards
"""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://tcgcsv.com/tcgplayer"
CATEGORIES = {3: "English"}
if "--jp" in sys.argv:
    CATEGORIES[85] = "Japanese"

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "cards.json")


def get(url, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "card-scanner/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                print(f"  failed {url}: {e}")
                return {"results": []}
            time.sleep(1.5 * (i + 1))


def ext(p, key):
    for e in p.get("extendedData") or []:
        if e.get("name") == key:
            return e.get("value") or ""
    return ""


def fetch_group(cat, lang, g):
    gid = g["groupId"]
    products = get(f"{BASE}/{cat}/{gid}/products")["results"]
    prices = get(f"{BASE}/{cat}/{gid}/prices")["results"]
    by_pid = {}
    for pr in prices:
        by_pid.setdefault(pr["productId"], []).append(
            [pr.get("subTypeName") or "Normal", pr.get("marketPrice")]
        )
    cards = []
    for p in products:
        number = ext(p, "Number")
        if not number:  # sealed product, not a single card
            continue
        cards.append({
            "id": p["productId"],
            "n": p["name"],
            "c": p.get("cleanName") or p["name"],
            "num": number,
            "r": ext(p, "Rarity"),
            "g": gid,
            "pr": by_pid.get(p["productId"], [["Normal", None]]),
        })
    return cards


def main():
    sets, cards = {}, []
    for cat, lang in CATEGORIES.items():
        groups = get(f"{BASE}/{cat}/groups")["results"]
        print(f"{lang}: {len(groups)} sets")
        for g in groups:
            sets[g["groupId"]] = {
                "name": g["name"], "code": g.get("abbreviation") or "",
                "lang": lang, "date": (g.get("publishedOn") or "")[:10],
            }
        with ThreadPoolExecutor(max_workers=8) as ex:
            for i, res in enumerate(ex.map(lambda g: fetch_group(cat, lang, g), groups), 1):
                cards.extend(res)
                if i % 25 == 0:
                    print(f"  {i}/{len(groups)} sets, {len(cards)} cards")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"built": time.strftime("%Y-%m-%d"), "sets": sets, "cards": cards},
                  f, separators=(",", ":"))
    print(f"Saved {len(cards)} cards from {len(sets)} sets -> {OUT}")


if __name__ == "__main__":
    main()
