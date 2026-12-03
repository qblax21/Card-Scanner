# Card Scanner

Scan Pokémon cards with your phone camera (or a batch of photos), then export a CSV that Collectr imports for free.

**App:** https://qblax21.github.io/Card-Scanner/

## Put it on your phone
- **iPhone (Safari):** open the link → Share → **Add to Home Screen**.
- **Android (Chrome):** open the link → ⋮ menu → **Add to Home screen** / **Install app**.

It then opens full-screen like a normal app. After the first load it also works offline.

## Use it
### Binder pages (fastest)
1. Pick **a binder page of 9 (3×3)** (or 12 / 4) at the top.
2. Point the camera at the page. Cards get a **green outline** as they're found. **Dashed yellow** means a pocket it worked out from the grid.
3. Hold roughly steady and it **scans by itself** once the dots fill up (●●●), or tap the camera view / **Scan page**. A little hand wobble is fine.
4. Check the page: green = sure, yellow = double-check, grey = no match. Tap any picture to pick a different card or search, set the printing and **how many you have**, then tap **Add cards**. **Adjust** lets you place the page corners by hand if the grid was off.

**Photos (bulk)** works the same way with page photos from your gallery. The cards are found automatically.

Sideways or upside-down pages are fine: the app works out which way up the cards are. Pockets showing a **card back** or an **empty pocket** are marked as such and skipped. Dim or yellow lamp light is evened out before matching, though good light still helps.

### One card at a time
- Pick **one card at a time**, then just show cards to the camera one after another. Each card is scanned once when held steady, then it waits for the next one.
- Confident matches are added automatically. Otherwise tap the right card, or a printing chip (Norm / Rev / Holo) to add it as that printing.
- If a card can't be matched, type it in the search box, e.g. `charizard 4/102` or `umbreon vmax evolving`.
- In **Collection**, change printing, condition and quantity. The list is saved on that phone, in that browser.

### Copies behind the front card (optional)
By default each pocket is simple: a finish (tap to switch) and one quantity. If you have the same card in more than one finish (48 cards, mostly EX-era, come in Normal, Reverse and Holo), tap **+ other finish**: each finish gets its own row. If you keep duplicates behind the front card, tick **Copies behind the front card** at the top of the check-the-page screen (remembered on that phone). Each pocket then becomes a small stack:
- **Front: Rev ⇄** is the card you see. Tap it to switch its finish.
- Each finish in the pocket has its own counter, e.g. `− Rev 1 +` and `− Norm 3 +`.
- **+Norm / +Rev / +Holo** adds a copy behind the front card (a new counter appears). Tap + again for more.
- Switching the front's finish (by tap, ✨ foil check or the Whole page buttons) only moves the front card. The copies behind stay as they are.
- Each finish becomes its own line in the collection and the Collectr CSV.

### Holo / reverse holo
A photo can't show which finish a card is (Normal and Reverse Holo share one TCGplayer picture), so:
- Cards that only come in one finish are set automatically.
- **Tap a card's printing button** on the check-the-page screen to switch it (Norm → Rev → Holo…).
- **Whole page: Normal / Reverse / Holo / Auto** sets every card on the page at once (only to finishes that card actually comes in). Your choice is remembered for the next pages. **New cards as…** on the camera screen sets the same default.
- **✨ Foil check (beta):** after the shot, tilt the phone slowly for a second. Foil shifts colour as the light angle changes and ink doesn't: changes in the artwork suggest **Holo**, changes everywhere except the artwork suggest **Reverse**. Suggestions are marked ✨ and you can tap to change them. Tested only on simulated foil so far (84% right on unseen test pages), so check the ✨ ones.

### How cards are recognized
0. **Clean-up.** Pockets the first pass missed are searched again close up and snapped onto the card's edges; colours are evened out; the page is turned the right way up (whichever way matches real cards better); card backs and empty pockets are set aside.
1. **Picture search.** Every TCGplayer card image has a fingerprint (MobileNetV2 features, `build_index.py`). The photo's fingerprint is compared against all ~27,000.
2. **Keypoint check.** When the top artworks are close, fine details are matched between the photo and each candidate image (ORB + RANSAC).
3. **Number check.** When the same artwork exists in several sets (reprints), the text reader looks for each candidate's card number.

On synthetic test pages (tilt, glare, blur, sleeve haze, JPEG, see `tools/`), 99.3% of cards were picked exactly right, and no card marked "sure" was wrong.

## Import into Collectr
1. Tap **Export**. On a phone it opens the share menu: pick your email app.
2. Send it to **import@getcollectr.com** from the email address your Collectr account uses.
3. Collectr says it takes about 2–3 business days, and they email you when it's done.

## How it updates
A GitHub Action rebuilds the card list and prices from tcgcsv.com (a TCGplayer mirror) every day, fingerprints any new cards, and redeploys the site. You can also run it by hand from the Actions tab. Big files are cached on the phone until they change.

## Run it on a PC instead
Run `start.ps1`. It downloads the card list the first time (`py build_db.py`) and opens http://localhost:8765. For picture search locally, also run `build_index.py` (needs `pip install onnxruntime numpy pillow`; the first run takes about 25 minutes).
