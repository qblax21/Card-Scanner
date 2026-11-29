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
2. Fit the page into the yellow grid and tap **Scan page**. For the sharpest photo, tap **Phone camera** instead. That uses your phone's own camera app.
3. Drag the 4 yellow corners onto the outer corners of the cards, then tap **Scan 9 cards**.
4. Check the page: green = sure, yellow = double-check, grey = no match. Tap any picture to pick a different card or search, set the printing and **how many you have**, then tap **Add cards**.

You can also choose several page photos at once in **Photos (bulk)**. You line up each page in turn.

### One card at a time
- **Camera:** hold one card inside the yellow box (name above the top line, number below the bottom line) and tap the box or **Scan card**.
- **Photos (bulk):** pick lots of card photos at once (one card per photo, upright, filling most of the frame).
- Confident matches are added automatically. Otherwise tap the right card, or tap a printing chip (Norm / Rev / Holo) to add it as that printing.
- If a card can't be read, type it in the search box, e.g. `charizard 4/102` or `umbreon vmax evolving`.
- In **Collection**, change printing, condition and quantity. The list is saved on that phone, in that browser.

## Import into Collectr
1. Tap **Export**. On a phone it opens the share menu: pick your email app.
2. Send it to **import@getcollectr.com** from the email address your Collectr account uses.
3. Collectr says it takes about 2–3 business days, and they email you when it's done.

## How it updates
A GitHub Action rebuilds the card list and prices from tcgcsv.com (a TCGplayer mirror) every day and redeploys the site. You can also run it by hand from the Actions tab.

## Run it on a PC instead
Run `start.ps1`. It downloads the card list the first time (`py build_db.py`) and opens http://localhost:8765.
