# Double-click (or run) to start the card scanner.
Set-Location $PSScriptRoot
if (-not (Test-Path "data\cards.json")) { py build_db.py }
Start-Process "http://localhost:8765"
py -m http.server 8765 --bind 127.0.0.1
