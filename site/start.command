#!/bin/sh
# Double-click to open the page. The first time it fetches the two libraries, which needs Node.js.
cd "$(dirname "$0")" || exit 1
[ -d vendor/ort ] && [ -d vendor/transformers ] || (cd .. && npm ci && npm run vendor) || { echo "Install Node.js from https://nodejs.org and try again."; exit 1; }
(sleep 1; open "http://localhost:8729") &
exec python3 -m http.server 8729 --bind 127.0.0.1
