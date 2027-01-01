#!/bin/sh
# Marks the page's files with a version, so browsers never mix a cached brain with a new simulator.
# Run after changing anything in docs/. With --check, only says whether that was forgotten.
set -e
cd "$(dirname "$0")/docs"
new=$( (sed 's/?v=[0-9a-f]*//' index.html; cat app.js brain.js dish.js meters.js style.css worm.wasm lib/three.js data/*) | shasum | cut -c1-10)
[ "$1" = --check ] || { sed "s/?v=[0-9a-f]*/?v=$new/" index.html > index.new && mv index.new index.html; }
[ "$(grep -c "?v=$new" index.html)" = 2 ] || { echo "docs/ changed, run ./stamp.sh" >&2; exit 1; }
