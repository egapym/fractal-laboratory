#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
npm ci --ignore-scripts --include=dev --prefix .github/pages-build

node --test .github/pages-build/protect-modules.test.cjs

rm -rf dist
mkdir -p dist

# 追跡済みの公開用ファイルだけを成果物に含める。
git ls-files -z -- ':(top,glob)*.html' ':(top,glob)*.css' \
  ':(top,glob)images/*.webp' bootstrap.bundle.min.js embedded-mode.js \
  site-analytics.mjs LICENSE favicon.ico robots.txt |
  while IFS= read -r -d '' file; do
    mkdir -p "dist/$(dirname "$file")"
    cp "$file" "dist/$file"
  done

build_tools=.github/pages-build/node_modules/.bin

node locales/site.cjs dist

find dist -type f \( -name '*.js' -o -name '*.mjs' \) ! -name '*.min.js' -print0 | while IFS= read -r -d '' file; do
  "$build_tools/terser" "$file" \
    --module \
    --compress passes=2 \
    --mangle toplevel \
    --comments false \
    -o "$file"
done

node .github/pages-build/bundle-assets.cjs

find dist -type f -name '*.css' ! -name '*.min.css' \
  -exec node .github/pages-build/minify-css.cjs {} +

find dist -type f -name '*.html' -print0 | while IFS= read -r -d '' file; do
  "$build_tools/html-minifier-terser" "$file" \
    --collapse-whitespace \
    --remove-comments \
    --remove-redundant-attributes \
    --remove-script-type-attributes \
    --remove-style-link-type-attributes \
    --minify-js true \
    -o "$file"
done

