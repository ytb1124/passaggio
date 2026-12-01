#!/bin/sh
# Builds the native Audio Unit renderer used for "Play with my instrument" (desktop sidecar resource).
set -e
cd "$(dirname "$0")/.."
mkdir -p dist/passaggio-au-render
swiftc -O -target arm64-apple-macos12 packaging/au_render/main.swift -o dist/passaggio-au-render/passaggio-au-render
echo "built dist/passaggio-au-render/passaggio-au-render"
