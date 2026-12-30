#!/usr/bin/env bash
# Compiles test/msl/runtime.metal into a metallib, runs it on the Metal GPU,
# and checks the outputs against expected GLSL values.

set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
STD="${METAL_STD:-metal3.1}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

xcrun -sdk macosx metal -std="$STD" -c "$DIR/runtime.metal" -o "$TMP/runtime.air"
xcrun -sdk macosx metallib "$TMP/runtime.air" -o "$TMP/runtime.metallib"
xcrun -sdk macosx swiftc "$DIR/runtime.swift" -o "$TMP/runtime"
"$TMP/runtime" "$TMP/runtime.metallib"
