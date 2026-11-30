#!/usr/bin/env bash
# Packs source, prebuilt .so files, the integration patch and docs into one zip (excludes build output).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-rtranslator-native-$(date +%Y%m%d-%H%M).zip}
zip -qr "$OUT" rtranslator-native -x 'rtranslator-native/target/*' 'rtranslator-native/jni-test/out/*'
echo "$OUT"
