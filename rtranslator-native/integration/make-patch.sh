#!/usr/bin/env bash
# Regenerates integration/rtranslator-use-rust-native.patch against a clean
# RTranslator checkout: removes the five C++ NDK libraries (CMake) and the
# onnxruntime-android / onnxruntime-extensions-android dependencies, loads
# librtranslator_native.so everywhere, adds the drop-in ai.onnxruntime Java
# package (java/) and the arm64 library (dist/jniLibs, run build-android.sh first).
# Usage: integration/make-patch.sh /path/to/rtranslator-checkout
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
SRC=${1:?path to RTranslator git checkout}
WT=$(mktemp -d)/rt
git -C "$SRC" worktree add -q --detach "$WT" HEAD
trap 'git -C "$SRC" worktree remove --force "$WT"' EXIT
cd "$WT"
python3 - <<'PY'
import re, pathlib
g = pathlib.Path("app/build.gradle"); s = g.read_text()
# drop the externalNativeBuild { cmake {...} } inside defaultConfig, keep the ABI filter
s = re.sub(r"\n        externalNativeBuild \{\n            cmake \{.*?abiFilters 'arm64-v8a'\n            \}\n        \}",
           "\n        ndk {\n            abiFilters 'arm64-v8a'   // was set inside the removed CMake block\n        }", s, flags=re.S)
s = re.sub(r"\n    externalNativeBuild \{\n        cmake \{\n            path file\('src/main/cpp/src/CMakeLists.txt'\)\n            version '[^']*'\n        \}\n    \}", "", s)
s = re.sub(r"\n    implementation 'com.microsoft.onnxruntime:onnxruntime-android:[^']*'[^\n]*", "\n    // ONNX Runtime (Maven artifact) replaced by the pure-Rust interpreter (ai.onnxruntime drop-in, librtranslator_native.so)", s)
s = re.sub(r"\n    implementation 'com.microsoft.onnxruntime:onnxruntime-extensions-android:[^']*'[^\n]*", "", s)
assert "externalNativeBuild" not in s and "onnxruntime-android" not in s, "build.gradle layout changed"
g.write_text(s)
for p in pathlib.Path("app/src/main/java").rglob("*.java"):
    t = p.read_text()
    n = re.sub(r'System\.loadLibrary\("(bergamot_translator_interface|fasttext-lib|sentencepiece-interface|dictionary_translator_interface|cache_container_native)"\);',
               'System.loadLibrary("rtranslator_native");  // Rust replacement of the former C++ NDK library', t)
    if n != t: p.write_text(n)
PY
mkdir -p app/src/main/java/ai app/src/main/jniLibs/arm64-v8a
cp -r "$HERE/java/ai/onnxruntime" app/src/main/java/ai/
cp "$HERE/dist/jniLibs/arm64-v8a/librtranslator_native.so" app/src/main/jniLibs/arm64-v8a/
git add -A
git diff --cached --binary HEAD > "$HERE/integration/rtranslator-use-rust-native.patch"
echo "wrote $HERE/integration/rtranslator-use-rust-native.patch ($(git diff --cached --stat HEAD | tail -1))"
