#!/usr/bin/env bash
# Builds librtranslator_native.so for Android with the NDK's clang as linker.
# Usage: ANDROID_NDK_HOME=/path/to/ndk ./build-android.sh [abi...]
# ABIs: arm64-v8a (default, the only ABI RTranslator ships), armeabi-v7a, x86_64
set -euo pipefail
: "${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME to the NDK directory}"
API=${ANDROID_API:-28}   # RTranslator's minSdkVersion
TC="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$(uname -s | tr A-Z a-z)-x86_64/bin"
OUT=${OUT:-dist/jniLibs}
ABIS=("${@:-arm64-v8a}")
for abi in "${ABIS[@]}"; do
  case "$abi" in
    arm64-v8a)   T=aarch64-linux-android;   CC=aarch64-linux-android$API-clang ;;
    armeabi-v7a) T=armv7-linux-androideabi; CC=armv7a-linux-androideabi$API-clang ;;
    x86_64)      T=x86_64-linux-android;    CC=x86_64-linux-android$API-clang ;;
    *) echo "unknown ABI $abi"; exit 1 ;;
  esac
  rustup target add "$T" >/dev/null
  V=$(echo "$T" | tr a-z- A-Z_)
  # 16 KB page alignment (required on Android 15+ devices with 16 KB pages)
  env "CARGO_TARGET_${V}_LINKER=$TC/$CC" "CARGO_TARGET_${V}_RUSTFLAGS=-C link-arg=-Wl,-z,max-page-size=16384" cargo build --release --features jni --lib --target "$T"
  mkdir -p "$OUT/$abi"
  "$TC/llvm-strip" --strip-unneeded -o "$OUT/$abi/librtranslator_native.so" "target/$T/release/librtranslator_native.so"
  echo "built $OUT/$abi/librtranslator_native.so"
done
