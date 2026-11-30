#!/usr/bin/env bash
# End-to-end JNI test: Java classes with RTranslator's package names and
# native signatures call the host build of librtranslator_native.so.
# Usage: ./run.sh <nllb sentencepiece_bpe.model> <fasttext.ftz> <translation_dict_ordered.db> <jaen.yml> <enja.yml> <ende.yml>
set -euo pipefail
cd "$(dirname "$0")"
(cd .. && cargo build --release --features jni --lib)
rm -rf out && javac -encoding UTF-8 -d out $(find . -name "*.java")
java -Dfile.encoding=UTF-8 -cp out JniTest "$PWD/../target/release/librtranslator_native.so" "$@"
