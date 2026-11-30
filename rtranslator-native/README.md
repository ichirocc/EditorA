# rtranslator-native

A pure-Rust replacement for the whole C++ NDK layer of
[RTranslator](https://github.com/niedev/RTranslator) (verified against
commit `ae96b00`). One library, `librtranslator_native.so`, exports the
same 26 JNI functions as the five C++ libraries it replaces, so the Java
code only needs its `System.loadLibrary` calls changed.

| C++ library (base) | Rust module | Real-data verification against the base C++ |
| --- | --- | --- |
| `cache_container_native` (`CacheContainerNative.cpp`) | `cache_container` | unit tests + JNI test |
| `sentencepiece-interface` (niedev/sentencepiece) | `sentencepiece` | ids, pieces, decode: **identical on 20,032 lines** for the NLLB (BPE) and Madlad (Unigram) models |
| `fasttext-lib` (niedev/fastText) | `fasttext` | label and probability **bit-identical on 20,032 lines** (arm64 FMA and non-FMA builds) |
| `dictionary_translator_interface` (SQLite + protobuf) | `sqlite`, `dictionary` | all **144 dictionaries / 5.6M entries identical** |
| `bergamot_translator_interface` (bergamot + Marian + ssplit + PCRE2) | `marian`, `bergamot` | **4,000/4,000 translations identical** (ja→en, en→ja, 2,000 OPUS-100 sentences each) and **pivot ja→en→de identical** to bergamot built for arm64 and run under qemu; every attention and LayerNorm tensor bit-identical |

No C or C++ is compiled: the SQLite reader, protobuf decoder, PCRE2
sentence-splitting rules (with PCRE2 10.39's own Unicode tables), ruy
int8/float GEMM, NEON math functions and Marian's transformer are all
reimplemented in Rust. The only dependency is the `jni` crate.

## Exactness notes

Bit-exactness was obtained by reproducing what the arm64 build of the base
actually executes, not just what the source says:

* clang's `arm_neon.h` defines `vmlaq_f32` as `a + b*c`, which
  `-ffp-contract=on` fuses — so `exp_ps` starts with an FMA;
* LayerNorm is compiled under a fast-math pragma; the Rust code follows
  the arm64 instruction sequence (two 4-lane accumulators, pairwise
  reduction, reciprocal multiply, and different association in the two
  halves of each 8-element block);
* ruy's generic float kernel applies one depth level late for three
  quadrants of each 8×8 tile when depth ≥ 8;
* fastText dot products use FMA on arm64 (NDK clang contraction), plain
  multiply-add elsewhere.

Behaviour that is inherently non-deterministic in the base app is
reproduced in its deterministic form:

* ruy picks a different float kernel on in-order (A55-like) and X1 cores,
  and those kernels round differently, so the base's results depend on
  which CPU core runs the thread; the generic kernel is reproduced. On the
  target phone (Pixel 10 Pro XL: Cortex-X4/A725/A520) no core is A55-ish or
  X1, so ruy uses this kernel on every core and the reproduction is exact
  regardless of scheduling;
* bergamot orders sentences of *different* requests by heap address
  (`shared_ptr` comparison). RTranslator always passes a single text, for
  which ordering is by sentence index and fully deterministic.

Kept on purpose for fidelity: Java strings are processed as the Modified
UTF-8 bytes `GetStringUTFChars` returns, like the C++ code (so text with
emoji is not translated by Bergamot, exactly as before). Deliberate
fixes: `SentencePieceProcessorJava.decodeNative` works (the C++ version
wrote through an uninitialized pointer), and errors that used to abort the
process (e.g. a missing fastText model) raise a Java `RuntimeException`.

ONNX Runtime (Whisper, NLLB, Madlad, HY-MT) is a Java/AAR dependency of
RTranslator, not part of its NDK layer, and is unchanged.

## Building

```sh
cargo test                                             # unit tests
ANDROID_NDK_HOME=/path/to/ndk ./build-android.sh       # arm64-v8a (add armeabi-v7a x86_64 if needed)
```

Output: `dist/jniLibs/<abi>/librtranslator_native.so` (16 KB page aligned,
needs only libc/libm/libdl). Prebuilt arm64-v8a, armeabi-v7a and x86_64
libraries are included in `dist/`.

## Using it in RTranslator

`integration/rtranslator-use-rust-native.patch` (applies to RTranslator
`ae96b00`) removes the CMake build, loads `rtranslator_native` instead of
the five C++ libraries, and adds the arm64 library under `jniLibs`:

```sh
cd RTranslator && git apply /path/to/rtranslator-use-rust-native.patch
```

## Verification tools

* `examples/spm_cli.rs`, `ft_cli.rs`, `dict_dump.rs`, `bergamot_cli.rs` —
  command-line front ends used for the differential tests above (the
  bergamot CLI has the same interface as a C++ harness that mirrors
  `BergamotTranslator.cpp`);
* `MARIAN_DUMP=<file>` makes the Marian port write checksums of
  intermediate tensors, in the format of an instrumented C++ build;
* `jni-test/run.sh` — exercises all 26 JNI entry points from Java with the
  real model files.

## Known limitations / next steps

* Not yet run on a physical device (the arm64 code path was validated
  under qemu against the C++ arm64 build; on a phone, `expf`/`sinf`/
  `cosf` come from bionic, as they do for the base app).
* Speed: on arm64 the int8 dot product uses `SDOT` when the CPU has the
  dot-product extension (detected at run time) and a NEON
  `SMULL`/`SADALP` kernel otherwise; outputs are identical on both paths
  (300/300 sentences, checked under qemu as Cortex-A53 and as a dotprod
  CPU). int8 GEMMs are additionally split across up to 4 threads
  (`RTRANSLATOR_THREADS` overrides; each output is an independent exact
  integer, so results do not change): 1.9x faster on a 4-core x86 host.
  Real-device timing is still to be measured.
* Bergamot options RTranslator does not use are rejected explicitly:
  beam size > 1, float32 (non-intgemm) models, HTML mode, quality scores.


## ONNX Runtime replacement (Java drop-in)

`java/ai/onnxruntime/` is a drop-in replacement of the `ai.onnxruntime` Java
API RTranslator uses (`OrtEnvironment`, `OrtSession` + `SessionOptions` +
`Result`, `OnnxTensor`, `OnnxValue`, `OnnxJavaType`, `OrtException`,
`extensions.OrtxPackage`), including the private members RTranslator reaches
by reflection (`OnnxTensor.getBuffer()`, `Result(String[], OnnxValue[],
boolean[])`). Sessions run on the Rust interpreter through `src/jni_ort.rs`;
string outputs are created with `NewStringUTF` like onnxruntime's binding.
Session options are accepted and ignored: results were verified to be
identical for the options RTranslator uses (EXTENDED_OPT / NO_OPT, any thread
count).

Host test (`jni-test/ort/OrtShimTest.java`): all four NLLB models run through
the Java API give outputs byte-identical to arm64 onnxruntime 1.30.0
(cortex-a710 / SVE2 reference, EXTENDED_OPT).

`integration/make-patch.sh /path/to/RTranslator` regenerates
`integration/rtranslator-use-rust-native.patch`, which removes the CMake build
and the onnxruntime-android / onnxruntime-extensions-android dependencies,
loads `librtranslator_native.so` everywhere, and adds the Java package and the
arm64 library. The patched app was not built here (no Android SDK); the
classes that use the ORT API were compile-checked against the drop-in.

### Interpreter performance
Weights are no longer copied per run (initializers are looked up in place).
Integer GEMMs (DynamicQuantizeMatMul / MatMulIntegerToFloat) use a
column-contiguous loop with the zero-point term factored out (identical
integers), float MatMul keeps each output's MLAS fma order and is vectorised
across columns; both split columns across threads (RTRANSLATOR_THREADS).
Host timings (x86, 4 cores, hardware FMA), before -> after: NLLB encoder
9.8 s -> 0.21 s, NLLB decoder step 2.0 s -> 0.10 s, Whisper decoder step
1.3 s -> 0.32 s. All models remain end-to-end bit-exact. Real-device timing
is still to be measured.
