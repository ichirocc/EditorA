# onnxruntime reference tooling (arm64 / phone focus)

RTranslator ships `onnxruntime-android:1.30.0`. The exact arm64 kernels are
reproduced from the official `onnxruntime==1.30.0` manylinux aarch64 wheel
(`libonnxruntime.so.1.30.0`), run under `qemu-aarch64`:

1. `ort_prep.py model.onnx model_all.onnx inputs.bin spec.py` (host): exposes
   every intermediate value as a graph output and writes the inputs.
2. `ort_dump_arm` (built from `ort_dump_arm.cc` with `aarch64-linux-gnu-g++`
   against the AAR's C/C++ headers): runs the model and dumps every value.
3. `cargo run --example onnx_check -- model.onnx dump.bin`: runs every node of
   the Rust interpreter on the reference inputs and reports exact / close /
   wrong outputs per operator.

`ort_dump.py` does the same with the x86 onnxruntime Python package (x86 work
is on hold; the phone is the target).

## Findings so far (arm64 onnxruntime 1.30.0)

* LayerNormalization: per element the output is `(x - mean) / std`-like, but
  `mean` and `std` are NOT IEEE `sum/N` and `sqrt`: for a row of 1023 ones and
  one zero (N = 1024) the kernel's mean is 0x1.ff7ffap-1 (0.99902326), 3 ulps
  below the exactly representable 1023/1024. This points to NEON reciprocal /
  reciprocal-square-root estimates (FRECPE/FRSQRTE + FRECPS/FRSQRTS Newton
  steps). Next: emulate those instructions and fit the step count.
* `probe.py` runs any single operator on the arm64 build with crafted inputs.

## LayerNorm (solved)
Located via RTTI (`LayerNormImpl::ComputeWithoutContext<float,float>` invoker 0x5b2500 ->
ComputeJob 0xdab2e0). arm64 ORT 1.30.0 uses Welford: `d=x-mean; mean+=d/(i+1); m2=fma(d,x-mean,m2)`,
`std=sqrt(m2/N+eps)`, `y=fma(gamma,(x-mean)/std,beta)`. Now bit-exact on all NLLB encoder LayerNorms.

## IMPORTANT: emulated CPU selects kernels
qemu-aarch64's default `-cpu max` has SVE/SME, so ORT picks SVE MLAS kernels. Phones
without SVE (most Snapdragon Android) use NEON kernels: generate references with
`qemu-aarch64 -cpu cortex-a76` (probe.py honours `QEMU_CPU`). Reference: nllb_enc_a76.bin.

## Softmax (solved)
MlasComputeSoftmax: max; exp via MLAS polynomial (constant table at file offset 0x13586f0:
poly 0x3ab4a000,0x3c092f6e,0x3d2aadad,0x3e2aaa28,0x3efffffb,1,1; clamp -88.3762589);
sum: one 4-lane accumulator, reduce (l0+l1)+(l2+l3), scalar tail (verified up to N=1500);
output *= 1/sum. Bit-exact on 1200 random rows and all NLLB encoder Softmax nodes.

## MatMul / FusedMatMul (solved)
MLAS SGEMM NEON: per output, fma chain over k within K-blocks of 256 (MLAS_SGEMM_STRIDEK),
alpha applied to each block, blocks added to C. NLLB encoder (fp32 nodes): 635/635 bit-exact.

## Quantized ops (src/onnx/quant.rs)
DynamicQuantizeLinear / DequantizeLinear / DynamicQuantizeMatMul / MatMulIntegerToFloat:
uint8 dynamic params (range incl. 0, scale=(max-min)/255, zp=rne(-min/scale)), q=rne(x/scale)+zp,
exact int32 accumulation, y = acc * (a_scale*b_scale[j]) (+bias).
**NLLB encoder end-to-end (E2E=1 onnx_check): all 672 intermediates and the output bit-identical
to arm64 ORT 1.30.0 (cortex-a76).** MatMulIntegerToFloat / DynamicQuantizeLinear still to be
verified on the decoder.

## NLLB: all models end-to-end bit-exact (cortex-a76 reference)
encoder 672, decoder 1087, cache_initializer 87, embed_and_lm_head 5 intermediates — all identical,
graph outputs identical. Input specs in tools/specs/.

## Whisper ops (solved)
- Erf / Gelu: MlasComputeErf (constant table at file offset 0x13587f0); Gelu = (0.5*x)*(erf(x/sqrt2)+1).
  4000/3000 random probes bit-exact.
- STFT (src/onnx/signal.rs): ORT dft.cc — radix-2 FFT (twiddles via sinf/cosf at bit-reversed
  slots, butterfly contractions `first`=fma(Vr,or,-(Vi*oi)) / fma(Vr,oi,Vi*or), `second` im
  =fma(Vi,or,Vr*oi)), Bluestein chirp-z (M=1024 for n_fft=400) for non-power-of-2 lengths.
- Log: Eigen rational plog for packets of 4, scalar logf tail.
- MatMul K-block: 256 when B is a constant (prepacked); otherwise MlasSgemmOperation's rule
  (StrideN=StrideK=128; N>=K: halve K while K/2>=K_dim; else double K while StrideN>16 && StrideN/2>=N).
**Whisper_initializer (audio -> log-mel) end-to-end bit-exact (31/31).** NLLB still 100%.

- MatMul with M == 1 and dynamic B: MLAS GEMV path, a single fma chain over all of K.
**Whisper decoder (950/950) and cache initializer (87/87) end-to-end bit-exact.**


## Target device: Pixel 10 Pro XL (Tensor G5, Cortex-X4/A725/A520, Armv9.2, SVE2 128-bit, i8mm, bf16)
References are now generated with `qemu-aarch64 -cpu cortex-a710` (Armv9, SVE2 128-bit, i8mm,
bf16, no SME), the closest qemu model. Versus the NEON-only cortex-a76 reference, only
Softmax changes: ORT's MLAS uses its SVE SumExp kernel (FEXPA 2^(i/64) table, degree-2
polynomial, two 4-lane accumulators per 8 elements, lane-wise add, FADDV tree, * 1/sum;
see tools/smx_sve.py). The Rust interpreter defaults to this SVE path
(`RTRANSLATOR_ORT_NEON=1` restores the NEON kernels).
All NLLB models and Whisper initializer/decoder/cache-initializer: end-to-end bit-exact
against the a710 reference.

## App session conditions
RTranslator creates NLLB sessions with EXTENDED_OPT and Whisper sessions with NO_OPT, with
the default (all-core) intra-op thread count. `ort_dump_arm` now takes optlevel 0|1|2|99,
`ORT_THREADS=n` and `ORT_OPTIMIZED_OUT=path`. On arm64 ORT 1.30.0, EXTENDED only
constant-folds Concat nodes in the NLLB graphs (no numeric fusions); final outputs of all
NLLB models under EXTENDED, and NLLB/Whisper with 8 threads, are identical to the Rust
interpreter.
**Whisper encoder end-to-end bit-exact (601/601) against the cortex-a710 reference.**
All 9 RTranslator ONNX models (NLLB x4, Whisper x5 incl. detokenizer) are now reproduced.
NLLB embed_and_lm_head with use_lm_head=false (embedding branch): bit-exact (a710, EXTENDED).

## onnxruntime 1.31.1 (MagiTranslator's version)
arm64 1.31.1 (PyPI aarch64 wheel; /home/user/ref/ort-arm-1311) gives byte-identical outputs to
1.30.0 for every NLLB/Whisper model, so all previous results carry over.

## MADLAD / HY-MT operators (src/onnx/ops2.rs), verified on 1.31.1 / cortex-a710
- Tanh, Sigmoid: MLAS rational approximations (constant tables at 0x135b100 / 0x135b138).
- Sin, Cos: Eigen psincos_float (FMA variant), packets of 4, scalar libm tail.
- ReduceMean (last axis): Eigen redux with alignment: each row starts (row*D mod 4) floats after a
  16-byte boundary, leading elements up to alignment are scalar, 2 packet accumulators,
  reduce (l0+l1)+(l2+l3), then head and tail added in order; / D.
- SimplifiedLayerNormalization / SkipSimplifiedLayerNormalization: sum of rounded squares in order
  (fused for the d%4 tail), x / sqrt(ms+eps) * gamma.
- Pow (2 -> x*x), Sqrt, Neg, Abs, Min, Greater/Less/LessOrEqual, And, Range, Flatten, ScatterND.
tools/specs/mk_ops2.py test model: 21/21 outputs bit-exact. Still missing: MatMulNBits.

## MatMulNBits (accuracy_level 4), arm64 1.31.1 with i8mm — src/onnx/quant.rs
Found by tracing executed translation blocks (`qemu -d exec,nochain -dfilter <lib range>`) and gdb
breakpoints (library base 0x400000870000 under qemu-user), then dumping the packed operands.
- 4 bit (MADLAD): smmla kernel (0x120e3c0). A quantised per 128-block: r = 127/amax,
  q = rne(a*r), sa = 1/r (not amax/127!), Aterm = sa*sum(q); B as (w-8)*16 with scale sb/16 and
  Bterm = sb*(8-zp). Per block: acc = fma(Bterm, Aterm, acc); acc = fma(float(dot), (sb/16)*sa, acc).
- 8 bit (HY-MT): usdot kernel (0xec0c6c), quantiser 0xbc72ec: sa = amax/127, unsigned w;
  acc = fma(float(sum q*w), sb*sa, acc) over blocks; correction SGEMM sum_b fma(sa*sum(q), -(zp*sb))
  added at the end (corr + acc).
Probe cases (M = 1/3/5/8): bit-exact.

## EXTENDED_OPT rewrites MADLAD / HY-MT graphs (ORT 1.31.1)
Unlike NLLB/Whisper, the MADLAD and HY-MT graphs are changed by EXTENDED optimisation:
MADLAD: Pow/ReduceMean/Sqrt/Div -> SimplifiedLayerNormalization, tanh-Gelu -> FastGelu,
MatMul+Transpose -> FusedMatMul; HY-MT: Sigmoid*x -> QuickGelu, MatMul -> FusedMatMul,
DequantizeLinear 1 -> 3. The interpreter must apply the same rewrites (TODO).

## EXTENDED rewrites reproduced (src/onnx/fuse.rs) — MADLAD / HY-MT done
`Session::load_with_level(path, level)` (the Java SessionOptions level is passed through) applies
SimplifiedLayerNormFusion, FastGeluFusion, MatmulTransposeFusion and MatMulScaleFusion at level >= 2.
New kernels: FastGelu (t = v*fma(B*v, v, C), MLAS tanh, (0.5v)(t+1); C=0x3f4c422a, B=0x3d122279),
QuickGelu (v*logistic(alpha*v)); 8-bit MatMulNBits N mod 4 remainder columns (4-lane usdot partials,
lane-wise fma per block, (l0+l1)+(l2+l3), + correction). External tensor data supported.
Original model files + Rust rewrites vs arm64 ORT 1.31.1 EXTENDED (cortex-a710), end to end:
MADLAD encoder, decoder, cache initializer, embed and HY-MT: all outputs bit-identical.
NLLB / Whisper graphs are unchanged by the pass.
