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
