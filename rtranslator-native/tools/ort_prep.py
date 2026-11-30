"""Host-side preparation for ort_dump_arm: writes a copy of the model with every
intermediate as an output, and the inputs in dump format.
usage: ort_prep.py model.onnx model_all.onnx inputs.bin input_spec.py"""
import sys, struct, numpy as np, onnx
src, dst, inbin, spec = sys.argv[1:5]
ns = {"np": np}; exec(open(spec).read(), ns)
m = onnx.load(src); have = {o.name for o in m.graph.output}
for n in m.graph.node:
    for o in n.output:
        if o and o not in have: m.graph.output.append(onnx.ValueInfoProto(name=o)); have.add(o)
onnx.save(m, dst)
codes = {np.dtype('float32'): 1, np.dtype('int64'): 7, np.dtype('int32'): 6, np.dtype('bool'): 9, np.dtype('uint8'): 2, np.dtype('int8'): 3}
with open(inbin, "wb") as f:
    for k, a in ns["INPUTS"].items():
        a = np.require(np.asarray(a), requirements="C"); nb = ("@in:" + k).encode()
        f.write(struct.pack("<I", len(nb))); f.write(nb); f.write(struct.pack("<iI", codes[a.dtype], a.ndim)); f.write(struct.pack(f"<{a.ndim}Q", *a.shape)); f.write(a.tobytes())
