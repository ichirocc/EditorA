"""Runs an ONNX model with onnxruntime exposing every intermediate value and
writes inputs + all values to a simple binary file read by examples/onnx_check.rs.
usage: ort_dump.py model.onnx out.bin input_spec.py  (input_spec defines INPUTS dict of numpy arrays)"""
import sys, struct, numpy as np, onnx, onnxruntime as ort
model_path, out_path, spec = sys.argv[1:4]
ns = {"np": np}; exec(open(spec).read(), ns); inputs = ns["INPUTS"]
m = onnx.load(model_path)
existing = {o.name for o in m.graph.output}
for node in m.graph.node:
    for o in node.output:
        if o and o not in existing:
            m.graph.output.append(onnx.ValueInfoProto(name=o)); existing.add(o)
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
names = [o.name for o in sess.get_outputs()]
vals = sess.run(names, inputs)
codes = {np.dtype('float32'): 1, np.dtype('int64'): 7, np.dtype('int32'): 6, np.dtype('bool'): 9, np.dtype('uint8'): 2, np.dtype('int8'): 3}
with open(out_path, "wb") as f:
    def w(name, a):
        a = np.require(np.asarray(a), requirements="C")  # keeps 0-d scalars 0-d
        if a.dtype not in codes: return
        nb = name.encode(); f.write(struct.pack("<I", len(nb))); f.write(nb)
        f.write(struct.pack("<iI", codes[a.dtype], a.ndim)); f.write(struct.pack(f"<{a.ndim}Q", *a.shape)); f.write(a.tobytes())
    for k, v in inputs.items(): w("@in:" + k, v)
    for k, v in zip(names, vals): w(k, v)
print(len(names), "values dumped")
