"""Runs a single ONNX operator on the arm64 onnxruntime 1.30.0 (qemu) with
given numpy inputs and returns the outputs. Used to determine kernels'
exact arithmetic.  probe(op_type, inputs: list[(name, array)], outputs: n,
attrs={}, domain='', initializers={})"""
import os, struct, subprocess, tempfile, numpy as np, onnx
from onnx import helper, numpy_helper, TensorProto
HARNESS = os.environ.get("ORT_HARNESS", "/home/user/ref/ort-arm-1311/ort_dump_arm")
NP2ONNX = {np.dtype('float32'): TensorProto.FLOAT, np.dtype('int64'): TensorProto.INT64, np.dtype('int32'): TensorProto.INT32,
           np.dtype('uint8'): TensorProto.UINT8, np.dtype('int8'): TensorProto.INT8, np.dtype('bool'): TensorProto.BOOL}
CODES = {np.dtype('float32'): 1, np.dtype('int64'): 7, np.dtype('int32'): 6, np.dtype('bool'): 9, np.dtype('uint8'): 2, np.dtype('int8'): 3}
def _write(f, name, a):
    a = np.require(np.asarray(a), requirements="C"); nb = name.encode()
    f.write(struct.pack("<I", len(nb))); f.write(nb); f.write(struct.pack("<iI", CODES[a.dtype], a.ndim)); f.write(struct.pack(f"<{a.ndim}Q", *a.shape)); f.write(a.tobytes())
def _read(p):
    import sys; sys.path.insert(0, os.path.dirname(__file__))
    b = open(p, 'rb').read(); pos = 0; out = {}
    dt = {1: np.float32, 7: np.int64, 6: np.int32, 9: np.bool_, 2: np.uint8, 3: np.int8}
    while pos < len(b):
        nl, = struct.unpack_from('<I', b, pos); pos += 4; name = b[pos:pos+nl].decode(); pos += nl
        code, nd = struct.unpack_from('<iI', b, pos); pos += 8; shape = struct.unpack_from(f'<{nd}Q', b, pos); pos += 8*nd
        n = int(np.prod(shape)) if nd else 1; d = np.dtype(dt[code]); out[name] = np.frombuffer(b, dtype=d, count=n, offset=pos).reshape(shape).copy(); pos += n*d.itemsize
    return out
def probe(op, inputs, n_out=1, attrs=None, domain='', initializers=None, opset=17):
    initializers = initializers or {}
    ins = [helper.make_tensor_value_info(k, NP2ONNX[np.asarray(v).dtype], list(np.asarray(v).shape)) for k, v in inputs]
    names = [k for k, _ in inputs] + list(initializers)
    outs = [f"y{i}" for i in range(n_out)]
    node = helper.make_node(op, names, outs, domain=domain, **(attrs or {}))
    g = helper.make_graph([node], "p", ins, [onnx.ValueInfoProto(name=o) for o in outs],
                          initializer=[numpy_helper.from_array(np.asarray(v), k) for k, v in initializers.items()])
    ops = [helper.make_opsetid('', opset)] + ([helper.make_opsetid(domain, 1)] if domain else [])
    m = helper.make_model(g, opset_imports=ops); m.ir_version = 8
    with tempfile.TemporaryDirectory() as td:
        mp, ip, op_ = (os.path.join(td, x) for x in ("m.onnx", "i.bin", "o.bin"))
        onnx.save(m, mp)
        with open(ip, "wb") as f:
            for k, v in inputs: _write(f, "@in:" + k, v)
        subprocess.run(["qemu-aarch64"] + (["-cpu", os.environ["QEMU_CPU"]] if os.environ.get("QEMU_CPU") else []) + ["-L", "/usr/aarch64-linux-gnu", HARNESS, mp, ip, op_], check=True, capture_output=True)
        if os.environ.get("PROBE_KEEP"):
            import shutil; shutil.copy(mp, os.environ["PROBE_KEEP"] + ".onnx"); shutil.copy(ip, os.environ["PROBE_KEEP"] + ".in.bin")
        r = _read(op_)
    return [r[o] for o in outs]
