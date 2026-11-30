import numpy as np, onnx, struct, sys
from onnx import helper as H, TensorProto as T, numpy_helper as nh
rng=np.random.default_rng(11)
D=1027
X=rng.normal(0,2,(3,D)).astype(np.float32); Y=rng.normal(0,2,(3,D)).astype(np.float32)
G=rng.normal(1,0.2,(D,)).astype(np.float32)
nodes=[H.make_node("Tanh",["x"],["tanh"]),H.make_node("Sigmoid",["x"],["sig"]),H.make_node("Sin",["x"],["sin"]),H.make_node("Cos",["x"],["cos"]),
 H.make_node("Pow",["x","two"],["pow2"]),H.make_node("ReduceMean",["pow2"],["rmean"],keepdims=1,axes=[-1]),H.make_node("Sqrt",["rmean"],["sq"]),
 H.make_node("Neg",["x"],["neg"]),H.make_node("Abs",["x"],["abs"]),H.make_node("Min",["x","y"],["min"]),H.make_node("Greater",["x","y"],["gt"]),
 H.make_node("Less",["x","y"],["lt"]),H.make_node("LessOrEqual",["x","y"],["le"]),H.make_node("And",["gt","le"],["and"]),
 H.make_node("Range",["r0","r1","r2"],["range"]),H.make_node("Flatten",["x"],["flat"],axis=0),
 H.make_node("SimplifiedLayerNormalization",["x","g"],["rms"],epsilon=1e-6,axis=-1),
 H.make_node("SkipSimplifiedLayerNormalization",["x","y","g"],["srms","m","iv","ssum"],domain="com.microsoft",epsilon=1e-6),
 H.make_node("ScatterND",["x","sidx","supd"],["scat"]),
 H.make_node("ReduceMean",["x"],["rmean2"],keepdims=1,axes=[-1])]
inits=[nh.from_array(np.array(2.0,np.float32),"two"),nh.from_array(np.array([-1],np.int64),"ax"),nh.from_array(G,"g"),
 nh.from_array(np.array(2,np.int64),"r0"),nh.from_array(np.array(29,np.int64),"r1"),nh.from_array(np.array(3,np.int64),"r2"),
 nh.from_array(np.array([[1],[0]],np.int64),"sidx"),nh.from_array(rng.normal(0,1,(2,D)).astype(np.float32),"supd")]
outs=["tanh","sig","sin","cos","pow2","rmean","sq","neg","abs","min","gt","lt","le","and","range","flat","rms","srms","ssum","scat","rmean2"]
g=H.make_graph(nodes,"t",[H.make_tensor_value_info("x",T.FLOAT,[3,D]),H.make_tensor_value_info("y",T.FLOAT,[3,D])],[onnx.ValueInfoProto(name=o) for o in outs],initializer=inits)
m=H.make_model(g,opset_imports=[H.make_opsetid("",17),H.make_opsetid("com.microsoft",1)]); m.ir_version=8
onnx.save(m,sys.argv[1])
codes={np.dtype('float32'):1}
with open(sys.argv[2],"wb") as f:
    for k,a in (("x",X),("y",Y)):
        nb=("@in:"+k).encode(); f.write(struct.pack("<I",len(nb))); f.write(nb); f.write(struct.pack("<iI",1,a.ndim)); f.write(struct.pack(f"<{a.ndim}Q",*a.shape)); f.write(a.tobytes())
