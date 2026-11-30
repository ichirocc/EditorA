import numpy as np, onnxruntime as ort, onnxruntime_extensions as ox, onnx, sys
m=onnx.load('/home/user/models/onnx/Whisper_detokenizer.onnx')
a={x.name:onnx.helper.get_attribute_value(x) for x in m.graph.node[1].attribute}
nv=a['id_vocab'].count(b'\n')+1; print("vocab",nv, "attrs", list(a))
so=ort.SessionOptions(); so.register_custom_ops_library(ox.get_library_path())
s=ort.InferenceSession('/home/user/models/onnx/Whisper_detokenizer.onnx',so)
rng=np.random.default_rng(0); out=open(sys.argv[1],'w')
cases=[[50258,50266,50359,50363,  3384, 1764, 30, 50257],[50257],[220],[nv+5, 100],[50364, 400, 50400, 50257],[1,2,3]]
for _ in range(3000):
    L=int(rng.integers(1,30)); r=rng.random()
    if r<0.6: ids=rng.integers(0,50257,L)
    elif r<0.9: ids=rng.integers(0,51866,L)
    else: ids=rng.integers(0,nv+50,L)
    cases.append([int(i) for i in ids])
skipped=0
for ids in cases:
    try: y=s.run(None,{"sequences":np.array([[ids]],np.int32)})[0]
    except UnicodeDecodeError: skipped+=1; continue
    t=y.reshape(-1)[0]; t=t.encode('utf-8','surrogatepass') if isinstance(t,str) else t
    out.write(" ".join(map(str,ids))+"\t"+t.hex()+"\n")
print(len(cases), 'skipped invalid utf8', skipped)
