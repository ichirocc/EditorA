r=np.random.RandomState(6)
INPUTS={"input_ids":np.array([[50364]],np.int64)}
for i in range(12):
    for kind,L in (("decoder",4),("encoder",1500)):
        for kv in ("key","value"): INPUTS[f"past_key_values.{i}.{kind}.{kv}"]=r.randn(1,12,L,64).astype(np.float32)
