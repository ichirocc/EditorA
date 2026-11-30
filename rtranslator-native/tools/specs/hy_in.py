r=np.random.RandomState(24)
INPUTS={"input_ids":np.array([[1293]],np.int64),"attention_mask":np.ones((1,4),np.int64)}
for i in range(32):
    for kv in ("key","value"): INPUTS[f"past_key_values.{i}.{kv}"]=(r.randn(1,4,3,128)*0.5).astype(np.float32)
