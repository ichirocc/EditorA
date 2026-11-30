r=np.random.RandomState(1)
INPUTS={"embed_matrix":r.randn(1,1,1024).astype(np.float32),"encoder_attention_mask":np.ones((1,7),np.int64),"input_ids":np.array([[94124]],np.int64)}
for i in range(12):
    for kind,L in (("decoder",3),("encoder",7)):
        for kv in ("key","value"): INPUTS[f"past_key_values.{i}.{kind}.{kv}"]=r.randn(1,16,L,64).astype(np.float32)
