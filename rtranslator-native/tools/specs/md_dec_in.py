r=np.random.RandomState(23)
INPUTS={"embed_matrix":r.randn(1,1,1024).astype(np.float32),"encoder_attention_mask":np.ones((1,9),np.int64),"input_ids":np.array([[876]],np.int64)}
for i in range(32):
    for kind,L in (("decoder",3),("encoder",9)):
        for kv in ("key","value"): INPUTS[f"past_key_values.{i}.{kind}.{kv}"]=(r.randn(1,16,L,128)*0.5).astype(np.float32)
