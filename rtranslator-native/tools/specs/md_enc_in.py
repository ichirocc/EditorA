r=np.random.RandomState(21)
INPUTS={"embed_matrix":r.randn(1,9,1024).astype(np.float32),"input_ids":np.array([[2,140,876,51,3360,52,8,2112,1]],np.int64),"attention_mask":np.ones((1,9),np.int64)}
