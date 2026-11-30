import numpy as np
ids = np.array([[256067, 94124, 15697, 248079, 9881, 177606, 2]], dtype=np.int64)  # "__jpn_Jpan__ Hello world..." style ids
emb = np.random.RandomState(0).randn(1, ids.shape[1], 1024).astype(np.float32)
INPUTS = {"input_ids": ids, "attention_mask": np.ones_like(ids), "embed_matrix": emb}
