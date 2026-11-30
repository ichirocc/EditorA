t=np.arange(16000*3)/16000.0
INPUTS={"audio_pcm":(0.3*np.sin(2*np.pi*440*t)*np.exp(-t)+0.05*np.random.RandomState(5).randn(t.size)).astype(np.float32)[None]}
