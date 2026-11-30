import sys; sys.path.insert(0,'.'); import numpy as np, itertools
from probe import probe
f=np.float32; D=np.float64
bits=int(sys.argv[1]); M,K,N=map(int,sys.argv[2:5]); BL=128
rng=np.random.default_rng(bits*7+K)
nb=K//BL; qmax=(1<<bits)-1
Bq=rng.integers(0,qmax+1,(N,K)).astype(np.uint8)
zp=rng.integers(0,qmax+1,(N,nb)).astype(np.uint8)
sc=(rng.random((N,nb))*0.02+0.001).astype(f)
if bits==4:
    packed=(Bq[:,0::2] | (Bq[:,1::2]<<4)).astype(np.uint8).reshape(N,nb,BL//2)
    zpp=np.zeros((N,(nb+1)//2),np.uint8)
    for j in range(nb): zpp[:,j//2] |= (zp[:,j] << (4*(j%2))).astype(np.uint8)
else:
    packed=Bq.reshape(N,nb,BL); zpp=zp
A=rng.normal(0,1,(M,K)).astype(f)
Y=probe("MatMulNBits",[("a",A)],domain="com.microsoft",attrs={"K":K,"N":N,"bits":bits,"block_size":BL,"accuracy_level":4},
        initializers={"b":packed,"s":sc.reshape(-1),"z":zpp.reshape(-1) if bits==4 else zpp.reshape(-1)})[0]
np.savez(sys.argv[5],A=A,Bq=Bq,zp=zp,sc=sc,Y=Y)
# hypothesis models
def quantA(a, recip_mode):
    out=[]
    for b in range(nb):
        blk=a[b*BL:(b+1)*BL]; amax=f(np.max(np.abs(blk))); s=f(amax/f(127))
        r = f(f(1)/s) if s!=0 else f(0)
        if recip_mode=="127/amax": r=f(f(127)/amax) if amax!=0 else f(0)
        q=np.rint((blk*r).astype(f)).astype(np.int32); out.append((q,s))
    return out
def model(rm, comb):
    C=np.zeros((M,N),f)
    for i in range(M):
        qa=quantA(A[i],rm)
        for j in range(N):
            acc=f(0)
            for b,(q,s) in enumerate(qa):
                dot=int(np.dot(q, Bq[j,b*BL:(b+1)*BL].astype(np.int32)-int(zp[j,b])))
                if comb=="fma(dot,sa*sb)": acc=f(D(f(dot))*D(f(s*sc[j,b]))+D(acc))
                elif comb=="add(dot*sa*sb)": acc=f(acc+f(f(dot)*f(s*sc[j,b])))
                elif comb=="fma(dot*sa,sb)": acc=f(D(f(f(dot)*s))*D(sc[j,b])+D(acc))
            C[i,j]=acc
    return C
for rm,comb in itertools.product(("1/s","127/amax"),("fma(dot,sa*sb)","add(dot*sa*sb)","fma(dot*sa,sb)")):
    print(rm,comb,int((model(rm,comb)!=Y).sum()),"/",M*N)
