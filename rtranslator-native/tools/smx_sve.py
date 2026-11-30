import sys; sys.path.insert(0,'.'); import numpy as np
from probe import probe
f=np.float32
def fma(a,b,c): return f(np.float64(f(a))*np.float64(f(b))+np.float64(f(c)))
def b2f(u): return np.array([u&0xffffffff],dtype=np.uint32).view(np.float32)[0]
def f2b(x): return int(np.array([x],dtype=np.float32).view(np.uint32)[0])
FT=[round((2**(i/64)-1)*2**23) for i in range(64)]
def fexpa(z):
    b=f2b(z); return b2f(((b>>6)&0xff)<<23 | FT[b&63])
L2E=f(1.4426950216293335); SH=b2f(0x48481fc0); H=f(-0.693145751953125); LO=b2f(0xb5bfbe8e)
def ex(x):
    x=max(x,f(-88.0)); z=fma(x,L2E,SH); s=fexpa(z); n=f(z-SH)
    r=fma(n,H,x); r=fma(n,LO,r); r2=f(r*r); p=fma(r2,f(0.5),r); return fma(s,p,s)
rng=np.random.default_rng(2); N=int(sys.argv[1])
X=rng.normal(0,3,(50,N)).astype(f)
Y=probe("Softmax",[("x",X)],attrs={"axis":-1})[0]
def model(row,om):
    mx=max(row); neg=f(-mx); E=[ex(f(v+neg)) for v in row]; n=len(row)
    a0=[f(0)]*4; a1=[f(0)]*4
    for i in range(0,n,8):
        for l in range(4):
            if i+l<n: a0[l]=f(a0[l]+E[i+l])
            if i+4+l<n: a1[l]=f(a1[l]+E[i+4+l])
    a=[f(a0[l]+a1[l]) for l in range(4)]; s=f(f(a[0]+a[1])+f(a[2]+a[3]))
    if om=="mul": inv=f(f(1)/s); return [f(e*inv) for e in E]
    return [f(e/s) for e in E]
for om in ("mul","div"): print("N",N,om,sum(model(list(x),om)!=list(y) for x,y in zip(X,Y)),"/50")
