import numpy as np, torch, os
def load(path):
    d=one(path)
    if path.startswith('dx'):       # only the reply's rows: the prompt's are in the first recording
        b=one('dw/'+os.path.basename(path)); k=b['pl']-b['first']; assert b['pl']==d['pl'] and d['first']==d['pl']
        d.update(first=b['first'],ids=np.concatenate([b['ids'][:k],d['ids']]),ctx=np.concatenate([b['ctx'][:k],d['ctx']]))
    return d
def one(path):
    f=np.memmap(path,np.uint8,'r'); h=f[:24].view(np.int32); assert h[0]==0x464c4431; _,pl,first,end,nr,ns=map(int,h); o=24
    def take(n,dt):
        nonlocal o; b=n*np.dtype(dt).itemsize; x=f[o:o+b].view(dt); o+=b; return x
    ids=np.array(take(pl+nr-first,np.int32)); ti=np.array(take(nr*48,np.int32)).reshape(nr,48); ts=np.array(take(nr*48,np.float32)).reshape(nr,48); st=np.array(take(ns,np.int32)); ctx=take((end-first)*6656,np.float16).reshape(-1,6656)
    p=np.exp(ts-ts[:,:1]); p/=p.sum(1,keepdims=True); keep=np.cumsum(p,1)-p<.95; p=p*keep; p/=p.sum(1,keepdims=True)
    return dict(pl=pl,first=first,end=end,nr=nr,ids=ids,ti=ti,tp=p.astype(np.float32),steps=st,ctx=ctx)
