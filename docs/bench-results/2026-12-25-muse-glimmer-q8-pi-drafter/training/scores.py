# Fits the candidate scores of gl_draft.hpp and writes gl_draft_net.hpp.
#   scores.py rows OUT.npz GROUP...             the rows of GROUP.cases, .rep, .pass and .tab, one for each draft position the target reached
#   scores.py net gl_draft_net.hpp 32 16 A.npz...    hidden units, epochs, rows
# The replies must be drawn by `gen` with seed 1000: the rows hold the noise the target drew with.
import os, sys, numpy as np
from collections import defaultdict
from multiprocessing import Pool
K=16; E=6; C=K+E      # the drafter's candidates per position (DF_SEL_TOPK), and others
R=np.dtype([('c','<i4'),('k','<i4'),('id','<i4',(15,K)),('s','<f4',(15,K,K))])
M=(1<<64)-1
def mix(x):
    x=(x^(x>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9); x=(x^(x>>np.uint64(27)))*np.uint64(0x94D049BB133111EB); return x^(x>>np.uint64(31))
def noise(key,pos,tok):
    with np.errstate(over='ignore'):
        h=mix(mix(np.uint64(key)+np.uint64(0x9E3779B97F4A7C15)*np.asarray(pos+1,np.uint64))^np.asarray(tok,np.int64).astype(np.uint64))
    u=((h>>np.uint64(11)).astype(np.float64)+.5)*2.0**-53
    return -np.log(-np.log(u))
def rd(p): return [list(map(int,l.split(' ')[1].split(','))) for l in open(p)]
W=np.dtype([('i','<i4'),('k','<i4'),('row','<i4'),('n','<i4'),('r',[('tok','<i4'),('par','<i4'),('c',[('id','<i4'),('p','<f4')],8)],32)])
def tab(g,i):
    m=np.memmap(g+'.tab',R,'r',shape=(os.path.getsize(g+'.tab')//R.itemsize,)); a,b=np.searchsorted(m['c'],[i,i+1]); return np.array(m[a:b])
def one(job):
    g,i,seed,HIST,ACC=job
    prompt=rd(g+'.cases')[i]; r=rd(g+'.rep')[i]; t=tab(g,i)
    if len(t)==0: return None
    O=(1,2,3); cnt=[defaultdict(lambda:defaultdict(int)) for _ in O]; pos=defaultdict(list); h=[]
    def add(tok):
        h.append(tok); n=len(h)
        for o,c in zip(O,cnt):
            if n>o: c[tuple(h[n-1-o:n-1])][tok]+=1
        if n>3: pos[tuple(h[n-4:n-1])].append(n-1)
    for x in prompt: add(x)
    W_=np.fromfile(g+'.pass',W); W_=W_[W_['i']==i]; starts={int(x['k']):n for n,x in enumerate(W_)}
    old=defaultdict(list)     # last token -> (reversed chain, abs position in reply, target's candidates, pass, accepted)
    rows=[]; done=0
    for k in range(len(r)-1):
        add(r[k])
        if k not in starts: continue
        me=starts[k]
        while done<me:
            w=W_[done]; ch=[]
            for q in range(w['n']): ch.append(([] if q==0 else ch[w['r']['par'][q]])+[int(w['r']['tok'][q])])
            acc=set(); q=int(w['row'])
            while True:
                acc.add(q)
                if q==0: break
                q=int(w['r']['par'][q])
            for q in range(w['n']):
                if q in acc and not ACC: continue
                old[ch[q][-1]].append((r[:int(w['k'])]+ch[q],int(w['k'])+len(ch[q])-1,w['r']['c'][q],done,q in acc))
            done+=1
        T=t[k]; cand=0; share=1.; path=h[-64:]; unk=0
        for d in range(min(15,len(r)-1-k)):
            s=T['s'][d,cand].astype(float); ids=T['id'][d]; y=r[k+1+d]
            c3=tuple(path[-3:]); L=0; cop=-1
            for q in reversed(pos.get(c3,())[-16:] if c3 in pos else ()):
                m=3
                while m<64 and q-1-m>=0 and m<len(path) and h[q-1-m]==path[-1-m]: m+=1
                if m>L: L,cop=m,h[q]
            best=None; bp=None; bm=al=0; ba=False
            for c,ab,p8,ps,ia in old.get(path[-1],()):
                if ps<me-HIST: continue
                m=1
                while m<8 and m<len(c) and m<len(path) and c[-1-m]==path[-1-m]: m+=1
                near=abs(ab-(k+d)); key=(min(m,8),-near)
                if best is None or key>=best: best=key; bm,al,bp,ba=m,near,p8,ia
            F=[c.get(tuple(path[-oo:])) for oo,c in zip(O,cnt)]
            ex=[]
            def put(x):
                if x>=0 and x not in ids and x not in ex and len(ex)<E: ex.append(int(x))
            put(cop)
            if bp is not None:
                for x in bp['id'][:3]: put(x)
            for f,m in ((F[1],2),):
                if f:
                    for x in sorted(f,key=f.get,reverse=True)[:m]: put(x)
            idc=np.concatenate([ids,ex,[-1]*(E-len(ex))]).astype(int)
            N=np.zeros((3,C+1),np.float32)
            for o,f in enumerate(F):
                if f:
                    N[o,C]=sum(f.values())
                    for j,x in enumerate(idc):
                        if x>=0: N[o,j]=f.get(int(x),0)
            Tp=np.zeros(C,np.float32); tid=-1
            if bp is not None:
                tid=int(bp['id'][0])
                for x,pp in zip(bp['id'],bp['p']):
                    z=np.where(idc==x)[0]
                    if len(z): Tp[z[0]]=pp
            G=noise(seed+i,np.full(C,len(prompt)+k+1+d),idc)
            hit=np.where(idc==y)[0]; lab=int(hit[0]) if len(hit) else C
            copj=int(np.where(idc==cop)[0][0]) if cop>=0 else -1
            rows.append((s,G,N,idc>=0,L,copj,share,d,k,lab,y,Tp,bm,al,ba,tid,unk))
            e=np.exp(s-s.max()); e/=e.sum()
            if lab==C: break
            if lab<K: share=min(share,e[lab]); cand=lab; unk=0
            else: share=min(share,.3); cand=int(e.argmax()); unk+=1
            path=(path+[y])[-64:]
    if not rows: return None
    z=[np.array(x) for x in zip(*rows)]; z.append(np.full(len(rows),i)); return z
def P(F,has,th):
    z=F@th; z=np.where(has,z,-1e9); z-=z.max(1,keepdims=True); p=np.exp(z); return p/p.sum(1,keepdims=True)
def fit(F,has,lab,w=None,l2=1e-4,it=25):
    n,_,k=F.shape; th=np.zeros(k); th[0]=1; y=F[np.arange(n),lab]; f0=1e9
    def obj(t): p=P(F,has,t); return -np.log(np.maximum(p[np.arange(n),lab],1e-12)).mean()+l2*(t**2).sum(),p
    f,p=obj(th)
    for _ in range(it):
        mu=np.einsum('nc,nck->nk',p,F); g=(mu-y).mean(0)+2*l2*th
        W=F*np.sqrt(p)[:,:,None]; W=W.reshape(-1,k); H=W.T@W/n-mu.T@mu/n+2*l2*np.eye(k)
        d=np.linalg.solve(H+1e-9*np.eye(k),g); a=1.
        while True:
            f1,p1=obj(th-a*d)
            if f1<f or a<1e-4: break
            a/=2
        th=th-a*d; done=f-f1<1e-7; f,p=f1,p1
        if done: break
    return th
def feats(D,noise=True):
    s=D['s']; n=len(s); q=np.exp(s-s.max(1,keepdims=True)); q/=q.sum(1,keepdims=True); ls=np.maximum(np.log(np.maximum(q,1e-12)),-14)
    Z=lambda x:np.concatenate([x,np.zeros((n,E))],1); dr=Z(np.ones((n,K))); new=1-dr; LS=Z(ls)
    lsh=np.log(np.maximum(D['share'],1e-4))[:,None]; lno=np.log(np.maximum(1-q.max(1),1e-4))[:,None]; lost=(D['unk']>0)[:,None]*1.; G=np.maximum(D['G'],-3)*noise
    cop=np.zeros((n,C)); w=D['copj']>=0; cop[np.where(w)[0],D['copj'][w]]=1; LL=np.log(np.maximum(D['L'],1))[:,None]
    N=D['N'][:,1,C:]; pr=np.where(N>0,np.log((D['N'][:,1,:C]+.1)/(N+1.)),0)
    on=(D['bm']>0)[:,None]*1.; tp=np.log(np.maximum(D['Tp'],.003))*on; lm=np.log(np.maximum(np.minimum(D['bm'],8),1))[:,None]
    X=np.stack([np.broadcast_to(x,(n,C)) for x in (LS,LS*lost,G,G*lsh,new,cop,cop*LL,pr,tp,tp*lm)],2)
    Y=np.concatenate([np.ones((n,1)),lsh,lno,lost,np.log1p(N),w[:,None]*1.,on,on*lm,on*np.log(np.maximum(D['Tp'].max(1,keepdims=True),.003))],1)
    M=X.shape[2]; F=np.zeros((n,C+1,M+Y.shape[1])); F[:,:C,:M]=X; F[:,C,M:]=Y
    return F,np.concatenate([D['has']>0,np.ones((n,1),bool)],1),D['lab']
if sys.argv[1]=='rows':
    jobs=[(g,i,1000,4,0) for g in sys.argv[3:] for i in range(len(rd(g+'.cases')))]
    with Pool(8) as p: res=[x for x in p.map(one,jobs,1) if x]
    np.savez(sys.argv[2],**{n:np.concatenate([x[a] for x in res]) for a,n in enumerate('s G N has L copj share d k lab y Tp bm al ba tid unk i'.split())}); sys.exit()
import torch
torch.set_num_threads(6); out,H,EP=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); Ds=[dict(np.load(f)) for f in sys.argv[5:]]
sg=torch.nn.functional.softsign
def network(noise):
    fs=[feats(D,noise) for D in Ds]; F,has,lab=[np.concatenate([x[i] for x in fs]) for i in range(3)]
    # what the place shows beyond the linear model: the drafter's level and shape here, the noise it will meet, the depth
    Z=[]
    for D,f in zip(Ds,fs):
        r=D['s']; ls=f[0][:,:K,0]; top=r.max(1); q=np.exp(ls); g=np.maximum(D['G'][:,:K],-3)*noise; t3=np.sort(ls,1)[:,::-1][:,:3]
        Z.append(np.stack([top,top+np.log(np.exp(r-top[:,None]).sum(1)),*t3.T,(q*g).sum(1),-(q*ls).sum(1),(f[0][:,:-1,5]*f[0][:,:-1,0]).sum(1),D['d'],D['d']==0],1))
    Z=np.concatenate(Z)
    use=[i for i in range(F.shape[2]) if np.abs(F[:,:,i]).max()>0]; th=np.zeros(F.shape[2]); th[use]=fit(F[:,:,use],has,lab)
    X=torch.tensor(F[:,:-1,:10],dtype=torch.float32); Y=torch.tensor(np.concatenate([F[:,-1,10:],Z],1),dtype=torch.float32); lin=torch.tensor(np.where(has,F@th,-1e9),dtype=torch.float32); lab=torch.tensor(lab).long(); sx=X.reshape(-1,10).std(0).clamp_min(.05); sy=Y.std(0).clamp_min(.05)
    L=torch.nn.Linear; torch.manual_seed(1); a=L(10,H,bias=False); c=L(19,H); n=L(19,H); o=L(H,1); o2=L(H,1); [torch.nn.init.zeros_(x.weight) for x in(o,o2)]; ps=[p for m in(a,c,n,o,o2) for p in m.parameters()]
    opt=torch.optim.AdamW(ps,3e-3,weight_decay=3e-2); T=EP*(len(X)//256+1); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T); tot=0
    for ep in range(EP):
        for ix in torch.randperm(len(X)).split(256):
            s=lin[ix]+torch.cat([o(sg(a(X[ix]/sx)+c(Y[ix]/sy)[:,None]))[...,0],o2(sg(n(Y[ix]/sy)))],1); l=torch.nn.functional.cross_entropy(s,lab[ix]); opt.zero_grad(); l.backward(); opt.step(); sch.step(); tot+=float(l.detach())*len(ix)*(ep==EP-1)
    print('rows',len(X),'fit loss %.4f'%(tot/len(X)),'noise',noise)
    d=lambda x:x.detach().numpy(); w=th[:10].copy(); wn=np.concatenate([th[10:],np.zeros(10)]); wn[0]+=float(o2.bias)-float(o.bias)     # "none" against the candidates
    return w,wn,d(a.weight/sx).T,d(c.weight/sy).T,d(c.bias),d(o.weight)[0],d(n.weight/sy).T,d(n.bias),d(o2.weight)[0]
def num(x): s='%.4g'%x; return (s if '.' in s or 'e' in s else s+'.0')+'f'
def arr(v,ind=8):
    v=np.asarray(v)
    if v.ndim==2: return '{\n'+',\n'.join(' '*ind+arr(r) for r in v)+'}'
    return '{'+', '.join(num(x) for x in v)+'}'
s=f'''// Generated. The fitted numbers of the candidate scores in gl_draft.hpp; docs/bench-results/2026-12-25-muse-glimmer-q8-pi-drafter/training/scores.py makes them.
#pragma once

namespace fnx::gl {{

// A candidate's score: token * x + out * f(token_in * x + place_in * y + place_bias); that of "none of them":
// none * y + none_out * f(none_in * y + none_bias), f(z) = z / (1 + |z|). x describes the candidate, y the place.
struct MixNet {{
    static constexpr int X = 10, Y = 19, H = {H};
    float token[X], none[Y];
    float token_in[X][H], place_in[Y][H], place_bias[H], out[H];
    float none_in[Y][H], none_bias[H], none_out[H];
}};
'''
for name,noise in (('MIX_SAMPLED',True),('MIX_GREEDY',False)): s+=f'inline constexpr MixNet {name} = {{\n'+',\n'.join('    '+arr(v) for v in network(noise))+'};\n'
open(out,'w').write(s+'\n}  // namespace fnx::gl\n')
