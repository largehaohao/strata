import os, sys, time, math, random, glob, json, numpy as np, torch, torch.distributed as dist, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from model import *; import data, model
R=int(os.environ.get('RANK',0)); WS=int(os.environ.get('WORLD_SIZE',1)); dev=torch.device('cuda',R)
ap=dict(epochs=3,lr=3e-4,rank=64,anchors=48,accum=2,sel=0.1,out='run1',minutes=600,unary=.3,init='',kl=.1,vec=.1,frac=1.,ndev=24,win=2048,dir='data',bs=12,q4=0); ap.update({k:type(ap[k])(v) for k,v in (a.split('=') for a in sys.argv[1:])}); A=ap; model.W=W=A['win']
torch.cuda.set_device(dev); torch.manual_seed(1); random.seed(1)
if WS>1: dist.init_process_group('nccl')
m=Drafter(A['rank']).to(dev)
if A['init']: m.load_state_dict(torch.load(A['init'],map_location=dev),strict=False)
lins=[x for x in m.modules() if isinstance(x,Lin)]
def requant():
    if A['q4']: [x.requant() for x in lins]
requant()
if A['q4']:
    for c in m.head.split(8192): c.copy_(q4(c))
files=sorted(f for x in A['dir'].split(',') for f in glob.glob(x+'/*.bin')); ses=sorted({f.split('/')[-1].split('_')[0] for f in files}); random.Random(5).shuffle(ses); dv=set(ses[:6])
dev_f=[f for f in files if f.split('/')[-1].split('_')[0] in dv]; dev_f=[f for f in dev_f if not f.startswith('dx')]; random.Random(6).shuffle(dev_f); dev_f=dev_f[:A['ndev']]; tr=[f for f in files if f.split('/')[-1].split('_')[0] not in dv]; tr=random.Random(8).sample(tr,int(len(tr)*A['frac']))
sel=[p for n,p in m.named_parameters() if n in('sp','ss')]; rest=[p for n,p in m.named_parameters() if n.endswith(('.a','.b'))]; vec=[p for n,p in m.named_parameters() if n not in('sp','ss') and not n.endswith(('.a','.b'))]
opt=torch.optim.AdamW([dict(params=rest,lr=A['lr'],k=1.),dict(params=vec,lr=A['lr']*A['vec'],k=A['vec']),dict(params=sel,lr=A['lr']*A['sel'],k=A['sel'])],betas=(.9,.95),weight_decay=0.,eps=1e-8)
DW=torch.tensor([.93**i for i in range(15)],device=dev)
def batch(f,na,rng):
    try: d=data.load(f)
    except Exception: return None
    pl,first,nr=d['pl'],d['first'],d['nr']; last=min(nr-2,d['end']-pl)       # anchor reply[k] at position pl+k, its context ends before it
    if last<1: return None
    ks=list(range(0,last+1)); st=[int(k) for k in d['steps'] if k<=last]
    if na and len(ks)>na: pick=set(rng.sample(st,min(len(st),na//2))); pick|=set(rng.sample(ks,na-len(pick))); ks=sorted(pick)
    elif not na: ks=st
    ks=torch.tensor(ks); lo=max(0,pl+int(ks[0])-W-first); hi=pl+int(ks[-1])-first
    ctx=torch.from_numpy(np.array(d['ctx'][lo:hi])).to(dev); cp=torch.arange(first+lo,first+hi,device=dev); ids=torch.from_numpy(d['ids']).long()
    apos=(pl+ks).to(dev); anc=ids[pl+ks-first]; r=ks[:,None]+1+torch.arange(15)[None]; ok=(r<nr); r=r.clamp(max=nr-1)
    prev=ids[pl-first+r-1]; y=ids[pl-first+r]
    return anc,apos,ctx,cp,prev.to(dev),y.to(dev),ok.to(dev),torch.from_numpy(d['ti'])[r].long().to(dev),torch.from_numpy(d['tp'])[r].to(dev)
def losses(h,prev,ti,tp,ok):       # whole anchors: h [a,15,H]
    a=h.shape[0]; f=h.reshape(a*15,H); u=m.unary(f); s=u+F.linear(m.pair(f,prev.reshape(-1)),m.ss); q=F.log_softmax(s,-1).gather(-1,ti.reshape(a*15,-1)); t=tp.reshape(a*15,-1)
    ov=(torch.minimum(q.exp(),t).sum(-1).view(a,15)*ok).clamp_min(1e-6); reach=torch.cumprod(ov,1)
    kl=(t*(torch.log(t.clamp_min(1e-9))-q)).sum(-1).view(a,15)*ok
    before=torch.cat([torch.ones_like(reach[:,:1]),reach[:,:-1]],1).detach()
    return -torch.log1p(reach.sum(1)).sum()+A['kl']*(before*kl).sum()
def step(f,rng):
    b=batch(f,A['anchors'],rng)
    if b is None: return None
    anc,apos,ctx,cp,prev,y,ok,ti,tp=b; h=m.hidden(anc,apos,ctx,cp); L=0.; n=len(anc); hd=h.detach().requires_grad_()
    for c in torch.arange(n,device=dev).split(12):
        l=losses(hd[c],prev[c],ti[c],tp[c],ok[c].float())/n; (l/A['accum']).backward(); L+=float(l.detach())
    h.backward(hd.grad); return L
@torch.no_grad()
def evaluate():
    T=torch.zeros(4,15,device=dev,dtype=torch.float64); run=torch.zeros(2,device=dev,dtype=torch.float64); rng=random.Random(0)
    for f in dev_f[R::WS]:
        b=batch(f,0,rng)
        if b is None: continue
        for c in torch.arange(len(b[0])).split(32):
          anc,apos,ctx,cp,prev,y,ok,ti,tp=[x if i in(2,3) else x[c.to(x.device)] for i,x in enumerate(b)]; alive=torch.ones(len(anc),device=dev,dtype=torch.float64); ex=torch.zeros_like(alive)
          h=m.hidden(anc,apos,ctx,cp)
          for j in range(15):
              u=m.unary(h[:,j]); q,ci=u.topk(16,-1); q=q+(m.pair(h[:,j],prev[:,j])[:,None]*m.ss[ci]).sum(-1); q=q.softmax(-1); t=(ci[:,:,None]==ti[:,j][:,None])*tp[:,j][:,None]; t=t.sum(-1)
              o=ok[:,j]; ov=torch.minimum(q,t).sum(-1); hit=ci.gather(-1,q.topk(3,-1)[1])==y[:,j][:,None]
              T[0,j]+=o.sum(); T[1,j]+=(hit[:,0]&o).sum(); T[2,j]+=(hit.any(-1)&o).sum(); T[3,j]+=(ov*o).sum(); alive=alive*torch.where(o,ov.double(),0.); ex+=alive
          run[0]+=ex.sum(); run[1]+=len(anc)
    if WS>1: dist.all_reduce(T); dist.all_reduce(run)
    r=T[1:]/T[0]; return float(1+run[0]/run[1]),[round(float(x),3) for x in r[0,[0,1,2,4,8]]],[round(float(x),3) for x in r[1,[0,1,2,4,8]]],[round(float(x),3) for x in r[2,[0,1,2,4,8]]]
def save(): torch.save({n:p.detach().cpu() for n,p in m.named_parameters()},A['out']+'.pt')
if __name__=='__main__':
    n_step=A['epochs']*len(tr)//(WS*A['accum']); t0=time.time(); say=lambda *a: R==0 and print(f'{time.time()-t0:6.0f}s',*a,flush=True)
    say(len(tr),'train',len(dev_f),'dev; steps',n_step,'params',sum(p.numel() for p in m.parameters())/1e6,'M; mem',torch.cuda.memory_allocated()/2**30); best,*x=evaluate(); say('dev tokens/step (chain, overlap) %.3f'%best,'top1',x[0],'top3',x[1],'overlap',x[2])
    rng=random.Random(100+R); order=[]; it=0; av=[]
    while it<n_step:
        if (time.time()-t0)/60>A['minutes']: break
        fr=it/n_step; k=min(1.,(it+1)/30)*(.05+.95*.5*(1+math.cos(math.pi*fr)))
        for g in opt.param_groups: g['lr']=A['lr']*g['k']*k
        for _ in range(A['accum']):
            l=None
            while l is None:
                if not order: g_=random.Random(7+it); order=tr[:]; g_.shuffle(order); order=order[R::WS]
                l=step(order.pop(),rng)
            av.append(l)
        ps=[p for p in m.parameters()]
        for p in ps:
            if p.grad is None: p.grad=torch.zeros_like(p)
        if WS>1:
            fl=torch.cat([p.grad.reshape(-1) for p in ps]); dist.all_reduce(fl); fl/=WS; o=0
            for p in ps: p.grad.copy_(fl[o:o+p.numel()].view_as(p)); o+=p.numel()
            del fl
        gn=torch.nn.utils.clip_grad_norm_(ps,1.); opt.step(); requant(); opt.zero_grad(set_to_none=True); it+=1
        if it%20==0: say(f'step {it}/{n_step} loss {np.mean(av):.4f} gn {float(gn):.3f} mem {torch.cuda.max_memory_allocated()/2**30:.1f}'); av=[]
        if it%max(1,n_step//6)==0 or it==n_step:
            v,*x=evaluate(); say('dev tokens/step %.3f'%v,'top1',x[0],'top3',x[1],'overlap',x[2])
            if v>best and R==0: save()
            best=max(best,v)
