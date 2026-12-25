import sys, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
sys.path.insert(0,'../../../../engine/third_party/strata-gguf-py')
import os; M=os.environ['MODELS']+'/'   # folder of the target and drafter files
DF=M+'dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf'; TG=M+'Muse-Glimmer-1.5-30B-Q8_0.gguf'
H=6656; HD=128; NH=32; NKV=8; W=2048; B=16; MASK=201818; V=202048
def dims(t):
    d=[int(x) for x in t.shape]
    while len(d)>1 and d[-1]==1: d.pop()
    return d[::-1]
def tensors(path,want):
    from gguf import GGUFReader
    from gguf.quants import dequantize
    out={}
    for t in GGUFReader(path).tensors:
        if want(t.name):
            a=np.asarray(t.data); 
            a=dequantize(a,t.tensor_type) if t.tensor_type.name not in('F32',) else a.astype(np.float32)
            out[t.name]=torch.from_numpy(np.array(a,dtype=np.float32)).reshape(dims(t))
    return out
def q4(w):           # Q4_0 and back
    o=w.shape; x=w.reshape(-1,32).float(); i=x.abs().argmax(1,keepdim=True); d=x.gather(1,i)/-8; inv=torch.where(d==0,0.,1/d); return (((x*inv+8.5).trunc().clamp(0,15)-8)*d.half().float()).reshape(o)
class Lin(nn.Module):
    def __init__(s,w,r,dt):
        super().__init__(); s.register_buffer('w',w.to(dt)); s.r=r
        if r: s.a=nn.Parameter(torch.randn(r,w.shape[1])/math.sqrt(w.shape[1])); s.b=nn.Parameter(torch.zeros(w.shape[0],r))
        s.wq=None
    @torch.no_grad()
    def requant(s): s.wq=q4(s.merged()).to(s.w.dtype)
    def forward(s,x):
        if s.wq is not None:
            y=F.linear(x,s.wq)
            if torch.is_grad_enabled(): l=F.linear(F.linear(x.detach(),s.a.to(x.dtype)),s.b.to(x.dtype)); y=y+(l-l.detach())
            return y
        y=F.linear(x,s.w)
        return y+F.linear(F.linear(x,s.a.to(x.dtype)),s.b.to(x.dtype)) if s.r else y
    def merged(s): return s.w.float()+(s.b@s.a).float() if s.r else s.w.float()
def rms(x,w,eps=1e-5):
    f=x.float(); return (f*torch.rsqrt(f.pow(2).mean(-1,keepdim=True)+eps)*w).to(x.dtype)
def conv(x,dyn,base):   # x [A,16,H], dyn [A,16,2,416], base [2,H]
    prev=F.pad(x[:,:-1],(0,0,1,0)); d=dyn.repeat_interleave(16,-1)
    return (base[0]+d[...,0,:])*x+(base[1]+d[...,1,:])*prev
def rope(pos,dev):
    f=500000.0**(-torch.arange(0,64,dtype=torch.float64,device=dev)/64); t=pos.to(torch.float64)[...,None]*f
    return t.cos().float(),t.sin().float()
def rot(x,c,s):   # last dim 128, halves
    a,b=x[...,:64],x[...,64:]; c=c.to(x.dtype); s=s.to(x.dtype); return torch.cat([a*c-b*s,a*s+b*c],-1)
class Layer(nn.Module):
    def __init__(s,g,l,r,dt):
        super().__init__(); p=f'blk.{l}.'
        for n,k in dict(q='attn_q',k='attn_k',v='attn_v',o='attn_output',gate='ffn_gate',up='ffn_up',down='ffn_down',ac='attn_conv_proj',fc='ffn_conv_proj').items(): setattr(s,n,Lin(g[p+k+'.weight'],r,dt))
        for n,k in dict(an='attn_norm.weight',fn='ffn_norm.weight',qn='attn_q_norm.weight',kn='attn_k_norm.weight').items(): setattr(s,n,nn.Parameter(g[p+k].reshape(-1).float()))
        s.ab=nn.Parameter(g[p+'attn_conv_base'].reshape(2,2,H).float()); s.fb=nn.Parameter(g[p+'ffn_conv_base'].reshape(2,2,H).float())
    def forward(s,x,ctx,cp,cc,sc,qc,qs,mask):   # x [A,16,H]; ctx [L,H]; mask [A,16,L] True = seen
        A=x.shape[0]; L=ctx.shape[0]
        h=rms(x,s.an); d=s.ac(h).view(A,B,2,2,416); h=conv(h,d[:,:,0],s.ab[0].to(h.dtype))
        q=rot(rms(s.q(h).view(A,B,NH,HD),s.qn),qc[:,:,None],qs[:,:,None])
        ko=rot(rms(s.k(h).view(A,B,NKV,HD),s.kn),qc[:,:,None],qs[:,:,None]); vo=s.v(h).view(A,B,NKV,HD)
        kc=rot(rms(s.k(ctx).view(L,NKV,HD),s.kn),cc[:,None],sc[:,None]); vc=s.v(ctx).view(L,NKV,HD)
        g=NH//NKV; q=q.view(A,B,NKV,g,HD)
        Q=q.permute(2,0,1,3,4).reshape(NKV,A*B*g,HD)                               # per kv head
        a1=torch.bmm(Q,kc.permute(1,2,0)).float().view(NKV,A,B,g,L)/math.sqrt(HD)
        a1=a1.masked_fill(~mask[None,:,:,None,:],-1e30)
        a2=torch.einsum('abkgd,ackd->kabgc',q,ko).float()/math.sqrt(HD)
        p=torch.softmax(torch.cat([a1,a2],-1),-1).to(x.dtype)
        o=torch.bmm(p[...,:L].reshape(NKV,A*B*g,L),vc.permute(1,0,2)).view(NKV,A,B,g,HD)+torch.einsum('kabgc,ackd->kabgd',p[...,L:],vo)
        o=s.o(o.permute(1,2,0,3,4).reshape(A,B,NH*HD)); x=x+conv(o,d[:,:,1],s.ab[1].to(h.dtype))
        h=rms(x,s.fn); d=s.fc(h).view(A,B,2,2,416); h=conv(h,d[:,:,0],s.fb[0].to(h.dtype))
        o=s.down(F.silu(s.gate(h))*s.up(h)); return x+conv(o,d[:,:,1],s.fb[1].to(h.dtype))
class Drafter(nn.Module):
    def __init__(s,r=64,dt=torch.bfloat16,df=DF):
        super().__init__(); g=tensors(df,lambda n:n!='fc.weight')
        s.layers=nn.ModuleList(Layer(g,l,r,dt) for l in range(5)); s.on=nn.Parameter(g['output_norm.weight'].reshape(-1).float())
        s.sh=nn.Parameter(g['selector_hidden.weight'].float()); s.sp=nn.Parameter(g['selector_predecessor.weight'].float()); s.ss=nn.Parameter(g['selector_successor.weight'].float())
        t=tensors(TG,lambda n:n in('token_embd.weight','output.weight')); s.register_buffer('head',t['output.weight'].to(dt)); s.emb=t['token_embd.weight'].half(); s.dt=dt; s.ck=True
    def hidden(s,anchor,apos,ctx,cpos):   # anchor [A] tokens, apos [A] positions; ctx [L,H] at positions cpos [L]
        dev=ctx.device; A=len(anchor); x=torch.stack([s.emb[anchor.cpu()].float(),s.emb[MASK].float().expand(A,H)],1).to(dev,s.dt); x=torch.cat([x[:,:1],x[:,1:].expand(A,15,H)],1)
        bp=apos[:,None]+torch.arange(B,device=dev); qc,qs=rope(bp,dev); cc,sc=rope(cpos,dev)
        mask=(cpos[None,None]<apos[:,None,None])&(bp[:,:,None]-cpos[None,None]<W); ctx=ctx.to(s.dt)
        for l in s.layers: x=checkpoint(l,x,ctx,cpos,cc,sc,qc,qs,mask,use_reentrant=False) if s.ck and torch.is_grad_enabled() else l(x,ctx,cpos,cc,sc,qc,qs,mask)
        return rms(x,s.on)[:,1:]          # [A,15,H]
    def unary(s,h): return F.linear(h,s.head).float()
    def pair(s,h,prev):  # g [n,256] to be multiplied by the successor codebook
        return F.linear(h.float(),s.sh)*s.sp[prev]
