# export.py run.pt out.gguf window(0: keep) [layer type] [head type] [ids.npy]: the drafter with the trained weights, in the types of the original file
import sys, numpy as np, torch
from model import *
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as T, GGUFValueType as VT
from gguf.quants import quantize
pt,out=sys.argv[1:3]; ffn=sys.argv[4] if len(sys.argv)>4 else None; WIN=int(sys.argv[3])
r=GGUFReader(DF); st=torch.load(pt,map_location='cpu') if pt!='none' else {}
short={'attn_q':'q','attn_k':'k','attn_v':'v','attn_output':'o','ffn_gate':'gate','ffn_up':'up','ffn_down':'down','attn_conv_proj':'ac','ffn_conv_proj':'fc'}
vec={'attn_norm.weight':'an','ffn_norm.weight':'fn','attn_q_norm.weight':'qn','attn_k_norm.weight':'kn','attn_conv_base':'ab','ffn_conv_base':'fb'}
top={'output_norm.weight':'on','selector_hidden.weight':'sh','selector_predecessor.weight':'sp','selector_successor.weight':'ss'}
base=tensors(DF,lambda n:True)
w=GGUFWriter(out,'dflash')
for k,f in r.fields.items():
    if k.startswith('GGUF.') or k=='general.architecture': continue
    v=f.contents(); v=WIN if k=='dflash.attention.sliding_window' and WIN else v
    t=f.types[0]; w.add_key_value(k,v,t,f.types[-1] if t==VT.ARRAY else None)
n=0
for t in r.tensors:
    a=base[t.name]; ty=t.tensor_type; p=t.name.split('.')
    if p[0]=='blk' and st:
        l=f'layers.{p[1]}.'; rest='.'.join(p[2:])
        if rest in vec: a=st[l+vec[rest]].reshape(a.shape); n+=1
        elif p[2] in short: q=l+short[p[2]]; a=a.cuda()+st[q+'.b'].cuda()@st[q+'.a'].cuda() if torch.cuda.is_available() else a+st[q+'.b']@st[q+'.a']; a=a.cpu(); n+=1
    elif t.name in top and st: a=st[top[t.name]].reshape(a.shape); n+=1
    if ffn and (t.name=='fc.weight' or p[0]=='blk' and p[2] in short) and ty==T.Q8_0: ty=T[ffn]
    a=a.numpy()
    if ty!=T.F32: w.add_tensor(t.name,quantize(a,ty),raw_dtype=ty)
    else: w.add_tensor(t.name,a.reshape(dims(t)).astype(np.float32))
if len(sys.argv)>5:
    hd=tensors(TG,lambda n:n=='output.weight')['output.weight'].numpy()
    if len(sys.argv)>6: ids=np.sort(np.load(sys.argv[6])); hd=hd[ids]; w.add_array('dflash.output_ids',[int(i) for i in ids])
    w.add_tensor('output.weight',quantize(hd,T[sys.argv[5]]),raw_dtype=T[sys.argv[5]])
print(n,'tensors trained of',len(r.tensors)); w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
