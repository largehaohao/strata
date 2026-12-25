# vocab.py FILES OUT.npy: the 65536 tokens the drafter's output matrix keeps. Counted in the training sessions (x*.rep, all*.cases; the six
# validation sessions dv left out) and in FILES files of this repository, Python's library and the C headers
import collections,glob,random,subprocess,numpy as np,sys
import json; sys.path.insert(0,'/home/john/Strata/terminal/tools'); import strata_tokenizer as ST
from multiprocessing import Pool
TD='/home/john/Strata/configs/muse-glimmer-1.5-30b-rx7900xtx/tokenizer/'; J=json.load(open(TD+'tokenizer.json'))
VO=json.load(open(TD+'vocab.json')); VO=VO if isinstance(VO,list) else [t for t,_ in sorted(VO.items(),key=lambda x:x[1])]
tk=ST.Tokenizer(VO,open(TD+'merges.txt').read().split('\n') if 0 else [l.rstrip('\n') for l in open(TD+'merges.txt') if l.strip()],json.load(open(TD+'token_type.json')),J['pre'],J.get('special_ids'))
def enc(f):
    try: return collections.Counter(tk.encode(open(f).read(60000)))
    except Exception: return None
dv={'p16','p41','p42','p48','p49','p53'}; rd=lambda p:[(l.split(' ')[0].split('_')[0],list(map(int,l.split(' ')[1].split(',')))) for l in open(p)]
rep,ctx,txt=(collections.Counter() for _ in range(3))
for f in sorted(glob.glob('x*_?.rep')):
    for s,r in rd(f):
        if s not in dv: rep.update(r)
last={}
for q in range(4):
    for s,r in rd(f'all{q}.cases'):
        if s not in dv and len(r)>len(last.get(s,())): last[s]=r
for r in last.values(): ctx.update(r)
fs=subprocess.run(['git','-C','/home/john/Strata','ls-files'],capture_output=True,text=True).stdout.split('\n'); fs=['/home/john/Strata/'+f for f in fs if f.endswith(('.py','.md','.cpp','.hpp','.cu','.cuh','.js','.ts','.sh','.json','.html','.css'))]
fs+=glob.glob('/usr/lib/python3.12/*.py')+glob.glob('/usr/lib/python3.12/*/*.py')+glob.glob('/usr/include/*.h')+glob.glob('/usr/include/linux/*.h')
random.Random(1).shuffle(fs)
import time; T0=time.time(); print('start',flush=True)
with Pool(10) as p:
    for c in p.imap_unordered(enc,fs[:int(sys.argv[1])],8):
        if c: txt.update(c)
n=sum(txt.values())
print('time',time.time()-T0); print('replies',sum(rep.values()),'prompts',sum(ctx.values()),'text',n)
V=202048; sc=np.zeros(V)
for c,w in ((rep,20.),(ctx,2.),(txt,.2)):
    for k,v in c.items(): sc[k]+=w*min(v,1e9)
sc[200000:200100]+=.01; sc+=1e-9*(V-np.arange(V)); order=np.argsort(-sc)
# the list: tokens seen, then all Chinese ones, then the lowest ids (the commonest merges)
u2b={c:b for b,c in ST.BYTE_TO_UNICODE.items()}
dec=lambda t:bytes(u2b.get(c,63) for c in t).decode('utf8','ignore')
seen=[int(k) for k in order if rep[int(k)] or ctx[int(k)] or txt[int(k)]>=3]; have=set(seen)
zh=[i for i,t in enumerate(VO[:200000]) if i not in have and any('\u4e00'<=c<='\u9fff' for c in dec(t))]; have|=set(zh)
low=[i for i in range(V) if i not in have]; full=np.array(seen+zh+low); print('seen',len(seen),'more Chinese',len(zh))
np.save(sys.argv[2],full[:65536])
