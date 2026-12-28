from DongbaHRO import JointDataset, JointModelV4Ablation
from pathlib import Path
import json, torch, numpy as np, pandas as pd
from torch.nn import functional as F

DATA=Path('data/dongba_data_splits_by_page')
SEEDS=[42,123,3407,2025,2026]
def load(seed):
    folder=Path('records/C_joint_fixed')/str(seed)
    ck=torch.load(folder/'weights.pt',map_location='cpu',weights_only=True)
    model=JointModelV4Ablation(256,4,.1,use_char_self_attn=False)
    model.load_state_dict(ck['model_state_dict'])
    return model.eval(),json.loads((folder/'results.json').read_text())['test']

def tau(order,truth):
    x=truth[order].cpu().numpy()
    i,j=np.triu_indices(len(x),1)
    d=np.sign(x[j]-x[i])
    return d.sum()/max(1,np.count_nonzero(d))

def metrics(b,o,groups=None):
    s=o['sent_scores'].argsort()
    c=o['char_scores']
    cs=b['char_to_sentence_idx']
    if groups is None: groups=cs
    def sort(k,g):
        idx=torch.where(g==k)[0]
        return idx[c[idx].argsort()]
    glob=torch.cat([sort(k,groups) for k in s])
    intra=[sort(k,cs) for k in s]
    intra=[i for i in intra if len(i)>1]
    return dict(sentence=tau(s,b['sentence_labels']),
        intra=sum(len(i)*tau(i,b['char_labels']) for i in intra)/max(1,sum(map(len,intra))),
        global_tau=tau(glob,b['char_labels']))

@torch.no_grad()
def audit():
    pages=JointDataset(str(DATA),'test',use_direction=True).pages
    rows=[]
    for seed in SEEDS:
        m,ref=load(seed)
        a=m.char_cross_attn
        cache={}
        def capture(mod,args,kw,out):
            cache.update(value=kw['value'],context=out[0])
        handle=a.register_forward_hook(capture,with_kwargs=True)
        for b in pages:
            orig=m(b)
            parent=cache['value'][0]
            v=F.linear(parent,a.in_proj_weight.chunk(3)[2],a.in_proj_bias.chunk(3)[2])
            ctx=a.out_proj(v[b['char_to_sentence_idx']]).unsqueeze(0)
            diff=(ctx-cache['context']).abs().max().item()
            hook=a.register_forward_hook(lambda *args:(ctx,None))
            direct=m(b)
            hook.remove()
            g=torch.Generator().manual_seed(seed+len(rows))
            si=torch.randperm(len(parent),generator=g)
            ci=torch.randperm(len(ctx[0]),generator=g)
            shuffled={k:(t[si] if k.startswith('sentence_') else t[ci] if k.startswith('char_') else t) for k,t in b.items()}
            shuffled['char_to_sentence_idx']=si.argsort()[shuffled['char_to_sentence_idx']]
            po=m(shuffled)
            perm={'char_scores':po['char_scores'][ci.argsort()],'sent_scores':po['sent_scores'][si.argsort()]}
            row=dict(seed=seed,page=b['page_key'],context_max=diff)
            for name,out in zip(['original','direct','permuted'],[orig,direct,perm]):
                row.update({name+'_'+k:v for k,v in metrics(b,out).items()})
                row[name+'_score_max']=(out['char_scores']-orig['char_scores']).abs().max().item()
                row[name+'_changed']=int(any(not torch.equal(out[k].argsort(),orig[k].argsort()) for k in orig))
            rows.append(row)
        handle.remove()
        df=pd.DataFrame(rows[-len(pages):])
        print(seed,df.context_max.max(),df.direct_score_max.max(),df.direct_changed.sum(),df.permuted_changed.sum(),
              [df['original_'+k].mean()-ref[t+'/kendall_tau'] for k,t in zip(['sentence','intra','global_tau'],['sentence','intra','global'])],flush=True)
    pd.DataFrame(rows).to_csv('results/equivalence.csv',index=False)
if __name__=='__main__': audit()
