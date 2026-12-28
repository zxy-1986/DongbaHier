"""Audit test input permutations and replay each saved validation-selected checkpoint."""
from experiments import *
from audit import load
import csv

@torch.no_grad()
def test(folder):
    ck=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    split,kind,seed,epochs=ck['job']
    pages=test_pages(split)
    model=AttentionGeom() if kind=="attentiongeom" else Pairwise() if kind=='pairwise' else CharAttentionMLP(256) if kind=='attention' else Variant(kind)
    model.load_state_dict(ck['state'])
    model.eval()
    target=pd.read_csv(folder/'test.csv').set_index('page')
    out=[]
    for i,b in enumerate(pages):
        g=torch.Generator().manual_seed(15_400+i)
        si=torch.randperm(len(b['sentence_labels']),generator=g)
        ci=torch.randperm(len(b['char_labels']),generator=g)
        sh={k:(v[si] if k.startswith('sentence_') else v[ci] if k.startswith('char_') else v) for k,v in b.items()}
        sh['char_to_sentence_idx']=si.argsort()[sh['char_to_sentence_idx']]
        a=model(b)
        s=model(sh)
        # Decode in the actual shuffled index space, with reference labels transported.
        clean=metrics(b,a)
        perm=metrics(sh,s)
        for k,v in clean.items(): assert abs(target.loc[b['page_key'],k]-v)<1e-8
        out.append(dict(split=split,model=kind,seed=seed,page=b['page_key'],
            ties=len(ci)-len(a['char_scores'].unique()),**{'delta_'+k:perm[k]-v for k,v in clean.items()}))
    return out

@lru_cache(None)
def test_pages(split):
    return JointDataset(str(DATA.with_name('dongba_data_splits_by_'+split)),'test',True).pages

if __name__=='__main__':
    torch.set_num_threads(1)
    for path in sorted(Path('runs').glob('*_60/test.csv')):
        dst=path.parent/'perm.csv'
        if dst.exists():continue
        pd.DataFrame(test(path.parent)).to_csv(dst,index=False)
    d=pd.concat([pd.read_csv(p) for p in Path('runs').glob('*_60/perm.csv')])
    d.to_csv('results/perm.csv',index=False)
    print(d.groupby(['split','model'])[['ties','delta_intra','delta_global_tau']].mean().round(7))
