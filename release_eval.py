"""Replay archived models with portable weights. Takes the root of converted data."""
from audit import JointDataset, JointModelV4Ablation, metrics, torch, pd, Path, json
import argparse
from functools import lru_cache

@lru_cache(None)
def pages(data,flag):
    return JointDataset(str(data),'test',flag).pages

@torch.no_grad()
def run(folder,root):
    obj=json.loads((folder/'results.json').read_text())
    cfg=obj['config']
    model=JointModelV4Ablation(cfg['hidden_dim'],cfg['num_heads'],cfg['dropout'],not cfg['no_sent_self_attn'],
                              not cfg['no_char_self_attn'],not cfg['no_mask'],cfg['fusion_type'])
    ck=torch.load(folder/'weights.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(ck['model_state_dict'])
    model.eval()
    rows=[]
    errors={'within':0,'between':0}
    pairs=errors.copy()
    for b in pages(root/cfg['data_dir'],cfg['use_direction']):
        o=model(b)
        rows.append(dict(page=b['page_key'],**metrics(b,o)))
        if folder.parent.name=='C_joint_fixed':
            cs=b['char_to_sentence_idx']
            order=torch.cat([idx[o['char_scores'][idx].argsort()] for k in o['sent_scores'].argsort() for idx in [torch.where(cs==k)[0]]])
            i,j=torch.triu_indices(len(cs),len(cs),1)
            same=cs[i]==cs[j]
            wrong=(order.argsort()[i]-order.argsort()[j])*(b['char_labels'][i]-b['char_labels'][j])<0
            for k,mask in [('within',same),('between',~same)]:
                pairs[k]+=int(mask.sum())
                errors[k]+=int((wrong&mask).sum())
    out=pd.DataFrame(rows).mean(numeric_only=True).to_dict()
    for metric,ref in [('sentence','sentence'),('intra','intra'),('global_tau','global')]:
        out['diff_'+metric]=out[metric]-obj['test'][ref+'/kendall_tau']
    if sum(pairs.values()):
        for k in pairs:
            out[k+'_pairs']=pairs[k]
            out[k+'_errors']=errors[k]
            out[k+'_rate']=errors[k]/pairs[k]
            out[k+'_share']=errors[k]/sum(errors.values())
    return dict(model=folder.parent.name,seed=cfg['seed'],**out)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--root',type=Path,default=Path('data'))
    a.add_argument('--model',default='C_joint_fixed')
    a.add_argument('--out',type=Path,default=Path('replayed.csv'))
    args=a.parse_args()
    torch.set_num_threads(1)
    dirs=sorted(Path('records').glob(('*' if args.model=='all' else args.model)+'/*/weights.pt'))
    if not dirs: raise ValueError('No matching weights. Place matching checkpoints in records/<model>/<seed>/weights.pt.')
    r=pd.DataFrame([run(p.parent,args.root) for p in dirs])
    r.to_csv(args.out,index=False)
    print(r.groupby('model')[['sentence','intra','global_tau']].mean())
    print(r.filter(regex='^diff_').abs().max())
