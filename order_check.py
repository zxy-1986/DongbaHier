from experiments import *
from direct import Direct
from audit import load
def order(b,m):
 o=m({k:v for k,v in b.items() if 'labels' not in k})
 cs=b['char_to_sentence_idx']; c=o['char_scores']
 idx=torch.cat([ix[c[ix].argsort()] for j in o['sent_scores'].argsort() for ix in [torch.where(cs==j)[0]]])
 return b['char_labels'][idx],metrics(b,o)['global_tau'],int(any(len(c[cs==j].unique())<int((cs==j).sum()) for j in cs.unique()))
@torch.no_grad()
def run(kind):
 rows=[]
 pages=JointDataset(str(DATA),'test',True).pages
 for seed in SEEDS:
  if kind in ('direct','archive'):
   m=load(seed)[0]
   if kind=='direct':m=Direct(m)
  else:
   m=AttentionGeom() if kind=='attentiongeom' else Pairwise() if kind=='pairwise' else CharAttentionMLP(256) if kind=='attention' else Variant(kind)
   m.load_state_dict(torch.load(f'runs/page_{kind}_{seed}_60/best.pt',weights_only=True)['state'])
  m.eval()
  for j,b in enumerate(pages):
   g=torch.Generator().manual_seed(99100+j)
   s=len(b['sentence_labels']);cs=b['char_to_sentence_idx']
   ids=torch.randperm(s,generator=g)*17+103
   si=ids.argsort();ci=torch.randperm(len(cs),generator=g)
   sh={k:(v[si] if k.startswith('sentence_') else v[ci] if k.startswith('char_') else v) for k,v in b.items()}
   sh['char_to_sentence_idx']=torch.searchsorted(ids[si],ids[cs[ci]])
   a,t,ties=order(b,m);c,u,_=order(sh,m)
   rows.append([kind,seed,b['page_key'],t,u,int(torch.equal(a,c)),ties])
 return rows
if __name__=='__main__':
 with mp.Pool(4) as pool:
  df=pd.DataFrame(sum(pool.map(run,'archive direct full mlp mlp_parent concat pairwise attentiongeom attention within balanced local'.split()),[]),columns=['kind','seed','page','before','after','same','tied'])
 df.to_csv('results/check.csv',index=False)
 df.groupby('kind')[['before','after','same','tied']].mean().to_csv('results/audit.csv')
