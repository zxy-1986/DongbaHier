from audit import *
from direct import Direct
import time, resource

@torch.no_grad()
def bench():
    torch.set_num_threads(1)
    pages=JointDataset(str(DATA),'test',True).pages
    rows=[]
    for seed in SEEDS:
        m,_=load(seed)
        direct=Direct(m)
        for b in pages:
            a,c=m(b),direct(b)
            torch.testing.assert_close(c,a,rtol=1e-5,atol=1e-5)
            for k in a:
                assert torch.equal(c[k].argsort(),a[k].argsort())
        for rep in range(6):
            for model in ([m,direct] if rep%2==0 else [direct,m]):
                t=time.perf_counter()
                for b in pages: model(b)
                ms=(time.perf_counter()-t)*1000/len(pages)
                rows.append(dict(seed=seed,rep=rep,model=type(model).__name__,params=sum(p.numel() for p in model.parameters()),ms=ms,peak_process_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    df=pd.DataFrame(rows)
    df.to_csv('results/efficiency.csv',index=False)
    print(df.groupby('model').median())
if __name__=='__main__':bench()
