"""Explicit protocol for each archived Table 2/4/5 row. Uses final C by default."""
from pathlib import Path
import argparse,json
from DongbaHRO import TrainConfig,train

def config(model,seed,root,out,device):
    record=Path('records')/model/str(seed)/'results.json'
    cfg=json.loads(record.read_text())['config']
    cfg.update(device=device,save_dir=str(out),data_dir=str(root/cfg['data_dir']))
    return TrainConfig(**cfg)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=sorted(k.name for k in Path('records').iterdir() if k.is_dir()),default='C_joint_fixed')
    p.add_argument('--seed',type=int,choices=[42,123,3407,2025,2026],default=42)
    p.add_argument('--root',type=Path,default=Path('data'))
    p.add_argument('--out',type=Path,default=Path('retrained'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--show',action='store_true')
    a=p.parse_args()
    cfg=config(a.model,a.seed,a.root,a.out,a.device)
    if a.show:print(json.dumps(vars(cfg),indent=2))
    else:train(cfg)
