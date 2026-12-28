import argparse, time, random, multiprocessing as mp
from functools import lru_cache
from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from DongbaHRO import JointDataset, JointModelV4Ablation, _bbox_to_geom_feats_page_norm as geom
from .common import DATA, SEEDS, metrics


def feature(b, unit):
    return torch.cat((geom(b[unit + "_bboxes"]), b[unit + "_dir_feat"]), 1)


class CharAttentionMLP(nn.Module):
    """
    - 句级：简单 MLP
    - 字级：先 MLP 编码，再 Multihead Self-Attention，然后 MLP 输出分数
    """

    def __init__(self, hidden_dim: int = 128, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        # sentence head
        self.sentence_head = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        # char encoder + self-attn + out
        self.char_enc = nn.Sequential(nn.Linear(4, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.char_out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, batch: Dict) -> Dict:
        sb = batch["sentence_bboxes"]  # [S,4]
        cb = batch["char_bboxes"]  # [N,4]

        sent_scores = self.sentence_head(sb).squeeze(-1)  # [S]

        enc = self.char_enc(cb).unsqueeze(0)  # [1,N,H]
        attn_out, _ = self.self_attn(enc, enc, enc)  # [1,N,H]
        attn_out = attn_out.squeeze(0)  # [N,H]
        char_scores = self.char_out(attn_out).squeeze(-1)  # [N]

        return {"sent_scores": sent_scores, "char_scores": char_scores}


class AttentionGeom(CharAttentionMLP):
    def __init__(self):
        super().__init__(256)
        self.sentence_head[0] = torch.nn.Linear(10, 256)
        self.char_enc[0] = torch.nn.Linear(8, 256)

    def forward(self, b):
        return super().forward(
            dict(sentence_bboxes=feature(b, "sentence"), char_bboxes=feature(b, "char"))
        )


class Pairwise(nn.Module):
    def __init__(self, hidden_dim=256, dropout=0.1, use_direction=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_direction = use_direction

        # 与JointModelV4相同的特征维度
        self.sent_in_dim = 6 + (4 if use_direction else 0)
        self.char_in_dim = 6 + (2 if use_direction else 0)

        # 句子级比较器
        self.sent_comparator = nn.Sequential(
            nn.Linear(self.sent_in_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

        # 字符级比较器
        self.char_comparator = nn.Sequential(
            nn.Linear(self.char_in_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, b):
        def compare(x, net):
            n = len(x)
            if n < 2:
                return x.new_zeros(n)
            i, j = torch.where(~torch.eye(n, dtype=torch.bool, device=x.device))
            return net(torch.cat((x[i], x[j]), 1)).view(n, n - 1).sum(1)

        return dict(
            sent_scores=compare(feature(b, "sentence"), self.sent_comparator),
            char_scores=compare(feature(b, "char"), self.char_comparator),
        )


class Variant(JointModelV4Ablation):
    def __init__(self, kind):
        super().__init__(
            use_sent_self_attn=kind not in ("mlp", "mlp_parent"),
            use_char_self_attn=kind == "local",
            fusion_type="self_only" if kind == "mlp" else "concat",
        )
        self.kind = kind
        if kind in ("mlp", "mlp_parent", "concat"):
            del self.char_cross_attn

    def forward(self, b):
        g = b["char_to_sentence_idx"]
        s = self.sent_backbone(feature(b, "sentence")).unsqueeze(0)
        if self.use_sent_self_attn:
            s = self.sent_self_attn(s, s, s)[0]
        c = self.char_backbone(feature(b, "char")).unsqueeze(0)
        if self.use_char_self_attn:
            c = self.char_self_attn(c, c, c, attn_mask=g[:, None] != g[None, :])[0]
        if self.kind != "mlp":
            if self.kind in ("concat", "mlp_parent"):
                p = s[:, g]
            else:
                mask = g[:, None] != torch.arange(s.size(1), device=g.device)
                p = self.char_cross_attn(c, s, s, attn_mask=mask)[0]
            c = torch.cat((c, p), -1)
        return dict(
            sent_scores=self.sent_head(s[0]).flatten(),
            char_scores=self.char_head(self.fuse(c[0])).flatten(),
        )


def loss(x, y, g=None, mode="full"):
    i, j = torch.where(y[:, None] < y[None, :])
    v = F.softplus(x[i] - x[j])
    if not len(v):
        return x.sum() * 0
    if mode not in ("within", "balanced"):
        return v.mean()
    same = g[i] == g[j]
    if mode == "within":
        return v[same].mean() if same.any() else x.sum() * 0
    return (v[same].mean() + v[~same].mean()) / 2 if same.any() and (~same).any() else v.mean()


@lru_cache(None)
def data(split):
    return [
        JointDataset(str(DATA.with_name("dongba_data_splits_by_" + split)), s, True).pages
        for s in ["train", "val", "test"]
    ]


@torch.no_grad()
def evaluate(model, pages):
    model.eval()
    return pd.DataFrame([dict(page=b["page_key"], **metrics(b, model(b))) for b in pages])


def train(job):
    split, kind, seed, epochs = job
    folder = Path("runs") / f"{split}_{kind}_{seed}_{epochs}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "test.csv").exists():
        return str(folder)
    trainset, val, test = data(split)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = (
        AttentionGeom()
        if kind == "attentiongeom"
        else Pairwise()
        if kind == "pairwise"
        else CharAttentionMLP(256)
        if kind == "attention"
        else Variant(kind)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best = -2
    start = time.monotonic()
    order = torch.Generator().manual_seed(seed)
    resume = folder / "resume.pt"
    first = 1
    history = []
    if resume.exists():
        obj = torch.load(resume, weights_only=True)
        model.load_state_dict(obj["state"])
        opt.load_state_dict(obj["opt"])
        scheduler.load_state_dict(obj["scheduler"])
        order.set_state(obj["order"])
        torch.set_rng_state(obj["rng"])
        history = obj["history"]
        first = len(history) + 1
        start -= history[-1][2]
        best = max(row[1] for row in history)
        torch.save(obj["best"], folder / "best.pt")
    with (folder / "history.csv").open("w") as f:
        print("epoch,validation_global,seconds", file=f)
        for row in history:
            print(*row, sep=",", file=f, flush=True)
        for epoch in range(first, epochs + 1):
            model.train()
            for ix in torch.randperm(len(trainset), generator=order):
                b = trainset[ix]
                opt.zero_grad()
                out = model(b)
                total = loss(out["sent_scores"], b["sentence_labels"]) + 0.7 * loss(
                    out["char_scores"], b["char_labels"], b["char_to_sentence_idx"], kind
                )
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
            scheduler.step()
            score = evaluate(model, val).global_tau.mean()
            history.append((epoch, float(score), time.monotonic() - start))
            print(*history[-1], sep=",", file=f, flush=True)
            if score > best:
                best = score
                torch.save(dict(epoch=epoch, job=job, state=model.state_dict()), folder / "best.pt")
            if epoch % 5 == 0 or epoch == epochs:
                torch.save(
                    dict(
                        state=model.state_dict(),
                        opt=opt.state_dict(),
                        scheduler=scheduler.state_dict(),
                        order=order.get_state(),
                        rng=torch.get_rng_state(),
                        history=history,
                        best=torch.load(folder / "best.pt", weights_only=True),
                    ),
                    folder / "resume.tmp",
                )
                (folder / "resume.tmp").replace(resume)
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True)["state"])
    evaluate(model, test).to_csv(folder / "test.tmp", index=False)
    (folder / "test.tmp").replace(folder / "test.csv")
    resume.unlink(missing_ok=True)
    return str(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--extra-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    jobs = [
        (s, k, seed, args.epochs)
        for seed in SEEDS
        for s, ks in [
            ("page", "within mlp concat balanced mlp_parent local attention pairwise full"),
            ("project", "full mlp mlp_parent pairwise"),
        ]
        for k in ks.split()
    ]
    if args.extra_only:
        jobs = []
    jobs.extend([("page", "attentiongeom", seed, args.epochs) for seed in SEEDS])
    jobs.sort(key=lambda j: j[1] != "pairwise")
    with mp.Pool(args.workers) as pool:
        for path in pool.imap_unordered(train, jobs):
            print(path, flush=True)
