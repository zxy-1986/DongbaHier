"""Inject assignment errors, leaving gold order immutable. Each group keeps an anchor."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from DongbaHRO import JointDataset
from .common import DATA, SEEDS, load, metrics
import multiprocessing as mp


def rebuild(b, g):
    out = dict(b, char_to_sentence_idx=g)
    boxes = b["char_bboxes"].numpy().astype(float)
    sd = []
    sb = []
    cd = np.zeros((len(g), 2))
    for sid in range(len(b["sentence_labels"])):
        loc = (g == sid).numpy()
        x = boxes[loc]
        sb.append([*x[:, :2].min(0), *x[:, 2:].max(0)])
        pts = (x[:, 2:] + x[:, :2]) / 2
        pts -= pts.mean(0)
        u = np.array([1.0, 0.0])
        if len(x) > 1:
            u = np.linalg.eigh(np.cov(pts.T))[1][:, -1]
            u = u / (np.linalg.norm(u) + 1e-8)
            if u[np.argmax(abs(u))] < 0:
                u = -u
        angle = np.arctan2(u[1], u[0])
        sd.append([*u, np.sin(angle), np.cos(angle)])
        for col, axis in enumerate([u, np.array([-u[1], u[0]], dtype=np.float32)]):
            proj = pts @ axis
            cd[loc, col] = proj / (abs(proj).max() + 1e-6)
    for field, value in [("sentence_dir_feat", sd), ("sentence_bboxes", sb), ("char_dir_feat", cd)]:
        out[field] = torch.tensor(value, dtype=torch.float32)
    return out


def assignments(b, rep, index):
    rng = np.random.default_rng(24680 + rep * 1000 + index)
    cs = b["char_to_sentence_idx"]
    s = len(b["sentence_labels"])
    ids = np.arange(s)
    anchors = [rng.choice(np.flatnonzero(cs.numpy() == k)) for k in ids]
    choices = rng.permutation(np.setdiff1d(np.arange(len(cs)), anchors)) if s > 1 else []
    cb = b["char_bboxes"].numpy()
    sb = b["sentence_bboxes"].numpy()
    centers = (sb[:, :2] + sb[:, 2:]) / 2
    targets = {"random": cs.clone(), "nearest": cs.clone()}
    for i in choices:
        candidates = ids[ids != int(cs[i])]
        pos = (cb[i, :2] + cb[i, 2:]) / 2
        targets["random"][i] = int(rng.choice(candidates))
        targets["nearest"][i] = int(
            candidates[np.linalg.norm(centers[candidates] - pos, axis=1).argmin()]
        )
    # Stochastic rounding avoids overrepresenting errors on short pages.
    offset = rng.random()
    for rate in [1, 5, 10, 20, 30]:
        selected = choices[: int(len(cs) * rate / 100 + offset)]
        for way, target in targets.items():
            g = cs.clone()
            g[selected] = target[selected]
            yield rate, way, g


@torch.inference_mode()
def run(rep):
    models = {seed: load(seed) for seed in SEEDS}
    rows = []
    for idx, b in enumerate(JointDataset(str(DATA), "test", True).pages):
        cs = b["char_to_sentence_idx"]
        clean = rebuild(b, cs)
        for k in ("sentence_dir_feat", "sentence_bboxes", "char_dir_feat"):
            torch.testing.assert_close(clean[k], b[k], rtol=1e-5, atol=1e-5)
        for rate, way, g in assignments(b, rep, idx):
            for mode, batch, decode in [
                ("fusion", dict(b, char_to_sentence_idx=g), cs),
                ("pipeline", rebuild(b, g), g),
            ]:
                for seed, m in models.items():
                    out = m(batch)
                    rows.append(
                        dict(
                            rep=rep,
                            seed=seed,
                            page=b["page_key"],
                            mode=mode,
                            method=way,
                            rate=rate,
                            changed=int((cs != g).sum()),
                            n=len(g),
                            **metrics(b, out, decode),
                        )
                    )
    pd.DataFrame(rows).to_csv(f"computed/perturb_{rep}.csv", index=False)
    return rep


if __name__ == "__main__":
    Path("computed").mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with mp.Pool(3) as pool:
        pool.map(run, range(3))
    df = pd.concat([pd.read_csv(f"computed/perturb_{i}.csv") for i in range(3)])
    keys = ["mode", "method", "rate"]
    summary = (
        df.groupby(keys + ["seed"])[["sentence", "intra", "global_tau"]]
        .mean()
        .groupby(keys)
        .agg(["mean", "std"])
    )
    summary.columns = ["_".join(x) for x in summary.columns]
    summary["actual_pct"] = 100 * df.groupby(keys).changed.sum() / df.groupby(keys).n.sum()
    summary.to_csv("computed/robustness.csv")
