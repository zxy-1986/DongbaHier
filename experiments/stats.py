"""Summarize matched runs, pairing both seeds and pages. Never report incomplete cells."""
import pandas as pd
import numpy as np
from pathlib import Path
import argparse

M = ["sentence", "intra", "global_tau"]


def collect():
    allpages = []
    timing = []
    for path in sorted(Path("runs").glob("*_60/test.csv")):
        split, kindseed = path.parent.name.split("_", 1)
        model, seed, _ = kindseed.rsplit("_", 2)
        h = pd.read_csv(path.parent / "history.csv")
        assert len(h) == 60
        df = pd.read_csv(path)
        assert df.page.nunique() == len(df) == (66 if split == "page" else 54)
        assert np.isfinite(df[M].to_numpy()).all()
        allpages.append(df.assign(split=split, model=model, seed=int(seed)))
        timing.append(
            dict(
                split=split,
                model=model,
                seed=int(seed),
                seconds=h.seconds.iloc[-1],
                epoch=int(h.iloc[h.validation_global.argmax()].epoch),
            )
        )
    if not allpages:
        raise SystemExit("Run python -m experiments.matched first.")
    df = pd.concat(allpages, ignore_index=True)
    df.to_csv("computed/new_pages.csv", index=False)
    index = ["split", "model", "seed"]
    per = (
        df.groupby(index)[M]
        .mean()
        .reset_index()
        .merge(pd.DataFrame(timing), on=index, validate="1:1")
    )
    per.to_csv("computed/new_seeds.csv", index=False)
    return df, per


def summarize():
    df, per = collect()
    index = ["split", "model", "seed"]
    np.testing.assert_allclose(df.groupby(index)[M].mean(), per.set_index(index).sort_index()[M])
    out = (
        per.groupby(index[:2])
        .agg(
            runs=("seed", "nunique"),
            seconds=("seconds", "median"),
            **{m + "_" + f: (m, f) for m in M for f in ["mean", "std"]},
        )
        .reset_index()
    )
    print(out.round(4).to_string(index=False))
    complete = out.query("runs==5")
    complete.to_csv("computed/new_summary.csv", index=False)
    pairs = []
    projects = pd.read_csv("splits/splits.csv").query("split=='test'")
    for split, table in complete.groupby("split"):
        if "full" not in set(table.model):
            continue

        def matrix(model):
            x = (
                df[(df.split == split) & (df.model == model)]
                .set_index(["seed", "page"])
                .sort_index()
            )
            return x[M]

        base = matrix("full")
        keys = base.index.get_level_values("page").unique()
        clusters = projects[projects.source == split].set_index("page").loc[keys].project.values
        contrasts = [("full", v) for v in sorted(set(table.model) - {"full"})]
        if {"mlp", "mlp_parent"} <= set(table.model):
            contrasts.append(("mlp_parent", "mlp"))
        for reference, target in contrasts:
            diff = (matrix(reference) - matrix(target)).to_numpy().reshape(5, len(keys), 3)
            assert np.isfinite(diff).all()
            for mode in ["pages", "projects"]:
                rng = np.random.default_rng(61009)
                group = clusters if mode == "projects" else np.arange(len(keys))
                _, g = np.unique(group, return_inverse=True)
                n = g.max() + 1
                # Independent seed and cluster draws, identical for each side of a contrast.
                sw = rng.multinomial(5, [0.2] * 5, 10000) / 5
                pw = rng.multinomial(n, np.full(n, 1 / n), 10000)[:, g]
                pw = pw / pw.sum(1, keepdims=True)
                for i, m in enumerate(M):
                    sample = ((sw @ diff[:, :, i]) * pw).sum(1)
                    lo, hi = np.quantile(sample, [0.025, 0.975])
                    pairs.append(
                        dict(
                            split=split,
                            reference=reference,
                            comparison=target,
                            unit=mode,
                            metric=m,
                            delta=diff[:, :, i].mean(),
                            low=lo,
                            high=hi,
                            n_clusters=n,
                        )
                    )
    pd.DataFrame(pairs).to_csv("computed/paired.csv", index=False)
    return len(per)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--progress", action="store_true")
    a = p.parse_args()
    Path("computed").mkdir(exist_ok=True)
    n = summarize()
    if not a.progress:
        assert n == 70, f"{n}/70 runs ready"
