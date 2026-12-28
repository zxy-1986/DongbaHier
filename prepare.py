"""Prepare graph-free CSV inputs from either supported Dongba annotation schema."""
from pathlib import Path
import pandas as pd
import argparse


def convert(df, schema):
    df = df.copy()
    page = "page_key"
    if schema == "expanded":
        assert (
            not df.groupby([page, "sentence_id"]).sentence_index.nunique().ne(1).any()
        ), "Each group needs one parent rank"
        assert (
            not df.groupby([page, "sentence_index"]).sentence_id.nunique().ne(1).any()
        ), "Each parent rank needs one group"
        df["sentence_id"] = df["sentence_index"]
        df["sentence_index"] = df["char_index"]
    keys = [page, "sentence_id", "sentence_index"]
    cols = keys + ["x0", "y0", "x1", "y1"]
    if df[cols].isna().any().any() or df.duplicated(keys).any():
        raise ValueError("Missing field or ambiguous order")
    for k in keys[1:]:
        df[k] = pd.to_numeric(df[k])
        if (df[k] % 1 != 0).any():
            raise ValueError("Non-integral label")
    if df.duplicated(keys).any():
        raise ValueError("Duplicate order after conversion")
    if (df.x1 < df.x0).any() or (df.y1 < df.y0).any():
        raise ValueError("Inverted box")
    df = df.sort_values(keys)
    if "global_index" in df and (df.groupby(page).global_index.diff() <= 0).any():
        raise ValueError("Global order contradicts the two-level reference")
    return df[cols]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("input", nargs="+")
    a.add_argument("--schema", choices=["training", "expanded"], required=True)
    a.add_argument("--out", type=Path, required=True)
    cfg = a.parse_args()
    d = convert(pd.concat([pd.read_csv(p) for p in cfg.input], ignore_index=True), cfg.schema)
    splits = pd.read_csv("splits/splits.csv")
    for name, g in splits.groupby("source"):
        if set(g.page) != set(d.page_key) or not g.page.is_unique:
            raise ValueError("Expected all Dongba page keys exactly once in the manifest")
        root = cfg.out / ("dongba_data_splits_by_" + name)
        root.mkdir(parents=True, exist_ok=True)
        for split, block in g.groupby("split"):
            frame = d[d.page_key.isin(block.page)]
            frame.to_csv(root / (split + ".csv"), index=False, mode="x")
