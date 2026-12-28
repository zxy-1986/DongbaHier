#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Inference-only robustness evaluation for HiRO-Net.

Perturbations:
1. bbox jitter: 2%, 5%, 10%
2. false negatives (missed detections): 5%, 10%, 20%
3. false positives (spurious detections): 5%, 10%, 20%

No training is performed.

Reported metrics:
- Sentence Kendall tau
- Intra-sentence Kendall tau on retained true characters
- Global Kendall tau on retained true characters
- Detection precision / recall
- Sequence edit score, which penalizes both FP insertions and FN deletions

The same perturbation realization is used across model seeds so that
cross-seed comparisons are paired and fair.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


# ============================================================
# Dynamic import
# ============================================================

def load_module(script_path):
    spec = importlib.util.spec_from_file_location(
        "hiro_v4_module",
        script_path
    )
    module = importlib.util.module_from_spec(spec)

    # Required for dataclass resolution
    sys.modules[spec.name] = module

    spec.loader.exec_module(module)
    return module


def safe_torch_load(path, device):
    try:
        return torch.load(
            path,
            map_location=device,
            weights_only=True
        )
    except TypeError:
        return torch.load(
            path,
            map_location=device
        )


# ============================================================
# Reproducible perturbation seed
# ============================================================

def stable_seed(base_seed, condition, repeat_id, page_key):
    text = f"{base_seed}|{condition}|{repeat_id}|{page_key}"
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


# ============================================================
# Character directional features
# Recomputed after detection perturbation
# ============================================================

def recompute_char_direction(
    char_bboxes: torch.Tensor,
    char_to_sentence_idx: torch.Tensor,
    num_sentences: int,
    use_direction: bool = True,
):
    n = int(char_bboxes.shape[0])

    if (not use_direction) or n == 0:
        return torch.zeros((n, 2), dtype=torch.float32)

    boxes = char_bboxes.detach().cpu().numpy()
    cs = char_to_sentence_idx.detach().cpu().numpy()

    cx = (boxes[:, 0] + boxes[:, 2]) * 0.5
    cy = (boxes[:, 1] + boxes[:, 3]) * 0.5
    centers = np.stack([cx, cy], axis=1)

    out = np.zeros((n, 2), dtype=np.float32)

    for sid in range(num_sentences):
        idx = np.where(cs == sid)[0]

        if len(idx) == 0:
            continue

        pts = centers[idx]
        ctr = pts.mean(axis=0)

        if len(idx) >= 2:
            pts0 = pts - ctr

            cov = np.cov(pts0.T)

            eigvals, eigvecs = np.linalg.eigh(cov)

            u = eigvecs[:, -1]

            u = u / (
                np.linalg.norm(u) + 1e-8
            )

            # Same deterministic sign canonicalization
            # as the final training code
            if abs(u[0]) >= abs(u[1]):
                if u[0] < 0:
                    u = -u
            else:
                if u[1] < 0:
                    u = -u

        else:
            u = np.array(
                [1.0, 0.0],
                dtype=np.float32
            )

        u_perp = np.array(
            [-u[1], u[0]],
            dtype=np.float32
        )

        proj_t = (pts - ctr) @ u
        proj_p = (pts - ctr) @ u_perp

        vmax_t = np.max(np.abs(proj_t)) + 1e-6
        vmax_p = np.max(np.abs(proj_p)) + 1e-6

        out[idx, 0] = (
            proj_t / vmax_t
        ).astype(np.float32)

        out[idx, 1] = (
            proj_p / vmax_p
        ).astype(np.float32)

    return torch.tensor(
        out,
        dtype=torch.float32
    )


# ============================================================
# BBox jitter
# ============================================================

def jitter_boxes(
    boxes: torch.Tensor,
    level: float,
    rng: np.random.Generator,
):
    """
    level=0.05 means approximately 5% perturbation
    relative to each character's own width/height.

    Perturb center and scale, while preserving a valid bbox.
    """

    arr = (
        boxes.detach()
        .cpu()
        .numpy()
        .astype(np.float32)
        .copy()
    )

    x0 = arr[:, 0]
    y0 = arr[:, 1]
    x1 = arr[:, 2]
    y1 = arr[:, 3]

    w = np.maximum(x1 - x0, 1.0)
    h = np.maximum(y1 - y0, 1.0)

    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5

    # Position perturbation
    cx_new = cx + rng.normal(
        0.0,
        level * w
    )

    cy_new = cy + rng.normal(
        0.0,
        level * h
    )

    # Size perturbation
    w_new = w * np.exp(
        rng.normal(
            0.0,
            level,
            size=len(w)
        )
    )

    h_new = h * np.exp(
        rng.normal(
            0.0,
            level,
            size=len(h)
        )
    )

    w_new = np.maximum(w_new, 1.0)
    h_new = np.maximum(h_new, 1.0)

    arr[:, 0] = cx_new - w_new * 0.5
    arr[:, 1] = cy_new - h_new * 0.5
    arr[:, 2] = cx_new + w_new * 0.5
    arr[:, 3] = cy_new + h_new * 0.5

    return torch.tensor(
        arr,
        dtype=torch.float32
    )


# ============================================================
# Synthetic false positives
# ============================================================

def generate_false_positive_box(
    sentence_box: np.ndarray,
    char_boxes_in_sentence: np.ndarray,
    rng: np.random.Generator,
):
    """
    Generate a plausible spurious character detection
    inside a sentence region.

    Its size is sampled from a true character in the
    same sentence, while its center is sampled within
    the parent sentence box.
    """

    if len(char_boxes_in_sentence) > 0:
        ref = char_boxes_in_sentence[
            rng.integers(
                0,
                len(char_boxes_in_sentence)
            )
        ]

        w = max(
            float(ref[2] - ref[0]),
            1.0
        )

        h = max(
            float(ref[3] - ref[1]),
            1.0
        )

        # Small size variation
        w *= math.exp(
            rng.normal(0.0, 0.15)
        )

        h *= math.exp(
            rng.normal(0.0, 0.15)
        )

    else:
        sw = max(
            float(
                sentence_box[2]
                - sentence_box[0]
            ),
            2.0
        )

        sh = max(
            float(
                sentence_box[3]
                - sentence_box[1]
            ),
            2.0
        )

        w = 0.15 * sw
        h = 0.15 * sh

    sx0, sy0, sx1, sy1 = (
        sentence_box.tolist()
    )

    # Keep center reasonably inside sentence region
    lo_x = sx0 + w * 0.5
    hi_x = sx1 - w * 0.5

    lo_y = sy0 + h * 0.5
    hi_y = sy1 - h * 0.5

    if hi_x <= lo_x:
        cx = (sx0 + sx1) * 0.5
    else:
        cx = rng.uniform(lo_x, hi_x)

    if hi_y <= lo_y:
        cy = (sy0 + sy1) * 0.5
    else:
        cy = rng.uniform(lo_y, hi_y)

    return np.array(
        [
            cx - w * 0.5,
            cy - h * 0.5,
            cx + w * 0.5,
            cy + h * 0.5,
        ],
        dtype=np.float32
    )


# ============================================================
# Perturb a page
# ============================================================

def perturb_page(
    batch,
    mode,
    level,
    rng,
    use_direction=True,
):
    """
    Returns:
        perturbed_batch
        orig_ids:
            original GT character id for true detections;
            unique negative id for false positives
        is_true:
            True for genuine character detections
        original_n:
            number of GT characters before perturbation
    """

    # Work on CPU
    p = {}

    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            p[k] = v.detach().cpu().clone()
        else:
            p[k] = v

    cb = p["char_bboxes"]
    cs = p["char_to_sentence_idx"]
    cl = p["char_labels"]

    sb = p["sentence_bboxes"]

    original_n = int(cb.shape[0])

    # Since current dataset uses global character order
    # as char_labels, these also serve as true IDs.
    orig_ids = cl.clone().long()

    is_true = torch.ones(
        original_n,
        dtype=torch.bool
    )

    # --------------------------------------------------------
    # Clean
    # --------------------------------------------------------

    if mode == "clean":
        return (
            p,
            orig_ids,
            is_true,
            original_n
        )

    # --------------------------------------------------------
    # BBox jitter
    # --------------------------------------------------------

    elif mode == "jitter":
        p["char_bboxes"] = jitter_boxes(
            cb,
            level,
            rng
        )

    # --------------------------------------------------------
    # False negatives
    # --------------------------------------------------------

    elif mode == "fn":
        n = original_n

        n_drop = int(
            round(level * n)
        )

        if level > 0 and n_drop == 0:
            n_drop = 1

        # Never remove all characters from a page
        n_drop = min(
            n_drop,
            max(n - 1, 0)
        )

        if n_drop > 0:
            drop_idx = rng.choice(
                n,
                size=n_drop,
                replace=False
            )

            keep = np.ones(
                n,
                dtype=bool
            )

            keep[drop_idx] = False

            keep = torch.from_numpy(keep)

            p["char_bboxes"] = (
                cb[keep].clone()
            )

            p["char_to_sentence_idx"] = (
                cs[keep].clone()
            )

            p["char_labels"] = (
                cl[keep].clone()
            )

            orig_ids = (
                orig_ids[keep].clone()
            )

            is_true = torch.ones(
                int(keep.sum()),
                dtype=torch.bool
            )

    # --------------------------------------------------------
    # False positives
    # --------------------------------------------------------

    elif mode == "fp":
        n_fp = int(
            round(level * original_n)
        )

        if level > 0 and n_fp == 0:
            n_fp = 1

        boxes_np = (
            cb.detach()
            .cpu()
            .numpy()
        )

        cs_np = (
            cs.detach()
            .cpu()
            .numpy()
        )

        sb_np = (
            sb.detach()
            .cpu()
            .numpy()
        )

        new_boxes = []
        new_sids = []
        new_ids = []

        # Weight sentence choice by number of
        # actual characters in each sentence
        valid_indices = np.arange(original_n)

        for fp_idx in range(n_fp):

            source_idx = int(
                rng.choice(valid_indices)
            )

            sid = int(
                cs_np[source_idx]
            )

            same_sid = (
                boxes_np[cs_np == sid]
            )

            fp_box = (
                generate_false_positive_box(
                    sb_np[sid],
                    same_sid,
                    rng
                )
            )

            new_boxes.append(fp_box)
            new_sids.append(sid)

            # Unique IDs that never occur in reference
            new_ids.append(
                -(fp_idx + 1)
            )

        if n_fp > 0:

            new_boxes = torch.tensor(
                np.stack(new_boxes),
                dtype=torch.float32
            )

            new_sids = torch.tensor(
                new_sids,
                dtype=torch.long
            )

            p["char_bboxes"] = torch.cat(
                [
                    cb,
                    new_boxes
                ],
                dim=0
            )

            p["char_to_sentence_idx"] = (
                torch.cat(
                    [
                        cs,
                        new_sids
                    ],
                    dim=0
                )
            )

            # Dummy labels are never used by the model
            p["char_labels"] = torch.cat(
                [
                    cl,
                    torch.full(
                        (n_fp,),
                        -1,
                        dtype=torch.long
                    )
                ],
                dim=0
            )

            orig_ids = torch.cat(
                [
                    orig_ids,
                    torch.tensor(
                        new_ids,
                        dtype=torch.long
                    )
                ],
                dim=0
            )

            is_true = torch.cat(
                [
                    torch.ones(
                        original_n,
                        dtype=torch.bool
                    ),
                    torch.zeros(
                        n_fp,
                        dtype=torch.bool
                    )
                ],
                dim=0
            )

    else:
        raise ValueError(
            f"Unknown perturbation mode: {mode}"
        )

    # --------------------------------------------------------
    # Recompute character directional features from
    # perturbed detections.
    #
    # Sentence-level detections/features are intentionally
    # kept fixed to isolate character-detection robustness.
    # --------------------------------------------------------

    p["char_dir_feat"] = (
        recompute_char_direction(
            p["char_bboxes"],
            p["char_to_sentence_idx"],
            int(
                p["sentence_bboxes"].shape[0]
            ),
            use_direction=use_direction,
        )
    )

    return (
        p,
        orig_ids,
        is_true,
        original_n
    )


# ============================================================
# Levenshtein sequence distance
# ============================================================

def levenshtein_distance(a, b):
    """
    a, b are lists of integer token IDs.
    """

    if len(a) < len(b):
        a, b = b, a

    previous = list(
        range(len(b) + 1)
    )

    for i, x in enumerate(
        a,
        start=1
    ):
        current = [i]

        for j, y in enumerate(
            b,
            start=1
        ):

            insert_cost = (
                current[j - 1] + 1
            )

            delete_cost = (
                previous[j] + 1
            )

            substitute_cost = (
                previous[j - 1]
                + (0 if x == y else 1)
            )

            current.append(
                min(
                    insert_cost,
                    delete_cost,
                    substitute_cost
                )
            )

        previous = current

    return previous[-1]


def sequence_edit_score(
    reference,
    prediction
):
    """
    1 - normalized Levenshtein distance.
    1.0 = perfect sequence.
    """

    denom = max(
        len(reference),
        len(prediction),
        1
    )

    dist = levenshtein_distance(
        reference,
        prediction
    )

    return 1.0 - dist / denom


# ============================================================
# Model loading
# ============================================================

def load_model(
    module,
    ckpt_path,
    device
):
    ckpt = safe_torch_load(
        ckpt_path,
        device
    )

    cfg = ckpt.get(
        "config",
        {}
    )

    model = module.JointModelV4Ablation(
        hidden_dim=cfg.get(
            "hidden_dim",
            256
        ),
        num_heads=cfg.get(
            "num_heads",
            4
        ),
        dropout=cfg.get(
            "dropout",
            0.1
        ),
        use_sent_self_attn=not cfg.get(
            "no_sent_self_attn",
            False
        ),
        use_char_self_attn=not cfg.get(
            "no_char_self_attn",
            False
        ),
        use_mask=not cfg.get(
            "no_mask",
            False
        ),
        fusion_type=cfg.get(
            "fusion_type",
            "concat"
        ),
    ).to(device)

    model.load_state_dict(
        ckpt["model_state_dict"]
    )

    model.eval()

    return model, cfg


# ============================================================
# Evaluate one perturbed page
# ============================================================

@torch.no_grad()
def evaluate_page(
    module,
    model,
    perturbed_batch,
    orig_ids,
    is_true,
    original_n,
    device,
):
    # Move tensors to GPU
    batch_dev = {
        k: (
            v.to(device)
            if isinstance(v, torch.Tensor)
            else v
        )
        for k, v in perturbed_batch.items()
    }

    out = model(
        batch_dev
    )

    sent_scores = (
        out["sent_scores"]
        .detach()
        .cpu()
    )

    char_scores = (
        out["char_scores"]
        .detach()
        .cpu()
    )

    sl = (
        perturbed_batch[
            "sentence_labels"
        ]
        .detach()
        .cpu()
    )

    cs = (
        perturbed_batch[
            "char_to_sentence_idx"
        ]
        .detach()
        .cpu()
    )

    orig_ids = (
        orig_ids.detach()
        .cpu()
    )

    is_true = (
        is_true.detach()
        .cpu()
    )

    # --------------------------------------------------------
    # Sentence-level metric
    # --------------------------------------------------------

    s_idx = torch.argsort(
        sent_scores,
        dim=0
    )

    s_rank = torch.empty_like(
        s_idx
    )

    s_rank[s_idx] = torch.arange(
        len(s_idx)
    )

    sent_tau = (
        module.compute_five_metrics(
            sl.numpy(),
            s_rank.numpy()
        )["kendall_tau"]
    )

    # --------------------------------------------------------
    # Predicted hierarchical sequence
    # Includes false positives
    # --------------------------------------------------------

    s_sorted = torch.argsort(
        sent_scores,
        dim=0
    )

    pred_all = []

    for sid in s_sorted.tolist():

        idx = (
            (cs == sid)
            .nonzero(
                as_tuple=False
            )
            .squeeze(-1)
        )

        if idx.numel() == 0:
            continue

        c_sorted = torch.argsort(
            char_scores[idx],
            dim=0
        )

        pred_all.extend(
            idx[c_sorted].tolist()
        )

    # --------------------------------------------------------
    # Global Kendall tau on matched true characters only
    # --------------------------------------------------------

    true_positions = (
        is_true.nonzero(
            as_tuple=False
        )
        .squeeze(-1)
    )

    true_pred_order = [
        x
        for x in pred_all
        if bool(is_true[x])
    ]

    pred_rank_map = {
        idx: rank
        for rank, idx
        in enumerate(true_pred_order)
    }

    y_true_global = (
        orig_ids[true_positions]
        .numpy()
    )

    y_pred_global = np.array(
        [
            pred_rank_map[
                int(idx)
            ]
            for idx
            in true_positions.tolist()
        ],
        dtype=np.int64
    )

    if len(y_true_global) > 1:
        global_tau = (
            module.compute_five_metrics(
                y_true_global,
                y_pred_global
            )["kendall_tau"]
        )
    else:
        global_tau = 0.0

    # --------------------------------------------------------
    # Intra-sentence Kendall tau on matched true chars
    # Same weighting convention as original evaluation
    # --------------------------------------------------------

    intra_sum = 0.0
    intra_weight = 0

    for sid in torch.unique(
        cs
    ).tolist():

        idx = (
            (
                (cs == sid)
                & is_true
            )
            .nonzero(
                as_tuple=False
            )
            .squeeze(-1)
        )

        if idx.numel() <= 1:
            continue

        # Sort all detections in this sentence,
        # then retain genuine characters
        all_sid_idx = (
            (cs == sid)
            .nonzero(
                as_tuple=False
            )
            .squeeze(-1)
        )

        all_sid_sorted = (
            all_sid_idx[
                torch.argsort(
                    char_scores[
                        all_sid_idx
                    ]
                )
            ]
            .tolist()
        )

        true_sid_sorted = [
            x
            for x
            in all_sid_sorted
            if bool(is_true[x])
        ]

        rank_map = {
            x: rank
            for rank, x
            in enumerate(
                true_sid_sorted
            )
        }

        y_true = (
            orig_ids[idx]
            .numpy()
        )

        y_pred = np.array(
            [
                rank_map[
                    int(x)
                ]
                for x
                in idx.tolist()
            ],
            dtype=np.int64
        )

        tau = (
            module.compute_five_metrics(
                y_true,
                y_pred
            )["kendall_tau"]
        )

        w = int(
            idx.numel()
        )

        intra_sum += tau * w
        intra_weight += w

    intra_tau = (
        intra_sum / intra_weight
        if intra_weight > 0
        else 0.0
    )

    # --------------------------------------------------------
    # Detection precision / recall
    # --------------------------------------------------------

    tp = int(
        is_true.sum().item()
    )

    total_detected = int(
        len(is_true)
    )

    fp = (
        total_detected - tp
    )

    fn = (
        original_n - tp
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / original_n
        if original_n > 0
        else 0.0
    )

    det_f1 = (
        2.0
        * precision
        * recall
        / (
            precision
            + recall
        )
        if (
            precision
            + recall
        ) > 0
        else 0.0
    )

    # --------------------------------------------------------
    # End-to-end sequence edit score
    #
    # Reference = all original GT character IDs.
    # Prediction = true IDs + synthetic FP IDs
    # in predicted hierarchical order.
    # --------------------------------------------------------

    reference_tokens = list(
        range(original_n)
    )

    prediction_tokens = [
        int(
            orig_ids[idx].item()
        )
        for idx
        in pred_all
    ]

    edit_score = (
        sequence_edit_score(
            reference_tokens,
            prediction_tokens
        )
    )

    return {
        "sentence_tau": float(
            sent_tau
        ),
        "intra_tau": float(
            intra_tau
        ),
        "global_tau": float(
            global_tau
        ),
        "precision": float(
            precision
        ),
        "recall": float(
            recall
        ),
        "det_f1": float(
            det_f1
        ),
        "sequence_edit_score": float(
            edit_score
        ),
        "n_gt": int(
            original_n
        ),
        "n_detected": int(
            total_detected
        ),
        "n_fp": int(
            fp
        ),
        "n_fn": int(
            fn
        ),
    }


# ============================================================
# Utility
# ============================================================

def condition_name(
    mode,
    level
):
    if mode == "clean":
        return "clean"

    pct = int(
        round(level * 100)
    )

    return f"{mode}_{pct:02d}"


def mean_sd(x):
    x = np.asarray(
        x,
        dtype=float
    )

    if len(x) <= 1:
        return (
            float(x.mean()),
            0.0
        )

    return (
        float(x.mean()),
        float(
            x.std(
                ddof=1
            )
        )
    )


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train_script",
        default=(
            "other/"
            "train_joint_v4_ablation_revision.py"
        )
    )

    parser.add_argument(
        "--data_dir",
        default=(
            "data/"
            ""
            "dongba_data_splits_by_page"
        )
    )

    parser.add_argument(
        "--ckpt_glob",
        default=(
            "checkpoints/"
            "training_strategy_multiseed/"
            "ablation_C_joint_fixed_seed*/"
            "best_model.pth"
        )
    )

    parser.add_argument(
        "--device",
        default="cuda"
    )

    parser.add_argument(
        "--out_dir",
        default=(
            "analysis_detection_robustness"
        )
    )

    parser.add_argument(
        "--perturb_seed",
        type=int,
        default=20260831
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3
    )

    parser.add_argument(
        "--jitter_levels",
        type=float,
        nargs="+",
        default=[
            0.02,
            0.05,
            0.10
        ]
    )

    parser.add_argument(
        "--fn_levels",
        type=float,
        nargs="+",
        default=[
            0.05,
            0.10,
            0.20
        ]
    )

    parser.add_argument(
        "--fp_levels",
        type=float,
        nargs="+",
        default=[
            0.05,
            0.10,
            0.20
        ]
    )

    parser.add_argument(
        "--max_ckpts",
        type=int,
        default=0,
        help=(
            "0 = all checkpoints; "
            "use 1 for a quick sanity check"
        )
    )

    args = parser.parse_args()

    device = torch.device(
        args.device
        if torch.cuda.is_available()
        else "cpu"
    )

    module = load_module(
        args.train_script
    )

    ckpt_paths = sorted(
        Path(".").glob(
            args.ckpt_glob
        )
    )

    if args.max_ckpts > 0:
        ckpt_paths = ckpt_paths[
            :args.max_ckpts
        ]

    if not ckpt_paths:
        raise FileNotFoundError(
            f"No checkpoints matched: "
            f"{args.ckpt_glob}"
        )

    print(
        f"Found {len(ckpt_paths)} "
        f"checkpoint(s)"
    )

    # All final models use direction features
    dataset = module.JointDataset(
        args.data_dir,
        "test",
        use_direction=True
    )

    print(
        f"Test pages: {len(dataset)}"
    )

    conditions = [
        ("clean", 0.0)
    ]

    conditions += [
        ("jitter", x)
        for x
        in args.jitter_levels
    ]

    conditions += [
        ("fn", x)
        for x
        in args.fn_levels
    ]

    conditions += [
        ("fp", x)
        for x
        in args.fp_levels
    ]

    out_dir = Path(
        args.out_dir
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    page_rows = []
    checkpoint_rows = []

    # ========================================================
    # Each checkpoint
    # ========================================================

    for ckpt_path in ckpt_paths:

        model, cfg = load_model(
            module,
            ckpt_path,
            device
        )

        model_seed = cfg.get(
            "seed",
            None
        )

        use_direction = cfg.get(
            "use_direction",
            True
        )

        print(
            "\n"
            + "=" * 90
        )

        print(
            "Checkpoint:",
            ckpt_path
        )

        print(
            "Model seed:",
            model_seed
        )

        print(
            "Use direction:",
            use_direction
        )

        per_ckpt_condition = {}

        # ====================================================
        # Each perturbation condition
        # ====================================================

        for mode, level in conditions:

            cname = condition_name(
                mode,
                level
            )

            n_repeats = (
                1
                if mode == "clean"
                else args.repeats
            )

            condition_page_metrics = []

            for repeat_id in range(
                n_repeats
            ):

                iterator = range(
                    len(dataset)
                )

                iterator = tqdm(
                    iterator,
                    desc=(
                        f"{cname} "
                        f"rep={repeat_id + 1}/"
                        f"{n_repeats}"
                    ),
                    leave=False
                )

                for page_idx in iterator:

                    batch = dataset[
                        page_idx
                    ]

                    page_key = batch.get(
                        "page_key",
                        str(page_idx)
                    )

                    seed = stable_seed(
                        args.perturb_seed,
                        cname,
                        repeat_id,
                        page_key
                    )

                    rng = (
                        np.random.default_rng(
                            seed
                        )
                    )

                    (
                        p_batch,
                        orig_ids,
                        is_true,
                        original_n
                    ) = perturb_page(
                        batch,
                        mode,
                        level,
                        rng,
                        use_direction=use_direction,
                    )

                    metrics = evaluate_page(
                        module,
                        model,
                        p_batch,
                        orig_ids,
                        is_true,
                        original_n,
                        device,
                    )

                    condition_page_metrics.append(
                        metrics
                    )

                    row = {
                        "checkpoint": str(
                            ckpt_path
                        ),
                        "model_seed": model_seed,
                        "condition": cname,
                        "mode": mode,
                        "level": level,
                        "repeat": repeat_id,
                        "page_key": page_key,
                    }

                    row.update(
                        metrics
                    )

                    page_rows.append(
                        row
                    )

            # Average pages and perturbation repeats
            metric_keys = [
                "sentence_tau",
                "intra_tau",
                "global_tau",
                "precision",
                "recall",
                "det_f1",
                "sequence_edit_score",
            ]

            ckpt_summary = {
                k: float(
                    np.mean(
                        [
                            x[k]
                            for x
                            in condition_page_metrics
                        ]
                    )
                )
                for k in metric_keys
            }

            per_ckpt_condition[
                cname
            ] = ckpt_summary

            row = {
                "checkpoint": str(
                    ckpt_path
                ),
                "model_seed": model_seed,
                "condition": cname,
                "mode": mode,
                "level": level,
            }

            row.update(
                ckpt_summary
            )

            checkpoint_rows.append(
                row
            )

            print(
                f"{cname:12s} | "
                f"In-Sen={ckpt_summary['intra_tau']:.4f} | "
                f"Global={ckpt_summary['global_tau']:.4f} | "
                f"P={ckpt_summary['precision']:.3f} | "
                f"R={ckpt_summary['recall']:.3f} | "
                f"Edit={ckpt_summary['sequence_edit_score']:.4f}"
            )

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ========================================================
    # Save page-level details
    # ========================================================

    page_csv = (
        out_dir
        / "page_level_results.csv"
    )

    with open(
        page_csv,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=page_rows[
                0
            ].keys()
        )

        writer.writeheader()
        writer.writerows(
            page_rows
        )

    # ========================================================
    # Multi-seed summary
    # Mean ± sample SD over final model seeds
    # ========================================================

    rows_by_condition = defaultdict(
        list
    )

    for row in checkpoint_rows:
        rows_by_condition[
            row["condition"]
        ].append(
            row
        )

    summary_rows = []

    metric_keys = [
        "sentence_tau",
        "intra_tau",
        "global_tau",
        "precision",
        "recall",
        "det_f1",
        "sequence_edit_score",
    ]

    clean_by_seed = {
        row["model_seed"]: row
        for row in checkpoint_rows
        if row["condition"] == "clean"
    }

    print(
        "\n"
        + "=" * 110
    )

    print(
        "FINAL SUMMARY "
        "(mean ± SD over model seeds)"
    )

    print(
        "=" * 110
    )

    print(
        f"{'Condition':12s} "
        f"{'In-Sen tau':22s} "
        f"{'Global tau':22s} "
        f"{'Precision':18s} "
        f"{'Recall':18s} "
        f"{'Edit score':22s}"
    )

    print(
        "-" * 110
    )

    for mode, level in conditions:

        cname = condition_name(
            mode,
            level
        )

        rows = rows_by_condition[
            cname
        ]

        summary = {
            "condition": cname,
            "mode": mode,
            "level": level,
            "n_models": len(rows),
        }

        for metric in metric_keys:

            values = [
                row[metric]
                for row in rows
            ]

            mean, sd = mean_sd(
                values
            )

            summary[
                f"{metric}_mean"
            ] = mean

            summary[
                f"{metric}_sd"
            ] = sd

        # Paired degradation from each model's clean baseline
        delta_global = []
        delta_intra = []
        delta_edit = []

        for row in rows:

            seed = row[
                "model_seed"
            ]

            clean = clean_by_seed[
                seed
            ]

            delta_global.append(
                row["global_tau"]
                - clean["global_tau"]
            )

            delta_intra.append(
                row["intra_tau"]
                - clean["intra_tau"]
            )

            delta_edit.append(
                row["sequence_edit_score"]
                - clean[
                    "sequence_edit_score"
                ]
            )

        dg_m, dg_sd = mean_sd(
            delta_global
        )

        di_m, di_sd = mean_sd(
            delta_intra
        )

        de_m, de_sd = mean_sd(
            delta_edit
        )

        summary[
            "delta_global_tau_mean"
        ] = dg_m

        summary[
            "delta_global_tau_sd"
        ] = dg_sd

        summary[
            "delta_intra_tau_mean"
        ] = di_m

        summary[
            "delta_intra_tau_sd"
        ] = di_sd

        summary[
            "delta_edit_score_mean"
        ] = de_m

        summary[
            "delta_edit_score_sd"
        ] = de_sd

        summary_rows.append(
            summary
        )

        print(
            f"{cname:12s} "
            f"{summary['intra_tau_mean']:.4f} ± "
            f"{summary['intra_tau_sd']:.4f}   "
            f"{summary['global_tau_mean']:.4f} ± "
            f"{summary['global_tau_sd']:.4f}   "
            f"{summary['precision_mean']:.3f} ± "
            f"{summary['precision_sd']:.3f}   "
            f"{summary['recall_mean']:.3f} ± "
            f"{summary['recall_sd']:.3f}   "
            f"{summary['sequence_edit_score_mean']:.4f} ± "
            f"{summary['sequence_edit_score_sd']:.4f}"
        )

    # Save checkpoint-level results
    ckpt_csv = (
        out_dir
        / "checkpoint_level_results.csv"
    )

    with open(
        ckpt_csv,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=checkpoint_rows[
                0
            ].keys()
        )

        writer.writeheader()
        writer.writerows(
            checkpoint_rows
        )

    # Save final summary
    summary_csv = (
        out_dir
        / "summary.csv"
    )

    with open(
        summary_csv,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=summary_rows[
                0
            ].keys()
        )

        writer.writeheader()
        writer.writerows(
            summary_rows
        )

    with open(
        out_dir / "summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            {
                "checkpoint_results":
                    checkpoint_rows,
                "summary":
                    summary_rows,
            },
            f,
            indent=2,
            ensure_ascii=False
        )

    print(
        "\nSaved to:",
        out_dir.resolve()
    )

    print(
        "  -",
        page_csv
    )

    print(
        "  -",
        ckpt_csv
    )

    print(
        "  -",
        summary_csv
    )


if __name__ == "__main__":
    main()
