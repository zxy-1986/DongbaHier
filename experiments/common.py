from DongbaHRO import JointDataset, JointModelV4Ablation
from pathlib import Path
import torch, numpy as np


DATA = Path("data/dongba_data_splits_by_page")
SEEDS = [42, 123, 3407, 2025, 2026]


def load(seed):
    paths = list(Path("checkpoints").glob(f"ablation_C_joint_fixed_seed{seed}_*/best_model.pth"))
    if len(paths) != 1:
        raise ValueError(
            f"Expected one C_joint_fixed checkpoint for seed {seed}, found {len(paths)}"
        )
    ck = torch.load(paths[0], map_location="cpu", weights_only=True)
    cfg = ck["config"]
    if (
        cfg["seed"] != seed
        or cfg["no_mask"]
        or cfg["no_sent_self_attn"]
        or cfg["no_char_self_attn"] is False
        or cfg["fusion_type"] != "concat"
        or not cfg["use_direction"]
    ):
        raise ValueError(f"Expected the default model for seed {seed}")
    model = JointModelV4Ablation(cfg["hidden_dim"], cfg["num_heads"], cfg["dropout"])
    model.load_state_dict(ck["model_state_dict"])
    return model.eval()


def tau(order, truth):
    x = truth[order].cpu().numpy()
    i, j = np.triu_indices(len(x), 1)
    d = np.sign(x[j] - x[i])
    return d.sum() / max(1, np.count_nonzero(d))


def metrics(b, o, groups=None):
    s = o["sent_scores"].argsort()
    c = o["char_scores"]
    cs = b["char_to_sentence_idx"]
    if groups is None:
        groups = cs

    def sort(k, g):
        idx = torch.where(g == k)[0]
        return idx[c[idx].argsort()]

    glob = torch.cat([sort(k, groups) for k in s])
    intra = [sort(k, cs) for k in s]
    intra = [i for i in intra if len(i) > 1]
    return dict(
        sentence=tau(s, b["sentence_labels"]),
        intra=sum(len(i) * tau(i, b["char_labels"]) for i in intra) / max(1, sum(map(len, intra))),
        global_tau=tau(glob, b["char_labels"]),
    )
