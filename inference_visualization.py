"""Compare reference and predicted reading order on a held-out page."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Rectangle

from DongbaHRO import JointDataset
from experiments.common import DATA, load


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--page", help="Test page key. Defaults to the first page.")
    parser.add_argument("--image", type=Path, help="Optional image in annotation coordinates.")
    args = parser.parse_args()
    pages = JointDataset(str(DATA), "test", True).pages
    b = next((p for p in pages if args.page is None or str(p["page_key"]) == args.page), None)
    if b is None:
        parser.error("Page not found in the page-split test set")
    out = load(args.seed)(b)
    order = []
    for group in out["sent_scores"].argsort():
        indices = torch.where(b["char_to_sentence_idx"] == group)[0]
        order.extend(indices[out["char_scores"][indices].argsort()].tolist())
    image = plt.imread(args.image) if args.image else None
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), layout="constrained")
    for ax, title, seq in zip(
        axes, ["Reference", "HiRO-Net"], [b["char_labels"].argsort().tolist(), order]
    ):
        if image is not None:
            ax.imshow(image, origin="upper")
        for rank, index in enumerate(seq, 1):
            x, y, x1, y1 = b["char_bboxes"][index].tolist()
            ax.add_patch(Rectangle((x, y), x1 - x, y1 - y, fill=False, edgecolor="#246496"))
            ax.text(
                (x + x1) / 2,
                (y + y1) / 2,
                str(rank),
                ha="center",
                va="center",
                fontsize=8,
                color="#17334f",
                bbox=dict(facecolor="white", alpha=0.8, lw=0, pad=1),
            )
        if image is None:
            ax.autoscale_view()
            ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.axis("off")
    dest = Path("visualizations") / f"{Path(str(b['page_key'])).name}_seed{args.seed}.png"
    dest.parent.mkdir(exist_ok=True)
    fig.savefig(dest, dpi=180)
    plt.close(fig)
    print(dest)


if __name__ == "__main__":
    main()
