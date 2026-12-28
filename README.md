# HiRO-Net and DongbaHRO

Official implementation of **HiRO-Net: Hierarchy-Aware Reading Order Prediction for Irregular Dongba Manuscripts**.

Given character boxes and their sentence membership, HiRO-Net ranks sentences, ranks characters inside each sentence, and concatenates the groups in predicted order. The primary metric is Kendall’s τ for the complete character sequence, averaged over pages. The core task assumes known boxes and membership.

## Quick start

Run commands from the repository root in a fresh Python environment.

```bash
git clone https://github.com/zxy-1986/DongbaHRO.git
cd DongbaHRO
python -m pip install -r requirements.txt
python DongbaHRO.py --show
python stats.py
```

These last two commands require no dataset or checkpoints. They display the training configuration and recompute the matched comparisons from the included results. Compare `computed/new_summary.csv` and `computed/paired.csv` with the files in [results](results/).

## Data and splits

Download the [DongbaHRO annotations](https://huggingface.co/datasets/zhengxiaoying/DongbaHRO). The benchmark contains 440 pages, 3,637 sentences and 30,857 characters. Supply all pages once, in one CSV or multiple disjoint CSVs. Each row represents one character with `page_key,x0,y0,x1,y1` plus the ordering fields below.

| Schema | Parent group | Sentence rank | Within-sentence rank |
| --- | --- | --- | --- |
| training | sentence_id | sentence_id | sentence_index |
| expanded | sentence_id | sentence_index | char_index |

```bash
python prepare.py path/to/train.csv path/to/val.csv path/to/test.csv --schema training --out data
```

For the expanded format, substitute `--schema expanded`. The converter validates the labels, checks page IDs against [the split manifest](results/splits.csv), and creates both directories below. It refuses to overwrite existing CSVs.

| Directory under data/ | Train | Validation | Test | Held-out unit |
| --- | ---: | ---: | ---: | --- |
| dongba_data_splits_by_page | 308 | 66 | 66 | Page |
| dongba_data_splits_by_project | 301 | 85 | 54 | Project |

Pages are disjoint in both protocols. In the page split, 21 of the 22 test projects also contribute **other pages** to training. The project split holds out entire projects (23/4/6 projects).

## Train HiRO-Net

```bash
python DongbaHRO.py --data_dir data/dongba_data_splits_by_page --seed 42
python DongbaHRO.py --help
```

The default is **C_joint_fixed**. Training starts jointly at epoch 1 with RankNet and a fixed character loss weight of 0.7. Direction features, sentence self-attention, masked cross-attention and concatenation are enabled. Character self-attention is disabled. The warm-up length is ignored for the fixed schedule. Training uses CUDA when available, or specify `--device cpu`. Each run saves its validation-selected `best_model.pth` and `results.json` under `checkpoints/`.

The character loss compares all ordered-by-reference pairs on the same page. Of 893,623 training pairs in the page split, 774,958 (86.72%) span different sentences. This is a count of training comparisons. Evaluation still uses the whole page.

For ablations use `--no_direction`, `--no_sent_self_attn`, `--use_char_self_attn`, `--no_mask` or `--fusion_type self_only`. To inspect and rerun a saved configuration:

```bash
python reproduce.py --model A_final_linear --seed 42 --show
python reproduce.py --model C_joint_fixed --seed 42 --device cpu
```

[records](records/) stores configurations and reference metrics for five seeds per model. FCR-500 and OHG runs require separately prepared datasets in the directories shown by `--show`. Each corpus is trained independently. The archived GPU result for C_joint_fixed is 0.9201 ± 0.0034. Use the matched CPU runs below for comparisons across architectures.

## Matched experiments

| Model | Page split τ | Project split τ |
| --- | ---: | ---: |
| MLP | 0.8766 ± 0.0019 | 0.8990 ± 0.0037 |
| MLP with parent features | 0.9145 ± 0.0010 | 0.9142 ± 0.0019 |
| Pairwise | 0.8973 ± 0.0044 | 0.9084 ± 0.0064 |
| HiRO-Net | 0.9154 ± 0.0077 | 0.9219 ± 0.0061 |

Values are means ± sample standard deviations over seeds 42, 123, 3407, 2025 and 2026. The [full comparison](results/new_summary.csv) covers 10 page-split and 4 project-split configurations. The matched runs use 60 epochs and select checkpoints by validation global τ.

```bash
python experiments.py --workers 2
python stats.py --from-runs
```

This runs 70 training jobs and rebuilds the tables from `runs/`. Adjust workers to available CPU and memory. The [paired intervals](results/paired.csv) use 10,000 bootstrap draws over seeds and pages or project clusters, keeping each model pair aligned. For HiRO-Net versus MLP with parent features, the 95% intervals include zero on both splits.

## Additional checks

- [audit.py](audit.py) and [direct.py](direct.py) check the single-parent mask. With only one eligible key per character, the attention output at inference can be obtained directly from the parent value and output projections.
- [order_check.py](order_check.py) and [recheck.py](recheck.py) test sensitivity to input order. See [the order audit](results/audit.csv) and [page-level checks](results/check.csv).
- [release_eval.py](release_eval.py) evaluates saved models. [efficiency.py](efficiency.py), [robustness.py](robustness.py) and [detection.py](detection.py) provide timing and perturbation experiments.
- Checkpoint-based scripts require local weights. For archived configurations place the matching training checkpoint at `records/<model>/<seed>/weights.pt`. Some checks need all five seeds and the matched runs. Run audits in a working copy as they write tables under `results/`. Raw annotations, images and model weights are excluded from this repository.
- The original standalone baseline trainers and visualization script remain available. Use `experiments.py` for the matched comparison above.

## Dataset license

DongbaHRO is released under **CC BY-NC 4.0**.
