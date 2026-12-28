# Supplementary experiments

Run from the repository root after [preparing both splits](../README.md).

## Matched comparisons

```bash
python -m experiments.matched --workers 2
python -m experiments.stats
```

The runner trains 10 page-split and 4 project-split configurations for 60 epochs each, using seeds 42, 123, 3407, 2025 and 2026. Completed runs in `runs/` are reused. The raw-box attention variant is a diagnostic. Use `attentiongeom` for the geometry-based attention baseline.

In `computed/new_summary.csv`, select `model=full` and `split=page` for the main comparison or `split=project` for the held-out project experiment. The paired 95% intervals in `computed/paired.csv` use 10,000 bootstrap draws over seeds and pages or projects.

## Original training protocol

For the original model and inference studies, keep one default checkpoint per seed under `checkpoints/`. Skip any seeds already trained with the default settings.

```bash
for seed in 42 123 3407 2025 2026; do
    python DongbaHRO.py --seed "$seed"
done
python -m experiments.efficiency
python -m experiments.robustness
python -m experiments.detection
```

These scripts compare direct parent projection with masked attention, perturb parent assignments and simulate detection errors, respectively. Outputs go to `computed/`.

For ablations, use a separate `--exp_name` and one of `--no_direction`, `--no_sent_self_attn`, `--use_char_self_attn`, `--no_mask` or `--fusion_type self_only`. For sentence pretraining, set `--stage1_epochs 8`. Add `--lambda_schedule linear` for the warm-up variant.
