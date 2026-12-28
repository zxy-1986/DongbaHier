# HiRO-Net and DongbaHRO

**HiRO-Net: Hierarchy-Aware Reading Order Prediction for Irregular Dongba Manuscripts**

Given character boxes and sentence membership, HiRO-Net ranks sentences, orders characters within each sentence and combines them into a full-page reading sequence. The primary metric is page-averaged Kendall’s τ.

## Prepare the data

Run commands from the repository root. Download the [DongbaHRO annotations](https://huggingface.co/datasets/zhengxiaoying/DongbaHRO) and supply all 440 pages once across the input CSVs.

```bash
python -m pip install -r requirements.txt
python prepare.py path/to/train.csv path/to/val.csv path/to/test.csv --schema training --out data
```

Each character needs `page_key,x0,y0,x1,y1`. In the training schema, `sentence_id` gives the parent rank and `sentence_index` the within-sentence rank. For annotations with separate group ID, sentence rank and character rank, use `--schema expanded` with `sentence_id,sentence_index,char_index`.

The [split manifest](splits/splits.csv) assigns distinct pages to training, validation and test (308/66/66). The supplementary project split also keeps projects disjoint (301/85/54 pages).

## Train and evaluate

```bash
python DongbaHRO.py --show
python DongbaHRO.py --seed 42
python inference_visualization.py --seed 42
```

The default **C_joint_fixed** uses direction features, sentence self-attention and masked parent fusion. Character self-attention is disabled. Both levels train jointly from epoch 1 with RankNet and a fixed character loss weight of 0.7.

Training selects the checkpoint by validation global τ and saves `best_model.pth` and test metrics under `checkpoints/`. The visualization compares reference and predicted ranks on a test page.

## Reproduce the paper’s matched comparison

The five-seed page-split result for HiRO-Net is **0.9154 ± 0.0077** (mean ± sample SD). Use the [matched experiment runner](experiments/), which trains all compared models with the same CPU protocol. The single-seed command above runs the original training pipeline.

## Dataset license

DongbaHRO is released under CC BY-NC 4.0.
