# training

For now this folder holds only the tool that rebuilds the pre-training data.
The training code itself (extracting training examples, pre-training, RL) is
not released yet; see the repository's [README](../README.md#status).

| File | What it is |
| --- | --- |
| [`restore_m17.py`](restore_m17.py) | Rebuilds the three files the pre-training read (`sft-m17.jsonl`, `sft-m17-fg-holdout.jsonl`, `sft-m17-cond.npy`) from the parquet files of <https://huggingface.co/datasets/tokoroten-jp/tsume-gen-m17-pretraining>, byte for byte. `--check` compares each file's SHA-256 with the published one. |
| [`requirements.txt`](requirements.txt) | Its Python packages (`pyarrow`, `numpy`). |

```bash
python -m pip install -r training/requirements.txt
python training/restore_m17.py --parquet-dir DIR --out OUT --check
```

`DIR` holds `train.parquet`, `validation.parquet`, `test.parquet` and
`floodgate_holdout.parquet` downloaded from the dataset (about 565 MB in all).
