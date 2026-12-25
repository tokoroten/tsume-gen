# training

The code that trained the generators of the paper (M18): pre-training (§3.3, §3.4) and the reinforcement
learning (§3.5) that gave `m18-rl-a1` ... `m18-rl-b3`. It also trains the previous generation, M17
(`branch-rl-large` and the `rl-*` runs). Not included: the judge heads of the `-aux` weights (see the repository's [README](../README.md#status)).

```bash
python -m pip install -r requirements.txt -r training/requirements.txt     # from the repository root
```

## 1. The data

| File | What it is |
| --- | --- |
| [`restore_m17.py`](restore_m17.py) | Rebuilds the files the M17 pre-training read (`sft-m17.jsonl`, `sft-m17-cond.npy`, `sft-m17-fg-holdout.jsonl`) from the parquet files of <https://huggingface.co/datasets/tokoroten-jp/tsume-gen-m17-pretraining>, byte for byte. `--check` compares each file's SHA-256 with the published one. |
| [`restore_m18.py`](restore_m18.py) | The same for M18: `sft-m18.jsonl`, `sft-m18-cond.npy`, `sft-m18-cond.meta.json`, `sft-m18-fg-holdout.jsonl` and `sft-m18-eval-loss.jsonl` from <https://huggingface.co/datasets/tokoroten-jp/tsume-gen-m18-pretraining> (`--dataset-dir` is the downloaded dataset with its `data/` and `meta/` folders). |

```bash
python training/restore_m17.py --parquet-dir DIR --out OUT --check
python training/restore_m18.py --dataset-dir DIR18 --out OUT18 --check
```

`DIR` holds `train.parquet`, `validation.parquet`, `test.parquet` and `floodgate_holdout.parquet` (about
565 MB in all). `DIR18` is the whole M18 dataset (about 2.6 GB of parquet); its rebuilt files take about
27 GB.

**Who judged the M18 rows.** Not every label comes from the judge of §3.2 of the paper; the paper does not
mention this. The sound problems of 3 plies or more do. Two kinds of rows keep the verdict of our earlier Rust
solver, under the earlier rule B: about 0.39 million of the 0.44 million sound problems of 1 ply, and about 16.7
million of the 28.5 million diagrams that break a rule. The latter were taken only for reasons that the change of
rule B leaves valid: an alternative mate no longer than the solution, an attacker piece left in hand, or a piece
without a part. (Counts over all splits; the dataset card has them
in full: [Who judged the rows](https://huggingface.co/datasets/tokoroten-jp/tsume-gen-m18-pretraining#who-judged-the-rows).)

## 2. Pre-training

```bash
python training/pretrain.py --run sft-small --rows OUT/sft-m17.jsonl --labels OUT/sft-m17-cond.npy --out runs/sft-small
python training/pretrain.py --run m18-sft-large-k5-d2b --rows OUT18/sft-m18.jsonl --labels OUT18/sft-m18-cond.npy --out runs/large-k5
python training/pretrain.py ... --resume runs/large-k5/last.pt      # after a stop
```

`--run` takes the name of a published model and sets its recipe: `m18-sft-<size>-k<k>-d2a` / `-d2b` (`k`
move slots, decay from step 80,000 / 120,000; the paper's generator is `m18-sft-large-k5-d2b`, its EMA),
`m18-sft-small-r<n>-d2a` (`n` register slots) and, for M17, `sft-small`, `sft-medium`, `sft-large`. The weights land in `final` and `final-ema`, which
`generator/generate_min.py --weights-dir` reads.

| File | What it is |
| --- | --- |
| [`pretrain.py`](pretrain.py) | The recipes, the loss, the training loop, the validation and the output. |
| [`sft_data.py`](sft_data.py) | Rows to token ids, the draw of a batch, the hiding of conditions. |
| [`masking.py`](masking.py) | Which slots a training example hides or corrupts, and the penalties for broken rules of shogi. |

The published runs used one GPU and bf16. The whole file is read into memory first (the M18 file has
34.9 million training rows).

## 3. Reinforcement learning

It needs three programs besides Python:

- the Rust solver of this repository (`cd solver && cargo build --release`), for the legality of a diagram;
- [KomoringHeights](https://github.com/tokoroten/KomoringHeights/releases/tag/tsume-f12d84ba), a separate
  program under the GPL v3 that is **not** part of this repository: see [`judge/`](../judge/README.md);
- Node.js, for the techniques a request can name (`tesuji.cjs`, no packages).

```bash
python training/rl.py hashes --dataset-dir DIR18 --out known.npy
python training/rl.py run --arm B --seed 2 --known known.npy --kh KH_EXECUTABLE --workers 30 --out runs/b2
```

**The reward is more than the 1 or 0 that §3.5 of the paper states.** The 1 of a board is reduced when like
boards were rewarded in earlier rounds: it becomes `1 / (1 + n) ** 0.5`, where `n` is the number of boards
rewarded so far with the same last moves, with the same shape of solution, or near the same board, whichever is
largest. A board that was itself rewarded before earns 0. The published runs used this, and `rl.py` does the same
(`Decay` in `rl_reward.py`).

`hashes` lists the diagrams of the pre-training data, which earn no reward. `run --arm B --seed 2` is the run of
`m18-rl-b2` (setting B of the paper): 12 rounds from `m18-sft-large-k5-d2b-ema`, each about 71,000 boards. Judging a round took the
published runs about 80 CPU-core hours. To see the loop work on a CPU, give a small model and few boards:

```bash
python training/rl.py run --base m18-sft-small-k3-d2a-ema --boards 8 --rounds 2 --device cpu --known known.npy --kh KH_EXECUTABLE --out runs/try
```

| File | What it is |
| --- | --- |
| [`rl.py`](rl.py) | The requests, the seeds and the four steps of a round: generate, judge, reward, update. |
| [`rl_decode.py`](rl_decode.py) | The decode whose probability is known, and its replay. |
| [`rl_reward.py`](rl_reward.py) | Reward, decay of repeated puzzles, advantage, thinning, balance of the lengths, the stop rules. |
| [`rl_words.py`](rl_words.py), [`tesuji.cjs`](tesuji.cjs) | Whether a board shows what was asked for, and the keys of like puzzles. |
| [`board_distance.py`](board_distance.py) | The distance between two diagrams. |
| [`rl_update.py`](rl_update.py) | The PPO update. |

## 4. Reinforcement learning of the previous generation

`branch-rl-large` and the `rl-*` weights (M17) come from another method, which the paper does not use. Boards are made
in groups of eight that share a request and, mostly, the first rounds of the decode; each is scored against the rest of
its group. The reward is 1 when the shortest mate has exactly the length asked for, whatever else is wrong with the
board. It needs the Rust solver only.

```bash
python training/rl_m17.py --rows OUT/sft-m17.jsonl --labels OUT/sft-m17-cond.npy --out runs/branch-rl
```

| Published weights (2,000 updates; `-ema`: the moving average) | `--groups` | `--seed` |
| --- | --- | --- |
| `branch-rl-large` | `mixed` | 20261102 |
| `rl-indep-large-s0`, `-s1` | `independent` | 20261102, 20261114 |
| `rl-branchonly-large-s0`, `-s1` | `branched` | 20261102, 20261114 |

`--groups-per-length 8 --cycles 2 --device cpu --base sft-small` tries the loop on a CPU. The published runs judged with
an earlier version of the solver.

| File | What it is |
| --- | --- |
| [`rl_m17.py`](rl_m17.py) | The whole loop: groups, judging, advantage, update. |

## How close it is to the runs behind the weights

This is a shorter form of the code of those runs, checked against it: from the same start and the same rows
the pre-training gives the same weights up to rounding (1e-7 over ten steps of a tiny model on a CPU), the RL
decode and update the same numbers, and the reward step the same advantages for the recorded boards of a
published run. Two cycles of `rl_m17.py` on a tiny model give the original's boards, and its weights up to rounding
(2e-7). On a GPU the bits depend on the device and the PyTorch version, so a new run gives a model of the
same kind, not the same file.

## Tests

```bash
python -m pip install pytest
python -m pytest tests
```

A tiny model on the CPU, no download. With `TSUME_KH` naming the KomoringHeights executable (and the solver built and
Node.js installed), the tests also judge eleven diagrams with known verdicts and run two rounds of the RL.
