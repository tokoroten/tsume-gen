# tsume-gen: generating tsume shogi problems by filling the board and the solution together

[日本語](README.ja.md) · AI coding agents: see [AGENTS.md](AGENTS.md)

Code for a deep-learning generator of tsume shogi (Japanese chess mate problems) and for the exact solver that judges what it generates. This repository is the release described in §6 of the paper "盤面と正解手順を同時に生成する詰将棋の自動作問：MaskGIT と厳密ソルバによる強化学習" (Automatic Tsume-Shogi Composition by Jointly Generating the Board and the Solution: Reinforcement Learning with MaskGIT and an Exact Solver), 68th Programming Symposium (IPSJ).

- The generator is a bidirectional Transformer based on MaskGIT. Starting from a fully masked input, it fills the board, the attacker's pieces in hand and the first moves of the solution (five in the paper's generator) together.
- The solver is a df-pn tsume solver written in Rust. It decides whether a generated diagram is a *minimal sound problem* in the paper's sense: a forced mate with no alternative solution (yozume), no attacker pieces left over at the end, no piece that takes no part, and no piece that can be removed with the solution kept.
- No human-composed tsume problem was used, either for training or for generation.

## Quick start

```bash
git clone https://github.com/tokoroten/tsume-gen && cd tsume-gen
python -m pip install -r requirements.txt
python examples/quickstart_m18.py --model m18-sft-small-k3-d2a-ema
```

This downloads a small model (30 MB) and draws four generated diagrams as text, on the CPU; it needs no Rust. To judge diagrams, build the solver ([Setup](#setup)). A virtual environment is described there too.

## What §6 of the paper refers to

| §6 of the paper | where | status |
| --- | --- | --- |
| Dataset (v6: about 78.96 million diagrams, about 13.75 million of them minimal sound problems; CC BY 4.0) | <https://huggingface.co/datasets/tokoroten-jp/generated-tsume-shogi> | released |
| Pre-training data (about 35.55 million examples, about 34.92 million of them for training; CC BY 4.0) | <https://huggingface.co/datasets/tokoroten-jp/tsume-gen-m18-pretraining> | released |
| Weights: the paper's generator (`m18-sft-large-k5-d2b-ema`: large, five solution moves, 150,000 steps) and the six models after the RL of §4.3 (`m18-rl-a1` to `m18-rl-a3`, `m18-rl-b1` to `m18-rl-b3`); CC BY 4.0 | <https://huggingface.co/tokoroten-jp/tsume-gen> | released |
| Inference code and Python samples | `generator/` and `examples/` in this repository | released |
| Solver | `solver/` in this repository | released |
| The modified KomoringHeights that the paper's judge is built on (GPL-3.0) | <https://github.com/tokoroten/KomoringHeights> | released (a separate program, not part of this repository) |
| Training code of the paper's generators: pre-training and the RL of §4.3 | [`training/`](training/README.md) and [`judge/`](judge/README.md) in this repository | released |
| Mass-production pipeline (generation, judging, reduction, repair by adding a defender piece) | this repository | not yet released (see [Status](#status)) |
| The paper itself (PDF and figures) | [`paper/`](paper/README.md) in this repository | released |
| Problem generation in the browser | <https://tsume.quest/generate> | live (not part of this repository) |
| Not in the paper: the previous generation of weights, M17 (up to 11 plies), and its training data | <https://huggingface.co/tokoroten-jp/tsume-gen>, <https://huggingface.co/datasets/tokoroten-jp/tsume-gen-m17-pretraining> | released |
| Not in the paper: M19, a later and larger generator (17 plies or longer; [M19 weights](#m19-weights)) | <https://huggingface.co/tokoroten-jp/tsume-gen> | weights released; the training data is not |

## Contents

| Path | What it is |
| --- | --- |
| [`solver/`](solver/README.md) | The Rust tsume solver (crate `tsume-solver`): exact forced-mate search, the composition rules, and the JSON-lines stages `validate`, `solve` and `reduce` that judge a diagram. The subcommands that built diagrams of the dataset (`distill`, `extend`, `mine`) are part of the solver and are included. |
| [`generator/`](generator/README.md) | `generate_min.py`: the generator's inference code (PyTorch) in one file: the model, weight loading, the condition inputs, the unmasking decode and the output as SFEN plus the first moves of the main line. It reads the paper's weights (M18), those of the previous generation (M17) and M19, a later model that is not in the paper. It also runs on its own (`python generator/generate_min.py --help`). |
| [`examples/`](examples/README.md) | `generate_and_judge.py`: the sample: download weights from Hugging Face, generate diagrams, judge them with the solver. `quickstart_m18.py` and `conditions_m18.py`: short samples of the paper's weights (M18), without the solver. `quickstart_m19.py`: the same for M19. |
| [`paper/`](paper/README.md) | The paper (PDF, Japanese) and its figures. Copyright IPSJ; not under the MIT License. |
| [`requirements.txt`](requirements.txt) | Python packages for `generator/` and the sample. |
| [`training/`](training/README.md) | The training code: rebuilding the pre-training data from the Hugging Face datasets, byte for byte (`restore_m18.py`, `restore_m17.py`), pre-training (`pretrain.py`), the RL of the paper (`rl.py`) and that of the previous generation (`rl_m17.py`). Its packages are in `training/requirements.txt`. |
| [`judge/`](judge/README.md) | The judge of that RL: Python code that applies the rules to the answers of KomoringHeights, a separate GPL v3 program that is **not** in this repository and has to be downloaded. The sample does not need it. |
| [`tests/`](tests) | Tests of `training/` and `judge/` (`python -m pytest tests`). |
| [`LICENSE`](LICENSE) | MIT. |
| [`CITATION.cff`](CITATION.cff) | How to cite (GitHub's "Cite this repository"). |
| [`AGENTS.md`](AGENTS.md), [`CLAUDE.md`](CLAUDE.md) | Setup and checks written for AI coding agents. |

## Usage

Run every command from the repository root unless it says otherwise.

### Setup

**Rust** (for the solver). Install it with [rustup](https://rustup.rs/). `solver/rust-toolchain.toml` asks for the `stable` channel (not a fixed version) with `rustfmt` and `clippy`, which is what a default rustup install has; `cargo` run inside `solver/` uses it.

- Windows: Rust's default toolchain there (`x86_64-pc-windows-msvc`) links with Microsoft's C++ build tools. Install the Visual Studio Build Tools with the "Desktop development with C++" workload (the rustup installer offers to install them when they are missing).
- Linux: a C linker (`cc`, e.g. from `build-essential` or `gcc`).
- macOS: the Xcode command line tools (`xcode-select --install`).

**Python** 3.12 and a virtual environment. The commands below call the venv's interpreter by its path, so no activation is needed: `.venv/bin/python` on Linux and macOS, `.venv\Scripts\python` on Windows.

```bash
python3 -m venv .venv                                   # Windows: py -3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt     # Windows: .venv\Scripts\python -m pip install -r requirements.txt
```

**PyTorch, CPU or GPU.** Everything here runs on the CPU (`--device cpu` is the default; the times below are CPU times), so the GPU build is optional. Which build `pip install -r requirements.txt` gives depends on the platform:

- Windows: PyPI's `torch` is the CPU build (its version ends in `+cpu`). For an NVIDIA GPU, install the CUDA build from PyTorch's own index first, then `requirements.txt` (pip keeps the installed `torch`):
  `.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128`
  The CUDA build is large: on one Windows PC (cu128) the wheel was 2,753 MB, the venv about 4.4 GB and pip's cache about 2.6 GB; add `--no-cache-dir` to keep no cache.
  Pick the `cu` number that your NVIDIA driver supports (`nvidia-smi` shows the highest CUDA version the driver supports; <https://pytorch.org/get-started/locally/> lists the builds). If the `+cpu` build is already installed, remove it first (`.venv\Scripts\python -m pip uninstall torch`); otherwise pip sees `torch` as installed and changes nothing.
- Linux (x86_64): PyPI's `torch` already includes CUDA, and its download is several GB. Without a GPU, install the CPU build first: `.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`.
- macOS (Apple silicon): the default `torch` works; use `--device mps` for the GPU.

Check which build you have (on Windows, `.venv\Scripts\python`):

```bash
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`True` means `--device cuda` will work; `False` with a version ending in `+cpu` is the CPU build.

**Weights.** The sample downloads the weights from Hugging Face on first use and keeps them in huggingface_hub's cache: `~/.cache/huggingface/hub` (Windows: `%USERPROFILE%\.cache\huggingface\hub`). Set `HF_HOME` to move the cache (it then lives in `$HF_HOME/hub`), or download the files yourself and pass `--weights-dir`. Without a Hugging Face token, huggingface_hub prints a warning about "unauthenticated requests" on each download; it is harmless, and no token or account is needed.

The first setup downloads from rustup, crates.io and PyPI (and download.pytorch.org for the CPU or CUDA build); after that, the only network access is the weight download from Hugging Face.

### Solver

```bash
cd solver
cargo build --release            # target/release/tsume-solver (Windows: tsume-solver.exe)
./target/release/tsume-solver --help
./target/release/tsume-solver solve-sfen "4k4/9/4P4/9/9/9/9/9/9 b G 1" --max-ply 3
cd ..                            # back to the repository root
```

On x86_64 the build targets x86-64-v3 (AVX2, BMI2; `solver/.cargo/config.toml`, read only when cargo runs inside `solver/`). On a CPU without them the solver stops with an illegal-instruction error; rebuild with `RUSTFLAGS="-C target-cpu=x86-64" cargo build --release` (PowerShell: `$env:RUSTFLAGS="-C target-cpu=x86-64"; cargo build --release`), which gives the same output, a little slower. See [solver/README.md](solver/README.md) for the stages and the rules they check.

**Threads and memory.** The stages `validate`, `solve` and `reduce` take `--threads N`; the default is every logical core. Each thread judges one record at a time with its own search tables, which grow with the nodes the search visits (up to `--node-budget`), so the solver's peak memory grows with the number of threads. If the machine runs short of memory, lower `--threads` (the sample passes its own `--threads` on to the solver). The verdicts and the output order do not depend on the number of threads.

### Generation sample

```bash
.venv/bin/python examples/generate_and_judge.py --ply 3 --count 8
# Windows: .venv\Scripts\python examples/generate_and_judge.py --ply 3 --count 8
```

[`examples/generate_and_judge.py`](examples/generate_and_judge.py) downloads `<model>/model.safetensors` and `<model>/config.json` from [tokoroten-jp/tsume-gen](https://huggingface.co/tokoroten-jp/tsume-gen) (anonymously; `--weights-dir` uses local files instead), samples `--count` diagrams conditioned on the target mate length `--ply` with the decode of §3.3 of the paper (24 rounds, random unmasking order, illegal squares redrawn, top-p 0.95, the defender king on files 1–5) at temperature 1.0, and judges every diagram with the solver: `validate`, `solve` (rules A–C, F, G) and `reduce` (rule D). It prints each diagram (SFEN) with its verdict (`sound`, `reducible`, `mate`, `rejected`, `invalid`, `unknown` or `undecodable`), its mate length and its main line on stdout, and two summary lines on stderr; `--json` prints one JSON object per diagram. `sound` means the diagram passed every rule; `mate` means it passed `solve` but rule D was not checked (`--skip-reduce`); `unknown` means the solver ran out of its node budget before deciding.

**Reasons.** A verdict other than `sound` comes with `reasons` (stdout: `reasons:`; `--json`: the `reasons` list). The common ones:

| Reason | Verdict | Meaning |
| --- | --- | --- |
| `no_forced_mate_within_bound` | `rejected` | No forced mate within `--max-ply`. |
| `defense_coverage_incomplete` | `rejected` | The search could not show a mate against every defence; it comes with `no_forced_mate_within_bound` and similar. |
| `first_move_not_unique` | `rejected` | More than one first move mates in the minimum number of moves, other than the non-limitations described under [Status](#status) (rule B, at the first move). It also comes with `no_forced_mate_within_bound`, when there is no mating first move at all. |
| `yozume_in_main_line` | `rejected` | An attacker move on the main line other than the final move, the first move included, has another check that forces mate at any length (余詰, rule B). |
| `koma_amari` | `rejected` | An attacker piece is left in hand at the end (駒余り, rule C). |
| `inert_attacker_piece`, `inert_defender_piece` | `rejected` | A piece on the board takes no part (rule G). |
| `rule_d_removable:<side><piece>@<square>` | `reducible` | A piece can be removed and the problem still works (rule D), e.g. `rule_d_removable:b+P@3g` (black's promoted pawn on 3g). Several are separated by commas. |
| `solver_budget_exhausted`, `incomplete_response_graph`, `minimum_length_not_proven` | `unknown` | The search ran out of `--node-budget` before it could decide. |
| `rule_b_budget_exhausted` | `unknown` | Rule B could not prove within its budget that some other check never mates. |
| `rule_g_budget_exhausted` | `unknown` | Rule G's check of a piece ran out of budget. |
| `rule_d_unverified` | `unknown` | The removal check ran out of budget: no removable piece was found, but that is not proven. |
| `material`, `nifu`, `dead_piece`, `defender_king`, `defender_already_checked` | `invalid` | Not a legal tsume position: more pieces of a type than a set has, two unpromoted pawns on a file, a piece that can never move, not exactly one defender king, the defender already in check. |
| `attacker_king_present` | `rejected` | The attacker has a king on the board (rule A). |

`matePly` is null for a diagram that breaks rule A, C or G (`attacker_king_present`, `koma_amari`, `inert_*`), even though `mainLine` shows the line the solver found.

Squares in the reasons are USI squares (file 1–9, rank `a`–`i`). In the solver's own records (the `reduce` stage's `reduction.removed`), a square is a number 0–80 instead: `rank * 9 + column`, with rank 0 = `a` and column 0 = file 9, so square `n` is file `9 - n % 9`, rank `"abcdefghi"[n // 9]` (60 is `3g`, 0 is `9a`, 80 is `1i`).

**`line` and the main line.** `line` is the model's own guess at the first moves (five for the paper's generator and M19, three for the M17 models; see [M18 weights](#m18-weights)), made together with the diagram; `mainLine` is the solver's designated main line. They often differ, even for a `sound` diagram. For example (run with `--model branch-rl-large --ply 5 --count 64 --seed 7 --json` on a CPU; row 39), the model proposed `G*4h 5h5i 3f5f`, whose third move has no piece to move, while the solver mates with `3i4i`, in 3 plies instead of the 5 asked for:

```
{"sfen": "9/9/9/3+R5/9/9/9/4k4/6G2 b Gr2b2g4s4n4l18p 1", "line": ["G*4h", "5h5i", "3f5f"], "verdict": "sound", "reasons": [], "matePly": 3, "mainLine": ["G*4h", "5h5i", "3i4i"], "normalizedSfen": "9/9/9/3+R5/9/9/9/4k4/6G2 b Gr2b2g4s4n4l18p 1", "index": 39, "model": "branch-rl-large", "targetPly": 5, "seed": 7, "batchSize": 256}
```

Each `--json` row ends with where it came from: `model` (the name in the weights' `config.json`), `targetPly` (`--ply`), `seed` (`--seed`) and `batchSize` (`--batch-size`; the diagrams depend on it, see [Generating many puzzles](#generating-many-puzzles)). With `--sfen` these four are `null`. `cond` and `subtract` follow when `--cond` or `--subtract` was given. They are in every `--json` row so that the output of several runs can be mixed and still traced, and so that shared diagrams keep their origin (see "Where the data comes from"). The plain text output has none of them.

- `--model`: the M18 weights (`m18*`, see [M18 weights](#m18-weights)), among them the paper's generator `m18-sft-large-k5-d2b-ema` (the default); the M19 weights `m19-sft-xl-ema` and `m19-sft-xl` ([M19 weights](#m19-weights)); or the previous generation, M17: `sft-small`, `sft-medium`, `sft-large`, `branch-rl-large` or `branch-rl-large-ema`, and the comparison runs on the model card, `rl-indep-large-s0`, `rl-indep-large-s1`, `rl-branchonly-large-s0` and `rl-branchonly-large-s1`, each also with `-ema`. For weights in another Hugging Face repository use `--repo-id` (and `--revision`); its folders must have one of these names. for files on disk, `--weights-dir DIR` (a directory with `config.json` and `model.safetensors`; nothing is downloaded).
- `--ply` (1, 3, 5, 7, 9 or 11; with an M18 or M19 model also 13 or 15; M19 also 17 and 0, see [M19 weights](#m19-weights)), `--count`, `--seed`, `--device` (`cpu`, `cuda`, `cuda:N` or `mps`); `--defenders` (`0`–`5` or `6+`) conditions on the number of the defender's pieces on the board, king not counted (default: unspecified). `--cond` and `--subtract` are explained under [The generator on its own](#the-generator-on-its-own).
- Decoding: `--rounds` (default 24), `--temperature` (default 1.0), `--top-p` (default 0.95; 1.0 turns it off) and `--no-redo-check` (turns off redrawing a round that broke a hard rule). `--plain` is short for `--top-p 1.0 --no-redo-check`. The defaults are the paper's decoding (§3.3), at temperature 1.0. With redo-check, a diagram never has more pieces of a type than a shogi set, two unpromoted pawns of one side on a file, or a piece that can never move (a check on the defender king can still slip through its last step); without it, such diagrams are reported as `invalid`.
- `--solver` (or the environment variable `TSUME_SOLVER_BIN`) names the solver binary; `--skip-reduce` skips rule D; `--threads` sets the solver's threads (default: all cores; see "Threads and memory").
- `--max-ply` is the solver's search bound. The default 13 (15 with `--ply 15`, 25 with `--ply 17`) is for speed. No setting of it reproduces the paper's evaluation numbers, which come from another judge (see [Status](#status)) on its own samples. With 13, a diagram whose only mate takes 15 plies is reported as not mating.
- `--sfen SFEN` (repeatable) judges the given positions instead of generating; no model is loaded.
- `--batch-size` (default 256): see [Generating many puzzles](#generating-many-puzzles).
- Generation is deterministic for a seed on one device type; different devices give different diagrams for the same seed.

On a CPU, `branch-rl-large` with `--ply 3 --count 8` takes under 1 s to load (once downloaded), 7–8 s to generate and 14–19 s to judge, with a peak memory of 0.6–1.3 GB including the solver (times measured on one Windows PC with solver 1.8.0, memory on Windows and macOS; this solver's stricter rule B judges more slowly, more so for long mates). The default model has the same size (85.9 million parameters). The first run downloads 344 MB of weights (cached, see "Weights" above). On a GPU (`--device cuda`, with a CUDA build of PyTorch) we have not measured the memory; expect 1–2 GB. `--model sft-small` (about 30 MB) also works and is faster.

### M18 weights

M18 (2026-12) is the generation the paper uses. It was pre-trained on 34.9 million diagrams, takes mate lengths up to 15 plies and four more conditions than M17. Its output was evaluated under rule B as described under [Status](#status). Not all of its training labels were: about 59 % of the diagrams that break a rule, and most sound problems of 1 ply, keep the verdict of an older solver under the earlier rule ([details](https://huggingface.co/datasets/tokoroten-jp/tsume-gen-m18-pretraining#who-judged-the-rows)). The paper's generator is `m18-sft-large-k5-d2b-ema`; its reinforcement learning (§4.3) gave `m18-rl-a1` to `m18-rl-a3` (setting A) and `m18-rl-b1` to `m18-rl-b3` (setting B). The generators of Table 2 are there too. The [model card](https://huggingface.co/tokoroten-jp/tsume-gen) lists the 48 M18 folders with their measured yields. It is the default here. The paper does not use the previous generation (M17: `branch-rl-large` and the others whose names do not start with `m18`).

```bash
# on a CPU
.venv/bin/python examples/quickstart_m18.py --model m18-sft-small-k3-d2a-ema   # 11 plies, the boards drawn as text
.venv/bin/python examples/quickstart_m18.py             # the same with m18-rl-b2 (344 MB, slower)
.venv/bin/python examples/conditions_m18.py             # other lengths, conditions and weights
# on a GPU
.venv/bin/python examples/generate_and_judge.py --model m18-rl-b2 --ply 9 --count 256 --device cuda
# Windows: .venv\Scripts\python examples/...
```

- Start with `m18-rl-b2` (after RL) or `m18-sft-large-k5-d2b-ema` (the paper's generator, pre-training only), 344 MB each; `m18-sft-small-k3-d2a-ema` (30 MB) is quick on a CPU.
- In the names, `k<k>` is the number of solution moves the model fills in together with the board, so `line` has up to `k` moves (five for `m18-rl-*`). `k0` models and `r<n>` models (extra slots without a target) give `"line": null`.
- Long sound problems are rare: on the model card `m18-rl-b2` gives about 32 minimal sound problems of exactly the requested length per 1,000 trials at 9 plies, 8.5 at 11, 3.3 at 13 and 1.3 at 15. Those verdicts come from the paper's judge (see [Status](#status)); the solver here may return `unknown` where its budget runs out.
- `--band sound` (what the sample asks for) also sets two of the new conditions for M18, `YK=none` (no alternative solution) and `DK=none` (no other defect), as in training.
- `m18-sft-small-k3-aux-d2a` and `m18n-sft-small-k3-aux-d2a` (not their `-ema` folders) can also guess the verdict of a diagram. The guesses are rough; the solver decides. From Python, with `generator/` on `sys.path`:

```python
import generate_min as gm
weights = gm.fetch_weights("m18-sft-small-k3-aux-d2a")
model, _ = gm.load_model(weights)
print(gm.judge_guess(model, weights, ["4k4/9/4P4/9/9/9/9/9/9 b G 1"]))   # SFENs
```

### M19 weights

M19 (2026-12) is one larger model made after the paper: 203.7 million parameters, pre-training only. **It is not in the paper.** The paper's generator is M18, and that stays the default here. The weights are `m19-sft-xl-ema` (start with this one) and `m19-sft-xl` (the raw weights), 815 MB each.

```bash
.venv/bin/python examples/quickstart_m19.py                                                       # generate only
.venv/bin/python examples/generate_and_judge.py --model m19-sft-xl-ema --ply 9 --count 8 --subtract yozume@1.5
.venv/bin/python examples/generate_and_judge.py --model m19-sft-xl-ema --ply 17 --count 8 --subtract yozume@1.5
.venv/bin/python examples/generate_and_judge.py --model m19-sft-xl-ema --ply 0 --count 8           # no check, no mate
# Windows: .venv\Scripts\python examples/...
```

- `--ply 17` means 17 plies **or longer**; the sample then searches up to 25 plies (`--max-ply` changes it), and "sound at the target length" counts every sound problem of 17 plies or more.
- `--ply 0` asks for a diagram without any check, and `--cond ST=nomate` for one without a mate, where `--ply 9` means at most five checks in a row (9 = 2 × 5 − 1). Their `line` is `null`. The sample's summary counts those in which the solver found no mate within `--max-ply`; that is not a proof that there is none.
- `--subtract yozume@W` steers away from alternative solutions: every round also runs the model on the request for a diagram that has one, and moves away from it. It is off by default and doubles the generation time; 1.5 is a good start. It works with the M18 weights too, not with M17.
- `DF` (`1`–`7`, 7 the hardest) asks for a difficulty among problems of the same length. `DK` is split into `KA`, `IN` and `NM`; `M` cannot be asked. The values are in `EXTRA_CONDITIONS_M19` in `generator/generate_min.py`.
- Measured yields, limits and the origin of the training data are on the [model card](https://huggingface.co/tokoroten-jp/tsume-gen). Its M19 yields were judged under a later version of the rules (0.21.0) than the solver here (0.19.0), and by another judge, so counts made with this sample will differ from them.

### Generating many puzzles

Use `--json` and redirect stdout to a file; each line is one diagram with its verdict:

```bash
.venv/bin/python examples/generate_and_judge.py --ply 5 --count 10000 --seed 7 --json > out.jsonl
# Windows: .venv\Scripts\python examples/generate_and_judge.py --ply 5 --count 10000 --seed 7 --json > out.jsonl
```

- The script works in batches of `--batch-size` diagrams (default 256): it generates a batch, judges it, writes its rows, flushes the output, and goes on with the next batch. The memory depends on the batch size, not on `--count`, and a run that stops early keeps every batch it finished. With more than one batch, stderr gets one progress line per batch.
- The diagrams depend on the weights, the conditions, `--seed`, `--batch-size` and the device type. Batch 0 uses `--seed` itself, and each later batch a seed derived from `--seed` and its number, so the rows of a stopped run are the first complete batches of the full run. With `--count` at most `--batch-size`, the output is the same as before batches existed; another `--batch-size` gives other diagrams once `--count` is larger than it.
- To run several jobs side by side, give each its own `--seed` and output file. Mind memory: each job runs its own solver, which uses every core unless `--threads` says otherwise.
- Time: judging takes more than 90 % of a run, and a GPU speeds up only the generation. Measured on one PC (Ryzen 9 5950X, RTX 3070, `branch-rl-large`, `--device cuda`, `--threads 8`, `--batch-size 256`): `--ply 5 --count 1024` took 56 s to generate and 628 s to judge; `--ply 7 --count 512`, 28 s and 215 s (solver 1.8.0; this solver's rule B takes longer, and returns `unknown` more often for long mates). More solver threads (`--threads`, mind the memory) shorten the judging; long target mates take longer.
- GPU memory grows with `--batch-size`. Measured with `branch-rl-large` on an RTX 3070 (8 GB), peak `torch.cuda.max_memory_allocated`: 1,397 MiB at 256 diagrams per batch and 4,573 MiB at 1,024. On an 8 GB card that also drives the display, a batch of about 1,800 would likely not fit (not tried). If the GPU runs out of memory, lower `--batch-size`.
- Keep the rows whose `verdict` is `sound` (the ones that passed every rule). Judging dominates the run time for long mates, because the solver proves non-mates exhaustively; `--skip-reduce` is faster but reports such diagrams as `mate`, not `sound`.

### The generator on its own

`generator/generate_min.py` generates without judging and prints one JSON object per diagram (`{"index", "sfen", "line"}`; the SFEN is the complete position, with every remaining piece in the defender's hand):

```bash
.venv/bin/python generator/generate_min.py --ply 5 --count 8 --seed 1
.venv/bin/python generator/generate_min.py --ply 7 --band sound --cond "T1=sac,H=1"
.venv/bin/python generator/generate_min.py --model m18-rl-b2 --ply 11 --cond "FIN=3"
.venv/bin/python generator/generate_min.py --model m19-sft-xl-ema --ply 9 --cond "DF=6" --subtract yozume@1.5
```

It takes the sample's `--model`, `--repo-id`, `--revision`, `--weights-dir`, `--ply`, `--defenders`, `--cond`, `--subtract`, `--count`, `--seed`, `--device` and decoding options, and `--band`:

- `--band` (default `sound`): the verdict class asked for: `sound` (no alternative mate on the main line), `yozume` (with such alternatives), `defect` (other rule defects) or `none` (unspecified).
- `--cond NAME=VALUE,...`: further conditions, listed in `EXTRA_CONDITIONS` in the file: `T1`–`T12` are techniques on the main line (for example `T1` = `none`, `sac` or `free_sac`; most others `no` / `yes`), `T13` the defender's board pieces (what `--defenders` sets), `A` the attacker's board pieces, `H` the attacker's pieces in hand, and `M` the route by which the training row was made. A name left out is unspecified. The M18 models take four more (`EXTRA_CONDITIONS_M18`): `YK` (alternative solution: `none`, `yes`), `DK` (defect: `none`, `komaAmari`, `inert`, `komaAmari+inert`, `nonMinimal`), `UFZ` (the line turns on avoiding a pawn-drop mate: `none`, `dakai`, `kaihi`) and `FIN` (pieces on the board at the end, king included: `3`, `4`, `5+`), and `M` also takes `repair`. M19's list is `EXTRA_CONDITIONS_M19` (see [M19 weights](#m19-weights)).
- `--subtract yozume@W`: M18 and M19 only; see [M19 weights](#m19-weights).

The output is not judged; pass the SFENs to the sample with `--sfen`, or to the solver stages.

## Example: a 15-move problem and how the solver solves it

This problem was made by one of the project's generators and passed the solver's judge. It was also published as a puzzle on <https://tsume.quest>. The attacker (black, ▲) moves first and holds a gold and a silver; the defender (white, △) holds every other piece.

```
後手の持駒：飛二 角 金二 桂四 香四 歩十七
  ９ ８ ７ ６ ５ ４ ３ ２ １
+---------------------------+
| ・ ・ ・ ・ ・v玉 ・v全 ・|一
| ・ ・ ・ ・v金 ・ 歩 ・ ・|二
| ・ ・ ・ ・ ・ ・ ・ ・ 銀|三
| ・ ・ ・ ・ ・ 銀 ・ ・ ・|四
| 角 ・ ・ ・ ・ ・ ・ ・ ・|五
| ・ ・ ・ ・ ・ ・ ・ ・ ・|六
| ・ ・ ・ ・ ・ ・ ・ ・ ・|七
| ・ ・ ・ ・ ・ ・ ・ ・ ・|八
| ・ ・ ・ ・ ・ ・ ・ ・ ・|九
+---------------------------+
先手の持駒：金 銀
```

SFEN: `5k1+s1/4g1P2/8S/5S3/B8/9/9/9/9 b GS 1` (the defender's hand may be left out; the solver gives the defender every remaining piece).

Solution (15 plies):

▲3一金 △同成銀 ▲同歩成 △同玉 ▲2二銀打 △4一玉 ▲3二銀打 △同玉 ▲3三銀成 △4一玉 ▲3一銀成 △同玉 ▲2二銀成 △4一玉 ▲3二成銀寄 まで15手

In USI: `G*3a 2a3a 3b3a+ 4a3a S*2b 3a4a S*3b 4a3b 4d3c+ 3b4a 2b3a+ 4a3a 1c2b+ 3a4a 2b3b`

### Judging it

```bash
.venv/bin/python examples/generate_and_judge.py --sfen "5k1+s1/4g1P2/8S/5S3/B8/9/9/9/9 b GS 1" --max-ply 15
# Windows: .venv\Scripts\python examples/generate_and_judge.py --sfen ...
```

```
 1 sound       mate in 15  5k1+s1/4g1P2/8S/5S3/B8/9/9/9/9 b GS 1
   main line: G*3a 2a3a 3b3a+ 4a3a S*2b 3a4a S*3b 4a3b 4d3c+ 3b4a 2b3a+ 4a3a 1c2b+ 3a4a 2b3b
```

`--sfen` (repeatable) judges the given positions instead of generating, so no model is downloaded. The sample's default `--max-ply` of 13 would report this problem as not mating within the bound. On one PC (Ryzen 9 5950X) the whole judge took about 7 s. It runs three solver stages, which read and write one JSON record per line:

1. **`validate`** checks that the position is a strict tsume position (for example, no attacker king) and fills in the defender's hand.
2. **`solve --max-ply 15`** first proves the forced mate with a df-pn search (the proof tree has 463 nodes). It then checks the rules that make a problem valid: the mate length is exact, no alternative mate of any length on the main line (余詰; every other check is shown never to mate), no attacker piece left in hand at the end (駒余り), every piece takes part, and futile interpositions (無駄合) are not counted. It writes the designated main line shown above. About 1.1 million nodes, 2 s.
3. **`reduce --max-ply 15`** tries removing each piece and re-solving, and finds that none can go (`reduction.minimality: verified`). About 4.5 s.

Plain `tsume-solver solve-sfen "<SFEN>" --max-ply 15` does an exhaustive search of every line and is meant for short problems. On this problem it stops at its default budget of 100,000 nodes (`--node-budget`) with `"outcome":"UNKNOWN"`. For long problems, use the stages, as the sample does.

## Where the data comes from

The training examples were drawn from the database of diagrams that we publish as the dataset tokoroten-jp/generated-tsume-shogi (<https://huggingface.co/datasets/tokoroten-jp/generated-tsume-shogi>). The paper's generators (M18) were pre-trained on a selection of about 35.55 million examples from it, published as tokoroten-jp/tsume-gen-m18-pretraining (<https://huggingface.co/datasets/tokoroten-jp/tsume-gen-m18-pretraining>); `training/restore_m18.py` rebuilds the trainer's input files from it. The database contains diagrams derived from two third-party sources:

- **YaneuraOu practical mate positions** (やねうら王 実戦詰み局面集, 2020): positions from self-play games of the shogi engine YaneuraOu in which a forced mate of 3 to 11 plies was found. Its page, <https://yaneuraou.yaneu.com/2020/12/25/christmas-present/>, states 「著作権は主張しませんのでご自由にお使いください。」 ("We do not assert copyright; please feel free to use it"). We removed the attacker's king and unneeded pieces from these positions (distillation), and extended some of the results backwards to longer mates.
- **floodgate** (<https://wdoor.c.u-tokyo.ac.jp/shogi/>): game records of the online computer-shogi server. We distilled diagrams from positions near the end of the games. floodgate states no copyright terms for its game records, so please use the diagrams derived from them with care.

The other training diagrams were found by random placement, extended backwards from minimal sound problems, generated by earlier generators, or made from diagrams with yozume by adding defender pieces (§3.3 of the paper). All of them were judged by a solver. The dataset records the origin of every row. Diagrams that the generator produces inherit these origins through its training data. The model card names the M18 variants that used further data.

The M17 weights were pre-trained on an earlier and smaller selection of the same database, as it stood on 2026-11-03: a later state than the dataset's v4 (2026-11-01), which holds about 82 % of the rows. It is published as tokoroten-jp/tsume-gen-m17-pretraining (<https://huggingface.co/datasets/tokoroten-jp/tsume-gen-m17-pretraining>), and `training/restore_m17.py` rebuilds the trainer's input files from it byte for byte. The same two third-party sources apply.

M19 was pre-trained on a later selection, which is not published. It includes diagrams derived from both third-party sources above.

## License

- Code: MIT ([LICENSE](LICENSE)), except `paper/`.
- `paper/`: the paper and its figures; the copyright is retained by IPSJ (see [paper/README.md](paper/README.md)).
- Generator weights and dataset: CC BY 4.0 (see their Hugging Face pages).
- CC BY 4.0 is our license for the weights and the dataset we made. It is not a license of the upstream sources: the YaneuraOu collection is used under the author's statement quoted above, and floodgate states no copyright terms (see above).

## Citation

If you use this repository, the weights or the dataset, please cite the paper:

```bibtex
@inproceedings{nakayama2027tsume,
  author    = {Shinta Nakayama},
  title     = {盤面と正解手順を同時に生成する詰将棋の自動作問：{MaskGIT} と厳密ソルバによる強化学習},
  booktitle = {Proceedings of the 68th Programming Symposium (IPSJ)},
  year      = {2027}
}
```

If you use only the dataset, you may instead cite it as in the CITATION.cff on the dataset page.

## Status

As of 2026-12-30.

**The default model changed on 2026-12-25** from `branch-rl-large` (M17) to the paper's generator, `m18-sft-large-k5-d2b-ema`. `--model branch-rl-large` gives the earlier behaviour.

**The paper's judge is not the solver here.** The paper's verdicts (§3.2) come from a judge built on a modified [KomoringHeights](https://github.com/tokoroten/KomoringHeights), with up to 20 million nodes per question in the evaluation, and it reads alternative mates up to 45 plies from the initial position. The solver in `solver/` is our own search and judges by the same rules (Table 1). Its budgets differ, so it may leave a diagram `unknown` that the paper's judge decides, and the other way round.

**Rule B counts longer alternative mates.** The solver here (pipeline 0.19.0) counts another check on the main line as an alternative solution (yozume) when it forces mate at any length, except at the final move. Three kinds of alternative are not yozume (non-limitation): a promoting and a non-promoting move whose lines rejoin; drops of the same piece at different distances on one line toward the king whose lines rejoin the main line; and, in a mate in one, mating moves that all use the same piece. To clear a check the solver must show by search that it never mates; when the search does not finish within the budget the diagram is `unknown` (`rule_b_budget_exhausted`), never `sound`. The paper uses this rule too. The dataset's v5 and the numbers of the M17 weights on the model card use the earlier rule of solver 1.8.0 (pipeline 0.17.0), which counted an alternative only when it mated within the plies left on the main line. In the dataset's v6, the sound problems of 3 plies or more were judged again (all but 31) under this rule.

Planned:

- Training code: the judge heads of the `-aux` weights.
- Mass-production pipeline: generation, solver judging, board reduction, and repair of yozume by adding a defender piece.
- The full version of the paper (arXiv), and the page numbers of the proceedings in [`paper/README.md`](paper/README.md).
