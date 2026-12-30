# examples

[`generate_and_judge.py`](generate_and_judge.py) is the end-to-end sample: it
downloads weights from Hugging Face, generates diagrams with
[`../generator/generate_min.py`](../generator/generate_min.py) and judges every
diagram with the solver (`validate`, `solve`, `reduce`).

```bash
cd solver && cargo build --release && cd ..        # once
python examples/generate_and_judge.py --ply 3 --count 8 --seed 1
python examples/generate_and_judge.py --model m19-sft-xl-ema --ply 9 --count 8 --subtract yozume@1.5
python examples/generate_and_judge.py --sfen "5k1+s1/4g1P2/8S/5S3/B8/9/9/9/9 b GS 1" --max-ply 15
```

Two short samples show the paper's weights (M18) from Python; they only generate and need no solver:

- [`quickstart_m18.py`](quickstart_m18.py): download, set the conditions, generate, draw the boards as text.
- [`conditions_m18.py`](conditions_m18.py): change the mate length, the other conditions and the weights.

```bash
python examples/quickstart_m18.py
python examples/conditions_m18.py --local DIR     # DIR: a downloaded copy of tokoroten-jp/tsume-gen
```

[`quickstart_m19.py`](quickstart_m19.py) does the same for M19, a later and larger model that is **not in the paper**: 17 plies
or longer, a difficulty, a diagram without a mate, and steering away from alternative solutions. It downloads 815 MB.

```bash
python examples/quickstart_m19.py
```

- Setup (Rust, Python, PyTorch CPU or GPU): the repository's [README](../README.md#setup).
- Options, verdicts and reasons: the README, "Generation sample".
- To call the solver stages from your own code, reuse `imported_record`,
  `run_stage` and `judge` in this file rather than writing the record format by hand.
