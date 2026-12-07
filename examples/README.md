# examples

[`generate_and_judge.py`](generate_and_judge.py) is the end-to-end sample: it
downloads weights from Hugging Face, generates diagrams with
[`../generator/generate_min.py`](../generator/generate_min.py) and judges every
diagram with the solver (`validate`, `solve`, `reduce`).

```bash
cd solver && cargo build --release && cd ..        # once
python examples/generate_and_judge.py --ply 3 --count 8 --seed 1
python examples/generate_and_judge.py --sfen "5k1+s1/4g1P2/8S/5S3/B8/9/9/9/9 b GS 1" --max-ply 15
```

- Setup (Rust, Python, PyTorch CPU or GPU): the repository's [README](../README.md#setup).
- Options, verdicts and reasons: the README, "Generation sample".
- To call the solver stages from your own code, reuse `imported_record`,
  `run_stage` and `judge` in this file rather than writing the record format by hand.
