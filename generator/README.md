# generator

[`generate_min.py`](generate_min.py) is the generator's inference code in one
file (PyTorch): the MaskGIT model, weight loading, the condition inputs, the
unmasking decode and the output as SFEN plus the first moves of the main line
the model proposes.  It reads the paper's weights (M18), those of the previous
generation (M17) and a later, larger model that is not in the paper (M19).  It needs `torch`, `numpy`, `safetensors` and, for downloading weights, `huggingface_hub` ([`../requirements.txt`](../requirements.txt)).

```bash
python generator/generate_min.py --help
python generator/generate_min.py --ply 5 --count 8 --seed 1                      # the paper's generator
python generator/generate_min.py --model m18-rl-b2 --ply 11 --count 8 --seed 1                 # after its RL
python generator/generate_min.py --model m19-sft-xl-ema --ply 17 --count 8 --seed 1 --subtract yozume@1.5   # M19: 17 plies or longer
```

- The weights are not here; they are downloaded from
  <https://huggingface.co/tokoroten-jp/tsume-gen> (or read from `--weights-dir`).
- The output is not judged.  Judge it with the solver, for example through
  [`../examples/generate_and_judge.py`](../examples/generate_and_judge.py) with `--sfen`.
- The options (`--band`, `--cond`, `--subtract`, `--defenders`, the decoding) are explained in
  the repository's [README](../README.md#the-generator-on-its-own); the token
  layout is in the docstring at the top of the file.
- The training code is in [`../training/`](../training/README.md).
