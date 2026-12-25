# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT  (the weights are CC BY 4.0)
"""Changing the conditions and the weights (M18) / 条件と重みを変える見本.

    python examples/conditions_m18.py              # download from Hugging Face / HF から取る
    python examples/conditions_m18.py --local DIR  # DIR: a downloaded copy of the model repository / 手元の写し

The diagrams are candidates; only the solver can tell whether they mate and are sound.
図は候補です。詰むか、完全作かは、ソルバ（generate_and_judge.py --sfen）で確かめてください。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "generator"))
import generate_min as gm  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--local", default=None, help="a local copy of the repository")
local = p.parse_args().local


def load(name):
    return gm.load_model(Path(local) / name if local else gm.fetch_weights(name), "cpu")[0]


def run(title, model, condition, **options):
    print("\n#", title)
    for d in gm.generate(model, condition, count=2, seed=1, **options):
        print(d["sfen"], d["line"])


model = load("m18-sft-small-k3-d2a-ema")    # 30 MB, fast on a CPU / 小さく、CPU でも速い

# The mate length / 手数
for ply in (5, 9, 15):
    run("%d plies / %d 手詰" % (ply, ply), model, gm.make_condition(model, ply=ply))

# Other conditions (EXTRA_CONDITIONS_M18 lists them) / ほかの条件
run("9 plies, 3 pieces left at the end / 9 手、清涼詰", model,
    gm.make_condition(model, ply=9, extra={"FIN": "3"}))

# The RL weights: only the name changes / 強化学習の重みは、名前を変えるだけ
model = load("m18-rl-b2")
run("9 plies with m18-rl-b2", model, gm.make_condition(model, ply=9))
