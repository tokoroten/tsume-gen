# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT  (the weights are CC BY 4.0)
"""Quick start for the M19 generator of tokoroten-jp/tsume-gen / M19 の生成器の使い方.

    pip install -r requirements.txt
    python examples/quickstart_m19.py              # download the weights (815 MB) / 重みを HF から取る
    python examples/quickstart_m19.py --local DIR  # DIR: a downloaded copy of the model repository / 手元の写し

The diagrams are candidates; only the solver can tell whether they mate and are sound.
図は候補です。詰むか、完全作かは、ソルバ（https://github.com/tokoroten/tsume-gen）で確かめてください。
"""
import argparse
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--model", default="m19-sft-xl-ema", help="m19-sft-xl-ema or m19-sft-xl")
p.add_argument("--device", default="cpu", help="cpu, cuda or mps")
p.add_argument("--local", default=None, help="a local copy of the repository")
args = p.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "generator"))
import generate_min as gm  # noqa: E402

weights = Path(args.local) / args.model if args.local else gm.fetch_weights(args.model)
model, _ = gm.load_model(weights, args.device)


def run(title, condition, **options):
    print("\n#", title)
    for d in gm.generate(model, condition, count=2, seed=1, device=args.device, **options):
        print(d["sfen"], d["line"])


# A sound problem of 9 plies / 9 手詰の完全作を頼む
run("9 plies / 9 手詰", gm.make_condition(model, ply=9))

# 17 means "17 or longer"; subtracting the request for an alternative solution doubles the time.
# 17 は「17 手以上」。余詰のある図の頼みを引く（計算は 2 倍）
run("17 plies or longer, away from alternative solutions / 17 手以上、余詰引き",
    gm.make_condition(model, ply=17), subtract="yozume@1.5")

# Harder for its length, 3 defender pieces besides the king / 手数のわりに難しめ、玉以外の玉方の駒 3 枚
run("9 plies, DF=6, 3 defender pieces / 9 手詰、難しさ 6、玉方 3 枚",
    gm.make_condition(model, ply=9, defenders=3, extra={"DF": "6"}))

# A diagram without a mate (it has no first moves) / 詰まない図（手順は付かない）
run("no mate / 不詰", gm.make_condition(model, ply=9, extra={"ST": "nomate"}))
