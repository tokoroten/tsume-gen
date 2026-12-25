# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT  (the weights are CC BY 4.0)
"""Quick start for the M18 generators of tokoroten-jp/tsume-gen / M18 の生成器の使い方.

    pip install -r requirements.txt
    python examples/quickstart_m18.py              # download from Hugging Face / HF から取る
    python examples/quickstart_m18.py --local DIR  # DIR: a downloaded copy of the model repository / 手元の写し
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "generator"))
import generate_min as gm  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="m18-rl-b2", help="a folder name of the model repository")
p.add_argument("--local", default=None, help="a local copy of the repository")
args = p.parse_args()

# 1. Get the weights / 重みを取る
weights = Path(args.local) / args.model if args.local else gm.fetch_weights(args.model)

# 2. Load the model (use "cuda" if you have a GPU) / モデルを読み込む（GPU なら "cuda"）
model, meta = gm.load_model(weights, "cpu")

PIECES = dict(P="歩", L="香", N="桂", S="銀", G="金", B="角", R="飛", K="玉",
              **{"+P": "と", "+L": "杏", "+N": "圭", "+S": "全", "+B": "馬", "+R": "龍"})


def show(sfen):
    """Print the board: a leading v marks the defender's pieces / 盤を文字で表示（v は玉方の駒）."""
    board, _, hand, _ = sfen.split(" ")
    print("  ９ ８ ７ ６ ５ ４ ３ ２ １")
    for rank, row in zip("一二三四五六七八九", board.split("/")):
        cells, plus = [], ""
        for c in row:
            if c.isdigit():
                cells += [" ・"] * int(c)
            elif c == "+":
                plus = "+"
            else:
                cells.append(("v" if c.islower() else " ") + PIECES[plus + c.upper()])
                plus = ""
        print("|" + "".join(cells) + "|" + rank)
    cut = next((i for i, c in enumerate(hand) if c.islower()), len(hand))
    while cut and hand[cut - 1].isdigit():
        cut -= 1
    print("Attacker's hand / 攻方の持駒:", hand[:cut].strip("-") or "none / なし")
    print("Defender's hand / 玉方の持駒:", hand[cut:] or "none / なし", "(all remaining pieces / 残り全部)")


# 3. Ask for 11 plies, no alternative solution, and 2, then 3 defender pieces besides the king.
#    band="sound" asks for a perfect work (it also sets YK=none, DK=none).
#    11 手詰・余詰なし（band="sound"）・玉以外の玉方の駒 2 枚と 3 枚を頼む。
#    「2 枚以上」という値は無いので、枚数（0〜5、6+）ごとに頼む。
for defenders in ("2", "3"):
    condition = gm.make_condition(model, ply=11, band="sound", defenders=defenders)
    for d in gm.generate(model, condition, count=2, seed=1):
        print("\nSFEN:", d["sfen"])
        show(d["sfen"])
        print("First moves the model proposes / モデルが考えた初めの数手:", d["line"])

# 4. These are candidates: many have no mate, another length, or an alternative solution.
#    Check them with the solver / 図は候補で、詰むとも完全作とも限らない。ソルバで確かめる:
#    python examples/generate_and_judge.py --sfen "<SFEN>" --max-ply 15
