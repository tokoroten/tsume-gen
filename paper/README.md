# Paper

The paper that this repository accompanies, for the 68th Programming Symposium of the Information Processing Society of Japan (IPSJ), with its figures. This is the version of 2026-12-25, which replaces the earlier one.

- 中山 心太「盤面と正解手順を同時に生成する詰将棋の自動作問：MaskGIT と厳密ソルバによる強化学習」第68回プログラミング・シンポジウム（2027年1月8〜10日）予稿、2026-12-25 に差し替えた版。
- Shinta Nakayama, "Automatic Tsume-Shogi Composition by Jointly Generating the Board and the Solution: Reinforcement Learning with MaskGIT and an Exact Solver," 68th Programming Symposium (IPSJ), January 8–10, 2027, version of 2026-12-25.

The page numbers of the proceedings will be added here once they are published.

| Path | What it is |
| --- | --- |
| `prosym-core-v2.pdf` | The paper (Japanese), the version of 2026-12-25 |
| `figures/rule-violations.*` | Figure 1: an example of a diagram that breaks the rules (`.jsonl`: its SFEN) |
| `figures/overview-core-v2.*` | Figure 2: overview of the generation and the training |
| `figures/m18-train-curves.*` | Figure 3: validation loss during pre-training |
| `figures/m18-loss-yield.*` | Figure 4: validation loss and the minimal sound problems at 9 plies |
| `figures/m18-outcomes.*` | Figure 5: the verdicts and the mate lengths of the paper's generator |
| `figures/m18-rl-paper-rounds.pdf` | Figure 6: the minimal sound problems in each round of the reinforcement learning |
| `figures/m18-t13.*` | Figure 7: the effect of asking for the number of the defender's pieces |
| `figures/m18-examples-long.*` | The figure of the appendix: four problems of 27 and 29 plies, as generated (`.jsonl`: their SFENs) |

`paper/` is not covered by the MIT License of this repository: the copyright of the paper, its figures and the tables behind them is retained by the Information Processing Society of Japan.

## ここに掲載した著作物の利用に関する注意

本著作物の著作権は情報処理学会に帰属します。本著作物は著作権者である情報処理学会の許可のもとに掲載するものです。ご利用に当たっては「著作権法」ならびに「情報処理学会倫理綱領」に従うことをお願いいたします。

## Notice for the use of this material

The copyright of this material is retained by the Information Processing Society of Japan (IPSJ). This material is published on this web site with the agreement of the author (s) and the IPSJ. Please be complied with Copyright Law of Japan and the Code of Ethics of the IPSJ if any users wish to reproduce, make derivative work, distribute or make available to the public any part or whole thereof.

All Rights Reserved, Copyright (C) Information Processing Society of Japan.
