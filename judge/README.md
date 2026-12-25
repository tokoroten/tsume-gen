# judge

Judges tsume-shogi diagrams with [KomoringHeights](https://github.com/tokoroten/KomoringHeights) (KH) as the search
engine. It is the judge of the paper's reinforcement learning (§3.5; `training/rl.py`) and also runs on its own. KH answers
questions such as "which checks mate here, within how many plies"; the Python code here applies the rules of the
composition to the answers.

**KomoringHeights is a separate program under the GNU GPL v3. It is not part of this repository**, and nothing of
its source is in this folder; the two talk through standard input and output. Download the build the published
runs' version was released as from <https://github.com/tokoroten/KomoringHeights/releases/tag/tsume-f12d84ba>
(source: commit `f12d84ba576675a3afb9bbb862d3bda177e42273`):

| File | SHA-256 |
| --- | --- |
| `kh-tsume-f12d84ba-linux-x64-avx2` | `b809dbdc1a2bc6227d735b5206689fc7b1cd3e56c431a7b446e08e7a4623eddc` |
| `kh-tsume-f12d84ba-windows-x64-avx2.exe` | `855f99bef3384a30bd6b17d56941255f3bb4a4df5a587e01c3017873308591bc` |

Both need a CPU with AVX2 and BMI2. The executable is named with `--kh` or the environment variable `TSUME_KH`; its
SHA-256 is checked, and `--allow-other-kh` accepts another build.

```bash
echo '{"sfen": "9/9/9/3+R5/9/9/9/4k4/6G2 b Gr2b2g4s4n4l18p 1", "matePly": 3}' | python judge/run_judge.py --kh KH_EXECUTABLE
```

It needs Python 3.10 or later and no packages. An input line names the diagram, the mate length asked for (`matePly`) and
optionally `id`, `accept` (the lengths to judge in full; a diagram that mates in another length is not judged
further) and `canonicalHash` (it only sets the order in which rule D tries the removals). The record:

| Key | Meaning |
| --- | --- |
| `status` | `sound`; `yozume` (an alternative mate, rule B); `defect` (a piece left in hand, rule C, or a piece without a part, rule G); `nomate` (no mate, or a mate of a length that was not accepted: see `len`); `unknown` (a node budget ran out); `invalid`; `error` |
| `reasons` | the reasons, named as the solver's (see the repository's README) |
| `len`, `mainLine` | the proven mate length and the main line |
| `minimality` | for a sound diagram, rule D: `minimal`, `reducible` (with the pieces `removed` and the diagram left) or `unknown` |
| `ruleB`, `ruleC`, `ruleG`, `uchifuzume` | what each rule found; `uchifuzume`: the shortest route a pawn-drop mate forbids |
| `solution` | the solution graph of a sound diagram |
| `unknowns`, `findings`, `stats` | the questions left open, disagreements between answers, the nodes searched |

A budget that runs out is never read as an answer. Budgets are node counts and each KH process uses one thread, so
the same diagram gives the same record.

| File | What it is |
| --- | --- |
| [`run_judge.py`](run_judge.py) | The command: JSON lines in and out, several KH processes. |
| [`judge.py`](judge.py) | One diagram: main line, rules B and C, the pawn-drop mate route, the solution graph, the record. |
| [`rule_g.py`](rule_g.py), [`rule_cap.py`](rule_cap.py) | Rule G; the length rule B and rule G search for alternative mates. |
| [`reducer.py`](reducer.py) | Rule D. |
| [`solution_facts.py`](solution_facts.py) | Rule B read from the solution graph, a cross-check. |
| [`engine.py`](engine.py), [`sfen.py`](sfen.py) | The KH process; positions. |

The solver in [`solver/`](../solver/README.md) judges by the same rules with a search of its own; budgets differ, so a
diagram one of them decides may be `unknown` to the other.
