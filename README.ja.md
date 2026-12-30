# tsume-gen: 盤面と正解手順を同時に生成する詰将棋の自動作問

[English](README.md) · AI エージェント向けの手順: [AGENTS.md](AGENTS.md)（英語）

深層学習による詰将棋の生成器と、それを判定する厳密な詰将棋ソルバのコードです。論文「盤面と正解手順を同時に生成する詰将棋の自動作問：MaskGIT と厳密ソルバによる強化学習」（第 68 回プログラミング・シンポジウム）の §6「公開」にあたります。

- 生成器は MaskGIT をもとにした双方向の Transformer で、盤面・攻方の持駒・正解手順の最初の数手（論文の生成器は 5 手）を、マスクした状態から同時に埋めて詰将棋の図を作ります。
- ソルバは Rust で書いた df-pn の詰将棋ソルバです。生成した図が、余詰・駒余り・関与しない駒がなく、正解手順を保ったまま外せる駒もない詰将棋（論文でいう極小完全作）かどうかを判定します。
- 人間が創作した詰将棋作品は、学習にも生成にも使っていません。

## まず動かす

```bash
git clone https://github.com/tokoroten/tsume-gen && cd tsume-gen
python -m pip install -r requirements.txt
python examples/quickstart_m18.py --model m18-sft-small-k3-d2a-ema
```

小さな重み（30 MB）をダウンロードし、生成した 4 図を盤の文字で表示します。CPU で動き、Rust は要りません。図を判定するには、ソルバをビルドします（「[準備](#準備)」。仮想環境の作り方もそこにあります）。

## 論文 §6 との対応

| 論文 §6 | 置き場 | 状態 |
| --- | --- | --- |
| データセット（v6、約 7,896 万図、うち極小完全作は約 1,375 万図、CC BY 4.0） | <https://huggingface.co/datasets/tokoroten-jp/generated-tsume-shogi> | 公開済み |
| 事前学習のデータ（約 3,555 万件、うち学習用は約 3,492 万件、CC BY 4.0） | <https://huggingface.co/datasets/tokoroten-jp/tsume-gen-m18-pretraining> | 公開済み |
| 重み: 論文の生成器（`m18-sft-large-k5-d2b-ema`。大、手順スロット 5 手分、150,000 ステップ）と、§4.3 の強化学習の後の 6 本（`m18-rl-a1`〜`m18-rl-a3`、`m18-rl-b1`〜`m18-rl-b3`）。CC BY 4.0 | <https://huggingface.co/tokoroten-jp/tsume-gen> | 公開済み |
| 推論のコードと Python のサンプル | このリポジトリの `generator/` と `examples/` | 公開済み |
| ソルバ | このリポジトリの `solver/` | 公開済み |
| 論文の判定器に用いた KomoringHeights の改造版（GPL-3.0） | <https://github.com/tokoroten/KomoringHeights> | 公開済み（別のプログラムで、このリポジトリには入っていません） |
| 論文の生成器の学習のコード（事前学習と、§4.3 の強化学習） | このリポジトリの [`training/`](training/README.md) と [`judge/`](judge/README.md) | 公開済み |
| 量産の仕組み（生成・判定・縮約・駒足しの流れ） | このリポジトリ | 未公開（[現状](#現状)） |
| 論文そのもの（PDF と図） | このリポジトリの [`paper/`](paper/README.md) | 公開済み |
| ブラウザでの作問 | <https://tsume.quest/generate> | 公開済み（このリポジトリの対象外） |
| 論文では使っていないもの: 前の世代の重み M17（11 手詰まで）と、その学習データ | <https://huggingface.co/tokoroten-jp/tsume-gen>、<https://huggingface.co/datasets/tokoroten-jp/tsume-gen-m17-pretraining> | 公開済み |
| 論文では使っていないもの: 後に作った大きい生成器 M19（17 手以上も頼めるもの。「[M19 の重み](#m19-の重み)」） | <https://huggingface.co/tokoroten-jp/tsume-gen> | 重みは公開済み、学習データは非公開 |

## 中身

| 置き場 | 中身 |
| --- | --- |
| [`solver/`](solver/README.md) | Rust の詰将棋ソルバ（crate `tsume-solver`）。厳密な詰み探索、作品の規約、図を判定する JSON Lines の段 `validate`・`solve`・`reduce`。データセットの図を作ったサブコマンド（`distill`・`extend`・`mine`）もソルバの一部として入っています。 |
| [`generator/`](generator/README.md) | `generate_min.py`: 生成器の推論のコード（PyTorch）を 1 つのファイルにしたもの。モデル、重みの読み込み、条件の入力、マスクを外していく復号、SFEN と主線の最初の数手の出力。論文の重み（M18）、前の世代の重み（M17）、論文の後に作った M19 の重みを読めます。単独でも動きます（`python generator/generate_min.py --help`）。|
| [`examples/`](examples/README.md) | `generate_and_judge.py`: サンプル。Hugging Face から重みを取得し、図を生成し、ソルバで判定します。`quickstart_m18.py`・`conditions_m18.py`: 論文の重み（M18）の短い見本（ソルバは使いません）。`quickstart_m19.py`: M19 の同じような見本。 |
| [`paper/`](paper/README.md) | 論文（PDF）と図。著作権は情報処理学会にあり、MIT ライセンスの対象外です。 |
| [`requirements.txt`](requirements.txt) | `generator/` とサンプルが使う Python のパッケージ。 |
| [`training/`](training/README.md) | 学習のコード。Hugging Face のデータセットから、事前学習に読ませたファイルをバイト単位で同じに作り直すもの（`restore_m18.py`、`restore_m17.py`）、事前学習（`pretrain.py`）、論文の強化学習（`rl.py`）、前の世代の強化学習（`rl_m17.py`）。パッケージは `training/requirements.txt`。 |
| [`judge/`](judge/README.md) | その強化学習で使った判定。KomoringHeights の答えに規約を当てはめる Python のコードです。KomoringHeights は GPL v3 の別のプログラムで、このリポジトリには**入っていません**（別にダウンロードします）。サンプルを動かすだけなら要りません。 |
| [`tests/`](tests) | `training/` と `judge/` のテスト（`python -m pytest tests`）。 |
| [`LICENSE`](LICENSE) | MIT。 |
| [`CITATION.cff`](CITATION.cff) | 引用の書き方（GitHub の「Cite this repository」）。 |
| [`AGENTS.md`](AGENTS.md)・[`CLAUDE.md`](CLAUDE.md) | AI のコーディングエージェント向けの準備と確かめの手順（英語）。 |

## 使い方

特に書いていなければ、コマンドはリポジトリのルートで実行します。

### 準備

**Rust**（ソルバ用）。[rustup](https://rustup.rs/) で入れます。`solver/rust-toolchain.toml` は `stable` のチャンネル（決まった版ではありません）と `rustfmt`・`clippy` を指定していて、rustup の既定の入れ方でそろいます。`solver/` の中で `cargo` を動かすと、それが使われます。

- Windows: 既定のツールチェーン（`x86_64-pc-windows-msvc`）は Microsoft の C++ ビルドツールでリンクします。Visual Studio Build Tools を「C++ によるデスクトップ開発」のワークロード付きで入れてください（無いときは rustup のインストーラが入れるかどうかを尋ねます）。
- Linux: C のリンカ（`cc`。`build-essential` や `gcc` など）。
- macOS: Xcode のコマンドラインツール（`xcode-select --install`）。

**Python** 3.12 と仮想環境。以下のコマンドは仮想環境の Python をパスで呼ぶので、activate は要りません。Linux と macOS は `.venv/bin/python`、Windows は `.venv\Scripts\python` です。

```bash
python3 -m venv .venv                                   # Windows: py -3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt     # Windows: .venv\Scripts\python -m pip install -r requirements.txt
```

**PyTorch（CPU 版か GPU 版か）。** ここにあるものはすべて CPU で動きます（既定は `--device cpu`。下の時間も CPU のものです）。GPU 版は無くてもかまいません。`pip install -r requirements.txt` で入る版は OS によって違います。

- Windows: PyPI の `torch` は CPU 版です（版の末尾が `+cpu`）。NVIDIA の GPU を使うときは、先に PyTorch の配布元から CUDA 版を入れ、そのあと `requirements.txt` を入れます（入っている `torch` はそのまま使われます）:
  `.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128`
  CUDA 版は大きいです: Windows の PC 1 台（cu128）で、wheel が 2,753 MB、venv が約 4.4 GB、pip のキャッシュが約 2.6 GB でした。キャッシュを残さないなら `--no-cache-dir` を付けます。
  `cu` の番号は NVIDIA のドライバが対応するものを選びます（ドライバが対応する CUDA の最大の版は `nvidia-smi` に出ます。版の一覧は <https://pytorch.org/get-started/locally/>）。`+cpu` 版がもう入っているときは、先に外してください（`.venv\Scripts\python -m pip uninstall torch`）。外さないと pip は `torch` が入っているとみなし、何も変えません。
- Linux（x86_64）: PyPI の `torch` は CUDA 込みで、ダウンロードが数 GB あります。GPU が無ければ、先に CPU 版を入れます: `.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`。
- macOS（Apple silicon）: 既定の `torch` で動きます。GPU は `--device mps` で使います。

どの版が入ったかを確かめます（Windows は `.venv\Scripts\python`）:

```bash
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`True` なら `--device cuda` が使えます。`False` で版の末尾が `+cpu` なら CPU 版です。

**重み。** サンプルは初めて使うときに Hugging Face から重みをダウンロードし、huggingface_hub のキャッシュに置きます: `~/.cache/huggingface/hub`（Windows は `%USERPROFILE%\.cache\huggingface\hub`）。環境変数 `HF_HOME` でキャッシュの場所を変えられます（`$HF_HOME/hub` になります）。自分でファイルを取ってきて `--weights-dir` で渡すこともできます。Hugging Face のトークンが無いと、huggingface_hub はダウンロードのたびに "unauthenticated requests" の警告を出します。無害で、トークンもアカウントも要りません。

最初の準備では rustup・crates.io・PyPI（CPU 版や CUDA 版を入れるときは download.pytorch.org も）からダウンロードします。そのあとのネットワークの利用は、Hugging Face からの重みのダウンロードだけです。

### ソルバ

```bash
cd solver
cargo build --release            # target/release/tsume-solver（Windows は tsume-solver.exe）
./target/release/tsume-solver --help
./target/release/tsume-solver solve-sfen "4k4/9/4P4/9/9/9/9/9/9 b G 1" --max-ply 3
cd ..                            # リポジトリのルートに戻る
```

x86_64 では x86-64-v3（AVX2・BMI2）向けにビルドします（`solver/.cargo/config.toml`。cargo を `solver/` の中で動かしたときだけ読まれます）。これらの命令が無い CPU では、ソルバは illegal instruction のエラーで止まります。`RUSTFLAGS="-C target-cpu=x86-64" cargo build --release`（PowerShell では `$env:RUSTFLAGS="-C target-cpu=x86-64"; cargo build --release`）でビルドし直してください。出力は同じで、少し遅くなります。段と、それぞれが確かめる規約は [solver/README.md](solver/README.md) にあります。

**スレッドとメモリ。** `validate`・`solve`・`reduce` の段は `--threads N` を取り、既定はすべての論理コアです。各スレッドは 1 度に 1 つのレコードを、自分の探索の表を使って判定します。表は探索したノードの数（`--node-budget` まで）に応じて大きくなるので、ソルバのメモリのピークはスレッド数とともに増えます。メモリが足りなくなったら `--threads` を下げてください（サンプルは自分の `--threads` をソルバに渡します）。判定と出力の順はスレッド数によりません。

### 生成のサンプル

```bash
.venv/bin/python examples/generate_and_judge.py --ply 3 --count 8
# Windows: .venv\Scripts\python examples/generate_and_judge.py --ply 3 --count 8
```

[`examples/generate_and_judge.py`](examples/generate_and_judge.py) は [tokoroten-jp/tsume-gen](https://huggingface.co/tokoroten-jp/tsume-gen) から `<model>/model.safetensors` と `<model>/config.json` を匿名で取得し（`--weights-dir` で手元のファイルを使うこともできます）、目標の手数 `--ply` を条件に、論文の §3.3 の復号（24 ラウンド、ランダムな順、反則になったマスの引き直し、top-p 0.95、玉方の玉は 1〜5 筋。温度は 1.0）で `--count` 個の図を生成し、すべての図をソルバで判定します: `validate`、`solve`（規約 A〜C・F・G）、`reduce`（規約 D）。図ごとに SFEN、判定（`sound`・`reducible`・`mate`・`rejected`・`invalid`・`unknown`・`undecodable`）、詰みの手数と主線を標準出力に出し、要約の 2 行を標準エラーに出します。`--json` を付けると図ごとに 1 つの JSON を出します。`sound` はすべての規約を満たした図です。`mate` は `solve` を通ったが規約 D を調べていない図（`--skip-reduce`）、`unknown` はソルバが判定の前に予算を使い切った図です。

**理由（reasons）。** `sound` 以外の判定には `reasons` が付きます（標準出力は `reasons:` の行、`--json` は `reasons` のリスト）。よく出るものは次のとおりです。

| 理由 | 判定 | 意味 |
| --- | --- | --- |
| `no_forced_mate_within_bound` | `rejected` | `--max-ply` までに詰みが無い。 |
| `defense_coverage_incomplete` | `rejected` | すべての応手に対する詰みを示せなかった。`no_forced_mate_within_bound` などと一緒に出ます。 |
| `first_move_not_unique` | `rejected` | 最短で詰む初手が 2 つ以上ある（[現状](#現状)の非限定を除く。規約 B の初手）。詰む初手が 1 つも無い図にも、`no_forced_mate_within_bound` と一緒に付きます。 |
| `yozume_in_main_line` | `rejected` | 主線の攻方の手（初手を含み、最終手を除く）に、何手でも詰む別の王手がある（余詰、規約 B）。 |
| `koma_amari` | `rejected` | 詰んだときに攻方の持駒が余る（駒余り、規約 C）。 |
| `inert_attacker_piece`・`inert_defender_piece` | `rejected` | 盤上に関与しない駒がある（規約 G）。 |
| `rule_d_removable:<手番><駒>@<マス>` | `reducible` | 外しても問題が成り立つ駒がある（規約 D）。例: `rule_d_removable:b+P@3g`（先手の 3g のと金）。複数あるときはカンマで区切ります。 |
| `solver_budget_exhausted`・`incomplete_response_graph`・`minimum_length_not_proven` | `unknown` | 判定の前に `--node-budget` を使い切った。 |
| `rule_b_budget_exhausted` | `unknown` | ほかの王手がどの手数でも詰まないことを、予算の中で示せなかった。 |
| `rule_g_budget_exhausted` | `unknown` | 規約 G の駒の確かめが予算切れ。 |
| `rule_d_unverified` | `unknown` | 駒を外せるかの確かめが予算切れ。外せる駒は見つからなかったが、証明はできていない。 |
| `material`・`nifu`・`dead_piece`・`defender_king`・`defender_already_checked` | `invalid` | 詰将棋の局面として正しくない: 一揃いより多い駒、二歩、動けない駒、玉方の玉が 1 枚でない、玉方が既に王手されている。 |
| `attacker_king_present` | `rejected` | 盤上に攻方の玉がある（規約 A）。 |

規約 A・C・G に反する図（`attacker_king_present`・`koma_amari`・`inert_*`）では、ソルバが見つけた手順が `mainLine` に出ていても、`matePly` は null です。

reasons のマスは USI のマス（筋 1〜9、段 `a`〜`i`）です。ソルバ自身のレコード（`reduce` の段の `reduction.removed`）では、マスは 0〜80 の番号です: `段 * 9 + 列`（段 0 = `a`、列 0 = 9 筋）。番号 `n` は筋 `9 - n % 9`、段 `"abcdefghi"[n // 9]` です（60 は `3g`、0 は `9a`、80 は `1i`）。

**`line` と主線。** `line` は、モデルが図と一緒に出した最初の数手の見込みです（論文の生成器と M19 は 5 手、M17 のモデルは 3 手。「[M18 の重み](#m18-の重み)」を参照）。`mainLine` はソルバが決めた主線です。`sound` の図でも、よく違います。たとえば（CPU で `--model branch-rl-large --ply 5 --count 64 --seed 7 --json` の 39 図目）、モデルは `G*4h 5h5i 3f5f` と出しましたが、3 手目は動かす駒がありません。ソルバの主線は `3i4i` で詰み、頼んだ 5 手ではなく 3 手詰です:

```
{"sfen": "9/9/9/3+R5/9/9/9/4k4/6G2 b Gr2b2g4s4n4l18p 1", "line": ["G*4h", "5h5i", "3f5f"], "verdict": "sound", "reasons": [], "matePly": 3, "mainLine": ["G*4h", "5h5i", "3i4i"], "normalizedSfen": "9/9/9/3+R5/9/9/9/4k4/6G2 b Gr2b2g4s4n4l18p 1", "index": 39, "model": "branch-rl-large", "targetPly": 5, "seed": 7, "batchSize": 256}
```

`--json` の各行の最後には、どこから来た図かが入ります: `model`（重みの `config.json` の名前）、`targetPly`（`--ply`）、`seed`（`--seed`）、`batchSize`（`--batch-size`。図はこれにもよります。「[たくさん作る](#たくさん作る)」を参照）。`--sfen` のときは 4 つとも `null` です。`--cond`・`--subtract` を付けたときは、その値も `cond`・`subtract` として続きます。いくつもの実行の出力を混ぜても、どの条件の図か追えるように、また図を配るときに由来が残るように（「データの由来」）、`--json` の行には必ず入れます。文字の出力には入りません。

- `--model`: M18 の重み（`m18*`、「[M18 の重み](#m18-の重み)」。既定は論文の生成器 `m18-sft-large-k5-d2b-ema`）、M19 の重み `m19-sft-xl-ema`・`m19-sft-xl`（「[M19 の重み](#m19-の重み)」）、前の世代 M17 の `sft-small`・`sft-medium`・`sft-large`・`branch-rl-large`・`branch-rl-large-ema` と、モデルカードにある比べの重み `rl-indep-large-s0`・`rl-indep-large-s1`・`rl-branchonly-large-s0`・`rl-branchonly-large-s1`（それぞれ `-ema` 付きも）。別の Hugging Face のリポジトリの重みは `--repo-id`（と `--revision`）で（フォルダの名前は、上のどれかであること）、手元のファイルは `--weights-dir DIR`（`config.json` と `model.safetensors` のあるディレクトリ。ダウンロードはしません）で使います。
- `--ply`（1・3・5・7・9・11。M18・M19 のモデルは 13・15 も。M19 は 17 と 0 も、「[M19 の重み](#m19-の重み)」）、`--count`、`--seed`、`--device`（`cpu`・`cuda`・`cuda:N`・`mps`）。`--defenders`（`0`〜`5`・`6+`）は玉方の盤上の駒の数（玉を除く）を条件にします（既定は指定なし）。`--cond` と `--subtract` は「[生成器だけを使う](#生成器だけを使う)」に書きました。
- 復号: `--rounds`（既定 24）、`--temperature`（既定 1.0）、`--top-p`（既定 0.95。1.0 で無効）、`--no-redo-check`（規則を破ったラウンドの引き直しをやめる）。`--plain` は `--top-p 1.0 --no-redo-check` と同じです。既定は論文の復号（§3.3）で、温度は 1.0 です。redo-check があれば、一揃いより多い駒、同じ側の二歩、動けない駒のある図は出ません（玉方の玉への王手は、最後の段で残ることがあります）。redo-check が無ければ、そうした図は `invalid` と出ます。
- `--solver`（または環境変数 `TSUME_SOLVER_BIN`）でソルバの実行ファイルを指定します。`--skip-reduce` で規約 D を飛ばします。`--threads` はソルバのスレッド数です（既定はすべてのコア。「スレッドとメモリ」を参照）。
- `--max-ply` はソルバの探索の上限です。既定の 13（`--ply 15` のときは 15、`--ply 17` のときは 25）は速さのためです。論文の評価の数値は、別の判定器（「[現状](#現状)」）で別の標本を判定したものなので、この値をどう選んでも再現しません。13 のままだと、15 手でしか詰まない図は「詰まない」と出ます。
- `--sfen SFEN` を付けると、生成のかわりに与えた局面を判定します（何回でも付けられます。モデルは読み込みません）。
- `--batch-size`（既定 256）: 「[たくさん作る](#たくさん作る)」を参照。
- 同じ seed と同じ種類のデバイスなら、生成は決定的です。デバイスが違うと、同じ seed でも違う図が出ます。

CPU で `branch-rl-large` を `--ply 3 --count 8` で動かすと、読み込みが 1 秒未満（ダウンロードの後）、生成が 7〜8 秒、判定が 14〜19 秒で、メモリのピークはソルバを含めて 0.6〜1.3 GB です（時間は Windows の PC 1 台でソルバ 1.8.0 で、メモリは Windows と macOS で測りました。このソルバの規約 B は厳しくなった分、判定が遅く、長い詰みほど遅くなります）。既定のモデルも同じ大きさ（8,590 万パラメータ）です。初回は重みを 344 MB ダウンロードします（キャッシュの場所は上の「重み」）。GPU（`--device cuda`、CUDA 版の PyTorch が要ります）でのメモリは測っていません。1〜2 GB ほどの見込みです。`--model sft-small`（約 30 MB）でも動き、より速く終わります。

### M18 の重み

M18（2026-12）は、論文で使っている世代です。3,490 万図で事前学習し、15 手詰まで指定することができ、条件が M17 より 4 つ多くなりました。生成した図の評価は、「[現状](#現状)」に書いた規約 B で判定しました。学習データの判定は、全部がそうではありません。負例の約 59 % と 1 手詰の正例の大半は、以前のソルバと前の規約による判定のままです（[詳しく](https://huggingface.co/datasets/tokoroten-jp/tsume-gen-m18-pretraining#who-judged-the-rows)）。論文の生成器は `m18-sft-large-k5-d2b-ema`、強化学習（§4.3）の後の重みは `m18-rl-a1`〜`m18-rl-a3`（設定 A）と `m18-rl-b1`〜`m18-rl-b3`（設定 B）です。表 2 の生成器の重みもあります。M18 の 48 個のフォルダと、測った数値は[モデルカード](https://huggingface.co/tokoroten-jp/tsume-gen)にあります。ここの既定は論文の生成器です。前の世代（M17。`branch-rl-large` など、名前が `m18` で始まらないもの）は、論文では使っていません。

```bash
# CPU で
.venv/bin/python examples/quickstart_m18.py --model m18-sft-small-k3-d2a-ema   # 11 手詰を指定し、盤を文字で表示
.venv/bin/python examples/quickstart_m18.py             # 同じものを m18-rl-b2 で（344 MB、より遅い）
.venv/bin/python examples/conditions_m18.py             # 手数・条件・重みを変える
# GPU で
.venv/bin/python examples/generate_and_judge.py --model m18-rl-b2 --ply 9 --count 256 --device cuda
# Windows: .venv\Scripts\python examples/...
```

- まず `m18-rl-b2`（強化学習の後）か `m18-sft-large-k5-d2b-ema`（論文の生成器、事前学習だけ）を使ってください（どちらも 344 MB）。CPU で軽く試すなら `m18-sft-small-k3-d2a-ema`（30 MB）です。
- 名前の `k<k>` は、盤面と一緒に埋める正解手順の手数で、`line` は最大 `k` 手になります（`m18-rl-*` は 5 手）。`k0` と `r<n>`（目標を持たない追加の枠）のモデルでは `line` は `null` です。
- 長い手数の完全作はまれです。モデルカードの `m18-rl-b2` では、頼んだ手数ちょうどの極小完全作は 1,000 試行あたり、9 手で約 32、11 手で 8.5、13 手で 3.3、15 手で 1.3 でした。この判定は、論文の判定器によります（「[現状](#現状)」）。ここのソルバは、予算が尽きると `unknown` を返すことがあります。
- M18 では、`--band sound`（サンプルが頼むもの）が、新しい条件の `YK=none`（余詰なし）と `DK=none`（ほかの欠陥なし）も一緒に指定します。学習のときと同じです。
- `m18-sft-small-k3-aux-d2a` と `m18n-sft-small-k3-aux-d2a`（`-ema` のフォルダは除く）は、図の判定を推測することもできます。大まかな推測で、判定はソルバがします。Python から（`generator/` を `sys.path` に入れて）:

```python
import generate_min as gm
weights = gm.fetch_weights("m18-sft-small-k3-aux-d2a")
model, _ = gm.load_model(weights)
print(gm.judge_guess(model, weights, ["4k4/9/4P4/9/9/9/9/9/9 b G 1"]))   # SFEN のリスト
```

### M19 の重み

M19（2026-12）は、論文の後に作った大きいモデルです（2.04 億パラメータ、事前学習だけ）。**論文には入っていません。** 論文の生成器は M18 で、ここの既定も M18 のままです。重みは `m19-sft-xl-ema`（まずこちらを）と `m19-sft-xl`（平均を取らない重み）で、どちらも 815 MB です。

```bash
.venv/bin/python examples/quickstart_m19.py                                                       # 生成だけ
.venv/bin/python examples/generate_and_judge.py --model m19-sft-xl-ema --ply 9 --count 8 --subtract yozume@1.5
.venv/bin/python examples/generate_and_judge.py --model m19-sft-xl-ema --ply 17 --count 8 --subtract yozume@1.5
.venv/bin/python examples/generate_and_judge.py --model m19-sft-xl-ema --ply 0 --count 8           # 王手の無い図（不詰）
# Windows: .venv\Scripts\python examples/...
```

- `--ply 17` は「17 手**以上**」です。サンプルは 25 手まで探索し（`--max-ply` で変えられます）、まとめの「sound at the target length」は 17 手以上の `sound` を全部数えます。
- `--ply 0` は王手の無い図、`--cond ST=nomate` は詰まない図を頼みます。詰まない図の `--ply 9` は、王手が続けて 5 回まで（9 = 2 × 5 − 1）という意味です。どちらも `line` は `null` です。サンプルのまとめは、ソルバが `--max-ply` までに詰みを見つけなかった図を数えます。詰まないことの証明ではありません。
- `--subtract yozume@W` は余詰を避けます（余詰引き）。ラウンドごとに、余詰のある図の頼みでもモデルを動かし、そこから遠ざけます。既定は無しで、生成の時間は 2 倍になります。1.5 から試してください。M18 の重みでも使えます（M17 では使えません）。
- `DF`（`1`〜`7`、7 が最も難しい）は、同じ手数の中での難しさです。`DK` は `KA`・`IN`・`NM` に分かれ、`M` は頼めません。値は `generator/generate_min.py` の `EXTRA_CONDITIONS_M19` にあります。
- 測った成績、限界、学習データの由来は[モデルカード](https://huggingface.co/tokoroten-jp/tsume-gen)にあります。カードの M19 の成績は、ここのソルバ（規約 0.19.0）より後の規約（0.21.0）と別の判定器によるものなので、このサンプルで数えた値とは合いません。

### たくさん作る

`--json` を付けて標準出力をファイルに向けます。1 行が 1 つの図とその判定です:

```bash
.venv/bin/python examples/generate_and_judge.py --ply 5 --count 10000 --seed 7 --json > out.jsonl
# Windows: .venv\Scripts\python examples/generate_and_judge.py --ply 5 --count 10000 --seed 7 --json > out.jsonl
```

- サンプルは `--batch-size` 個（既定 256）ずつ進みます: 1 バッチを生成し、判定し、その行を書いて出力を flush し、次のバッチへ進みます。メモリは `--count` ではなくバッチの大きさで決まり、途中で止まっても、終わったバッチの行は残ります。バッチが 2 つ以上あるときは、バッチごとに進み具合を 1 行、標準エラーに出します。
- 出る図は、重み・条件・`--seed`・`--batch-size`・デバイスの種類で決まります。バッチ 0 は `--seed` そのものを、それより後のバッチは `--seed` とバッチの番号から作った seed を使います。なので、途中で止まった実行の行は、最後まで走った実行の先頭の（終わった）バッチと同じです。`--count` が `--batch-size` 以下なら、バッチが入る前と同じ出力です。`--count` が `--batch-size` を超えると、`--batch-size` を変えれば違う図が出ます。
- いくつも並べて走らせるときは、それぞれに別の `--seed` と出力ファイルを渡します。メモリに気をつけてください。それぞれが自分のソルバを動かし、`--threads` を付けなければ、どれもすべてのコアを使います。
- 時間: 実行の 9 割以上は判定で、GPU が速くするのは生成だけです。PC 1 台（Ryzen 9 5950X、RTX 3070、`branch-rl-large`、`--device cuda`、`--threads 8`、`--batch-size 256`）で測ると、`--ply 5 --count 1024` は生成 56 秒・判定 628 秒、`--ply 7 --count 512` は 28 秒・215 秒でした（ソルバ 1.8.0。このソルバの規約 B はより時間がかかり、長い詰みでは `unknown` も増えます）。ソルバのスレッド（`--threads`。メモリに注意）を増やすと判定が短くなります。目標の手数が長いほど時間がかかります。
- GPU のメモリは `--batch-size` に比例して増えます。RTX 3070（8 GB）で `branch-rl-large` を測ると、ピーク（`torch.cuda.max_memory_allocated`）は 1 バッチ 256 図で 1,397 MiB、1,024 図で 4,573 MiB でした。画面の表示にも使っている 8 GB のカードでは、1,800 図前後で足りなくなりそうです（試していません）。GPU のメモリが足りなくなったら `--batch-size` を下げてください。
- 残すのは `verdict` が `sound` の行（すべての規約を通った図）です。長い詰みでは判定が時間の大半を占めます（ソルバは詰まないことを網羅的に確かめるため）。`--skip-reduce` は速くなりますが、その図は `sound` ではなく `mate` と出ます。

### 生成器だけを使う

`generator/generate_min.py` は判定をせずに生成し、図ごとに 1 つの JSON（`{"index", "sfen", "line"}`。SFEN は、残りの駒をすべて玉方の持駒に書いた完全な局面）を出します:

```bash
.venv/bin/python generator/generate_min.py --ply 5 --count 8 --seed 1
.venv/bin/python generator/generate_min.py --ply 7 --band sound --cond "T1=sac,H=1"
.venv/bin/python generator/generate_min.py --model m18-rl-b2 --ply 11 --cond "FIN=3"
.venv/bin/python generator/generate_min.py --model m19-sft-xl-ema --ply 9 --cond "DF=6" --subtract yozume@1.5
```

サンプルと同じ `--model`・`--repo-id`・`--revision`・`--weights-dir`・`--ply`・`--defenders`・`--cond`・`--subtract`・`--count`・`--seed`・`--device` と復号のオプションに加えて、`--band` を取ります:

- `--band`（既定 `sound`）: 求める判定の区分。`sound`（主線に余詰が無い）、`yozume`（余詰がある）、`defect`（そのほかの規約の傷）、`none`（指定なし）。
- `--cond 名前=値,...`: そのほかの条件。名前と値はファイルの `EXTRA_CONDITIONS` にあります。`T1`〜`T12` は主線の手筋（たとえば `T1` は `none`・`sac`・`free_sac`、ほとんどは `no` / `yes`）、`T13` は玉方の盤上の駒（`--defenders` が決めるもの）、`A` は攻方の盤上の駒、`H` は攻方の持駒、`M` は学習データの行が作られた経路です。書かなかった名前は指定なしです。M18 のモデルは、さらに 4 つを取ります（`EXTRA_CONDITIONS_M18`）: `YK`（余詰。`none`・`yes`）、`DK`（欠陥。`none`・`komaAmari`・`inert`・`komaAmari+inert`・`nonMinimal`）、`UFZ`（打歩詰の打開・回避。`none`・`dakai`・`kaihi`）、`FIN`（詰め上がりの盤上の駒の数、玉を含む。`3`・`4`・`5+`、3 は清涼詰）。`M` には `repair` が増えました。M19 の一覧は `EXTRA_CONDITIONS_M19` です（「[M19 の重み](#m19-の重み)」）。
- `--subtract yozume@W`: M18 と M19 だけ。「[M19 の重み](#m19-の重み)」を参照。

出力は判定していません。SFEN をサンプルの `--sfen` か、ソルバの段に渡してください。

## 例: 15 手詰と、ソルバの解き方

このプロジェクトの生成器が作り、ソルバの判定を通った問題です。<https://tsume.quest> でも出題しました。攻方（先手、▲）が先に指し、持駒は金と銀です。玉方（後手、△）は残りの駒を全部持ちます。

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

SFEN: `5k1+s1/4g1P2/8S/5S3/B8/9/9/9/9 b GS 1`（玉方の持駒は省いてよい。ソルバが残りの駒を全部玉方に持たせる）。

正解（15 手）:

▲3一金 △同成銀 ▲同歩成 △同玉 ▲2二銀打 △4一玉 ▲3二銀打 △同玉 ▲3三銀成 △4一玉 ▲3一銀成 △同玉 ▲2二銀成 △4一玉 ▲3二成銀寄 まで15手

USI では `G*3a 2a3a 3b3a+ 4a3a S*2b 3a4a S*3b 4a3b 4d3c+ 3b4a 2b3a+ 4a3a 1c2b+ 3a4a 2b3b`。

### 判定のしかた

```bash
.venv/bin/python examples/generate_and_judge.py --sfen "5k1+s1/4g1P2/8S/5S3/B8/9/9/9/9 b GS 1" --max-ply 15
# Windows: .venv\Scripts\python examples/generate_and_judge.py --sfen ...
```

```
 1 sound       mate in 15  5k1+s1/4g1P2/8S/5S3/B8/9/9/9/9 b GS 1
   main line: G*3a 2a3a 3b3a+ 4a3a S*2b 3a4a S*3b 4a3b 4d3c+ 3b4a 2b3a+ 4a3a 1c2b+ 3a4a 2b3b
```

- `--sfen` を付けると、生成のかわりに、与えた局面を判定します。何回でも付けられます。モデルは読み込まないので、重みのダウンロードもありません。
- サンプルの既定の `--max-ply` は 13 です。そのままだと、この問題は「上限の内に詰まない」と出ます。
- 判定の全体は、PC（Ryzen 9 5950X）で約 7 秒でした。

中ではソルバの 3 つの段を順に通します。どの段も、1 行に 1 つの JSON の記録を読み書きします。

1. **`validate`**: 詰将棋の局面として正しいかを確かめ（攻方の玉が無い、など）、玉方の持駒を埋めます。
2. **`solve --max-ply 15`**: まず df-pn の探索で詰みを証明します（証明の木は 463 ノード）。次に、問題として正しいための規約を調べます。調べるのは、手数がちょうどであること、主線に何手の余詰も無いこと（ほかの王手がどれも詰まないことを示します）、駒余りが無いこと、関与しない駒が無いこと、無駄合を数えないことです。最後に、上の主線を書きます。約 110 万ノード、2 秒でした。
3. **`reduce --max-ply 15`**: 駒を 1 つずつ外して解き直し、外せる駒が無いことを確かめます（`reduction.minimality: verified`）。約 4.5 秒でした。

ただの `tsume-solver solve-sfen "<SFEN>" --max-ply 15` は、すべての手順を調べ尽くす探索で、短い問題のためのものです。この問題では既定の 10 万ノードの予算（`--node-budget`）で止まり、`"outcome":"UNKNOWN"` になります。長い問題は、サンプルと同じく段を通して解いてください。

## データの由来

学習データは、データセット tokoroten-jp/generated-tsume-shogi（<https://huggingface.co/datasets/tokoroten-jp/generated-tsume-shogi>）として公開している図のデータベースから選びました。論文の生成器（M18）は、そこから選んだ約 3,555 万件で事前学習しました。このデータは tokoroten-jp/tsume-gen-m18-pretraining（<https://huggingface.co/datasets/tokoroten-jp/tsume-gen-m18-pretraining>）として公開していて、`training/restore_m18.py` で、学習に読ませたファイルを作り直せます。データベースには、次の 2 つの第三者のデータから作った図が含まれます。

- **やねうら王 実戦詰み局面集**（2020）: 将棋ソフトやねうら王の自己対局から、3〜11 手の詰みが見つかった局面を集めたもの。配布ページ <https://yaneuraou.yaneu.com/2020/12/25/christmas-present/> に「著作権は主張しませんのでご自由にお使いください。」とあります。局面から攻方の玉と不要な駒を取り除き（盤面蒸留）、逆算で手数を延ばした図などを作りました。
- **floodgate**（<https://wdoor.c.u-tokyo.ac.jp/shogi/>）: コンピュータ将棋の連続対局サーバの棋譜。終盤の局面から盤面蒸留した図を作りました。floodgate の棋譜には著作権の規定がないので、そこから作った図は注意して使ってください。

このほか、ランダムな配置から探した図、極小完全作から逆算で延ばした図、過去の生成器が生成した図、余詰のある図に玉方の駒を足して直した図があります（論文の §3.3）。どれもソルバで判定しています。データセットでは、各図の由来を行ごとに記録しています。生成器が生成する図にも、学習データを通じてこれらの由来があります。追加のデータを使った M18 の重みは、モデルカードに書いています。

M17 の重みは、同じデータベースから 2026-11-03 の時点で選んだ、より小さな学習データで事前学習しました。データセットの v4（2026-11-01）より後の状態で、行の約 82 % は v4 にあります。tokoroten-jp/tsume-gen-m17-pretraining（<https://huggingface.co/datasets/tokoroten-jp/tsume-gen-m17-pretraining>）として公開していて、`training/restore_m17.py` で、学習に読ませたファイルをバイト単位で同じに作り直せます。上の 2 つの第三者のデータは、ここにも含まれます。

M19 は、より後に選んだ学習データで事前学習しました。このデータは公開していません。上の 2 つの第三者のデータから作った図を含みます。

## ライセンス

- コード: MIT（[LICENSE](LICENSE)）。ただし `paper/` を除きます。
- `paper/`: 論文と図。著作権は情報処理学会に帰属します（[paper/README.md](paper/README.md)）。
- 生成器の重み・データセット: CC BY 4.0（それぞれの Hugging Face のページ）。
- CC BY 4.0 は、私たちが作った重みとデータセットのライセンスです。元の資料のライセンスではありません。やねうら王の局面集は、上に引いた作者の文のもとで使っています。floodgate には著作権の規定がありません（上記）。

## 引用

このリポジトリ・重み・データセットを使った場合は、次の論文を引用してください。

```bibtex
@inproceedings{nakayama2027tsume,
  author    = {中山 心太},
  title     = {盤面と正解手順を同時に生成する詰将棋の自動作問：{MaskGIT} と厳密ソルバによる強化学習},
  booktitle = {第68回プログラミング・シンポジウム予稿集},
  year      = {2027}
}
```

データセットだけを使った場合は、データセットのページにある CITATION.cff の書き方でも構いません。

## 現状

2026-12-30 の時点です。

**既定のモデルを 2026-12-25 に替えました。** `branch-rl-large`（M17）から、論文の生成器 `m18-sft-large-k5-d2b-ema` になりました。`--model branch-rl-large` を付けると前と同じ動きになります。

**論文の判定器は、ここのソルバとは別のものです。** 論文の判定（§3.2）は、改造した [KomoringHeights](https://github.com/tokoroten/KomoringHeights) をもとにした判定器によります。評価では 1 つの問いに 2,000 万ノードまで使い、長い詰みは初形から数えて 45 手までを読みます。`solver/` のソルバは私たちが書いた探索で、同じ規約（表 1）で判定します。予算が違うので、論文の判定器なら決まる図が `unknown` になることも、その逆もあります。

**規約 B は、正解より長い別の詰みも余詰と数えます。** このリポジトリのソルバ（パイプライン 0.19.0）は、主線の攻方の手（最終手を除く）で、正解以外の王手が何手で詰んでも余詰と判定します。余詰と数えないもの（非限定）は 3 つです: 成と不成で、その後の手順が合流するもの。玉への同じ筋で、距離だけが違う同じ駒の打ちで、その手順が主線に合流するもの（遠打）。1 手詰で、詰ます手がどれも同じ駒のもの。正解以外の王手を退けるには「どの手数でも詰まない」ことを探索で示す必要があり、予算の中で示せなければ、その図は `sound` でなく `unknown`（`rule_b_budget_exhausted`）です。論文もこの規約です。データセットの v5 と、モデルカードにある M17 の重みの数値は、ソルバ 1.8.0（パイプライン 0.17.0）の前の規約によります。前の規約は、主線の残りの手数の中で詰む王手だけを余詰としていました。データセットの v6 では、3 手詰以上の完全作を（31 行を除いて）この規約で判定し直しました。

今後:

- 学習のコードの残り: `-aux` の重みの判定の部分。
- 量産の仕組み（生成、ソルバでの判定、盤面縮約、余詰を消す駒足し）。
- 論文の完全版（arXiv）と、予稿集のページ番号（[`paper/README.md`](paper/README.md)）。
