# tsume-solver

A strict tsume-shogi (詰将棋) solver and the JSONL stages that judge a diagram
against the orthodox composition rules.  Rust, no dependencies outside crates.io.

```bash
cd solver
cargo build --release            # target/release/tsume-solver
./target/release/tsume-solver --help
./target/release/tsume-solver solve-sfen "4k4/9/4P4/9/9/9/9/9/9 b G 1" --max-ply 3
```

`.cargo/config.toml` builds x86_64 for x86-64-v3 (AVX2, BMI2: Haswell, Zen or
later).  A build with `RUSTFLAGS` set, or with `--manifest-path` from another
directory, is the plain x86-64 baseline: the same output, a little slower.

## Judging a diagram

The stages read and write one JSON record per line (stdin to stdout, logs on
stderr); `examples/generate_and_judge.py` shows the record shape.

| Stage | What it does |
| --- | --- |
| `validate` | strict tsume structure; the defender holds every piece not on the board or in the attacker's hand; canonical hash |
| `solve --max-ply P --node-budget N` | exact forced-mate search and the composition rules below; writes the designated main line |
| `reduce --max-ply P --node-budget N` | rule D: tries to remove pieces; `reduction.minimality: verified` and no `removed` piece = minimal |

Rules (the attacker is black and moves first):

- **A** no attacker king on the board;
- **B** no alternative mate (余詰) on the main line;
- **C** no attacker piece left in hand at the end (駒余り);
- **D** no piece can be removed with the puzzle still sound (minimality);
- **F** futile interpositions (無駄合) are not counted, by the classical convention;
- **G** every piece on the board takes part.

## Provenance

Every record carries `provenance` with `originClass` (`own_authored`,
`own_generated` or `third_party`), a non-empty `origins` list of dataset ids
(for example `own` or `yaneuraou-2020-12-25`) and `rootSourceId`.  `validate`
rejects a record without them (`missing_origin`); diagrams made from a record
(by `distill` or `extend`) inherit its origins.  `distill` and `extend`
also read bare SFEN lines; those need `--origin <dataset-id>` and
`--origin-class <class>`.  When you share diagrams, keep their origins (see
the README, "Where the data comes from").

## Rule B in this version: longer alternative mates are not counted

This is solver 1.8.0, which judges by the rules of pipeline 0.17.0 (the
dataset's `rules_version` `strict-tsume-v7`), the rules the paper's numbers
use.  Its rule B counts another check as an alternative solution only when it
mates within the plies left on the main line.  The usual tsume convention also
counts an alternative that mates in more plies as yozume, so a diagram this
solver calls `sound` may still have such a longer alternative mate.  The
dataset card of tokoroten-jp/generated-tsume-shogi describes the same issue
(its "Known issue"): the rule is being corrected so that an alternative mate
of any length counts, except at the final move, every sound row is being judged
again, and the corrected verdicts come with the dataset's v6.  The corrected
judge will be released here too.

## Commands

`tsume-solver --help` lists them, and `tsume-solver <command> --help` gives
each one's options.

| Command | What it does |
| --- | --- |
| `validate`, `solve`, `reduce` | The judging stages above (JSON lines in and out). |
| `solve-sfen <sfen>` | Exhaustive search of one position, for short problems; prints the full result. Use the stages for long problems. |
| `movegen <sfen>`, `perft` | Legal moves of a position; move-sequence counts (checks of the move generator). |
| `probe` | Measurement only: a forced mate within `--max-ply` and its length, one small JSON object per input line. |
| `distill`, `extend`, `mine` | Making diagrams: distil mating positions into strict tsume, the reverse method (two plies longer), random positions played out to a mate. |
| `reduce-accepted` | Rule D over diagrams `distill` or `extend` already accepted. |
| `main-line-paths`, `stored-main-line`, `rule-b-probe` | Reading stored solution graphs without solving, and a check of rule B's pre-filter. |

Output order never depends on `--threads`.

## Tests

```bash
cd solver
cargo test --release --lib       # the unit tests (the faster run)
cargo test --release             # also the binary's tests, e.g. the help-text snapshot
```

`tests/fixtures/cli-surface.txt` is a snapshot of every command's options; a
test fails when the options change without it
(`TSUME_UPDATE_CLI_SURFACE=1 cargo test --release` rewrites it).
