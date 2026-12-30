# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""generator/ and examples/: reading diagrams, refused conditions, verdicts.  No download.

    python -m pytest tests
"""
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / x) for x in ("generator", "examples")]

import generate_and_judge as sample  # noqa: E402
import generate_min as G  # noqa: E402

SFEN = "8G/6G2/8k/8p/9/6N2/9/9/9 b N2r2b2g4s2n4l17p 1"


def test_a_diagram_is_read_back():
    ids = G.diagram_tokens(SFEN)
    assert len(ids) == 88 and G.diagram_sfen(ids) == SFEN
    turned = "G8/2G6/k8/p8/9/2N6/9/9/9 b N 1"      # the king on file 9
    assert G.diagram_tokens(turned) == ids


@pytest.mark.parametrize("bad", ["4k4/9/9 b - 1", "9/9/9/9/9/9/9/9/9 b - 1", "4k4/9/9/9/9/9/9/9/4K4 b - 1"])
def test_other_boards_are_refused(bad):
    with pytest.raises(ValueError):
        G.diagram_tokens(bad)


def test_a_condition_nothing_was_trained_on_is_refused():
    config = types.SimpleNamespace(cond_plies=(1, 3, 5), extra_conds=tuple(
        (n, len(v)) for n, v in G.EXTRA_CONDITIONS_M18))
    model = types.SimpleNamespace(config=config)
    G.make_condition(model, 3, extra={"UFZ": "dakai"})
    for wrong in (dict(extra={"UFZ": "yuuchi"}), dict(band="perfect")):
        with pytest.raises(ValueError):
            G.make_condition(model, 3, **wrong)


def test_weights_without_judge_heads_say_so(tmp_path):
    with pytest.raises(ValueError, match="judge heads"):
        G.judge_guess(None, tmp_path, [SFEN])


@pytest.mark.parametrize("reasons, verdict", [
    (["minimum_length_not_proven"], "unknown"), (["incomplete_response_graph"], "unknown"),
    (["rule_b_budget_exhausted"], "unknown"), (["koma_amari"], "rejected")])
def test_a_search_that_ran_out_is_unknown(monkeypatch, reasons, verdict):
    monkeypatch.setattr(sample, "run_stage", lambda solver, args, records: [
        dict(r, rejection={"stage": "solve", "reasons": reasons}) for r in records])
    args = sample.build_parser().parse_args(["--sfen", SFEN, "--max-ply", "13"])
    assert sample.judge([{"sfen": SFEN, "line": None}], args, Path("solver"))[0]["verdict"] == verdict


# ---------------------------------------------------------------- M19

PLIES_M19 = (1, 3, 5, 7, 9, 11, 13, 15, 0, 17)


def shape(conditions, plies):
    return types.SimpleNamespace(config=types.SimpleNamespace(
        cond_plies=plies, extra_conds=tuple((n, len(v)) for n, v in conditions)))


M18 = shape(G.EXTRA_CONDITIONS_M18, (1, 3, 5, 7, 9, 11, 13, 15))
M19 = shape(G.EXTRA_CONDITIONS_M19, PLIES_M19)


def named(model, condition):
    """The words a condition names, by name and value."""
    return {n: v[i] for (n, v), i in zip(G.condition_list(model.config), condition[2:]) if i < len(v)}


def test_the_default_model_is_the_papers():
    for parser in (sample.build_parser(), G.build_parser()):
        assert parser.parse_args([]).model == "m18-sft-large-k5-d2b-ema"
        assert parser.parse_args(["--model", "m19-sft-xl-ema"]).model == "m19-sft-xl-ema"


def test_an_m19_request_names_what_sound_means():
    condition = G.make_condition(M19, 17, defenders=3, extra={"DF": "6"})
    assert condition[:2] == [PLIES_M19.index(17), G.BANDS["sound"]]
    assert named(M19, condition) == {"YK": "none", "KA": "no", "IN": "no", "NM": "no", "ST": "mate",
                                     "T13": "3", "DF": "6"}
    assert named(M18, G.make_condition(M18, 15)) == {"YK": "none", "DK": "none"}


def test_a_request_without_a_mate_names_no_verdict():
    for condition, words in ((G.make_condition(M19, 0), {"ST": "nomate"}),
                             (G.make_condition(M19, 9, extra={"ST": "nomate", "A": "3"}),
                              {"ST": "nomate", "A": "3"})):
        assert condition[1] == G.BANDS["none"] and named(M19, condition) == words
        assert G.asks_no_mate(M19, condition)
    assert not G.asks_no_mate(M19, G.make_condition(M19, 9))
    assert not G.asks_no_mate(M18, G.make_condition(M18, 9))


@pytest.mark.parametrize("ply, wrong", [
    (19, {}), (9, dict(extra={"M": "model"})), (9, dict(extra={"DK": "none"})), (0, dict(extra={"ST": "mate"})),
    (0, dict(extra={"DF": "3"})), (9, dict(extra={"ST": "nomate", "YK": "none"})),
    (9, dict(band="yozume", extra={"ST": "nomate"}))])
def test_what_m19_was_not_trained_on_is_refused(ply, wrong):
    with pytest.raises(ValueError):
        G.make_condition(M19, ply, **wrong)


def test_the_subtracted_request_has_the_same_length_and_shape():
    for model in (M18, M19):
        condition = G.make_condition(model, 9, defenders=2, extra={"H": "1", "FIN": "3"})
        other, weight = G.subtracted_condition(model, condition, "yozume@1.5")
        assert weight == 1.5 and other[:2] == [condition[0], G.BANDS["yozume"]]
        words = {"YK": "yes", "T13": "2", "H": "1"}
        assert named(model, other) == (words if model is M18 else dict(words, ST="mate"))
        assert G.subtracted_condition(model, condition, "") == (None, 0.0)
        for bad in ("yozume", "nomate@1", "yozume@-1", "yozume@x"):
            with pytest.raises(ValueError):
                G.subtracted_condition(model, condition, bad)
    with pytest.raises(ValueError):
        G.subtracted_condition(M19, G.make_condition(M19, 0), "yozume@1")
    m17 = shape(G.EXTRA_CONDITIONS, (1, 3, 5))
    with pytest.raises(ValueError):
        G.subtracted_condition(m17, G.make_condition(m17, 3), "yozume@1")


def test_17_means_17_or_longer():
    assert sample.meets_ply(17, 17) and sample.meets_ply(23, 17) and not sample.meets_ply(15, 17)
    assert sample.meets_ply(9, 9) and not sample.meets_ply(11, 9)


def tiny_m19(folder):
    """A random one-layer model of M19's shape, as a weights folder."""
    import json
    import torch
    from safetensors.torch import save_file
    config = dict(vocab_size=G.N_DIAGRAM_IDS, seq_len=G.DIAGRAM_SLOTS, d_model=32, n_layers=1, n_heads=2, d_ff=64,
                  cond_plies=list(PLIES_M19), line_prefix=5,
                  extra_conds=[[n, len(v)] for n, v in G.EXTRA_CONDITIONS_M19])
    torch.manual_seed(0)
    model = G.TsumeGen(G.ModelConfig.from_json(dict(config)))
    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(folder / "model.safetensors"))
    (folder / "config.json").write_text(json.dumps(
        {"name": "tiny-m19", "modelConfig": config, "steps": 0, "parameters": 1}), encoding="utf-8")
    return folder


def test_subtraction_changes_the_output_and_no_mate_has_no_line(tmp_path):
    model, _ = G.load_model(tiny_m19(tmp_path / "w"))
    condition = G.make_condition(model, 9)
    plain = G.generate(model, condition, 4, 1, rounds=6)
    assert G.generate(model, condition, 4, 1, rounds=6, subtract="yozume@0") == plain
    assert G.generate(model, condition, 4, 1, rounds=6, subtract="yozume@3") != plain
    assert all(row["line"] is None for row in G.generate(model, G.make_condition(model, 0), 4, 1, rounds=6))


@pytest.mark.parametrize("request_, bound, goal", [
    (["--ply", "17", "--subtract", "yozume@1.5"], 25, "sound at the target length: 2"),
    (["--ply", "0"], 13, "no mate found within 13 plies: 0"),
    (["--ply", "9", "--cond", "ST=nomate"], 13, "no mate found within 13 plies: 0")])
def test_the_sample_takes_m19_requests(monkeypatch, tmp_path, capsys, request_, bound, goal):
    import json
    solver = tmp_path / "solver"
    solver.write_text("")
    seen = {}

    def judge(samples, args, _solver, first=0):
        seen.update(bound=args.max_ply, lines=[s["line"] for s in samples])
        return [dict(s, verdict="sound", reasons=[], matePly=n, mainLine=None)
                for s, n in zip(samples, (15, 17, 21))]

    monkeypatch.setattr(sample, "judge", judge)
    monkeypatch.setattr(G, "lf_stdout", lambda: None)
    sample.main(["--weights-dir", str(tiny_m19(tmp_path / "w")), "--solver", str(solver), "--count", "3",
                 "--rounds", "2", "--json"] + request_)
    out, err = capsys.readouterr()
    rows = [json.loads(t) for t in out.splitlines()]
    assert seen["bound"] == bound and goal in err
    assert rows[0]["targetPly"] == int(request_[1])
    assert rows[0].get("subtract") == ("yozume@1.5" if "--subtract" in request_ else None)
    if "no mate" in goal:
        assert seen["lines"] == [None] * 3
    else:
        monkeypatch.setattr(sample, "judge", judge)
        sample.main(["--weights-dir", str(tmp_path / "w"), "--solver", str(solver), "--count", "3",
                     "--rounds", "2"] + request_)
        text = capsys.readouterr().out
        assert "mate in 15 (target 17+)" in text and "mate in 21  " in text


def test_a_request_without_a_mate_counts_the_unmated(monkeypatch, tmp_path, capsys):
    solver = tmp_path / "solver"
    solver.write_text("")
    monkeypatch.setattr(sample, "run_stage", lambda _solver, args, records: [
        dict(r, rejection={"stage": "solve", "reasons": ["no_forced_mate_within_bound"]}) for r in records])
    monkeypatch.setattr(G, "lf_stdout", lambda: None)
    sample.main(["--weights-dir", str(tiny_m19(tmp_path / "w")), "--solver", str(solver), "--count", "3",
                 "--rounds", "2", "--ply", "0"])
    assert '{"rejected": 3}; no mate found within 13 plies: 3' in capsys.readouterr().err
