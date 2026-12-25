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
