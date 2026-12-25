# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""judge/: the rules without the engine, and eleven known verdicts with it.

    python -m pytest tests                      # the engine test is skipped without $TSUME_KH
"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "judge"))

import engine  # noqa: E402
import judge  # noqa: E402
import reducer  # noqa: E402
import rule_cap  # noqa: E402
import rule_g  # noqa: E402
import run_judge  # noqa: E402
import sfen as sf  # noqa: E402

#: (sfen, status, reasons, mate length, minimality, pieces removed), asked for 9 plies.
KNOWN = [
    ("7k1/9/9/5S3/8N/5S3/7+PL/9/9 b SG17p3l3ns3g2b2r 1",
     "sound", [], 9, "minimal", 0),
    ("9/9/5+BS2/5+Lg2/6k2/9/9/6G2/8L b 18p2l4n3s2gb2r 1",
     "sound", [], 9, "minimal", 0),
    ("9/9/9/9/5+B2k/9/8P/9/8L b GS2rb3g3s4n3l17p 1",
     "sound", [], 9, "minimal", 0),
    ("9/9/9/9/9/4+R4/5G1GS/7Sk/9 b r2b2g2s4n4l18p 1",
     "sound", [], 9, "minimal", 0),
    ("2G6/3PB4/4kg3/2G2gL2/5L3/4N4/9/9/9 b 2rb4s3n2l17p 1",
     "sound", [], 9, "minimal", 0),
    ("6S1k/7P1/6spg/6P2/9/9/9/9/9 b GS2r2b2gs4n4l15p 1",
     "sound", [], 9, "minimal", 0),
    ("9/9/9/9/9/9/5+SR+LS/9/6+bSk b rb4gs4n3l18p 1",
     "sound", [], 9, "reducible", 1),
    ("8g/5Sgk1/5G2p/8s/7P1/9/9/9/9 b GS2r2bs4n4l16p 1",
     "yozume", ["koma_amari", "yozume_in_main_line"], 9, None, None),
    ("5g2b/6k2/3+P1pp2/5g3/6N+R1/9/9/9/9 b Grbg4s3n4l15p 1",
     "nomate", ["no_forced_mate_within_bound"], None, None, None),
    ("9/5skg1/4+P2pP/5B3/9/9/9/9/9 b S2rb3g2s4n4l15p 1",
     "nomate", ["no_forced_mate_within_bound"], None, None, None),
    ("9/5B1s1/2+B1gk1+P1/5s3/5G3/5N3/9/9/9 b G2rg2s3n4l17p 1",
     "nomate", ["target_mate_ply_changed"], 7, None, None),
]


def test_play_keeps_the_pieces():
    pos = sf.Pos.parse("4k4/9/4P4/9/9/9/9/9/9 b G 1")
    after = pos.play("G*5b")
    assert after.sfen() == "4k4/4G4/4P4/9/9/9/9/9/9 w - 2"
    assert after.play("5a5b").hand_of("w") == {"G": 1}


def test_invalid_diagrams_are_named():
    assert judge.invalid_reasons("4k4/9/4P4/9/9/9/9/9/4K4 b G 1") == ["attacker_king_present"]
    assert judge.invalid_reasons("4k4/4G4/9/9/9/9/9/9/9 b G 1") == ["defender_already_checked"]
    assert judge.invalid_reasons("4k4/9/4P4/9/9/9/9/9/9 b G 1") == []


def test_a_cut_off_answer_is_not_a_no():
    assert engine.refuted({"verdict": "nomate"})
    assert not engine.refuted({"verdict": "nomate", "depthCutoff": True})
    assert not engine.refuted({"verdict": "unknown"})
    assert judge.listing({"refuted": [{"move": "7g7f", "depthCutoff": True}]})["7g7f"][0] == "unknown"


def test_status():
    assert judge.status_of([]) == "sound"
    assert judge.status_of(["rule_g_budget_exhausted"]) == "unknown"
    assert judge.status_of(["koma_amari", "yozume_in_main_line"]) == "yozume"
    assert judge.status_of(["target_mate_ply_changed"]) == "nomate"


def test_cap_and_removals():
    assert rule_cap.bound_after_check(9, 0) == 44 and rule_cap.effective_cap(51) == 51
    pos = rule_g.normalize(sf.Pos.parse("4k4/9/4P4/9/9/9/9/9/9 b G 1"), "b")
    moves = reducer.candidates(pos, "b")
    assert [kind for kind, _ in moves] == ["board", "hand"]
    trial, removed = reducer.apply_candidate(pos, moves[0], "b")
    assert removed["piece"] == "bP" and trial.hands["p"] == 18


def test_another_kh_build_is_refused(tmp_path):
    other = tmp_path / "kh"
    other.write_bytes(b"not KomoringHeights")
    with pytest.raises(SystemExit):
        engine.check_binary(str(other))
    assert len(engine.check_binary(str(other), allow_other=True)) == 64


@pytest.mark.skipif(not os.environ.get("TSUME_KH"), reason="TSUME_KH does not name a KomoringHeights executable")
def test_known_verdicts():
    exe = engine.find_binary()
    cfg = judge.Config(exe=exe, kh_sha256=engine.check_binary(exe))
    rows = [{"id": i, "sfen": k[0], "matePly": 9} for i, k in enumerate(KNOWN)]
    for rec, want in zip(run_judge.judge_rows(cfg, rows, 2), KNOWN):
        found = rec["minimality"] or {}
        removed = len(found.get("removed") or []) if found else None
        assert (rec["sfen"], rec["status"], sorted(rec["reasons"]), rec["len"], found.get("minimality"),
                removed) == want
