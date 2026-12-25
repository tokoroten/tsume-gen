# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""training/: the pre-training runs, resumes and writes weights the generator reads; the RL decode, reward and
update.  A tiny model on the CPU, no download.

    python -m pytest tests
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / x) for x in ("training", "generator", "examples", "judge")]

import board_distance  # noqa: E402
import generate_min as G  # noqa: E402
import pretrain  # noqa: E402
import rl  # noqa: E402
import rl_decode as D  # noqa: E402
import rl_reward as R  # noqa: E402
import rl_update as U  # noqa: E402
import rl_words as W  # noqa: E402

ROWS = [("%dk%d/9/%dP%d/9/9/9/9/9/9 b G 1" % (f, 8 - f, f, 8 - f), ["G*%db" % (9 - f)]) for f in range(1, 8)] + [
    ("9/5+R3/7k1/5+R3/9/9/9/9/9 b 2b4g4s4n4l18p 1", ["4b2b", "2c1c", "4d2d"]),
    ("9/9/9/3+R5/9/9/9/4k4/6G2 b Gr2b2g4s4n4l18p 1", ["G*4h", "5h5i", "3i4i"])]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    with open(folder / "rows.jsonl", "w", encoding="utf-8") as f:
        for i, (sfen, line) in enumerate(ROWS * 6):
            f.write(json.dumps({"sfen": sfen, "solution": line, "matePly": len(line), "band": "sound",
                                "split": "valid" if i % 9 > 6 and i < 18 else "train", "drawWeight": 1.0,
                                "m18Cell": "c%d" % len(line), "m18Perfect": i % 5 == 0}) + "\n")
    np.save(folder / "labels.npy", np.full((len(ROWS) * 6, 20), -1, np.int8))
    return folder


def train(data, out, *more):
    args = ["--run", "m18-sft-small-k3-d2a", "--rows", data / "rows.jsonl", "--labels", data / "labels.npy",
            "--out", out, "--device", "cpu", "--d-model", 32, "--layers", 2, "--heads", 2, "--d-ff", 48,
            "--batch", 16, "--micro-batch", 8, "--lr", 1e-3, "--warmup", 2, "--decay-start", 4, "--decay-steps", 2,
            "--save-every", 3, "--snapshot-every", 3, "--eval-every", 3]
    assert pretrain.main([str(x) for x in args + list(more)]) == 0
    return out


@pytest.fixture(scope="module")
def weights(data, tmp_path_factory):
    return train(data, tmp_path_factory.mktemp("run"))


def test_resume_goes_on_as_if_never_stopped(data, weights, tmp_path):
    again = train(data, tmp_path, "--resume", weights / "s3.pt")
    for name in ("final", "final-ema"):
        assert (weights / name / "model.safetensors").read_bytes() == (again / name / "model.safetensors").read_bytes()


def test_the_generator_reads_the_weights(weights):
    model, meta = G.load_model(weights / "final-ema")
    boards = G.generate(model, G.make_condition(model, 3), 2, seed=1)
    assert len(boards) == 2 and meta["steps"] == 6


def test_the_published_names_are_recipes():
    late = pretrain.recipe("m18-sft-large-k5-d2b")
    assert (late["moves"], late["micro_batch"], late["decay_start"], late["decay_steps"]) == (5, 256, 120000, 30000)
    assert pretrain.recipe("sft-medium")["m18"] is False and pretrain.recipe("m18-sft-small-r9-d2a")["registers"]
    with pytest.raises(SystemExit):
        pretrain.recipe("m18-sft-huge-k3-d2a")


@pytest.fixture(scope="module")
def policy(weights):
    return G.load_model(weights / "final")[0]


def boards_of(model, n=12):
    wanted = [{"name": "F3-none", "ply": 3, "words": {}, "count": n}, {"name": "F1-FIN3", "ply": 1,
                                                                         "words": {"FIN": "3"}, "count": n}]
    return rl.generate(model, wanted, seed=5, chunk=8, bf16=False), wanted


def test_the_replay_gives_the_probability_of_the_decode(policy):
    boards, _ = boards_of(policy)
    batch = U.Batch(boards, torch.device("cpu"))
    again = D.replay(policy, batch.take(range(24)), D.immobile_ban("cpu"), False)
    assert np.abs(again.numpy() - boards["logp"]).max() < 1e-4
    assert (boards["tokens"][:, :81] == G.KING_ID).sum(axis=1).tolist() == [1] * 24
    assert not (boards["tokens"] == G.MASK_ID).any()


def test_an_update_makes_a_rewarded_board_likelier(policy):
    boards, _ = boards_of(policy)
    model, batch = U.frozen(policy).requires_grad_(True), U.Batch(boards, torch.device("cpu"))
    adv = np.full(24, -1 / 23, np.float32)
    adv[3] = 1.0
    arm = {"adv": adv, "lw": np.ones(24, np.float32), "sel": np.ones(24, bool), "kept": np.ones(24, bool), "norm": 24.0}
    record = U.update_with_halving(model, policy, batch, arm, {"lr": 1e-3, "micro": 8, "probe": 8, "kl_stop": 1.0,
                                                               "clip_stop": 1.0}, seed=1, log=lambda s: None)
    before, after = (D.replay(m, batch.take([3]), D.immobile_ban("cpu"), False).sum() for m in (policy, model))
    assert record["accepted"] == 8 and after > before and 0 < record["kl"]["ref"] < 0.1
    # a step over the line is taken back, three times
    model = U.frozen(policy).requires_grad_(True)
    record = U.update_with_halving(model, policy, batch, arm, {"lr": 1e-3, "micro": 8, "probe": 8, "kl_stop": 0.0},
                                   seed=1, log=lambda s: None)
    assert len(record["tries"]) == 3 and record["accepted"] == 0
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), policy.state_dict().values()))


def judged(status, length, reasons=(), minimality=None):
    return {"status": status, "reasons": list(reasons), "len": length, "ruleB": {}, "mainLine": ["G*5b"],
            "minimality": minimality and {"minimality": minimality}, "solution": None}


def test_reward():
    cases = [(judged("sound", 5, (), "minimal"), 1.0), (judged("sound", 7, (), "minimal"), 0.0),
             (judged("sound", 5, (), "reducible"), 0.0), (judged("yozume", 5, ["yozume_in_main_line"]), 0.0),
             (judged("yozume", 5, ["yozume_in_main_line", "rule_g_budget_exhausted"]), None), (None, None),
             (judged("sound", 5, (), "unknown"), None)]
    for record, want in cases:
        kind, length = R.outcome(record)
        assert R.reward(kind, length, 5, True) == want
    assert R.reward("minimal", 5, 5, False) == 0.0


def test_advantages_and_balance():
    adv, w = R.leave_one_out(["a", "a", "b", "c"], [1.0, 1.0, 0.0, 0.5])
    assert adv == [0.75, 0.75, -0.75, 0.0] and w == [0.5, 0.5, 1.0, 1.0]
    plies = np.array([3, 3, 5, 7])
    lw = R.balance(np.ones(4), np.array([4.0, 4.0, 2.0, 0.1]), plies, cap=4.0)
    assert lw[3] == pytest.approx(0.4) and lw[:2].sum() == pytest.approx(lw[2]) and lw.sum() == pytest.approx(10.1)


def test_a_repeated_puzzle_earns_less():
    row = {"hash": "a", "sfen": ROWS[0][0], "tail": "t", "family": None, "raw": 1.0}
    decay = R.Decay()
    assert decay.factor(row) == 1.0
    decay.add([row])
    decay = R.Decay(json.loads(json.dumps(decay.state())))
    assert decay.factor(row) == 0.0
    assert decay.factor(dict(row, hash="b")) == pytest.approx(0.5 ** 0.5)
    assert decay.factor(dict(row, hash="b", tail="u", sfen=ROWS[-1][0])) == 1.0


def test_board_distance_sees_the_mirror_image():
    leaders = board_distance.Leaders()
    assert leaders.add("9/9/5k3/9/5PG2/9/9/9/9 b G 1") == 0
    assert leaders.add("9/9/3k5/9/2GP5/9/9/9/9 b G 1") == 0
    assert leaders.add("9/9/3k5/9/2GP1RR2/9/9/9/9 b B 1") == 1
    assert leaders.count("9/9/5k3/9/5P3/9/9/9/9 b G 1") == 2


def test_words_and_keys():
    words = W.board_words(ROWS[-1][0], ROWS[-1][1], 3, None)
    assert words["T13"] == "0" and words["FIN"] == "4"
    line = ["7g7f", "3c3d", "G*4h", "5h5i", "3f4g+"]
    assert W.tail_key(line) == W.tail_key([W.mirror_move(m) for m in line])


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")
def test_techniques():
    found = W.run_tesuji([(0, *ROWS[-1])])
    assert W.tesuji_words(found[0], 3)["T2"] in ("no", "yes")


SOLVER = Path(os.environ.get("TSUME_SOLVER_BIN") or ROOT / "solver" / "target" / "release" / (
    "tsume-solver.exe" if os.name == "nt" else "tsume-solver"))


@pytest.mark.skipif(not (os.environ.get("TSUME_KH") and SOLVER.is_file() and shutil.which("node")),
                    reason="needs TSUME_KH, the built solver and Node.js")
def test_two_rounds_of_rl(data, tmp_path, monkeypatch):
    base = train(data, tmp_path / "base", "--run", "m18-sft-small-k5-d2a") / "final-ema"
    np.save(tmp_path / "known.npy", np.array([1, 2], np.uint64))
    monkeypatch.setattr(rl, "LENGTHS", (3, 5))
    monkeypatch.setattr(rl, "WORDS", rl.WORDS[:2])
    args = ["run", "--arm", "A", "--base", base, "--known", tmp_path / "known.npy", "--out", tmp_path / "rl",
            "--rounds", 2, "--boards", 4, "--device", "cpu", "--micro-batch", 8, "--workers", 2, "--solver", SOLVER]
    assert rl.main([str(x) for x in args]) == 0
    model, meta = G.load_model(tmp_path / "rl" / "i02" / "weights")
    assert meta["rl"] == {"arm": "A", "seed": 1, "round": 2}
    assert len(rl.read_lines(tmp_path / "rl" / "i02" / "rows.jsonl")) == 16
