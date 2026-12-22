"""Unit, latency, parity, and benchmark tests for the EV engine and poker equity model."""

import json
from itertools import pairwise
from pathlib import Path

import joblib
import numpy as np
import pytest

from ev_engine import calculate_ev_call, calculate_pot_odds, recommend_action
from features import extract_feature_vector
from train_model import (
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    measure_inference_latency_ms,
    predict_equity,
)


def test_ev_math_exact_values() -> None:
    assert calculate_pot_odds(100.0, 50.0) == pytest.approx(1.0 / 3.0)
    assert calculate_ev_call(0.50, 100.0, 50.0) == pytest.approx(25.0)
    assert calculate_ev_call(0.20, 100.0, 50.0) == pytest.approx(-20.0)


def test_action_recommendation_decision_boundaries() -> None:
    fold = recommend_action(equity=0.20, pot_size=100.0, call_amount=50.0)
    assert fold.action == "FOLD"
    assert fold.ev_call < 0.0

    call = recommend_action(equity=0.42, pot_size=100.0, call_amount=50.0)
    assert call.action == "CALL"
    assert call.ev_call > 0.0

    raise_dec = recommend_action(equity=0.65, pot_size=100.0, call_amount=50.0)
    assert raise_dec.action == "RAISE"
    assert raise_dec.suggested_raise is not None and raise_dec.suggested_raise > 50.0

    assert recommend_action(equity=0.45, pot_size=80.0, call_amount=0.0).action == "CHECK"
    assert recommend_action(equity=0.72, pot_size=80.0, call_amount=0.0).action == "BET / RAISE"


def test_trained_model_accuracy_benchmarks_latency_and_monotonicity() -> None:
    assert Path(DEFAULT_MODEL_PATH).exists(), "Run src/train_model.py first."
    assert Path(DEFAULT_METADATA_PATH).exists(), "Run src/train_model.py first."

    model = joblib.load(DEFAULT_MODEL_PATH)
    metadata = json.loads(Path(DEFAULT_METADATA_PATH).read_text(encoding="utf-8"))

    # Blueprint target: MAE < 0.04 and inference < 1.0 ms
    assert metadata["test_metrics"]["mae"] < 0.035
    assert metadata["test_metrics"]["r2"] > 0.96
    assert measure_inference_latency_ms(model, runs=300) < 1.0

    # FastHGBR numerical parity vs batch scikit-learn predict
    for hole, board, opps in (
        (["As", "Ah"], [], 1),
        (["As", "Ks"], ["Qs", "7s", "2d"], 2),
        (["Jh", "Td"], ["9c", "8s", "2h", "Kd"], 3),
    ):
        vec = extract_feature_vector(hole, board, opps)
        batch_val = float(model.predict(np.vstack([vec, vec]))[0])
        single_val = model.predict_one(vec[0])
        assert single_val == pytest.approx(batch_val, abs=1e-6)

    # Blueprint benchmarks: AA vs 1 opp ~85%, 72o vs 1 opp ~35%, AKs ~67%, Royal Flush ~100%
    aa_1 = predict_equity(model, ["As", "Ah"], [], num_opponents=1)
    seven_two_1 = predict_equity(model, ["7s", "2d"], [], num_opponents=1)
    aks_1 = predict_equity(model, ["As", "Ks"], [], num_opponents=1)
    aa_5 = predict_equity(model, ["As", "Ah"], [], num_opponents=5)
    royal = predict_equity(model, ["As", "Ks"], ["Qs", "Js", "Ts"], num_opponents=3)

    assert 0.82 <= aa_1 <= 0.88
    assert 0.31 <= seven_two_1 <= 0.39
    assert 0.63 <= aks_1 <= 0.71
    assert 0.45 <= aa_5 <= 0.54
    assert royal >= 0.96

    # Strict monotonicity as opponent count increases (1 -> 5)
    aa_by_opps = [predict_equity(model, ["As", "Ah"], [], num_opponents=k) for k in range(1, 6)]
    for earlier, later in pairwise(aa_by_opps):
        assert earlier >= later - 1e-9
