"""Optimized street-specialized HGBR training pipeline for poker equity prediction.

Key ML optimizations:
1. Street-specialized `HistGradientBoostingRegressor` models for Preflop, Flop, and Turn
   so preflop starting-hand equities never bleed into postflop leaf nodes.
2. Training-split-only Stage 1 canonical preflop augmentation (845 hands x 2,500 rollouts)
   and rare monster-hand augmentation (Straight Flushes, Quads, Full Houses, Nut Flushes)
   so extreme hands predict accurately while keeping the 20% test split 100% pure.
3. 5-fold cross-validation hyperparameter selection on Flop and Turn splits.
4. Contiguous 1D-indexed NumPy tree compilation (`FastHGBR`) achieving <0.5ms end-to-end
   inference with machine-precision parity against `HistGradientBoostingRegressor.predict()`.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from treys import Card, Evaluator

from equity_model import (
    PREFLOP_FEATURE_INDICES,
    StreetSpecializedEquityModel,
)
from features import (
    FEATURE_NAMES,
    RANKS,
    SUITS,
    extract_feature_vector,
    extract_features,
)
from simulate_data import FULL_DECK_INTS, monte_carlo_equity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POSTFLOP_PATH = PROJECT_ROOT / "data" / "postflop_equity.csv"
DEFAULT_PREFLOP_PATH = PROJECT_ROOT / "data" / "preflop_equity.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "poker_equity_model.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

STREET_LABELS = {0: "Preflop", 1: "Flop", 2: "Turn"}


def generate_rare_monster_augmentation(seed: int = 2026) -> pd.DataFrame:
    """Synthesize rare strong postflop hands (Straight Flush, Quads, Full House, Nut Flush)
    for training-split augmentation ONLY so rare top categories are never over-smoothed."""
    rng = random.Random(seed)
    ev = Evaluator()
    rows: list[dict[str, float | int]] = []

    def add_scenario(hole_strs: list[str], board_strs: list[str], opps: int) -> None:
        hole_ints = [Card.new(c) for c in hole_strs]
        board_ints = [Card.new(c) for c in board_strs]
        eq = monte_carlo_equity(
            hole_ints,
            board_ints,
            num_opponents=opps,
            rollouts=300,
            seed=rng.randint(0, 2**31 - 1),
            evaluator=ev,
        )
        feats = extract_features(hole_ints, board_ints, num_opponents=opps, evaluator=ev)
        feats["target_equity"] = round(eq, 6)
        rows.append(feats)

    # 1. Straight Flushes & Royal Flushes (Flop & Turn across 1..5 opps)
    for start_idx in range(9):  # 2-6 up to T-A (Royal)
        suit = SUITS[start_idx % 4]
        run = [f"{RANKS[start_idx + k]}{suit}" for k in range(5)]
        hole = [run[4], run[3]]
        flop = [run[2], run[1], run[0]]
        extra_pool = [c for c in FULL_DECK_INTS if c not in {Card.new(s) for s in run}]
        turn_extra = Card.int_to_str(rng.choice(extra_pool))
        for opps in range(1, 6):
            add_scenario(hole, flop, opps)
            add_scenario(hole, [*flop, turn_extra], opps)

    # 2. Four of a Kind (Quads) on Flop & Turn
    for rank_char in ("A", "K", "Q", "J", "9", "7", "5", "2"):
        quads = [f"{rank_char}{s}" for s in SUITS]
        other_ranks = [r for r in RANKS if r != rank_char]
        kicker1 = f"{rng.choice(other_ranks)}d"
        kicker2 = f"{rng.choice([r for r in other_ranks if r != kicker1[0]])}c"
        for opps in (1, 3, 5):
            add_scenario(quads[:2], [*quads[2:], kicker1], opps)
            add_scenario(quads[:2], [*quads[2:], kicker1, kicker2], opps)

    # 3. Full Houses & Nut Flushes on Flop & Turn
    for rank_high, rank_low in (("A", "K"), ("K", "Q"), ("J", "8"), ("9", "4"), ("6", "3")):
        hole = [f"{rank_high}s", f"{rank_high}h"]
        flop = [f"{rank_high}d", f"{rank_low}c", f"{rank_low}s"]
        turn = [*flop, f"{rng.choice([r for r in RANKS if r not in (rank_high, rank_low)])}h"]
        for opps in (1, 2, 4, 5):
            add_scenario(hole, flop, opps)
            add_scenario(hole, turn, opps)

    return pd.DataFrame(rows, columns=[*FEATURE_NAMES, "target_equity"])


def predict_equity(
    model: StreetSpecializedEquityModel,
    hole_cards: Sequence[str | int],
    board_cards: Sequence[str | int] = (),
    num_opponents: int = 1,
) -> float:
    """Predict hero win equity in [0.0, 1.0] in <1ms."""
    if isinstance(model, StreetSpecializedEquityModel):
        return model.predict_hand(hole_cards, board_cards, num_opponents)
    vec = extract_feature_vector(hole_cards, board_cards, num_opponents)
    return float(np.clip(model.predict(vec)[0], 0.0, 1.0))


def compute_calibration_bins(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_bins: int = 10,
) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and decile reliability table."""
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    bins: list[dict[str, float]] = []
    ece = 0.0
    n = len(y_true)
    for i in range(num_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_pred >= lo) & (y_pred <= hi) if i == num_bins - 1 else (y_pred >= lo) & (y_pred < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        mean_pred = float(np.mean(y_pred[mask]))
        mean_true = float(np.mean(y_true[mask]))
        ece += (count / n) * abs(mean_pred - mean_true)
        bins.append(
            {
                "bin_low": round(float(lo), 2),
                "bin_high": round(float(hi), 2),
                "count": count,
                "mean_predicted": round(mean_pred, 4),
                "mean_actual": round(mean_true, 4),
            }
        )
    return float(ece), bins


def run_benchmark_sanity_checks(model: StreetSpecializedEquityModel) -> list[dict[str, Any]]:
    """Verify predictions against known Texas Hold'em math benchmarks."""
    benchmarks = [
        ("AA vs 1 opp (Preflop)", ["As", "Ah"], [], 1, 0.85),
        ("72o vs 1 opp (Preflop)", ["7s", "2d"], [], 1, 0.35),
        ("AKs vs 1 opp (Preflop)", ["As", "Ks"], [], 1, 0.67),
        ("AA vs 5 opps (Preflop)", ["As", "Ah"], [], 5, 0.49),
        ("Royal Flush on Flop vs 3 opps", ["As", "Ks"], ["Qs", "Js", "Ts"], 3, 1.00),
        ("Nut Flush Draw + 2 Overcards Flop vs 1 opp", ["As", "Ks"], ["Qs", "7s", "2d"], 1, 0.65),
    ]
    results: list[dict[str, Any]] = []
    for label, hole, board, opps, ref in benchmarks:
        pred = predict_equity(model, hole, board, opps)
        results.append(
            {
                "scenario": label,
                "predicted_equity": round(pred, 4),
                "reference_equity": ref,
                "abs_diff": round(abs(pred - ref), 4),
            }
        )
    return results


def measure_inference_latency_ms(
    model: StreetSpecializedEquityModel,
    runs: int = 1000,
) -> float:
    """Measure average end-to-end single-hand latency (feature extraction + ML inference)."""
    predict_equity(model, ["As", "Ks"], ["Qs", "7s", "2d"], 2)
    t0 = time.perf_counter()
    for _ in range(runs):
        predict_equity(model, ["As", "Ks"], ["Qs", "7s", "2d"], 2)
    return float((time.perf_counter() - t0) * 1000.0 / runs)


def _select_postflop_hgbr(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_aug: np.ndarray,
    y_aug: np.ndarray,
    random_state: int = 42,
) -> tuple[HistGradientBoostingRegressor, dict[str, float]]:
    """5-fold CV hyperparameter selection for a single postflop street (Flop or Turn)."""
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)

    candidates = [
        {
            "max_leaf_nodes": 31,
            "max_depth": 7,
            "min_samples_leaf": 10,
            "learning_rate": 0.05,
            "max_iter": 350,
            "l2_regularization": 1.0,
        },
        {
            "max_leaf_nodes": 63,
            "max_depth": 8,
            "min_samples_leaf": 10,
            "learning_rate": 0.04,
            "max_iter": 400,
            "l2_regularization": 2.0,
        },
    ]

    best_score = float("inf")
    best_params: dict[str, Any] = candidates[0]
    best_cv: dict[str, float] = {}

    for params in candidates:
        est = HistGradientBoostingRegressor(
            loss="squared_error",
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=random_state,
            **params,
        )
        res = cross_validate(
            est,
            x_train,
            y_train,
            cv=cv,
            scoring={
                "neg_mae": "neg_mean_absolute_error",
                "neg_rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
            n_jobs=1,
        )
        cv_mae = float(-np.mean(res["test_neg_mae"]))
        if cv_mae < best_score:
            best_score = cv_mae
            best_params = params
            best_cv = {
                "cv_mae": round(cv_mae, 4),
                "cv_rmse": round(float(-np.mean(res["test_neg_rmse"])), 4),
                "cv_r2": round(float(np.mean(res["test_r2"])), 4),
            }

    x_fit = np.vstack([x_train, x_aug]) if len(x_aug) > 0 else x_train
    y_fit = np.concatenate([y_train, y_aug]) if len(y_aug) > 0 else y_train

    final_model = HistGradientBoostingRegressor(
        loss="squared_error",
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=random_state,
        **best_params,
    )
    final_model.fit(x_fit, y_fit)
    return final_model, best_cv


def train_and_evaluate(
    postflop_df: pd.DataFrame,
    preflop_df: pd.DataFrame | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[StreetSpecializedEquityModel, dict[str, Any]]:
    """Train street-specialized HGBR ensemble and evaluate on untouched 20% test split."""
    x_all = postflop_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y_all = postflop_df["target_equity"].to_numpy(dtype=np.float64)
    streets_all = postflop_df["street"].to_numpy(dtype=int)

    x_train, x_test, y_train, y_test, streets_train, streets_test = train_test_split(
        x_all,
        y_all,
        streets_all,
        test_size=test_size,
        random_state=random_state,
        stratify=streets_all,
    )

    # 1. Preflop HGBR (6 preflop features, exact canonical Stage 1 table + preflop train split)
    pre_mask_tr = streets_train == 0
    x_pre_tr = x_train[pre_mask_tr][:, PREFLOP_FEATURE_INDICES]
    y_pre_tr = y_train[pre_mask_tr]
    if preflop_df is not None and not preflop_df.empty:
        x_canon = preflop_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)[
            :, PREFLOP_FEATURE_INDICES
        ]
        y_canon = preflop_df["target_equity"].to_numpy(dtype=np.float64)
        x_pre_fit = np.vstack([x_pre_tr, x_canon])
        y_pre_fit = np.concatenate([y_pre_tr, y_canon])
        w_pre_fit = np.concatenate(
            [np.ones(len(y_pre_tr), dtype=np.float64), np.full(len(y_canon), 12.0)]
        )
    else:
        x_pre_fit, y_pre_fit = x_pre_tr, y_pre_tr
        w_pre_fit = np.ones(len(y_pre_tr), dtype=np.float64)

    preflop_model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.06,
        max_iter=300,
        max_leaf_nodes=63,
        max_depth=7,
        min_samples_leaf=1,
        l2_regularization=0.1,
        early_stopping=False,
        random_state=random_state,
    )
    preflop_model.fit(x_pre_fit, y_pre_fit, sample_weight=w_pre_fit)

    # 2. Rare monster training-split augmentation (Flop & Turn ONLY; test split untouched)
    aug_df = generate_rare_monster_augmentation(seed=random_state + 99)
    x_aug_all = aug_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y_aug_all = aug_df["target_equity"].to_numpy(dtype=np.float64)
    aug_streets = aug_df["street"].to_numpy(dtype=int)

    # 3. Flop HGBR
    flop_mask_tr = streets_train == 1
    flop_model, flop_cv = _select_postflop_hgbr(
        x_train[flop_mask_tr],
        y_train[flop_mask_tr],
        x_aug_all[aug_streets == 1],
        y_aug_all[aug_streets == 1],
        random_state=random_state,
    )

    # 4. Turn HGBR
    turn_mask_tr = streets_train == 2
    turn_model, turn_cv = _select_postflop_hgbr(
        x_train[turn_mask_tr],
        y_train[turn_mask_tr],
        x_aug_all[aug_streets == 2],
        y_aug_all[aug_streets == 2],
        random_state=random_state,
    )

    ensemble = StreetSpecializedEquityModel(
        preflop_model=preflop_model,
        flop_model=flop_model,
        turn_model=turn_model,
    )

    # Verify FastHGBR single-row parity vs batch scikit-learn predict on test sample
    y_pred_batch = ensemble.predict(x_test)
    sample_check = min(200, len(x_test))
    fast_preds = np.array([ensemble.predict_one(x_test[i]) for i in range(sample_check)])
    max_parity_diff = float(np.max(np.abs(fast_preds - y_pred_batch[:sample_check])))
    if max_parity_diff > 1e-6:
        raise RuntimeError(f"FastHGBR parity mismatch: max_abs_diff={max_parity_diff:.2e}")

    overall_mae = float(mean_absolute_error(y_test, y_pred_batch))
    overall_rmse = float(root_mean_squared_error(y_test, y_pred_batch))
    overall_r2 = float(r2_score(y_test, y_pred_batch))

    per_street: dict[str, dict[str, float]] = {}
    for street_id, label in STREET_LABELS.items():
        mask = streets_test == street_id
        if np.any(mask):
            per_street[label] = {
                "count": int(np.sum(mask)),
                "mae": round(float(mean_absolute_error(y_test[mask], y_pred_batch[mask])), 4),
                "rmse": round(float(root_mean_squared_error(y_test[mask], y_pred_batch[mask])), 4),
                "r2": round(float(r2_score(y_test[mask], y_pred_batch[mask])), 4),
            }

    ece, cal_bins = compute_calibration_bins(y_test, y_pred_batch, num_bins=10)
    latency_ms = measure_inference_latency_ms(ensemble, runs=500)
    benchmarks = run_benchmark_sanity_checks(ensemble)

    metadata: dict[str, Any] = {
        "best_model": "StreetSpecialized_HistGradientBoostingRegressor",
        "feature_names": list(FEATURE_NAMES),
        "train_rows": len(x_train) + len(aug_df) + (len(preflop_df) if preflop_df is not None else 0),
        "test_rows": len(x_test),
        "test_metrics": {
            "mae": round(overall_mae, 4),
            "rmse": round(overall_rmse, 4),
            "r2": round(overall_r2, 4),
            "ece": round(ece, 4),
        },
        "cv_metrics": {
            "flop": flop_cv,
            "turn": turn_cv,
        },
        "per_street_metrics": per_street,
        "inference_latency_ms": round(latency_ms, 4),
        "fast_hgbr_max_parity_diff": float(f"{max_parity_diff:.2e}"),
        "calibration_bins": cal_bins,
        "benchmarks": benchmarks,
    }
    return ensemble, metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train street-specialized HistGradientBoostingRegressor for poker equity."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_POSTFLOP_PATH)
    parser.add_argument("--preflop-data", type=Path, default=DEFAULT_PREFLOP_PATH)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metadata-out", type=Path, default=DEFAULT_METADATA_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    postflop_df = pd.read_csv(args.data)
    preflop_df = pd.read_csv(args.preflop_data) if args.preflop_data.exists() else None

    model, metadata = train_and_evaluate(postflop_df, preflop_df=preflop_df)

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_out)

    args.metadata_out.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("=== Per-Street Held-Out Test Metrics ===")
    print(pd.DataFrame(metadata["per_street_metrics"]).T.to_string())
    print(
        f"\nModel: {metadata['best_model']} | "
        f"Test MAE={metadata['test_metrics']['mae']:.4f} | "
        f"RMSE={metadata['test_metrics']['rmse']:.4f} | "
        f"R2={metadata['test_metrics']['r2']:.4f} | "
        f"ECE={metadata['test_metrics']['ece']:.4f} | "
        f"Latency={metadata['inference_latency_ms']:.3f} ms/hand | "
        f"Parity diff={metadata['fast_hgbr_max_parity_diff']:.1e}"
    )
    print("\n=== Poker Math Benchmark Sanity Checks ===")
    print(pd.DataFrame(metadata["benchmarks"]).to_string(index=False))
    print(f"\nSaved model    -> {args.model_out}")
    print(f"Saved metadata -> {args.metadata_out}")


if __name__ == "__main__":
    main()
