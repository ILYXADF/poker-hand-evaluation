"""Street-specialized HistGradientBoostingRegressor ensemble with <1ms NumPy inference.

Compiles scikit-learn's `HistGradientBoostingRegressor` trees into contiguous 1D flat NumPy
arrays so single-hand inference traverses all trees simultaneously in ~0.1 ms with
machine-precision numerical parity against `HistGradientBoostingRegressor.predict()`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from features import FEATURE_NAMES, extract_feature_vector

PREFLOP_FEATURE_INDICES: tuple[int, ...] = tuple(
    FEATURE_NAMES.index(name)
    for name in (
        "high_rank",
        "low_rank",
        "is_pair",
        "is_suited",
        "card_gap",
        "num_opponents",
    )
)
STREET_FEATURE_INDEX: int = FEATURE_NAMES.index("street")


class FastHGBR:
    """Vectorized 1D-indexed NumPy tree evaluator for a fitted HistGradientBoostingRegressor."""

    def __init__(
        self,
        model: HistGradientBoostingRegressor,
        feature_indices: Sequence[int] | None = None,
    ) -> None:
        self.baseline: float = float(np.asarray(model._baseline_prediction).ravel()[0])
        self.feature_indices: np.ndarray | None = (
            np.asarray(feature_indices, dtype=np.intp) if feature_indices is not None else None
        )

        predictors = [stage[0] for stage in model._predictors]
        lengths = [len(p.nodes) for p in predictors]
        total_nodes = sum(lengths)

        offsets = np.zeros(len(predictors), dtype=np.intp)
        feature_idx = np.zeros(total_nodes, dtype=np.intp)
        threshold = np.zeros(total_nodes, dtype=np.float64)
        left = np.zeros(total_nodes, dtype=np.intp)
        right = np.zeros(total_nodes, dtype=np.intp)
        value = np.zeros(total_nodes, dtype=np.float64)
        is_leaf = np.ones(total_nodes, dtype=bool)

        cursor = 0
        max_depth = 0
        for t_idx, pred in enumerate(predictors):
            nodes = pred.nodes
            k = len(nodes)
            offsets[t_idx] = cursor
            sl = slice(cursor, cursor + k)
            feature_idx[sl] = np.maximum(nodes["feature_idx"], 0)
            threshold[sl] = nodes["num_threshold"]
            left[sl] = cursor + nodes["left"].astype(np.intp)
            right[sl] = cursor + nodes["right"].astype(np.intp)
            value[sl] = nodes["value"]
            leaf_flags = nodes["is_leaf"].astype(bool)
            is_leaf[sl] = leaf_flags
            # Make leaf nodes self-loop so traversal needs no extra mask branch
            leaf_positions = np.flatnonzero(leaf_flags) + cursor
            left[leaf_positions] = leaf_positions
            right[leaf_positions] = leaf_positions

            depth = int(np.max(nodes["depth"]))
            max_depth = max(max_depth, depth)
            cursor += k

        self.root_indices = offsets
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.max_depth = max_depth

    def predict_row(self, full_row: np.ndarray) -> float:
        """Evaluate all boosted trees simultaneously for a single 1D feature vector."""
        x = full_row[self.feature_indices] if self.feature_indices is not None else full_row
        idx = self.root_indices
        feat_idx = self.feature_idx
        threshold = self.threshold
        left = self.left
        right = self.right

        for _ in range(self.max_depth):
            idx = np.where(x[feat_idx[idx]] <= threshold[idx], left[idx], right[idx])

        return float(self.baseline + self.value[idx].sum())


class StreetSpecializedEquityModel:
    """Routes Preflop, Flop, and Turn hands to specialized HGBR sub-models."""

    def __init__(
        self,
        preflop_model: HistGradientBoostingRegressor,
        flop_model: HistGradientBoostingRegressor,
        turn_model: HistGradientBoostingRegressor,
    ) -> None:
        self.preflop_model = preflop_model
        self.flop_model = flop_model
        self.turn_model = turn_model

        self._fast_models: dict[int, FastHGBR] = {
            0: FastHGBR(preflop_model, feature_indices=PREFLOP_FEATURE_INDICES),
            1: FastHGBR(flop_model),
            2: FastHGBR(turn_model),
        }

    def predict_one(self, full_row: np.ndarray) -> float:
        """Sub-millisecond clipped equity prediction for a single 1D feature vector."""
        street = int(full_row[STREET_FEATURE_INDEX])
        fast_model = self._fast_models.get(street, self._fast_models[2])
        raw_pred = fast_model.predict_row(full_row)
        return float(np.clip(raw_pred, 0.0, 1.0))

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict clipped equities in [0.0, 1.0] for single-row or batch inputs."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            return np.array([self.predict_one(arr)], dtype=np.float64)
        if len(arr) == 1:
            return np.array([self.predict_one(arr[0])], dtype=np.float64)

        preds = np.empty(len(arr), dtype=np.float64)
        streets = arr[:, STREET_FEATURE_INDEX].astype(int)

        pre_mask = streets == 0
        if np.any(pre_mask):
            preds[pre_mask] = self.preflop_model.predict(
                arr[pre_mask][:, PREFLOP_FEATURE_INDICES]
            )

        flop_mask = streets == 1
        if np.any(flop_mask):
            preds[flop_mask] = self.flop_model.predict(arr[flop_mask])

        turn_mask = (streets != 0) & (streets != 1)
        if np.any(turn_mask):
            preds[turn_mask] = self.turn_model.predict(arr[turn_mask])

        return np.clip(preds, 0.0, 1.0)

    def predict_hand(
        self,
        hole_cards: Sequence[str | int],
        board_cards: Sequence[str | int] = (),
        num_opponents: int = 1,
    ) -> float:
        """Convenience <1ms end-to-end inference from card strings to equity."""
        vec = extract_feature_vector(hole_cards, board_cards, num_opponents)
        return self.predict_one(vec[0])
