"""Lightweight FastAPI backend for Vercel deployment of Poker Hand Strength & EV Predictor.

Uses pure NumPy inference over the compiled FastHGBR trees (`models/fast_equity_model.npz`)
and `treys` for real Monte Carlo showdown rollout animation frames—zero scikit-learn or
pandas overhead, sub-millisecond inference, and well within Vercel's serverless bundle limit.
"""

from __future__ import annotations

import json
import random
import sys
import time
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from treys import Deck, Evaluator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ev_engine import recommend_action  # noqa: E402
from features import (  # noqa: E402
    ALL_CARDS,
    FEATURE_NAMES,
    card_to_str,
    describe_hand,
    extract_feature_vector,
    validate_cards,
)

STREET_FEATURE_INDEX = FEATURE_NAMES.index("street")
FAST_MODEL_PATH = PROJECT_ROOT / "models" / "fast_equity_model.npz"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
FULL_DECK_INTS: tuple[int, ...] = tuple(Deck.GetFullDeck())

PRESETS: dict[str, dict[str, Any]] = {
    "Pocket Aces (Preflop)": {
        "hero1": "As",
        "hero2": "Ah",
        "street": 0,
        "flop": ["Qs", "7s", "2d"],
        "turn": "Kc",
        "opps": 1,
        "pot": 100.0,
        "call": 40.0,
    },
    "Nut Flush Draw + Overcards (Flop)": {
        "hero1": "As",
        "hero2": "Ks",
        "street": 1,
        "flop": ["Qs", "7s", "2d"],
        "turn": "4c",
        "opps": 1,
        "pot": 120.0,
        "call": 50.0,
    },
    "Open-Ended Straight Draw (Turn)": {
        "hero1": "9h",
        "hero2": "8d",
        "street": 2,
        "flop": ["7c", "6s", "2h"],
        "turn": "Kd",
        "opps": 2,
        "pot": 180.0,
        "call": 60.0,
    },
    "Top Pair Top Kicker (Flop)": {
        "hero1": "Ah",
        "hero2": "Kd",
        "street": 1,
        "flop": ["Kc", "8s", "4d"],
        "turn": "2s",
        "opps": 2,
        "pot": 150.0,
        "call": 45.0,
    },
    "72 Offsuit Bluff Catch (Preflop)": {
        "hero1": "7s",
        "hero2": "2d",
        "street": 0,
        "flop": ["Ac", "Kh", "Qd"],
        "turn": "Js",
        "opps": 3,
        "pot": 100.0,
        "call": 50.0,
    },
}


class NumpyFastHGBR:
    """Pure-NumPy vectorized tree evaluator loaded from `.npz` arrays."""

    def __init__(self, data: Any, prefix: str) -> None:
        self.baseline = float(data[f"{prefix}baseline"][0])
        has_fi = int(data[f"{prefix}has_feat_idx"][0]) == 1
        self.feature_indices = data[f"{prefix}feature_indices"].astype(np.intp) if has_fi else None
        self.root_indices = data[f"{prefix}root_indices"].astype(np.intp)
        self.feature_idx = data[f"{prefix}feature_idx"].astype(np.intp)
        self.threshold = data[f"{prefix}threshold"].astype(np.float64)
        self.left = data[f"{prefix}left"].astype(np.intp)
        self.right = data[f"{prefix}right"].astype(np.intp)
        self.value = data[f"{prefix}value"].astype(np.float64)
        self.max_depth = int(data[f"{prefix}max_depth"][0])

    def predict_row(self, full_row: np.ndarray) -> float:
        x = full_row[self.feature_indices] if self.feature_indices is not None else full_row
        idx = self.root_indices
        feat_idx = self.feature_idx
        threshold = self.threshold
        left = self.left
        right = self.right
        for _ in range(self.max_depth):
            idx = np.where(x[feat_idx[idx]] <= threshold[idx], left[idx], right[idx])
        return float(self.baseline + self.value[idx].sum())


@lru_cache(maxsize=1)
def get_fast_models() -> dict[int, NumpyFastHGBR]:
    with np.load(FAST_MODEL_PATH) as npz:
        return {s: NumpyFastHGBR(npz, f"s{s}_") for s in (0, 1, 2)}


@lru_cache(maxsize=1)
def get_metadata() -> dict[str, Any]:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


_EVALUATOR = Evaluator()


def _run_detailed_rollout(
    hole_ints: list[int],
    board_ints: list[int],
    num_opponents: int,
    seed: int,
) -> dict[str, Any]:
    """Run one complete Monte Carlo showdown rollout using treys."""
    rng = random.Random(seed)
    dead = set(hole_ints) | set(board_ints)
    remaining = [c for c in FULL_DECK_INTS if c not in dead]
    board_needed = 5 - len(board_ints)
    drawn = rng.sample(remaining, board_needed + 2 * num_opponents)

    runout_ints = drawn[:board_needed]
    full_board_ints = [*board_ints, *runout_ints]
    hero_score = _EVALUATOR.evaluate(full_board_ints, hole_ints)
    hero_class = _EVALUATOR.class_to_string(_EVALUATOR.get_rank_class(hero_score))

    opponents: list[dict[str, Any]] = []
    hero_beaten = False
    tied_players = 1
    offset = board_needed
    for seat in range(1, num_opponents + 1):
        opp_cards = [drawn[offset], drawn[offset + 1]]
        offset += 2
        opp_score = _EVALUATOR.evaluate(full_board_ints, opp_cards)
        opp_class = _EVALUATOR.class_to_string(_EVALUATOR.get_rank_class(opp_score))
        if opp_score < hero_score:
            hero_beaten = True
        elif opp_score == hero_score:
            tied_players += 1
        opponents.append(
            {
                "seat": seat,
                "cards": [card_to_str(opp_cards[0]), card_to_str(opp_cards[1])],
                "score": opp_score,
                "hand_name": opp_class,
            }
        )

    if hero_beaten:
        outcome = "LOSS"
        equity_share = 0.0
    elif tied_players > 1:
        outcome = "TIE"
        equity_share = 1.0 / tied_players
    else:
        outcome = "WIN"
        equity_share = 1.0

    return {
        "full_board": [card_to_str(c) for c in full_board_ints],
        "runout": [card_to_str(c) for c in runout_ints],
        "hero_score": hero_score,
        "hero_hand_name": hero_class,
        "opponents": opponents,
        "outcome": outcome,
        "equity_share": equity_share,
    }


def _generate_frames(
    hole_ints: list[int],
    board_ints: list[int],
    num_opponents: int,
    num_frames: int = 24,
    seed: int = 101,
) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    wins = ties = losses = 0
    eq_sum = 0.0
    for idx in range(num_frames):
        r = _run_detailed_rollout(hole_ints, board_ints, num_opponents, seed=seed + idx * 31)
        if r["outcome"] == "WIN":
            wins += 1
        elif r["outcome"] == "TIE":
            ties += 1
        else:
            losses += 1
        eq_sum += float(r["equity_share"])
        r["step"] = idx + 1
        r["wins"] = wins
        r["ties"] = ties
        r["losses"] = losses
        r["running_equity"] = round(eq_sum / (idx + 1), 4)
        frames.append(r)
    return frames


app = FastAPI(title="Poker Hand Strength & EV Predictor API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    hole_cards: list[str] = Field(..., min_length=2, max_length=2)
    board_cards: list[str] = Field(default_factory=list, max_length=4)
    num_opponents: int = Field(default=1, ge=1, le=5)
    pot_size: float = Field(default=100.0, ge=0.0)
    call_amount: float = Field(default=40.0, ge=0.0)
    num_frames: int = Field(default=24, ge=5, le=40)
    seed: int = Field(default=101)


@app.get("/api/health")
def health() -> dict[str, Any]:
    models = get_fast_models()
    return {"status": "ok", "streets_loaded": sorted(models.keys())}


@app.get("/api/metadata")
def metadata() -> dict[str, Any]:
    return {
        "metadata": get_metadata(),
        "presets": PRESETS,
        "all_cards": list(ALL_CARDS),
    }


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    try:
        hole_ints, board_ints = validate_cards(req.hole_cards, req.board_cards, req.num_opponents)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    models = get_fast_models()
    t0 = time.perf_counter()
    vec = extract_feature_vector(req.hole_cards, req.board_cards, req.num_opponents)[0]
    street = int(vec[STREET_FEATURE_INDEX])
    fast_model = models.get(street, models[2])
    predicted_equity = float(np.clip(fast_model.predict_row(vec), 0.0, 1.0))
    latency_ms = (time.perf_counter() - t0) * 1000.0

    hand_desc = describe_hand(req.hole_cards, req.board_cards)
    decision = recommend_action(predicted_equity, req.pot_size, req.call_amount)
    frames = _generate_frames(
        hole_ints,
        board_ints,
        req.num_opponents,
        num_frames=req.num_frames,
        seed=req.seed,
    )

    return {
        "predicted_equity": round(predicted_equity, 4),
        "latency_ms": round(latency_ms, 3),
        "hand_desc": hand_desc,
        "decision": asdict(decision),
        "frames": frames,
    }


class _VercelPathRewriteMiddleware:
    """Restore original request path when Vercel rewrites `/api/(.*)` -> `/api/index.py?__path=$1`."""

    def __init__(self, inner_app: Any) -> None:
        self.inner_app = inner_app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            from urllib.parse import parse_qsl, urlencode

            qs = scope.get("query_string", b"").decode("latin-1")
            pairs = parse_qsl(qs, keep_blank_values=True)
            rewritten = None
            kept: list[tuple[str, str]] = []
            for k, v in pairs:
                if k == "__path":
                    rewritten = v
                else:
                    kept.append((k, v))
            if rewritten is not None:
                scope = dict(scope)
                scope["path"] = "/api/" + rewritten.lstrip("/")
                scope["raw_path"] = scope["path"].encode("latin-1")
                scope["query_string"] = urlencode(kept).encode("latin-1")
        await self.inner_app(scope, receive, send)


fastapi_app = app
app = _VercelPathRewriteMiddleware(fastapi_app)
