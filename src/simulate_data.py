"""Multi-core Monte Carlo poker equity simulator for ground-truth dataset generation.

Supports:
- Stage 1 (`data/preflop_equity.csv`): Exhaustive 169 canonical starting hands x 1..5 opponents.
- Stage 2 (`data/postflop_equity.csv`): Stratified Preflop, Flop, and Turn scenarios.
- Accelerated 7-card rollouts via `phevaluator` (6x+ faster) with automatic `treys` fallback.
- Detailed single-rollout traces used by the live animated Streamlit poker visualizer.
"""

from __future__ import annotations

import argparse
import os
import random
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
from treys import Card, Deck, Evaluator

from features import (
    ALL_CARDS,
    FEATURE_NAMES,
    RANKS,
    card_to_str,
    extract_features,
    validate_cards,
)

try:
    from phevaluator import evaluate_cards as _ph_evaluate_cards
    from phevaluator.card import Card as _PhCard

    _HAS_PHEVALUATOR = True
    _TREYS_TO_PH: dict[int, int] = {
        Card.new(card_str): _PhCard.to_id(card_str) for card_str in ALL_CARDS
    }
except ImportError:  # pragma: no cover - fallback when phevaluator is absent
    _HAS_PHEVALUATOR = False
    _TREYS_TO_PH = {}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PREFLOP_PATH = PROJECT_ROOT / "data" / "preflop_equity.csv"
DEFAULT_POSTFLOP_PATH = PROJECT_ROOT / "data" / "postflop_equity.csv"

FULL_DECK_INTS: tuple[int, ...] = tuple(Deck.GetFullDeck())


def monte_carlo_equity(
    hole_cards: Sequence[str | int],
    board_cards: Sequence[str | int] = (),
    num_opponents: int = 1,
    rollouts: int = 200,
    seed: int | None = None,
    evaluator: Evaluator | None = None,
) -> float:
    """Estimate hero win+tie equity via M Monte Carlo rollouts."""
    hole_ints, board_ints = validate_cards(hole_cards, board_cards, num_opponents)
    rng = random.Random(seed)
    board_needed = 5 - len(board_ints)
    cards_needed = board_needed + 2 * num_opponents

    if _HAS_PHEVALUATOR:
        hero_ph = (_TREYS_TO_PH[hole_ints[0]], _TREYS_TO_PH[hole_ints[1]])
        board_ph = tuple(_TREYS_TO_PH[c] for c in board_ints)
        dead_ph = set(hero_ph) | set(board_ph)
        remaining_ph = [c for c in range(52) if c not in dead_ph]

        h0, h1 = hero_ph
        equity_sum = 0.0
        for _ in range(rollouts):
            drawn = rng.sample(remaining_ph, cards_needed)
            b0, b1, b2, b3, b4 = (*board_ph, *drawn[:board_needed])
            hero_score = _ph_evaluate_cards(b0, b1, b2, b3, b4, h0, h1)

            hero_beaten = False
            tied_players = 1
            offset = board_needed
            for _opp in range(num_opponents):
                opp_score = _ph_evaluate_cards(
                    b0, b1, b2, b3, b4, drawn[offset], drawn[offset + 1]
                )
                offset += 2
                if opp_score < hero_score:
                    hero_beaten = True
                    break
                if opp_score == hero_score:
                    tied_players += 1

            if not hero_beaten:
                equity_sum += 1.0 / tied_players

        return equity_sum / rollouts

    # Fallback: pure treys Evaluator
    ev = evaluator if evaluator is not None else Evaluator()
    dead = set(hole_ints) | set(board_ints)
    remaining = [c for c in FULL_DECK_INTS if c not in dead]

    equity_sum = 0.0
    for _ in range(rollouts):
        drawn = rng.sample(remaining, cards_needed)
        full_board = board_ints + drawn[:board_needed]
        hero_score = ev.evaluate(full_board, hole_ints)

        hero_beaten = False
        tied_players = 1
        offset = board_needed
        for _opp in range(num_opponents):
            opp_hand = drawn[offset : offset + 2]
            offset += 2
            opp_score = ev.evaluate(full_board, opp_hand)
            if opp_score < hero_score:
                hero_beaten = True
                break
            if opp_score == hero_score:
                tied_players += 1

        if not hero_beaten:
            equity_sum += 1.0 / tied_players

    return equity_sum / rollouts


def run_detailed_rollout(
    hole_cards: Sequence[str | int],
    board_cards: Sequence[str | int] = (),
    num_opponents: int = 1,
    seed: int | None = None,
    evaluator: Evaluator | None = None,
) -> dict[str, Any]:
    """Run one complete rollout and return cards, hand names, and outcome for UI animation."""
    hole_ints, board_ints = validate_cards(hole_cards, board_cards, num_opponents)
    ev = evaluator if evaluator is not None else Evaluator()
    rng = random.Random(seed)

    dead = set(hole_ints) | set(board_ints)
    remaining = [c for c in FULL_DECK_INTS if c not in dead]
    board_needed = 5 - len(board_ints)
    drawn = rng.sample(remaining, board_needed + 2 * num_opponents)

    runout_board_ints = drawn[:board_needed]
    full_board_ints = board_ints + runout_board_ints
    hero_score = ev.evaluate(full_board_ints, hole_ints)
    hero_class_name = str(ev.class_to_string(ev.get_rank_class(hero_score)))

    opponents: list[dict[str, Any]] = []
    best_opp_score = 9999
    offset = board_needed
    for idx in range(num_opponents):
        opp_ints = drawn[offset : offset + 2]
        offset += 2
        opp_score = ev.evaluate(full_board_ints, opp_ints)
        opp_class_name = str(ev.class_to_string(ev.get_rank_class(opp_score)))
        best_opp_score = min(best_opp_score, opp_score)
        opponents.append(
            {
                "seat": idx + 1,
                "cards": [card_to_str(c) for c in opp_ints],
                "score": opp_score,
                "hand_name": opp_class_name,
            }
        )

    if hero_score < best_opp_score:
        outcome = "WIN"
        equity_share = 1.0
    elif hero_score == best_opp_score:
        tied = 1 + sum(1 for o in opponents if o["score"] == hero_score)
        outcome = "TIE"
        equity_share = 1.0 / tied
    else:
        outcome = "LOSS"
        equity_share = 0.0

    return {
        "hero_cards": [card_to_str(c) for c in hole_ints],
        "initial_board": [card_to_str(c) for c in board_ints],
        "runout_cards": [card_to_str(c) for c in runout_board_ints],
        "full_board": [card_to_str(c) for c in full_board_ints],
        "hero_hand_name": hero_class_name,
        "hero_score": hero_score,
        "opponents": opponents,
        "outcome": outcome,
        "equity_share": equity_share,
    }


def build_canonical_preflop_hands() -> list[tuple[int, int]]:
    """Return all 169 unique starting hand classes (pairs, suited, offsuit)."""
    hands: list[tuple[int, int]] = []
    for i, r_high in enumerate(RANKS):
        for j, r_low in enumerate(RANKS):
            if i == j:
                hands.append((Card.new(f"{r_high}s"), Card.new(f"{r_low}h")))
            elif i > j:
                hands.append((Card.new(f"{r_high}s"), Card.new(f"{r_low}s")))
                hands.append((Card.new(f"{r_high}s"), Card.new(f"{r_low}h")))
    return hands


def _simulate_preflop_chunk(
    args: tuple[list[tuple[int, int, int]], int, int],
) -> list[dict[str, float | int]]:
    tasks, rollouts, base_seed = args
    ev = Evaluator()
    rows: list[dict[str, float | int]] = []
    for idx, (c1, c2, num_opp) in enumerate(tasks):
        hole = [c1, c2]
        eq = monte_carlo_equity(
            hole,
            [],
            num_opponents=num_opp,
            rollouts=rollouts,
            seed=base_seed + idx,
            evaluator=ev,
        )
        feats = extract_features(hole, [], num_opponents=num_opp, evaluator=ev)
        feats["target_equity"] = round(eq, 6)
        rows.append(feats)
    return rows


def _simulate_postflop_chunk(
    args: tuple[int, int, int, int],
) -> list[dict[str, float | int]]:
    count, rollouts, seed, max_opponents = args
    ev = Evaluator()
    rng = random.Random(seed)
    rows: list[dict[str, float | int]] = []

    # Stratified streets: 20% Preflop (0), 40% Flop (3), 40% Turn (4)
    street_choices = (0, 3, 3, 4, 4)

    for _ in range(count):
        board_len = rng.choice(street_choices)
        num_opp = rng.randint(1, max_opponents)
        dealt = rng.sample(FULL_DECK_INTS, 2 + board_len)
        hole = dealt[:2]
        board = dealt[2:]

        effective_rollouts = int(rollouts * 1.5) if board_len == 0 else rollouts
        eq = monte_carlo_equity(
            hole,
            board,
            num_opponents=num_opp,
            rollouts=effective_rollouts,
            seed=rng.randint(0, 2**31 - 1),
            evaluator=ev,
        )
        feats = extract_features(hole, board, num_opponents=num_opp, evaluator=ev)
        feats["target_equity"] = round(eq, 6)
        rows.append(feats)
    return rows


def generate_preflop_dataset(
    rollouts: int = 2500,
    max_opponents: int = 5,
    seed: int = 42,
    workers: int = 1,
) -> pd.DataFrame:
    """Generate Stage 1 dataset covering all 169 canonical hands x 1..max_opponents."""
    canonical = build_canonical_preflop_hands()
    tasks = [
        (c1, c2, opp)
        for c1, c2 in canonical
        for opp in range(1, max_opponents + 1)
    ]

    if workers <= 1:
        rows = _simulate_preflop_chunk((tasks, rollouts, seed))
    else:
        chunk_size = max(1, (len(tasks) + workers - 1) // workers)
        chunks = [
            (tasks[i : i + chunk_size], rollouts, seed + i * 1000)
            for i in range(0, len(tasks), chunk_size)
        ]
        rows = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for part in pool.map(_simulate_preflop_chunk, chunks):
                rows.extend(part)

    return pd.DataFrame(rows, columns=[*FEATURE_NAMES, "target_equity"])


def generate_postflop_dataset(
    num_samples: int = 30000,
    rollouts: int = 350,
    max_opponents: int = 5,
    seed: int = 42,
    workers: int = 1,
) -> pd.DataFrame:
    """Generate Stage 2 dataset across Preflop, Flop, and Turn using Monte Carlo rollouts."""
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}.")

    if workers <= 1:
        rows = _simulate_postflop_chunk((num_samples, rollouts, seed, max_opponents))
    else:
        base_chunk = num_samples // workers
        remainder = num_samples % workers
        chunk_args = [
            (
                base_chunk + (1 if i < remainder else 0),
                rollouts,
                seed + i * 100_003,
                max_opponents,
            )
            for i in range(workers)
            if base_chunk + (1 if i < remainder else 0) > 0
        ]
        rows = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for part in pool.map(_simulate_postflop_chunk, chunk_args):
                rows.extend(part)

    return pd.DataFrame(rows, columns=[*FEATURE_NAMES, "target_equity"])


def parse_args() -> argparse.Namespace:
    default_workers = max(1, (os.cpu_count() or 2))
    parser = argparse.ArgumentParser(
        description="Simulate Texas Hold'em equity datasets via multi-core Monte Carlo."
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=30000,
        help="Number of Stage 2 (Preflop/Flop/Turn) rows to generate (default: 30000).",
    )
    parser.add_argument(
        "--rollouts",
        type=int,
        default=350,
        help="Monte Carlo rollouts per Stage 2 hand (default: 350).",
    )
    parser.add_argument(
        "--preflop",
        action="store_true",
        help="Also generate Stage 1 canonical preflop dataset (data/preflop_equity.csv).",
    )
    parser.add_argument(
        "--preflop-rollouts",
        type=int,
        default=2500,
        help="Monte Carlo rollouts per Stage 1 canonical preflop hand (default: 2500).",
    )
    parser.add_argument("--max-opponents", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=default_workers)
    parser.add_argument("--preflop-out", type=Path, default=DEFAULT_PREFLOP_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_POSTFLOP_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = "phevaluator (fast lookup)" if _HAS_PHEVALUATOR else "treys"
    print(f"Monte Carlo engine: {engine} | workers={args.workers}")

    if args.preflop:
        t0 = time.perf_counter()
        preflop_df = generate_preflop_dataset(
            rollouts=args.preflop_rollouts,
            max_opponents=args.max_opponents,
            seed=args.seed,
            workers=args.workers,
        )
        args.preflop_out.parent.mkdir(parents=True, exist_ok=True)
        preflop_df.to_csv(args.preflop_out, index=False)
        print(
            f"[Stage 1] Generated {len(preflop_df)} canonical preflop rows "
            f"(rollouts={args.preflop_rollouts}) in {time.perf_counter() - t0:.1f}s "
            f"-> {args.preflop_out}"
        )

    t1 = time.perf_counter()
    postflop_df = generate_postflop_dataset(
        num_samples=args.samples,
        rollouts=args.rollouts,
        max_opponents=args.max_opponents,
        seed=args.seed + 1,
        workers=args.workers,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    postflop_df.to_csv(args.output, index=False)
    elapsed = time.perf_counter() - t1
    print(
        f"[Stage 2] Generated {len(postflop_df)} rows (rollouts={args.rollouts}, "
        f"workers={args.workers}) in {elapsed:.1f}s -> {args.output}"
    )
    print(
        postflop_df.groupby("street")["target_equity"]
        .agg(["count", "mean", "std"])
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
