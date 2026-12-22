"""Shared card parsing and domain-specific poker feature engineering.

Used identically during Monte Carlo dataset generation, ML model training,
and sub-millisecond live inference in the Streamlit Poker Advisor app.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
from treys import Card, Evaluator

RANKS: str = "23456789TJQKA"
SUITS: str = "shdc"
ALL_CARDS: tuple[str, ...] = tuple(f"{r}{s}" for r in reversed(RANKS) for s in SUITS)
VALID_CARD_SET: frozenset[str] = frozenset(ALL_CARDS)

# treys exact score boundaries per rank class (1 = best, 7462 = worst)
# Class 1: Straight/Royal Flush (1..10), ..., Class 9: High Card (6186..7462)
_CLASS_BOUNDS: dict[int, tuple[int, int]] = {
    1: (1, 10),
    2: (11, 166),
    3: (167, 322),
    4: (323, 1599),
    5: (1600, 1609),
    6: (1610, 2467),
    7: (2468, 3325),
    8: (3326, 6185),
    9: (6186, 7462),
}

# Fixed column order shared across training CSVs and fast NumPy inference
FEATURE_NAMES: tuple[str, ...] = (
    # Blueprint preflop features
    "high_rank",
    "low_rank",
    "is_pair",
    "is_suited",
    "card_gap",
    "num_opponents",
    # Blueprint postflop features
    "street",
    "current_hand_rank",
    "hand_class",
    "has_flush_draw",
    "has_open_ended_straight_draw",
    "board_paired",
    "board_flush_possible",
    "overcards_count",
    # High-signal engineered postflop & texture features
    "hand_rank_in_class",
    "hero_flush_draw",
    "hero_flush_draw_rank",
    "hero_cards_in_max_suit",
    "has_gutshot_straight_draw",
    "straight_outs_ranks",
    "board_max_suit_count",
    "board_max_rank_count",
    "board_max_rank",
    "board_min_rank",
    "board_straight_danger",
    "hero_board_pair_matches",
    "hero_pair_rank",
    "is_pocket_overpair",
    "is_top_pair",
)

_EVALUATOR = Evaluator()


def parse_card(card: str | int) -> int:
    """Convert a 2-char card string (e.g. 'As', 'Td') or treys int into treys int."""
    if isinstance(card, int):
        return card
    if not isinstance(card, str) or len(card) != 2:
        raise ValueError(f"Invalid card representation: {card!r}. Expected e.g. 'As', 'Kh', 'Td'.")
    normalized = card[0].upper() + card[1].lower()
    if normalized not in VALID_CARD_SET:
        raise ValueError(f"Unknown card: {card!r}.")
    return Card.new(normalized)


def card_to_str(card: str | int) -> str:
    """Return canonical 2-character card notation (e.g. 'As', '7d')."""
    if isinstance(card, str):
        parse_card(card)
        return card[0].upper() + card[1].lower()
    return Card.int_to_str(card)


def card_rank(card_int: int) -> int:
    """Return integer rank in [2, 14] where Ace = 14."""
    return Card.get_rank_int(card_int) + 2


def card_suit(card_int: int) -> int:
    """Return treys suit bitmask integer."""
    return Card.get_suit_int(card_int)


def validate_cards(
    hole_cards: Sequence[str | int],
    board_cards: Sequence[str | int] = (),
    num_opponents: int = 1,
) -> tuple[list[int], list[int]]:
    """Validate card counts, uniqueness, and opponent count, returning treys ints."""
    if len(hole_cards) != 2:
        raise ValueError(f"Expected exactly 2 hole cards, got {len(hole_cards)}.")
    if len(board_cards) not in (0, 3, 4, 5):
        raise ValueError(
            f"Expected 0 (Preflop), 3 (Flop), 4 (Turn), or 5 (River) board cards, "
            f"got {len(board_cards)}."
        )
    if not 1 <= num_opponents <= 8:
        raise ValueError(f"num_opponents must be between 1 and 8, got {num_opponents}.")

    hole_ints = [parse_card(c) for c in hole_cards]
    board_ints = [parse_card(c) for c in board_cards]
    all_ints = hole_ints + board_ints
    if len(set(all_ints)) != len(all_ints):
        readable = [card_to_str(c) for c in all_ints]
        dupes = sorted({c for c in readable if readable.count(c) > 1})
        raise ValueError(f"Duplicate cards detected: {', '.join(dupes)}.")
    return hole_ints, board_ints


def _has_five_card_straight(ranks: set[int]) -> bool:
    """Return True if rank set (2..14) contains any 5-card straight (including A-2-3-4-5)."""
    extended = set(ranks)
    if 14 in extended:
        extended.add(1)
    for start in range(1, 11):
        if all((start + offset) in extended for offset in range(5)):
            return True
    return False


def _analyze_straight_draws(ranks: set[int]) -> tuple[int, int, int]:
    """Return (has_oesd, has_gutshot, straight_outs_ranks) for non-made straights.

    - straight_outs_ranks: number of distinct missing ranks (2..14) that complete a straight.
    - has_oesd: 1 if 4 consecutive interior ranks form an 8-out open-ended straight draw
      (or double-belly-buster with >= 2 completing ranks), else 0.
    - has_gutshot: 1 if exactly 1 completing rank exists (4-out gutshot/wheel/broadway draw).
    """
    if _has_five_card_straight(ranks):
        return 0, 0, 0

    completing_ranks = 0
    for candidate in range(2, 15):
        if candidate not in ranks and _has_five_card_straight(ranks | {candidate}):
            completing_ranks += 1

    has_oesd = int(completing_ranks >= 2)
    has_gutshot = int(completing_ranks == 1)
    return has_oesd, has_gutshot, min(completing_ranks, 2)


def _board_straight_danger(board_ranks: set[int]) -> int:
    """Return maximum number of distinct board cards inside any 5-rank straight window."""
    if not board_ranks:
        return 0
    extended = set(board_ranks)
    if 14 in extended:
        extended.add(1)
    return max(
        sum(1 for offset in range(5) if (start + offset) in extended)
        for start in range(1, 11)
    )


def _normalized_rank_in_class(raw_score: int, hand_class: int) -> float:
    """Normalize treys score within its hand category to [0.0, 1.0] (1.0 = best)."""
    low, high = _CLASS_BOUNDS[hand_class]
    if high == low:
        return 1.0
    return float(np.clip((high - raw_score) / (high - low), 0.0, 1.0))


def describe_hand(hole_cards: Sequence[str | int], board_cards: Sequence[str | int]) -> str:
    """Return human-readable hand description (e.g. 'Flush', 'Top Pair', 'Preflop')."""
    hole_ints, board_ints = validate_cards(hole_cards, board_cards, num_opponents=1)
    if not board_ints:
        r1, r2 = sorted((card_rank(hole_ints[0]), card_rank(hole_ints[1])), reverse=True)
        c1, c2 = RANKS[r1 - 2], RANKS[r2 - 2]
        if r1 == r2:
            return f"Pocket {c1}{c2}"
        suffix = "s" if card_suit(hole_ints[0]) == card_suit(hole_ints[1]) else "o"
        return f"{c1}{c2}{suffix} (Preflop)"
    raw = _EVALUATOR.evaluate(board_ints, hole_ints)
    rank_class = _EVALUATOR.get_rank_class(raw)
    return str(_EVALUATOR.class_to_string(rank_class))


def extract_features(
    hole_cards: Sequence[str | int],
    board_cards: Sequence[str | int] = (),
    num_opponents: int = 1,
    evaluator: Evaluator | None = None,
) -> dict[str, float | int]:
    """Extract fixed-schema poker features for training and <1ms live inference."""
    hole_ints, board_ints = validate_cards(hole_cards, board_cards, num_opponents)
    ev = evaluator if evaluator is not None else _EVALUATOR

    hole_ranks = [card_rank(c) for c in hole_ints]
    hole_suits = [card_suit(c) for c in hole_ints]
    high_rank = max(hole_ranks)
    low_rank = min(hole_ranks)
    is_pair = int(high_rank == low_rank)
    is_suited = int(hole_suits[0] == hole_suits[1])
    card_gap = high_rank - low_rank

    num_board = len(board_ints)
    if num_board == 0:
        return {
            "high_rank": high_rank,
            "low_rank": low_rank,
            "is_pair": is_pair,
            "is_suited": is_suited,
            "card_gap": card_gap,
            "num_opponents": int(num_opponents),
            "street": 0,
            "current_hand_rank": 0.0,
            "hand_class": 0,
            "has_flush_draw": 0,
            "has_open_ended_straight_draw": 0,
            "board_paired": 0,
            "board_flush_possible": 0,
            "overcards_count": 0,
            "hand_rank_in_class": 0.0,
            "hero_flush_draw": 0,
            "hero_flush_draw_rank": 0,
            "hero_cards_in_max_suit": 0,
            "has_gutshot_straight_draw": 0,
            "straight_outs_ranks": 0,
            "board_max_suit_count": 0,
            "board_max_rank_count": 0,
            "board_max_rank": 0,
            "board_min_rank": 0,
            "board_straight_danger": 0,
            "hero_board_pair_matches": 0,
            "hero_pair_rank": 0,
            "is_pocket_overpair": 0,
            "is_top_pair": 0,
        }

    street = {3: 1, 4: 2, 5: 3}[num_board]
    raw_score = ev.evaluate(board_ints, hole_ints)
    current_hand_rank = float((7462 - raw_score) / 7461.0)
    # Map treys Royal Flush (class 0) into Straight Flush (class 1) per 1..9 spec
    raw_class = ev.get_rank_class(raw_score)
    hand_class = 1 if raw_class == 0 else int(raw_class)
    hand_rank_in_class = _normalized_rank_in_class(raw_score, hand_class)

    board_ranks = [card_rank(c) for c in board_ints]
    board_suits = [card_suit(c) for c in board_ints]
    all_ranks = hole_ranks + board_ranks
    all_suits = hole_suits + board_suits

    # Suit & flush-draw analysis
    all_suit_counts = Counter(all_suits)
    max_suit, max_suit_count = all_suit_counts.most_common(1)[0]
    hero_cards_in_max_suit = sum(1 for s in hole_suits if s == max_suit)
    has_flush_draw = int(max_suit_count == 4)
    hero_flush_draw = int(max_suit_count == 4 and hero_cards_in_max_suit >= 1)
    hero_flush_draw_rank = (
        max((r for r, s in zip(hole_ranks, hole_suits, strict=True) if s == max_suit), default=0)
        if hero_flush_draw
        else 0
    )

    board_suit_counts = Counter(board_suits)
    board_max_suit_count = board_suit_counts.most_common(1)[0][1]
    board_flush_possible = int(board_max_suit_count >= 3)

    # Straight & straight-draw analysis
    has_oesd, has_gutshot, straight_outs_ranks = _analyze_straight_draws(set(all_ranks))

    # Board rank texture & hero interaction
    board_rank_counts = Counter(board_ranks)
    board_max_rank_count = board_rank_counts.most_common(1)[0][1]
    board_paired = int(board_max_rank_count >= 2)
    board_max_rank = max(board_ranks)
    board_min_rank = min(board_ranks)
    board_straight_danger = _board_straight_danger(set(board_ranks))

    overcards_count = sum(1 for r in hole_ranks if r > board_max_rank)
    hero_board_pair_matches = sum(1 for r in hole_ranks if r in board_rank_counts)

    all_rank_counts = Counter(all_ranks)
    hero_paired_ranks = [r for r in hole_ranks if all_rank_counts[r] >= 2]
    hero_pair_rank = max(hero_paired_ranks, default=0)
    is_pocket_overpair = int(is_pair == 1 and high_rank > board_max_rank)
    is_top_pair = int(board_max_rank in hole_ranks and hand_class == 8)

    return {
        "high_rank": high_rank,
        "low_rank": low_rank,
        "is_pair": is_pair,
        "is_suited": is_suited,
        "card_gap": card_gap,
        "num_opponents": int(num_opponents),
        "street": street,
        "current_hand_rank": round(current_hand_rank, 6),
        "hand_class": hand_class,
        "has_flush_draw": has_flush_draw,
        "has_open_ended_straight_draw": has_oesd,
        "board_paired": board_paired,
        "board_flush_possible": board_flush_possible,
        "overcards_count": overcards_count,
        "hand_rank_in_class": round(hand_rank_in_class, 6),
        "hero_flush_draw": hero_flush_draw,
        "hero_flush_draw_rank": hero_flush_draw_rank,
        "hero_cards_in_max_suit": hero_cards_in_max_suit,
        "has_gutshot_straight_draw": has_gutshot,
        "straight_outs_ranks": straight_outs_ranks,
        "board_max_suit_count": board_max_suit_count,
        "board_max_rank_count": board_max_rank_count,
        "board_max_rank": board_max_rank,
        "board_min_rank": board_min_rank,
        "board_straight_danger": board_straight_danger,
        "hero_board_pair_matches": hero_board_pair_matches,
        "hero_pair_rank": hero_pair_rank,
        "is_pocket_overpair": is_pocket_overpair,
        "is_top_pair": is_top_pair,
    }


def extract_feature_vector(
    hole_cards: Sequence[str | int],
    board_cards: Sequence[str | int] = (),
    num_opponents: int = 1,
    evaluator: Evaluator | None = None,
) -> np.ndarray:
    """Extract a 2D (1, n_features) float64 NumPy array for <1ms model inference."""
    feats = extract_features(hole_cards, board_cards, num_opponents, evaluator=evaluator)
    return np.array([[feats[name] for name in FEATURE_NAMES]], dtype=np.float64)
