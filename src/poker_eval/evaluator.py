"""Poker hand ranking and comparison."""

from enum import IntEnum
from typing import Sequence
from poker_eval.cards import Card


class HandCategory(IntEnum):
    HIGH_CARD = 0
    ONE_PAIR = 1
    TWO_PAIR = 2
    THREE_OF_A_KIND = 3
    STRAIGHT = 4
    FLUSH = 5
    FULL_HOUSE = 6
    FOUR_OF_A_KIND = 7
    STRAIGHT_FLUSH = 8


def evaluate_hand(cards: Sequence[Card]) -> tuple[HandCategory, tuple[int, ...]]:
    """Evaluate the best 5-card poker hand from 5 to 7 cards.

    Returns a comparable tuple of (HandCategory, tie_breaker_ranks).
    """
    if not 5 <= len(cards) <= 7:
        raise ValueError(f"Expected 5 to 7 cards, got {len(cards)}.")
    # TODO: Implement 5-7 card hand evaluation and tie-breaking.
    raise NotImplementedError("Hand evaluation is not implemented yet.")
