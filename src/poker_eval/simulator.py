"""Monte Carlo poker equity and win-rate simulator."""

from dataclasses import dataclass
from typing import Sequence
from poker_eval.cards import Card


@dataclass(frozen=True)
class EquityResult:
    win_rate: float
    tie_rate: float
    loss_rate: float
    iterations: int


def estimate_equity(
    hero_hand: Sequence[Card],
    board: Sequence[Card] = (),
    num_opponents: int = 1,
    iterations: int = 10_000,
    seed: int | None = None,
) -> EquityResult:
    """Estimate hero win/tie/loss rates via Monte Carlo rollouts."""
    # TODO: Implement Monte Carlo simulation using Deck and evaluate_hand.
    raise NotImplementedError("Monte Carlo equity simulation is not implemented yet.")
