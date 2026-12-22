"""Expected Value (EV), Pot Odds, and Texas Hold'em Action Recommendation Engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ActionType = Literal["FOLD", "CHECK", "CALL", "RAISE", "BET / RAISE"]


@dataclass(frozen=True)
class EVDecision:
    action: ActionType
    badge_color: str
    equity: float
    pot_odds: float
    equity_edge: float
    ev_call: float
    ev_fold: float
    pot_size: float
    call_amount: float
    suggested_raise: float | None
    rationale: str


def calculate_pot_odds(pot_size: float, call_amount: float) -> float:
    """Compute required break-even equity to call: call / (pot + call)."""
    if pot_size < 0 or call_amount < 0:
        raise ValueError("pot_size and call_amount must be non-negative.")
    total_pot = pot_size + call_amount
    if call_amount == 0.0 or total_pot == 0.0:
        return 0.0
    return float(call_amount / total_pot)


def calculate_ev_call(equity: float, pot_size: float, call_amount: float) -> float:
    """Compute Expected Value of calling: equity * (pot + call) - call."""
    if not 0.0 <= equity <= 1.0:
        raise ValueError(f"equity must be in [0.0, 1.0], got {equity}.")
    if pot_size < 0 or call_amount < 0:
        raise ValueError("pot_size and call_amount must be non-negative.")
    return float((equity * (pot_size + call_amount)) - call_amount)


def recommend_action(
    equity: float,
    pot_size: float,
    call_amount: float,
) -> EVDecision:
    """Compute Pot Odds, EV(call), and recommended poker action per decision rules."""
    clamped_equity = float(min(max(equity, 0.0), 1.0))
    pot_odds = calculate_pot_odds(pot_size, call_amount)
    ev_call = calculate_ev_call(clamped_equity, pot_size, call_amount)
    equity_edge = clamped_equity - pot_odds

    if call_amount == 0.0:
        if clamped_equity > 0.60:
            suggested_bet = round(max(10.0, pot_size * 0.65), 2)
            return EVDecision(
                action="BET / RAISE",
                badge_color="#16a34a",
                equity=clamped_equity,
                pot_odds=0.0,
                equity_edge=clamped_equity,
                ev_call=ev_call,
                ev_fold=0.0,
                pot_size=pot_size,
                call_amount=0.0,
                suggested_raise=suggested_bet,
                rationale=(
                    f"Strong equity ({clamped_equity:.1%} > 60%) facing no bet — "
                    f"value-bet ~${suggested_bet:.0f} to build the pot."
                ),
            )
        return EVDecision(
            action="CHECK",
            badge_color="#2563eb",
            equity=clamped_equity,
            pot_odds=0.0,
            equity_edge=clamped_equity,
            ev_call=ev_call,
            ev_fold=0.0,
            pot_size=pot_size,
            call_amount=0.0,
            suggested_raise=None,
            rationale=(
                f"Free card available with {clamped_equity:.1%} equity — "
                "check to realize equity without bloating the pot."
            ),
        )

    if ev_call < 0.0:
        return EVDecision(
            action="FOLD",
            badge_color="#dc2626",
            equity=clamped_equity,
            pot_odds=pot_odds,
            equity_edge=equity_edge,
            ev_call=ev_call,
            ev_fold=0.0,
            pot_size=pot_size,
            call_amount=call_amount,
            suggested_raise=None,
            rationale=(
                f"Win equity ({clamped_equity:.1%}) is below required pot odds "
                f"({pot_odds:.1%}), yielding negative EV (${ev_call:+.2f})."
            ),
        )

    if clamped_equity > pot_odds + 0.15:
        suggested_raise = round(max(call_amount * 2.5, pot_size * 0.75 + call_amount), 2)
        return EVDecision(
            action="RAISE",
            badge_color="#16a34a",
            equity=clamped_equity,
            pot_odds=pot_odds,
            equity_edge=equity_edge,
            ev_call=ev_call,
            ev_fold=0.0,
            pot_size=pot_size,
            call_amount=call_amount,
            suggested_raise=suggested_raise,
            rationale=(
                f"Large equity edge (+{equity_edge:.1%} over {pot_odds:.1%} pot odds) "
                f"with +${ev_call:.2f} call EV — raise to ~${suggested_raise:.0f} for value."
            ),
        )

    return EVDecision(
        action="CALL",
        badge_color="#d97706",
        equity=clamped_equity,
        pot_odds=pot_odds,
        equity_edge=equity_edge,
        ev_call=ev_call,
        ev_fold=0.0,
        pot_size=pot_size,
        call_amount=call_amount,
        suggested_raise=None,
        rationale=(
            f"Win equity ({clamped_equity:.1%}) beats pot odds ({pot_odds:.1%}) "
            f"for profitable EV (${ev_call:+.2f})."
        ),
    )
