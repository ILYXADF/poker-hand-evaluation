"""Unit tests for Monte Carlo poker equity simulator."""

from features import FEATURE_NAMES
from simulate_data import (
    build_canonical_preflop_hands,
    generate_postflop_dataset,
    monte_carlo_equity,
    run_detailed_rollout,
)


def test_known_preflop_benchmarks() -> None:
    # Pocket Aces heads-up is ~85% equity; 72o heads-up is ~35% equity
    aa_eq = monte_carlo_equity(["As", "Ah"], [], num_opponents=1, rollouts=1000, seed=42)
    seven_two_eq = monte_carlo_equity(["7s", "2d"], [], num_opponents=1, rollouts=1000, seed=42)
    assert 0.80 <= aa_eq <= 0.90
    assert 0.30 <= seven_two_eq <= 0.42
    assert aa_eq > seven_two_eq + 0.40


def test_royal_flush_on_flop_is_100_percent_equity() -> None:
    eq = monte_carlo_equity(
        ["As", "Ks"],
        ["Qs", "Js", "Ts"],
        num_opponents=3,
        rollouts=100,
        seed=7,
    )
    assert eq == 1.0


def test_canonical_preflop_count_is_169() -> None:
    assert len(build_canonical_preflop_hands()) == 169


def test_detailed_rollout_structure() -> None:
    rollout = run_detailed_rollout(["As", "Ks"], ["Qs", "7s", "2d"], num_opponents=2, seed=99)
    assert len(rollout["full_board"]) == 5
    assert len(rollout["runout_cards"]) == 2
    assert len(rollout["opponents"]) == 2
    assert rollout["outcome"] in {"WIN", "TIE", "LOSS"}
    assert 0.0 <= rollout["equity_share"] <= 1.0


def test_small_dataset_generation_schema() -> None:
    df = generate_postflop_dataset(num_samples=40, rollouts=25, seed=42, workers=1)
    assert list(df.columns) == [*FEATURE_NAMES, "target_equity"]
    assert len(df) == 40
    assert df["target_equity"].between(0.0, 1.0).all()
