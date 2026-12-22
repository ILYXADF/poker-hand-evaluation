"""Starter tests for poker_eval."""

from poker_eval import __version__
from poker_eval.cards import Deck


def test_version() -> None:
    assert __version__ == "0.1.0"


def test_deck_has_52_unique_cards() -> None:
    deck = Deck()
    assert len(deck.cards) == 52
    assert len(set(deck.cards)) == 52
