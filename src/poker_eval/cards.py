"""Card and deck primitives for poker hand evaluation."""

from dataclasses import dataclass
from enum import IntEnum
import random


class Rank(IntEnum):
    TWO = 2
    THREE = 3
    FOUR = 4
    FIVE = 5
    SIX = 6
    SEVEN = 7
    EIGHT = 8
    NINE = 9
    TEN = 10
    JACK = 11
    QUEEN = 12
    KING = 13
    ACE = 14


class Suit(IntEnum):
    CLUBS = 0
    DIAMONDS = 1
    HEARTS = 2
    SPADES = 3


@dataclass(frozen=True, order=True)
class Card:
    rank: Rank
    suit: Suit


class Deck:
    """Standard 52-card deck."""

    def __init__(self) -> None:
        self.cards = [Card(rank, suit) for suit in Suit for rank in Rank]

    def shuffle(self, rng: random.Random | None = None) -> None:
        (rng or random).shuffle(self.cards)

    def deal(self, count: int = 1) -> list[Card]:
        dealt = self.cards[:count]
        self.cards = self.cards[count:]
        return dealt
