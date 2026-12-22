"""Unit tests verifying poker card feature extraction across preflop, flop, and turn."""

import pytest

from features import (
    FEATURE_NAMES,
    describe_hand,
    extract_feature_vector,
    extract_features,
)


def test_preflop_ace_king_suited() -> None:
    feats = extract_features(["As", "Ks"], [], num_opponents=2)
    assert tuple(feats.keys()) == FEATURE_NAMES
    assert feats["high_rank"] == 14
    assert feats["low_rank"] == 13
    assert feats["is_pair"] == 0
    assert feats["is_suited"] == 1
    assert feats["card_gap"] == 1
    assert feats["num_opponents"] == 2
    assert feats["street"] == 0
    assert feats["current_hand_rank"] == 0.0
    assert feats["hand_class"] == 0
    assert feats["has_flush_draw"] == 0
    assert feats["has_open_ended_straight_draw"] == 0
    assert describe_hand(["As", "Ks"], []) == "AKs (Preflop)"


def test_preflop_pocket_aces() -> None:
    feats = extract_features(["Ah", "Ad"], [], num_opponents=1)
    assert feats["high_rank"] == 14
    assert feats["low_rank"] == 14
    assert feats["is_pair"] == 1
    assert feats["is_suited"] == 0
    assert feats["card_gap"] == 0
    assert describe_hand(["Ah", "Ad"], []) == "Pocket AA"


def test_flop_flush_draw_and_overcards() -> None:
    # Hero As Ks on Qs 7s 2d -> Nut flush draw + 2 overcards, unpaired rainbow/two-tone board
    feats = extract_features(["As", "Ks"], ["Qs", "7s", "2d"], num_opponents=1)
    assert feats["street"] == 1
    assert feats["has_flush_draw"] == 1
    assert feats["hero_flush_draw"] == 1
    assert feats["hero_flush_draw_rank"] == 14
    assert feats["overcards_count"] == 2
    assert feats["board_paired"] == 0
    assert feats["board_flush_possible"] == 0
    assert feats["hand_class"] == 9  # High Card currently


def test_flop_open_ended_straight_draw() -> None:
    # Hero 9h 8d on 7c 6s 2h -> 5 or T completes straight (8 outs OESD)
    feats = extract_features(["9h", "8d"], ["7c", "6s", "2h"], num_opponents=2)
    assert feats["has_open_ended_straight_draw"] == 1
    assert feats["has_gutshot_straight_draw"] == 0
    assert feats["straight_outs_ranks"] == 2


def test_flop_gutshot_straight_draw() -> None:
    # Hero As Ks on Qs Jd 4c -> Only Ten completes straight (gutshot)
    feats = extract_features(["As", "Ks"], ["Qs", "Jd", "4c"], num_opponents=1)
    assert feats["has_open_ended_straight_draw"] == 0
    assert feats["has_gutshot_straight_draw"] == 1
    assert feats["straight_outs_ranks"] == 1


def test_turn_paired_flush_board_and_royal_flush() -> None:
    # Paired + 3-flush board on Turn
    paired_feats = extract_features(["Ah", "Jd"], ["Kd", "Kh", "9h", "2h"], num_opponents=3)
    assert paired_feats["street"] == 2
    assert paired_feats["board_paired"] == 1
    assert paired_feats["board_flush_possible"] == 1
    assert paired_feats["board_max_suit_count"] == 3
    assert paired_feats["has_flush_draw"] == 1
    assert paired_feats["hero_flush_draw"] == 1

    # Royal Flush on Flop
    royal = extract_features(["As", "Ks"], ["Qs", "Js", "Ts"], num_opponents=1)
    assert royal["hand_class"] == 1
    assert royal["current_hand_rank"] == pytest.approx(1.0)
    assert royal["hand_rank_in_class"] == pytest.approx(1.0)
    assert royal["has_flush_draw"] == 0  # Already a made flush


def test_duplicate_card_validation_and_vector_shape() -> None:
    with pytest.raises(ValueError, match="Duplicate cards"):
        extract_features(["As", "Ks"], ["As", "7d", "2c"], num_opponents=1)

    with pytest.raises(ValueError, match="Expected 0"):
        extract_features(["As", "Ks"], ["Qd", "7d"], num_opponents=1)

    vec = extract_feature_vector(["Ah", "Ac"], ["Kh", "7d", "2c"], num_opponents=2)
    assert vec.shape == (1, len(FEATURE_NAMES))
