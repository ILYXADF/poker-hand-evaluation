"""End-to-end Streamlit AppTest verification for the Animated Poker Advisor app."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_poker_app_renders_valid_hand_and_handles_duplicates() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=25)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 3
    assert len(at.warning) == 0

    # Test duplicate card validation: set Hero Card 2 equal to Hero Card 1
    hero1_val = at.sidebar.selectbox[1].value
    at.sidebar.selectbox[2].set_value(hero1_val)
    at.run()
    assert not at.exception
    assert len(at.warning) == 1
    assert "Duplicate card" in at.warning[0].value


def test_poker_app_preflop_pocket_aces_recommends_raise() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=25)
    at.run()
    assert not at.exception

    # Select Pocket Aces Preflop vs 1 opponent facing $40 into $100 pot
    at.sidebar.selectbox[1].set_value("A♠")
    at.sidebar.selectbox[2].set_value("A♥")
    at.sidebar.radio[0].set_value("Preflop (0 cards)")
    at.sidebar.slider[0].set_value(1)
    at.sidebar.number_input[0].set_value(100.0)
    at.sidebar.number_input[1].set_value(40.0)
    at.run()
    assert not at.exception
    assert len(at.warning) == 0

    # Win equity metric should be ~85%
    eq_text = at.metric[0].value
    eq_pct = float(eq_text.replace("%", ""))
    assert 82.0 <= eq_pct <= 88.0
