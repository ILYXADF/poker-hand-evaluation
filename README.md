# Poker Hand Evaluation

Starter Python repository for 5–7 card poker hand evaluation and Monte Carlo win-rate / equity simulation.

## Project Structure

```text
poker-hand-evaluation/
├── src/
│   └── poker_eval/
│       ├── __init__.py
│       ├── cards.py       # Card, Rank, Suit, and Deck models
│       ├── evaluator.py   # 5–7 card hand ranking and comparison
│       └── simulator.py   # Monte Carlo equity / win-rate simulator
├── tests/
│   └── test_evaluator.py
├── pyproject.toml
└── requirements.txt
```

## Getting Started

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev]"
pytest
```

## Planned Milestones

1. Complete card parsing and deck utilities in `src/poker_eval/cards.py`.
2. Implement exact 5–7 card hand ranking and tie-breaking in `src/poker_eval/evaluator.py`.
3. Implement multi-player Monte Carlo equity estimation in `src/poker_eval/simulator.py`.
4. Add unit tests covering all hand categories, kickers, split pots, and equity convergence.
