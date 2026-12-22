# Poker Hand Strength & EV Predictor

An interactive Texas Hold'em advisor powered by Monte Carlo ground-truth simulation (`treys`), domain-specific poker feature engineering, a tuned `HistGradientBoostingRegressor` (<1 ms equity inference), an Expected Value (EV) decision engine, and a live animated Streamlit poker table UI.

## Project Structure

```text
poker-hand-evaluation/
├── data/
│   ├── preflop_equity.csv        # Stage 1: All 169 canonical hands × 1–5 opponents
│   └── postflop_equity.csv       # Stage 2: Stratified Preflop, Flop, and Turn dataset
├── models/
│   ├── poker_equity_model.joblib # Tuned ML equity predictor (<1ms inference)
│   └── model_metadata.json       # Cross-validation, test MAE/RMSE/R², and benchmarks
├── src/
│   ├── features.py               # Shared card-to-feature extraction (train & live UI)
│   ├── simulate_data.py          # Multi-core Monte Carlo ground-truth simulator
│   ├── train_model.py            # Hyperparameter-tuned GBDT training & validation
│   └── ev_engine.py              # Pot Odds, EV(call), and Fold/Call/Raise math
├── tests/                        # Unit, benchmark, EV, and Streamlit AppTest suite
├── app.py                        # Animated Streamlit Poker Table & Rollout Visualizer
├── pyproject.toml
└── requirements.txt
```

## Quick Start

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate Stage 1 + Stage 2 datasets & train the ML model
python src/simulate_data.py --preflop --samples 25000 --rollouts 250
python src/train_model.py

# 4. Run tests
pytest -v

# 5. Launch the animated poker table UI
streamlit run app.py
```
