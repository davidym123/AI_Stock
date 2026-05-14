# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PPO/DQN-based reinforcement learning stock trading agent with two distinct subsystems:

1. **`Stocks trading using RL/`** — Classical DQN pipeline with custom Gym environment (PyTorch + `ptan`)
2. **`Stock AI_taiwan_v2.py` / `Stock AI_8358.py`** — Modern PPO strategies via `stable_baselines3` targeting Taiwan stocks

## Running the Code

Use the workspace venv at `../../.venv/`:

```bash
# Activate venv (macOS/Linux)
source ../../.venv/bin/activate

# Train DQN feed-forward model
cd "Stocks trading using RL"
python train_model.py --run my_run --data data/YNDX_160101_161231.csv

# Train DQN convolutional model
python train_model_conv.py --run my_conv_run --data data/YNDX_160101_161231.csv --bars 50

# Run trained model inference
python run_model.py -d data/test.csv -m saves/my_run/mean_val-0.data -n test_run --bars 50

# Taiwan PPO strategies (self-contained, fetch data via yfinance)
python "Stock AI_taiwan_v2.py"
python "Stock AI_8358.py"

# Web dashboard
cd Test && python stkdash.py
```

## Running Tests

```bash
cd "Stocks trading using RL"
python -m pytest tests/ -v

# Single test file
python -m pytest tests/test_environ.py -v
```

## Architecture

### DQN System (`Stocks trading using RL/`)

**Data flow:**
1. `lib/data.py` — Loads CSV (`<OPEN>`, `<HIGH>`, `<LOW>`, `<CLOSE>`, `<VOL>` columns), normalizes prices relative to open, filters flat bars
2. `lib/environ.py` — `StocksEnv` custom Gym env; 3 actions: Skip/Buy/Close; reward = % profit minus commission; state = N bars of OHLCV history + position flag + open profit
3. `lib/models.py` — `SimpleFFDQN` (advantage stream), `DQNConv1D`, `DQNConv1DLarge`, `NoisyLinear`
4. `train_model.py` / `train_model_conv.py` — DQN training loop using `ptan.experience.ExperienceSourceFirstLast`, epsilon-greedy decay, target network sync every 1000 steps
5. `lib/validation.py` / `lib/common.py` — Validation on held-out data, metric tracking

**Key hyperparameters (hardcoded in train scripts):**
- Replay buffer: 100,000 | Batch: 32 | LR: 0.0001 | Gamma: 0.99
- Epsilon: 1.0 → 0.1 over 1M steps | Validate every 100k steps

### PPO System (`Stock AI_taiwan_v2.py`, `Stock AI_8358.py`)

- **Data**: `yfinance` download + `ta` library for RSI, MACD, ATR, Bollinger Bands, ADX, volume ratios, MA crossovers
- **Environment**: 5-action space (hold / buy-half / buy-full / sell-half / sell-all), Sharpe-ratio adjusted reward with drawdown penalty, Taiwan transaction costs
- **Training**: `stable_baselines3.PPO` with `EvalCallback` writing to `./logs/` and `./models/`
- **Market regime detection**: bull/sideways/bear classification embedded in state

### Experimental (`Test/`, `Mystk - GA DQA001.py`)

- `Test/Mystk.py`, `stk_Eason.py`: OpenAI ChatGPT integration for dynamic indicator generation — require `OPENAI_API_KEY` env var (do **not** hardcode keys)
- `Test/stkdash.py`: Plotly Dash dashboard
- `Mystk - GA DQA001.py`: Genetic Algorithm + DQN hybrid

## Key Constraints

- **Data format**: CSVs must have headers `<OPEN>`, `<HIGH>`, `<LOW>`, `<CLOSE>`, `<VOL>` for the DQN system. Taiwan strategies use `yfinance` directly.
- **GPU**: Pass `--cuda` flag to `train_model.py`; PPO scripts auto-detect.
- **Saved models**: DQN saves to `Stocks trading using RL/saves/<run_name>/`; PPO saves to `./models/`.
- **`ptan` library**: Required for DQN system; not on PyPI as a standard package — may need manual install.
