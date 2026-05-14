"""Taiwan Stock RL Strategy v2 — Optimized for Maximum Risk-Adjusted Return.

Key improvements over v1:
  1. Richer feature set: RSI, MACD-hist, ATR, Bollinger %B & width, ADX, volume ratio,
     MA-crossover signal, 1d / 5d returns, market regime label.
  2. 5-action space (hold / buy-half / buy-full / sell-half / sell-all) for
     granular position control.
  3. Sharpe-adjusted reward with drawdown penalty — mirrors the paradigm
     market-making edge model (reward / vol).
  4. Regime detection: bull / sideways / bear used as observation features AND
     to scale position sizing (time-varying aggressiveness from paradigm).
  5. Momentum/jump detection: ATR-spike flag suppresses sizing after big moves.
  6. Taiwan-accurate transaction costs: 0.1425 % buy, 0.443 % sell.
  7. Train / test split with full evaluation metrics.
"""
from __future__ import annotations

import math
import warnings

import gymnasium as gym
import numpy as np
import pandas as pd
import ta as ta_lib
import yfinance as yf
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

warnings.filterwarnings("ignore")


# ── 1. DATA & FEATURES ────────────────────────────────────────────────────────

def get_features(ticker: str = "0050.TW", start: str = "2018-01-01") -> pd.DataFrame:
    """Download OHLCV and engineer all indicators.

    Returns a DataFrame with columns ready for the environment.
    NaN rows are dropped; all columns are finite.
    """
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.empty:
        raise ValueError(f"無法取得 {ticker} 資料，請確認代號或網路連線。")

    # ── 基礎動能指標 ──
    df["RSI"] = ta_lib.momentum.RSIIndicator(df["Close"], window=14).rsi()
    _macd = ta_lib.trend.MACD(df["Close"], window_slow=26, window_fast=12, window_sign=9)
    df["MACD_hist"] = _macd.macd_diff()

    # ── 波動指標 ──
    df["ATR"] = ta_lib.volatility.AverageTrueRange(df["High"], df["Low"], df["Close"], window=14).average_true_range()
    df["ATR_norm"] = df["ATR"] / df["Close"].replace(0, np.nan)  # ATR as % of price

    _bb = ta_lib.volatility.BollingerBands(df["Close"], window=20, window_dev=2)
    df["BB_pct"] = _bb.bollinger_pband()    # %B (0=lower band, 1=upper band)
    df["BB_width"] = _bb.bollinger_wband()  # bandwidth

    # ── 趨勢強度 ──
    df["ADX"] = ta_lib.trend.ADXIndicator(df["High"], df["Low"], df["Close"], window=14).adx()

    # ── 成交量動能 ──
    vol_ma20 = df["Volume"].rolling(20).mean().replace(0, 1)
    df["Vol_ratio"] = df["Volume"] / vol_ma20

    # ── MA 趨勢訊號 ──
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA60"] = df["Close"].rolling(60).mean()
    df["MA_cross"] = (df["MA20"] - df["MA60"]) / df["Close"].replace(0, np.nan)

    # ── 短期報酬率 ──
    df["Ret1"] = df["Close"].pct_change(1)
    df["Ret5"] = df["Close"].pct_change(5)

    # ── 市場 Regime (bull / sideways / bear) → 0 / 1 / 2 ──
    # 使用 MA20 vs MA60 + ADX 判斷
    cond_bull = (df["MA20"] > df["MA60"]) & (df["ADX"] > 20)
    cond_bear = (df["MA20"] < df["MA60"]) & (df["ADX"] > 20)
    df["Regime"] = np.where(cond_bull, 0.0, np.where(cond_bear, 2.0, 1.0))

    # ── ATR 跳動旗標（近期是否有異常大波動）──
    atr_ma10 = df["ATR"].rolling(10).mean()
    df["ATR_spike"] = (df["ATR"] > atr_ma10 * 1.8).astype(float)

    feature_cols = [
        "RSI", "MACD_hist", "ATR_norm", "BB_pct", "BB_width",
        "ADX", "Vol_ratio", "MA_cross", "Ret1", "Ret5",
        "Regime", "ATR_spike",
    ]
    result = df[feature_cols + ["Close"]].dropna()

    # 標準化連續特徵（除 Regime / ATR_spike 這類類別旗標）
    for col in ["RSI", "MACD_hist", "ATR_norm", "BB_width", "ADX",
                "Vol_ratio", "MA_cross", "Ret1", "Ret5"]:
        mu = result[col].mean()
        sd = result[col].std() + 1e-8
        result[col] = (result[col] - mu) / sd

    # BB_pct 已是 0-1，不需再標準化
    result.reset_index(drop=True, inplace=True)
    return result


# ── 2. ENVIRONMENT ────────────────────────────────────────────────────────────

FEATURE_COLS = [
    "RSI", "MACD_hist", "ATR_norm", "BB_pct", "BB_width",
    "ADX", "Vol_ratio", "MA_cross", "Ret1", "Ret5",
    "Regime", "ATR_spike",
]

# 台股交易成本（百分比）
BUY_FEE  = 0.001425   # 0.1425% 手續費
SELL_FEE = 0.004430   # 0.1425% 手續費 + 0.3% 證交稅

# 動作定義
ACT_HOLD       = 0
ACT_BUY_HALF   = 1
ACT_BUY_FULL   = 2
ACT_SELL_HALF  = 3
ACT_SELL_ALL   = 4


class TaiwanStockEnv(gym.Env):
    """單股台灣股市 RL 交易環境。

    觀察空間 (15 維):
        12 個技術指標 + 持倉比例 + 未實現損益率 + 距終點比例

    動作空間 (5 個離散動作):
        0=Hold, 1=買一半現金, 2=全倉買入, 3=賣一半持股, 4=全部賣出

    獎勵函數:
        主要獎勵 = 日報酬率 / vol_ema (Sharpe 近似)
        回撤懲罰 = -2 × max(0, drawdown - 5%)
        跳動懲罰 = ATR spike 時縮小 sizing
    """

    def __init__(self, df: pd.DataFrame, initial_cash: float = 1_000_000.0):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.n_steps = len(df)
        self.initial_cash = initial_cash

        # 動作 & 觀察空間
        self.action_space = spaces.Discrete(5)
        obs_dim = len(FEATURE_COLS) + 3  # features + position_ratio + unrealised_pnl + progress
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(obs_dim,), dtype=np.float32
        )
        self.reset()

    # ── 內部狀態 ──────────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_idx      = 0
        self.cash          = self.initial_cash
        self.shares        = 0.0
        self.net_worth     = self.initial_cash
        self.peak_worth    = self.initial_cash
        self.vol_ema       = 0.02         # 波動 EMA 初始值
        self.ret_history: list[float] = []
        return self._obs(), {}

    def _price(self) -> float:
        return float(self.df["Close"].iloc[self.step_idx])

    def _portfolio_value(self) -> float:
        return self.cash + self.shares * self._price()

    def _obs(self) -> np.ndarray:
        row = self.df[FEATURE_COLS].iloc[self.step_idx].values.astype(np.float32)
        pv = self._portfolio_value()
        pos_ratio = (self.shares * self._price()) / max(pv, 1e-8)    # 持倉佔比 0~1
        unrealised = (pv - self.initial_cash) / self.initial_cash     # 總報酬率
        progress   = self.step_idx / max(self.n_steps - 1, 1)         # 時間進度 0~1
        extra = np.array([pos_ratio, unrealised, progress], dtype=np.float32)
        obs = np.concatenate([row, extra])
        return np.clip(obs, -10.0, 10.0)

    # ── Paradigm 靈感：時間變動的積極度 ──────────────────────────────────────
    def _time_mult(self) -> float:
        """早期保守 (0.85×), 中期正常 (1.0×), 晚期積極 (1.15×)."""
        p = self.step_idx / max(self.n_steps - 1, 1)
        if p < 0.20:
            return 0.85
        elif p > 0.80:
            return 1.15
        return 1.00

    # ── Paradigm 靈感：ATR spike 壓制 sizing ─────────────────────────────────
    def _atr_mult(self) -> float:
        spike = float(self.df["ATR_spike"].iloc[self.step_idx])
        return 0.5 if spike > 0.5 else 1.0

    # ── 交易執行 ──────────────────────────────────────────────────────────────

    def _execute(self, action: int):
        price = self._price()
        tm = self._time_mult() * self._atr_mult()

        if action == ACT_BUY_HALF:
            invest = self.cash * 0.50 * tm
            if invest > 0:
                shares_bought = invest / (price * (1 + BUY_FEE))
                self.shares += shares_bought
                self.cash   -= shares_bought * price * (1 + BUY_FEE)

        elif action == ACT_BUY_FULL:
            invest = self.cash * tm
            if invest > 0:
                shares_bought = invest / (price * (1 + BUY_FEE))
                self.shares += shares_bought
                self.cash   -= shares_bought * price * (1 + BUY_FEE)

        elif action == ACT_SELL_HALF:
            sell_qty = self.shares * 0.50
            if sell_qty > 0:
                proceeds = sell_qty * price * (1 - SELL_FEE)
                self.cash   += proceeds
                self.shares -= sell_qty

        elif action == ACT_SELL_ALL:
            if self.shares > 0:
                proceeds = self.shares * price * (1 - SELL_FEE)
                self.cash   += proceeds
                self.shares  = 0.0
        # ACT_HOLD → 不動

    # ── 步進 ───────────────────────────────────────────────────────────────────

    def step(self, action: int):
        prev_worth = self._portfolio_value()
        self._execute(action)
        self.step_idx += 1

        cur_worth = self._portfolio_value()
        self.net_worth = cur_worth
        self.peak_worth = max(self.peak_worth, cur_worth)

        # ── 回撤 ──
        drawdown = (self.peak_worth - cur_worth) / max(self.peak_worth, 1e-8)

        # ── 日報酬率 ──
        daily_ret = (cur_worth - prev_worth) / max(prev_worth, 1e-8)
        self.ret_history.append(daily_ret)

        # ── vol EMA（用於 Sharpe 近似）──
        self.vol_ema = 0.97 * self.vol_ema + 0.03 * abs(daily_ret)
        safe_vol = max(self.vol_ema, 1e-4)

        # ── 獎勵：Sharpe 近似 ──
        reward = daily_ret / safe_vol

        # ── 回撤懲罰（超過 8% 才扣分）──
        if drawdown > 0.08:
            reward -= (drawdown - 0.08) * 3.0

        # ── 破產保護 ──
        done = self.step_idx >= self.n_steps - 1
        if cur_worth < self.initial_cash * 0.5:
            done = True
            reward -= 20.0

        reward = float(np.clip(reward, -10.0, 10.0))
        return self._obs(), reward, done, False, {}


# ── 3. EVALUATION METRICS ────────────────────────────────────────────────────

def evaluate(model, env_df: pd.DataFrame, initial_cash: float = 1_000_000.0) -> dict:
    """Run one full episode with a trained model; return performance metrics."""
    env = TaiwanStockEnv(env_df, initial_cash=initial_cash)
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, _ = env.step(int(action))

    rets = np.array(env.ret_history)
    total_return = (env.net_worth - initial_cash) / initial_cash
    annual_return = (1 + total_return) ** (252 / max(len(rets), 1)) - 1
    sharpe = (rets.mean() / (rets.std() + 1e-8)) * math.sqrt(252)
    running_max = np.maximum.accumulate(initial_cash * np.cumprod(1 + rets))
    max_dd = float(np.max((running_max - initial_cash * np.cumprod(1 + rets)) / (running_max + 1e-8)))
    win_rate = float(np.mean(rets > 0))

    return {
        "total_return":  round(total_return  * 100, 2),
        "annual_return": round(annual_return * 100, 2),
        "sharpe":        round(sharpe, 3),
        "max_drawdown":  round(max_dd  * 100, 2),
        "win_rate":      round(win_rate * 100, 2),
        "final_worth":   round(env.net_worth, 0),
    }


# ── 4. MAIN: TRAIN & TEST ────────────────────────────────────────────────────

if __name__ == "__main__":
    TICKER      = "0050.TW"    # 換成 "2330.TW" 或其他台股
    START_DATE  = "2015-01-01"
    SPLIT_DATE  = "2023-01-01" # 訓練 / 測試切分點
    TOTAL_STEPS = 300_000      # 訓練步數；實戰建議 500_000+

    print(f"📥 下載 {TICKER} 資料並計算特徵…")
    df = get_features(TICKER, start=START_DATE)
    print(f"   資料筆數: {len(df)}  ({df['Close'].iloc[0]:.2f} → {df['Close'].iloc[-1]:.2f})")

    # 訓練 / 測試切分（依日期索引；已 reset_index，用 Close 重建日期對齊）
    raw = yf.download(TICKER, start=START_DATE, auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.reset_index(inplace=True)

    split_pos = df.index[df.index >= (raw["Date"].searchsorted(pd.Timestamp(SPLIT_DATE)) - 60)].min()
    split_pos = max(split_pos, int(len(df) * 0.70))  # 至少 70% 訓練

    train_df = df.iloc[:split_pos].reset_index(drop=True)
    test_df  = df.iloc[split_pos:].reset_index(drop=True)
    print(f"   訓練: {len(train_df)} 筆 | 測試: {len(test_df)} 筆")

    # ── 建立環境 ──
    train_env = Monitor(TaiwanStockEnv(train_df))
    eval_env  = Monitor(TaiwanStockEnv(train_df))   # eval 用訓練集驗証

    # ── PPO 模型配置 ──
    model = PPO(
        "MlpPolicy",
        train_env,
        verbose=0,
        learning_rate=2e-4,
        n_steps=2048,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,           # 鼓勵探索
        policy_kwargs={"net_arch": [256, 256, 128]},
    )

    eval_cb = EvalCallback(
        eval_env,
        eval_freq=10_000,
        n_eval_episodes=1,
        best_model_save_path="./models/",
        log_path="./logs/",
        deterministic=True,
        verbose=0,
    )

    print(f"\n🚀 開始訓練 {TOTAL_STEPS:,} 步…")
    model.learn(total_timesteps=TOTAL_STEPS, callback=eval_cb, progress_bar=True)
    model.save("./models/taiwan_stock_v2")
    print("✅ 訓練完成，模型已儲存。")

    # ── 載入最佳模型評估 ──
    import os
    best_path = "./models/best_model.zip"
    if os.path.exists(best_path):
        from stable_baselines3 import PPO as _PPO
        best_model = _PPO.load(best_path)
    else:
        best_model = model

    print("\n📊 [訓練集表現]")
    train_metrics = evaluate(best_model, train_df)
    for k, v in train_metrics.items():
        print(f"   {k:18s}: {v}")

    print("\n📊 [測試集表現] (未見過的資料)")
    test_metrics = evaluate(best_model, test_df)
    for k, v in test_metrics.items():
        print(f"   {k:18s}: {v}")

    # ── 簡單基準：買入持有 ──
    bh_return = (test_df["Close"].iloc[-1] - test_df["Close"].iloc[0]) / test_df["Close"].iloc[0]
    bh_annual = (1 + bh_return) ** (252 / max(len(test_df), 1)) - 1
    print(f"\n📈 基準 (買入持有): 總報酬 {bh_return*100:.2f}%  年化 {bh_annual*100:.2f}%")
    print(f"🤖 模型 vs 基準:   總報酬 {test_metrics['total_return']}%  "
          f"年化 {test_metrics['annual_return']}%")
