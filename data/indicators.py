"""
Indicateurs techniques — adapté depuis PEA-Manager/engine.py.
Traitement batch sur DataFrame single-ticker (OHLCV).
"""
import numpy as np
import pandas as pd


def calc_ema(prices: pd.Series, period: int) -> pd.Series:
    return prices.ewm(span=period, adjust=False).mean()


def calc_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    delta = prices.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_g = gain.ewm(com=period - 1, adjust=False).mean()
    avg_l = loss.ewm(com=period - 1, adjust=False).mean()
    rs    = avg_g / avg_l.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(50.0)


def calc_macd(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    ema_fast    = calc_ema(prices, fast)
    ema_slow    = calc_ema(prices, slow)
    macd_line   = ema_fast - ema_slow
    signal_line = calc_ema(macd_line, signal)
    histogram   = macd_line - signal_line
    return pd.DataFrame(
        {"macd": macd_line, "signal": signal_line, "hist": histogram},
        index=prices.index,
    )


def add_indicators(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """
    Ajoute EMA, RSI, MACD et features de returns à un DataFrame OHLCV.
    Colonnes attendues : Open, High, Low, Close, Volume.
    Toutes les nouvelles colonnes sont normalisées pour être injectées
    directement dans le vecteur d'observation de l'environnement RL.
    """
    df    = df.copy()
    close = df["Close"]

    # ── EMA ──────────────────────────────────────────────────
    ema_fast = calc_ema(close, cfg.EMA_FAST)
    ema_slow = calc_ema(close, cfg.EMA_SLOW)
    # Déviation relative par rapport au prix (sans unité)
    df["ema_fast_dev"] = (close - ema_fast) / ema_fast
    df["ema_slow_dev"] = (close - ema_slow) / ema_slow

    # ── RSI normalisé [0, 1] ─────────────────────────────────
    df["rsi"] = calc_rsi(close, cfg.RSI_PERIOD) / 100.0

    # ── MACD normalisé par le prix ────────────────────────────
    macd_df = calc_macd(close, cfg.MACD_FAST, cfg.MACD_SLOW, cfg.MACD_SIGNAL)
    df["macd"]        = macd_df["macd"]   / close
    df["macd_signal"] = macd_df["signal"] / close
    df["macd_hist"]   = macd_df["hist"]   / close

    # ── Returns ───────────────────────────────────────────────
    df["ret_1d"]  = close.pct_change(1)
    df["ret_5d"]  = close.pct_change(5)
    df["ret_20d"] = close.pct_change(20)

    # ── Volume ratio (vol_t / moyenne 20j) ───────────────────
    vol_ma = df["Volume"].rolling(20).mean().replace(0, np.nan)
    df["vol_ratio"] = df["Volume"] / vol_ma

    return df
