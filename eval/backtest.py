"""
Backtest sur le test set 2020-2023.

4 stratégies comparées :
  1. Buy & Hold équipondéré
  2. RL sans news (indicateurs techniques seuls)
  3. RL + news (sentiment Groq, sans reward shaping)
  4. FinRL-DeepSeek : RL + news + reward shaping (notre agent)
"""
import logging

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from agents.reward_shaping import compute_bh_portfolio
from env.trading_env import TradingEnv

logger = logging.getLogger(__name__)


# ── Exécution d'un épisode complet ───────────────────────────

def run_episode(model: PPO, env: TradingEnv) -> np.ndarray:
    """
    Exécute un épisode déterministe avec un modèle PPO entraîné.

    Returns:
        values : array (T,) des valeurs de portefeuille à chaque pas
    """
    obs, _  = env.reset()
    values  = [env.cfg.INITIAL_CASH]
    done    = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        values.append(info["portfolio_value"])
        done = terminated or truncated

    return np.array(values)


# ── Baseline Buy & Hold ───────────────────────────────────────

def run_bh_baseline(prices: dict, cfg) -> np.ndarray:
    """Buy & Hold équipondéré sur le test set."""
    tickers    = sorted(prices.keys())
    common_idx = None
    for tk in tickers:
        idx        = prices[tk].dropna(subset=["Close"]).index
        common_idx = idx if common_idx is None else common_idx.intersection(idx)

    common_idx = common_idx.sort_values()
    close_mat  = np.stack(
        [prices[tk].loc[common_idx, "Close"].values for tk in tickers], axis=1
    )
    return compute_bh_portfolio(close_mat, cfg.INITIAL_CASH)


# ── Orchestrateur ─────────────────────────────────────────────

def run_all_baselines(
    test_prices      : dict,
    test_sentiment   : pd.DataFrame,
    cfg,
    model_no_news    : PPO = None,
    model_no_shaping : PPO = None,
    model_full       : PPO = None,
) -> dict:
    """
    Exécute les 4 stratégies sur le test set et retourne leurs séries de valeurs.

    Returns:
        dict {strategy_name: np.ndarray}
    """
    # Sentiment nul = pas de signal (pour la variante sans news)
    zero_sent = pd.DataFrame(
        0.0, index=test_sentiment.index, columns=test_sentiment.columns
    )

    results = {}

    # 1. Buy & Hold
    logger.info("Backtest — Buy & Hold équipondéré")
    results["Buy & Hold"] = run_bh_baseline(test_prices, cfg)

    # 2. RL sans news
    if model_no_news is not None:
        logger.info("Backtest — RL sans news")
        env = TradingEnv(test_prices, zero_sent, cfg)
        results["RL sans news"] = run_episode(model_no_news, env)

    # 3. RL + news sans shaping
    if model_no_shaping is not None:
        logger.info("Backtest — RL + news (sans shaping)")
        env = TradingEnv(test_prices, test_sentiment, cfg)
        results["RL + news (sans shaping)"] = run_episode(model_no_shaping, env)

    # 4. Notre agent
    if model_full is not None:
        logger.info("Backtest — FinRL-DeepSeek (RL + news + shaping)")
        env = TradingEnv(test_prices, test_sentiment, cfg)
        results["FinRL-DeepSeek"] = run_episode(model_full, env)

    for name, vals in results.items():
        logger.info(
            f"  {name:<32} : {vals[0]:>12,.0f}$ → {vals[-1]:>12,.0f}$ "
            f"({(vals[-1]/vals[0]-1)*100:+.1f}%)"
        )

    return results
