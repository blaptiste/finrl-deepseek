"""
Agent PPO via stable-baselines3.
Entraînement sur train set (1999-2019), validation continue via EvalCallback.
"""
import logging
from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

logger = logging.getLogger(__name__)


def _make_env(prices: dict, sentiment: pd.DataFrame, cfg, reward_fn=None):
    """Factory compatible DummyVecEnv."""
    from env.trading_env import TradingEnv

    def _init():
        env = TradingEnv(prices, sentiment, cfg, reward_fn=reward_fn)
        return Monitor(env)

    return _init


def train_ppo(
    train_prices    : dict,
    train_sentiment : pd.DataFrame,
    cfg,
    reward_fn       = None,
    eval_prices     : dict = None,
    eval_sentiment  : pd.DataFrame = None,
    save_path       : str = "models/ppo_finrl",
) -> PPO:
    """
    Entraîne un agent PPO.

    Args:
        train_prices    : {ticker: DataFrame} données d'entraînement
        train_sentiment : DataFrame sentiment (index=Date, colonnes=tickers)
        cfg             : objet de configuration
        reward_fn       : ShapedRewardFn ou None (PnL brut)
        eval_prices     : données pour EvalCallback (optionnel)
        eval_sentiment  : sentiment pour l'évaluation
        save_path       : chemin de sauvegarde (sans extension)

    Returns:
        Modèle PPO entraîné
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    # ── Environnement d'entraînement ──────────────────────────
    train_env = DummyVecEnv([_make_env(train_prices, train_sentiment, cfg, reward_fn)])

    # ── Callbacks ─────────────────────────────────────────────
    callbacks = []

    if eval_prices is not None:
        eval_sent = eval_sentiment if eval_sentiment is not None else train_sentiment
        eval_env  = DummyVecEnv([_make_env(eval_prices, eval_sent, cfg)])
        eval_cb   = EvalCallback(
            eval_env,
            best_model_save_path = save_path + "_best",
            log_path             = "logs/eval",
            eval_freq            = 10_000,
            n_eval_episodes      = 1,
            deterministic        = True,
            verbose              = 0,
        )
        callbacks.append(eval_cb)

    ckpt_cb = CheckpointCallback(
        save_freq   = 50_000,
        save_path   = save_path + "_checkpoints",
        name_prefix = "ppo",
    )
    callbacks.append(ckpt_cb)

    # ── Modèle PPO ────────────────────────────────────────────
    model = PPO(
        policy          = "MlpPolicy",
        env             = train_env,
        n_steps         = cfg.PPO_N_STEPS,
        batch_size      = cfg.PPO_BATCH_SIZE,
        n_epochs        = cfg.PPO_N_EPOCHS,
        learning_rate   = cfg.PPO_LR,
        gamma           = cfg.PPO_GAMMA,
        gae_lambda      = cfg.PPO_GAE_LAMBDA,
        clip_range      = cfg.PPO_CLIP,
        ent_coef        = cfg.PPO_ENT_COEF,
        policy_kwargs   = {"net_arch": cfg.POLICY_NET_ARCH},
        verbose         = 1,
        tensorboard_log = "logs/tensorboard",
    )

    logger.info(
        f"Entraînement PPO : {cfg.PPO_TIMESTEPS:,} steps | "
        f"reward_fn={'shapée' if reward_fn else 'PnL brut'} | "
        f"save → {save_path}"
    )
    model.learn(
        total_timesteps = cfg.PPO_TIMESTEPS,
        callback        = CallbackList(callbacks),
        progress_bar    = True,
    )

    model.save(save_path)
    logger.info(f"Modèle sauvegardé : {save_path}.zip")
    return model


def load_ppo(path: str) -> PPO:
    """Charge un modèle PPO sauvegardé."""
    return PPO.load(path)
