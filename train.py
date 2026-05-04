"""
Script principal — FinRL-DeepSeek.
Entraîne les 4 variantes d'agents et génère les métriques pour le paper.

Usage :
  export GROQ_API_KEY=<votre_clé>
  cd finrl_project
  python train.py [--alpha 0.2] [--timesteps 1000000] [--subset]
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

import config as cfg
from data.loader import align_prices, load_news, load_prices, split_train_test
from data.sentiment import load_or_build_sentiment
from agents.reward_shaping import build_reward_fn
from agents.ppo_agent import load_ppo, train_ppo
from eval.backtest import run_all_baselines
from eval.metrics import compute_all_metrics, metrics_to_dataframe, print_metrics_table


logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt = "%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="FinRL-DeepSeek training pipeline")
    p.add_argument("--alpha",      type=float, default=cfg.ALPHA,
                   help="Coefficient oracle reward (default: cfg.ALPHA)")
    p.add_argument("--timesteps",  type=int,   default=cfg.PPO_TIMESTEPS,
                   help="PPO timesteps par agent")
    p.add_argument("--subset",     action="store_true",
                   help="Utiliser 3 tickers seulement (debug rapide)")
    p.add_argument("--skip-train", action="store_true",
                   help="Charger les modèles sauvegardés sans réentraîner")
    return p.parse_args()


def main():
    args = parse_args()

    # Surcharger la config si nécessaire
    cfg.ALPHA          = args.alpha
    cfg.PPO_TIMESTEPS  = args.timesteps
    if args.subset:
        cfg.TICKERS = cfg.TICKERS[:3]
        logger.info(f"Mode debug : {cfg.TICKERS}")

    logger.info("=" * 60)
    logger.info("  FinRL-DeepSeek — Pipeline complet")
    logger.info(f"  α={cfg.ALPHA} | timesteps={cfg.PPO_TIMESTEPS:,}")
    logger.info("=" * 60)

    # ── 1. Données prix ───────────────────────────────────────
    logger.info("Chargement prix FNSPID...")
    prices                        = load_prices(cfg)
    train_prices, test_prices     = split_train_test(prices, cfg)

    # ── 2. Sentiment ──────────────────────────────────────────
    logger.info("Construction signal sentiment...")
    news           = load_news(cfg)
    full_sentiment = load_or_build_sentiment(news, cfg.TICKERS, cfg)

    train_sentiment = full_sentiment[full_sentiment.index <= cfg.TRAIN_END]
    test_sentiment  = full_sentiment[full_sentiment.index >= cfg.TEST_START]

    # ── 3. Oracle reward shaping (train uniquement) ───────────
    logger.info("Calcul de l'oracle DP sur le train set...")
    train_common_idx, train_aligned = align_prices(train_prices)
    close_mat_train = np.stack(
        [train_aligned[tk]["Close"].values for tk in sorted(train_prices.keys())],
        axis=1,
    )
    reward_fn = build_reward_fn(close_mat_train, cfg)

    # Sentiment nul pour les variantes sans news
    zero_sentiment = pd.DataFrame(
        0.0, index=full_sentiment.index, columns=full_sentiment.columns
    )

    # ── 4. Entraînement ───────────────────────────────────────

    if args.skip_train:
        logger.info("Chargement des modèles sauvegardés (--skip-train)...")
        model_no_news    = load_ppo("models/ppo_no_news")
        model_no_shaping = load_ppo("models/ppo_no_shaping")
        model_full       = load_ppo("models/ppo_full")

    else:
        # Variante A : RL sans news (baseline technique)
        logger.info("─── Agent A : RL sans news ───")
        model_no_news = train_ppo(
            train_prices, zero_sentiment,
            cfg       = cfg,
            save_path = "models/ppo_no_news",
        )

        # Variante B : RL + news sans shaping
        logger.info("─── Agent B : RL + news (sans shaping) ───")
        model_no_shaping = train_ppo(
            train_prices, train_sentiment,
            cfg       = cfg,
            save_path = "models/ppo_no_shaping",
        )

        # Variante C : FinRL-DeepSeek (news + reward shaping)
        logger.info("─── Agent C : FinRL-DeepSeek ───")
        model_full = train_ppo(
            train_prices, train_sentiment,
            cfg       = cfg,
            reward_fn = reward_fn,
            save_path = "models/ppo_full",
        )

    # ── 5. Backtest 2020-2023 ─────────────────────────────────
    logger.info("=== Backtest test set 2020-2023 ===")
    portfolio_series = run_all_baselines(
        test_prices, test_sentiment, cfg,
        model_no_news    = model_no_news,
        model_no_shaping = model_no_shaping,
        model_full       = model_full,
    )

    # ── 6. Métriques ──────────────────────────────────────────
    all_metrics = [
        compute_all_metrics(vals, label=name)
        for name, vals in portfolio_series.items()
    ]
    print_metrics_table(all_metrics)

    # Sauvegarde pour le paper
    Path("results").mkdir(exist_ok=True)
    metrics_to_dataframe(all_metrics).to_csv("results/metrics.csv")
    logger.info("Métriques sauvegardées : results/metrics.csv")

    for name, vals in portfolio_series.items():
        safe = name.replace(" ", "_").replace("+", "plus").replace("(", "").replace(")", "")
        np.save(f"results/{safe}.npy", vals)
    logger.info("Séries temporelles sauvegardées dans results/")


if __name__ == "__main__":
    main()
