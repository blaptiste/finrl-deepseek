"""
Chargement du dataset FNSPID.
Prix Nasdaq 1999–2023 + articles de news.

Format attendu (parquet ou CSV) :
  prices : colonnes [Date, Ticker, Open, High, Low, Close, Volume]
  news   : colonnes [Date, Ticker, Headline]  (Content optionnel)
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from data.indicators import add_indicators

logger = logging.getLogger(__name__)


# ── Chargement des prix ───────────────────────────────────────

def load_prices(cfg) -> dict:
    """
    Charge les prix FNSPID et ajoute les indicateurs techniques.

    Returns:
        dict {ticker: DataFrame(OHLCV + indicateurs, index=Date)}
    """
    path = Path(cfg.PRICE_DATA_PATH)
    if not path.exists():
        raise FileNotFoundError(f"Données prix introuvables : {path}")

    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)

    # Normalisation des noms de colonnes (FNSPID réel)
    df.columns = df.columns.str.strip()
    df.rename(columns={
        # Noms FNSPID réels → noms internes
        "date"        : "Date",
        "ticker"      : "Ticker",
        "Stock_symbol": "Ticker",
        "open"        : "Open",
        "high"        : "High",
        "low"         : "Low",
        "close"       : "Close",
        "Adj Close"   : "Close",   # certains fichiers FNSPID utilisent Adj Close
        "adj close"   : "Close",
        "volume"      : "Volume",
    }, inplace=True)

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()

    # Filtrer l'univers d'actifs
    if "Ticker" in df.columns:
        df = df[df["Ticker"].isin(cfg.TICKERS)]

    prices = {}
    tickers_found = df["Ticker"].unique() if "Ticker" in df.columns else cfg.TICKERS

    for ticker in tickers_found:
        tk_df = (
            df[df["Ticker"] == ticker].drop(columns=["Ticker"])
            if "Ticker" in df.columns
            else df.xs(ticker, axis=1, level=0)
        ).sort_index()

        # Colonnes OHLCV minimales
        for col in ("Open", "High", "Low", "Close", "Volume"):
            if col not in tk_df.columns:
                if col == "Volume":
                    tk_df["Volume"] = 0.0
                else:
                    raise ValueError(f"{ticker}: colonne manquante '{col}'")

        tk_df = tk_df.dropna(subset=["Close"])
        if len(tk_df) < 50:
            logger.warning(f"{ticker}: seulement {len(tk_df)} jours — ignoré")
            continue

        tk_df         = add_indicators(tk_df, cfg)
        prices[ticker] = tk_df
        logger.info(f"{ticker}: {len(tk_df)} jours ({tk_df.index[0].date()} → {tk_df.index[-1].date()})")

    logger.info(f"Chargement terminé : {len(prices)}/{len(cfg.TICKERS)} tickers")
    return prices


# ── Chargement des news ───────────────────────────────────────

def load_news(cfg) -> pd.DataFrame:
    """
    Charge les articles FNSPID.

    Returns:
        DataFrame trié par Date avec colonnes [Date, Ticker, Headline, ...]
    """
    path = Path(cfg.NEWS_DATA_PATH)
    if not path.exists():
        raise FileNotFoundError(f"Données news introuvables : {path}")

    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)

    df["Date"] = pd.to_datetime(df["Date"])

    # Normalisation colonnes FNSPID réelles
    df.rename(columns={
        "Stock_symbol" : "Ticker",
        "ticker"       : "Ticker",
        "Article_title": "Headline",
        "article_title": "Headline",
        "Lsa_summary"  : "Summary",   # on peut utiliser le résumé LSA à la place du titre complet
    }, inplace=True)

    if "Ticker" in df.columns:
        df = df[df["Ticker"].isin(cfg.TICKERS)]

    # Utiliser le résumé LSA si pas de Headline direct (plus court → moins de tokens Groq)
    if "Headline" not in df.columns and "Summary" in df.columns:
        df.rename(columns={"Summary": "Headline"}, inplace=True)

    logger.info(
        f"News chargées : {len(df):,} articles | "
        f"{df['Date'].min().date()} → {df['Date'].max().date()}"
    )
    return df.sort_values("Date").reset_index(drop=True)


# ── Split train / test ────────────────────────────────────────

def split_train_test(prices: dict, cfg) -> tuple:
    """
    Découpe temporelle stricte — le test set n'est jamais vu à l'entraînement.

    Returns:
        (train_prices, test_prices) : deux dicts {ticker: DataFrame}
    """
    train_prices, test_prices = {}, {}

    for ticker, df in prices.items():
        train = df.loc[cfg.TRAIN_START:cfg.TRAIN_END]
        test  = df.loc[cfg.TEST_START:cfg.TEST_END]
        if len(train) > 0:
            train_prices[ticker] = train.copy()
        if len(test) > 0:
            test_prices[ticker] = test.copy()

    logger.info(
        f"Train : {len(train_prices)} tickers ({cfg.TRAIN_START} → {cfg.TRAIN_END}) | "
        f"Test  : {len(test_prices)} tickers ({cfg.TEST_START} → {cfg.TEST_END})"
    )
    return train_prices, test_prices


# ── Alignement sur dates communes ─────────────────────────────

def align_prices(prices: dict) -> tuple:
    """
    Aligne tous les tickers sur leur intersection de dates de trading.

    Returns:
        (common_index, aligned_dict) : DatetimeIndex + dict {ticker: DataFrame}
    """
    common_idx = None
    for df in prices.values():
        idx        = df.dropna(subset=["Close"]).index
        common_idx = idx if common_idx is None else common_idx.intersection(idx)

    common_idx = common_idx.sort_values()
    aligned    = {tk: df.loc[common_idx].copy() for tk, df in prices.items()}

    logger.info(f"Dates communes : {len(common_idx)} jours de trading")
    return common_idx, aligned
