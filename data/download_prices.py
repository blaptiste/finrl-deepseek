"""
Téléchargement des prix Nasdaq via yfinance (1999-2023).
Produit data/fnspid/prices.parquet au format attendu par loader.py.

Usage :
  python data/download_prices.py
"""
import logging
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
logger = logging.getLogger(__name__)

OUT = Path("data/fnspid/prices.parquet")


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)

    dfs = []
    for ticker in cfg.TICKERS:
        logger.info(f"Téléchargement {ticker}...")
        df = yf.download(
            ticker,
            start       = cfg.TRAIN_START,
            end         = cfg.TEST_END,
            progress    = False,
            auto_adjust = True,
        )
        if df.empty:
            logger.warning(f"{ticker}: aucune donnée")
            continue

        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.columns = ["Open", "High", "Low", "Close", "Volume"]
        df["Ticker"] = ticker
        df.index.name = "Date"
        df = df.reset_index()
        dfs.append(df)
        logger.info(f"  {ticker}: {len(df)} jours ({df['Date'].iloc[0].date()} → {df['Date'].iloc[-1].date()})")

    full = pd.concat(dfs, ignore_index=True)
    full.to_parquet(OUT, index=False)
    logger.info(f"Prix sauvegardés : {OUT} ({len(full):,} lignes, {full['Ticker'].nunique()} tickers)")


if __name__ == "__main__":
    main()
