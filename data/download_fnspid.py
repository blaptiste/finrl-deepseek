"""
Téléchargement et préparation du dataset FNSPID.

Source : Hugging Face — Zihan1004/FNSPID
Version filtrée Nasdaq-100 disponible : benstaf/FNSPID-filtered-nasdaq-100

Usage :
  pip install huggingface_hub datasets pyarrow
  python data/download_fnspid.py [--filtered]
"""
import argparse
import logging
import zipfile
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
logger = logging.getLogger(__name__)

OUT_DIR = Path("data/fnspid")


def download_filtered(out_dir: Path):
    """
    Télécharge la version filtrée Nasdaq-100 (benstaf/FNSPID-filtered-nasdaq-100).
    Beaucoup plus légère que le dataset complet (30 GB).
    """
    from datasets import load_dataset

    logger.info("Téléchargement FNSPID filtré Nasdaq-100 (benstaf)...")
    ds = load_dataset("benstaf/FNSPID-filtered-nasdaq-100")

    for split_name, split_ds in ds.items():
        df = split_ds.to_pandas()
        logger.info(f"  Split '{split_name}' : {len(df):,} lignes, colonnes : {list(df.columns)}")

    # On fusionne tous les splits
    df = pd.concat([s.to_pandas() for s in ds.values()], ignore_index=True)
    logger.info(f"Dataset fusionné : {len(df):,} lignes")

    # Détecter si c'est des prix ou des news selon les colonnes
    cols = set(df.columns)
    if {"Close", "Open", "High", "Low"} & cols or {"close", "open"} & cols:
        _save_prices(df, out_dir)
    elif {"Article_title", "Stock_symbol", "Headline"} & cols:
        _save_news(df, out_dir)
    else:
        # Sauvegarder brut
        out = out_dir / "fnspid_filtered_raw.parquet"
        df.to_parquet(out)
        logger.info(f"Données brutes sauvegardées : {out}")
        logger.warning(f"Colonnes inconnues : {list(df.columns)} — vérifier le format")


def download_full(out_dir: Path):
    """
    Télécharge le dataset complet FNSPID (Zihan1004/FNSPID) via HuggingFace Hub.
    ~30 GB — nécessite beaucoup d'espace disque.
    """
    from huggingface_hub import hf_hub_download

    logger.info("Téléchargement prix FNSPID (full_history.zip)...")
    zip_path = hf_hub_download(
        repo_id   = "Zihan1004/FNSPID",
        filename  = "Stock_price/full_history.zip",
        repo_type = "dataset",
        local_dir = str(out_dir / "raw"),
    )

    logger.info(f"Extraction : {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(out_dir / "raw" / "prices")

    logger.info("Téléchargement news FNSPID (nasdaq_exteral_data.csv)...")
    news_path = hf_hub_download(
        repo_id   = "Zihan1004/FNSPID",
        filename  = "Stock_news/nasdaq_exteral_data.csv",
        repo_type = "dataset",
        local_dir = str(out_dir / "raw"),
    )

    logger.info("Conversion en parquet unifié...")
    _convert_prices(out_dir / "raw" / "prices", out_dir)
    _convert_news(Path(news_path), out_dir)


def _convert_prices(price_dir: Path, out_dir: Path):
    """
    Fusionne les fichiers CSV individuels (un par ticker) en prices.parquet.
    Format FNSPID : Date, Open, High, Low, Close, Adj Close, Volume
    """
    dfs = []
    for csv_file in sorted(price_dir.glob("*.csv")):
        ticker = csv_file.stem.upper()
        df     = pd.read_csv(csv_file)
        df["Ticker"] = ticker
        # Utiliser Adj Close comme Close si présent
        if "Adj Close" in df.columns and "Close" not in df.columns:
            df.rename(columns={"Adj Close": "Close"}, inplace=True)
        elif "Adj Close" in df.columns:
            df["Close"] = df["Adj Close"]
        dfs.append(df)

    full = pd.concat(dfs, ignore_index=True)
    full["Date"] = pd.to_datetime(full["Date"])
    _save_prices(full, out_dir)


def _convert_news(csv_path: Path, out_dir: Path):
    """Convertit le CSV news en parquet avec les bonnes colonnes."""
    logger.info(f"Lecture news : {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    _save_news(df, out_dir)


def _save_prices(df: pd.DataFrame, out_dir: Path):
    """Sauvegarde le DataFrame prix en parquet normalisé."""
    # Normaliser les colonnes
    df.rename(columns={
        "Adj Close"   : "Close",
        "adj close"   : "Close",
        "Stock_symbol": "Ticker",
        "ticker"      : "Ticker",
        "date"        : "Date",
    }, inplace=True)

    required = ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]
    missing  = [c for c in required if c not in df.columns]
    if missing:
        logger.warning(f"Colonnes prix manquantes : {missing}")

    df["Date"] = pd.to_datetime(df["Date"])
    out        = out_dir / "prices.parquet"
    df.to_parquet(out, index=False)
    logger.info(
        f"Prix sauvegardés : {out} "
        f"({len(df):,} lignes, {df['Ticker'].nunique()} tickers)"
    )


def _save_news(df: pd.DataFrame, out_dir: Path):
    """Sauvegarde le DataFrame news en parquet normalisé."""
    # Colonnes FNSPID réelles → noms internes
    df.rename(columns={
        "Stock_symbol" : "Ticker",
        "Article_title": "Headline",
        "article_title": "Headline",
    }, inplace=True)

    # Garder uniquement les colonnes utiles
    keep = [c for c in ["Date", "Ticker", "Headline", "Lsa_summary", "Url"] if c in df.columns]
    df   = df[keep].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df   = df.dropna(subset=["Date"])

    out  = out_dir / "news.parquet"
    df.to_parquet(out, index=False)
    logger.info(
        f"News sauvegardées : {out} "
        f"({len(df):,} articles, {df['Date'].min().date()} → {df['Date'].max().date()})"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--filtered", action="store_true",
        help="Télécharger la version filtrée Nasdaq-100 (recommandé, beaucoup plus légère)",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.filtered:
        download_filtered(OUT_DIR)
    else:
        download_full(OUT_DIR)

    logger.info("=== Téléchargement terminé ===")
    logger.info(f"Fichiers disponibles dans {OUT_DIR}/ :")
    for f in sorted(OUT_DIR.glob("*.parquet")):
        size_mb = f.stat().st_size / 1e6
        logger.info(f"  {f.name:30s} {size_mb:8.1f} MB")


if __name__ == "__main__":
    main()
