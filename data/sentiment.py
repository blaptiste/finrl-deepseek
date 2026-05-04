"""
Pipeline sentiment — scoring financier.

Stratégie (par ordre de priorité) :
  1. FinBERT  : modèle local pré-entraîné sur textes financiers (ProsusAI/finbert)
                Rapide, gratuit, reproductible — idéal pour un paper NeurIPS.
  2. Groq LLM : fallback si FinBERT non installé (limité à 100k tokens/jour gratuit).

Flux :
  Article (headline) → score ∈ {-1, 0, +1}
                     → agrégation journalière par ticker
                     → z-score rolling 60j
                     → injection dans le state RL en J+1 (no look-ahead)
"""
import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SCORE_CACHE_PATH    = Path("data/sentiment_cache.parquet")
DAILY_CACHE_PATH    = Path("data/daily_sentiment.parquet")
PARTIAL_CACHE_PATH  = Path("data/sentiment_partial.parquet")

SYSTEM_PROMPT_BATCH = (
    "You are a financial sentiment analyst. "
    "You will receive a JSON array of financial news headlines. "
    "Return ONLY a JSON object with a single key 'scores', containing an array of integers. "
    "Each integer must be: -1 (bearish), 0 (neutral), or +1 (bullish). "
    "The array must have exactly the same length as the input array. "
    'Example input: ["Stock rises", "Layoffs announced"] → {"scores": [1, -1]}'
)


# ── FinBERT (scoring local, recommandé) ───────────────────────

def _try_load_finbert():
    """Charge FinBERT si transformers est installé, sinon retourne None."""
    try:
        from transformers import pipeline
        logger.info("Chargement FinBERT (ProsusAI/finbert)...")
        pipe = pipeline(
            "text-classification",
            model     = "ProsusAI/finbert",
            tokenizer = "ProsusAI/finbert",
            device    = -1,   # CPU ; mettre 0 pour GPU
        )
        logger.info("FinBERT chargé.")
        return pipe
    except ImportError:
        return None


_FINBERT_LABEL = {"positive": 1, "negative": -1, "neutral": 0}


def _score_with_finbert(pipe, headlines: list, batch_size: int = 256) -> list:
    """Score une liste de headlines avec FinBERT (local, gratuit, rapide)."""
    truncated = [str(h)[:512] for h in headlines]
    results   = pipe(truncated, batch_size=batch_size, truncation=True)
    return [_FINBERT_LABEL.get(r["label"], 0) for r in results]


# ── Groq (fallback si FinBERT non dispo) ─────────────────────

GROQ_BATCH_SIZE    = 20
GROQ_SAVE_EVERY    = 100   # sauvegarder la progression tous les N batches


def _build_groq_client(cfg):
    from openai import OpenAI
    if not cfg.GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY manquante et FinBERT non installé.")
    return OpenAI(api_key=cfg.GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")


def _parse_retry_after(error_msg: str) -> float:
    """Extrait le délai d'attente depuis le message d'erreur Groq (ex: 'try again in 1m28s')."""
    m = re.search(r"try again in (\d+)m(\d+(?:\.\d+)?)s", str(error_msg))
    if m:
        return int(m.group(1)) * 60 + float(m.group(2)) + 2
    m = re.search(r"try again in (\d+(?:\.\d+)?)s", str(error_msg))
    if m:
        return float(m.group(1)) + 2
    return 90.0   # défaut conservateur


def _score_batch_groq(client, headlines: list, cfg, retries: int = 3) -> list:
    """Score un batch via Groq avec gestion correcte du rate limit journalier."""
    payload = json.dumps([str(h)[:300] for h in headlines])

    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model           = cfg.GROQ_MODEL,
                messages        = [
                    {"role": "system", "content": SYSTEM_PROMPT_BATCH},
                    {"role": "user",   "content": payload},
                ],
                temperature     = 0.0,
                max_tokens      = len(headlines) * 5,
                response_format = {"type": "json_object"},
            )
            raw    = resp.choices[0].message.content
            scores = json.loads(raw).get("scores", [])
            if len(scores) == len(headlines):
                return [max(-1, min(1, int(s))) for s in scores]
            return [0] * len(headlines)

        except Exception as e:
            err = str(e)
            if "429" in err:
                wait = _parse_retry_after(err)
                logger.warning(f"Rate limit Groq — attente {wait:.0f}s...")
                time.sleep(wait)
            elif attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                logger.warning(f"Batch échoué définitivement : {e}")
                return [0] * len(headlines)
    return [0] * len(headlines)


def score_news_batch(news_df: pd.DataFrame, cfg, force_recompute: bool = False) -> pd.DataFrame:
    """
    Score tous les articles.
    Utilise FinBERT en priorité (local, gratuit).
    Fallback sur Groq si FinBERT non installé.
    Sauvegarde la progression partielle tous les 100 batches.
    """
    if SCORE_CACHE_PATH.exists() and not force_recompute:
        logger.info(f"Chargement scores depuis cache : {SCORE_CACHE_PATH}")
        return pd.read_parquet(SCORE_CACHE_PATH)

    headlines = news_df.get("Headline", news_df.get("headline", pd.Series())).tolist()
    total     = len(headlines)

    # ── FinBERT (prioritaire) ─────────────────────────────────
    finbert = _try_load_finbert()
    if finbert is not None:
        logger.info(f"Scoring {total:,} articles avec FinBERT (local)...")
        scores = _score_with_finbert(finbert, headlines, batch_size=256)
        logger.info("Scoring FinBERT terminé.")

    # ── Groq (fallback) ───────────────────────────────────────
    else:
        logger.info(f"FinBERT non disponible — fallback Groq ({total:,} articles)...")
        client = _build_groq_client(cfg)
        scores = []

        # Reprendre depuis la progression partielle si elle existe
        start_idx = 0
        if PARTIAL_CACHE_PATH.exists() and not force_recompute:
            partial = pd.read_parquet(PARTIAL_CACHE_PATH)
            scores  = partial["score"].tolist()
            start_idx = len(scores)
            logger.info(f"Reprise depuis l'article {start_idx:,}")

        for i in range(start_idx, total, GROQ_BATCH_SIZE):
            batch        = headlines[i:i + GROQ_BATCH_SIZE]
            batch_scores = _score_batch_groq(client, batch, cfg)
            scores.extend(batch_scores)

            batch_num = (i - start_idx) // GROQ_BATCH_SIZE
            if batch_num % 10 == 0:
                logger.info(f"  {i + len(batch):,}/{total:,} articles scorés")

            # Sauvegarde partielle
            if batch_num % GROQ_SAVE_EVERY == GROQ_SAVE_EVERY - 1:
                partial_df = news_df.iloc[:len(scores)].copy()
                partial_df["score"] = scores
                partial_df.to_parquet(PARTIAL_CACHE_PATH)
                logger.info(f"Progression sauvegardée : {len(scores):,}/{total:,}")

            time.sleep(1.5)

    result          = news_df.copy()
    result["score"] = scores[:total]   # sécurité longueur

    SCORE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(SCORE_CACHE_PATH)
    if PARTIAL_CACHE_PATH.exists():
        PARTIAL_CACHE_PATH.unlink()   # nettoyage

    logger.info(f"Scores sauvegardés : {SCORE_CACHE_PATH}")
    return result


# ── Agrégation journalière ────────────────────────────────────

def build_daily_sentiment(scored_news: pd.DataFrame, tickers: list, cfg) -> pd.DataFrame:
    """
    Construit le signal sentiment journalier par ticker.

    Étapes :
      1. Injection en J+1 (news du jour J disponibles en J+1 seulement)
      2. Moyenne des scores par (inject_date, Ticker)
      3. Normalisation z-score rolling sur SENTIMENT_WINDOW jours

    Returns:
        DataFrame indexé par Date, colonnes = tickers, valeurs = z-score
    """
    df              = scored_news.copy()
    df["Date"]      = pd.to_datetime(df["Date"])
    # No look-ahead : on injecte les news de J en J+1
    df["inject_date"] = df["Date"] + pd.Timedelta(days=1)

    # Agrégation : moyenne par (inject_date, Ticker)
    agg = (
        df.groupby(["inject_date", "Ticker"])["score"]
        .mean()
        .unstack("Ticker")
        .reindex(columns=tickers, fill_value=0.0)
    )
    agg.index.name = "Date"

    # Normalisation z-score rolling (SENTIMENT_WINDOW jours)
    w     = cfg.SENTIMENT_WINDOW
    mu    = agg.rolling(w, min_periods=1).mean()
    sigma = agg.rolling(w, min_periods=1).std().fillna(1.0).replace(0.0, 1.0)
    z     = (agg - mu) / sigma

    return z.fillna(0.0)


# ── Point d'entrée principal ──────────────────────────────────

def load_or_build_sentiment(news_df: pd.DataFrame, tickers: list, cfg) -> pd.DataFrame:
    """
    Charge le sentiment depuis le cache ou le recalcule intégralement.
    """
    if DAILY_CACHE_PATH.exists():
        logger.info(f"Sentiment journalier chargé depuis cache : {DAILY_CACHE_PATH}")
        return pd.read_parquet(DAILY_CACHE_PATH)

    scored = score_news_batch(news_df, cfg)
    daily  = build_daily_sentiment(scored, tickers, cfg)

    DAILY_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(DAILY_CACHE_PATH)
    logger.info(f"Sentiment journalier sauvegardé : {DAILY_CACHE_PATH}")
    return daily
