"""Configuration globale — FinRL-DeepSeek."""
import os

# ── Split temporel (jamais de look-ahead) ────────────────────
TRAIN_START = "1999-01-01"
TRAIN_END   = "2019-12-31"
TEST_START  = "2020-01-01"
TEST_END    = "2023-12-31"

# ── Univers Nasdaq ────────────────────────────────────────────
TICKERS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META",
    "NVDA", "TSLA", "INTC", "CSCO", "ADBE",
]

# ── Chemins FNSPID ────────────────────────────────────────────
PRICE_DATA_PATH = "data/fnspid/prices.parquet"
NEWS_DATA_PATH  = "data/fnspid/news.parquet"

# ── Indicateurs techniques ────────────────────────────────────
EMA_FAST    = 9
EMA_SLOW    = 21
RSI_PERIOD  = 14
MACD_FAST   = 12
MACD_SLOW   = 26
MACD_SIGNAL = 9
LOOKBACK    = 20   # fenêtre d'observation (jours)

# ── Environnement de trading ──────────────────────────────────
INITIAL_CASH     = 1_000_000.0
TRANSACTION_COST = 0.001       # 0.1% par trade (aller simple)
MAX_SHARES       = 1_000       # max shares par ticker

# ── Reward shaping ────────────────────────────────────────────
ALPHA = 0.15   # coefficient oracle — oracle top-3 moins agressif, on peut remonter
CAP   = 0.03   # cap du bonus oracle (3%)

# ── Sentiment Groq ────────────────────────────────────────────
# Clé Groq : depuis PEA-MANAGER6/config.py en priorité, sinon variable d'env
try:
    import importlib.util
    _spec = importlib.util.spec_from_file_location(
        "pea_config",
        r"C:\Users\Bapti\Documents\PEA-MANAGER6\config.py",
    )
    _pea = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_pea)
    GROQ_API_KEY = _pea.GROQ_API_KEY
except Exception:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL       = "llama-3.3-70b-versatile"
SENTIMENT_WINDOW = 60   # fenêtre rolling pour le z-score (jours)
SENTIMENT_BATCH  = 50   # articles par batch Groq

# ── PPO (stable-baselines3) ───────────────────────────────────
PPO_TIMESTEPS   = 3_000_000
PPO_N_STEPS     = 2048
PPO_BATCH_SIZE  = 64
PPO_N_EPOCHS    = 10
PPO_LR          = 3e-4
PPO_GAMMA       = 0.99
PPO_GAE_LAMBDA  = 0.95
PPO_CLIP        = 0.2
PPO_ENT_COEF    = 0.01
POLICY_NET_ARCH = [256, 256]

# ── Logging ───────────────────────────────────────────────────
LOG_LEVEL = "INFO"
