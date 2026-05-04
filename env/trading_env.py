"""
Environnement de trading gym-compatible — FinRL-DeepSeek.

State (par pas de temps t) :
  Pour chaque ticker (N) :
    - 10 features techniques : ret_1d, ret_5d, ret_20d, vol_ratio,
                               ema_fast_dev, ema_slow_dev, rsi,
                               macd, macd_signal, macd_hist
    - 1 feature sentiment    : z-score 60j (injection en J+1)
  Portfolio :
    - N fractions de position (valeur_ticker / valeur_totale)
    - 1 fraction cash (cash / valeur_totale)

  Dimension totale : N * 11 + N + 1 = N * 12 + 1

Action ∈ [-1, 1]^N :
  act_i > 0 → acheter act_i * cash disponible en ticker i
  act_i < 0 → vendre |act_i| * position courante en ticker i
  |act_i| < 0.01 → hold
"""
import logging

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

logger = logging.getLogger(__name__)

# Features techniques utilisées (dans cet ordre)
TECH_FEATURES = [
    "ret_1d", "ret_5d", "ret_20d",
    "vol_ratio",
    "ema_fast_dev", "ema_slow_dev",
    "rsi",
    "macd", "macd_signal", "macd_hist",
]
N_TECH = len(TECH_FEATURES)   # 10


class TradingEnv(gym.Env):
    """Environnement de trading multi-actifs pour l'entraînement PPO."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        prices    : dict,            # {ticker: DataFrame avec indicateurs}
        sentiment : pd.DataFrame,    # index=Date, colonnes=tickers, valeurs=z-score
        cfg,
        reward_fn = None,            # callable(env) → float  |  None = PnL brut normalisé
    ):
        super().__init__()

        self.cfg       = cfg
        self.tickers   = sorted(prices.keys())
        self.n         = len(self.tickers)
        self.reward_fn = reward_fn

        self._build_data(prices, sentiment)

        obs_dim = self.n * (N_TECH + 1) + self.n + 1
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.n,), dtype=np.float32
        )

        self._portfolio_value_prev = float(cfg.INITIAL_CASH)

    # ── Construction des matrices de données ──────────────────

    def _build_data(self, prices: dict, sentiment: pd.DataFrame):
        """Aligne prix et sentiment sur l'intersection des dates de trading."""
        common_idx = None
        for ticker in self.tickers:
            idx        = prices[ticker].dropna(subset=["Close"]).index
            common_idx = idx if common_idx is None else common_idx.intersection(idx)

        self.dates  = common_idx.sort_values()
        self.n_days = len(self.dates)

        # Matrice des prix de clôture (T, N)
        self.close_mat = np.stack(
            [prices[tk].loc[self.dates, "Close"].values for tk in self.tickers],
            axis=1,
        ).astype(np.float64)

        # Matrice des features techniques (T, N, N_TECH)
        tech_list = []
        for tk in self.tickers:
            feat = (
                prices[tk]
                .loc[self.dates, TECH_FEATURES]
                .fillna(0.0)
                .values
            )
            tech_list.append(feat)
        self.tech_mat = np.stack(tech_list, axis=1)  # (T, N, N_TECH)

        # Matrice sentiment (T, N) — 0 si ticker absent ou date manquante
        sent_aligned  = sentiment.reindex(self.dates, fill_value=0.0)
        self.sent_mat = np.zeros((self.n_days, self.n), dtype=np.float64)
        for i, tk in enumerate(self.tickers):
            if tk in sent_aligned.columns:
                self.sent_mat[:, i] = sent_aligned[tk].fillna(0.0).values

        logger.info(
            f"TradingEnv : {self.n} tickers × {self.n_days} jours "
            f"({self.dates[0].date()} → {self.dates[-1].date()})"
        )

    # ── Interface Gymnasium ───────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Démarrer après LOOKBACK jours (historique suffisant pour les indicateurs)
        self.t      = self.cfg.LOOKBACK
        self.cash   = float(self.cfg.INITIAL_CASH)
        self.shares = np.zeros(self.n, dtype=np.float64)
        self._portfolio_value_prev = self.cash

        return self._get_obs().astype(np.float32), {}

    def step(self, action: np.ndarray):
        self._execute_trades(action)

        self.t += 1
        done = self.t >= self.n_days - 1

        portfolio_value = self._portfolio_value()

        if self.reward_fn is not None:
            reward = self.reward_fn(self)
        else:
            # Reward de base : rendement normalisé par la valeur initiale
            reward = (portfolio_value - self._portfolio_value_prev) / self.cfg.INITIAL_CASH

        self._portfolio_value_prev = portfolio_value

        info = {"portfolio_value": portfolio_value, "t": self.t, "date": str(self.current_date.date())}
        return self._get_obs().astype(np.float32), float(reward), done, False, info

    # ── Exécution des ordres ──────────────────────────────────

    def _execute_trades(self, action: np.ndarray):
        """
        Traduit le vecteur d'action en ordres d'achat/vente.
        Les achats sont limités par le cash disponible.
        Les ventes sont limitées par les positions courantes.
        Les coûts de transaction sont appliqués sur chaque aller.
        """
        closes = self.close_mat[self.t]

        for i, act in enumerate(np.clip(action, -1.0, 1.0)):
            price = closes[i]
            if price <= 0:
                continue

            if act > 0.01:   # ── Achat ─────────────────────
                # Montant à dépenser (fraction du cash, marge 5%)
                amount  = act * self.cash * 0.95
                n_buy   = int(amount / (price * (1 + self.cfg.TRANSACTION_COST)))
                n_buy   = min(n_buy, self.cfg.MAX_SHARES - int(self.shares[i]))
                if n_buy > 0:
                    cost = n_buy * price * (1 + self.cfg.TRANSACTION_COST)
                    if cost <= self.cash:
                        self.cash      -= cost
                        self.shares[i] += n_buy

            elif act < -0.01:  # ── Vente ──────────────────
                n_sell = int(abs(act) * self.shares[i])
                if n_sell > 0:
                    proceeds       = n_sell * price * (1 - self.cfg.TRANSACTION_COST)
                    self.cash     += proceeds
                    self.shares[i] -= n_sell

    # ── Valeur et observation ─────────────────────────────────

    def _portfolio_value(self) -> float:
        return self.cash + float(np.dot(self.shares, self.close_mat[self.t]))

    def _get_obs(self) -> np.ndarray:
        # Features techniques (N * N_TECH,)
        tech = self.tech_mat[self.t].flatten()

        # Sentiment (N,)
        sent = self.sent_mat[self.t]

        # Fractions de position par ticker (N,)
        total    = self._portfolio_value()
        pos_val  = self.shares * self.close_mat[self.t]
        pos_frac = pos_val / (total + 1e-8)

        # Fraction cash (1,)
        cash_frac = np.array([self.cash / (total + 1e-8)])

        obs = np.concatenate([tech, sent, pos_frac, cash_frac])
        # Nettoyer les NaN/Inf avant de passer au réseau de neurones
        return np.clip(np.nan_to_num(obs, nan=0.0, posinf=5.0, neginf=-5.0), -10.0, 10.0)

    # ── Propriétés utilitaires ────────────────────────────────

    @property
    def current_prices(self) -> np.ndarray:
        return self.close_mat[self.t]

    @property
    def current_date(self) -> pd.Timestamp:
        return self.dates[self.t]

    @property
    def portfolio_value_prev(self) -> float:
        return self._portfolio_value_prev
