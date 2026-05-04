"""
Reward shaping — contribution principale du paper FinRL-DeepSeek.

Formule :
  r(t) = ΔV(t) − ΔBH(t) + α · clip(V*(t) − V(t), 0, cap)

  ΔV(t)  = [V(t) − V(t−1)] / V(0)   : PnL normalisé de l'agent
  ΔBH(t) = [BH(t) − BH(t−1)] / V(0) : PnL normalisé du Buy & Hold
  V*(t)  : portefeuille oracle optimal (DP, jamais exposé à l'agent)
  α      : coefficient de guidage ∈ {0.1, 0.2, 0.3}
  cap    : plafond du bonus oracle (évite l'exploitation)

L'oracle est calculé uniquement sur le train set.
"""
import logging

import numpy as np

logger = logging.getLogger(__name__)


# ── Portefeuille oracle (DP gloutonne) ───────────────────────

def compute_oracle_portfolio(
    close_mat    : np.ndarray,
    initial_cash : float,
    top_k        : int = 3,
) -> np.ndarray:
    """
    Calcule le portefeuille optimal V*(t) par programmation dynamique.

    Stratégie : à chaque pas t, alloue le capital proportionnellement
    aux rendements futurs positifs des top-k tickers sur [t, t+1].
    Plus réaliste qu'une rotation 100% dans un seul actif :
    - Diversification maintenue
    - Bonus de guidage moins perturbateur pour PPO
    - Frais de transaction inclus (0.1%)

    Args:
        close_mat    : array (T, N) de prix de clôture
        initial_cash : cash initial
        top_k        : nombre de tickers dans le portefeuille oracle

    Returns:
        oracle_values : array (T,) de valeurs du portefeuille oracle
    """
    T, N   = close_mat.shape
    top_k  = min(top_k, N)
    cash   = float(initial_cash)
    shares = np.zeros(N, dtype=np.float64)
    values = np.zeros(T, dtype=np.float64)
    tc     = 0.001   # coût de transaction (même que l'agent)

    for t in range(T - 1):
        # Rendements futurs sur [t, t+1]
        fwd_returns = (close_mat[t + 1] - close_mat[t]) / (close_mat[t] + 1e-8)

        # Top-k tickers avec rendement positif
        top_idx  = np.argsort(fwd_returns)[::-1][:top_k]
        top_rets = fwd_returns[top_idx]
        pos_mask = top_rets > 0

        if not pos_mask.any():
            # Tous négatifs : rester en cash
            for i in range(N):
                if shares[i] > 0:
                    cash      += shares[i] * close_mat[t, i] * (1 - tc)
                    shares[i]  = 0.0
        else:
            top_idx  = top_idx[pos_mask]
            top_rets = top_rets[pos_mask]

            # Liquidation des positions non conservées
            for i in range(N):
                if shares[i] > 0 and i not in top_idx:
                    cash      += shares[i] * close_mat[t, i] * (1 - tc)
                    shares[i]  = 0.0

            # Allocation proportionnelle aux rendements positifs
            weights = top_rets / top_rets.sum()
            for idx, w in zip(top_idx, weights):
                budget = cash * w * 0.99   # marge sécurité
                n_buy  = int(budget / (close_mat[t, idx] * (1 + tc) + 1e-8))
                if n_buy > 0:
                    cost        = n_buy * close_mat[t, idx] * (1 + tc)
                    cash       -= cost
                    shares[idx] += n_buy

        values[t] = cash + float(np.dot(shares, close_mat[t]))

    values[T - 1] = cash + float(np.dot(shares, close_mat[T - 1]))
    logger.debug(f"Oracle (top-{top_k}) : {values[0]:,.0f} → {values[-1]:,.0f}")
    return values


# ── Portefeuille Buy & Hold équipondéré ──────────────────────

def compute_bh_portfolio(close_mat: np.ndarray, initial_cash: float) -> np.ndarray:
    """
    Portefeuille Buy & Hold : parts égales achetées au jour 0, jamais retouchées.

    Returns:
        bh_values : array (T,) de valeurs du portefeuille B&H
    """
    T, N      = close_mat.shape
    cash_per  = initial_cash / N
    shares    = np.array([cash_per / (close_mat[0, i] + 1e-8) for i in range(N)])

    values = np.array([float(np.dot(shares, close_mat[t])) for t in range(T)])
    logger.debug(f"B&H : {values[0]:,.0f} → {values[-1]:,.0f}")
    return values


# ── Fonction de reward shapée ─────────────────────────────────

class ShapedRewardFn:
    """
    Callable passé à TradingEnv comme reward_fn.

    r(t) = ΔV(t) − ΔBH(t) + α · clip(V*(t) − V(t), 0, cap)
    """

    def __init__(self, oracle_values: np.ndarray, bh_values: np.ndarray, cfg):
        self.oracle = oracle_values
        self.bh     = bh_values
        self.alpha  = cfg.ALPHA
        self.cap    = cfg.CAP * cfg.INITIAL_CASH   # cap absolu (en $)
        self.v0     = cfg.INITIAL_CASH             # normalisation

    def __call__(self, env) -> float:
        t = env.t

        v_curr = env._portfolio_value()
        v_prev = env.portfolio_value_prev

        # Composante 1 : PnL agent normalisé
        delta_v = (v_curr - v_prev) / self.v0

        # Composante 2 : PnL Buy & Hold normalisé
        delta_bh = (self.bh[t] - self.bh[t - 1]) / self.v0 if t > 0 else 0.0

        # Composante 3 : bonus oracle (guide l'agent vers l'optimal)
        oracle_gap = self.oracle[t] - v_curr
        bonus      = self.alpha * float(np.clip(oracle_gap, 0.0, self.cap)) / self.v0

        return float(delta_v - delta_bh + bonus)


# ── Constructeur ──────────────────────────────────────────────

def build_reward_fn(close_mat: np.ndarray, cfg) -> ShapedRewardFn:
    """
    Construit la fonction de reward shapée pour un dataset donné.
    Doit être appelé uniquement sur le train set.
    """
    logger.info("Calcul oracle (DP)...")
    oracle = compute_oracle_portfolio(close_mat, cfg.INITIAL_CASH)

    logger.info("Calcul Buy & Hold de référence...")
    bh = compute_bh_portfolio(close_mat, cfg.INITIAL_CASH)

    logger.info(
        f"Oracle final : {oracle[-1]:,.0f}$ | B&H final : {bh[-1]:,.0f}$ "
        f"(α={cfg.ALPHA}, cap={cfg.CAP:.0%})"
    )
    return ShapedRewardFn(oracle, bh, cfg)
