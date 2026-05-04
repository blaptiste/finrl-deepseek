"""
Métriques de performance pour le backtesting.

  - Sharpe Ratio (annualisé, 252 jours de trading)
  - Maximum Drawdown (%)
  - Rendement cumulé (%)
  - Calmar Ratio (rendement annualisé / |MDD|)
"""
import numpy as np
import pandas as pd


def sharpe_ratio(returns: np.ndarray, risk_free: float = 0.0, ann: int = 252) -> float:
    """
    Sharpe ratio annualisé.
    risk_free : taux sans risque journalier (défaut 0)
    """
    excess = returns - risk_free
    std    = excess.std()
    if std == 0 or np.isnan(std):
        return 0.0
    return float(excess.mean() / std * np.sqrt(ann))


def max_drawdown(values: np.ndarray) -> float:
    """
    Maximum Drawdown (valeur négative, exprimée en fraction).
    MDD = min_t [ (V(t) - peak(t)) / peak(t) ]
    """
    peak     = np.maximum.accumulate(values)
    drawdown = (values - peak) / (peak + 1e-8)
    return float(drawdown.min())


def cumulative_return(values: np.ndarray) -> float:
    """Rendement cumulé total : (V_final - V_initial) / V_initial."""
    if values[0] == 0:
        return 0.0
    return float((values[-1] - values[0]) / values[0])


def annualized_return(values: np.ndarray, ann: int = 252) -> float:
    """Rendement annualisé géométrique."""
    n_years = len(values) / ann
    if n_years <= 0 or values[0] <= 0:
        return 0.0
    return float((values[-1] / values[0]) ** (1 / n_years) - 1)


def calmar_ratio(values: np.ndarray, ann: int = 252) -> float:
    """Calmar = rendement annualisé / |MDD|."""
    mdd = abs(max_drawdown(values))
    if mdd == 0:
        return 0.0
    return float(annualized_return(values, ann) / mdd)


def compute_all_metrics(values: np.ndarray, label: str = "") -> dict:
    """Calcule l'ensemble des métriques pour une série de valeurs de portefeuille."""
    values  = np.asarray(values, dtype=np.float64)
    returns = np.diff(values) / (values[:-1] + 1e-8)

    return {
        "label"              : label,
        "sharpe"             : sharpe_ratio(returns),
        "max_drawdown_pct"   : max_drawdown(values) * 100,
        "cumulative_ret_pct" : cumulative_return(values) * 100,
        "annualized_ret_pct" : annualized_return(values) * 100,
        "calmar"             : calmar_ratio(values),
        "final_value"        : float(values[-1]),
        "n_days"             : len(values),
    }


def print_metrics_table(results: list) -> None:
    """Affiche un tableau comparatif formaté des métriques."""
    header = (
        f"{'Strategy':<32} {'Sharpe':>8} {'MDD%':>8} "
        f"{'CumRet%':>10} {'AnnRet%':>10} {'Calmar':>8} {'Final $':>14}"
    )
    sep = "─" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")
    for r in results:
        print(
            f"{r['label']:<32} "
            f"{r['sharpe']:>8.3f} "
            f"{r['max_drawdown_pct']:>8.2f} "
            f"{r['cumulative_ret_pct']:>10.2f} "
            f"{r['annualized_ret_pct']:>10.2f} "
            f"{r['calmar']:>8.3f} "
            f"{r['final_value']:>14,.2f}"
        )
    print(sep)


def metrics_to_dataframe(results: list) -> pd.DataFrame:
    """Convertit la liste de métriques en DataFrame pandas."""
    return pd.DataFrame(results).set_index("label")
