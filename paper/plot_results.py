"""
Génération des figures pour le paper FinRL-DeepSeek.
Produit 3 figures dans paper/figures/ :
  1. portfolio_values.pdf  — évolution des 4 stratégies sur 2020-2023
  2. drawdown.pdf          — drawdown comparatif
  3. ablation_bar.pdf      — barplot métriques ablation

Usage :
  cd finrl_project
  python paper/plot_results.py
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

sys.path.insert(0, str(Path(__file__).parent.parent))

# ── Config ────────────────────────────────────────────────────
OUT_DIR = Path("paper/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

STRATEGIES = {
    "Buy & Hold"              : ("Buy_&_Hold.npy",              "#2c7bb6", "-",  2.0),
    "RL sans news"            : ("RL_sans_news.npy",            "#636363", "--", 1.2),
    "RL + news (sans shaping)": ("RL_plus_news_sans_shaping.npy","#d7191c", "-.", 1.2),
    "FinRL-DeepSeek"          : ("FinRL-DeepSeek.npy",          "#1a9641", "-",  2.0),
}

METRICS = {
    "Buy & Hold"              : dict(sharpe=0.936, mdd=-55.87, calmar=0.591),
    "RL sans news"            : dict(sharpe=0.579, mdd=-53.75, calmar=0.271),
    "RL + news\n(sans shaping)": dict(sharpe=0.572, mdd=-43.61, calmar=0.310),
    "FinRL-DeepSeek"          : dict(sharpe=0.877, mdd=-35.11, calmar=0.638),
}

STYLE = {
    "font.family"  : "serif",
    "font.size"    : 11,
    "axes.spines.top"   : False,
    "axes.spines.right" : False,
    "axes.grid"    : True,
    "grid.alpha"   : 0.3,
    "grid.linestyle": "--",
}
plt.rcParams.update(STYLE)


def load_series() -> dict:
    """Charge les séries numpy depuis results/."""
    series = {}
    for label, (fname, color, ls, lw) in STRATEGIES.items():
        path = Path("results") / fname
        if not path.exists():
            # Essayer variantes de nom
            safe = label.replace(" ", "_").replace("+", "plus") \
                        .replace("(", "").replace(")", "").replace("&", "&")
            for p in Path("results").glob("*.npy"):
                if safe.lower().replace("_", "") in p.stem.lower().replace("_", ""):
                    path = p
                    break
        if path.exists():
            series[label] = (np.load(path), color, ls, lw)
        else:
            print(f"[WARN] Fichier introuvable : {fname}")
    return series


def make_date_index(n: int, start: str = "2020-01-02"):
    """Génère un index de dates de trading approximatif."""
    import pandas as pd
    idx = pd.bdate_range(start=start, periods=n)
    return idx


# ── Figure 1 : évolution des portefeuilles ───────────────────

def plot_portfolio_values(series: dict):
    fig, ax = plt.subplots(figsize=(9, 4.5))

    for label, (vals, color, ls, lw) in series.items():
        dates = make_date_index(len(vals))
        ax.plot(dates, vals / 1e6, label=label, color=color,
                linestyle=ls, linewidth=lw, alpha=0.9)

    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio value (M$)")
    ax.set_title("Portfolio value — Nasdaq test set (2020–2023)", fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.1fM"))
    ax.legend(framealpha=0.9, fontsize=9)
    fig.tight_layout()

    out = OUT_DIR / "portfolio_values.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(str(out).replace(".pdf", ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved : {out}")


# ── Figure 2 : drawdown ──────────────────────────────────────

def compute_drawdown(values: np.ndarray) -> np.ndarray:
    peak = np.maximum.accumulate(values)
    return (values - peak) / (peak + 1e-8) * 100


def plot_drawdown(series: dict):
    fig, ax = plt.subplots(figsize=(9, 4))

    for label, (vals, color, ls, lw) in series.items():
        dates = make_date_index(len(vals))
        dd    = compute_drawdown(vals)
        ax.fill_between(dates, dd, 0, alpha=0.15, color=color)
        ax.plot(dates, dd, label=label, color=color, linestyle=ls, linewidth=lw)

    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown (%)")
    ax.set_title("Drawdown — Nasdaq test set (2020–2023)", fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.legend(framealpha=0.9, fontsize=9)
    fig.tight_layout()

    out = OUT_DIR / "drawdown.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(str(out).replace(".pdf", ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved : {out}")


# ── Figure 3 : ablation barplot ──────────────────────────────

def plot_ablation():
    labels  = list(METRICS.keys())
    sharpes = [m["sharpe"] for m in METRICS.values()]
    mdds    = [abs(m["mdd"]) for m in METRICS.values()]
    calmars = [m["calmar"] for m in METRICS.values()]

    colors = ["#2c7bb6", "#636363", "#d7191c", "#1a9641"]
    x      = np.arange(len(labels))
    width  = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))

    for ax, values, ylabel, title in zip(
        axes,
        [sharpes, mdds, calmars],
        ["Sharpe ratio (annualized)", "|Max Drawdown| (%)", "Calmar ratio"],
        ["Sharpe ratio", "Max Drawdown (absolute)", "Calmar ratio"],
    ):
        bars = ax.bar(x, values, color=colors, edgecolor="white", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5, ha="center")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontweight="bold", fontsize=10)

        # Annotations
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(values) * 0.02,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

        # Mettre FinRL-DeepSeek en évidence
        bars[-1].set_edgecolor("#1a9641")
        bars[-1].set_linewidth(2)

    fig.suptitle("Ablation study — component contributions", fontweight="bold", fontsize=12)
    fig.tight_layout()

    out = OUT_DIR / "ablation_bar.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(str(out).replace(".pdf", ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved : {out}")


# ── Main ──────────────────────────────────────────────────────

def main():
    series = load_series()

    if series:
        plot_portfolio_values(series)
        plot_drawdown(series)
    else:
        print("[WARN] Aucune série chargée — figures 1 et 2 ignorées.")
        print("       Lance d'abord train.py pour générer results/*.npy")

    plot_ablation()
    print(f"\nFigures disponibles dans {OUT_DIR}/")


if __name__ == "__main__":
    main()
