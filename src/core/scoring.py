import numpy as np
import quantstats as qs

"""
    Default weights:
        - Return/max drawdown (Calmar): 30%
        - Sortino ratio: 20%
        - Percent positive months: 20%
        - Worst month: 15%
        - Stability (R²): 15%
"""

SCORING_LABELS_MAP = {
    "calmar": "Calmar",
    "sortino": "Sortino",
    "pos_months": "Pos Months [%]",
    "worst_month": "Worst Month [%]",
    "stability": "Stability (R²)",
    "composite_score": "Composite Score",
}

SCORING_WEIGHT = {
    "calmar": 0.30,
    "sortino": 0.20,
    "pos_months": 0.20,
    "worst_month": 0.15,
    "stability": 0.15,
}


def calculate_stability(equity):
    """Calculate R-squared of straight line fit to log equity curve."""
    log_eq = np.log(equity.replace(0, np.nan).dropna())
    if len(log_eq) < 2:
        return 0.0
    x = np.arange(len(log_eq))
    slope, intercept = np.polyfit(x, log_eq, 1)
    fitted = slope * x + intercept
    ss_res = np.sum((log_eq - fitted) ** 2)
    ss_tot = np.sum((log_eq - log_eq.mean()) ** 2)
    if ss_tot == 0:
        return 0.0
    return max(0.0, 1.0 - (ss_res / ss_tot))


def score_strategy(equity, weights=SCORING_WEIGHT):
    if equity is None or len(equity) == 0:
        return None, None

    monthly_ret = equity.resample("ME").last().pct_change().dropna()

    calmar = qs.stats.calmar(equity)
    sortino = qs.stats.sortino(equity)
    pos_months = (monthly_ret > 0).mean() if len(monthly_ret) > 0 else 0.0
    worst_month = monthly_ret.min() if len(monthly_ret) > 0 else 0.0
    stability = calculate_stability(equity)

    metrics = {
        "calmar": calmar,
        "sortino": sortino,
        "pos_months": pos_months,
        "worst_month": worst_month,
        "stability": stability,
    }

    composite_score = 0

    for key in weights:
        metric = metrics.get(key, 0)
        weight = weights.get(key, 0)
        composite_score += metric * weight

    metrics.update({"composite_score": composite_score})

    # Compute a composite score based on available metrics and weights
    # Note: for standalone strategy, weights can be applied directly or via a standard scale

    return metrics


def pretiier_score(score):
    if not score:
        return {}
    pretty = {}
    for k, v in score.items():
        label = SCORING_LABELS_MAP.get(k, k)
        if k in ("pos_months", "worst_month") and isinstance(v, (int, float)):
            pretty[label] = v * 100
        else:
            pretty[label] = v
    return pretty
