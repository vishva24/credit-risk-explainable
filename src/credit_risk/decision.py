"""Turn risk into decisions and money."""

import numpy as np

from .config import CUTOFF, LOSS, MARGIN, TARGET_APPROVE, TARGET_REJECT


def bands(p, y, target_approve: float = TARGET_APPROVE, target_reject: float = TARGET_REJECT) -> tuple[float, float]:
    """Widest auto-approve and auto-reject bands that still meet the two quality rules."""
    p, y = np.asarray(p), np.asarray(y)
    order = np.argsort(p)
    ps, ys = p[order], y[order]
    n = np.arange(1, len(ys) + 1)
    ok_low = np.flatnonzero(np.cumsum(ys) / n <= target_approve)
    low = float(ps[ok_low.max()]) if len(ok_low) else -1.0
    ok_high = np.flatnonzero(np.cumsum(ys[::-1]) / n >= target_reject)
    high = float(ps[::-1][ok_high.max()]) if len(ok_high) else 2.0
    return low, max(high, float(np.nextafter(low, 1)))


def outcome(p, low: float, high: float):
    p = np.asarray(p)
    return np.where(p <= low, "auto-approve", np.where(p >= high, "auto-reject", "review"))


def automation_rate(p, low: float, high: float) -> float:
    return float(np.mean(outcome(p, low, high) != "review"))


def profit_pct(p, y, amount, cutoff: float = CUTOFF, margin: float = MARGIN, loss: float = LOSS) -> float:
    """Profit of approving everyone below the cut-off, in % of the total amount requested."""
    p, y, amount = np.asarray(p), np.asarray(y), np.asarray(amount, dtype=float)
    value = np.where(y == 1, -loss, margin) * amount
    return float(100 * value[p < cutoff].sum() / amount.sum())
