"""Statistics for comparing models on Wesnoth Bench: intervals, paired comparisons, luck adjustment, power.

Plain Python (no numpy), deterministic (seeded bootstrap), so reports are reproducible from the traces alone.

The design leans on pairing. With keyed dice, two models playing the same battle on the same seed face the same
dice for the same attacks, so comparing them battle by battle removes most of the luck and battle-difficulty
noise that separate (unpaired) averages carry. `paired` does that comparison; `power_paired_*` say how many
battles a comparison needs.
"""
from __future__ import annotations

import math
import random
import statistics as st

Z95 = 1.959964


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """95% interval for a rate k/n that behaves at 0, n and small n (unlike the normal approximation)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (0.0 if k == 0 else max(0.0, c - h), 1.0 if k == n else min(1.0, c + h))   # exact at the edges


def bootstrap(values: list[float], stat=st.fmean, reps: int = 4000, seed: int = 0) -> tuple[float, float]:
    """95% percentile-bootstrap interval of a statistic."""
    if len(values) < 2:
        v = stat(values) if values else float("nan")
        return (v, v)
    rng = random.Random(seed)
    n = len(values)
    draws = sorted(stat([values[rng.randrange(n)] for _ in range(n)]) for _ in range(reps))
    return (draws[int(0.025 * reps)], draws[int(0.975 * reps) - 1])


def summary(values: list[float]) -> dict:
    """Mean with bootstrap interval, median, and the worst and best run: report the tails, not just the middle."""
    if not values:
        return {"n": 0}
    lo, hi = bootstrap(values)
    return {"n": len(values), "mean": st.fmean(values), "ci": [lo, hi], "median": st.median(values),
            "worst": min(values), "best": max(values), "sd": st.stdev(values) if len(values) > 1 else 0.0}


def luck_adjusted(y: list[float], luck: list[float]) -> list[float]:
    """CUPED: remove the part of each outcome that dice luck predicts, keeping the mean.

    y_adj = y - theta * (luck - mean(luck)), theta = cov(y, luck) / var(luck). Luck is the engine's own measure
    (damage dealt and taken relative to what the hit chances predicted), so it is known after the fact and
    independent of the model's choices only up to which attacks it chose; use it as a variance reducer, and
    report unadjusted numbers alongside."""
    if len(y) < 3 or len(set(luck)) < 2:
        return list(y)
    my, ml = st.fmean(y), st.fmean(luck)
    var = sum((x - ml) ** 2 for x in luck)
    theta = sum((a - my) * (b - ml) for a, b in zip(y, luck)) / var
    return [a - theta * (b - ml) for a, b in zip(y, luck)]


def explained(y: list[float], x: list[float]) -> float | None:
    """Share of y's variance a straight line in x explains."""
    if len(y) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    mx, my = st.fmean(x), st.fmean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy * sxy / (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))


def paired(a: dict, b: dict, seed: int = 0) -> dict:
    """Compare two models on the battles both played: a and b map a pairing key (battle, seed) to a score.

    Returns the mean difference a - b with a bootstrap interval over pairs, the correlation between the paired
    scores (how much pairing helped), and for 0/1 outcomes the discordant counts and an exact sign-test p-value."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"pairs": 0}
    d = [a[k] - b[k] for k in keys]
    out = {"pairs": len(keys), "diff": st.fmean(d), "ci": list(bootstrap(d, seed=seed))}
    xa, xb = [a[k] for k in keys], [b[k] for k in keys]
    if len(keys) > 2 and len(set(xa)) > 1 and len(set(xb)) > 1:
        out["correlation"] = st.correlation(xa, xb)
    if set(xa) | set(xb) <= {0, 1}:
        a_only = sum(1 for k in keys if a[k] == 1 and b[k] == 0)
        b_only = sum(1 for k in keys if a[k] == 0 and b[k] == 1)
        out.update(a_only=a_only, b_only=b_only, p=sign_test(a_only, b_only))
    return out


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial test that discordant outcomes split 50/50 (McNemar's exact test)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def power_paired_binary(gap: float, discordant: float, alpha_z: float = Z95, power_z: float = 0.8416) -> int:
    """Battles needed to detect a win-rate gap with paired data, given the share of battles the two models
    decide differently (McNemar, normal approximation)."""
    if gap <= 0 or discordant <= gap * gap:
        return 0
    return math.ceil(((alpha_z * math.sqrt(discordant) + power_z * math.sqrt(discordant - gap * gap)) / gap) ** 2)


def power_paired_mean(gap: float, sd_diff: float, alpha_z: float = Z95, power_z: float = 0.8416) -> int:
    """Battles needed to detect a difference in a continuous score, given the spread of paired differences."""
    if gap <= 0:
        return 0
    return math.ceil(((alpha_z + power_z) * sd_diff / gap) ** 2)
