"""Bootstrap confidence intervals for the evaluation metrics (percentile method)."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import Any

Record = dict[str, Any]
Metric = Callable[[Sequence[Record]], float]


def _mean(key: str) -> Metric:
    return lambda rs: sum(float(r[key]) for r in rs) / len(rs) if rs else 0.0


def _ratio(num: str, den: str) -> Metric:
    return lambda rs: sum(float(r[num]) for r in rs) / max(sum(float(r[den]) for r in rs), 1)


def _cost(rs: Sequence[Record]) -> float:
    return sum(s["reference_cost_usd"] for r in rs for s in r["steps"]) / len(rs) if rs else 0.0


METRICS: dict[str, Metric] = {
    "exact_match": _mean("em"),
    "f1": _mean("f1"),
    "citation_precision": _ratio("cite_correct", "cite_total"),
    "citation_recall": _ratio("gold_found", "gold_total"),
    "seconds_per_question": _mean("seconds"),
    "reference_cost_usd_per_question": _cost,
}


def bootstrap(
    records: Sequence[Record], metric: Metric, *, samples: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Return (value, 2.5th percentile, 97.5th percentile) by resampling questions."""
    rng = random.Random(seed)
    n = len(records)
    values = sorted(metric([records[rng.randrange(n)] for _ in range(n)]) for _ in range(samples))
    return metric(records), values[int(0.025 * samples)], values[int(0.975 * samples) - 1]


def paired_difference(
    a: Sequence[Record],
    b: Sequence[Record],
    metric: Metric,
    *,
    samples: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap of ``metric(a) - metric(b)`` resampling the same questions in both systems."""
    by_id = {r["id"]: r for r in b}
    pairs = [(r, by_id[r["id"]]) for r in a if r["id"] in by_id]
    if not pairs:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(pairs)
    diffs = []
    for _ in range(samples):
        picked = [pairs[rng.randrange(n)] for _ in range(n)]
        diffs.append(metric([p[0] for p in picked]) - metric([p[1] for p in picked]))
    diffs.sort()
    point = metric([p[0] for p in pairs]) - metric([p[1] for p in pairs])
    return point, diffs[int(0.025 * samples)], diffs[int(0.975 * samples) - 1]


def intervals(records: Sequence[Record], **kw: int) -> dict[str, list[float]]:
    """95% interval of every metric for one system."""
    return {
        name: [round(x, 6) for x in bootstrap(records, metric, **kw)]
        for name, metric in METRICS.items()
    }


def differences(a: Sequence[Record], b: Sequence[Record], **kw: int) -> dict[str, list[float]]:
    """Paired 95% interval of ``a - b`` for every metric."""
    return {
        name: [round(x, 6) for x in paired_difference(a, b, metric, **kw)]
        for name, metric in METRICS.items()
    }
