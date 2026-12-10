"""Before/after chart for the benchmark results (matplotlib, headless)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

BEFORE_COLOR = "#9c9c9c"  # neutral: the old version
AFTER_COLOR = "#257de0"  # categorical slot 1: the current version
TEXT = "#191919"
MUTED = "#666666"

Pair = tuple[float | None, float | None]


def _get(row: object, key: str) -> float | None:
    if not isinstance(row, dict) or "skipped" in row or row.get(key) is None:
        return None
    return float(row[key])


def _pair(before: dict[str, Any], after: dict[str, Any], scenario: str, key: str) -> Pair:
    return _get(before.get(scenario), key), _get(after.get(scenario), key)


def _panel(ax: Any, title: str, labels: list[str], pairs: list[Pair], fmt: str) -> None:
    width = 0.38
    for i, (before, after) in enumerate(pairs):
        for offset, value, color in (
            (-width / 2, before, BEFORE_COLOR),
            (width / 2, after, AFTER_COLOR),
        ):
            if value is None:
                ax.text(i + offset, 0, "n/a", ha="center", va="bottom", color=MUTED, fontsize=8)
                continue
            ax.bar(i + offset, value, width - 0.04, color=color, edgecolor="white", linewidth=2)
            ax.text(
                i + offset,
                value,
                fmt.format(value),
                ha="center",
                va="bottom",
                color=TEXT,
                fontsize=8,
            )
    ax.set_xticks(range(len(labels)), labels, fontsize=8, color=TEXT)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.tick_params(axis="y", labelsize=8, colors=MUTED)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")


def plot_results(results: dict[str, Any], path: Path) -> None:
    """Draw seconds per goal (fake, Ollama) and judge acceptance, before vs after."""
    import matplotlib  # noqa: PLC0415 - optional dependency, loaded only to plot

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415 - must follow matplotlib.use
    from matplotlib.patches import Patch  # noqa: PLC0415

    before: dict[str, Any] = results.get("before", {})
    after: dict[str, Any] = results["after"]
    model = str(after.get("ollama", {}).get("model", "ollama"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={"width_ratios": [4, 1.3, 3]})
    _panel(
        axes[0],
        "Fake LLM: seconds per goal (lower is better)",
        ["parallel", "sequential", "fail-demo\nparallel", "fail-demo\nsequential"],
        [
            _pair(before, after, "fake", "seconds_per_goal"),
            _pair(before, after, "fake", "sequential_seconds_per_goal"),
            _pair(before, after, "fake_fail_demo", "seconds_per_goal"),
            _pair(before, after, "fake_fail_demo", "sequential_seconds_per_goal"),
        ],
        "{:.2f}",
    )
    _panel(
        axes[1],
        f"{model}: s / goal",
        ["parallel"],
        [_pair(before, after, "ollama", "seconds_per_goal")],
        "{:.1f}",
    )
    _panel(
        axes[2],
        "Judge acceptance rate (higher is better)",
        ["fake", "fake\nfail-demo", model],
        [
            _pair(before, after, "fake", "acceptance"),
            _pair(before, after, "fake_fail_demo", "acceptance"),
            _pair(before, after, "ollama", "acceptance"),
        ],
        "{:.0%}",
    )
    axes[2].set_ylim(0, 1.15)
    fig.legend(
        handles=[
            Patch(color=BEFORE_COLOR, label="before"),
            Patch(color=AFTER_COLOR, label="after"),
        ],
        loc="upper right",
        frameon=False,
        fontsize=9,
        ncols=2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
