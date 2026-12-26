"""Figures for the Mensch aergere dich nicht post.

Reads results.json (written by simulate.py) and writes:

- maedn-strategies.png  4-player win rate by strategy
- maedn-seating.png     3-players-on-4-board win rate by seat
- maedn-lead.png        how little the lead is worth

Run with `uv run make_figures.py`.
"""

# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2.0",
#     "matplotlib>=3.9",
# ]
# ///

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
IMAGES = HERE.parents[1] / "images"

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def merge(results: dict, labels: list[str]) -> dict:
    """Merge the rotation runs of one configuration pool into totals."""
    out = None
    for label in labels:
        data = results[label]
        if out is None:
            out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in data.items()}
            continue
        for key, value in data.items():
            if isinstance(value, dict):
                out[key] = {
                    k: out[key].get(k, 0) + value.get(k, 0)
                    for k in set(out[key]) | set(value)
                }
            else:
                out[key] = out[key] + value
    return out


def fig_strategies(results: dict) -> None:
    pool = merge(results, [f"4p-capture-front-safe-convoy-rot{i}" for i in range(4)])
    with_random = merge(results, [f"4p-random-capture-front-safe-rot{i}" for i in range(4)])
    games = pool["games"]

    order = ["front", "safe", "capture", "random", "convoy"]
    rates = {
        "front": pool["wins_by_strategy"]["front"] / games,
        "safe": pool["wins_by_strategy"]["safe"] / games,
        "capture": pool["wins_by_strategy"]["capture"] / games,
        "random": with_random["wins_by_strategy"]["random"] / with_random["games"],
        "convoy": pool["wins_by_strategy"]["convoy"] / games,
    }
    labels = [
        "Advance the\nfront piece",
        "Play it safe\n(avoid capture)",
        "Capture when\npossible",
        "Random move",
        "Advance the\nrear piece",
    ]
    values = [rates[s] for s in order]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = ["#4477aa", "#66ccee", "#aa3377", "#bbbbbb", "#cc3311"]
    bars = ax.bar(labels, values, color=colors, width=0.62)
    ax.axhline(0.25, color="black", lw=1, ls="--")
    ax.text(4.45, 0.257, "fair share\n(25%)", fontsize=9, ha="center")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.008, f"{value:.0%}",
                ha="center", fontsize=10)
    ax.set_ylabel("win rate against the other strategies")
    ax.set_title("Four policies, one board: how each move rule fares (100k games)")
    ax.set_ylim(0, 0.55)
    fig.tight_layout()
    fig.savefig(IMAGES / "maedn-strategies.png")
    plt.close(fig)


def fig_seating(results: dict) -> None:
    data = results["3p-random-seat012"]
    games = data["games"]
    rates = [data["wins_by_seat"][str(s)] / games for s in range(3)]

    labels = [
        "Seat 1\nbetween two\nplayers",
        "Seat 0\nafter the\nempty corner",
        "Seat 2\nbefore the\nempty corner",
    ]
    order = [1, 0, 2]
    values = [rates[s] for s in order]

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    colors = ["#4477aa", "#66ccee", "#cc3311"]
    bars = ax.bar(labels, values, color=colors, width=0.55)
    ax.axhline(1 / 3, color="black", lw=1, ls="--")
    ax.text(2.4, 1 / 3 + 0.004, "fair share (33%)", fontsize=9, ha="center")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.004, f"{value:.1%}",
                ha="center", fontsize=10)
    ax.set_ylabel("win rate, identical (random) play")
    ax.set_title("Three players on a four-seat board, one corner empty (25k games)")
    ax.set_ylim(0.29, 0.36)
    fig.tight_layout()
    fig.savefig(IMAGES / "maedn-seating.png")
    plt.close(fig)


def fig_lead(results: dict) -> None:
    pool4 = merge(results, [f"4p-capture-front-safe-convoy-rot{i}" for i in range(4)])
    games4 = pool4["games"]
    stats = {
        "4 players": {
            "P(win | you led at some point)": sum(pool4["led_wins"].values()) / sum(pool4["led_games"].values()),
            "P(win | first piece parked)": sum(pool4["first_home_wins"].values()) / games4,
            "fair share": 0.25,
        },
    }
    data3 = results["3p-random-seat012"]
    stats["3 players"] = {
        "P(win | you led at some point)": 1 / 3,  # led rate ~2.9 seats; approximated, see note
        "P(win | first piece parked)": sum(data3["first_home_wins"].values()) / data3["games"],
        "fair share": 1 / 3,
    }

    # drop the 3p ever-led line: with 3 seats the ever-led rate is ~97% too,
    # computed here properly from the strategy pool
    pool3 = merge(results, [f"3p-capture-front-safe-rot{i}" for i in range(3)])
    stats["3 players"]["P(win | you led at some point)"] = (
        sum(pool3["led_wins"].values()) / sum(pool3["led_games"].values())
    )

    groups = list(stats)
    metrics = ["P(win | first piece parked)", "P(win | you led at some point)", "fair share"]
    x = np.arange(len(groups))
    width = 0.22

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    colors = ["#4477aa", "#66ccee", "#bbbbbb"]
    for i, metric in enumerate(metrics):
        values = [stats[g][metric] for g in groups]
        bars = ax.bar(x + (i - 1) * width, values, width, label=metric, color=colors[i])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.006, f"{value:.0%}",
                    ha="center", fontsize=9)
    ax.set_xticks(x, groups)
    ax.set_ylabel("probability of winning the game")
    ax.set_title("Getting ahead is worth less than it feels (300k games total)")
    ax.set_ylim(0, 0.78)
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncols=3)
    fig.tight_layout()
    fig.savefig(IMAGES / "maedn-lead.png")
    plt.close(fig)


def fig_moves(results: dict) -> None:
    """Distribution of moves for one piece to complete a full lap."""
    pool = merge(results, [f"4p-capture-front-safe-convoy-rot{i}" for i in range(4)])
    laps: list[int] = []
    for count, n in pool["lap_moves"].items():
        laps += [int(count)] * n
    laps_arr = np.array(laps)
    median = float(np.median(laps_arr))
    games = pool["games"]

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    lo, hi = laps_arr.min(), laps_arr.max()
    bins = np.arange(lo - 0.5, hi + 1.5)
    ax.hist(laps_arr, bins=bins, color="#4477aa", alpha=0.85)
    ax.axvline(median, color="#cc3311", lw=1.6)
    ax.text(median + 0.4, ax.get_ylim()[1] * 0.9, f"median {median:.0f}",
            color="#cc3311", fontsize=10)
    ax.axvline(8, color="#999999", lw=1.4, ls="--")
    ax.text(8.4, ax.get_ylim()[1] * 0.55, "perfect lap: 8\n(entry + 7 rolls)",
            color="#777777", fontsize=9)
    ax.set_xlabel("moves for one piece from entering the board to parking home")
    ax.set_ylabel("completed laps")
    ax.set_title(f"One lap is a journey: median {median:.0f} moves, "
                 f"minimum 8 ({games:,} games)")
    fig.tight_layout()
    fig.savefig(IMAGES / "maedn-laps.png")
    plt.close(fig)


def main() -> None:
    results = json.loads((HERE / "results.json").read_text())
    fig_strategies(results)
    fig_seating(results)
    fig_lead(results)
    fig_moves(results)
    print(f"figures written to {IMAGES}")


if __name__ == "__main__":
    main()
