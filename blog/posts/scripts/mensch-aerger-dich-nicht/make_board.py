"""Board diagram for the Mensch aergere dich nicht post.

Draws a schematic view of the board: 40 ring spaces, each seat's start
field (A), goal entrance, and four goal parking spots. Two variants:

- maedn-board.png      four players
- maedn-board-3p.png   three players, seat 3's corner empty (the
                       seating question in the post)

Run with `uv run make_board.py`.
"""

# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "matplotlib>=3.9",
# ]
# ///

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
IMAGES = HERE.parents[1] / "images"

RING = 40
SEAT_COLORS = ["#4477aa", "#cc3311", "#009988", "#eeaa00"]
SEAT_NAMES = ["blue", "red", "green", "yellow"]

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
})


def draw_board(path: Path, empty_seat: int | None = None) -> None:
    """Draw the schematic board; optionally gray out one seat's corner."""
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.set_aspect("equal")
    ax.axis("off")

    radius = 1.0
    # abs space i sits at angle: seat 0's start (space 0) at top, clockwise
    angles = np.deg2rad(90 - np.arange(RING) * (360 / RING))
    xs, ys = radius * np.cos(angles), radius * np.sin(angles)

    # ring spaces, colored by which seat's quarter they lead into
    for i, (x, y) in enumerate(zip(xs, ys)):
        seat = (i // 10) % 4  # spaces i..i+9 belong to seat's stretch
        color = SEAT_COLORS[seat] if seat != empty_seat else "#cccccc"
        circle = plt.Circle((x, y), 0.045, color=color, alpha=0.85, ec="white", lw=0.8)
        ax.add_patch(circle)

    for seat in range(4):
        color = "#cccccc" if seat == empty_seat else SEAT_COLORS[seat]
        start_angle = angles[seat * 10]  # seat's start field on the ring
        sx, sy = radius * np.cos(start_angle), radius * np.sin(start_angle)

        if seat == empty_seat:
            out_angle = start_angle + np.deg2rad(18)
            ox, oy = 1.22 * np.cos(out_angle), 1.22 * np.sin(out_angle)
            ax.text(ox, oy, "empty\ncorner", ha="center", va="center",
                    fontsize=9, color="#999999", style="italic")
            continue

        # start field marker (A) with the waiting corner outside the ring
        out_angle = start_angle + np.deg2rad(18)
        ox, oy = 1.22 * np.cos(out_angle), 1.22 * np.sin(out_angle)
        ax.plot([sx, ox * 0.92], [sy, oy * 0.92], color=color, lw=1.4, alpha=0.7)
        box = plt.Circle((ox, oy), 0.10, color=color, ec="white", lw=1, zorder=3)
        ax.add_patch(box)
        ax.text(ox, oy, "start\nbox", ha="center", va="center", fontsize=7.5,
                color="white", zorder=4)

        # goal entrance is the ring space before the seat's start field;
        # the four goal spots sit radially inward, in line with it
        entry_angle = angles[(seat * 10 - 1) % RING]
        ex, ey = radius * np.cos(entry_angle), radius * np.sin(entry_angle)
        for k in range(4):
            t = 0.86 - k * 0.075
            gx, gy = t * np.cos(entry_angle), t * np.sin(entry_angle)
            goal = plt.Circle((gx, gy), 0.042, color=color, alpha=0.85, ec="white", lw=0.8)
            ax.add_patch(goal)
        gi0x, gi0y = 0.86 * np.cos(entry_angle), 0.86 * np.sin(entry_angle)
        ax.plot([ex, gi0x], [ey, gi0y], color=color, lw=1.2, alpha=0.6)

        # seat label outside the ring
        lab_angle = start_angle
        lx, ly = 1.38 * np.cos(lab_angle), 1.38 * np.sin(lab_angle)
        name = SEAT_NAMES[seat]
        ax.text(lx, ly, name, ha="center", va="center", fontsize=11,
                color=color, fontweight="bold")

    # direction of play: a clockwise arc arrow in the free center
    ax.annotate(
        "", xy=(0.28, -0.34), xytext=(0.28, 0.34),
        arrowprops=dict(
            arrowstyle="-|>", color="#444444", lw=1.8,
            connectionstyle="arc3,rad=-0.55",
        ),
    )
    ax.text(0, 0, "direction\nof play", ha="center", va="center",
            fontsize=9, color="#444444")

    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    draw_board(IMAGES / "maedn-board.png")
    draw_board(IMAGES / "maedn-board-3p.png", empty_seat=3)
    print(f"boards written to {IMAGES}")


if __name__ == "__main__":
    main()
