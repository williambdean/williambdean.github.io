"""Simulation of Mensch ärgere dich nicht (Ludo family).

Standard German rules (Schmidt Spiele base rules):

- 4 seats, 4 pieces each, 40-space ring; each seat owns a start field
  on the ring and 4 private goal fields.
- Official start: one piece begins on its seat's start field, the
  other three wait in the start box.
- A piece enters play only with a 6, and while pieces wait in the box
  a rolled 6 MUST be used to bring one out (onto the seat's start
  field). If the start field holds an own piece, that piece must move
  the 6 first. If that move is impossible, the turn passes.
- When no own piece is on the ring, a player gets up to three rolls
  per turn to find a 6.
- Pieces may jump over occupied fields (occupied fields count toward
  the distance), but may not land on an own piece. Landing exactly on
  an opponent piece sends it back to its start box. There is no
  obligation to capture.
- Rolling a 6 grants another roll after the move; there is no penalty
  for consecutive sixes in the base rules.
- From the last ring field (relative position 39) an exact roll parks
  the piece on goal field k (roll 1-4). A parked piece is finished;
  goal fields never move again. First seat with all four pieces parked
  wins.

Questions answered:

- Strategy comparison: which move policy wins (capture-first, advance
  the front piece, play it safe, advance the rear piece, random).
- Seating: with 3 players on a 4-seat board and one corner empty,
  does any seat have an advantage?

Run with `uv run simulate.py` (see PEP 723 metadata below).
"""

# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2.0",
#     "matplotlib>=3.9",
# ]
# ///

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_SEATS = 4
N_PIECES = 4
RING = 40
GOAL_FIRST = RING  # relative positions 40..43 are the goal fields
GOAL_LAST = RING + N_PIECES - 1
START = -1

Move = tuple[int, int]  # (piece index, target relative position); -1 = bring out of box
Strategy = Callable[..., Move]

POST_DIR = Path(__file__).resolve().parents[2]  # docs/blog/posts
IMAGES = POST_DIR / "images"
RESULTS_JSON = Path(__file__).resolve().parent / "results.json"


def abs_space(seat: int, pos: int) -> int:
    """Absolute ring space (0..39) of a piece at relative ring position ``pos``."""
    return (pos + seat * (RING // N_SEATS)) % RING


def own_blocks(own: list[int], target: int) -> bool:
    """True if any own piece already stands on relative ``target``."""
    return target in own


def legal_moves(pieces: list[list[int]], seat: int, roll: int) -> list[Move]:
    """Legal (piece, target) moves for ``seat`` given ``roll`` (optional moves only).

    Mandatory moves (bring-out with a 6, or moving the piece standing on
    the start field) are handled in :func:`play_turn`.
    """
    moves: list[Move] = []
    own = pieces[seat]
    for idx, pos in enumerate(own):
        if pos == START:
            continue
        target = pos + roll
        if target > GOAL_LAST or own_blocks(own, target):
            continue
        moves.append((idx, target))
    return moves


def apply_move(
    pieces: list[list[int]],
    active: tuple[int, ...],
    seat: int,
    move: Move,
    piece_moves: dict[int, list[int]] | None = None,
) -> tuple[int, int]:
    """Apply ``move`` for ``seat``; return (opponents sent home, piece index moved).

    Increments ``piece_moves`` when given, resetting victims to zero so a
    re-entered piece starts a fresh lap count.
    """
    idx, target = move
    own = pieces[seat]
    if idx == -1:
        moved = own.index(START)
        own[moved] = 0
    else:
        moved = idx
        own[idx] = target
    if piece_moves is not None:
        piece_moves[seat][moved] += 1
    captures = 0
    if target <= RING - 1:
        landed = abs_space(seat, target)
        for other in active:
            if other == seat:
                continue
            opp = pieces[other]
            for j, pos in enumerate(opp):
                if 0 <= pos <= RING - 1 and abs_space(other, pos) == landed:
                    opp[j] = START
                    captures += 1
                    if piece_moves is not None:
                        piece_moves[other][j] = 0
    return captures, moved


def play_turn(
    pieces: list[list[int]],
    active: tuple[int, ...],
    seat: int,
    strategy: Strategy,
    rng: np.random.Generator,
    captures: dict[int, int],
    piece_moves: dict[int, list[int]] | None = None,
) -> tuple[bool, list[tuple[int, int]], int]:
    """Play one turn.

    Returns (finished, moves as (piece index, target), dice rolls used).
    """
    own = pieces[seat]
    tries = 0  # three tries to find a 6 while nothing is on the ring
    made: list[tuple[int, int]] = []
    rolls = 0
    while True:
        roll = int(rng.integers(1, 7))
        rolls += 1
        on_ring = any(0 <= pos <= RING - 1 for pos in own)
        in_box = START in own
        move: Move | None = None
        if roll == 6 and in_box:
            if 0 in own:
                # the piece on the start field must move the 6 first
                idx = own.index(0)
                if not own_blocks(own, 6):
                    move = (idx, 6)
                else:
                    return False, made, rolls  # blocked: turn passes, no re-roll
            else:
                move = (-1, 0)  # mandatory bring-out
        else:
            moves = legal_moves(pieces, seat, roll)
            if not moves:
                if roll != 6 and not on_ring:
                    tries += 1
                    if tries < 3:
                        continue
                return False, made, rolls
            move = strategy(moves, pieces, seat, active, rng)
        n_caps, moved = apply_move(pieces, active, seat, move, piece_moves)
        made.append((moved, move[1]))
        captures[seat] += n_caps
        own = pieces[seat]
        if all(pos >= GOAL_FIRST for pos in own):
            return True, made, rolls
        if roll != 6:
            return False, made, rolls
        # rolled a 6 and moved: roll again


# --- strategies -----------------------------------------------------------

def random_strategy(moves, pieces, seat, active, rng):
    return moves[int(rng.integers(len(moves)))]


def _captures_with(pieces: list[list[int]], seat: int, move: Move) -> bool:
    idx, target = move
    if target > RING - 1:
        return False
    landed = abs_space(seat, target)
    for other, opp in enumerate(pieces):
        if other == seat:
            continue
        for pos in opp:
            if 0 <= pos <= RING - 1 and abs_space(other, pos) == landed:
                return True
    return False


def capture_first_strategy(moves, pieces, seat, active, rng):
    captures = [move for move in moves if _captures_with(pieces, seat, move)]
    pool = captures or moves
    return pool[int(rng.integers(len(pool)))]


def front_strategy(moves, pieces, seat, active, rng):
    """Advance the most advanced piece; capture on ties."""
    best = max(target for _, target in moves)
    pool = [move for move in moves if move[1] == best]
    caps = [move for move in pool if _captures_with(pieces, seat, move)]
    pool = caps or pool
    return pool[int(rng.integers(len(pool)))]


def convoy_strategy(moves, pieces, seat, active, rng):
    """Advance the least advanced piece (keep the convoy together)."""
    best = min(target for _, target in moves)
    pool = [move for move in moves if move[1] == best]
    return pool[int(rng.integers(len(pool)))]


def safe_strategy(moves, pieces, seat, active, rng):
    """Prefer moves that land outside capture range; capture otherwise."""
    scored = [(_threat(pieces, seat, move), move) for move in moves]
    best = min(score for score, _ in scored)
    pool = [move for score, move in scored if score == best]
    caps = [move for move in pool if _captures_with(pieces, seat, move)]
    pool = caps or pool
    return pool[int(rng.integers(len(pool)))]


def _threat(pieces: list[list[int]], seat: int, move: Move) -> int:
    """Number of opponent pieces that could capture the piece after ``move``."""
    idx, target = move
    if target > RING - 1:
        return 0
    landed = abs_space(seat, target)
    threat = 0
    for other, opp in enumerate(pieces):
        if other == seat:
            continue
        for pos in opp:
            if 0 <= pos <= RING - 1:
                behind = (landed - abs_space(other, pos)) % RING
                if 1 <= behind <= 6:
                    threat += 1
            elif pos == START and abs_space(other, 0) == landed:
                threat += 1  # a piece in the start box lands exactly there
    return threat


STRATEGIES: dict[str, Strategy] = {
    "random": random_strategy,
    "capture": capture_first_strategy,
    "front": front_strategy,
    "convoy": convoy_strategy,
    "safe": safe_strategy,
}


# --- game loop -------------------------------------------------------------

def play_game(
    active: tuple[int, ...],
    strategies_by_seat: dict[int, Strategy],
    rng: np.random.Generator,
) -> dict:
    """Play one full game; return outcome stats. Official start: one piece on A."""
    pieces = [[START] * N_PIECES for _ in range(N_SEATS)]
    for seat in active:
        pieces[seat][0] = 0
    captures = {seat: 0 for seat in active}
    piece_moves = {seat: [0] * N_PIECES for seat in active}
    lap_moves: list[int] = []  # moves a piece took from board entry to parking
    game_moves = 0
    game_rolls = 0
    first_home = None
    ever_led = {seat: False for seat in active}
    lead_changes = 0
    prev_leaders: frozenset[int] | None = None
    turns = 0
    winner = None
    while winner is None:
        seat = active[turns % len(active)]
        turns += 1
        finished, made, rolls = play_turn(
            pieces, active, seat, strategies_by_seat[seat], rng, captures, piece_moves
        )
        game_moves += len(made)
        game_rolls += rolls
        # piece_moves is already updated inside apply_move (victims reset to 0)
        for moved, target in made:
            if target >= GOAL_FIRST:
                lap_moves.append(piece_moves[seat][moved])
        if finished:
            winner = seat
        if first_home is None and any(pos >= GOAL_FIRST for pos in pieces[seat]):
            first_home = seat
        progress = {
            s: sum(pos + 1 if pos != START else 0 for pos in pieces[s]) for s in active
        }
        leaders = frozenset(
            s for s, prog in progress.items() if prog == max(progress.values())
        )
        for seat_led in leaders:
            ever_led[seat_led] = True
        if prev_leaders is not None and leaders != prev_leaders:
            lead_changes += 1
        prev_leaders = leaders
    return {
        "winner": winner,
        "first_home": first_home,
        "ever_led": [s for s, led in ever_led.items() if led],
        "lead_changes": lead_changes,
        "turns": turns,
        "moves": game_moves,
        "rolls": game_rolls,
        "lap_moves": lap_moves,
        "captures": dict(captures),
    }


# --- aggregation -----------------------------------------------------------

def aggregate(results: list[dict], strategies_by_seat: dict[int, Strategy]) -> dict:
    """Aggregate raw game outcomes into counters."""
    names = {
        seat: next(name for name, fn in STRATEGIES.items() if fn is strategy)
        for seat, strategy in strategies_by_seat.items()
    }
    out = {
        "wins_by_strategy": Counter(),
        "wins_by_seat": Counter(),
        "games": len(results),
        "turns": 0,
        "moves": 0,
        "rolls": 0,
        "lap_moves": Counter(),
        "first_home_games": Counter(),
        "first_home_wins": Counter(),
        "led_games": Counter(),
        "led_wins": Counter(),
        "captures": Counter(),
        "lead_changes": 0,
    }
    for r in results:
        out["wins_by_strategy"][names[r["winner"]]] += 1
        out["wins_by_seat"][r["winner"]] += 1
        out["turns"] += r["turns"]
        out["moves"] += r["moves"]
        out["rolls"] += r["rolls"]
        out["lap_moves"].update(r["lap_moves"])
        out["lead_changes"] += r["lead_changes"]
        if r["first_home"] is not None:
            out["first_home_games"][r["first_home"]] += 1
            if r["winner"] == r["first_home"]:
                out["first_home_wins"][r["first_home"]] += 1
        for s in r["ever_led"]:
            out["led_games"][s] += 1
            if r["winner"] == s:
                out["led_wins"][s] += 1
        for s, caps in r["captures"].items():
            out["captures"][s] += caps
    return out


def merge(target: dict, source: dict) -> None:
    for key in ("wins_by_strategy", "wins_by_seat", "first_home_games",
                "first_home_wins", "led_games", "led_wins", "captures",
                "lap_moves"):
        target[key].update(source[key])
    for key in ("games", "turns", "moves", "rolls", "lead_changes"):
        target[key] += source[key]


# --- worker ----------------------------------------------------------------

def run_chunk(args: tuple) -> dict:
    """Play a chunk of games; each chunk runs in its own process."""
    active, strategy_names, seed, n_games = args
    strategies_by_seat = {
        seat: STRATEGIES[name] for seat, name in zip(active, strategy_names)
    }
    rng = np.random.default_rng(seed)
    results = [play_game(active, strategies_by_seat, rng) for _ in range(n_games)]
    return aggregate(results, strategies_by_seat)


def run_config(
    label: str,
    active: tuple[int, ...],
    strategy_names: tuple[str, ...],
    n_games: int,
    workers: int,
) -> dict:
    """Run ``n_games`` games for one seating/strategy configuration."""
    per = n_games // workers
    chunks = [
        (active, strategy_names, 10_000 + i, per + (1 if i < n_games - per * workers else 0))
        for i in range(workers)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        agg = None
        for result in pool.map(run_chunk, chunks):
            agg = result if agg is None else (merge(agg, result) or agg)
    agg["active"] = list(active)
    agg["strategies"] = list(strategy_names)
    print(f"{label}: {agg['games']} games, avg {agg['turns'] / agg['games']:.0f} turns")
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=20_000, help="games per configuration")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    all_strats = ("capture", "front", "safe", "convoy", "random")
    configs: list[tuple[str, tuple[int, ...], tuple[str, ...]]] = []

    # 4 players, strategy pools of four, cyclic rotations wash out seat effects.
    pool_a = all_strats[:4]
    pool_b = ("random", "capture", "front", "safe")
    for shift in range(4):
        configs.append(
            (f"4p-{'-'.join(pool_a)}-rot{shift}", tuple(range(4)), pool_a[shift:] + pool_a[:shift])
        )
    for shift in range(4):
        configs.append(
            (f"4p-{'-'.join(pool_b)}-rot{shift}", tuple(range(4)), pool_b[shift:] + pool_b[:shift])
        )

    # 3 players on a 4-seat board: pure seating question with random play,
    # plus a strategy pool to check the seating effect survives.
    configs.append(("3p-random-seat012", (0, 1, 2), ("random", "random", "random")))
    pool_3 = all_strats[:3]
    for shift in range(3):
        configs.append(
            (f"3p-{'-'.join(pool_3)}-rot{shift}", (0, 1, 2), pool_3[shift:] + pool_3[:shift])
        )

    results = {}
    for label, active, names in configs:
        results[label] = run_config(label, active, names, args.runs, args.workers)

    RESULTS_JSON.write_text(json.dumps(results, indent=2, sort_keys=True))
    print(f"wrote {RESULTS_JSON}")


if __name__ == "__main__":
    main()
