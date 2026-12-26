---
description: "A holiday of Mensch ärgere dich nicht with the family, then 300,000 simulated games to answer the table arguments: which strategy wins, whether three players on a four-seat board is fair, and how little the lead is actually worth."
tags:
    - Python
    - Data Analysis
comments: true
---

# Mensch ärgere dich nicht

Every holiday it comes out: the board, the four colors, the dice with
the satisfying clack in the cup. Mensch ärgere dich nicht, the German
classic whose name translates to "don't be angry". The name is doing a
lot of work. The entire game is engineered to make you angry. Your
sister rolls exactly what she needs three turns in a row. Your piece
is two fields from home, someone lands on it, and you go back to the
start. Somebody at the table always has to be reminded of the title.

This year the games generated the usual table arguments, so I did what
I do: I wrote a simulator. Three hundred thousand games later, here is
what actually matters and what doesn't.

<!-- TODO(story): 2-3 sentences on this holiday's games: who played,
which color you had, and the single most "ärgere dich nicht" moment. -->

## The board and the rules

First, the board, so the rest of the post has something to point at.
Each seat owns a start field on the ring and four private goal fields.
Pieces travel clockwise: out of the box onto the start field, once
around the 40 spaces, then into the four goal spots just before
reaching your own start field again.

![Schematic of the board: four seats, clockwise play, each seat parks its pieces in the four goal spots just before its own start field](../images/maedn-board.png)

The arguments at the table are always about rules, so let's pin the
base rules next (from the official Schmidt rulebook):

- You start with one piece on your start field, three in the box.
- You need a 6 to bring a piece out, and while pieces wait, a rolled
  6 **must** be used to bring one out.
- Landing exactly on an opponent sends it back to its box. There is no
  obligation to capture.
- Rolling a 6 grants another roll, with no penalty for consecutive
  sixes (the "three sixes and your piece goes back" rule is a house
  variant, not the base game).
- The four goal fields are parking spots. An exact roll parks a piece
  on any of them and it is done. First with all four parked wins.

!!! note "A detail I got wrong first"
    My first version treated the goal as a corridor where a piece had
    to advance field by field and finish exactly on the last one. That
    version deadlocked: a player whose goal fields filled up in the
    wrong order could never finish, and neither could the game. In the
    real rules the goal fields are just four parking spots, which is
    also why the game always ends.

## Which strategy wins

When you have a choice of which piece to move, what should the rule
be? I simulated five policies competing against each other in the same
games (rotated around the seats so seat position can't bias anything):

- **front**: always advance your most advanced piece
- **safe**: prefer moves that land outside capture range
- **capture**: capture whenever possible, otherwise advance the front
- **random**: pick a legal move at random
- **convoy**: always advance your least advanced piece

![Win rate of each strategy across 100k four-player games](../images/maedn-strategies.png)

Advancing the front piece wins nearly half of all games. Advancing the
rear piece, the "keep the convoy together" instinct, wins 3%. It is
the worst thing you can do, and pure random play beats it.

Why does the front dominate? Because the most valuable real estate in
the game is the four fields just before each player's goal entrance.
Pieces finishing their lap park there waiting for exact rolls. A fresh
piece leaving the start field gets 1-6 fields of free captures into
exactly that stretch of the next player. Captures mostly happen to
pieces sitting still at the goal entrance, so the winning approach is
to get your pieces home and get them off the board, not to keep a
wall of pieces in the mid-lap "for safety".

The capture-first policy underperforms random-free intuition too: at
16%, barely better than rolling a physical die and picking anything
(13%). Chasing captures walks your piece backward in progress terms.
The base rules are subtle here: there is no Schlagzwang, no obligation
to capture, and the game quietly rewards declining most of them.

<!-- TODO(story): the table's house strategy. Does someone at the table
always play capture-first or convoy? Name no names if you prefer, but
one line here lands the figure. -->

## Three players on a four-seat board

We were three at the table with a four-corner board, one corner empty,
which raises the immediate fairness question: does anyone hold the
advantage seat-wise? With identical (random) play, seat effects are
pure geometry:

![Three players on a four-corner board: the empty corner deletes one seat's capture opportunities](../images/maedn-board-3p.png)

![Win rate by seat with three players and one empty corner](../images/maedn-seating.png)

The seat directly **before** the empty corner is the worst seat, about
3 percentage points under the fair 33% share, and the seat **between**
the two players is the best. The difference survives when I give the
seats different strategies: it is geometry, not luck of position in
the rotation.

The mechanism is the same goal-entrance economy from the strategy
section. A piece entering the board preys mainly on the next player's
pieces parked at their goal entrance. Sitting before the empty corner
means your fresh pieces enter into a stretch where nobody is ever
waiting to be captured, so your best capture moment is silently
deleted. The seat after the empty corner keeps its prey but gets
partial protection instead (nobody enters the board behind its
finishers), which is why it lands in the middle.

So if you get to choose seats at a three-player table: take the seat
between the other two players, and do not take the seat before the
gap.

## How much is the lead worth?

The feeling at the table is that getting ahead means something. The
simulator disagrees:

![What leading and parking first are actually worth](../images/maedn-lead.png)

- The lead changes hands about **26 times** in a typical four-player
  game.
- If you led at some point, your win probability is about 27% against
  a fair share of 25%. Leading at some point is close to meaningless,
  and with three players it is barely better (35% vs 33%).
- The first player to get a piece all the way home wins about half
  their games. Double the baseline, but still a coin flip: half the
  time the "lucky" start evaporates.

Which is exactly what the name has been trying to tell you. The dice
generate the swings, the capture rule amplifies them, and the only
thing under your control is which piece you move. Choosing the front
piece doubles your odds. It still loses half the time. Ärgere dich
nicht.

<!-- TODO(story): the series result from the holidays (who won the
most games of the N you played) and whether it matches "the strategy
matters more than any single night's luck". -->

## The numbers of a game

How long is one game, in physical terms? A four-player game runs about
345 turns and nearly 400 piece moves — over 480 dice rolls, with the
~85-roll gap being the extra roll that every 6 earns. A three-player
game is shorter: about 245 moves over 212 turns.

Zooming into a single piece's journey — from entering the board to
parking home — the median piece takes **14 moves**, in a tight band of
13 to 15. The theoretical best lap is 8: enter, then roll 6, 6, 6, 6,
6, 6, 4 and park — all in a single turn, since a turn lasts as long as
the 6s keep coming. In 100,000 games it happens, but so rarely that it
is a rounding error on the left edge of the histogram.

![How many moves one piece needs from entering the board to parking home](../images/maedn-laps.png)

This is also the true price of being sent home: not one move, but the
~14 moves you had already invested plus the ~14 you now need again.
A capture at the goal entrance costs half a game's worth of a piece's
journey. Ärgere dich nicht, quantified.

## The simulator

The full simulation is in this site's repo at
`docs/blog/posts/scripts/mensch-aerger-dich-nicht/`:
`simulate.py` plays the games with the exact rules above,
`make_figures.py` renders the charts, and `make_board.py` draws the
board diagrams. All run with `uv run` from 300,000 logged games. Rules
sources: the official Schmidt rulebook and the game's Wikipedia
article; the strategy and seating results are robust at the reported
precision (100k and 25k games per question).

If your family table also argues about rules, the base rules say: no
capture obligation, no three-six penalty, and the goal is four parking
spots. Print this out and settle it before the first 6 is rolled.
