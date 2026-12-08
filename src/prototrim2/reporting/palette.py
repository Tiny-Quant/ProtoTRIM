"""Single source of truth for ProtoTRIM2 figure colours and visual channels.

Visual channels are kept semantically separate.  Nothing in this module knows
about a specific dataset; dataset adapters supply integer class ids and the
renderer maps them through :func:`class_color`.

    node fill hue     -> ground-truth class / domain membership
    node size + alpha -> soft rationale participation q_v
    magenta ring      -> target-node identity
    orange solid edge -> ground-truth structural witness
    cyan dashed edge  -> deterministic hard rationale
    node outline      -> split membership (whole-slide views only)
"""

from __future__ import annotations

#: Okabe-Ito qualitative palette: colour-blind safe and print safe.
CLASS_COLORS: tuple[str, ...] = (
    "#0072B2",  # blue
    "#009E73",  # green
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#D55E00",  # vermillion
    "#F0E442",  # yellow
    "#8C8C8C",  # grey
    "#E69F00",  # orange
)

BASE_EDGE = "#9a9a9a"
BASE_NODE = "#d9d9d9"
HARD_COLOR = "#00bcd4"
GT_COLOR = "#f2a900"
TARGET_COLOR = "#d6336c"

CORRECT_COLOR = "#2e7d32"
INCORRECT_COLOR = "#c62828"
CONTEXT_COLOR = "#b4b4b4"
AMBIGUOUS_COLOR = "#ededed"

#: Split membership is drawn as a node outline, never as a fill.
SPLIT_OUTLINE: dict[str, tuple[str, str, float]] = {
    "train": ("#888888", "solid", 0.5),
    "validation": ("#000000", "dashed", 1.1),
    "test": ("#000000", "solid", 1.4),
}

#: Draw order.  Hard-rationale edges sit ABOVE ground-truth edges and are
#: narrower, so an edge that is both reads as an orange underline with a cyan
#: dash on top.  Without this the wider ground-truth stroke silently hides the
#: hard mask wherever the two agree.
Z_BACKGROUND_EDGE = 1
Z_GT_EDGE = 2
Z_GT_NODE_RING = 3
Z_NODE = 4
Z_HARD_EDGE = 5
Z_HARD_NODE_RING = 6
Z_TARGET_RING = 7
Z_TARGET_ONLY_HALO = 8
Z_ATOM_LABEL = 9

GT_EDGE_WIDTH = 3.4
HARD_EDGE_WIDTH = 1.6

MUTAG_ATOM_NAMES = ("C", "N", "O", "F", "I", "Cl", "Br")
MUTAG_ATOM_COLORS = ("orange", "magenta", "green", "blue", "cyan", "red", "lime")


def class_color(index: int) -> str:
    """Fixed colour for a class/domain id, consistent across every figure."""
    return CLASS_COLORS[int(index) % len(CLASS_COLORS)]


def class_colors(num_classes: int) -> list[str]:
    return [class_color(index) for index in range(int(num_classes))]
