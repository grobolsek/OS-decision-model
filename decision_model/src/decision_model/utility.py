"""Utility functions: every criterion value is mapped to a 0-100 scale."""

import numpy as np
import pandas as pd

from .criteria import leaves


def linear(x, worst, best):
    """Linear: `worst` -> 0, `best` -> 100, clipped outside. For "less is better" use worst > best."""
    return float(np.clip((x - worst) / (best - worst) * 100, 0, 100))


def piecewise(x, points):
    """Piecewise linear through [(x1, u1), (x2, u2), ...]; constant outside the first/last point."""
    xs, us = zip(*points)
    return float(np.interp(x, xs, us))


def quadratic_decreasing(x, zero_at):
    """u = 100 * (1 - (x / zero_at)^2): the loss grows faster with every unit (0 at `zero_at`)."""
    return float(np.clip(100 * (1 - (x / zero_at) ** 2), 0, 100))


# MACBETH categories (difference in attractiveness between two levels)
MACBETH = {"null": 0, "very weak": 1, "weak": 2, "moderate": 3,
           "strong": 4, "very strong": 5, "extreme": 6}


def macbeth_adjacent(levels, differences):
    """Simplified MACBETH: only adjacent levels are compared.

    levels      - from worst to best, e.g. ["no", "partial", "yes"]
    differences - MACBETH category for each adjacent pair, e.g. ["strong", "moderate"]
    The categories are turned into numbers, summed cumulatively and normalised to 0-100.
    """
    steps = np.cumsum([0] + [MACBETH[d] for d in differences])
    return {level: round(100 * s / steps[-1], 1) for level, s in zip(levels, steps)}


# --- Utility function of every base criterion -------------------------------------------

AVAILABILITY = macbeth_adjacent([1, 2, 3, 4, 5], ["moderate", "strong", "moderate", "weak"])
CONFLICT = macbeth_adjacent([1, 2, 3, 4, 5], ["weak", "strong", "moderate", "very weak"])
WHAT_IF = macbeth_adjacent(["no", "partial", "yes"], ["strong", "moderate"])

NUM_VARIANTS_POINTS = [(4, 0), (5, 40), (6, 80), (8, 100), (12, 100), (20, 70), (40, 30), (62, 0)]
NUM_CRITERIA_POINTS = [(10, 70), (11, 85), (12, 95), (13, 100)]

# column -> utility function
UTILITY_FUNCTIONS = {
    "data_availability": lambda x: AVAILABILITY[x],
    "data_collection_time_h": lambda x: quadratic_decreasing(x, 12),
    "num_variants": lambda x: piecewise(x, NUM_VARIANTS_POINTS),
    "num_criteria": lambda x: 0.0 if x < 10 else piecewise(x, NUM_CRITERIA_POINTS),
    "quantitative_share_pct": lambda x: linear(x, 0, 100),
    "criteria_conflict": lambda x: CONFLICT[x],
    "what_if": lambda x: WHAT_IF[x],
    "usefulness": lambda x: linear(x, 1, 5),
    "interest": lambda x: linear(x, 1, 5),
    "originality": lambda x: linear(x, 1, 5),
}


def utilities(df: pd.DataFrame) -> pd.DataFrame:
    """Utility table (0-100) of all base criteria, in tree order."""
    return pd.DataFrame({c: df[c].map(UTILITY_FUNCTIONS[c]) for c in leaves()}, index=df.index)
