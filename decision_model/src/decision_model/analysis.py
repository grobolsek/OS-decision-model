"""Steps 8-11: comparison, map, sensitivity and what-if analysis."""

import numpy as np
import pandas as pd

from .criteria import BRANCHES, ROOT, leaves
from .evaluation import evaluate
from .utility import utilities
from .weights import global_weights


def weighted_differences(V: pd.DataFrame, a: str, b: str) -> pd.Series:
    """Contribution of every base criterion to the score difference a - b."""
    g = global_weights()
    return pd.Series({c: g[c] * (V.loc[a, c] - V.loc[b, c]) for c in leaves()})


def map_coordinates(V: pd.DataFrame) -> pd.DataFrame:
    """Map axes: x = feasibility, y = benefit (task fit + topic value, weighted)."""
    g = global_weights()
    wf, wv = g["task_fit"], g["topic_value"]
    return pd.DataFrame({
        "x": V["feasibility"],
        "y": (wf * V["task_fit"] + wv * V["topic_value"]) / (wf + wv),
    })


def efficient(points: pd.DataFrame) -> list[str]:
    """Variants that no other variant beats on both map axes."""
    x, y = points["x"], points["y"]
    return [v for v in points.index
            if not any(x[o] >= x[v] and y[o] >= y[v] and (x[o] > x[v] or y[o] > y[v])
                       for o in points.index)]


def sensitivity(V: pd.DataFrame, node: str, steps: int = 1001) -> pd.DataFrame:
    """Total score as a function of the (global) weight of a node (exercise 4).

    The other weights are scaled proportionally so that the sum stays 1:
        score(w) = w * v + (1 - w) / (1 - w0) * (S - w0 * v)
    Rows = weight 0-100 %, columns = variants.
    """
    w0 = global_weights()[node]
    v, S = V[node], V[ROOT]
    w = np.linspace(0, 1, steps)
    return pd.DataFrame({var: w * v[var] + (1 - w) / (1 - w0) * (S[var] - w0 * v[var])
                         for var in V.index}, index=w * 100)


def breakpoints(table: pd.DataFrame) -> list[tuple[float, str, str]]:
    """Weights where the best variant changes: (weight, before, after)."""
    best = table.idxmax(axis=1)
    return [(table.index[i], best.iloc[i - 1], best.iloc[i])
            for i in range(1, len(best)) if best.iloc[i] != best.iloc[i - 1]]


def stability_interval(V: pd.DataFrame, node: str) -> tuple[float, float]:
    """Interval of the node weight (%) in which the current winner stays the best."""
    table = sensitivity(V, node)
    ok = (table.idxmax(axis=1) == V[ROOT].idxmax()).to_numpy()
    i = int(round(global_weights()[node] * 1000))
    lo, hi = i, i
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(ok) - 1 and ok[hi + 1]:
        hi += 1
    return table.index[lo], table.index[hi]


def what_if(df: pd.DataFrame, changes: dict[str, dict]) -> pd.DataFrame:
    """Change some values ({variant: {criterion: new value}}) and evaluate again."""
    df2 = df.copy()
    for variant, new in changes.items():
        for criterion, value in new.items():
            df2.loc[variant, criterion] = value
    return evaluate(utilities(df2))


def required_points(V: pd.DataFrame, variant: str, criterion: str) -> float:
    """Utility points the variant would need on one criterion to reach first place."""
    return (V[ROOT].max() - V.loc[variant, ROOT]) / global_weights()[criterion]


ALL_NODES = BRANCHES + leaves()
