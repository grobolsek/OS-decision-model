"""Step 4: simple methods from the first exercises (on utilities)."""

import pandas as pd


def lexicographic(U: pd.DataFrame, order: list[str]) -> list[str]:
    """Sort by the most important criterion, ties broken by the next one."""
    return list(U.sort_values(order, ascending=False).index)


def maximin(U: pd.DataFrame) -> list[str]:
    """Compare the worst values; on a tie the next worst one."""
    return sorted(U.index, key=lambda v: tuple(sorted(U.loc[v])), reverse=True)


def maximax(U: pd.DataFrame) -> list[str]:
    """Compare the best values; on a tie the next best one."""
    return sorted(U.index, key=lambda v: tuple(sorted(U.loc[v], reverse=True)), reverse=True)


def average_rank(U: pd.DataFrame) -> pd.Series:
    """T-chart with average rank (1 = best, ties get the average rank)."""
    return U.rank(ascending=False, method="average").mean(axis=1).sort_values()
