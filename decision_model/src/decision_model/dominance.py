"""Step 3: dominated variants (compared on utilities)."""

import pandas as pd

from .criteria import CRITERIA, leaves


def dominated(U: pd.DataFrame) -> dict[str, list[str]]:
    """A is dominated by B if B is >= A on every criterion and > A on at least one.

    Utilities are compared (not raw values), so the direction of every criterion
    (more/less is better, optimum) is already taken into account.
    Returns {dominated variant: [variants that dominate it]}.
    """
    result = {}
    for a in U.index:
        better = [b for b in U.index if b != a
                  and (U.loc[b] >= U.loc[a]).all() and (U.loc[b] > U.loc[a]).any()]
        if better:
            result[a] = better
    return result


def comparison(df: pd.DataFrame, U: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Criterion-by-criterion comparison of variants a and b (raw value, utility, who is better)."""
    rows = []
    for c in leaves():
        name = CRITERIA[c].name
        ua, ub = U.loc[a, c], U.loc[b, c]
        better = "=" if ua == ub else (b if ub > ua else a)
        rows.append((name, df.loc[a, c], df.loc[b, c], round(ua), round(ub), better))
    return pd.DataFrame(rows, columns=["criterion", f"{a}", f"{b}",
                                       f"U({a})", f"U({b})", "better"]).set_index("criterion")
