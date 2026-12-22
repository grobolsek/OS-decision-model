"""DataFrame -> LaTeX table (booktabs) for the report."""

import pandas as pd


def _fmt(x, decimals):
    if isinstance(x, float):
        return f"{x:.{decimals}f}".replace(".", ",")
    return str(x).replace("%", r"\%").replace("&", r"\&").replace("_", r"\_")


def to_latex(df: pd.DataFrame, path, align=None, decimals=1, index_name=""):
    """Write df as a booktabs tabular (decimal comma, ints stay ints)."""
    align = align or "l" + "r" * len(df.columns)
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule",
             " & ".join([index_name] + [_fmt(c, decimals) for c in df.columns]) + r" \\",
             r"\midrule"]
    for row in df.itertuples():  # itertuples keeps the dtype of every cell
        lines.append(" & ".join(_fmt(x, decimals) for x in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
