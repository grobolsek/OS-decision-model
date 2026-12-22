"""Figures for the report (seaborn, saved as PDF)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (only for figure/axes handling and saving)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from . import analysis as an  # noqa: E402
from .criteria import BRANCHES, ROOT, display_name, leaves  # noqa: E402
from .utility import (  # noqa: E402
    AVAILABILITY, CONFLICT, NUM_CRITERIA_POINTS, NUM_VARIANTS_POINTS, WHAT_IF, UTILITY_FUNCTIONS,
)
from .weights import global_weights  # noqa: E402

TEXT, TEXT2, GREY = "#191919", "#666666", "#b4b4b4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

# Every variant always has the same colour (categorical palette in fixed order).
COLORS = {
    "climbing_rope": BLUE,
    "used_car": ORANGE,
    "climbing_crag": AQUA,
    "laptop": "#f2a600",
    "home_heating": "#ee7fac",
    "social_network": "#6a4ce2",
    "masters_program": "#ec4647",
    "internship": "#008a17",
    "apartment": "#8c564b",
    "smartphone": "#7f7f7f",
}

SHORT = {
    "used_car": "Rabljen avto", "laptop": "Prenosnik", "internship": "Delovna praksa",
    "masters_program": "Magisterij", "apartment": "Stanovanje", "climbing_crag": "Plezališče",
    "smartphone": "Telefon", "social_network": "Socialno omrežje", "home_heating": "Ogrevanje",
    "ai_assistant": "AI asistent", "climbing_rope": "Plezalna vrv",
}

sns.set_theme(style="whitegrid", context="paper", font_scale=1.0, rc={
    "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "grid.color": "#eeeeee", "axes.titleweight": "bold",
    "legend.frameon": False, "savefig.bbox": "tight",
})


def short(v: str) -> str:
    return SHORT.get(v, v)


def palette(variants, highlighted):
    """Highlighted variants keep their colour, the others are grey (keyed by display name)."""
    return {short(v): (COLORS[v] if v in highlighted else GREY) for v in variants}


def _save(fig, path):
    sns.despine(fig=fig)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------------------


def utility_functions(df: pd.DataFrame, path):
    """Non-linear utility functions; dots are the values of the variants."""
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.2))
    curves = [
        ("data_collection_time_h", np.linspace(0, 13, 200), "ure"),
        ("num_variants", np.linspace(3, 64, 300), "število variant"),
        ("num_criteria", np.linspace(9, 14, 300), "število kriterijev"),
    ]
    for ax, (c, xs, label) in zip(axes[0], curves):
        f = UTILITY_FUNCTIONS[c]
        sns.lineplot(x=xs, y=[f(x) for x in xs], ax=ax, color=BLUE, linewidth=2)
        vals = sorted(df[c].unique())
        sns.scatterplot(x=vals, y=[f(v) for v in vals], ax=ax, color=BLUE, s=40,
                        edgecolor="white", linewidth=1.5, zorder=3)
        ax.set(title=display_name(c), xlabel=label, ylabel="koristnost", ylim=(-5, 110))
    for ax, (c, scale) in zip(axes[1], [("data_availability", AVAILABILITY),
                                         ("criteria_conflict", CONFLICT),
                                         ("what_if", WHAT_IF)]):
        names = {"no": "ne", "partial": "delno", "yes": "da"}
        x = [str(names.get(k, k)) for k in scale]
        sns.barplot(x=x, y=list(scale.values()), ax=ax, color=BLUE, width=0.6)
        for i, v in enumerate(scale.values()):
            ax.text(i, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set(title=display_name(c), ylabel="koristnost", ylim=(0, 115))
    fig.tight_layout()
    _save(fig, path)


def profile(U: pd.DataFrame, highlighted, path, dashed=()):
    """Line diagram of utilities (one line per variant), like parallel coordinates."""
    long = (U.rename(columns=display_name).rename(index=short)
            .reset_index(names="varianta")
            .melt(id_vars="varianta", var_name="kriterij", value_name="koristnost"))
    order = [short(v) for v in U.index if v not in highlighted] + [short(v) for v in highlighted]
    dashes = {short(v): ((4, 2) if v in dashed else "") for v in U.index}
    fig, ax = plt.subplots(figsize=(9, 3.6))
    sns.lineplot(data=long, x="kriterij", y="koristnost", hue="varianta", hue_order=order,
                 style="varianta", dashes=dashes, markers=["o"] * len(order), sort=False,
                 palette=palette(U.index, highlighted), ax=ax, linewidth=1.8, markersize=5)
    ax.set(xlabel="", ylim=(-5, 105))
    ax.tick_params(axis="x", rotation=25)
    plt.setp(ax.get_xticklabels(), ha="right")
    handles, labels = ax.get_legend_handles_labels()
    keep = [i for i, l in enumerate(labels) if l in [short(v) for v in highlighted]]
    ax.legend([handles[i] for i in keep], [labels[i] for i in keep],
              loc="upper left", bbox_to_anchor=(1, 1))
    _save(fig, path)


def sort_chart(V: pd.DataFrame, path):
    """Total scores split into contributions of the three branches (Hiview 'sort')."""
    g = global_weights()
    V = V.sort_values(ROOT, ascending=False)
    names = [short(v) for v in V.index]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    cumulative = np.zeros(len(V))
    layers = []
    for b in BRANCHES:
        cumulative = cumulative + g[b] * V[b].to_numpy()
        layers.append((b, cumulative.copy()))
    # draw the longest (cumulative) bars first, shorter ones on top -> stacked look
    for (b, cum), color in reversed(list(zip(layers, [BLUE, ORANGE, AQUA]))):
        sns.barplot(x=cum, y=names, ax=ax, color=color, label=display_name(b),
                    edgecolor="white", linewidth=1.5, width=0.65, orient="h")
    for i, s in enumerate(V[ROOT]):
        ax.text(s + 1, i, f"{s:.1f}", va="center", fontsize=8, color=TEXT)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.set(xlim=(0, 100), xlabel="skupna koristnost (prispevki glavnih vej)", ylabel="")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def weighted_differences(V: pd.DataFrame, a: str, b: str, path):
    """Weighted differences a - b per base criterion."""
    d = an.weighted_differences(V, a, b)
    data = pd.DataFrame({"kriterij": [display_name(c) for c in d.index], "razlika": d.values,
                         "v prid": [short(a) if x >= 0 else short(b) for x in d.values]})
    fig, ax = plt.subplots(figsize=(7, 3.4))
    sns.barplot(data=data, x="razlika", y="kriterij", hue="v prid", orient="h", ax=ax,
                palette={short(a): COLORS[a], short(b): COLORS[b]}, dodge=False, width=0.65)
    for i, x in enumerate(d.values):
        if abs(x) > 0.05:
            ax.text(x + (0.15 if x >= 0 else -0.15), i, f"{x:+.1f}", va="center",
                    ha="left" if x >= 0 else "right", fontsize=8, color=TEXT)
    lim = max(abs(d).max() * 1.35, 1)
    ax.axvline(0, color=TEXT2, linewidth=0.8)
    ax.set(xlim=(-lim, lim), xlabel="utežena razlika (točke skupne ocene)", ylabel="")
    ax.legend(title="v prid", loc="center left", bbox_to_anchor=(1, 0.5))
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def map_chart(V: pd.DataFrame, path, bold=()):
    """Map diagram: feasibility (x) vs benefit (y) with the efficient frontier."""
    p = an.map_coordinates(V)
    eff = an.efficient(p)
    frontier = p.loc[eff].sort_values("x")
    p = p.assign(meja=["na meji" if v in eff else "pod mejo" for v in p.index])
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sns.lineplot(data=frontier, x="x", y="y", ax=ax, color=BLUE, linestyle="--",
                 linewidth=1.5, label="učinkovita meja", sort=False)
    sns.scatterplot(data=p, x="x", y="y", hue="meja", palette={"na meji": BLUE, "pod mejo": GREY},
                    s=90, edgecolor="white", linewidth=2, ax=ax, zorder=3, legend=False)
    for v, row in p.iterrows():
        ax.annotate(short(v), (row.x, row.y), xytext=(6, 5), textcoords="offset points",
                    fontsize=8, color=TEXT, fontweight="bold" if v in bold else "normal")
    ax.set(xlabel=f"{display_name('feasibility')} (koristnost)",
           ylabel=f"{display_name('task_fit')} + {display_name('topic_value')} (koristnost)")
    ax.legend(loc="lower left")
    _save(fig, path)


def sensitivity_chart(V: pd.DataFrame, nodes, highlighted, path, cols=3):
    """Sensitivity analysis: total score vs. weight of the node (one panel per node)."""
    rows = int(np.ceil(len(nodes) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.9 * rows), squeeze=False,
                             sharey=True)
    g = global_weights()
    shown = set(highlighted)
    for ax, node in zip(axes.flat, nodes):
        table = an.sensitivity(V, node, steps=101)
        points = [p for p in an.breakpoints(an.sensitivity(V, node)) if p[0] < 99.5]
        hl = list(dict.fromkeys(list(highlighted) + [after for _, _, after in points]))
        shown.update(hl)
        long = (table.rename(columns=short).reset_index(names="utež")
                .melt(id_vars="utež", var_name="varianta", value_name="ocena"))
        order = [short(v) for v in V.index if v not in hl] + [short(v) for v in hl]
        sns.lineplot(data=long, x="utež", y="ocena", hue="varianta", hue_order=order,
                     palette=palette(V.index, hl), ax=ax, linewidth=1.6, legend=False)
        ax.axvline(g[node] * 100, color=TEXT, linewidth=1, linestyle=":")
        for j, (w, _, after) in enumerate(points):
            ax.axvline(w, color=TEXT2, linewidth=1, linestyle="--")
            right = w < 70
            ax.text(w + 1.5 if right else w - 1.5, 4 + 14 * j, f"{w:.0f} % → {short(after)}",
                    fontsize=7, color=TEXT, ha="left" if right else "right",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
        ax.set(title=display_name(node), xlabel="utež [%]", ylabel="skupna koristnost",
               xlim=(0, 100), ylim=(0, 100))
    for ax in list(axes.flat)[len(nodes):]:
        ax.set_visible(False)
    fig.tight_layout()
    handles = [plt.Line2D([], [], color=COLORS[v], linewidth=2) for v in V.index if v in shown]
    fig.legend(handles, [short(v) for v in V.index if v in shown], loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=len(handles))
    _save(fig, path)


def stability_chart(V: pd.DataFrame, path):
    """For every node: weight interval in which the winner does not change + current weight."""
    g = global_weights()
    nodes = BRANCHES + leaves()
    rows = []
    for n in nodes:
        lo, hi = an.stability_interval(V, n)
        prefix = "▸ " if n in BRANCHES else ""
        rows.append({"vozlišče": prefix + display_name(n), "lo": lo, "hi": hi, "w": g[n] * 100})
    data = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    # light bar up to `hi`, white bar up to `lo` on top -> interval [lo, hi]
    sns.barplot(data=data, x="hi", y="vozlišče", color="#cce3fd", width=0.55, orient="h", ax=ax)
    sns.barplot(data=data, x="lo", y="vozlišče", color="white", width=0.55, orient="h", ax=ax)
    sns.scatterplot(data=data, x="w", y="vozlišče", color=BLUE, s=50, edgecolor="white",
                    linewidth=1.5, ax=ax, zorder=3)
    for i, r in data.iterrows():
        inside = r.hi > 85
        ax.text(r.hi - 1.5 if inside else r.hi + 1.5, i, f"{r.lo:.0f}–{r.hi:.0f} %",
                va="center", ha="right" if inside else "left", fontsize=7, color=TEXT2)
    ax.set(xlim=(0, 100), ylabel="",
           xlabel="utež [%]  (pas = zmagovalec se ne spremeni, pika = trenutna utež)")
    ax.grid(axis="y", visible=False)
    _save(fig, path)
