"""Runs the whole model (steps 0-11) and writes figures and tables for the report."""

import pandas as pd

from . import analysis as an
from . import methods
from . import plots
from .const import FIGURES_DIR, TABLES_DIR
from .criteria import BRANCHES, CRITERIA, ROOT, TREE, check_tree, display_name, leaves, tree_text
from .data import load_data, unacceptable
from .dominance import comparison, dominated
from .evaluation import evaluate
from .latex import to_latex
from .plots import short
from .utility import utilities
from .weights import SWING, global_weights, local_weights

BEST = "climbing_rope"
ALTERNATIVE = "used_car"
THIRD = "climbing_crag"

# Realistic what-if changes: key -> (description, {variant: {criterion: new value}})
WHAT_IF_SCENARIOS = {
    "A": ("Vrv kupim še pred oddajo seminarja: uporabnost 5 → 2",
          {BEST: {"usefulness": 2}}),
    "B": ("Brez predizbora moram zbrati podatke za vseh 62 vrvi: št. variant 15 → 62, čas 7 h → 12 h",
          {BEST: {"num_variants": 62, "data_collection_time_h": 12}}),
    "C": ("Za avto najdem izvoz oglasov: čas 6 h → 3 h",
          {ALTERNATIVE: {"data_collection_time_h": 3}}),
    "D": ("C + letos res kupujem avto: uporabnost 3 → 5",
          {ALTERNATIVE: {"data_collection_time_h": 3, "usefulness": 5}}),
    "E": ("Za plezališča uporabim spletno bazo smeri: dostopnost 3 → 5, čas 6 h → 4 h",
          {THIRD: {"data_availability": 5, "data_collection_time_h": 4}}),
}

SHORT_COLUMNS = {
    "data_availability": "Dost.", "data_collection_time_h": "Čas [h]", "num_variants": "Št. var.",
    "num_criteria": "Št. krit.", "quantitative_share_pct": "Kvant. [%]",
    "criteria_conflict": "Konfl.", "what_if": "Kaj-če", "usefulness": "Upor.",
    "interest": "Zanim.", "originality": "Orig.",
}


def step(title):
    print("\n" + "=" * 80 + f"\n{title}\n" + "=" * 80)


def main():
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # -- Steps 0-1: data and hard constraints ----------------------------------------------
    step("Steps 0-1: data and unacceptable variants")
    df_all = load_data()
    print(df_all.to_string())
    raw = df_all[leaves()].rename(index=short, columns=SHORT_COLUMNS)
    raw["Kaj-če"] = raw["Kaj-če"].map({"yes": "da", "partial": "delno", "no": "ne"})
    to_latex(raw, TABLES_DIR / "data.tex", index_name="Tema")

    removed = unacceptable(df_all)
    print("\nUnacceptable:\n", removed.to_string())
    df = df_all.drop(index=removed.index)

    # -- Step 2: criteria and tree -----------------------------------------------------------
    step("Step 2: criteria and tree")
    check_tree()
    print(tree_text())
    directions = {"max": "več je bolje", "min": "manj je bolje", "optimum": "optimum"}
    crit = pd.DataFrame(
        [(CRITERIA[c].name, CRITERIA[c].description, CRITERIA[c].unit, directions[CRITERIA[c].direction])
         for c in leaves()], columns=["Kriterij", "Opis", "Enota", "Smer"]).set_index("Kriterij")
    to_latex(crit, TABLES_DIR / "criteria.tex", align="p{3.6cm}p{6.4cm}ll", index_name="Kriterij")

    # -- Step 5 (needed by step 3): utilities ---------------------------------------------------
    U_all = utilities(df)
    print("\nUtilities:\n", U_all.round(1).to_string())
    to_latex(U_all.rename(index=short, columns=SHORT_COLUMNS), TABLES_DIR / "utilities.tex",
             decimals=0, index_name="Tema")
    plots.utility_functions(df, FIGURES_DIR / "utility_functions.pdf")

    # -- Step 3: dominated variants ----------------------------------------------------------
    step("Step 3: dominated variants")
    dom = dominated(U_all)
    for a, by in dom.items():
        b = by[0]
        t = comparison(df, U_all, a, b)
        t.columns = [short(a), short(b), f"U({short(a)})", f"U({short(b)})", "Boljša"]
        t["Boljša"] = t["Boljša"].map(lambda x: x if x == "=" else short(x))
        for col in t.columns[:2]:
            t[col] = t[col].map(lambda x: {"yes": "da", "partial": "delno", "no": "ne"}.get(x, x))
        print(f"\n{a} dominated by {by}\n", t.to_string())
        to_latex(t.astype(object), TABLES_DIR / f"dominance_{a}.tex", align="lrrrrl",
                 decimals=0, index_name="Kriterij")
        plots.profile(U_all.loc[[a, b]], [b, a], FIGURES_DIR / f"dominance_{a}.pdf", dashed=[a])
    df = df.drop(index=list(dom))
    U = utilities(df)
    print("\nRemaining:", list(df.index))

    # -- Step 6: weights ------------------------------------------------------------------------
    step("Step 6: weights")
    g = global_weights()
    rows = []
    for branch in TREE["children"]:
        wb = local_weights(TREE)[branch["id"]]
        rows.append((rf"\textbf{{{branch['name']}}}", SWING[branch["id"]], wb * 100, wb * 100))
        for leaf in branch["children"]:
            rows.append((r"\quad " + CRITERIA[leaf].name, SWING[leaf],
                         local_weights(branch)[leaf] * 100, g[leaf] * 100))
    w_table = pd.DataFrame(rows, columns=["", "Swing", "Lokalna [%]", "Globalna [%]"]).set_index("")
    print(w_table.round(1).to_string())
    print("sum of leaf weights:", round(sum(g[c] for c in leaves()), 6))
    to_latex(w_table, TABLES_DIR / "weights.tex", align="lrrr", index_name="Vozlišče")

    # -- Step 4: simple methods + profile --------------------------------------------------------
    step("Step 4: simple methods")
    order = sorted(leaves(), key=lambda c: -g[c])
    ranks = methods.average_rank(U)
    simple = pd.DataFrame({
        "Leksikografska": [short(v) for v in methods.lexicographic(U, order)],
        "Maximin": [short(v) for v in methods.maximin(U)],
        "Maximax": [short(v) for v in methods.maximax(U)],
        "Povprečni rang": [f"{short(v)} ({r:.2f})".replace(".", ",") for v, r in ranks.items()],
    }, index=range(1, len(U) + 1))
    print("lexicographic order:", [display_name(c) for c in order])
    print(simple.to_string())
    to_latex(simple, TABLES_DIR / "simple_methods.tex", align="rllll", index_name="Mesto")
    plots.profile(U, [BEST, ALTERNATIVE, THIRD], FIGURES_DIR / "profile.pdf")

    # -- Step 7: evaluation ------------------------------------------------------------------------
    step("Step 7: evaluation")
    V = evaluate(U)
    scores = V[BRANCHES + [ROOT]].sort_values(ROOT, ascending=False)
    print(scores.round(1).to_string())
    print(f"\nCheck {BEST}: " + " + ".join(
        f"{g[b]:.3f}*{V.loc[BEST, b]:.1f}" for b in BRANCHES) + f" = {V.loc[BEST, ROOT]:.2f}")
    to_latex(scores.rename(index=short, columns=display_name).rename(columns={
        display_name(ROOT): "Skupaj", display_name("task_fit"): "Ustreznost"}),
        TABLES_DIR / "scores.tex", index_name="Tema")
    plots.sort_chart(V, FIGURES_DIR / "sort.pdf")

    # -- Step 8: best vs. alternative ------------------------------------------------------------
    step("Step 8: best vs. alternative")
    for other in [ALTERNATIVE, THIRD]:
        d = an.weighted_differences(V, BEST, other)
        print(f"{BEST} - {other} = {d.sum():.2f}:", {k: round(v, 2) for k, v in d.items()})
        plots.weighted_differences(V, BEST, other, FIGURES_DIR / f"differences_{other}.pdf")

    # -- Step 9: map -------------------------------------------------------------------------------
    step("Step 9: map")
    p = an.map_coordinates(V)
    print(p.round(1).to_string())
    print("efficient:", an.efficient(p))
    plots.map_chart(V, FIGURES_DIR / "map.pdf", bold=[BEST, ALTERNATIVE])

    # -- Step 10: sensitivity -----------------------------------------------------------------------
    step("Step 10: sensitivity")
    for n in an.ALL_NODES:
        lo, hi = an.stability_interval(V, n)
        bp = [(round(w, 1), short(b), short(a)) for w, b, a in an.breakpoints(an.sensitivity(V, n))]
        print(f"{display_name(n):35s} w={g[n] * 100:5.1f}%  stable {lo:5.1f}-{hi:5.1f}%  {bp}")
    highlighted = [BEST, ALTERNATIVE, THIRD]
    plots.sensitivity_chart(V, BRANCHES, highlighted, FIGURES_DIR / "sensitivity_branches.pdf")
    plots.sensitivity_chart(V, ["data_collection_time_h", "interest", "originality"],
                            highlighted, FIGURES_DIR / "sensitivity_leaves.pdf")
    plots.stability_chart(V, FIGURES_DIR / "stability.pdf")

    # -- Step 11: what-if ---------------------------------------------------------------------------
    step("Step 11: what-if")
    rows = []
    for key, (description, changes) in WHAT_IF_SCENARIOS.items():
        S = an.what_if(df, changes)[ROOT].sort_values(ascending=False)
        variant = next(iter(changes))
        rows.append((key, short(variant), V.loc[variant, ROOT], S[variant],
                     list(S.index).index(variant) + 1, short(S.index[0]), S.iloc[0]))
        print(key, description, [(short(i), round(v, 1)) for i, v in S.head(3).items()])
    wi = pd.DataFrame(rows, columns=["", "Varianta", "Prej", "Potem", "Mesto", "Zmagovalec",
                                     "Ocena zmag."]).set_index("")
    to_latex(wi, TABLES_DIR / "what_if.tex", align="clrrrlr")
    print(f"\nPoints {ALTERNATIVE} needs on a single criterion for first place:")
    for c in leaves():
        need = an.required_points(V, ALTERNATIVE, c)
        print(f"  {display_name(c):35s} now {U.loc[ALTERNATIVE, c]:5.1f}  needs +{need:6.1f}"
              f"  {'(impossible)' if U.loc[ALTERNATIVE, c] + need > 100 else ''}")


if __name__ == "__main__":
    main()
