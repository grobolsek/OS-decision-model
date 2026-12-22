"""Step 2: base criteria (description, unit, direction) and the hierarchical tree."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Criterion:
    name: str         # display name for the report (Slovene)
    description: str  # what the criterion measures (Slovene, for the report)
    unit: str
    direction: str    # "max", "min" or "optimum"


CRITERIA = {
    "data_availability": Criterion(
        "Dostopnost podatkov",
        "Ali so podatki javno dostopni ali jih moram oceniti sam.", "ocena 1-5", "max"),
    "data_collection_time_h": Criterion(
        "Čas zbiranja podatkov",
        "Koliko ur vzame zbiranje podatkov za vse variante.", "h", "min"),
    "num_variants": Criterion(
        "Št. variant",
        "Realno število variant po izločitvi neustreznih.", "število", "optimum"),
    "num_criteria": Criterion(
        "Št. kriterijev",
        "Število smiselnih osnovnih kriterijev teme.", "število", "max"),
    "quantitative_share_pct": Criterion(
        "Delež kvantitativnih kriterijev",
        "Delež kriterijev z merljivo vrednostjo (EUR, km, GB) namesto ocene.", "%", "max"),
    "criteria_conflict": Criterion(
        "Konfliktnost kriterijev",
        "Koliko si kriteriji med variantami nasprotujejo (trade-offi).", "ocena 1-5", "max"),
    "what_if": Criterion(
        "Možnost kaj-če analize",
        "Ali tema ponuja realne spremembe vrednosti (popust, subvencija).", "ne/delno/da", "max"),
    "usefulness": Criterion(
        "Uporabnost rezultata",
        "Ali bom rezultat modela res uporabil pri odločitvi.", "ocena 1-5", "max"),
    "interest": Criterion(
        "Zanimivost",
        "Koliko me tema zanima in motivira.", "ocena 1-5", "max"),
    "originality": Criterion(
        "Originalnost",
        "1 = tipičen šolski primer, 5 = neobičajna tema.", "ocena 1-5", "max"),
}

# Hierarchical tree: an inner node has an English "id", a display "name" (Slovene) and
# "children"; a leaf is a column name from CRITERIA.
TREE = {
    "id": "overall", "name": "Primernost teme",
    "children": [
        {"id": "feasibility", "name": "Izvedljivost", "children": [
            "data_availability",
            "data_collection_time_h",
        ]},
        {"id": "task_fit", "name": "Ustreznost za nalogo", "children": [
            "num_variants",
            "num_criteria",
            "quantitative_share_pct",
            "criteria_conflict",
            "what_if",
        ]},
        {"id": "topic_value", "name": "Vrednost teme", "children": [
            "usefulness",
            "interest",
            "originality",
        ]},
    ],
}
ROOT = TREE["id"]
BRANCHES = [child["id"] for child in TREE["children"]]


def node_id(node) -> str:
    return node if isinstance(node, str) else node["id"]


def display_name(nid: str) -> str:
    """Display name (Slovene) of a criterion or an inner node."""
    if nid in CRITERIA:
        return CRITERIA[nid].name

    def find(node):
        if isinstance(node, str):
            return None
        if node["id"] == nid:
            return node["name"]
        return next((n for n in map(find, node["children"]) if n), None)

    return find(TREE)


def leaves(node=TREE) -> list[str]:
    """Base criteria (leaves) in tree order."""
    if isinstance(node, str):
        return [node]
    return [leaf for child in node["children"] for leaf in leaves(child)]


def check_tree():
    """Every criterion is exactly once in the tree and no inner node has a single child."""
    tree_leaves = leaves()
    assert sorted(tree_leaves) == sorted(CRITERIA), "tree leaves != CRITERIA"

    def walk(node):
        if isinstance(node, str):
            return
        assert len(node["children"]) > 1, f"node '{node['name']}' has a single child"
        for child in node["children"]:
            walk(child)

    walk(TREE)


def tree_text(node=TREE, prefix="") -> str:
    """Tree as text (for printing)."""
    lines = [] if prefix else [node["name"]]
    children = node["children"]
    for i, child in enumerate(children):
        last = i == len(children) - 1
        branch, extend = ("└── ", "    ") if last else ("├── ", "│   ")
        if isinstance(child, str):
            c = CRITERIA[child]
            lines.append(f"{prefix}{branch}{c.name} [{c.unit}, {c.direction}]")
        else:
            lines.append(f"{prefix}{branch}{child['name']}")
            lines.append(tree_text(child, prefix + extend))
    return "\n".join(lines)
