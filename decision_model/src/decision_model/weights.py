"""Step 6: weights with the swing method (in every node separately)."""

from .criteria import TREE, node_id

# Swing points: in every node the most important swing (worst -> best) gets 100,
# the others get points relative to it.
SWING = {
    # root
    "task_fit": 100,
    "topic_value": 80,
    "feasibility": 60,
    # feasibility
    "data_collection_time_h": 100,
    "data_availability": 90,
    # task fit
    "criteria_conflict": 100,
    "what_if": 70,
    "quantitative_share_pct": 60,
    "num_variants": 50,
    "num_criteria": 15,
    # topic value
    "usefulness": 100,
    "interest": 90,
    "originality": 40,
}


def local_weights(node) -> dict[str, float]:
    """Normalised weights of the node's children (sum = 1)."""
    ids = [node_id(c) for c in node["children"]]
    total = sum(SWING[i] for i in ids)
    return {i: SWING[i] / total for i in ids}


def global_weights(node=TREE, factor=1.0) -> dict[str, float]:
    """Global weight of every node = product of local weights on the path from the root."""
    result = {}
    for child in node["children"]:
        w = local_weights(node)[node_id(child)] * factor
        result[node_id(child)] = w
        if not isinstance(child, str):
            result.update(global_weights(child, w))
    return result
