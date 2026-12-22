"""Step 7: linear (weighted sum) model, evaluated from the leaves to the root."""

import pandas as pd

from .criteria import TREE, node_id
from .weights import local_weights


def evaluate(U: pd.DataFrame, node=TREE) -> pd.DataFrame:
    """Values of all nodes (leaves + inner nodes); an inner node is the weighted sum of its children."""
    result = pd.DataFrame(index=U.index)
    value = 0
    weights = local_weights(node)
    for child in node["children"]:
        cid = node_id(child)
        if isinstance(child, str):
            result[cid] = U[cid]
        else:
            result = pd.concat([result, evaluate(U, child)], axis=1)
        value = value + weights[cid] * result[cid]
    result[node["id"]] = value
    return result
