"""Steps 0-1: load data, check it against data.yaml, find unacceptable variants."""

import pandas as pd
import yaml

from .const import DATA_FILE, MIN_CRITERIA, MIN_VARIANTS, YAML_FILE


def topics_from_yaml() -> pd.DataFrame:
    """Count the criteria of each topic in data.yaml and compute the quantitative share."""
    with open(YAML_FILE, encoding="utf-8") as f:
        topics = yaml.safe_load(f)
    rows = {}
    for topic_id, topic in topics.items():
        types = [kind for _, kind in topic["criteria"]]
        rows[topic_id] = {
            "num_variants": topic["num_variants"],
            "num_criteria": len(types),
            "quantitative_share_pct": round(100 * types.count("q") / len(types)),
        }
    return pd.DataFrame(rows).T


def load_data() -> pd.DataFrame:
    """Read data.csv and check that the derived columns match data.yaml."""
    df = pd.read_csv(DATA_FILE).set_index("id")
    from_yaml = topics_from_yaml()
    for column in from_yaml.columns:
        mismatch = df[column] != from_yaml.loc[df.index, column]
        if mismatch.any():
            raise ValueError(
                f"{column}: data.csv does not match data.yaml for {list(df.index[mismatch])}"
            )
    return df


def unacceptable(df: pd.DataFrame) -> pd.DataFrame:
    """Variants that violate the hard constraints, with the reason."""
    reasons = {}
    for topic_id, row in df.iterrows():
        r = []
        if row["num_variants"] < MIN_VARIANTS:
            r.append(f"num_variants {row['num_variants']} < {MIN_VARIANTS}")
        if row["num_criteria"] < MIN_CRITERIA:
            r.append(f"num_criteria {row['num_criteria']} < {MIN_CRITERIA}")
        if r:
            reasons[topic_id] = "; ".join(r)
    return pd.DataFrame({"variant": df.loc[list(reasons), "variant"],
                         "reason": pd.Series(reasons, dtype=str)})
