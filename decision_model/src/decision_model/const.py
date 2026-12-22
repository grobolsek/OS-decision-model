from pathlib import Path

DATA_FILE = Path("data/data.csv")
YAML_FILE = Path("data/data.yaml")
REPORT_DIR = Path("report")
FIGURES_DIR = REPORT_DIR / "figures"
TABLES_DIR = REPORT_DIR / "tables"

# Hard constraints of the assignment: a topic with fewer variants/criteria is unacceptable.
MIN_VARIANTS = 5
MIN_CRITERIA = 10
