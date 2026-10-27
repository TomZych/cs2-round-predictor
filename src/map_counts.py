#NOT NECESSARY TO PROJECT JS CURIOUS

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "processed" / "matches_EU.csv")

counts = df["map"].value_counts()
print(counts)