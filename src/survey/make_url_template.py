"""Create urls.csv with every file that needs a URL; you paste the links in."""
import pandas as pd
from pathlib import Path

stim = pd.read_csv("data/survey/stimuli.csv")
if "excluded_reason" in stim:
    stim = stim[stim["excluded_reason"].isna()]

ids = list(stim["stim_id"]) + ["practice_1", "practice_2", "attn_1"]
out = Path("data/survey/urls.csv")
if out.exists():
    raise SystemExit("urls.csv already exists - not overwriting it.")
pd.DataFrame({"stim_id": ids, "filename": [f"{i}.wav" for i in ids],
              "url": ""}).to_csv(out, index=False)
print(f"{len(ids)} rows -> {out}")