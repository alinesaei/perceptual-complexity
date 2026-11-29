"""Join stimuli with hosted URLs -> table to paste into Qualtrics Loop & Merge."""
import pandas as pd

stim = pd.read_csv("data/survey/stimuli.csv")
if "excluded_reason" in stim:
    stim = stim[stim["excluded_reason"].isna()]

urls = pd.read_csv("data/survey/urls.csv")
urls = urls[urls["stim_id"].str.startswith("stim_")]   # practice/attn handled separately

# every stimulus must have a URL
sheet = stim[["stim_id"]].merge(urls[["stim_id", "url"]], on="stim_id", how="left")
missing = sheet[sheet["url"].isna() | (sheet["url"].astype(str).str.strip() == "")]
if len(missing):
    raise SystemExit(f"Missing URLs for: {list(missing['stim_id'])}")

# no URL may be used twice
dups = sheet[sheet["url"].duplicated(keep=False)]
if len(dups):
    raise SystemExit(f"Same URL used more than once: {list(dups['stim_id'])}")

sheet.to_csv("data/survey/loop_merge.csv", index=False)
print(f"{len(sheet)} loop rows -> data/survey/loop_merge.csv")