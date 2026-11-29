"""Turn the Qualtrics export into clean per-participant tables.

For every participant: which clip they heard, at which position (if known),
and their rhythm / texture / overall ratings.

Usage:
    python -m src.survey.responses_table
    python -m src.survey.responses_table --export path/to/export.csv --include_preview

Outputs (in data/survey/responses/):
    all_ratings.csv          one row per rating, all participants
    participants.csv         one row per participant (background + practice)
    P01_<ResponseId>.csv ... one clean table per participant
    responses.xlsx           same tables, one sheet per participant
"""
import argparse
import re
from pathlib import Path

import pandas as pd

# Question IDs in the export -> readable names.
# Loop questions appear as "<row>_<QID>", e.g. "17_Q1".
LOOP_QS = {"Q1": "rhythm", "Q2": "texture", "Q3": "overall"}
TIMING_Q = "Q7_Page Submit"              # seconds spent on the trial page
PRACTICE = {                              # practice ratings (not analysed)
    "practice_1": {"Q17": "rhythm", "Q18": "texture", "Q19": "overall"},
    "practice_2": {"Q21": "rhythm", "Q22": "texture", "Q23": "overall"},
}
GENRES = {"Q10_1": "fam_electronic", "Q10_2": "fam_rock", "Q10_3": "fam_folk",
          "Q10_4": "fam_experimental", "Q10_5": "fam_hardtechno"}
OPEN_Q = "Q25"


def load_export(path):
    """Qualtrics CSV: row 0 = column names, rows 1-2 = labels / import IDs."""
    df = pd.read_csv(path, skiprows=[1, 2], dtype=str)
    return df


def presentation_order(resp, n_rows):
    """Return {loop_row: position} if the order can be recovered, else {}.

    1st choice: Qualtrics viewing-order columns (*_DO), exported when
                'Export viewing order data for randomized surveys' is ticked.
    2nd choice: the __js_seq / seq embedded-data field (stim_ids in order).
    """
    for col in resp.index:
        if col.endswith("_DO") and pd.notna(resp[col]):
            toks = [t for t in str(resp[col]).split("|") if t.strip()]
            if toks and all(t.strip().isdigit() for t in toks):
                rows = [int(t) for t in toks]
                if all(1 <= r <= n_rows for r in rows):
                    return {r: i + 1 for i, r in enumerate(rows)}
    return {}


def order_from_seq(resp, row_of_stim):
    for col in ("__js_seq", "seq"):
        if col in resp.index and pd.notna(resp[col]) and str(resp[col]).strip():
            ids = [s.strip() for s in str(resp[col]).split("|") if s.strip()]
            pos, out = 0, {}
            for s in ids:
                pos += 1                      # attention clip also takes a position
                if s in row_of_stim:
                    out[row_of_stim[s]] = pos
            return out
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="data/survey/qualtrics_report.csv")
    ap.add_argument("--loop", default="data/survey/loop_merge.csv")
    ap.add_argument("--out_dir", default="data/survey/responses")
    ap.add_argument("--include_preview", action="store_true",
                    help="keep test responses made from Preview")
    ap.add_argument("--include_unfinished", action="store_true")
    args = ap.parse_args()

    raw = load_export(args.export)
    loop = pd.read_csv(args.loop)
    row_to_stim = {i + 1: s for i, s in enumerate(loop["stim_id"])}
    stim_to_row = {s: r for r, s in row_to_stim.items()}

    n_all = len(raw)
    if not args.include_preview and "DistributionChannel" in raw:
        raw = raw[raw["DistributionChannel"] != "preview"]
    if not args.include_unfinished and "Finished" in raw:
        raw = raw[raw["Finished"] == "1"]
    print(f"Responses in export: {n_all} | kept: {len(raw)}"
          + ("" if args.include_preview else "  (preview responses dropped; "
             "use --include_preview to keep them)"))
    if raw.empty:
        raise SystemExit("No responses left to process.")

    loop_rows = sorted({int(m.group(1)) for c in raw.columns
                        if (m := re.match(r"^(\d+)_Q1$", c))})
    if max(loop_rows) > len(row_to_stim):
        raise SystemExit("Export has more loop rows than loop_merge.csv - "
                         "is this the right loop file?")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_rows, people, sheets = [], [], {}
    warned_order = False

    for i, (_, r) in enumerate(raw.iterrows(), start=1):
        pid = f"P{i:02d}"
        order = presentation_order(r, len(row_to_stim)) or order_from_seq(r, stim_to_row)
        if not order and not warned_order:
            print("\nNOTE: presentation order not found in this export "
                  "(no *_DO columns, __js_seq empty). 'position' will be blank.\n"
                  "      Fix: in the export dialog tick 'Export viewing order data "
                  "for randomized surveys'.")
            warned_order = True

        rows = []
        for k in loop_rows:
            vals = {name: r.get(f"{k}_{q}") for q, name in LOOP_QS.items()}
            if all(pd.isna(v) for v in vals.values()):
                continue                                  # clip not shown to this person
            rows.append({
                "participant": pid,
                "response_id": r["ResponseId"],
                "date": r["StartDate"],
                "position": order.get(k),
                "loop_row": k,
                "stim_id": row_to_stim[k],
                **{n: pd.to_numeric(v, errors="coerce") for n, v in vals.items()},
                "seconds_on_page": pd.to_numeric(r.get(f"{k}_{TIMING_Q}"),
                                                 errors="coerce"),
            })
        t = pd.DataFrame(rows)
        if not t.empty:
            sort_cols = ["position", "loop_row"] if t["position"].notna().any() else ["loop_row"]
            t = t.sort_values(sort_cols).reset_index(drop=True)
            t["position"] = t["position"].astype("Int64")
        all_rows.append(t)

        person = {"participant": pid, "response_id": r["ResponseId"],
                  "date": r["StartDate"],
                  "duration_min": round(float(r["Duration (in seconds)"]) / 60, 1),
                  "n_trials": len(t),
                  "audio_error": r.get("__js_audioError"),
                  **{n: r.get(c) for c, n in GENRES.items()}}
        for clip, qs in PRACTICE.items():
            for c, n in qs.items():
                person[f"{clip}_{n}"] = r.get(c)
        person["open_answer"] = r.get(OPEN_Q)
        people.append(person)

        fname = out / f"{pid}_{r['ResponseId']}.csv"
        t.to_csv(fname, index=False)
        sheets[pid] = t

        # print a compact table for this participant
        print(f"\n=== {pid}  ({r['ResponseId']}, {r['StartDate']}, "
              f"{person['duration_min']} min) ===")
        show = ["position", "stim_id", "rhythm", "texture", "overall", "seconds_on_page"]
        print(t[show].to_string(index=False) if not t.empty else "(no trial ratings)")

    ratings = pd.concat(all_rows, ignore_index=True)
    ratings.to_csv(out / "all_ratings.csv", index=False)
    pd.DataFrame(people).to_csv(out / "participants.csv", index=False)

    with pd.ExcelWriter(out / "responses.xlsx") as xw:
        pd.DataFrame(people).to_excel(xw, sheet_name="participants", index=False)
        ratings.to_excel(xw, sheet_name="all_ratings", index=False)
        for pid, t in sheets.items():
            t.to_excel(xw, sheet_name=pid, index=False)

    print(f"\nSaved to {out}/ : all_ratings.csv, participants.csv, "
          f"one CSV per participant, responses.xlsx")


if __name__ == "__main__":
    main()