import argparse
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata, t as t_dist

DIMS = ["rhythm", "texture", "overall"]
DESC = ["pulse_clarity", "event_density", "spectral_flatness"]
LABEL = {"pulse_clarity": "Pulse clarity", "event_density": "Event density",
         "spectral_flatness": "Spectral flatness", "spectral_contrast": "Spectral contrast",
         "ioi_entropy": "IOI entropy", "syncopation": "Syncopation"}
LOOP_QS = {"Q1": "rhythm", "Q2": "texture", "Q3": "overall"}
TIMING = "Q7_Page Submit"
CLIP_S, MAX_SKIPS = 10.2, 5

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
COL = {"DSP": "#8a8984", "AST": "#2a78d6", "MERT": "#eb6834"}
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "font.size": 10})

def load_ratings(export, loop_path):
    raw = pd.read_csv(export, skiprows=[1, 2], dtype=str)
    done = raw[(raw.get("DistributionChannel", "") != "preview") & (raw["Finished"] == "1")]
    loop = pd.read_csv(loop_path)
    row2s = {i + 1: s for i, s in enumerate(loop["stim_id"])}
    rows = sorted({int(m.group(1)) for c in raw.columns if (m := re.match(r"^(\d+)_Q1$", c))})
    rec = []
    for _, r in done.iterrows():
        for k in rows:
            v = {n: pd.to_numeric(r.get(f"{k}_{q}"), errors="coerce") for q, n in LOOP_QS.items()}
            if all(pd.isna(x) for x in v.values()):
                continue
            rec.append({"participant": r["ResponseId"], "stim_id": row2s[k], **v,
                        "seconds": pd.to_numeric(r.get(f"{k}_{TIMING}"), errors="coerce")})
    R = pd.DataFrame(rec).dropna(subset=DIMS)
    skips = R.groupby("participant")["seconds"].apply(lambda s: (s < CLIP_S).sum())
    keep = skips.index[skips <= MAX_SKIPS]
    return R, R[R.participant.isin(keep)], skips


def split_half(R, dim, n=500, seed=0):
    rng = np.random.default_rng(seed)
    ps = np.array(R.participant.unique())
    out = []
    for _ in range(n):
        rng.shuffle(ps)
        h = set(ps[: len(ps) // 2])
        a = R[R.participant.isin(h)].groupby("stim_id")[dim].mean()
        b = R[~R.participant.isin(h)].groupby("stim_id")[dim].mean()
        j = pd.concat([a, b], axis=1).dropna()
        r = np.corrcoef(j.iloc[:, 0], j.iloc[:, 1])[0, 1]
        out.append(2 * r / (1 + r))
    return float(np.mean(out))

def boot_ci(x, y, n=5000, seed=1):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x), np.asarray(y)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        vals.append(spearmanr(x[i], y[i])[0])
    return np.percentile(vals, [2.5, 97.5])


def boot_diff(h, a, b, n=5000, seed=2):
    rng = np.random.default_rng(seed)
    h, a, b = map(np.asarray, (h, a, b))
    d = []
    for _ in range(n):
        i = rng.integers(0, len(h), len(h))
        d.append(spearmanr(h[i], a[i])[0] - spearmanr(h[i], b[i])[0])
    d = np.array(d)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return np.percentile(d, [2.5, 97.5]), min(p, 1.0)


def williams(r12, r13, r23, n):
    """Williams' t-test for two dependent correlations sharing variable 1
    (applied to Spearman rho, i.e. Pearson on ranks)."""
    detR = 1 - r12**2 - r13**2 - r23**2 + 2 * r12 * r13 * r23
    rbar = (r12 + r13) / 2
    t = (r12 - r13) * np.sqrt((n - 1) * (1 + r23) /
                              (2 * (n - 1) / (n - 3) * detR + rbar**2 * (1 - r23)**3))
    return t, 2 * t_dist.sf(abs(t), n - 3)


def partial_spearman(x, y, z):
    """Spearman correlation of x and y controlling for z (on ranks)."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    def resid(a):
        beta = np.polyfit(rz, a, 1)
        return a - np.polyval(beta, rz)
    return np.corrcoef(resid(rx), resid(ry))[0, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="data/survey/qualtrics_export.csv")
    ap.add_argument("--loop", default="data/survey/loop_merge.csv")
    ap.add_argument("--stimuli", default="data/survey/stimuli.csv")
    ap.add_argument("--ast", default="data/survey/model_predictions_ast.csv")
    ap.add_argument("--mert", default="data/survey/model_predictions_mert.csv")
    ap.add_argument("--extra", default="data/targets/extra_targets.csv",
                    help="extra DSP descriptors per file (used if present)")
    ap.add_argument("--out_dir", default="data/survey/comparison")
    ap.add_argument("--zscore", action="store_true",
                    help="z-score each listener's ratings before averaging per clip")
    args = ap.parse_args()
    if args.zscore:
        args.out_dir = args.out_dir.rstrip("/") + "_zscore"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    say = lambda s="": (print(s), lines.append(s))

    R_all, R, skips = load_ratings(args.export, args.loop)
    say(f"Participants: {R_all.participant.nunique()} completed, "
        f"{(skips > MAX_SKIPS).sum()} excluded (skipped >{MAX_SKIPS} clips) "
        f"-> {R.participant.nunique()} used, {len(R)} ratings")

    if args.zscore:
        for d in DIMS:
            g = R.groupby("participant")[d]
            R[d] = ((R[d] - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0)
        say("Ratings z-scored per listener before averaging")

    st = pd.read_csv(args.stimuli)
    if Path(args.extra).exists():
        ex = pd.read_csv(args.extra)
        st = st.merge(ex[[c for c in ex.columns if c == "file" or c not in st.columns]],
                      on="file", how="left")
    st = st.set_index("stim_id")
    ast = pd.read_csv(args.ast).set_index("stim_id").add_prefix("AST_")
    mert = pd.read_csv(args.mert).set_index("stim_id").add_prefix("MERT_")
    # descriptors = those both models predict and the DSP table has
    global DESC
    DESC = [c[len("AST_pred_"):] for c in ast.columns if c.startswith("AST_pred_")
            and f"MERT_{c[4:]}" in mert.columns and c[len("AST_pred_"):] in st.columns]
    say("Descriptors compared: " + ", ".join(DESC))
    clip = (R.groupby("stim_id")[DIMS].mean()
            .join(st[DESC + ["genre"]])
            .join(ast[[f"AST_pred_{d}" for d in DESC]])
            .join(mert[[f"MERT_pred_{d}" for d in DESC]])
            .dropna())
    n = len(clip)
    clip.to_csv(out / "clip_level.csv")
    say(f"Clips with all data: {n}")

    # --- noise ceiling
    rel = {d: split_half(R, d) for d in DIMS}
    ceil = {d: np.sqrt(rel[d]) for d in DIMS}
    say("Reliability of clip means: " + ", ".join(f"{d} {rel[d]:.2f}" for d in DIMS))
    say("Noise ceiling (sqrt reliability): " + ", ".join(f"{d} {ceil[d]:.2f}" for d in DIMS))

    # --- models vs teacher (sanity: do the students reproduce the DSP on these clips?)
    say("\nStudents vs DSP teacher on the 95 survey clips (Spearman rho):")
    for d in DESC:
        say(f"  {LABEL[d]:18s} AST {spearmanr(clip[f'AST_pred_{d}'], clip[d])[0]:+.2f}"
            f"   MERT {spearmanr(clip[f'MERT_pred_{d}'], clip[d])[0]:+.2f}")

    # --- every predictor vs every human dimension
    preds = {}
    for d in DESC:
        preds[("DSP", d)] = clip[d]
        preds[("AST", d)] = clip[f"AST_pred_{d}"]
        preds[("MERT", d)] = clip[f"MERT_pred_{d}"]
    rows = []
    for (src, d), x in preds.items():
        for dim in DIMS:
            rho, p = spearmanr(x, clip[dim])
            lo, hi = boot_ci(x, clip[dim])
            rows.append({"source": src, "descriptor": d, "human": dim, "rho": rho,
                         "ci_lo": lo, "ci_hi": hi, "p": p, "pct_of_ceiling": rho / ceil[dim]})
    C = pd.DataFrame(rows)
    C.to_csv(out / "correlations.csv", index=False)

    say("\nCorrelation with human ratings (Spearman rho [95% CI], * p<.05):")
    for dim in DIMS:
        say(f"  -- human {dim} (ceiling {ceil[dim]:.2f})")
        for d in DESC:
            parts = []
            for src in ["DSP", "AST", "MERT"]:
                r = C[(C.source == src) & (C.descriptor == d) & (C.human == dim)].iloc[0]
                parts.append(f"{src} {r.rho:+.2f} [{r.ci_lo:+.2f},{r.ci_hi:+.2f}]"
                             f"{'*' if r.p < .05 else ' '}")
            say(f"     {LABEL[d]:18s} " + "   ".join(parts))

    # --- main question: MERT vs AST (and each vs DSP), same descriptor
    say("\nDifferences between dependent correlations (human overall), same descriptor:")
    for d in DESC:
        h = clip["overall"]
        for a, b in [("MERT", "AST"), ("AST", "DSP"), ("MERT", "DSP")]:
            xa, xb = preds[(a, d)], preds[(b, d)]
            r1, r2 = spearmanr(h, xa)[0], spearmanr(h, xb)[0]
            r12 = spearmanr(xa, xb)[0]
            tw, pw = williams(r1, r2, r12, n)
            (lo, hi), pb = boot_diff(h, xa, xb)
            say(f"  {LABEL[d]:18s} {a}-{b}: diff {r1 - r2:+.3f}  "
                f"bootstrap 95% CI [{lo:+.3f},{hi:+.3f}] p={pb:.3f} | Williams t={tw:+.2f} p={pw:.3f}")

    # --- do the students capture anything beyond DSP flatness?
    # --- all descriptors combined (cross-validated linear regression)
    if len(DESC) > 1:
        from sklearn.linear_model import LinearRegression
        from sklearn.model_selection import KFold
        def cv_combo(X, y, reps=20):
            vals = []
            for r in range(reps):
                pred = np.empty(len(y))
                for tr, te in KFold(5, shuffle=True, random_state=r).split(X):
                    pred[te] = LinearRegression().fit(X[tr], y[tr]).predict(X[te])
                vals.append(spearmanr(pred, y)[0])
            return np.mean(vals), np.std(vals)
        say(f"\nAll {len(DESC)} descriptors combined (linear regression, 5-fold CV x 20; "
            "CV rho with human rating):")
        for dim in DIMS:
            parts = []
            for src in ["DSP", "AST", "MERT"]:
                X = np.column_stack([rankdata(preds[(src, d)]) for d in DESC])
                m, sd = cv_combo(X, clip[dim].values)
                parts.append(f"{src} {m:.2f} (sd {sd:.2f})")
            say(f"  human {dim:8s} " + "   ".join(parts))

    say("\nPartial correlation with human overall, controlling for DSP spectral flatness:")
    for (src, d), x in preds.items():
        if src == "DSP" and d == "spectral_flatness":
            continue
        say(f"  {src:4s} {LABEL[d]:18s} {partial_spearman(x, clip['overall'], clip['spectral_flatness']):+.2f}")

    # --- per genre (overall)
    say("\nPer-genre Spearman rho with human overall (flatness-based predictors):")
    for g, s in clip.groupby("genre"):
        vals = [f"{src} {spearmanr(preds[(src, 'spectral_flatness')].loc[s.index], s['overall'])[0]:+.2f}"
                for src in ["DSP", "AST", "MERT"]]
        say(f"  {g:12s} n={len(s):2d}  " + "  ".join(vals))

    (out / "results.txt").write_text("\n".join(lines) + "\n")

    # --- figure 1: correlations with human overall, grouped by descriptor
    fig, ax = plt.subplots(figsize=(9, 1.2 + 1.1 * len(DESC)))
    y0 = 0
    yt, yl = [], []
    for d in DESC:
        for k, src in enumerate(["DSP", "AST", "MERT"]):
            r = C[(C.source == src) & (C.descriptor == d) & (C.human == "overall")].iloc[0]
            y = y0 + k * 0.28
            ax.plot([r.ci_lo, r.ci_hi], [y, y], color=COL[src], lw=2, solid_capstyle="round")
            ax.scatter([r.rho], [y], s=60, color=COL[src], edgecolor=SURFACE, linewidth=2,
                       zorder=3, label=src if d == DESC[0] else None)
        yt.append(y0 + 0.28)
        yl.append(LABEL[d])
        y0 += 1.2
    ax.axvline(0, color=INK2, lw=0.8)
    ax.axvline(ceil["overall"], color=INK, lw=1, ls="--")
    ax.text(ceil["overall"], -0.35, f" noise ceiling {ceil['overall']:.2f}",
            color=INK, fontsize=9, va="center")
    ax.set_yticks(yt, yl)
    ax.set_ylim(y0 - 0.4, -0.6)
    ax.set_xlim(-0.6, 1)
    ax.set_xlabel("Spearman ρ with mean human overall-complexity rating (95% CI)")
    ax.set_title(f"How well each predictor matches perceived complexity  "
                 f"({n} clips, {R.participant.nunique()} listeners)", fontweight="bold")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.85))
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "fig_comparison.png", dpi=180)

    # --- figure 2: flatness predictions vs human overall
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, src in zip(axes, ["DSP", "AST", "MERT"]):
        x = preds[(src, "spectral_flatness")]
        ax.scatter(x, clip["overall"], s=22, color=COL[src], edgecolor=SURFACE, linewidth=0.8)
        rho = spearmanr(x, clip["overall"])[0]
        ax.set_title(f"{src} spectral flatness: ρ = {rho:+.2f}", fontweight="bold")
        ax.set_xlabel("raw value (log)" if src == "DSP" else "model prediction (z)")
        if src == "DSP":
            ax.set_xscale("log")
    axes[0].set_ylabel("Mean overall rating (1–7)")
    fig.tight_layout()
    fig.savefig(out / "fig_scatter.png", dpi=180)
    print(f"\nSaved results, tables and figures to {out}/")


if __name__ == "__main__":
    main()
