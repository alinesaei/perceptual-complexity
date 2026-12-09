import argparse
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, export_text

from src.analysis.compare_models import load_ratings, split_half

DIMS = ["overall", "rhythm", "texture"]
DESC = ["pulse_clarity", "event_density", "spectral_flatness",
        "syncopation", "ioi_entropy", "spectral_contrast", "mfcc_variance",
        "tempo", "spectral_centroid", "spectral_bandwidth", "chroma_entropy", "spectral_change"]
MAX_SUBSET = 4          # exhaustive search over all subsets up to this size
N_REPEATS, N_SPLITS = 20, 5

INK2, GRID, SURFACE, ACCENT = "#52514e", "#e4e3df", "#ffffff", "#2a78d6"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "font.size": 10})


def bh(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p, dtype=float)
    m = len(p)
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        prev = min(prev, p[i] * m / rank)
        adj[i] = prev
    return adj


def cv_rho(make_model, X, y, n_repeats=N_REPEATS, seed=0):
    """Mean Spearman rho between held-out predictions and y over repeated k-fold CV."""
    rhos = []
    for r in range(n_repeats):
        pred = np.empty(len(y))
        for tr, te in KFold(N_SPLITS, shuffle=True, random_state=seed + r).split(X):
            m = make_model().fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        rhos.append(spearmanr(pred, y)[0])
    return float(np.mean(rhos)), float(np.std(rhos))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="data/survey/qualtrics_export.csv")
    ap.add_argument("--loop", default="data/survey/loop_merge.csv")
    ap.add_argument("--stimuli", default="data/survey/stimuli.csv")
    ap.add_argument("--extra", default="data/targets/extra_targets.csv")
    ap.add_argument("--out_dir", default="data/survey/selection")
    ap.add_argument("--zscore", action="store_true",
                    help="z-score each listener's ratings before averaging per clip")
    ap.add_argument("--descriptors", nargs="+", default=None,
                    help="subset of descriptors to use (default: all available)")
    args = ap.parse_args()
    global DESC
    if args.descriptors:
        DESC = args.descriptors
    if args.zscore:
        args.out_dir = args.out_dir.rstrip("/") + "_zscore"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    say = lambda s="": (print(s), lines.append(s))

    _, R, _ = load_ratings(args.export, args.loop)
    rel_raw = {d: split_half(R, d, n=200) for d in DIMS}
    if args.zscore:
        for d in DIMS:
            g = R.groupby("participant")[d]
            sd = g.transform("std").replace(0, np.nan)
            R[d] = ((R[d] - g.transform("mean")) / sd).fillna(0)   # constant raters -> 0
        rel_z = {d: split_half(R, d, n=200) for d in DIMS}
    st = pd.read_csv(args.stimuli)
    ex = pd.read_csv(args.extra)
    st = st.merge(ex, on="file", how="left")
    DESC[:] = [d for d in DESC if d in st.columns]
    clip = R.groupby("stim_id")[DIMS].mean().join(st.set_index("stim_id")[DESC + ["genre"]])
    # skewed, strictly positive descriptors -> log scale for the linear models
    feats = clip[DESC].copy()
    for c in ["spectral_flatness", "mfcc_variance"]:
        if c in feats:
            feats[c] = np.log10(feats[c] + 1e-6)
    missing = feats.isna().sum()
    if missing.any():
        say("Missing descriptor values filled with the median: " +
            ", ".join(f"{k} ({v})" for k, v in missing[missing > 0].items()))
        feats = feats.fillna(feats.median())
    say(f"Clips: {len(clip)} | listeners: {R.participant.nunique()} | descriptors: {len(DESC)}"
        f" | ratings: {'z-scored per listener' if args.zscore else 'raw 1-7'}")
    say("Reliability of clip means (raw): " + ", ".join(f"{d} {rel_raw[d]:.2f}" for d in DIMS))
    if args.zscore:
        say("Reliability of clip means (z-scored): " + ", ".join(f"{d} {rel_z[d]:.2f}" for d in DIMS))

    # ---- 1. univariate
    rows = []
    for dim in DIMS:
        for d in DESC:
            rho, p = spearmanr(clip[d], clip[dim], nan_policy="omit")
            rows.append({"human": dim, "descriptor": d, "rho": rho, "p": p})
    U = pd.DataFrame(rows)
    U["p_fdr"] = np.concatenate([bh(U[U.human == dim]["p"].values) for dim in DIMS])
    U.to_csv(out / "univariate.csv", index=False)
    say("\n1. UNIVARIATE Spearman rho (BH-corrected p; * p_fdr < .05)")
    piv = U.pivot(index="descriptor", columns="human", values="rho").loc[DESC, DIMS]
    sig = U.pivot(index="descriptor", columns="human", values="p_fdr").loc[DESC, DIMS]
    for d in DESC:
        say(f"   {d:18s} " + "  ".join(f"{dim} {piv.loc[d, dim]:+.2f}{'*' if sig.loc[d, dim] < .05 else ' '}"
                                         for dim in DIMS))

    # ---- 2. redundancy
    say("\n2. REDUNDANCY between descriptors (|rho| > 0.7 flagged)")
    cm = feats.corr(method="spearman")
    flagged = [(a, b, cm.loc[a, b]) for a, b in itertools.combinations(DESC, 2) if abs(cm.loc[a, b]) > 0.7]
    say("   " + ("; ".join(f"{a}-{b} {r:+.2f}" for a, b, r in flagged) if flagged else "none"))
    strongest = sorted(((abs(cm.loc[a, b]), a, b) for a, b in itertools.combinations(DESC, 2)), reverse=True)[:3]
    say("   strongest pairs: " + "; ".join(f"{a}-{b} {cm.loc[a, b]:+.2f}" for _, a, b in strongest))

    X = feats[DESC].values
    lasso_freq = {}
    for dim in DIMS:
        y = clip[dim].values
        say(f"\n===== Human {dim.upper()} =====")

        # ---- 3. LASSO
        rho_cv, sd_cv = cv_rho(lambda: make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0)), X, y)
        freq = np.zeros(len(DESC))
        n_fits = 0
        for tr, _ in RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=1).split(X):
            m = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0)).fit(X[tr], y[tr])
            freq += m[-1].coef_ != 0
            n_fits += 1
        freq /= n_fits
        full = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0)).fit(X, y)
        lasso_freq[dim] = freq
        say(f"3. LASSO: CV rho {rho_cv:.2f} (sd {sd_cv:.2f})")
        say("   selection frequency across folds | standardized coefficient (full data):")
        for d, f, c in sorted(zip(DESC, freq, full[-1].coef_), key=lambda t: -t[1]):
            say(f"     {d:18s} {f:5.0%}   {c:+.3f}")

        # ---- 4. all subsets
        res = []
        for k in range(1, min(MAX_SUBSET, len(DESC)) + 1):
            for combo in itertools.combinations(range(len(DESC)), k):
                r, s = cv_rho(lambda: LinearRegression(), X[:, combo], y, n_repeats=5)
                res.append({"descriptors": " + ".join(DESC[i] for i in combo), "k": k, "cv_rho": r, "sd": s})
        S = pd.DataFrame(res).sort_values("cv_rho", ascending=False)
        S.to_csv(out / f"subsets_{dim}.csv", index=False)
        best_single = S[S.k == 1].iloc[0]
        say(f"4. ALL {len(S)} SUBSETS of up to {MAX_SUBSET} descriptors (linear regression, CV rho). Top 5:")
        for _, r in S.head(5).iterrows():
            say(f"     {r.cv_rho:.2f}  [{int(r.k)}]  {r.descriptors}")
        say(f"   best single descriptor: {best_single.descriptors} ({best_single.cv_rho:.2f}); "
            f"best per size: " + ", ".join(f"k={k}: {S[S.k == k].cv_rho.max():.2f}" for k in sorted(S.k.unique())))

        # ---- 5. decision tree
        rho_t, sd_t = cv_rho(lambda: DecisionTreeRegressor(max_depth=2, min_samples_leaf=8, random_state=0), X, y)
        tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=8, random_state=0).fit(X, y)
        say(f"5. DECISION TREE (depth 2): CV rho {rho_t:.2f} (sd {sd_t:.2f}); fitted tree:")
        for ln in export_text(tree, feature_names=DESC, decimals=3).splitlines():
            say("     " + ln)

    (out / "results.txt").write_text("\n".join(lines) + "\n")

    # ---- figures
    fig, ax = plt.subplots(figsize=(12, 4.2))
    w = 0.26
    cols = {"overall": ACCENT, "rhythm": "#eb6834", "texture": "#1baf7a"}
    for i, dim in enumerate(DIMS):
        ax.bar(np.arange(len(DESC)) + (i - 1) * w, piv[dim].values, width=w, color=cols[dim],
               label=dim, edgecolor=SURFACE, linewidth=1.5)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(DESC)), [d.replace("_", "\n") for d in DESC], fontsize=8)
    ax.set_ylabel("Spearman ρ with mean human rating")
    ax.set_title("Each descriptor alone vs. perceived complexity", fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "fig_univariate.png", dpi=180)

    fig, ax = plt.subplots(figsize=(12, 4))
    for i, dim in enumerate(DIMS):
        ax.bar(np.arange(len(DESC)) + (i - 1) * w, lasso_freq[dim] * 100, width=w, color=cols[dim],
               label=dim, edgecolor=SURFACE, linewidth=1.5)
    ax.set_xticks(range(len(DESC)), [d.replace("_", "\n") for d in DESC], fontsize=8)
    ax.set_ylabel("% of CV folds where LASSO keeps it")
    ax.set_ylim(0, 105)
    ax.set_title("Which descriptors LASSO selects (5-fold CV × 20 repeats)", fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "fig_lasso.png", dpi=180)
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()