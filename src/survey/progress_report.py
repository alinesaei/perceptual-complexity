import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# ---- question IDs in the Qualtrics export (adjust if you rename questions) ----
LOOP_QS = {"Q1": "rhythm", "Q2": "texture", "Q3": "overall"}
TIMING = "Q7_Page Submit"
DIMS = ["rhythm", "texture", "overall"]
DESCRIPTORS = ["pulse_clarity", "event_density", "spectral_flatness"]

# ---- styling: quiet axes, one accent hue, fixed categorical order for genres ----
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
ACCENT = "#2a78d6"
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
               "#008300", "#6250d6", "#e34948"]
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 12, "font.size": 10,
    "axes.axisbelow": True,
})


# --------------------------------------------------------------------------- data
def load(export_path, loop_path):
    raw = pd.read_csv(export_path, skiprows=[1, 2], dtype=str)
    raw = raw[raw.get("DistributionChannel", "anonymous") != "preview"]
    loop = pd.read_csv(loop_path)
    row_to_stim = {i + 1: s for i, s in enumerate(loop["stim_id"])}

    rows_in_export = sorted({int(m.group(1)) for c in raw.columns
                             if (m := re.match(r"^(\d+)_Q1$", c))})
    done = raw[raw["Finished"] == "1"].copy()

    recs = []
    for _, r in done.iterrows():
        for k in rows_in_export:
            vals = [r.get(f"{k}_{q}") for q in LOOP_QS]
            if all(pd.isna(v) for v in vals):
                continue
            recs.append({
                "participant": r["ResponseId"],
                "stim_id": row_to_stim[k],
                **{name: pd.to_numeric(r.get(f"{k}_{q}"), errors="coerce")
                   for q, name in LOOP_QS.items()},
                "seconds": pd.to_numeric(r.get(f"{k}_{TIMING}"), errors="coerce"),
            })
    ratings = pd.DataFrame(recs).dropna(subset=DIMS)
    return raw, done, ratings, loop


def split_half_reliability(ratings, dim, n_iter=300, seed=0):
    """Spearman-Brown corrected split-half reliability of the clip means."""
    rng = np.random.default_rng(seed)
    people = np.array(ratings["participant"].unique())
    vals = []
    for _ in range(n_iter):
        rng.shuffle(people)
        half = set(people[: len(people) // 2])
        a = ratings[ratings.participant.isin(half)].groupby("stim_id")[dim].mean()
        b = ratings[~ratings.participant.isin(half)].groupby("stim_id")[dim].mean()
        j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
        if len(j) > 5:
            r = np.corrcoef(j["a"], j["b"])[0, 1]
            vals.append(2 * r / (1 + r))
    return float(np.mean(vals)) if vals else float("nan")


def project_reliability(rel_now, k_now, k_new):
    """Spearman-Brown: reliability with k_new ratings per clip instead of k_now."""
    if not np.isfinite(rel_now) or rel_now <= 0:
        return float("nan")
    single = rel_now / (k_now - (k_now - 1) * rel_now)          # one rater
    return k_new * single / (1 + (k_new - 1) * single)


# ------------------------------------------------------------------------ figures
def fig_recruitment(raw):
    d = raw.copy()
    d["date"] = pd.to_datetime(d["StartDate"]).dt.date
    fin = d[d["Finished"] == "1"].groupby("date").size().cumsum()
    started = d.groupby("date").size().cumsum()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(started.index, started.values, color="#9c9b96", lw=2, marker="o", ms=5,
            label="started")
    ax.plot(fin.index, fin.values, color=ACCENT, lw=2, marker="o", ms=6, label="completed")
    ax.axhline(70, color=INK2, lw=1, ls="--")
    ax.text(fin.index[-1], 71.5, "target ≈ 70", color=INK2, fontsize=9, ha="right")
    ax.annotate(f"{fin.values[-1]} completed", (fin.index[-1], fin.values[-1]),
                xytext=(8, -4), textcoords="offset points", color=INK, fontsize=10)
    ax.set_title("Recruitment over time")
    ax.set_ylabel("Participants (cumulative)")
    ax.legend(frameon=False, loc="lower right")
    ax.set_ylim(0, 78)
    fig.autofmt_xdate()
    return fig


def fig_coverage(ratings, loop):
    c = ratings["stim_id"].value_counts().reindex(loop["stim_id"], fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(c.min() - 0.5, c.max() + 1.5)
    ax.hist(c, bins=bins, color=ACCENT, edgecolor=SURFACE, linewidth=2)
    ax.axvline(c.mean(), color=INK, lw=1.2, ls="--")
    ax.text(c.mean(), ax.get_ylim()[1] * 0.95, f"  mean {c.mean():.1f}", color=INK,
            va="top", fontsize=9)
    ax.set_title(f"Ratings per clip  (min {c.min()}, max {c.max()}, "
                 f"{(c < 5).sum()} clips with fewer than 5)")
    ax.set_xlabel("Number of ratings a clip has received")
    ax.set_ylabel("Number of clips")
    return fig, c


def fig_distributions(ratings):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, d in zip(axes, DIMS):
        counts = ratings[d].value_counts().reindex(range(1, 8), fill_value=0)
        ax.bar(counts.index, counts.values, color=ACCENT, width=0.8,
               edgecolor=SURFACE, linewidth=2)
        ax.set_title(f"{d.capitalize()}  (mean {ratings[d].mean():.2f})")
        ax.set_xticks(range(1, 8))
        ax.set_xlabel("Rating (1 = very simple, 7 = very complex)")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Number of ratings")
    fig.suptitle("How the rating scale is used", fontweight="bold")
    fig.tight_layout()
    return fig


def fig_dim_correlations(ratings):
    clip = ratings.groupby("stim_id")[DIMS].mean()
    m_rating = ratings[DIMS].corr(method="spearman")
    m_clip = clip.corr(method="spearman")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, m, title in [(axes[0], m_rating, "Individual ratings"),
                         (axes[1], m_clip, "Clip averages")]:
        im = ax.imshow(m.values, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(3), DIMS)
        ax.set_yticks(range(3), DIMS)
        ax.grid(False)
        for i in range(3):
            for j in range(3):
                v = m.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v > 0.6 else INK, fontsize=11)
        ax.set_title(title)
    axes[1].set_yticklabels([])
    fig.colorbar(im, ax=axes, shrink=0.8, label="Spearman ρ")
    fig.suptitle("Do listeners separate rhythm, texture and overall complexity?",
                 fontweight="bold")
    return fig, m_rating, m_clip


def fig_clip_means(ratings, stim):
    g = ratings.groupby("stim_id")["overall"]
    clip = pd.DataFrame({"mean": g.mean(), "sem": g.sem(), "n": g.size()}).sort_values("mean")
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(clip))
    colors = [ACCENT] * len(clip)
    legend = []
    if stim is not None and "genre" in stim:
        genres = sorted(stim["genre"].dropna().unique())
        cmap = {g_: CATEGORICAL[i % len(CATEGORICAL)] for i, g_ in enumerate(genres)}
        gmap = stim.set_index("stim_id")["genre"]
        colors = [cmap.get(gmap.get(s), "#9c9b96") for s in clip.index]
        legend = [plt.Line2D([], [], marker="o", ls="", color=c, label=g_, ms=7)
                  for g_, c in cmap.items()]
    ax.errorbar(x, clip["mean"], yerr=1.96 * clip["sem"].fillna(0), fmt="none",
                ecolor=GRID, elinewidth=1.5, zorder=1)
    ax.scatter(x, clip["mean"], c=colors, s=40, zorder=2, edgecolor=SURFACE, linewidth=1)
    for idx in [0, len(clip) - 1]:
        ax.annotate(clip.index[idx], (x[idx], clip["mean"].iloc[idx]),
                    xytext=(6, 0), textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xticks([])
    ax.set_xlabel("Clips, sorted from simplest to most complex")
    ax.set_ylabel("Mean overall rating (95% CI)")
    ax.set_ylim(1, 7)
    ax.set_title("Listeners rate some clips clearly simpler or more complex than others")
    if legend:
        ax.legend(handles=legend, frameon=False, loc="upper left", ncol=len(legend))
    return fig


def fig_reliability(ratings, cover):
    k_now = cover.mean()
    rel = {d: split_half_reliability(ratings, d) for d in DIMS}
    ks = np.arange(2, 31)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    shades = {"rhythm": CATEGORICAL[0], "texture": CATEGORICAL[1], "overall": CATEGORICAL[2]}
    for d in DIMS:
        proj = [project_reliability(rel[d], k_now, k) for k in ks]
        ax.plot(ks, proj, color=shades[d], lw=2, label=d)
        ax.scatter([k_now], [rel[d]], color=shades[d], s=60, zorder=3,
                   edgecolor=SURFACE, linewidth=2)
    ax.axvline(k_now, color=INK2, lw=1, ls=":")
    ax.text(k_now, 0.05, f"  now: {k_now:.1f} ratings/clip", color=INK2, fontsize=9)
    ax.axvline(70 * 27 / len(cover), color=INK2, lw=1, ls="--")
    ax.text(70 * 27 / len(cover), 0.05, "  at 70 participants", color=INK2, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Ratings per clip")
    ax.set_ylabel("Reliability of clip means")
    ax.set_title("Reliability now (dots) and projected with more participants (lines)")
    ax.legend(frameon=False, loc="lower right")
    return fig, rel


def fig_descriptors(ratings, stim):
    clip = ratings.groupby("stim_id")[DIMS].mean()
    j = clip.join(stim.set_index("stim_id")[DESCRIPTORS], how="inner").dropna()
    fig, axes = plt.subplots(3, 3, figsize=(11, 9.5))
    res = {}
    for i, dsc in enumerate(DESCRIPTORS):
        for jdx, d in enumerate(DIMS):
            ax = axes[i, jdx]
            rho, p = spearmanr(j[dsc], j[d])
            res[(dsc, d)] = (rho, p)
            ax.scatter(j[dsc], j[d], s=18, color=ACCENT, alpha=0.8, edgecolor=SURFACE,
                       linewidth=0.5)
            ax.set_title(f"ρ = {rho:+.2f}  (p = {p:.3f})", fontsize=10,
                         fontweight="bold" if p < 0.05 else "normal")
            if jdx == 0:
                ax.set_ylabel(f"{dsc.replace('_', ' ')}\n\nmean rating", fontsize=9)
            if i == 2:
                ax.set_xlabel(f"{dsc.replace('_', ' ')}", fontsize=9)
            if i == 0:
                ax.text(0.5, 1.22, d.capitalize(), transform=ax.transAxes,
                        ha="center", fontweight="bold", fontsize=11)
            if dsc == "spectral_flatness":
                ax.set_xscale("log")
    fig.suptitle(f"DSP descriptors vs. mean human ratings  (n = {len(j)} clips; "
                 "bold = p < .05)", fontweight="bold", y=1.0)
    fig.tight_layout()
    return fig, res


def fig_genre(ratings, stim):
    clip = ratings.groupby("stim_id")["overall"].mean().rename("overall")
    j = stim.set_index("stim_id")[["genre"]].join(clip, how="inner").dropna()
    order = j.groupby("genre")["overall"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(8, 4.2))
    data = [j[j.genre == g]["overall"] for g in order]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5,
                    medianprops=dict(color=INK, lw=1.5))
    for patch in bp["boxes"]:
        patch.set(facecolor="#cde2fa", edgecolor=ACCENT)
    for i, g in enumerate(order, start=1):
        y = j[j.genre == g]["overall"]
        ax.scatter(np.random.default_rng(i).normal(i, 0.05, len(y)), y, s=14,
                   color=ACCENT, zorder=3, alpha=0.8)
    ax.set_xticks(range(1, len(order) + 1), [f"{g}\n(n={sum(j.genre == g)})" for g in order])
    ax.set_ylabel("Mean overall rating per clip")
    ax.set_ylim(1, 7)
    ax.set_title("Perceived overall complexity by genre")
    ax.grid(axis="x", visible=False)
    return fig


def fig_quality(ratings):
    same = ((ratings.rhythm == ratings.texture) & (ratings.texture == ratings.overall))
    share = same.groupby(ratings.participant).mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    cols = ["#e34948" if v > 0.8 else ACCENT for v in share.values]
    ax.bar(range(len(share)), share.values, color=cols, edgecolor=SURFACE, linewidth=2)
    ax.axhline(0.8, color=INK2, lw=1, ls="--")
    ax.text(0, 0.82, "80%", color=INK2, fontsize=9)
    ax.set_xticks([])
    ax.set_xlabel("Participants (sorted)")
    ax.set_ylabel("Share of trials with identical\nrhythm, texture & overall rating")
    ax.set_ylim(0, 1)
    ax.set_title(f"Data quality: {int((share > 0.8).sum())} of {len(share)} participants "
                 "gave identical answers on >80% of trials")
    ax.grid(axis="x", visible=False)
    return fig, share


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="data/survey/qualtrics_export.csv")
    ap.add_argument("--loop", default="data/survey/loop_merge.csv")
    ap.add_argument("--stimuli", default="data/survey/stimuli.csv")
    ap.add_argument("--out_dir", default="data/survey/report")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw, done, ratings, loop = load(args.export, args.loop)
    stim = None
    if Path(args.stimuli).exists():
        stim = pd.read_csv(args.stimuli)
        if "stim_id" not in stim:
            print("NOTE: stimuli.csv has no stim_id column - skipping genre/descriptor figures")
            stim = None

    figs, lines = [], []
    lines.append(f"Started: {len(raw)} | completed: {len(done)} | "
                 f"completion rate: {len(done) / max(len(raw), 1):.0%}")
    lines.append(f"Ratings: {len(ratings)} from {ratings.participant.nunique()} participants")
    dur = pd.to_numeric(done["Duration (in seconds)"]) / 60
    lines.append(f"Median duration: {dur.median():.1f} min")

    figs.append(("recruitment", fig_recruitment(raw)))
    f, cover = fig_coverage(ratings, loop)
    figs.append(("coverage", f))
    lines.append(f"Ratings per clip: min {cover.min()}, mean {cover.mean():.1f}, "
                 f"max {cover.max()} | clips with <5: {(cover < 5).sum()}")
    figs.append(("distributions", fig_distributions(ratings)))
    f, m_rating, m_clip = fig_dim_correlations(ratings)
    figs.append(("dimension_correlations", f))
    lines.append("Rhythm-texture correlation: individual ratings "
                 f"{m_rating.loc['rhythm', 'texture']:.2f}, clip means "
                 f"{m_clip.loc['rhythm', 'texture']:.2f}")
    figs.append(("clip_means", fig_clip_means(ratings, stim)))
    f, rel = fig_reliability(ratings, cover)
    figs.append(("reliability", f))
    lines.append("Split-half reliability of clip means: " +
                 ", ".join(f"{d} {v:.2f}" for d, v in rel.items()))
    f, share = fig_quality(ratings)
    figs.append(("quality", f))
    lines.append(f"Participants with identical answers on >80% of trials: "
                 f"{int((share > 0.8).sum())}")

    if stim is not None and all(c in stim for c in DESCRIPTORS):
        f, res = fig_descriptors(ratings, stim)
        figs.append(("descriptors_vs_ratings", f))
        lines.append("Descriptor vs mean rating (Spearman ρ, p):")
        for (dsc, d), (rho, p) in res.items():
            lines.append(f"   {dsc:18s} vs {d:8s} rho={rho:+.2f}  p={p:.3f}")
    else:
        lines.append("(DSP descriptor figure skipped: stimuli.csv with "
                     + ", ".join(DESCRIPTORS) + " not found)")
    if stim is not None and "genre" in stim:
        figs.append(("genre", fig_genre(ratings, stim)))

    clip = ratings.groupby("stim_id")[DIMS].agg(["mean", "count"])
    clip.columns = [f"{a}_{b}" for a, b in clip.columns]
    if stim is not None:
        clip = clip.join(stim.set_index("stim_id"), how="left")
    clip.to_csv(out / "clip_means.csv")

    with PdfPages(out / "progress_report.pdf") as pdf:
        # page 1: key numbers
        fig = plt.figure(figsize=(11, 6))
        fig.text(0.05, 0.92, "Listening survey - progress report", fontsize=18,
                 fontweight="bold")
        fig.text(0.05, 0.86, pd.Timestamp.today().strftime("%d %B %Y"), color=INK2)
        fig.text(0.05, 0.78, "\n".join(lines), va="top", family="monospace", fontsize=10)
        pdf.savefig(fig)
        plt.close(fig)
        for name, fig in figs:
            fig.savefig(out / f"fig_{name}.png", dpi=160, bbox_inches="tight")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nReport -> {out / 'progress_report.pdf'}  (+ fig_*.png, summary.txt, clip_means.csv)")


if __name__ == "__main__":
    main()