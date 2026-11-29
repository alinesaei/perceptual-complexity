"""Compare selected stimuli vs full val pool on all three descriptors."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

TARGETS = ["pulse_clarity", "event_density", "spectral_flatness"]

sel = pd.read_csv("data/survey/stimuli.csv")
pool = pd.read_csv("data/targets/dsp_targets.csv")

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, k in zip(axes, TARGETS):
    ax.hist(pool[k], bins=30, alpha=0.5, density=True, label="full pool")
    ax.hist(sel[k], bins=30, alpha=0.5, density=True, label="selected")
    ax.set_title(k)
    ax.legend()
plt.tight_layout()
plt.savefig("data/survey/coverage_check.png", dpi=150)
print("Saved data/survey/coverage_check.png\n")

# numeric check: does the selection span each descriptor's range?
for k in TARGETS:
    q = pool[k].quantile([0.05, 0.5, 0.95])
    below = (sel[k] <= q[0.05]).sum()
    above = (sel[k] >= q[0.95]).sum()
    print(f"{k:20s} pool 5–95%: [{q[0.05]:.3f}, {q[0.95]:.3f}] | "
          f"selected min–max: [{sel[k].min():.3f}, {sel[k].max():.3f}] | "
          f"stimuli in bottom 5% tail: {below}, top 5% tail: {above}")