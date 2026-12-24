"""Build the evaluation chart and table from the published trial data."""
import csv
from statistics import mean
from walk import ROOT
import matplotlib.pyplot as plt

folder = ROOT / "results"
with (folder / "trials.csv").open() as f:
    trials = list(csv.DictReader(f))
fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True, layout="constrained")
with (folder / "summary.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["branch","steps","mean_seconds","mean_forward_m","mean_reward","full_episodes"])
    for branch, color in [("pilot","gray"), ("original","#1753a1"), ("tuned","#bc4607")]:
        rows = []
        group = [r for r in trials if r["branch"] == branch]
        for step in sorted({int(r["steps"]) for r in group}):
            sample = [r for r in group if int(r["steps"]) == step]
            assert sorted(int(r["seed"]) for r in sample) == list(range(100,120))
            means = [mean(float(r[k]) for r in sample) for k in ("duration_s","forward_m","reward")]
            writer.writerow([branch,step,*means,sum(float(r["duration_s"]) == 15 for r in sample)])
            rows.append([step/1000,*means])
        if branch == "pilot":
            continue
        cols = list(zip(*rows))
        for i, ax in enumerate(axes):
            ax.plot(cols[0],cols[i+1],".-",color=color,label=branch.title(),lw=2,ms=9)
for ax, label in zip(axes,["Upright (s)","Forward (m)","Return"]):
    ax.set_ylabel(label)
    ax.grid(alpha=.18)
    ax.spines[["top","right"]].set_visible(False)
    ax.set_xticks(range(0,1001,100))
axes[0].legend(ncol=2,frameon=False,loc="upper left")
axes[0].set_title("Humanoid-v5    /    Mean across 20 evaluation episodes",loc="left",weight="bold")
axes[-1].set_xlabel("Training steps (thousands)")
fig.savefig(folder / "evaluation.png",dpi=150)
