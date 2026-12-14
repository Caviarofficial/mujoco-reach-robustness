"""Plot counts and prespecified matched-bootstrap results for the README."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {"clean": "Clean", "observation_noise": "Observation noise", "action_delay": "Action delay"}
COLORS = {"clean": "#1a4267", "observation_noise": "#994015", "action_delay": "#067458"}
LINESTYLES = {"clean": "-", "observation_noise": "--", "action_delay": ":"}


def make_figure(summary, output):
    names = [name for name in LABELS if name in summary["conditions"]]
    title = f"FetchReach-v4 · {summary['preset'].capitalize()} evaluation"
    with plt.rc_context({"font.size": 10, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False}):
        fig, (rates, paired, reach) = plt.subplots(1, 3, figsize=(11.6, 3.7), layout="constrained")
        fig.suptitle(title, fontsize=16, fontweight="bold")
        for index, name in enumerate(names):
            row = summary["conditions"][name]
            if row["success_rate"] is not None:
                rate = 100 * row["success_rate"]
                rates.barh(index, rate, height=.5, color=COLORS[name], alpha=.9)
                rates.text(3, index, f"{row['success']}/{row['valid']} valid · {row['planned']} planned",
                           va="center", color="white" if rate >= 80 else "#1a2233",
                           bbox=dict(facecolor=COLORS[name] if rate >= 80 else "white", edgecolor="none", pad=2))
                reach.step(range(51), [100 * value for value in row["first_hit_cdf"]], where="post",
                           color=COLORS[name], linestyle=LINESTYLES[name], linewidth=2.1, label=f"{LABELS[name]} (n={row['valid']})")
            else:
                rates.text(3, index, f"N/A · {row['planned']} planned", va="center")
        rates.set(xlim=(0, 100), yticks=range(len(names)), yticklabels=[LABELS[n] for n in names],
                  title="Success at step 50", xlabel="Valid episodes (%)")
        rates.invert_yaxis()

        shown = [name for name in names if name in summary["comparisons"]]
        paired.axvline(0, color="#597082", linestyle="--", linewidth=1)
        span = max(5, *(abs(x) * 1.35 for name in shown
                        for x in summary["comparisons"][name]["percentile_ci95_pp"] or [0])) if shown else 5
        for index, name in enumerate(shown):
            row = summary["comparisons"][name]
            estimate = row["right_minus_clean_pp"]
            if estimate is None:
                paired.text(0, index, "N/A", ha="center")
                continue
            low, high = row["percentile_ci95_pp"]
            paired.hlines(index, low, high, color=COLORS[name], linewidth=2)
            paired.plot(estimate, index, "o", color=COLORS[name])
            paired.annotate(f"n={row['paired_n']}", (estimate, index), xytext=(5, 8), textcoords="offset points")
        paired.set(xlim=(-span, span), ylim=(len(shown)-.4, -.6), yticks=range(len(shown)),
                   yticklabels=[LABELS[n] for n in shown], title="Paired change vs. clean", xlabel="Percentage points · 95% bootstrap")
        reach.set(xlim=(0, 50), ylim=(0, 103), xlabel="Controller step", ylabel="Valid episodes (%)",
                  title="Reached at least once")
        if reach.lines:
            reach.legend(loc="lower right", fontsize=8, frameon=False)
        for axis in (rates, paired, reach):
            axis.grid(axis="x" if axis != reach else "y", color="#ced8df", alpha=.5, linewidth=.7)
            axis.set_axisbelow(True)
        fig.savefig(output, dpi=170, facecolor="white", metadata={"Title": title, "Description": "See summary.json for values, exclusions, and uncertainty."})
        plt.close(fig)
