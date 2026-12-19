"""
priming_frequency_plot_ATE99.py

Low- vs. high-frequency posters, RE main model
(26091623_model77_V35_scaledY_all_800users_15kburn_RE), 1% trimmed ATE.

Reads Mina's summaries only (no recomputation):
  ../261207_Length_Distribution-simple-raw-04_all_three_saved_RE_LowFreqPost/Trimmed_ATE_99/
  ../261207_Length_Distribution-simple-raw-04_all_three_saved_RE_HighFreqPost/Trimmed_ATE_99/
    trimmed_effect_summary_low.csv / _high.csv -> mean_trimmed_effect, q025, q975, probability_positive
    (percent_change_of_posterior_means is in the same file)
k = sequence_id - 1 (repost chain length before the original post).

Writes (new files only, in this folder):
  priming_frequency_plot.png/.pdf          (posterior means, same style as before)
  priming_frequency_plot_ci.png/.pdf       (with 95% credible bands)
  priming_frequency_values.csv
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
RUN = "261207_Length_Distribution-simple-raw-04_all_three_saved_RE_{}FreqPost"


def load(group):
    d = os.path.join(BASE, RUN.format(group), "Trimmed_ATE_99")
    s = pd.read_csv(os.path.join(d, f"trimmed_effect_summary_{group.lower()}.csv"))
    s["k"] = s["sequence_id"] - 1
    s["group"] = group
    return s[["group", "k", "mean_trimmed_effect", "q025", "q975",
              "probability_positive", "mean_matched_baseline",
              "percent_change_of_posterior_means"]]


low, high = load("Low"), load("High")
vals = pd.concat([low, high])
out_csv = os.path.join(HERE, "priming_frequency_values.csv")
if not os.path.exists(out_csv):
    vals.to_csv(out_csv, index=False)
print(vals.round(3).to_string(index=False))


def plot(ci, stem):
    fig, ax = plt.subplots(figsize=(8, 5))
    for df, lab, sty, col in [(low, "Low-frequency posters", "s--", "#e15759"),
                              (high, "High-frequency posters", "o-", "#4e79a7")]:
        if ci:
            ax.fill_between(df["k"], df["q025"], df["q975"], color=col, alpha=0.12, linewidth=0)
        ax.plot(df["k"], df["mean_trimmed_effect"], sty, color=col, markersize=5,
                linewidth=1.2, label=lab)
    ax.axhline(0, color="black", linestyle=":", linewidth=0.8)
    ax.set_xlabel("Length of Previous Repost Chain")
    ax.set_ylabel("Additional Likes (per 1k Followers)")
    ax.set_xticks(low["k"])
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        p = os.path.join(HERE, f"{stem}.{ext}")
        if os.path.exists(p):
            print("Exists, not overwritten:", p); continue
        fig.savefig(p, dpi=300); print("Saved:", p)


plot(False, "priming_frequency_plot")
plot(True, "priming_frequency_plot_ci")
