#!/usr/bin/env python3
"""
build_repo.py: assemble the replication repository for
"Curate to Engage" (JMR, Revision 3) from the project's Dropbox folders.

Only the files behind the paper's tables and figures are copied, with the
code that produced them.

    python3 build_repo.py           copy new or changed files
    python3 build_repo.py --prune   also delete repo files that are no longer in the list

Rerun it whenever Dropbox has downloaded more online-only files.
Reports written next to the README:
    FILE_MANIFEST.csv        each repo file and the Dropbox file it came from
    MISSING_FILES.md         listed files that are still 0-byte placeholders
    EXCLUDED_LARGE_FILES.md  listed files over MAX_MB (not allowed on GitHub)
"""
import csv
import fnmatch
import os
import shutil
import sys
from pathlib import Path

MAX_MB = 50

HERE = Path(__file__).resolve().parent          # .../Codes/LSI/Github/tools
REPO = HERE.parent                              # .../Codes/LSI/Github
LSI = REPO.parent                               # .../Codes/LSI
PROJECT = LSI.parent.parent                     # .../ContentCuration_SocialNetworks

EST = LSI / "Estimation"
SIM = LSI / "Simulation"
ROB = LSI / "Robustness"
MAIN = EST / "LSI_gibbs_results" / "26091623_model77_V35_scaledY_all_800users_15kburn_RE"
CF = MAIN / "chain_1" / "Counterfactuals"
LEN = "261207_Length_Distribution-simple-raw-04_all_three_saved_RE"

# Files kept from a counterfactual result folder (Trimmed_ATE_99 = estimand reported in the paper)
ATE_FILES = ["Trimmed_ATE_99/trimmed_effect_summary*.csv",
             "Trimmed_ATE_99/baseline_comparison.csv",
             "Trimmed_ATE_99/trimmed_effect_ridge.png"]
ATE_WITH_DRAWS = ATE_FILES + ["Trimmed_ATE_99/trimmed_effect_draws.csv"]

M = []  # (source, destination, include-patterns or None for a single file)


def file(src, dst):
    M.append((Path(src), Path(dst), None))


def pick(src_dir, dst_dir, patterns):
    M.append((Path(src_dir), Path(dst_dir), patterns))


# ---------------------------------------------------------------- 00 environment
file(EST / "Project.toml", "00_environment/Project.toml")
file(EST / "Manifest.toml", "00_environment/Manifest.toml")

# ---------------------------------------------------------------- 01 simulation (WA: Simulation Study)
S = "01_simulation"
file(SIM / "sim_and_prepare_data_fixed_260925.jl", f"{S}/code/sim_and_prepare_data_fixed_260925.jl")
file(SIM / "76-LSI-centeredRE-ordered-julia-260925-retweet chars-fixed_4.jl",
     f"{S}/code/76-LSI-centeredRE-ordered-julia-260925-retweet chars-fixed_4.jl")
pick(SIM / "Recovery_scenarios", f"{S}/code/recovery_scenarios", ["*.jl", "*.sh"])
#   Table tab:simulation_recovery (baseline, seed 1234)
file(SIM / "LSI_gibbs_results/260925_sim_seed1234/chain_1_CI_coverage.xlsx",
     f"{S}/results/baseline_seed1234/CI_coverage.xlsx")
file(SIM / "LSI_gibbs_results/260925_sim_seed1234/chain_1/posterior_summary.xlsx",
     f"{S}/results/baseline_seed1234/posterior_summary.xlsx")
#   Table tab:recovery (seven settings)
pick(SIM / "LSI_gibbs_results/261214_recovery_fixed4", f"{S}/results/recovery_scenarios",
     ["recovery_summary.xlsx", "S*/CI_coverage.xlsx", "S*/recovery_estimates.csv",
      "S*/run_info.csv", "S*/scenario_settings.txt"])

# ---------------------------------------------------------------- 02 estimation
for f in ["76_V35_julia_20260909_AllData_15burn_RE.jl", "slurm_run_75_v35_RE.sh"]:
    file(EST / f, f"02_estimation/code/{f}")
file(MAIN / "chain_1/posterior_summary.xlsx", "02_estimation/results/posterior_summary.xlsx")
pick(MAIN / "chain_1/261209-strata_membership", "02_estimation/results/strata_membership",
     ["strata_membership_summary.csv", "strata_membership.png"])

# ---------------------------------------------------------------- 03 convergence (WA: Estimation)
pick(MAIN / "chain_1/Parameter_convergence_30k_40k", "03_convergence/parameters",
     ["overall.csv", "by_group.csv", "individual_estimates.csv", "parameter_convergence.xlsx"])
pick(MAIN / "chain_1/Outcome_convergence_39k_40k", "03_convergence/outcomes",
     ["unique_outcome_convergence.xlsx", "outcome_convergence.xlsx"])
file(MAIN / "chain_1/ATE_convergence_39k_40k/ATE_convergence_1start_burn39000.xlsx",
     "03_convergence/ATE/ATE_convergence_1start_burn39000.xlsx")

# ---------------------------------------------------------------- 04 model fit (WA: Model Fit, placebo test)
pick(MAIN / "chain_1/Y_coverage_iter_40000_last1000_progressive", "04_model_fit/predictive_coverage",
     ["predict_y_coverage_last1000_progressive.jl", "coverage_summary.csv", "coverage_settings.csv",
      "coverage_by_creator.csv", "prediction_accuracy.csv", "selected_draw_ids.csv"])
pick(EST / "Validity Check/Mina's codes", "04_model_fit/placebo_and_fit",
     ["1-PPC_Z_conditioned_residual_placebo_FULL_261102.jl",
      "1-results/prediction_accuracy.csv",
      "1-results/pred_scalerevert_261102/diagnostics/D_ranking.csv",
      "1-results/PM_model_fit_figures_261102/fit_summary.csv",
      "1-results/pred_scalerevert_261102/placebo_regressions.txt"])

# ---------------------------------------------------------------- 05 counterfactual LSI estimates
C = "05_counterfactuals"
for f in ["260918-length counterfactual-76_V35_julia_20260828_AllData.jl",
          "260918-length counterfactual-76_V35_low_high_freq.jl"]:
    file(EST / f, f"{C}/code/{f}")
#   Figure: posterior ATE by chain length; Table tab:chain_length_effects
pick(CF / LEN, f"{C}/01_chain_length_effects", ATE_WITH_DRAWS)
#   Table tab:heterogeneity (a): posting frequency
file(MAIN / "HIGH_LOW_FREQ_IDs.csv", f"{C}/02_heterogeneity_posting_frequency/HIGH_LOW_FREQ_IDs.csv")
pick(CF / (LEN + "_LowFreqPost"), f"{C}/02_heterogeneity_posting_frequency/low_frequency", ATE_WITH_DRAWS)
pick(CF / (LEN + "_HighFreqPost"), f"{C}/02_heterogeneity_posting_frequency/high_frequency", ATE_WITH_DRAWS)
pick(CF / "PM_priming_frequency_ATE99", f"{C}/02_heterogeneity_posting_frequency/priming_frequency_plot",
     ["priming_frequency_plot.pdf", "priming_frequency_plot_ATE99.py", "priming_frequency_values.csv"])
#   Table tab:heterogeneity (b): repost similarity at the 10th / 90th percentile
pick(CF / "261207_Retweet_Char", f"{C}/03_repost_similarity_10_90",
     ["*/Trimmed_ATE_99/trimmed_effect_summary*.csv", "Y_similarity_10_90_trimmed_likes.png"])
#   Section "Reposting Strategy": sequence-level total engagement
for f in ["counterfactual_sequences-distribution_prefix_6.xlsx",
          "counterfactual_sequences-distribution_prefix_7.xlsx",
          "counterfactual_sequences-distribution_prefix_810.xlsx",
          "counterfactual_sequences-distribution_prefix_15.xlsx"]:
    file(EST / "counterfactual_excels" / f, f"{C}/04_posting_strategy/{f}")
pick(LSI / "Posting Strategy Figures", f"{C}/04_posting_strategy/figures",
     ["Posting Strategy_v2_s1.pdf", "Posting Strategy_v2_s2.pdf", "Posting Strategy_v2_s3.pdf"])
#   Repost-ratio box plot (Reposting Strategy) and WA tab:repost_ratio_comparison
pick(CF / "251201_Length_Distribution_15_25", f"{C}/05_repost_ratio",
     ["tweet_counterfactuals_summary.xlsx", "Analysis.xlsx", "retweet_ratio_boxplot_5_95_likes.png"])
file(CF / "Follower Tier Analysis.xlsx", f"{C}/05_repost_ratio/Follower Tier Analysis.xlsx")

# ---------------------------------------------------------------- 06 robustness (Web Appendix)
R = "06_robustness"
Z = "chain_1/Counterfactuals/261209_Length_Distribution-zero_RE/"


def run(src, dst, code, cf=Z):
    """One robustness run: its code, posterior summary and reported ATE summary."""
    pick(ROB / src, f"{R}/{dst}",
         list(code) + ["chain_1/posterior_summary.xlsx"] + [cf + p for p in ATE_FILES])


#   WA tab:chain_length_effects_zspec
run("Zspec_zero_one", "alternative_Z/any_mentions",
    ["76_V35_julia_20260815_AllData.jl", "261209_LengthCounterfactual_zero_RE_binary.jl", "slurm_*.sh"])
run("Zspec_SepThresholdTreat2", "alternative_Z/treatment_specific_threshold",
    ["estimate.jl", "261209_LengthCounterfactual_zero_RE_2T.jl"])
run("Zspec_RunningMedian", "alternative_Z/running_median",
    ["estimate.jl", "261209_LengthCounterfactual_zero_RE_running.jl"])
#   WA tab:2nd_Markov
run("Order2Markov-250users", "second_order_markov",
    ["76_V35_julia_20260909_AllData_15burn_RE_order2_intercepts.jl",
     "260918-results-preparation-76_V35-order2-fixed-lag-treatment.jl"],
    cf="chain_1/Counterfactuals/Length_Distribution-simple-raw/")
#   WA tab:chain_length_effects_alt
run("COVID", "excluding_2020",
    ["76_V35_julia_20251201_COVID.jl", "261209_LengthCounterfactual_zero_RE_COVID.jl", "slurm_*.sh"])
#   WA tab:chain_length_effects_priors
run("Prior1-lambda5", "priors/treatment_prior_variance",
    ["76_V35_julia_20260828_AllData_prior1.jl", "261209_LengthCounterfactual_zero_RE_prior1.jl", "slurm_*.sh"])
run("Prior2", "priors/hierarchical_variance_scale",
    ["76_V35_julia_20260828_AllData_prior2.jl", "261209_LengthCounterfactual_zero_RE_prior2.jl",
     "prior_fixes.jl", "stratum3_mixing_fix.jl", "slurm_*.sh"])
#   WA tab:exposure_lsi
run("Control_for_portion_within_X_hours", "exposure_proxies/early_reply_share_3h",
    ["76_V35_julia_20260909_H1window_portionXhrs.jl", "261209_LengthCounterfactual_zero_RE_Xhrs.jl", "slurm_*.sh"])
run("Control_for_time_80P_of_replies2", "exposure_proxies/time_to_80pct_of_replies",
    ["76_V35_julia_20260911_H1window_reps.jl", "261209_LengthCounterfactual_zero_RE_reps.jl", "slurm_*.sh"],
    cf="chain_1/Counterfactuals/261209_Length_Distribution-zero_RE_11kburn/")
#   WA tab:chain_length_retweet / tab:chain_length_reply
pick(ROB / "Other", f"{R}/alternative_outcomes/retweets_and_replies",
     ["slurm_run_1217_35_retweet.sh", "slurm_run_1217_35_reply.sh",
      "LSI_gibbs_results/1217_model77_V35_scaledY_retweets_2M/chain_1/posterior_summary.xlsx",
      "LSI_gibbs_results/1217_model77_V35_scaledY_replies_2M/chain_1/posterior_summary.xlsx",
      "LSI_gibbs_results/1217_model77_V35_scaledY_replies_2M/chain_1/robustness_replies.xlsx",
      "LSI_gibbs_results/1217_model77_V35_scaledY_*_2M/chain_1/Counterfactuals/*/Trimmed_ATE_99/trimmed_effect_summary*.csv"])
file(ROB / "Replies/76_V35_julia_20251126_AllData_15burn.jl",
     f"{R}/alternative_outcomes/retweets_and_replies/76_V35_julia_20251126_AllData_15burn.jl")
run("Reply_sentiment", "alternative_outcomes/reply_sentiment",
    ["76_V35_julia_20251201_ReplySentiment.jl", "261209_LengthCounterfactual_zero_RE_ReplySentiment.jl"],
    cf="chain_2/Counterfactuals/261209_Length_Distribution-zero_RE/")
file(ROB / "Reply_sentiment/chain_2/posterior_summary.xlsx",
     f"{R}/alternative_outcomes/reply_sentiment/chain_2/posterior_summary.xlsx")

# ---------------------------------------------------------------- 07 descriptives
pick(LSI / "Mention_Distribution_Final_Sample", "07_descriptives/mention_distribution",
     ["mention analysis.jl", "mention_distribution_main_table.csv", "mention_distribution_summary.csv",
      "mention_distribution_table.tex"])


# ------------------------------------------------------------------ copy ------
def expand(src, patterns):
    if patterns is None:
        yield src, None
        return
    if not src.is_dir():
        return
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in {"draw_chunks", "Archive", "archive", ".ipynb_checkpoints"}]
        for f in files:
            p = Path(root) / f
            rel = p.relative_to(src).as_posix()
            if " copy" in f or f.startswith("~$"):
                continue
            if any(fnmatch.fnmatch(rel, pat) for pat in patterns):
                yield p, rel


KEEP_IN_REPO = {"README.md", ".gitignore", "FILE_MANIFEST.csv", "MISSING_FILES.md"}


def main(prune=False):
    copied, missing, large, not_found = [], [], [], []
    for src, dst, pats in M:
        found = False
        for path, rel in expand(src, pats):
            if not path.exists():
                continue
            found = True
            target = REPO / dst if rel is None else REPO / dst / rel
            size = path.stat().st_size
            if size == 0:
                missing.append((path, target))
                continue
            if size > MAX_MB * 1024 * 1024:
                large.append((path, target, size))
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if not (target.exists() and target.stat().st_size == size
                    and int(target.stat().st_mtime) >= int(path.stat().st_mtime)):
                shutil.copy2(path, target)
            copied.append((path, target, size))
        if not found:
            not_found.append((src, dst, pats))

    def rel(p):
        try:
            return str(Path(p).relative_to(PROJECT))
        except ValueError:
            return str(p)

    wanted = {t.resolve() for _, t, _ in copied}
    removed = 0
    if prune:
        for root, dirs, files in os.walk(REPO, topdown=False):
            r = Path(root)
            if r == HERE or HERE in r.parents or ".git" in r.parts:
                continue
            for f in files:
                p = r / f
                if r == REPO and f in KEEP_IN_REPO:
                    continue
                if p.resolve() not in wanted:
                    p.unlink()
                    removed += 1
            if r != REPO and not any(r.iterdir()):
                r.rmdir()

    with open(REPO / "FILE_MANIFEST.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["repo_path", "bytes", "source_path (relative to ContentCuration_SocialNetworks)"])
        for p, t, s in sorted(copied, key=lambda x: str(x[1])):
            w.writerow([t.relative_to(REPO).as_posix(), s, rel(p)])

    with open(REPO / "MISSING_FILES.md", "w") as fh:
        fh.write("# Files not yet copied\n\n"
                 "These files are in the repo's file list but are still 0-byte Dropbox placeholders "
                 "on this computer. Make them available offline in Dropbox, then rerun "
                 "`python3 tools/build_repo.py`.\n\n")
        fh.write("| Repo path | Source |\n|---|---|\n")
        for p, t in sorted(missing, key=lambda x: str(x[1])):
            fh.write(f"| `{t.relative_to(REPO).as_posix()}` | `{rel(p)}` |\n")
        if not_found:
            fh.write("\n## Entries with no matching file on this computer\n\n")
            for s, d, pats in not_found:
                fh.write(f"- `{rel(s)}` → `{d}`" + (f" (patterns: {', '.join(pats)})" if pats else "") + "\n")

    for p, t, s in large:
        print(f"skipped (> {MAX_MB} MB): {rel(p)}")

    total = sum(s for _, _, s in copied)
    print(f"copied {len(copied)} files ({total/1e6:,.1f} MB); missing {len(missing)}; "
          f"too large {len(large)}; entries not found {len(not_found)}; pruned {removed}")


if __name__ == "__main__":
    main(prune="--prune" in sys.argv)
