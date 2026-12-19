# Curate to Engage: replication materials for the LSI model

Code and results behind the LSI-model tables and figures in *Curate to Engage: The Role of
Social Networks in Content Curation* (JMR, Revision 3). For each result the repo keeps the
code that produced it, the posterior summary, and the reported ATE summary (trimmed at 99%,
from 1,000 posterior draws). Raw MCMC draws, checkpoints and the Twitter/X panel data are not
included: they run to tens of GB, and platform terms bar redistributing the data.

| Folder | Contents | Paper |
|---|---|---|
| `00_environment/` | Julia `Project.toml` / `Manifest.toml` (Julia 1.12.1) | |
| `01_simulation/code/` | Data-generating process, sampler for simulated data, recovery-scenario runner (`LSI_core.jl`, `run_recovery_scenarios.jl`) | WA *Simulation Study* |
| `01_simulation/results/baseline_seed1234/` | CI coverage and posterior summary, 200 users | WA `tab:simulation_recovery` |
| `01_simulation/results/recovery_scenarios/` | `recovery_summary.xlsx`; per setting S1–S7: coverage, estimates, run info, settings | WA `tab:recovery` |
| `02_estimation/` | Main sampler `76_V35_julia_20260909_AllData_15burn_RE.jl` (40,000 iterations), SLURM script, posterior summary, stratum membership | Model; WA *Gibbs Sampler*, `tab:beta_strata`, `tab:state_probs` |
| `03_convergence/` | R-hat, ESS and MCSE for draws 30k–40k (overall, by group, per parameter); outcome and ATE convergence | WA *Estimation* |
| `04_model_fit/` | Posterior predictive coverage over the last 1,000 draws (code and summaries); placebo and model-fit results | WA *Model Fit* `tab:model_fit_wa`; *Placebo Test* `tab:LSI_SI_test` |
| `05_counterfactuals/code/` | Counterfactual simulator: full sample, and low/high posting frequency | |
| `05_counterfactuals/01_chain_length_effects/` | ATE of a *k*-repost chain vs. an original post, k = 1–15, with draws | Posterior ATE figure; `tab:chain_length_effects` |
| `05_counterfactuals/02_heterogeneity_posting_frequency/` | Low- and high-frequency ATEs with draws, creator classification, priming-frequency plot | `tab:heterogeneity` (a) |
| `05_counterfactuals/03_repost_similarity_10_90/` | ATEs with repost similarity at the 10th and 90th percentiles | `tab:heterogeneity` (b) |
| `05_counterfactuals/04_posting_strategy/` | Total engagement for every posting sequence by repost ratio; scenario figures | *Reposting Strategy*, heat map; WA `tab:repost_ratio_comparison` |
| `05_counterfactuals/05_repost_ratio/` | Repost-ratio counterfactual summary and box plot | Repost-ratio box plot |
| `06_robustness/alternative_Z/` | Any-mentions, treatment-specific threshold, running median | WA `tab:chain_length_effects_zspec` |
| `06_robustness/second_order_markov/` | Second-order transitions, 250 creators | WA `tab:2nd_Markov` |
| `06_robustness/excluding_2020/` | Sample without 2020 | WA `tab:chain_length_effects_alt` |
| `06_robustness/priors/` | Treatment prior variance; hierarchical scale on outcome variances | WA `tab:chain_length_effects_priors` |
| `06_robustness/exposure_proxies/` | Early reply share (3 h); time to 80% of replies (Jan–Jun 2019 window) | WA `tab:exposure_lsi` |
| `06_robustness/alternative_outcomes/` | Retweets, replies, reply sentiment | WA `tab:chain_length_retweet`, `tab:chain_length_reply` |
| `07_descriptives/mention_distribution/` | Mention distribution of the final sample | WA `tab:mentions_distribution` |

Each robustness folder mirrors its source run: estimation script, counterfactual script,
`chain_*/posterior_summary.xlsx`, and `chain_*/Counterfactuals/<run>/Trimmed_ATE_99/`.

The OLS, DML, follower-growth, nonparametric (OLS) and early-reply-share regressions were
run outside `Codes/LSI` (in `JMR Revisions/Models`), so they are not included here.

## Files

- `FILE_MANIFEST.csv`: each repo file and the Dropbox file it was copied from.
- `MISSING_FILES.md`: listed files that are still Dropbox online-only placeholders.
- `tools/build_repo.py`: rebuilds the repo. The list of files is defined in this script.

```bash
cd Codes/LSI/Github
python3 tools/build_repo.py           # copy new or changed files
python3 tools/build_repo.py --prune   # also remove files no longer on the list
```

## Running the code

The samplers are Julia scripts written for a SLURM cluster (8 threads, 160 GB RAM for the
main run). Set `ROOT` / `dir_path` at the top of each script to your data location, then:

```bash
julia --project=00_environment 02_estimation/code/76_V35_julia_20260909_AllData_15burn_RE.jl
```
