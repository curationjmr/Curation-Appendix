# =============================================================================
#  run_recovery_scenarios.jl
#
#  Parameter-recovery study for the LSI model: simulates data under several sets of
#  true parameters, estimates each with the Gibbs sampler, and summarizes recovery
#  (90% / 95% coverage, bias, RMSE, interval width, stratum accuracy) across scenarios.
#
#  Sampler: LSI_core.jl, built from 76-...-260925-retweet chars-fixed_4.jl.
#
#  Usage (from this folder):
#    julia -t 8 run_recovery_scenarios.jl              # run every scenario one after another, then summarize
#    julia -t 8 run_recovery_scenarios.jl 3            # run scenario 3 only (SLURM array task)
#    julia -t 8 run_recovery_scenarios.jl S4_strong    # run one scenario by name (prefix is enough)
#    julia run_recovery_scenarios.jl summarize         # only rebuild the summary from finished runs
#    julia run_recovery_scenarios.jl list              # print the scenarios
#
#  In the REPL / VS Code: include("run_recovery_scenarios.jl") runs everything, like the
#  original script. Set RUN_ON_INCLUDE = false before including to only load the functions.
#
#  Finished scenarios (folder has a DONE file) are skipped, and an interrupted scenario
#  resumes from its last checkpoint, so you can just rerun the same command.
# =============================================================================

include(joinpath(@__DIR__, "LSI_core.jl"))

# ---------------------------------------------------------------- settings ----
const N_ITER        = 25_000
const BURN          = 10_000
const CHUNK         = 500        # checkpoint_freq = chunk size of the saved draws
const PROGRESS_FREQ = 2_500      # recovery table printed to the log this often
const CHAIN_NUMBER  = 1
const START_SEED    = 42
const SIM_SEED      = 1234       # same data seed in every scenario: differences come from the settings
const STUDY_TAG     = "261214_recovery_fixed4"   # new folder: the 261214_recovery_scenarios runs used the older sampler

const ROOT = let
    cluster = "/ihome/mameri/mia65/ix1_mameri/Curation"
    pankhuri = "/Users/malh0004/Dropbox/ContentCuration_SocialNetworks/"
    mina = "/Users/minaameri/Dropbox (Personal)/Work/Shared Research/ContentCuration_SocialNetworks/"
    isdir(cluster) ? cluster : isdir(pankhuri) ? pankhuri : mina
end
const STUDY_DIR = joinpath(ROOT, "Codes", "LSI", "Simulation", "LSI_gibbs_results", STUDY_TAG)

# ---------------------------------------------------------------- scenarios ---
# Every field of `sim` is a keyword of sim_panel_sequence(); anything left out keeps the
# original 260925 value. Original truth, for reference:
#   200 users × 100–120 posts, 20 days, 10 topics, coef_mult = 1
#   beta intercepts [-0.1, 0.35, 0.15, 0.55]; gamma_tweet [-0.2, 0.25, 0.15, 0.45];
#   gamma_retweet [0.2, 0.35, -0.15, 0.15]; sigma_y [0.1, 0.05, 0.07, 0.09];
#   retweet MVN sd [0.4, 0.7], rho 0.2, delta 0.8 (separation of the stratum means);
#   RE sd: y_c_t 0.05, y_i_t 0.02, w_tweet 0.02, w_retweet 0.03, s_tweet 0.02, s_retweet 0.01
const B0  = [-0.1, 0.35, 0.15, 0.55]
const GT0 = [-0.2, 0.25, 0.15, 0.45]
const GR0 = [0.2, 0.35, -0.15, 0.15]

const SCENARIOS = [
    (name  = "S1_baseline",
     label = "Original truth and panel (200 users x 100-120 posts)",
     sim   = (;)),

    (name  = "S2_small_panel",
     label = "Original truth, less data: 100 users x 50-70 posts over 15 days",
     sim   = (n_individuals = 100, min_T = 50, max_T = 70, n_day = 15)),

    (name  = "S3_large_panel",
     label = "Original truth, more data: 400 users x 100-120 posts",
     sim   = (n_individuals = 400,)),

    (name  = "S4_strong_effects",
     label = "Strong signal: slopes x2, stratum intercept gaps x2, retweet-mean separation 1.6",
     sim   = (coef_mult = 2.0, beta_intercepts = 2 .* B0,
              gamma_tweet_intercepts = 2 .* GT0, gamma_retweet_intercepts = 2 .* GR0,
              retweet_delta = 1.6)),

    (name  = "S5_weak_effects",
     label = "Weak signal: slopes x0.5, stratum intercept gaps x0.5, retweet-mean separation 0.4",
     sim   = (coef_mult = 0.5, beta_intercepts = 0.5 .* B0,
              gamma_tweet_intercepts = 0.5 .* GT0, gamma_retweet_intercepts = 0.5 .* GR0,
              retweet_delta = 0.4)),

    (name  = "S6_large_random_effects",
     label = "Larger random effects: sd y_c_t 0.15, y_i_t 0.10, w 0.25, s 0.25",
     sim   = (sigma_y_c_t = 0.15, sigma_y_i_t = 0.10,
              sigma_w_i_t_tweet = 0.25, sigma_w_i_t_retweet = 0.25,
              sigma_s_i_t_tweet = 0.25, sigma_s_i_t_retweet = 0.25)),

    (name  = "S7_dense_user_days",
     label = "Larger random effects (as S6) with ~22 posts per user-day (5 days instead of 20)",
     sim   = (n_day = 5,
              sigma_y_c_t = 0.15, sigma_y_i_t = 0.10,
              sigma_w_i_t_tweet = 0.25, sigma_w_i_t_retweet = 0.25,
              sigma_s_i_t_tweet = 0.25, sigma_s_i_t_retweet = 0.25)),
]

# Every scenario reuses the baseline's coefficient draws (scaled by coef_mult), so that
# changing the panel size changes only the data, not the true slopes.
const SHARE_BASELINE_COEFS = true
const _BASE_COEFS = Ref{Any}(nothing)
function baseline_coefs()
    if _BASE_COEFS[] === nothing
        _, tp0 = sim_panel_sequence(; seed = SIM_SEED, verbose = false)
        _BASE_COEFS[] = Dict(k => copy(tp0[k]) for k in ("alpha_tweet", "alpha_retweet", "gamma_tweet", "gamma_retweet", "beta"))
    end
    return _BASE_COEFS[]
end
simulate_scenario(sc) = SHARE_BASELINE_COEFS ?
    sim_panel_sequence(; seed = SIM_SEED, base_coefs = baseline_coefs(), sc.sim...) :
    sim_panel_sequence(; seed = SIM_SEED, sc.sim...)

"""
    identification_check(df, tp)

The sampler names the strata by ordering them at the mean covariates (relabel step):
beta at x̄(W=0 rows): b1 < b2 and b3 < b4; gamma_retweet at x̄(rows after a retweet):
g1 > g3 and g2 > g4. If the TRUE parameters break this ordering, the sampler's stratum k is
not the truth's stratum k and coverage is meaningless; if a gap is close to 0, the labels
switch during the chain. Returns the four gaps (all should be clearly > 0).
"""
function identification_check(df, tp)
    spec = tp["columns"]
    hp = [i > 1 && df.individual_id[i] == df.individual_id[i-1] for i in 1:nrow(df)]
    m0 = df.W_t .== 0
    m1 = hp .& (df.W_t_1 .== 1)
    b  = tp["beta"] * [mean(df[m0, c]) for c in spec.outcome]
    g  = tp["gamma_retweet"] * [mean(df[m1, c]) for c in spec.treat_retweet]
    gaps = (beta_gap12 = b[2] - b[1], beta_gap34 = b[4] - b[3],
            gammaR_gap13 = g[1] - g[3], gammaR_gap24 = g[2] - g[4])
    return map(x -> round(x; digits = 3), gaps)
end

settings_string(sc) = isempty(sc.sim) ? "original settings" :
    join(["$(k) = $(v isa AbstractVector ? round.(v; digits=3) : v)" for (k, v) in pairs(sc.sim)], "; ")

# ---------------------------------------------------------------- one scenario -
function sampling_finished(ckpt_dir::AbstractString, n_iter::Int)
    isdir(ckpt_dir) || return false
    its = Int[]
    for f in readdir(ckpt_dir)
        m = match(r"checkpoint_meta_iter(\d+)\.jld2$", f)
        m === nothing || push!(its, parse(Int, m.captures[1]))
    end
    return !isempty(its) && maximum(its) >= n_iter
end

function run_scenario(sc; n_iter::Int = N_ITER, burn::Int = BURN, force::Bool = false)
    out  = joinpath(STUDY_DIR, sc.name)
    ckpt = joinpath(out, "chain_$(CHAIN_NUMBER)")
    mkpath(out)
    if isfile(joinpath(out, "DONE")) && !force
        println(">> $(sc.name): already finished, skipping (delete its DONE file to rerun)")
        return nothing
    end

    println("\n", "#"^100, "\n#  SCENARIO $(sc.name): $(sc.label)\n#  $(settings_string(sc))\n", "#"^100)
    flush(stdout)

    df, tp = simulate_scenario(sc)
    sort!(df, [:individual_id, :i_obs_number])
    gaps = identification_check(df, tp)
    println(">> identification gaps at the mean covariates (all should be clearly > 0): ", gaps)
    minimum(values(gaps)) <= 0 &&
        @warn "$(sc.name): the true parameters break the sampler's stratum ordering; the sampler will use different labels than the truth, so coverage is not meaningful. Change the intercepts."
    write(joinpath(out, "scenario_settings.txt"),
          "name: $(sc.name)\nlabel: $(sc.label)\nsettings: $(settings_string(sc))\n" *
          "sim_seed: $(SIM_SEED)\nn_iter: $(n_iter)\nburn: $(burn)\nstarted: $(Dates.now())\n")

    t0 = time()
    specs_file = joinpath(out, "normalization_specs.jld2")
    if sampling_finished(ckpt, n_iter) && isfile(specs_file)
        # sampling finished earlier but the report was not written: do not resume the sampler
        # (resuming at n_iter would overwrite the last chunk), just reload what is needed
        println(">> $(sc.name): sampling already finished, rebuilding the report only")
        specs  = JLD2.load(specs_file, "specs")
        g_star = JLD2.load(specs_file, "g_star")
        data   = get_data(df, ckpt; true_params = tp)            # cached raw panel (also sorts df)
        draws  = Dict{Symbol,Any}(k => zeros(CHUNK, 1) for k in LIGHT_DRAW_KEYS)   # only row count is used
    else
        draws, g_star, data, _, specs = gibbs_sampler(df;
            true_params = tp, normalize = true,
            n_iter = n_iter, burn = burn, seed = START_SEED + CHAIN_NUMBER * 1000,
            recenter = true,
            progress_freq = PROGRESS_FREQ, display_results = true, rows_to_print = 4,
            checkpoint_freq = CHUNK,
            checkpoint_base_name = ckpt,
            resume_from_checkpoint = true,
            keep_re_draws = false)
        jldsave(specs_file; specs = specs, g_star = g_star)
    end
    minutes = (time() - t0) / 60

    est, _ = write_ci_coverage_excel(draws, n_iter, burn;
        file        = joinpath(out, "CI_coverage.xlsx"),
        true_params = tp,
        ckpt_dir    = ckpt,
        chunk_size  = CHUNK,
        normalize   = true,
        specs       = specs,
        data        = data)

    insertcols!(est, 1, :scenario => sc.name)
    CSV.write(joinpath(out, "recovery_estimates.csv"), est)

    # latent stratum recovery (last draw vs truth; df was sorted like the panel by get_data)
    ambiguous = df.g1 .!= df.g2
    info = DataFrame(
        scenario          = sc.name,
        label             = sc.label,
        settings          = settings_string(sc),
        n_users           = length(unique(df.individual_id)),
        n_obs             = nrow(df),
        share_retweets    = round(mean(df.W_t); digits = 3),
        n_user_days       = data.n_i_t,
        n_topic_days      = data.n_c_t,
        stratum_accuracy  = round(mean(g_star[ambiguous] .== df.true_stratum[ambiguous]); digits = 3),
        stratum_acc_tweets   = round(mean((g_star .== df.true_stratum)[ambiguous .& (df.W_t .== 0)]); digits = 3),
        stratum_acc_retweets = round(mean((g_star .== df.true_stratum)[ambiguous .& (df.W_t .== 1)]); digits = 3),
        min_ident_gap     = minimum(values(gaps)),
        beta_gap12        = gaps.beta_gap12,
        beta_gap34        = gaps.beta_gap34,
        gammaR_gap13      = gaps.gammaR_gap13,
        gammaR_gap24      = gaps.gammaR_gap24,
        n_iter            = n_iter,
        burn              = burn,
        sampling_minutes  = round(minutes; digits = 1),
        finished          = string(Dates.now()))
    CSV.write(joinpath(out, "run_info.csv"), info)
    touch(joinpath(out, "DONE"))
    println(">> $(sc.name) finished in $(round(minutes; digits=1)) min; stratum accuracy (last draw) = $(info.stratum_accuracy[1])")
    return est
end

# ---------------------------------------------------------------- summary ------
const PARAM_FAMILY = Dict(
    "beta" => "outcome coefficients", "sigma_y" => "outcome noise",
    "gamma_tweet" => "treatment coefficients", "gamma_retweet" => "treatment coefficients",
    "alpha_tweet" => "transition coefficients", "alpha_retweet" => "transition coefficients",
    "mu_R" => "retweet emission", "Sigma_R" => "retweet emission",
    "sigma_y_c_t" => "outcome random-effect sd", "sigma_y_i_t" => "outcome random-effect sd",
    "sigma_w_i_t_tweet" => "treatment/transition random-effect sd", "sigma_w_i_t_retweet" => "treatment/transition random-effect sd",
    "sigma_s_i_t_tweet" => "treatment/transition random-effect sd", "sigma_s_i_t_retweet" => "treatment/transition random-effect sd")

_pct(v) = isempty(v) ? missing : round(100 * mean(v); digits = 1)
_r4(x)  = x === missing ? missing : round(x; digits = 4)
_print_all(df) = (show(stdout, df; allcols = true, allrows = true, summary = false, eltypes = false); println())

function _recovery_stats(sub::AbstractDataFrame)
    s  = sub[.!ismissing.(sub.true_val), :]
    wm = s[coalesce.(s.well_mixed, false), :]
    b  = collect(skipmissing(s.bias))
    (n_params        = nrow(s),
     n_well_mixed    = nrow(wm),
     cov90           = _pct(collect(skipmissing(s.covered_90))),
     cov95           = _pct(collect(skipmissing(s.covered_95))),
     cov95_well_mixed = _pct(collect(skipmissing(wm.covered_95))),
     mean_abs_bias   = isempty(b) ? missing : _r4(mean(abs, b)),
     rmse            = isempty(b) ? missing : _r4(sqrt(mean(abs2, b))),
     mean_ci95_width = nrow(s) == 0 ? missing : _r4(mean(s.q97_5 .- s.q2_5)),
     median_ess      = nrow(s) == 0 ? missing : round(median(s.ess); digits = 0))
end

function _wide(long::DataFrame, rowcol::Symbol, value::Symbol, scen_order)
    w = unstack(select(long, rowcol, :scenario, value), rowcol, :scenario, value)
    cols = [c for c in scen_order if c in names(w)]
    return select(w, rowcol, cols...)
end

function summarize_recovery(; scenarios = SCENARIOS,
                              file = joinpath(STUDY_DIR, "recovery_summary.xlsx"))
    parts = DataFrame[]; infos = DataFrame[]
    for sc in scenarios
        f = joinpath(STUDY_DIR, sc.name, "recovery_estimates.csv")
        if !isfile(f)
            println(">> summary: $(sc.name) has no results yet, left out")
            continue
        end
        push!(parts, CSV.read(f, DataFrame; stringtype = String))
        fi = joinpath(STUDY_DIR, sc.name, "run_info.csv")
        isfile(fi) && push!(infos, CSV.read(fi, DataFrame; stringtype = String))
    end
    isempty(parts) && (println(">> summary: nothing to summarize in $(STUDY_DIR)"); return nothing)

    est = vcat(parts...; cols = :union)
    est.family = [get(PARAM_FAMILY, g, "other") for g in est.group]
    scen_order = [sc.name for sc in scenarios if sc.name in unique(est.scenario)]

    by_group = DataFrame(); by_family = DataFrame(); overall = DataFrame()
    for sc in scen_order
        e = est[est.scenario .== sc, :]
        for g in unique(e.group)
            push!(by_group, merge((scenario = sc, group = g), _recovery_stats(e[e.group .== g, :])); promote = true)
        end
        for fam in unique(e.family)
            push!(by_family, merge((scenario = sc, family = fam), _recovery_stats(e[e.family .== fam, :])); promote = true)
        end
        push!(overall, merge((scenario = sc,), _recovery_stats(e)); promote = true)
    end
    info = isempty(infos) ? DataFrame(scenario = scen_order) : vcat(infos...; cols = :union)
    overall = leftjoin(overall, select(info, intersect(names(info),
                       ["scenario", "n_users", "n_obs", "n_user_days", "stratum_accuracy", "stratum_acc_tweets", "stratum_acc_retweets", "min_ident_gap", "sampling_minutes"])), on = :scenario)
    overall = overall[sortperm([findfirst(==(s), scen_order) for s in overall.scenario]), :]

    cov_group  = _wide(by_group,  :group,  :cov95,         scen_order)
    cov_family = _wide(by_family, :family, :cov95,         scen_order)
    bias_group = _wide(by_group,  :group,  :mean_abs_bias, scen_order)
    rmse_group = _wide(by_group,  :group,  :rmse,          scen_order)

    notes = DataFrame(note = [
        "Coverage = % of parameters whose posterior interval contains the true value (nominal 90% / 95%).",
        "cov95_well_mixed uses only parameters with ESS >= $(COVERAGE_MIN_ESS) and split-Rhat <= $(COVERAGE_MAX_RHAT).",
        "Coefficients are back-transformed to the raw covariate scale before comparison with the truth.",
        "stratum_accuracy = share of observations whose last-draw stratum equals the true stratum (chance = 50%: each observation has two possible strata).",
        "Draws: iterations $(BURN + 1)-$(N_ITER) of one chain per scenario; same simulation seed ($(SIM_SEED)) in every scenario.",
        "Written $(Dates.now())."])

    mkpath(dirname(file))
    XLSX.openxlsx(file, mode = "w") do xf
        ws = xf[1]; XLSX.rename!(ws, "overall"); XLSX.writetable!(ws, overall)
        XLSX.writetable!(XLSX.addsheet!(xf, "cov95_by_family"), cov_family)
        XLSX.writetable!(XLSX.addsheet!(xf, "cov95_by_group"), cov_group)
        XLSX.writetable!(XLSX.addsheet!(xf, "abs_bias_by_group"), bias_group)
        XLSX.writetable!(XLSX.addsheet!(xf, "rmse_by_group"), rmse_group)
        XLSX.writetable!(XLSX.addsheet!(xf, "by_scenario_family"), by_family)
        XLSX.writetable!(XLSX.addsheet!(xf, "by_scenario_group"), by_group)
        XLSX.writetable!(XLSX.addsheet!(xf, "scenarios"), info)
        XLSX.writetable!(XLSX.addsheet!(xf, "all_estimates"), est)
        XLSX.writetable!(XLSX.addsheet!(xf, "notes"), notes)
    end

    println("\n", "="^100, "\nPARAMETER RECOVERY ACROSS SCENARIOS  (iterations $(BURN+1)-$(N_ITER))\n", "="^100)
    println("\nOverall:"); _print_all(overall)
    println("\n95% coverage by parameter family (%):"); _print_all(cov_family)
    println("\n95% coverage by parameter group (%):");  _print_all(cov_group)
    println("\nMean |bias| by parameter group:");       _print_all(bias_group)
    println("\n✓ Summary workbook written to $(abspath(file))")
    return (; overall, by_family, by_group, est)
end

# ---------------------------------------------------------------- entry point --
function pick_scenario(arg::AbstractString)
    n = tryparse(Int, arg)
    n !== nothing && return SCENARIOS[n]
    hits = [sc for sc in SCENARIOS if startswith(sc.name, arg)]
    length(hits) == 1 || error("No unique scenario matches \"$(arg)\". Options: " *
                               join([sc.name for sc in SCENARIOS], ", "))
    return hits[1]
end

function main(args = ARGS)
    mkpath(STUDY_DIR)
    println(">> study folder: ", STUDY_DIR); flush(stdout)
    if isempty(args) || args[1] == "all"
        for sc in SCENARIOS
            try
                run_scenario(sc)
            catch e
                @error "Scenario $(sc.name) failed; continuing with the next one" exception = (e, catch_backtrace())
            end
            GC.gc()
        end
        summarize_recovery()
    elseif args[1] == "summarize"
        summarize_recovery()
    elseif args[1] == "list"
        for (i, sc) in enumerate(SCENARIOS)
            println(i, "  ", sc.name, "  —  ", sc.label, "\n     ", settings_string(sc))
        end
    else
        run_scenario(pick_scenario(args[1]))
    end
end

if !isdefined(Main, :RUN_ON_INCLUDE) || RUN_ON_INCLUDE
    main(ARGS)
end
