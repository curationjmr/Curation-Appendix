# =============================================================================
#  LSI_core.jl  —  model, simulator and Gibbs sampler (no top-level run code)
#  Built from Simulation/Archive/76-LSI-centeredRE-ordered-julia-260925-retweet chars-fixed_4.jl
#  (the version behind LSI_gibbs_results/260925_sim_seed1234). Sampler code is unchanged;
#  the only additions are:
#   * sim_panel_sequence: true parameters are keyword arguments (defaults = original truth,
#     same random draws, so the default data set is identical to the 260925 one);
#     base_coefs reuses one set of coefficient draws across panel sizes
#   * gibbs_sampler: keep_re_draws keyword, and the normalization specs as a 5th return value
#   * write_ci_coverage_excel: optional `data` keyword for predictor names
#  Run it through run_recovery_scenarios.jl.
# =============================================================================
using Dates
println(">> Julia started at ", Dates.now())
println(">> pwd() = ", pwd())
flush(stdout)  # force it into the .out file immediately

# ── core stdlib / numerics ──────────────────────────────────────────────
using Random, Statistics, LinearAlgebra, StatsBase           # dot, *, mul!, svd, …
using LinearAlgebra: mul!                         # explicit import of mul!
using SparseArrays, StaticArrays
using Dates, Printf
import ShiftedArrays: lag
import ShiftedArrays: lead

# ── probability, optimisation, math utils ───────────────────────────────
using Distributions, SpecialFunctions, PDMats            # logpdf, erf, …
import Distributions: Normal, cdf, quantile, MvNormal      # clean explicit symbols
using StatsBase, Optim
using Parquet

# ── data I/O & tabulation ───────────────────────────────────────────────
using DataFrames, XLSX, FilePathsBase, PrettyTables, CSV, DuckDB, DBInterface
using JLD2, Serialization                      # binary / checkpoint files
using Dates 

# ── performance helpers / SIMD / threading ──────────────────────────────
using LoopVectorization, Tullio
using Base.Threads    

# FIX 1: Complete this line + set BLAS single-threaded
LinearAlgebra.BLAS.set_num_threads(1)

# ── Bayesian output inspection & plotting ───────────────────────────────
using MCMCChains, StatsPlots, Plots
using MCMCChains: mcse, ess, rhat
using Logging
global_logger(SimpleLogger(stderr, Logging.Warn))   # FIX: was Error, which hid every @warn (NaN checks, initials.xlsx, stale cache)

using Dates

println(">> Julia started at ", Dates.now())

# FIX 2: Add thread-safe RNG (required for parallel sampling)
function make_thread_safe_rngs(base_seed::Int)
    rngs = [Random.MersenneTwister(base_seed + tid * 123456) for tid in 1:Threads.nthreads()]
    return rngs
end

# FIX 3: Simple check
println("Julia threads: $(Threads.nthreads())")
         
# -----------------------------------------------------------------------------
function model_variable_sets()
    vs = Dict{Symbol,Vector{Symbol}}()
    vs[:creator_characteristics]     = [:X_log_lagged_daily_followers_count]
    vs[:creator_recent_posting]      = [:X_log_posts_past_14d_excl_t]
    vs[:Post_time]                   = Symbol[]
    vs[:focal_tweet_characteristics] = Symbol[]
    # both measured "up to the focal post" (i.e. using the chain before t)
    vs[:retweet_chain_char] = [
        :X_log_average_ratio_retweet_popularity_of_RETWEET_chain,
        :X_lag_average_similarity_score_past_14d_of_RETWEET_chain,
    ]
    return vs
end

"""
    model_columns(; lagged_outcome_in_tweet_models=false)

Column lists for every block. Set `lagged_outcome_in_tweet_models=true` to add
`:X_lagged_outcome` to the tweet-branch transition and treatment models (in the
simulator AND in prepare_data). Default `false` = the model you estimate now.
"""
function model_columns(; lagged_outcome_in_tweet_models::Bool=false)
    vs = model_variable_sets()
    chain_now = [:X_log_length_CURRENT_chain, :X_log_length_PREVIOUS_chain,
                 :X_log_length_CURRENT_chain_sq, :X_log_length_PREVIOUS_chain_sq]
    chain_lag = [:X_lag_log_length_CURRENT_chain, :X_lag_log_length_PREVIOUS_chain,
                 :X_lag_log_length_CURRENT_chain_sq, :X_lag_log_length_PREVIOUS_chain_sq]
    other = [vs[:retweet_chain_char]..., vs[:creator_characteristics]...,
             vs[:creator_recent_posting]..., vs[:Post_time]...]

    outcome    = [:X_intercept, chain_now..., other..., vs[:focal_tweet_characteristics]...]
    lagged_rhs = [:X_intercept, chain_lag..., other...]
    tweet_extra = lagged_outcome_in_tweet_models ? [:X_lagged_outcome] : Symbol[]

    return (
        outcome       = outcome,
        trans_tweet   = [lagged_rhs..., tweet_extra...],
        trans_retweet = copy(lagged_rhs),
        treat_tweet   = [lagged_rhs..., tweet_extra...],
        treat_retweet = copy(lagged_rhs),
        ychar         = [:Y_similarity_score_past_14d, :Y_log_ratio_retweet_popularity],
        variable_sets = vs,
    )
end

# -----------------------------------------------------------------------------
# 1. Small helpers
# -----------------------------------------------------------------------------
struct RetweetMVNParams{D<:MvNormal}
    μ::Matrix{Float64}              # n_G × k_R
    Σ::Vector{Matrix{Float64}}      # length n_G, each k_R × k_R
    d::Vector{D}                    # prebuilt distributions for speed
end

# Deterministic (no RNG, no global re-seeding).
function make_retweet_mvn_params(n_G::Int, k_R::Int;
                                 sd::AbstractVector{<:Real}=fill(0.7, k_R),
                                 ρ::Real=0.25,
                                 delta::Real=1.0)
    @assert length(sd) == k_R
    C  = (1 - ρ) * I(k_R) + ρ * ones(k_R, k_R)            # equicorrelation
    Σ0 = Matrix(Symmetric(Diagonal(sd) * C * Diagonal(sd)))
    dir = zeros(k_R); dir[1] = 1.0; k_R ≥ 2 && (dir[2] = 0.4)
    centers = collect(range(-1, 1; length=n_G))
    μ  = delta .* (centers * dir')                         # n_G × k_R
    Σs = [copy(Σ0) for _ in 1:n_G]
    ds = [MvNormal(μ[g, :], Σs[g]) for g in 1:n_G]
    return RetweetMVNParams(μ, Σs, ds)
end

function compute_asymmetric_transition_probs(X_t::AbstractVector{<:Real}, from_stratum::Int,
                                             alpha_coefs::Array{Float64,3}, s_i_t_effect)
    coefs  = alpha_coefs[from_stratum + 1, :, :]           # (n_G-1) × k
    logits = coefs * X_t .+ s_i_t_effect                   # reference = last stratum
    logits_full = vcat(logits, 0.0)
    e = exp.(logits_full .- maximum(logits_full))
    return e ./ sum(e)
end

# O(n) range builder over sorted ids
function build_ranges_sorted(ids::AbstractVector{<:Integer})
    n = length(ids)
    ranges = UnitRange{Int}[]
    start = 1
    @inbounds for i in 2:n
        if ids[i] != ids[i-1]
            push!(ranges, start:(i-1))
            start = i
        end
    end
    push!(ranges, start:n)
    return ranges
end

# Lag within individual (rows must be grouped by id, in time order)
function lag_by_user(x::AbstractVector, ids::AbstractVector; fill=0.0)
    out = Vector{Float64}(undef, length(x))
    out[1] = fill
    @inbounds for t in 2:length(x)
        out[t] = ids[t] == ids[t-1] ? x[t-1] : fill
    end
    return out
end

# First-appearance indexing of (a,b) pairs — same ordering as prepare_data
function index_pairs(a::AbstractVector, b::AbstractVector)
    dict = Dict{Tuple{eltype(a),eltype(b)},Int}()
    idx  = Vector{Int}(undef, length(a))
    for t in eachindex(a)
        idx[t] = get!(dict, (a[t], b[t]), length(dict) + 1)
    end
    return idx, length(dict)
end

centered_re(rng, n::Int, σ::Real)         = (v = randn(rng, n) .* σ;    v .- mean(v))
centered_re(rng, n::Int, m::Int, σ::Real) = (M = randn(rng, n, m) .* σ; M .- mean(M; dims=1))  # per column

# Coefficient scale per column (keeps logits / utilities in a sensible range)
coef_scales(cols; base=0.3, sq=0.05, intercept=0.5) =
    [c == :X_intercept ? intercept : endswith(String(c), "_sq") ? sq : base for c in cols]

# -----------------------------------------------------------------------------
# 2. Simulator
# -----------------------------------------------------------------------------
"""
    sim_panel_sequence(; seed=1234, ...)  -> (df, true_params)

Timing convention
- Transition (G_t) and treatment (W_t) use covariates measured BEFORE the action
  at t: the X_lag_* chain lengths, the retweet-chain averages up to t-1, followers,
  and posts.
- The outcome Y_t (tweets only) uses the CURRENT chain lengths, which INCLUDE the
  focal post (as in the estimation's X_log_length_* columns).
- At an individual's first observation all lagged quantities are 0, and
  `has_prev == false`.
"""
function sim_panel_sequence(; seed::Int=1234,
                              n_individuals::Int=200,
                              min_T::Int=100, max_T::Int=120,
                              n_day::Int=20, n_topics::Int=10,
                              lagged_outcome_in_tweet_models::Bool=false,
                              # ---- true-parameter settings (defaults = the original simulation) ----
                              coef_mult::Real=1.0,                                 # scales ALL random slope draws (and alpha intercepts)
                              beta_intercepts::AbstractVector{<:Real}=[-0.1, 0.35, 0.15, 0.55],          # b1 < b2, b3 < b4
                              gamma_tweet_intercepts::AbstractVector{<:Real}=[-0.2, 0.25, 0.15, 0.45],   # b1 < b2, b3 < b4
                              gamma_retweet_intercepts::AbstractVector{<:Real}=[0.2, 0.35, -0.15, 0.15], # b1 > b3, b2 > b4
                              sigma_y::AbstractVector{<:Real}=[0.1, 0.05, 0.07, 0.09],
                              retweet_sd::AbstractVector{<:Real}=[0.4, 0.7],
                              retweet_rho::Real=0.2,
                              retweet_delta::Real=0.8,
                              sigma_y_c_t::Real=0.05,
                              sigma_y_i_t::Real=0.02,
                              sigma_w_i_t_tweet::Real=0.02,
                              sigma_w_i_t_retweet::Real=0.03,
                              sigma_s_i_t_tweet::Real=0.02,
                              sigma_s_i_t_retweet::Real=0.01,
                              p_first_retweet::Real=0.4,
                              # coefficient draws to reuse (Dict with "alpha_tweet", "alpha_retweet", "gamma_tweet",
                              # "gamma_retweet", "beta" at coef_mult = 1). Without it the slopes are redrawn and
                              # change whenever the panel size changes (the rng stream is shared).
                              base_coefs::Union{Nothing,AbstractDict}=nothing,
                              verbose::Bool=true)
    @assert length(beta_intercepts) == 4 && length(gamma_tweet_intercepts) == 4 &&
            length(gamma_retweet_intercepts) == 4 && length(sigma_y) == 4
    @assert beta_intercepts[1] < beta_intercepts[2] && beta_intercepts[3] < beta_intercepts[4] "beta intercepts must satisfy b1<b2, b3<b4"
    @assert gamma_tweet_intercepts[1] < gamma_tweet_intercepts[2] && gamma_tweet_intercepts[3] < gamma_tweet_intercepts[4] "gamma_tweet intercepts must satisfy b1<b2, b3<b4"
    @assert gamma_retweet_intercepts[1] > gamma_retweet_intercepts[3] && gamma_retweet_intercepts[2] > gamma_retweet_intercepts[4] "gamma_retweet intercepts must satisfy b1>b3, b2>b4"
    rng  = MersenneTwister(seed)      # all randomness flows through this rng
    n_G  = 4
    spec = model_columns(; lagged_outcome_in_tweet_models)

    # ---------------- panel skeleton ----------------
    T_i = rand(rng, min_T:max_T, n_individuals)
    n   = sum(T_i)
    starts = cumsum([1; T_i[1:end-1]])
    individual_id = reduce(vcat, [fill(i, T_i[i]) for i in 1:n_individuals])
    i_obs_number  = reduce(vcat, [collect(1:T_i[i]) for i in 1:n_individuals])
    day   = reduce(vcat, [sort(rand(rng, 1:n_day, T_i[i])) for i in 1:n_individuals])
    topic = rand(rng, 1:n_topics, n)

    # ---------------- exogenous covariates (AR(1) within user) ----------------
    followers = randn(rng, n)
    posts     = randn(rng, n)     # mean-zero stand-in for log posts in past 14d
    likes     = randn(rng, n)     # not used by the model; kept for summaries
    for i in 1:n_individuals
        for t in (starts[i]+1):(starts[i]+T_i[i]-1)
            followers[t] = 0.3 * followers[t-1] + 0.7 * followers[t]
            posts[t]     = 0.2 * posts[t-1]     + 0.8 * posts[t]
            likes[t]     = 0.1 * likes[t-1]     + 0.9 * likes[t]
        end
    end

    # ---------------- covariate store (one vector per column) ----------------
    all_X = unique(vcat(spec.outcome, spec.trans_tweet, spec.trans_retweet,
                        spec.treat_tweet, spec.treat_retweet, [:X_lagged_outcome]))
    X = Dict{Symbol,Vector{Float64}}(c => zeros(n) for c in all_X)
    X[:X_intercept] .= 1.0
    X[:X_log_lagged_daily_followers_count] .= followers
    X[:X_log_posts_past_14d_excl_t]        .= posts
    xrow(cols, t) = Float64[X[c][t] for c in cols]

    lag_pairs = (:X_lag_log_length_CURRENT_chain     => :X_log_length_CURRENT_chain,
                 :X_lag_log_length_PREVIOUS_chain    => :X_log_length_PREVIOUS_chain,
                 :X_lag_log_length_CURRENT_chain_sq  => :X_log_length_CURRENT_chain_sq,
                 :X_lag_log_length_PREVIOUS_chain_sq => :X_log_length_PREVIOUS_chain_sq)

    # ---------------- dimensions & true parameters ----------------
    k_outcome            = length(spec.outcome)
    k_transition_tweet   = length(spec.trans_tweet)
    k_transition_retweet = length(spec.trans_retweet)
    k_treatment_tweet    = length(spec.treat_tweet)
    k_treatment_retweet  = length(spec.treat_retweet)
    k_retweet_char       = length(spec.ychar)
    for cols in (spec.outcome, spec.trans_tweet, spec.trans_retweet, spec.treat_tweet, spec.treat_retweet)
        @assert cols[1] == :X_intercept
    end

    # same rng draw order as the original, so coef_mult=1 + default settings reproduce it exactly
    cm = Float64(coef_mult)
    alpha_true_tweet   = randn(rng, n_G, n_G-1, k_transition_tweet) .*
                         reshape(cm .* coef_scales(spec.trans_tweet), 1, 1, :)
    alpha_true_retweet = randn(rng, n_G, n_G-1, k_transition_retweet) .*
                         reshape(cm .* coef_scales(spec.trans_retweet), 1, 1, :)
    gamma_true_tweet   = randn(rng, n_G, k_treatment_tweet)   .* (cm .* coef_scales(spec.treat_tweet))'
    gamma_true_retweet = randn(rng, n_G, k_treatment_retweet) .* (cm .* coef_scales(spec.treat_retweet))'
    beta_true          = randn(rng, n_G, k_outcome) .* (cm .* coef_scales(spec.outcome; base=0.5, sq=0.1, intercept=1.0))'
    sigma_true         = Float64.(collect(sigma_y))
    retweet_params_true = make_retweet_mvn_params(n_G, k_retweet_char;
                                                  sd=Float64.(collect(retweet_sd)), ρ=retweet_rho, delta=retweet_delta)

    if base_coefs !== nothing
        alpha_true_tweet   = cm .* Array{Float64}(base_coefs["alpha_tweet"])
        alpha_true_retweet = cm .* Array{Float64}(base_coefs["alpha_retweet"])
        gamma_true_tweet   = cm .* Array{Float64}(base_coefs["gamma_tweet"])
        gamma_true_retweet = cm .* Array{Float64}(base_coefs["gamma_retweet"])
        beta_true          = cm .* Array{Float64}(base_coefs["beta"])
    end

    # intercept orderings (checked above)
    beta_true[:, 1]          .= beta_intercepts
    gamma_true_tweet[:, 1]   .= gamma_tweet_intercepts
    gamma_true_retweet[:, 1] .= gamma_retweet_intercepts

    # ---------------- random effects (centered per column) ----------------
    c_t_indices, n_c_t = index_pairs(topic, day)
    i_t_indices, n_i_t = index_pairs(individual_id, day)

    y_c_t_effects         = centered_re(rng, n_c_t, sigma_y_c_t)
    y_i_t_effects         = centered_re(rng, n_i_t, sigma_y_i_t)
    w_i_t_tweet_effects   = centered_re(rng, n_i_t, sigma_w_i_t_tweet)
    w_i_t_retweet_effects = centered_re(rng, n_i_t, sigma_w_i_t_retweet)
    s_i_t_tweet_effects   = centered_re(rng, n_i_t, n_G-1, sigma_s_i_t_tweet)
    s_i_t_retweet_effects = centered_re(rng, n_i_t, n_G-1, sigma_s_i_t_retweet)

    # ---------------- state holders ----------------
    z_lookup = [0 0; 0 1; 1 0; 1 1]        # Z = z_lookup[G+1, W+1]
    G = zeros(Int, n); W = zeros(Int, n); Z = zeros(Int, n); Y = zeros(n)
    W_t_1    = zeros(Int, n)               # 0 at first obs (see has_prev)
    has_prev = falses(n)
    Y_retweet_char = zeros(n, k_retweet_char)
    mavg   = zeros(n, k_retweet_char)      # running mean of the latest retweet chain, incl. t
    len_T  = zeros(Int, n); len_R  = zeros(Int, n)
    prev_T = zeros(Int, n); prev_R = zeros(Int, n)
    transition_counts = zeros(Int, n_G, n_G, 2)
    treatment_counts  = zeros(Int, n_G, 2)
    chain_sum = zeros(k_retweet_char)

    # ---------------- sequential simulation ----------------
    for i in 1:n_individuals
        first_t = starts[i]
        last_t  = first_t + T_i[i] - 1
        for t in first_t:last_t
            is_first = (t == first_t)
            tp = t - 1

            # (1) pre-action covariates at t ("up to the focal post")
            if !is_first
                has_prev[t] = true
                W_t_1[t]    = W[tp]
                for (lagc, c) in lag_pairs
                    X[lagc][t] = X[c][tp]
                end
                X[:X_lag_average_similarity_score_past_14d_of_RETWEET_chain][t] = mavg[tp, 1]
                X[:X_log_average_ratio_retweet_popularity_of_RETWEET_chain][t]  = mavg[tp, 2]
                X[:X_lagged_outcome][t] = Y[tp]
            end

            # (2) latent stratum
            if is_first
                G[t] = rand(rng, 0:n_G-1)
            else
                it = i_t_indices[t]
                probs = if W[tp] == 0
                    compute_asymmetric_transition_probs(xrow(spec.trans_tweet, t), G[tp],
                                                        alpha_true_tweet, s_i_t_tweet_effects[it, :])
                else
                    compute_asymmetric_transition_probs(xrow(spec.trans_retweet, t), G[tp],
                                                        alpha_true_retweet, s_i_t_retweet_effects[it, :])
                end
                G[t] = sample(rng, 0:n_G-1, Weights(probs))
                transition_counts[G[tp]+1, G[t]+1, W[tp]+1] += 1
            end
            g = G[t] + 1

            # (3) treatment (probit)
            if is_first
                W[t] = rand(rng) < p_first_retweet ? 1 : 0
            else
                it = i_t_indices[t]
                util = if W[tp] == 0
                    dot(xrow(spec.treat_tweet, t), gamma_true_tweet[g, :]) + w_i_t_tweet_effects[it]
                else
                    dot(xrow(spec.treat_retweet, t), gamma_true_retweet[g, :]) + w_i_t_retweet_effects[it]
                end
                W[t] = util + randn(rng) > 0 ? 1 : 0
                treatment_counts[g, W[t]+1] += 1
            end

            # (4) Z only AFTER W[t] is known
            Z[t] = z_lookup[g, W[t]+1]

            # (5) chain bookkeeping
            if W[t] == 0
                len_T[t]  = (!is_first && W[tp] == 0) ? len_T[tp] + 1 : 1
                prev_R[t] = is_first ? 0 : (W[tp] == 1 ? len_R[tp] : prev_R[tp])
                prev_T[t] = is_first ? 0 : prev_T[tp]
                len_R[t]  = 0
            else
                len_R[t]  = (!is_first && W[tp] == 1) ? len_R[tp] + 1 : 1
                prev_T[t] = is_first ? 0 : (W[tp] == 0 ? len_T[tp] : prev_T[tp])
                prev_R[t] = is_first ? 0 : prev_R[tp]
                len_T[t]  = 0
            end

            # retweet characteristics + running mean of the current retweet chain
            if W[t] == 1
                Y_retweet_char[t, :] .= rand(rng, retweet_params_true.d[g])
                len_R[t] == 1 && (chain_sum .= 0.0)            # new chain starts
                chain_sum .+= @view Y_retweet_char[t, :]
                mavg[t, :] .= chain_sum ./ len_R[t]
            elseif !is_first
                mavg[t, :] .= @view mavg[tp, :]                # carry last chain's mean
            end

            # (6) contemporaneous chain covariates (include the focal post)
            cur  = W[t] == 1 ? len_R[t]  : len_T[t]
            prev = W[t] == 1 ? prev_T[t] : prev_R[t]
            X[:X_log_length_CURRENT_chain][t]     = log1p(cur)
            X[:X_log_length_PREVIOUS_chain][t]    = log1p(prev)
            X[:X_log_length_CURRENT_chain_sq][t]  = log1p(cur)^2
            X[:X_log_length_PREVIOUS_chain_sq][t] = log1p(prev)^2

            # (7) outcome (tweets only)
            if W[t] == 0
                Y[t] = dot(xrow(spec.outcome, t), beta_true[g, :]) +
                       y_c_t_effects[c_t_indices[t]] + y_i_t_effects[i_t_indices[t]] +
                       sigma_true[g] * randn(rng)
            end
        end
    end

    # ---------------- data frame ----------------
    df = DataFrame(individual_id = individual_id, i_obs_number = i_obs_number,
                   day = day, topic = topic)
    for c in all_X
        df[!, c] = X[c]
    end
    df.X_likes      = likes
    df.W_t          = W
    df.W_t_1        = W_t_1
    df.has_prev     = has_prev
    df.Z_t          = Z
    df.Y            = Y
    df.true_stratum = G
    df.Y_similarity_score_past_14d    = Y_retweet_char[:, 1]
    df.Y_log_ratio_retweet_popularity = Y_retweet_char[:, 2]
    df.length_CURRENT_chain  = ifelse.(W .== 1, len_R,  len_T)    # raw counts, for checks
    df.length_PREVIOUS_chain = ifelse.(W .== 1, prev_T, prev_R)
    df.c_t_indices = c_t_indices
    df.i_t_indices = i_t_indices

    # observed-group bounds implied by (W, Z)
    df.g1 = ifelse.((W .== 0) .& (Z .== 0), 0,
            ifelse.((W .== 0) .& (Z .== 1), 2,
            ifelse.((W .== 1) .& (Z .== 0), 0, 1)))
    df.g2 = ifelse.((W .== 0) .& (Z .== 0), 1,
            ifelse.((W .== 0) .& (Z .== 1), 3,
            ifelse.((W .== 1) .& (Z .== 0), 2, 3)))

    sort!(df, [:individual_id, :i_obs_number])   # already in this order; kept for safety

    Sigma_R_true = zeros(n_G, k_retweet_char, k_retweet_char)
    for g in 1:n_G
        Sigma_R_true[g, :, :] .= retweet_params_true.Σ[g]
    end

    # keys match the sampler's draw names so compare_draws can line them up
    true_params = Dict{String,Any}(
        "alpha_tweet"           => alpha_true_tweet,
        "alpha_retweet"         => alpha_true_retweet,
        "gamma_tweet"           => gamma_true_tweet,
        "gamma_retweet"         => gamma_true_retweet,
        "beta"                  => beta_true,
        "mu_R"                  => retweet_params_true.μ,
        "Sigma_R"               => Sigma_R_true,
        "retweet_params"        => retweet_params_true.μ,      # old key, kept
        "retweet_params_sigma"  => retweet_params_true.Σ,      # old key, kept
        "sigma_y"               => sigma_true,
        "sigma_y_c_t"           => sigma_y_c_t,
        "sigma_y_i_t"           => sigma_y_i_t,
        "sigma_w_i_t_tweet"     => sigma_w_i_t_tweet,
        "sigma_w_i_t_retweet"   => sigma_w_i_t_retweet,
        "sigma_s_i_t_tweet"     => fill(sigma_s_i_t_tweet,   n_G-1),   # sampler draws one σ per category
        "sigma_s_i_t_retweet"   => fill(sigma_s_i_t_retweet, n_G-1),
        "y_c_t_effects"         => y_c_t_effects,
        "y_i_t_effects"         => y_i_t_effects,
        "w_i_t_tweet_effects"   => w_i_t_tweet_effects,
        "w_i_t_retweet_effects" => w_i_t_retweet_effects,
        "s_i_t_tweet_effects"   => s_i_t_tweet_effects,
        "s_i_t_retweet_effects" => s_i_t_retweet_effects,
        "n_individuals"         => n_individuals,
        "T_i"                   => T_i,
        "transition_counts"     => transition_counts,
        "treatment_counts"      => treatment_counts,
        "k_outcome"             => k_outcome,
        "k_transition_tweet"    => k_transition_tweet,
        "k_transition_retweet"  => k_transition_retweet,
        "k_treatment_tweet"     => k_treatment_tweet,
        "k_treatment_retweet"   => k_treatment_retweet,
        "k_retweet_char"        => k_retweet_char,
        "columns"               => spec,
        "lagged_outcome_in_tweet_models" => lagged_outcome_in_tweet_models,
        "seed"                  => seed,
    )

    if verbose
        println("Simulated $(n) obs, $(n_individuals) users | share retweets = ",
                round(mean(W); digits=3))
        println("Stratum shares (0..3): ", round.([mean(G .== s) for s in 0:3]; digits=3))
        println("Max chain length: tweet = $(maximum(len_T)), retweet = $(maximum(len_R))")
    end

    return df, true_params
end

function demonstrate_model(; seed::Int=1234, kwargs...)
    println("="^80)
    println("FULLY ASYMMETRIC MODEL DEMONSTRATION (SIMULATED DATA)")
    println("="^80)
    return sim_panel_sequence(; seed=seed, kwargs...)
end

# -----------------------------------------------------------------------------
# 3. Summaries
# -----------------------------------------------------------------------------
"""
    summarize_variables(df, prefix, condition; by=:W_t_1)

Summary stats for columns starting with `prefix`, on rows where
`condition(df[!, by])` holds. Rows without a previous post are dropped when
`by == :W_t_1`. Use `by=:W_t` for Y variables (Y only exists for W_t == 0,
retweet characteristics only for W_t == 1).
"""
function summarize_variables(df::DataFrame, prefix::AbstractString, condition::Function;
                             by::Symbol=:W_t_1, only_with_prev::Bool=(by == :W_t_1))
    mask = [!ismissing(x) && condition(x) for x in df[!, by]]
    if only_with_prev && hasproperty(df, :has_prev)
        mask .&= df.has_prev
    end
    sub = df[mask, :]
    cols = filter(c -> startswith(c, prefix), names(sub))

    out = DataFrame(Variable=String[], Mean=Float64[], Std=Float64[], Min=Float64[],
                    p20=Float64[], p40=Float64[], p60=Float64[], p80=Float64[],
                    Max=Float64[], N=Int[])
    for c in cols
        nonmissingtype(eltype(sub[!, c])) <: Real || continue
        data = collect(skipmissing(sub[!, c]))
        isempty(data) && continue
        qs = quantile(data, [0.2, 0.4, 0.6, 0.8])
        push!(out, (c, mean(data), std(data), minimum(data), qs..., maximum(data), length(data)))
    end
    return out
end

# Rounds before printing, so it works with PrettyTables v2 and v3
function show_summary(s::DataFrame; digits::Int=3)
    t = copy(s)
    for c in names(t)
        eltype(t[!, c]) <: AbstractFloat && (t[!, c] = round.(t[!, c]; digits=digits))
    end
    pretty_table(t)
end


# -----------------------------------------------------------------------------
# 5. Panel construction
# -----------------------------------------------------------------------------
struct FullyAsymmetricOptimizedPanelData
    individuals::Vector{Int}
    n_individuals::Int
    n_obs::Int
    n_topics::Int
    n_day::Int
    n_c_t::Int                      # topic-day combinations
    n_i_t::Int                      # user-day combinations
    day::Vector{Int}

    # Flat arrays
    individual_indices::Vector{UnitRange{Int}}
    W_flat::Vector{Int}
    W_1_flat::Vector{Int}           # previous action; 0 at a user's first obs
    has_prev_flat::BitVector        # false at a user's first obs
    Z_flat::Vector{Int}
    Y_flat::Vector{Float64}
    lg1_flat::Vector{Int}
    lg2_flat::Vector{Int}
    Y_retweet_flat::Matrix{Float64}

    # Covariate matrices
    X_outcome_flat::Matrix{Float64}
    X_transition_tweet_flat::Matrix{Float64}
    X_transition_retweet_flat::Matrix{Float64}
    X_treatment_tweet_flat::Matrix{Float64}
    X_treatment_retweet_flat::Matrix{Float64}

    # Precomputed indices
    transition_indices::Dict{Tuple{Int,Int}, Vector{Int}}
    treatment_indices::Dict{Tuple{Int,Int}, Vector{Int}}
    outcome_indices::Dict{Int, Vector{Int}}
    c_t_indices::Vector{Int}
    i_t_indices::Vector{Int}
    tweet_obs_by_it::Vector{Vector{Int}}
    retweet_obs_by_it::Vector{Vector{Int}}
    ct_obs_indices::Vector{Vector{Int}}
    it_obs_indices::Vector{Vector{Int}}

    # Column names
    outcome_cols::Vector{Symbol}
    trans_tweet_cols::Vector{Symbol}
    trans_retweet_cols::Vector{Symbol}
    treat_tweet_cols::Vector{Symbol}
    treat_retweet_cols::Vector{Symbol}
    Y_retweet_flat_cols::Vector{Symbol}
    variable_sets::Dict{Symbol, Vector{Symbol}}
    normalization_cols::Dict{Symbol, Any}

    # Dimensions
    k_outcome::Int
    k_transition_tweet::Int
    k_transition_retweet::Int
    k_treatment_tweet::Int
    k_treatment_retweet::Int
    k_retweet_char::Int
    n_G::Int
end

# Build a Float64 design matrix with clear errors for absent columns / missings
function design_matrix(df::DataFrame, cols::Vector{Symbol}; name::AbstractString="")
    absent = setdiff(cols, propertynames(df))
    isempty(absent) || error("prepare_data [$name]: columns not in df: $(absent)")
    M = Matrix(select(df, cols))
    any(ismissing, M) && error("prepare_data [$name]: missing values in design columns")
    return Matrix{Float64}(M)
end

function prepare_data(df::DataFrame; true_params=Dict(),
                      lagged_outcome_in_tweet_models::Bool=false)
    # pick up the simulator's setting automatically
    if true_params isa AbstractDict && get(true_params, "lagged_outcome_in_tweet_models", false) == true
        lagged_outcome_in_tweet_models = true
    end

    sort!(df, [:individual_id, :i_obs_number])
    individual_indices = build_ranges_sorted(df.individual_id)
    n_individuals = length(individual_indices)
    individuals   = [df.individual_id[first(r)] for r in individual_indices]
    n_obs    = nrow(df)
    n_topics = length(unique(df.topic))
    n_day    = length(unique(df.day))
    day      = Vector{Int}(df.day)

    println("Preparing panel for estimation...")

    ids = df.individual_id
    has_prev_flat = BitVector([t > 1 && ids[t] == ids[t-1] for t in 1:n_obs])

    W_flat   = Vector{Int}(df.W_t)
    W_1_flat = Vector{Int}(coalesce.(df.W_t_1, 0))
    Z_flat   = Vector{Int}(df.Z_t)
    Y_flat   = Vector{Float64}(df.Y)
    lg1_flat = Vector{Int}(df.g1)
    lg2_flat = Vector{Int}(df.g2)

    spec = model_columns(; lagged_outcome_in_tweet_models)
    variable_sets      = spec.variable_sets
    outcome_cols       = spec.outcome
    trans_tweet_cols   = spec.trans_tweet
    trans_retweet_cols = spec.trans_retweet
    treat_tweet_cols   = spec.treat_tweet
    treat_retweet_cols = spec.treat_retweet
    Y_retweet_flat_cols = spec.ychar

    X_outcome_flat            = design_matrix(df, outcome_cols;       name="outcome")
    X_transition_tweet_flat   = design_matrix(df, trans_tweet_cols;   name="trans_tweet")
    X_transition_retweet_flat = design_matrix(df, trans_retweet_cols; name="trans_retweet")
    X_treatment_tweet_flat    = design_matrix(df, treat_tweet_cols;   name="treat_tweet")
    X_treatment_retweet_flat  = design_matrix(df, treat_retweet_cols; name="treat_retweet")
    Y_retweet_flat            = design_matrix(df, Y_retweet_flat_cols; name="Y_retweet")

    k_outcome            = size(X_outcome_flat, 2)
    k_transition_tweet   = size(X_transition_tweet_flat, 2)
    k_transition_retweet = size(X_transition_retweet_flat, 2)
    k_treatment_tweet    = size(X_treatment_tweet_flat, 2)
    k_treatment_retweet  = size(X_treatment_retweet_flat, 2)
    k_retweet_char       = size(Y_retweet_flat, 2)

    # ---------------- topic-day / user-day indexing ----------------
    c_t_dict = Dict{Tuple{Int,Int},Int}()
    i_t_dict = Dict{Tuple{Int,Int},Int}()
    c_t_indices = Vector{Int}(undef, n_obs)
    i_t_indices = Vector{Int}(undef, n_obs)
    tweet_obs_by_it   = Vector{Vector{Int}}()
    retweet_obs_by_it = Vector{Vector{Int}}()
    ct_obs_indices    = Vector{Vector{Int}}()
    it_obs_indices    = Vector{Vector{Int}}()
    n_c_t = 0
    n_i_t = 0

    @inbounds for t in 1:n_obs
        c_t_key = (df.topic[t], df.day[t])
        i_t_key = (df.individual_id[t], df.day[t])

        if !haskey(c_t_dict, c_t_key)
            n_c_t += 1
            c_t_dict[c_t_key] = n_c_t
            push!(ct_obs_indices, Int[])
        end
        c_t = c_t_dict[c_t_key]
        c_t_indices[t] = c_t

        if !haskey(i_t_dict, i_t_key)
            n_i_t += 1
            i_t_dict[i_t_key] = n_i_t
            push!(it_obs_indices, Int[])
            push!(tweet_obs_by_it, Int[])
            push!(retweet_obs_by_it, Int[])
        end
        i_t = i_t_dict[i_t_key]
        i_t_indices[t] = i_t

        # outcome rows (W == 0)
        if W_flat[t] == 0
            push!(ct_obs_indices[c_t], t)
            push!(it_obs_indices[i_t], t)
        end

        # transition/treatment rows: previous post must be the SAME user's
        if has_prev_flat[t]
            if W_flat[t-1] == 0
                push!(tweet_obs_by_it[i_t], t)
            else
                push!(retweet_obs_by_it[i_t], t)
            end
        end
    end

    # ---------------- normalization lists (absent columns are skipped by
    #                  normalize_variables!, so real-data lists can stay) --------
    normalization_cols = Dict{Symbol,Any}()

    generic_vars = [:X_log_lagged_daily_followers_count, :X_log_follower_to_following_ratio,
                    :X_log_posts_past_14d_excl_t, :X_log_avg_likes_TWEETs_past_14d_excl_t,
                    :X_log_content_variety_past_14d, :X_log_follower_impressions,
                    :X_log_time_since_last_post]

    colnames = names(df)
    hinge(pfx) = Symbol.(filter(c -> occursin(pfx, c), colnames))

    normalization_cols[:beta_cols] = unique([
        :X_log_length_CURRENT_chain, :X_log_length_PREVIOUS_chain,
        :X_log_length_CURRENT_chain_sq, :X_log_length_PREVIOUS_chain_sq,
        :X_log_length_CURRENT_x_length_PREV, :X_log_length_CURRENT_sq_x_length_PREV,
        :X_log_length_CURRENT_x_length_PREV_sq, :X_log_length_CURRENT_sq_x_length_PREV_sq,
        hinge("X_log_length_CURRENT_chain_hinge_")...,
        hinge("X_log_length_PREVIOUS_chain_hinge_")...,
        :X_log_average_like_count_CURRENT_chain, :X_log_average_like_count_PREVIOUS_chain,
        :X_log_length_CURRENT_x_average_like_count_PREV,
        variable_sets[:retweet_chain_char]...,
        generic_vars...,
        :X_log_quote_popularity, :X_quote_similarity,
        :X_log_hashtag_count, :X_log_mention_count, :X_log_emoji_count, :X_log_ad_count,
        :X_log_media_count, :X_log_url_count,
    ])

    lagged_block = unique([
        :X_lag_log_length_CURRENT_chain, :X_lag_log_length_PREVIOUS_chain,
        :X_lag_log_length_CURRENT_chain_sq, :X_lag_log_length_PREVIOUS_chain_sq,
        :X_lag_log_length_CURRENT_x_length_PREV, :X_lag_log_length_CURRENT_sq_x_length_PREV,
        :X_lag_log_length_CURRENT_x_length_PREV_sq, :X_lag_log_length_CURRENT_sq_x_length_PREV_sq,
        hinge("X_lag_log_length_CURRENT_chain_hinge_")...,
        hinge("X_lag_log_length_PREVIOUS_chain_hinge_")...,
        :X_lag_log_average_like_count_CURRENT_chain, :X_lag_log_average_like_count_PREVIOUS_chain,
        :X_lag_log_length_CURRENT_x_average_like_count_PREV,
        :X_dummy_length_CURRENT_x_average_like_count_PREV,
        variable_sets[:retweet_chain_char]...,
        generic_vars...,
    ])
    normalization_cols[:gamma_tweet_cols]   = copy(lagged_block)
    normalization_cols[:gamma_retweet_cols] = copy(lagged_block)
    normalization_cols[:alpha_tweet_cols]   = copy(lagged_block)
    normalization_cols[:alpha_retweet_cols] = copy(lagged_block)

    # ---------------- stratum-based index containers ----------------
    transition_indices = Dict{Tuple{Int,Int}, Vector{Int}}()
    treatment_indices  = Dict{Tuple{Int,Int}, Vector{Int}}()
    outcome_indices    = Dict{Int, Vector{Int}}()
    for w in 0:1, stratum in 0:3
        transition_indices[(w, stratum)] = Int[]
    end
    for stratum in 0:3
        treatment_indices[(stratum, 1)] = Int[]
        outcome_indices[stratum] = Int[]
    end

    n_G = 4

    return FullyAsymmetricOptimizedPanelData(
        individuals, n_individuals, n_obs, n_topics, n_day, n_c_t, n_i_t, day,
        individual_indices, W_flat, W_1_flat, has_prev_flat, Z_flat, Y_flat,
        lg1_flat, lg2_flat, Y_retweet_flat,
        X_outcome_flat, X_transition_tweet_flat, X_transition_retweet_flat,
        X_treatment_tweet_flat, X_treatment_retweet_flat,
        transition_indices, treatment_indices, outcome_indices,
        c_t_indices, i_t_indices,
        tweet_obs_by_it, retweet_obs_by_it, ct_obs_indices, it_obs_indices,
        outcome_cols, trans_tweet_cols, trans_retweet_cols, treat_tweet_cols, treat_retweet_cols,
        Y_retweet_flat_cols, variable_sets, normalization_cols,
        k_outcome, k_transition_tweet, k_transition_retweet,
        k_treatment_tweet, k_treatment_retweet, k_retweet_char, n_G,
    )
end

# -----------------------------------------------------------------------------
# 6. Expected retweet characteristics given stratum probabilities p
# -----------------------------------------------------------------------------
"""
    ychar_expectation(mu_R, pre, k_R, p; override, raw_syms, Sigma_R=nothing)

`pre` maps characteristic names to column indices (property access, e.g. a
NamedTuple); names that `pre` doesn't have are ignored. Characteristics in
`raw_syms` are averaged as is. The others are treated as log1p-scale and mapped
back with expm1. If `Sigma_R` (n_G × k_R × k_R) is given, the lognormal
correction E[expm1(Y)] = exp(μ + σ²/2) - 1 is applied. Otherwise it plugs in the
mean (the old behaviour).
"""
function ychar_expectation(mu_R, pre, k_R::Int, p::AbstractVector{<:Real};
                           override::NamedTuple=NamedTuple(),
                           raw_syms=(:Y_similarity_score_past_14d, :Y_bio_similarity, :Y_trend_intensity),
                           Sigma_R=nothing)
    n_G = size(mu_R, 1)
    @assert length(p) == n_G
    known = (:Y_log_ratio_retweet_popularity, :Y_similarity_score_past_14d,
             :Y_bio_similarity, :Y_trend_intensity)
    idxmap = Dict{Symbol,Int}(s => Int(getproperty(pre, s)) for s in known if hasproperty(pre, s))

    ov_by_idx = Dict{Int,Float64}()
    for (sym, val) in pairs(override)
        haskey(idxmap, sym) || error("Unknown override symbol: $(sym)")
        ov_by_idx[idxmap[sym]] = Float64(val)
    end
    rawJ = Set(idxmap[s] for s in raw_syms if haskey(idxmap, s))

    ychar = zeros(k_R)
    @inbounds for j in 1:k_R
        if haskey(ov_by_idx, j)
            ychar[j] = ov_by_idx[j]
            continue
        end
        acc = 0.0
        for g in 1:n_G
            m = mu_R[g, j]
            if j in rawJ
                acc += p[g] * m
            else
                v = Sigma_R === nothing ? 0.0 : Sigma_R[g, j, j]
                acc += p[g] * max(expm1(m + v / 2), 0.0)
            end
        end
        ychar[j] = acc
    end
    return ychar
end

#main gibbs sampling

const STDN = Normal()
const P_EPS = 1e-12
const INV_SQRT2 = inv(sqrt(2.0))
const LOG2PI    = log(2π)
if !isdefined(Main, :CKPT_RE)
    const CKPT_RE = r"checkpoint_iter_(\d+)\.jld2$"
end
"""
A block spec that knows WHICH columns were standardized and WHERE they sit in the
model's design matrix (by index), so we can (in)vert transforms robustly.
- intercept_idx: 1-based column index of the intercept in the design.
- slope_idx:     indices (in design order) of the standardized predictors only.
- μ, σ:          the μ/σ vectors aligned to slope_idx (one entry per standardized predictor).
"""
struct NormBlockSpec
    intercept_idx::Int
    slope_idx::Vector{Int}
    μ::Vector{Float64}
    σ::Vector{Float64}
end


# Small workspace to avoid tiny allocations in inner loops
mutable struct HBRegWS
    XtX::Matrix{Float64}
    Xty::Vector{Float64}
    z::Vector{Float64}
end

struct NIWPrior
    m0::Vector{Float64}   # k_R
    κ0::Float64
    ν0::Int
    S0::Matrix{Float64}   # k_R×k_R
end


struct StdStats
    μ::Dict{Symbol,Float64}
    σ::Dict{Symbol,Float64}
end

#  adaptation info structure and acceptance rate tracking
# mutable struct AdaptationInfo
#     acceptance_rate::Float64
#     scale::Float64
#     acceptances::Vector{Bool}
#     recent_ll::Vector{Float64}
#     n_attempts::Int
#     n_accepted::Int
    
#     function AdaptationInfo()
#         new(0.3, 0.01, Bool[], Float64[], 0, 0)  # Start with very small scale
#     end
# end
mutable struct AdaptationInfo
    scale::Float64
    n_attempts::Int
    n_accepted::Int
    acceptance_rate::Float64
    acceptances::Vector{Bool}
    recent_ll::Vector{Float64}
    misc::Dict{Symbol,Any}
    function AdaptationInfo()
        new(0.05, 0, 0, 0.0, Bool[], Float64[], Dict{Symbol,Any}())
    end
end


mutable struct GibbsCheckpoint
    iteration::Int
    draws                # deep copy so file is self-contained
    g_star_flat::Vector{Int}
    adaptation_dict
    adaptation_dict_re::Dict{Tuple{Symbol,Int},AdaptationInfo}
    convergence_history::Vector{Any}
    func_times::Dict{Symbol,Float64}
    base_seed::Int
    start_time::Float64          # when the very first iteration started
    total_elapsed::Float64       # wall-clock seconds spent so far

    function GibbsCheckpoint(iter, draws, gsf, ad, ad_re, conv, ft, base_seed,
                             start_time, total_elapsed)
        new(iter,
            deepcopy(draws),                # deep copy so file is self-contained
            copy(gsf),
            deepcopy(ad),
            deepcopy(ad_re),
            copy(conv),
            copy(ft),
            base_seed,
            start_time,
            total_elapsed)
    end
end
############################################################################################
#########################            helper functions            ###########################
############################################################################################


#============================================================#
#==================== Reporting/Saving ======================#
#============================================================#


# diagnostics
# What “good” might look like
# R̂ ≤ 1.01 (definitely ≤ 1.05).
# ESS_bulk ≥ 400 (rule-of-thumb minimum; 1000+ preferred) for a stable mean.
# MCSE / sd ≤ 0.05. 
function single_chain_diagnostics(chain_list)
    n_iter = length(chain_list[1])          # iterations per chain
    m      = length(chain_list)             # number of chains  (=5)
    
    data   = hcat(chain_list...)            # n_iter × m matrix
    chn    = Chains(reshape(data, n_iter, 1, m), [:ATE])   # (iter, param, chain)    n  = length(ATE_chain)
    # chn = Chains(reshape(ATE_chain, n, 1, 1), [:ATE])  # (iter, param, chain)
    
    describe(chn)        # mean, std, quantiles
    stats_tbl = summarystats(chn)   # two ChainDataFrame objects
    # display(stats_tbl)
    # println("\n")
    # display(quants_tbl)
    ratio =             stats_tbl[:,:mcse][1]/stats_tbl[:,:std][1]

    println("\n\n MCSE/STD: $(ratio)")
    println("\n\n\n")
    p1 = autocorplot(chn, :ATE; maxlag=100)
    p2 = plot(chn, vars=[:ATE], seriestype=:traceplot)  # restrict to ATE if chain has many params
    p3 = density(chn, :ATE)
    plot(p1, p2, p3; layout=(1,3), size=(900,200))
end

# =============================================================================
#  Parameter-recovery / coverage report
#
#  FIXES (coverage check):
#   1. Coverage used only the current 500-draw chunk, including burn-in draws, so the
#      "95%" intervals were built from a handful of highly autocorrelated draws.
#      After burn-in it now uses ALL saved post-burn draws; during burn-in the table
#      is labelled as not meaningful.
#   2. Each parameter now reports ESS and split-R̂. Intervals from chains with
#      ESS < COVERAGE_MIN_ESS or R̂ > COVERAGE_MAX_RHAT are flagged "?" and kept out of
#      the coverage rate (their interval is too narrow to mean 95%).
#   3. A missing or mismatched true value used to become 0.0 silently and count as a
#      miss. Such parameters are now skipped and listed.
#   4. The summary used only the `var_count` columns that were printed. Coverage now
#      uses every parameter; `var_count` only limits what is printed.
#   5. The overall rate was an unweighted mean of group rates; it is now pooled over
#      parameters, and groups print in a fixed order.
# =============================================================================
const COVERAGE_MIN_ESS  = 100.0
const COVERAGE_MAX_RHAT = 1.05
const LIGHT_DRAW_KEYS = [:alpha_tweet, :alpha_retweet, :gamma_tweet, :gamma_retweet, :beta,
                         :sigma_y, :mu_R, :Sigma_R,
                         :sigma_y_c_t, :sigma_y_i_t, :sigma_w_i_t_tweet, :sigma_w_i_t_retweet,
                         :sigma_s_i_t_tweet, :sigma_s_i_t_retweet]

# Batch-means effective sample size (O(n); good enough to flag poor mixing)
function _batch_means_ess(x::AbstractVector{<:Real})
    n = length(x)
    n < 20 && return float(n)
    b  = max(1, floor(Int, sqrt(n)))
    nb = div(n, b)
    nb < 2 && return float(n)
    v = var(x)
    v <= 0 && return float(n)
    bm = [mean(@view x[(i-1)*b+1:i*b]) for i in 1:nb]
    σ2_bm = b * var(bm)
    σ2_bm <= 0 && return float(n)
    return clamp(n * v / σ2_bm, 1.0, float(n))
end

# Split-R̂ from one chain (first half vs second half)
function _split_rhat(x::AbstractVector{<:Real})
    n = length(x)
    n < 8 && return NaN
    h = div(n, 2)
    a = @view x[1:h]; c = @view x[h+1:2h]
    m1, m2 = mean(a), mean(c)
    W = (var(a) + var(c)) / 2
    W <= 0 && return 1.0
    m̄ = (m1 + m2) / 2
    B = h * ((m1 - m̄)^2 + (m2 - m̄)^2)          # h/(m-1)·Σ(m_j - m̄)² with m = 2
    return sqrt(((h - 1) / h * W + B / h) / W)
end

# True value at a draw index; `missing` if absent or the shapes don't match
function _true_at(tp, idx::Tuple)
    if tp isa Number
        return (isempty(idx) || idx == (1,)) ? Float64(tp) : missing
    elseif tp isa AbstractArray
        (ndims(tp) == length(idx) && checkbounds(Bool, tp, idx...)) || return missing
        v = tp[idx...]
        return v isa Real ? Float64(v) : missing
    end
    return missing
end

# ---------------------------------------------------------------------------
# FIX (BoundsError "attempt to access 31500×… at index [15001:32000, …]"):
# saved chunks were concatenated per parameter without checking that every
# parameter has the same chunks. If one parameter had a chunk the others did
# not (e.g. a checkpoint interrupted part-way, or a resume), the arrays had
# different lengths. Chunks are now matched by chunk NUMBER across parameters,
# and each row carries its global iteration, so burn-in is cut by iteration.
# ---------------------------------------------------------------------------
_rows(A::AbstractArray, idx) = A[idx, ntuple(_ -> Colon(), ndims(A) - 1)...]

function _chunk_files_by_key(ckpt_dir::AbstractString, which_keys)
    chunk_dir = joinpath(ckpt_dir, "draw_chunks")
    out = Dict{Symbol,Dict{Int,String}}()
    isdir(chunk_dir) || return out
    for f in readdir(chunk_dir; join=true)
        m = match(r"^(.*)_chunk(\d+)\.jld2$", basename(f))
        m === nothing && continue
        k = Symbol(m.captures[1])
        k in which_keys || continue
        get!(out, k, Dict{Int,String}())[parse(Int, m.captures[2])] = f
    end
    return out
end

"""
    load_aligned_draws(ckpt_dir, chunk_size; which_keys, current, current_chunk) -> (draws, iters)

Loads the saved draw chunks, keeping only chunk numbers saved for EVERY parameter
(warns about the others), and optionally appends the filled rows of the current,
in-memory chunk `current` (chunk number `current_chunk`). `iters[r]` is the global
iteration of row r.
"""
function load_aligned_draws(ckpt_dir::AbstractString, chunk_size::Int;
                            which_keys = LIGHT_DRAW_KEYS,
                            current::Union{Nothing,AbstractDict} = nothing,
                            current_chunk::Union{Nothing,Int} = nothing)
    byk  = _chunk_files_by_key(ckpt_dir, which_keys)
    keys_used = [k for k in which_keys if haskey(byk, k) || (current !== nothing && haskey(current, k))]
    isempty(keys_used) && return Dict{Symbol,Any}(), Int[]

    sets   = Dict(k => (haskey(byk, k) ? Set{Int}(keys(byk[k])) : Set{Int}()) for k in keys_used)
    allc   = union(Set{Int}(), values(sets)...)
    common = copy(allc)
    for s in values(sets)
        intersect!(common, s)
    end
    for k in keys_used
        missing_c = setdiff(allc, sets[k])
        isempty(missing_c) || @warn "Draw chunks $(sort(collect(missing_c))) are missing for :$(k); using only chunks saved for every parameter"
    end
    current_chunk !== nothing && delete!(common, current_chunk)   # the in-memory copy is newer
    chunks = sort(collect(common))

    parts = Dict(k => Array[] for k in keys_used)
    iters = Int[]
    for c in chunks
        nrows = -1
        for k in keys_used
            A = Array(JLD2.load(byk[k][c], String(k)))
            nrows < 0 && (nrows = size(A, 1))
            size(A, 1) == nrows || error("chunk $(c): :$(k) has $(size(A,1)) rows, expected $(nrows)")
            push!(parts[k], A)
        end
        append!(iters, (c - 1) * chunk_size .+ (1:nrows))
    end
    if current !== nothing && current_chunk !== nothing
        nrows = size(current[first(keys_used)], 1)
        for k in keys_used
            haskey(current, k) || error("current chunk has no :$(k)")
            A = Array(current[k])
            size(A, 1) == nrows || error("current chunk: :$(k) has $(size(A,1)) rows, expected $(nrows)")
            push!(parts[k], A)
        end
        append!(iters, (current_chunk - 1) * chunk_size .+ (1:nrows))
    end
    D = Dict{Symbol,Any}(k => reduce(vcat, parts[k]) for k in keys_used if !isempty(parts[k]))
    return D, iters
end

function compare_draws_chunked(draws, df, iter;
                               ckpt_dir,
                               burn::Int=0,
                               true_params=Dict(), var_count=3, normalization_cols=Dict(), all_draws=false, chunk_size,
                               beta_spec=nothing,
                               gamma_tweet_spec=nothing,
                               gamma_retweet_spec=nothing,
                               alpha_tweet_spec=nothing,
                               alpha_retweet_spec=nothing)
    s = iter
    if all_draws || s > burn
        # all saved chunks (+ the filled rows of the current, not-yet-saved chunk)
        cur = nothing; cc = nothing
        if !all_draws
            filled = row_for(s, chunk_size)
            cc  = cld(s, chunk_size)
            cur = Dict{Symbol,Any}(k => copy(_front_slice(draws[k], filled))
                                   for k in LIGHT_DRAW_KEYS if haskey(draws, k))
        end
        Dall, its = load_aligned_draws(ckpt_dir, chunk_size; current=cur, current_chunk=cc)
        keep = findall(>(burn), its)
        if length(keep) < 2
            println("\n(no post burn-in draws available yet)")
            return
        end
        D = Dict{Symbol,Any}(k => _rows(v, keep) for (k, v) in Dall)
        n = length(keep)
        b = 0
        note = "post burn-in iterations $(its[keep[1]])–$(its[keep[end]]) ($(n) draws)"
    else
        D = draws
        n = row_for(s, chunk_size)
        b = 0
        note = "BURN-IN (iteration $s ≤ $burn), current chunk only — coverage NOT meaningful yet"
    end
    n < 2 && return
    compare_draws(D, df, n;
                  burn=b, note=note,
                  true_params=true_params, var_count=var_count,
                  normalization_cols=normalization_cols,
                  beta_spec=beta_spec,
                  gamma_tweet_spec=gamma_tweet_spec,
                  gamma_retweet_spec=gamma_retweet_spec,
                  alpha_tweet_spec=alpha_tweet_spec,
                  alpha_retweet_spec=alpha_retweet_spec)
end

function compare_draws(
    draws, df, iter;
    burn::Int=0,
    note::AbstractString="",
    true_params::AbstractDict=Dict(),
    var_count::Union{Nothing,Int}=nothing,
    normalization_cols::AbstractDict=Dict(),
    beta_spec::Union{NormBlockSpec,Nothing}=nothing,
    gamma_tweet_spec::Union{NormBlockSpec,Nothing}=nothing,
    gamma_retweet_spec::Union{NormBlockSpec,Nothing}=nothing,
    alpha_tweet_spec::Union{NormBlockSpec,Nothing}=nothing,
    alpha_retweet_spec::Union{NormBlockSpec,Nothing}=nothing
)
    println("\nParameter Recovery Analysis" * (isempty(note) ? "" : "  [$note]") * "\n" * "="^100)
    if isempty(true_params)
        println("  (no true_params passed — nothing to compare)")
        return nothing
    end

    n_iter_total = maximum(size(A,1) for A in values(draws) if A isa AbstractArray)
    @assert 0 ≤ burn < iter ≤ n_iter_total "burn/iter must satisfy 0 ≤ burn < iter ≤ $n_iter_total"
    sel = (burn+1):iter
    do_invert = !isempty(normalization_cols)

    spec_of = Dict(
        :beta           => beta_spec,
        :gamma_tweet    => gamma_tweet_spec,
        :gamma_retweet  => gamma_retweet_spec,
        :alpha_tweet    => alpha_tweet_spec,
        :alpha_retweet  => alpha_retweet_spec
    )

    rows = NamedTuple[]
    no_truth = String[]

    for key in sort(collect(keys(draws)); by=String)
        occursin("effects", String(key)) && continue
        arr = draws[key]
        arr isa AbstractArray || continue
        if !haskey(true_params, String(key))
            push!(no_truth, String(key)); continue
        end
        tp   = true_params[String(key)]
        spec = get(spec_of, key, nothing)
        nd   = ndims(arr)

        blocks = Tuple{Tuple,Matrix{Float64}}[]
        if nd == 1
            push!(blocks, ((), reshape(Float64.(arr[sel]), :, 1)))
        else
            for I in CartesianIndices(size(arr)[2:end-1])
                B = Matrix{Float64}(arr[sel, Tuple(I)..., :])      # n × P copy
                if spec !== nothing && do_invert
                    _assert_spec_compatible(B, spec)
                    inverse_transform_block_from_stdscale!(B, spec)   # back to the raw-X scale
                end
                push!(blocks, (Tuple(I), B))
            end
        end

        for (lead, B) in blocks
            for j in 1:size(B, 2)
                idx = nd == 1 ? () : (lead..., j)
                tv  = _true_at(tp, idx)
                if tv === missing
                    push!(no_truth, "$(key)$(isempty(idx) ? "" : collect(idx))"); continue
                end
                x  = @view B[:, j]
                m  = mean(x); sd = std(x)
                lo, hi = quantile(x, (0.025, 0.975))
                ess  = _batch_means_ess(x)
                rhat = _split_rhat(x)
                reliable = ess >= COVERAGE_MIN_ESS && (isnan(rhat) || rhat <= COVERAGE_MAX_RHAT)
                push!(rows, (; key=key, idx=idx, j=j, tv=tv, m=m, lo=lo, hi=hi,
                             covered = lo <= tv <= hi, bias = m - tv,
                             z = sd > 0 ? (m - tv) / sd : NaN,
                             ess=ess, rhat=rhat, reliable=reliable))
            end
        end
    end

    # ---- per-parameter table (printing limited by var_count; stats use everything) ----
    fmt_idx(r) = isempty(r.idx) ? "" : "[" * join(r.idx .- 1, ",") * "]"   # 0-based like before
    groups = unique(r.key for r in rows)
    summary = Tuple{String,Int,Int,Int,Float64,Float64}[]
    for gkey in groups
        R = [r for r in rows if r.key == gkey]
        println("\n", uppercase(String(gkey)), " PARAMETERS")
        println("-"^100)
        @printf("%-24s %9s %9s %21s %5s %8s %6s %7s %6s\n",
                "Parameter", "True", "Mean", "95% CI", "Cov", "Bias", "z", "ESS", "R̂")
        for r in R
            (var_count === nothing || r.j <= var_count || isempty(r.idx)) || continue
            flag = r.reliable ? (r.covered ? "✓" : "✗") : "?"
            @printf("%-24s %9.4f %9.4f [%9.4f,%9.4f] %5s %8.4f %6.1f %7.0f %6.3f\n",
                    "$(gkey)$(fmt_idx(r))", r.tv, r.m, r.lo, r.hi, flag, r.bias, r.z, r.ess, r.rhat)
        end
        Rr   = [r for r in R if r.reliable]
        covr = isempty(Rr) ? NaN : mean(r.covered for r in Rr)
        cova = mean(r.covered for r in R)
        mab  = mean(abs(r.bias) for r in R)
        push!(summary, (String(gkey), length(R), length(Rr), count(r -> r.covered, Rr), covr, mab))
        @printf("%s: coverage %s of %d well-mixed (%d not yet mixed: ESS<%.0f or R̂>%.2f); all-draws coverage %.1f%%; mean |bias| %.4f\n",
                uppercase(String(gkey)),
                isnan(covr) ? "n/a" : @sprintf("%.1f%%", 100covr), length(Rr),
                length(R) - length(Rr), COVERAGE_MIN_ESS, COVERAGE_MAX_RHAT, 100cova, mab)
    end

    # ---- overall (pooled over parameters) ----
    println("\n" * "="^100)
    println("OVERALL PARAMETER RECOVERY SUMMARY" * (isempty(note) ? "" : "  [$note]"))
    println("="^100)
    @printf("%-24s %8s %12s %14s %12s\n", "Parameter group", "n", "well-mixed", "coverage*", "mean |bias|")
    println("-"^100)
    for (g, n, nr, nc, covr, mab) in summary
        @printf("%-24s %8d %12d %14s %12.4f\n", g, n, nr, isnan(covr) ? "n/a" : @sprintf("%.1f%%", 100covr), mab)
    end
    Rr = [r for r in rows if r.reliable]
    println("-"^100)
    @printf("%-24s %8d %12d %14s %12.4f\n", "OVERALL", length(rows), length(Rr),
            isempty(Rr) ? "n/a" : @sprintf("%.1f%%", 100 * mean(r.covered for r in Rr)),
            isempty(rows) ? NaN : mean(abs(r.bias) for r in rows))
    println("* coverage among well-mixed parameters only (nominal 95%). \"?\" = interval not trustworthy yet.")
    isempty(no_truth) || println("No true value (skipped): ", join(unique(no_truth), ", "))
    return rows
end


checkpoint_file(dir::AbstractString, iter::Integer) =
    joinpath(dir, "checkpoint_iter_$(iter).jld2")


checkpoint_metafile(dir::AbstractString, iter::Integer) =
    joinpath(dir, "checkpoint_meta_iter_$(iter).jld2")


# Helper: remove older checkpoint files matching a pattern with a single (\d+) capture
# `protect`, if given as (lo, hi), keeps ANY file whose captured number falls in that
# inclusive range, regardless of keep_last -- used to always keep RE draw chunks that
# fall in the post-burn window (e.g. iterations/chunks 15k-20k).
function _cleanup_pattern!(checkpoint_dir::AbstractString, pat::Regex;
                           current_iter::Int, keep_last::Int,
                           protect::Union{Nothing,Tuple{Int,Int}} = nothing)
    isdir(checkpoint_dir) || return
    files = Tuple{String,Int}[]
    for f in readdir(checkpoint_dir)
        if (m = match(pat, f)) !== nothing
            it = parse(Int, m.captures[1])
            it <= current_iter && push!(files, (joinpath(checkpoint_dir,f), it))
        end
    end
    sort!(files, by = x -> x[2], rev = true)
    for (fp, it) in files[keep_last+1:(end)]
        if protect !== nothing && protect[1] <= it <= protect[2]
            continue   # inside the protected (e.g. post-burn) range -- never delete
        end
        try rm(fp); catch; end
    end
    return
end

# Main: call helper for all of your checkpoint artifact patterns
# `chunk_size` and `protect_iter_range=(lo,hi)` let you always keep the RE draw
# chunks covering an iteration window (e.g. the post-burn draws, iter 15k-20k)
# instead of only ever keeping the last `keep_last` chunks.
function cleanup_old_checkpoints(checkpoint_dir::AbstractString;
                                 current_iter::Int,
                                 keep_last::Int = 1,
                                 chunk_size::Int = 500,
                                 protect_iter_range::Union{Nothing,Tuple{Int,Int}} = nothing)
    # List any additional patterns here; each must capture the iteration with (\d+)
    patterns = Regex[
        r"checkpoint_meta_iter(\d+)\.jld2$",
    ]
    for pat in patterns
        _cleanup_pattern!(checkpoint_dir, pat; current_iter=current_iter, keep_last=keep_last)
    end

    # RE (random-effects) draw chunks live in draw_chunks/ and are named
    # "<name>_chunk<chunk_num>.jld2" where chunk_num = div(iter, chunk_size).
    # Convert the protected iteration range into the matching chunk-number
    # range so e.g. protect_iter_range=(15000, 20000) keeps every RE chunk
    # from iteration 15k through 20k, instead of just the last 3 batches.
    protect_chunks = protect_iter_range === nothing ? nothing :
        (div(protect_iter_range[1], chunk_size), div(protect_iter_range[2], chunk_size))

    patterns = Regex[
        r"s_i_t_tweet_effects_chunk(\d+)\.jld2$",
        r"s_i_t_retweet_effects_chunk(\d+)\.jld2$",
        r"w_i_t_tweet_effects_chunk(\d+)\.jld2$",
        r"w_i_t_retweet_effects_chunk(\d+)\.jld2$",
        r"y_i_t_effects_chunk(\d+)\.jld2$",
        r"y_c_t_effects_chunk(\d+)\.jld2$",
    ]

    for pat in patterns
        _cleanup_pattern!(joinpath(checkpoint_dir, "draw_chunks"), pat; current_iter=current_iter, keep_last=keep_last, protect=protect_chunks)
    end

    
    return
end



function clean_adaptation_dict(d::Dict{Tuple{Symbol,Int},AdaptationInfo})
    Dict(k => begin
        v2 = AdaptationInfo()            # use your default constructor
        v2.acceptance_rate = v.acceptance_rate
        v2.scale           = v.scale
        v2.acceptances     = Bool[]      # drop history to save space
        v2.recent_ll       = Float64[]   # drop history to save space
        v2.n_attempts      = v.n_attempts
        v2.n_accepted      = v.n_accepted
        v2.misc            = copy(v.misc) # FIX: keep step size + frozen/warmup flags across resume
        v2
    end for (k,v) in d)
end



row_for(s::Int, chunk_size::Int) = ((s - 1) % chunk_size) + 1
prev_row_for(s::Int, chunk_size::Int) = max(row_for(s, chunk_size) - 1, 1)

_front_slice(A, len) = begin
    nd = ndims(A)
    nd == 1 && return @view A[1:len]
    nd == 2 && return @view A[1:len, :]
    nd == 3 && return @view A[1:len, :, :]
    nd == 4 && return @view A[1:len, :, :, :]
    error("Unsupported array with ndims=$(nd)")
end

"""
Carry the last row of the current chunk into row 1
so the sampler has a valid 'previous' state at the chunk boundary.
"""
function carry_forward_last_draw!(draws::Dict{Symbol,Any}, last_row::Int)
    for (k, arr) in draws
        nd = ndims(arr)
        if nd == 1
            arr[1] = arr[last_row]
        elseif nd == 2
            arr[1, :] .= arr[last_row, :]
        elseif nd == 3
            arr[1, :, :] .= arr[last_row, :, :]
        elseif nd == 4
            arr[1, :, :, :] .= arr[last_row, :, :, :]
        else
            error("Unsupported ndims=$(nd) for key $k")
        end
    end
end
function rebuffer_draws_to_chunk_size!(draws::Dict{Symbol,Any}, chunk_size::Int)
    for (k, arr) in draws
        T = eltype(arr)
        tail = size(arr)[2:end]
        nd = ndims(arr)
        if nd == 1
            last_row = arr[end]
            newA = Array{T}(undef, chunk_size)
            newA .= zero(T)               # <-- instead of 0.0
            newA[1] = last_row
        elseif nd == 2
            last_row = @view arr[end, :]
            newA = Array{T}(undef, (chunk_size, tail...))
            newA .= zero(T)
            @views newA[1, :] .= last_row
        elseif nd == 3
            last_row = @view arr[end, :, :]
            newA = Array{T}(undef, (chunk_size, tail...))
            newA .= zero(T)
            @views newA[1, :, :] .= last_row
        elseif nd == 4
            last_row = @view arr[end, :, :, :]
            newA = Array{T}(undef, (chunk_size, tail...))
            newA .= zero(T)
            @views newA[1, :, :, :] .= last_row
        else
            error("Unsupported ndims=$(nd) for key $k")
        end
        draws[k] = newA
    end
end


# function rebuffer_draws_to_chunk_size!(draws::Dict{Symbol,Any}, chunk_size::Int)
#     # Replace each array by a new array whose first dimension = chunk_size,
#     # keeping only the last row in position 1.
#     for (k, arr) in draws
#         T = eltype(arr)
#         tail = size(arr)[2:end]
#         nd = ndims(arr)
#         if nd == 1
#             last_row = arr[end]
#             newA = Array{T}(undef, chunk_size)
#             newA .= 0.0
#             newA[1] = last_row
#         elseif nd == 2
#             last_row = @view arr[end, :]
#             newA = Array{T}(undef, (chunk_size, tail...))
#             newA .= 0.0
#             @views newA[1, :] .= last_row
#         elseif nd == 3
#             last_row = @view arr[end, :, :]
#             newA = Array{T}(undef, (chunk_size, tail...))
#             newA .= 0.0
#             @views newA[1, :, :] .= last_row
#         elseif nd == 4
#             last_row = @view arr[end, :, :, :]
#             newA = Array{T}(undef, (chunk_size, tail...))
#             newA .= 0.0
#             @views newA[1, :, :, :] .= last_row
#         else
#             error("Unsupported ndims=$(nd) for key $k")
#         end
#         draws[k] = newA
#     end
# end

function write_checkpoint_chunked(ckpt_dir::String, draws::Dict{Symbol,Any}, iter::Int;
                                  g_star, adap, adap_re, conv_hist, times,
                                  base_seed::Int, start_time::Real, elapsed::Real,
                                  chunk_num::Int, chunk_size::Int)
    # FIX: draws are written FIRST and the meta file LAST, so an interrupted
    #      checkpoint never leaves a meta file pointing at an incomplete chunk.
    # 1) Draws (only the filled rows of this chunk; plain arrays, not views)
    filled = row_for(iter, chunk_size)
    chunk_dir = joinpath(ckpt_dir, "draw_chunks")
    mkpath(chunk_dir)
    for (k, arr) in draws
        fname = joinpath(chunk_dir, "$(k)_chunk$(chunk_num).jld2")
        A = Array(_front_slice(arr, filled))
        JLD2.jldopen(fname, "w"; compress=true) do f
            f[String(k)] = A
        end
    end

    # 2) Metadata (small)
    meta_path = joinpath(ckpt_dir, "checkpoint_meta_iter$(iter).jld2")
    mkpath(dirname(meta_path))
    ckpt = GibbsCheckpoint(iter, nothing, g_star, adap, adap_re,
                           conv_hist, times, base_seed,
                           start_time, elapsed)
    @save meta_path ckpt chunk_num chunk_size
    println("✅ Saved meta + chunk $(chunk_num) with $filled rows @ iter $iter")
    return true
end

function load_latest_checkpoint_chunked(ckpt_dir::String)
    if !isdir(ckpt_dir)
        return nothing
    end
    latest_iter, latest_file = 0, ""
    for f in readdir(ckpt_dir)
        if (m = match(r"checkpoint_meta_iter(\d+)\.jld2$", f)) !== nothing
            it = parse(Int, m.captures[1])
            if it > latest_iter
                latest_iter, latest_file = it, joinpath(ckpt_dir,f)
            end
        end
    end
    latest_iter == 0 && return nothing                 # none found
    # meta_files = filter(f -> occursin("checkpoint_meta_iter", f),
    #                     readdir(ckpt_dir; join=true))
    # isempty(meta_files) && return nothing

    # latest_file = last(sort(meta_files))
    # @load latest_file ckpt chunk_num chunk_size

    meta = JLD2.load(latest_file)
    for k in (:ckpt, :chunk_num, :chunk_size)
        haskey(meta, String(k)) || error("Meta file $(basename(latest_file)) missing key: $k")
    end
    ckpt       = meta["ckpt"]
    chunk_num  = meta["chunk_num"]
    chunk_size = meta["chunk_size"]


    # Load arrays from last chunk
    chunk_dir = joinpath(ckpt_dir, "draw_chunks")
    draws = Dict{Symbol,Any}()
    files = filter(f -> occursin("_chunk$(chunk_num).jld2", f),
                   readdir(chunk_dir; join=true))
    for file in files
        pname = Symbol(split(basename(file), "_chunk")[1])
        arr = JLD2.load(file, String(pname))
        draws[pname] = arr
    end

    ckpt.draws = draws
    return (ckpt=ckpt, chunk_size=chunk_size, chunk_num=chunk_num)
end

function load_all_draws(ckpt_dir::String; include_current::Union{Nothing,Dict{Symbol,Any}}=nothing,light=true)
    chunk_dir = joinpath(ckpt_dir, "draw_chunks")
    !isdir(chunk_dir) && return include_current === nothing ? Dict{Symbol,Any}() : deepcopy(include_current)
    necessary_keys = LIGHT_DRAW_KEYS   # FIX: now also Sigma_R and the RE σ's, so their recovery can be checked
    files = readdir(chunk_dir; join=true)
    bykey = Dict{Symbol, Vector{String}}()
    for f in files
        base = basename(f)
        occursin(r"_chunk\d+\.jld2$", base) || continue
        key = Symbol(split(base, "_chunk")[1])
        if light && !(key in necessary_keys)
            continue   # skip if not necessary
        end
        push!(get!(bykey, key, String[]), f)
    end

    # FIX: sort by the chunk NUMBER, not alphabetically ("chunk10" used to come before "chunk2")
    chunknum(f) = parse(Int, match(r"_chunk(\d+)\.jld2$", basename(f)).captures[1])

    all = Dict{Symbol,Any}()
    for (k, flist) in bykey
        parts = Vector{Array}()
        for f in sort(flist; by=chunknum)
            push!(parts, JLD2.load(f, String(k)))
        end
        if include_current !== nothing && haskey(include_current, k)
            push!(parts, include_current[k])
        end
        all[k] = vcat(parts...)
    end

    if include_current !== nothing
        for (k, v) in include_current
            haskey(all, k) || (all[k] = deepcopy(v))
        end
    end
    return all
end


function readjust_draws(
    raw_block::AbstractArray,  # e.g., view or Array like draws[:beta][sel, g+1, :]
    spec::Union{NormBlockSpec,Nothing}
)
    B_full = Array(raw_block)                       # ensure a mutable matrix M×p
    _assert_spec_compatible(B_full, spec)
    inverse_transform_block_from_stdscale!(B_full, spec)
    return B_full
end

@inline function readjust_draws_for_writing!(
        draws::Dict{Symbol,Any},  n_G::Int;
        beta_spec=nothing, gamma_tweet_spec=nothing, gamma_retweet_spec=nothing,
        alpha_tweet_spec=nothing, alpha_retweet_spec=nothing)

    # out = do_invert ? deepcopy(draws) : draws     # keep caller’s copy clean

    for g in 1:n_G
        draws[:beta][:, g, :]           .= readjust_draws(draws[:beta][:, g, :], beta_spec)
        draws[:gamma_tweet][:, g, :]    .= readjust_draws(draws[:gamma_tweet][:, g, :],  gamma_tweet_spec)
        draws[:gamma_retweet][:, g, :]  .= readjust_draws(draws[:gamma_retweet][:, g, :], gamma_retweet_spec)

        for k in 1:n_G-1
            draws[:alpha_tweet][:, g, k, :]  .= readjust_draws(draws[:alpha_tweet][:, g, k, :],  alpha_tweet_spec)
            draws[:alpha_retweet][:, g, k, :].= readjust_draws(draws[:alpha_retweet][:, g, k, :], alpha_retweet_spec)
        end
    end
    return 
end


function write_draw_summaries_chunked(ckpt_dir, draws, iter;
                                      burn=0, normalization_cols=Dict(),
                                      true_params=Dict(), n_G=nothing,chunk_size=nothing, concise=true,all_draws = false,
                                      beta_spec=nothing,
                                      gamma_tweet_spec=nothing,
                                      gamma_retweet_spec=nothing,
                                      alpha_tweet_spec=nothing,
                                      alpha_retweet_spec=nothing)
    if all_draws
        Dall, its = load_aligned_draws(ckpt_dir, chunk_size)
        isempty(its) && return
        keep = findall(>(burn), its)
        length(keep) < 2 && (keep = collect(eachindex(its)))
        draws = Dict{Symbol,Any}(k => _rows(v, keep) for (k, v) in Dall)
        iter  = length(keep)
        burn  = 0
    else
        iter = row_for(iter, chunk_size)   # FIX: only the rows filled so far (the rest is undef memory)
        burn = 0
    end
    iter < 2 && return
    write_draw_summaries(ckpt_dir, draws, iter;
                         burn=burn, normalization_cols=normalization_cols,
                         true_params=true_params, n_G=n_G, concise=concise,
                         beta_spec=beta_spec,
                         gamma_tweet_spec=gamma_tweet_spec,
                         gamma_retweet_spec=gamma_retweet_spec,
                         alpha_tweet_spec=alpha_tweet_spec,
                         alpha_retweet_spec=alpha_retweet_spec)
end


function write_draw_summaries(dir,
                              orig_draws::Dict{Symbol,Any}, iter::Int;
                              burn::Int=0,
                              true_params=Dict(),
                              n_G::Int,
                              concise = false,
                              do_invert::Bool=false,
                              normalization_cols=Dict(),  # Add this parameter
                              beta_spec=nothing, gamma_tweet_spec=nothing, gamma_retweet_spec=nothing,
                              alpha_tweet_spec=nothing, alpha_retweet_spec=nothing)
    draws = deepcopy(orig_draws)
    mkpath(dir)
    file = joinpath(dir, "posterior_summary.xlsx")
    tp   = Dict(Symbol(k)=>v for (k,v) in true_params)
    
    if burn ≥ iter
        burn = 0
    end
    
    if !isempty(normalization_cols)
        readjust_draws_for_writing!(draws, n_G;
                                       beta_spec=beta_spec, gamma_tweet_spec=gamma_tweet_spec, gamma_retweet_spec=gamma_retweet_spec,
                                       alpha_tweet_spec=alpha_tweet_spec, alpha_retweet_spec=alpha_retweet_spec)
    end
    true_sym = Dict(Symbol(k) => v for (k,v) in true_params)
    
    # Collect all summary data first
    all_summary_rows = NamedTuple[]
    
    array_pairs = [p for p in pairs(draws) if p.second isa AbstractArray]
    
    for i in eachindex(array_pairs)
        par, cube = array_pairs[i]
        if concise && occursin("_effects", String(par))
            continue
        end
            
        cube isa AbstractArray || continue
        if ndims(cube) == 1 
            vec = @view cube[(burn+1):iter]            # post-burn-in slice
            μ  = mean(vec)
            σ  = std(vec)
            qlo, qhi = quantile(vec, (0.025, 0.975))
            idx_str = "[1]"
            # FIX: `x isa AbstractArray > 0` parsed as a chained comparison and always fell to `missing`
            tv = try
                if haskey(true_sym, par)
                    true_val = true_sym[par]
                    if true_val isa Number
                        true_val
                    elseif true_val isa AbstractArray && length(true_val) == 1
                        true_val[1]
                    else
                        missing  # Mismatch between dimensions
                    end
                else
                    missing
                end
            catch
                missing  # Leave empty if cannot get true value
            end
            
            # Get MCMC diagnostics using MCMCChains
            n_post_burn = length(vec)
            
            # Extract diagnostics - leave empty if cannot get
            chain_data = reshape(vec, n_post_burn, 1, 1)
            chains     = Chains(chain_data, [:param])
            stats_df   = summarystats(chains)       # ChainDataFrame
        
            # Each column is a Vector{Float64} of length 1
            mcse_val      = stats_df[:,:mcse][1]
            ess_bulk_val  = stats_df[:,:ess_bulk][1]
            ess_tail_val  = stats_df[:,:ess_tail][1]
            rhat_val      = stats_df[:,:rhat][1]
            
            push!(all_summary_rows, (; name=String(par), index=idx_str,
                                      true_val=tv,mean=μ, sd=σ, q2_5=qlo, q97_5=qhi,
                                      covered = tv === missing ? missing : (qlo <= tv <= qhi),
                                       mcse=mcse_val,
                                      ess_bulk=ess_bulk_val, ess_tail=ess_tail_val,
                                      rhat=rhat_val))
        
        else
            for idx in CartesianIndices(size(cube)[2:end])
                tup = Tuple(idx)                       
                vec = @view cube[(burn+1):iter, tup...]            # post-burn-in slice
                μ  = mean(vec)
                σ  = std(vec)
                qlo, qhi = quantile(vec, (0.025, 0.975))
                idx_str = "[" * join(tup, ",") * "]"
                tv = try
                    if haskey(true_sym, par)
                        true_val = true_sym[par]
                        if true_val isa AbstractArray && length(tup) > 0
                            getindex(true_val, tup...)
                        elseif true_val isa Number && length(tup) == 0
                            true_val
                        else
                            missing  # Mismatch between dimensions
                        end
                    else
                        missing
                    end
                catch
                    missing  # Leave empty if cannot get true value
                end
                
                # Get MCMC diagnostics using MCMCChains
                n_post_burn = length(vec)
                
                # Extract diagnostics - leave empty if cannot get
                chain_data = reshape(vec, n_post_burn, 1, 1)
                chains     = Chains(chain_data, [:param])
                stats_df   = summarystats(chains)        # ChainDataFrame
            
                # Each column is a Vector{Float64} of length 1  (FIX: take [1], as in the 1-D branch)
                mcse_val      = stats_df[:,:mcse][1]
                ess_bulk_val  = stats_df[:,:ess_bulk][1]
                ess_tail_val  = stats_df[:,:ess_tail][1]
                rhat_val      = stats_df[:,:rhat][1]
                
                push!(all_summary_rows, (; name=String(par), index=idx_str,
                                          true_val=tv,mean=μ, sd=σ, q2_5=qlo, q97_5=qhi,
                                          covered = tv === missing ? missing : (qlo <= tv <= qhi),
                                           mcse=mcse_val,
                                          ess_bulk=ess_bulk_val, ess_tail=ess_tail_val,
                                          rhat=rhat_val))
            end
        end
    end
    XLSX.openxlsx(file, mode="w") do xf
        ws = xf[1]
        XLSX.rename!(ws, "parameters_summary")
        XLSX.writetable!(ws, DataFrame(all_summary_rows))
    end
    println("✓ Excel workbook written to $(abspath(file))")

end


function get_data(df, dir; true_params=nothing, force_recompute::Bool=false, atomic_write::Bool=false)
    if !isempty(dir) && !isdir(dir)
        mkpath(dir)
    end
    filepath = joinpath(dir, "processed_data.jld2")

    # FIX: always sort df the way prepare_data does, so df rows and data rows line up
    #      even when the cached file is used
    sort!(df, [:individual_id, :i_obs_number])

    if !force_recompute && isfile(filepath)
        cached = try
            JLD2.load(filepath, "data")
        catch e
            @warn "Could not read cached $(filepath) (struct changed?); rebuilding" exception=e
            nothing
        end
        # FIX: reject a cache that belongs to a different data set
        if cached isa FullyAsymmetricOptimizedPanelData &&
           cached.n_obs == nrow(df) && cached.W_flat == df.W_t && cached.Y_flat == df.Y
            return cached
        elseif cached !== nothing
            @warn "Cached $(filepath) does not match the current df; rebuilding it"
        end
    end
    # Build fresh
    data = prepare_data(df; true_params=true_params)
    if atomic_write
        tmp = filepath * ".tmp"
        @save tmp data
        mv(tmp, filepath; force=true)
    else
        @save filepath data
    end

    return data

end

function mala_block_status(info::AdaptationInfo)
    eps = haskey(info.misc, :logeps) ? exp(info.misc[:logeps]) : NaN
    (; eps, acc_recent = getfield(info, :acceptance_rate))
end
function block_sizes_from_data(data)
    d = Dict{Tuple{Symbol,Int},Int}()
    for s in 0:3
        d[(:control, s)] = length(data.transition_indices[(0, s)])
        d[(:treat,   s)] = length(data.transition_indices[(1, s)])
    end
    return d
end

# usage:
# print_acceptance_diagnostics(adaptation_dict; block_sizes=block_sizes_from_data(data))

function print_acceptance_diagnostics(adaptation_dict::Dict;
                                      block_sizes::Union{Dict{Tuple{Symbol,Int},Int},Nothing}=nothing)
    if isempty(adaptation_dict)
        println("  No adaptation information available")
        return
    end

    println("  Acceptance Rate Diagnostics")
    println("  " * "-"^60)

    totals = Dict(:control => (attempts=0, accepted=0, eps_sum=0.0),
                  :treat   => (attempts=0, accepted=0, eps_sum=0.0))

    # stable ordering: control then treat, strata 0..3
    for treatment in (:control, :treat), stratum in 0:3
        key = (treatment, stratum)
        haskey(adaptation_dict, key) || continue
        info = adaptation_dict[key]

        attempts = getfield(info, :n_attempts)
        accepted = getfield(info, :n_accepted)
        rate     = attempts > 0 ? accepted/attempts : NaN

        # true MALA step size (fallbacks if not present)
        eps = try
            (haskey(info.misc, :logeps) ? exp(info.misc[:logeps]) : NaN)
        catch
            NaN
        end
        acc_recent = try
            getfield(info, :acceptance_rate)
        catch
            NaN
        end
        warmup_done = try
            get(info.misc, :warmup_done, false)
        catch
            false
        end

        nblock = block_sizes === nothing ? missing : get(block_sizes, key, missing)

        # tiny visual flags for extremes
        flag = (rate isa Number && !isnan(rate)) ? (rate < 0.30 ? " [LOW]" : (rate > 0.85 ? " [HIGH]" : "")) : ""

        if nblock === missing
            @printf("  %-7s stratum %d: acc=%.3f (%d/%d)  eps=%.4f  acc_recent=%.3f  warmup=%s%s\n",
                    String(treatment), stratum, rate, accepted, attempts, eps, acc_recent,
                    warmup_done, flag)
        else
            @printf("  %-7s stratum %d: acc=%.3f (%d/%d)  eps=%.4f  acc_recent=%.3f  n=%d  warmup=%s%s\n",
                    String(treatment), stratum, rate, accepted, attempts, eps, acc_recent,
                    nblock, warmup_done, flag)
        end

        if attempts > 0 && !isnan(eps)
            t = totals[treatment]
            totals[treatment] = (attempts=t.attempts+attempts,
                                 accepted=t.accepted+accepted,
                                 eps_sum=t.eps_sum+eps*attempts) # attempt-weighted avg
        end
    end

    for treatment in (:control, :treat)
        t = totals[treatment]
        if t.attempts > 0
            overall = t.accepted / t.attempts
            avg_eps = t.eps_sum / t.attempts
            @printf("  Overall %-7s: acc=%.3f  avg_eps=%.4f  (total %d/%d)\n",
                    String(treatment), overall, avg_eps, t.accepted, t.attempts)
        end
    end
end


#===========================================================#
#====================== Start Setup ========================#
#===========================================================#


# function initialize_parameters(data::FullyAsymmetricOptimizedPanelData)
#     """Better parameter initialization using data-driven approaches"""
    
#     n_G = data.n_G
#     k_outcome = data.k_outcome
#     k_transition_tweet = data.k_transition_tweet
#     k_transition_retweet = data.k_transition_retweet
#     k_treatment_tweet = data.k_treatment_tweet
#     k_treatment_retweet = data.k_treatment_retweet
    
#     # Initialize alpha parameters using simple regressions
#     alpha_tweet_init = zeros(n_G, n_G - 1, k_transition_tweet)
#     alpha_retweet_init = zeros(n_G, n_G - 1, k_transition_retweet)
    
#     # Initialize with small random values near zero
#     for g in 1:n_G
#         alpha_tweet_init[g, :, :] = randn(n_G - 1, k_transition_tweet) * 0.02
#         alpha_tweet_init[g, :, 1] .= randn(n_G - 1) * 0.1  # Intercepts slightly larger
        
#         alpha_retweet_init[g, :, :] = randn(n_G - 1, k_transition_retweet) * 0.02
#         alpha_retweet_init[g, :, 1] .= randn(n_G - 1) * 0.1
#     end
    
#     # Initialize beta using global OLS
#     all_untreated = findall(data.W_flat .== 0)
#     if length(all_untreated) > k_outcome
#         X_init = data.X_outcome_flat[all_untreated, :]
#         Y_init = data.Y_flat[all_untreated]
        
#         # Regularized regression
#         λ = 0.1
#         XtX = X_init' * X_init + λ * I(k_outcome)
#         global_beta = XtX \ (X_init' * Y_init)
#         y_std = std(Y_init)
#     else
#         global_beta = zeros(k_outcome)
#         if length(all_untreated) > 0
#             global_beta[1] = mean(data.Y_flat[all_untreated])
#             y_std = length(all_untreated) > 1 ? std(data.Y_flat[all_untreated]) : 1.0
#         else
#             y_std = 1.0
#         end
#     end
    
#     # Initialize beta with variation around global estimate
#     beta_init = zeros(n_G, k_outcome)
#     for g in 1:n_G
#         beta_init[g, :] = global_beta + randn(k_outcome) * 0.05
#     end
    
#     # Initialize gamma parameters
#     gamma_tweet_init = zeros(n_G, k_treatment_tweet)
#     gamma_retweet_init = zeros(n_G, k_treatment_retweet)
    
#     for g in 1:n_G
#         # Treatment initiation (control state)
#         gamma_tweet_init[g, 1] = randn() * 0.05 # Intercept
#         if k_treatment_tweet > 1
#             gamma_tweet_init[g, 2:end] = randn(k_treatment_tweet-1) * 0.01
#         end
        
#         # Treatment continuation (treatment state)  
#         gamma_retweet_init[g, 1] = randn() * 0.05  # Intercept
#         if k_treatment_retweet > 1
#             gamma_retweet_init[g, 2:end] = randn(k_treatment_retweet-1) * 0.01
#         end
#     end
    
#     # Initialize sigma parameters
#     sigma_y_init = fill(max(y_std * 0.5, 0.3), n_G)
#     sigma_y_S0 = pooled_sigma2_guess(data; λ=10.0)
    
#     return (alpha_tweet = alpha_tweet_init,
#             alpha_retweet = alpha_retweet_init,
#             beta = beta_init,
#             gamma_tweet = gamma_tweet_init,
#             gamma_retweet = gamma_retweet_init,
#             sigma_y = sigma_y_init,
#             sigma_y_i_t = 0.2,
#             sigma_y_c_t = 0.1,
#             sigma_w_i_t_tweet = 0.2,
#             sigma_w_i_t_retweet = 0.05,
#             sigma_s_i_t_tweet = fill(0.05, n_G-1),
#             sigma_s_i_t_retweet = fill(0.1, n_G-1),
#             sigma_y_S0 = sigma_y_S0)
# end

# Parse "[168,4]" or "[1,3,20]" → [168, 4] or [1, 3, 20]
function parse_index_tuple(s::AbstractString)
    stripped = strip(s)
    stripped = strip(stripped, ['[', ']'])
    parts = split(stripped, ',')
    return [parse(Int, strip(p)) for p in parts if !isempty(strip(p))]
end

function maybe_apply_initials_from_excel!(
    beta;
    alpha_tweet=nothing,
    alpha_retweet=nothing,
    gamma_tweet=nothing,
    gamma_retweet=nothing,
    path::AbstractString = "initials.xlsx",
)
    isfile(path) || return  # silently do nothing if file isn’t there

    @warn "Loading initial values from $(abspath(path)) — delete this file if that is not intended"

    try
        XLSX.openxlsx(path) do xf
            sheet = xf[1]  # first worksheet

            for row in XLSX.eachrow(sheet)
                pname   = row[1]
                idx_str = row[2]
                val     = row[3]

                # skip empty-ish rows
                if pname === nothing || idx_str === nothing || val === nothing
                    continue
                end

                pname   = String(pname)
                idx_vec = parse_index_tuple(String(idx_str))
                v       = Float64(val)

                # ---- beta: Excel [k,g] → beta[g,k] ----
                if pname == "beta" && length(idx_vec) == 2
                    k, g = idx_vec  # k first, g second in Excel
                    if 1 <= g <= size(beta, 1) && 1 <= k <= size(beta, 2)
                        beta[g, k] = v
                    end

                # ---- alpha_tweet: Excel [k,g,j] → alpha_tweet[g,j,k] ----
                elseif pname == "alpha_tweet" && alpha_tweet !== nothing && length(idx_vec) == 3
                    k, g, j = idx_vec  # adjust this order if your file is different
                    if 1 <= g <= size(alpha_tweet, 1) &&
                       1 <= j <= size(alpha_tweet, 2) &&
                       1 <= k <= size(alpha_tweet, 3)
                        alpha_tweet[g, j, k] = v
                    end

                # ---- alpha_retweet: Excel [k,g,j] → alpha_retweet[g,j,k] ----
                elseif pname == "alpha_retweet" && alpha_retweet !== nothing && length(idx_vec) == 3
                    k, g, j = idx_vec
                    if 1 <= g <= size(alpha_retweet, 1) &&
                       1 <= j <= size(alpha_retweet, 2) &&
                       1 <= k <= size(alpha_retweet, 3)
                        alpha_retweet[g, j, k] = v
                    end

                # ---- gamma_tweet: Excel [k,g] → gamma_tweet[g,k] ----
                elseif pname == "gamma_tweet" && gamma_tweet !== nothing && length(idx_vec) == 2
                    k, g = idx_vec
                    if 1 <= g <= size(gamma_tweet, 1) && 1 <= k <= size(gamma_tweet, 2)
                        gamma_tweet[g, k] = v
                    end

                # ---- gamma_retweet: Excel [k,g] → gamma_retweet[g,k] ----
                elseif pname == "gamma_retweet" && gamma_retweet !== nothing && length(idx_vec) == 2
                    k, g = idx_vec
                    if 1 <= g <= size(gamma_retweet, 1) && 1 <= k <= size(gamma_retweet, 2)
                        gamma_retweet[g, k] = v
                    end
                end
            end
        end
    catch e
        @warn "Failed to read initials from $path; using default initialization" error = e
    end

    return
end
function initialize_parameters(data::FullyAsymmetricOptimizedPanelData)
    """Better parameter initialization using data-driven approaches"""

    
    n_G = data.n_G
    k_outcome = data.k_outcome
    k_transition_tweet = data.k_transition_tweet
    k_transition_retweet = data.k_transition_retweet
    k_treatment_tweet = data.k_treatment_tweet
    k_treatment_retweet = data.k_treatment_retweet
    
    # Initialize alpha parameters using simple regressions
    alpha_tweet_init = zeros(n_G, n_G - 1, k_transition_tweet)
    alpha_retweet_init = zeros(n_G, n_G - 1, k_transition_retweet)
    
    # Initialize with small random values near zero
    for g in 1:n_G
        alpha_tweet_init[g, :, :] = randn(n_G - 1, k_transition_tweet) * 0.02
        alpha_tweet_init[g, :, 1] .= randn(n_G - 1) * 0.1  # Intercepts slightly larger
        
        alpha_retweet_init[g, :, :] = randn(n_G - 1, k_transition_retweet) * 0.02
        alpha_retweet_init[g, :, 1] .= randn(n_G - 1) * 0.1
    end
    
    # Initialize beta using global OLS
    all_untreated = findall(data.W_flat .== 0)
    if length(all_untreated) > k_outcome
        X_init = data.X_outcome_flat[all_untreated, :]
        Y_init = data.Y_flat[all_untreated]
        
        # Regularized regression
        λ = 0.1
        XtX = X_init' * X_init + λ * I(k_outcome)
        global_beta = XtX \ (X_init' * Y_init)
        y_std = std(Y_init)
    else
        global_beta = zeros(k_outcome)
        if length(all_untreated) > 0
            global_beta[1] = mean(data.Y_flat[all_untreated])
            y_std = length(all_untreated) > 1 ? std(data.Y_flat[all_untreated]) : 1.0
        else
            y_std = 1.0
        end
    end
    
    # Initialize beta with variation around global estimate
    beta_init = zeros(n_G, k_outcome)
    for g in 1:n_G
        beta_init[g, :] = global_beta + randn(k_outcome) * 0.05
    end
    
    # Initialize gamma parameters
    gamma_tweet_init = zeros(n_G, k_treatment_tweet)
    gamma_retweet_init = zeros(n_G, k_treatment_retweet)
    
    for g in 1:n_G
        # Treatment initiation (control state)
        gamma_tweet_init[g, 1] = randn() * 0.05 # Intercept
        if k_treatment_tweet > 1
            gamma_tweet_init[g, 2:end] = randn(k_treatment_tweet-1) * 0.01
        end
        
        # Treatment continuation (treatment state)  
        gamma_retweet_init[g, 1] = randn() * 0.05  # Intercept
        if k_treatment_retweet > 1
            gamma_retweet_init[g, 2:end] = randn(k_treatment_retweet-1) * 0.01
        end
    end
    
    # Initialize sigma parameters
    sigma_y_init = fill(max(y_std * 0.5, 0.3), n_G)
    sigma_y_S0 = pooled_sigma2_guess(data; λ=10.0)
    

    # ----------------------
    # 4. Apply initials.xlsx *if present*
    #    (only overwrite entries whose indices fit current dims)
    # ----------------------
    maybe_apply_initials_from_excel!(
        beta_init;
        alpha_tweet   = alpha_tweet_init,
        alpha_retweet = alpha_retweet_init,
        gamma_tweet   = gamma_tweet_init,
        gamma_retweet = gamma_retweet_init,
        path          = "initials.xlsx",
    )

    # ----------------------
    # 5. Initialize sigmas
    # ----------------------


    return (
        alpha_tweet          = alpha_tweet_init,
        alpha_retweet        = alpha_retweet_init,
        beta                 = beta_init,
        gamma_tweet          = gamma_tweet_init,
        gamma_retweet        = gamma_retweet_init,
        sigma_y              = sigma_y_init,
        sigma_y_i_t          = 0.2,
        sigma_y_c_t          = 0.1,
        sigma_w_i_t_tweet    = 0.2,
        sigma_w_i_t_retweet  = 0.05,
        sigma_s_i_t_tweet    = fill(0.05, n_G - 1),
        sigma_s_i_t_retweet  = fill(0.1, n_G - 1),
        sigma_y_S0           = sigma_y_S0,
    )
end



function update_precomputed_indices!(data::FullyAsymmetricOptimizedPanelData, g_star_flat::Vector{Int})
    """Update precomputed indices for fully asymmetric data structure"""
    
    # Clear existing indices
    for key in keys(data.transition_indices)
        empty!(data.transition_indices[key])
    end
    for key in keys(data.treatment_indices)
        empty!(data.treatment_indices[key])
    end
    for key in keys(data.outcome_indices)
        empty!(data.outcome_indices[key])
    end
    
    # Rebuild indices
    for (i, individual_range) in enumerate(data.individual_indices)
        range_length = length(individual_range)
        
        if range_length <= 1
            continue
        end
        
        for t_rel in 1:range_length
            t_abs = individual_range[1] + t_rel - 1
            
            # Outcome indices
            if data.W_flat[t_abs] == 0
                g_t = g_star_flat[t_abs]
                if haskey(data.outcome_indices, g_t)
                    push!(data.outcome_indices[g_t], t_abs)
                end
            end
            
            # Transition and treatment indices
            if t_rel < range_length
                t_next = t_abs + 1
                
                # Transition indices (treatment-specific)
                w_t = data.W_flat[t_abs]
                g_t = g_star_flat[t_abs]
                
                if haskey(data.transition_indices, (w_t, g_t))
                    push!(data.transition_indices[(w_t, g_t)], t_next)
                end
            end
            
            # Treatment assignment indices
            if t_rel > 1
                g_t = g_star_flat[t_abs]
                if haskey(data.treatment_indices, (g_t, 1))
                    push!(data.treatment_indices[(g_t, 1)], t_abs)
                end
            end
        end
    end
end


# Helper function to extract day information from dataframe for random effects
function create_obs_to_day_mapping(df::DataFrame)
    """Create mapping from observation index to day for random effects"""
    obs_to_day = Dict{Int, Int}()
    for i in 1:nrow(df)
        obs_to_day[i] = df.day[i]
    end
    return obs_to_day
end




#==============================================================#
#====================== Math functions ========================#
#==============================================================#



function sample_truncated_normal_batch!(samples::Vector{Float64}, means::Vector{Float64}, 
                                       positive::Union{Vector{Bool}, BitVector}, sigma::Float64=1.0)
    """Batch truncated normal sampling (same as before)"""
    n = length(samples)
    
    for i in 1:n
        mu = means[i]
        
        if positive[i]
            if mu >= 0
                attempts = 0
                while attempts < 100
                    sample = randn() * sigma + mu
                    if sample > 0
                        samples[i] = sample
                        break
                    end
                    attempts += 1
                end
                if attempts >= 100
                    samples[i] = max(0.1, mu)
                end
            else
                alpha = -mu / sigma
                u = rand()
                p_lower = cdf(Normal(), alpha)
                u_scaled = u * (1 - p_lower) + p_lower
                z = quantile(Normal(), u_scaled)
                samples[i] = mu + sigma * z
            end
        else
            if mu <= 0
                attempts = 0
                while attempts < 100
                    sample = randn() * sigma + mu
                    if sample < 0
                        samples[i] = sample
                        break
                    end
                    attempts += 1
                end
                if attempts >= 100
                    samples[i] = min(-0.1, mu)
                end
            else
                alpha = mu / sigma
                u = rand()
                u_scaled = u * cdf(Normal(), alpha)
                z = quantile(Normal(), u_scaled)
                samples[i] = mu + sigma * z
            end
        end
    end
    return samples
end


@inline function logsumexp3_with_base0(logits::AbstractVector{<:Real})
    # logits has length 3 (for states 0,1,2); base state (3) has logit 0
    # lse = log(exp(0) + Σ exp(logits[k]))
    m = maximum(logits)
    m = ifelse(m < 0.0, 0.0, m)  # include base=0 in the max
    s = exp(-m) + exp(logits[1]-m) + exp(logits[2]-m) + exp(logits[3]-m) # base contributes exp(0-m)
    return log(s) + m
end

@inline function transition_ll!(
    tmp3::Vector{Float64}, α::AbstractMatrix{Float64}, x::AbstractVector{Float64},
    s_eff::AbstractVector{Float64}, target_g::Int
)
    # tmp3 := α * x + s  (3×p * p)
    mul!(tmp3, α, x)  # fills length-3 vector
    @inbounds for k in 1:3
        tmp3[k] += s_eff[k]          # FIX: RE must enter the normalizer too, not only the chosen logit
    end
    logitk = (target_g < 3) ? tmp3[target_g+1] : 0.0
    lse = logsumexp3_with_base0(tmp3)
    return logitk - lse
end

@inline function probit_loglik(w::Int, lin::Float64)
    # p = Φ(lin)
    p = 0.5 * erfc(-lin * INV_SQRT2)
    p = ifelse(p < 1e-8, 1e-8, ifelse(p > 1-1e-8, 1-1e-8, p))
    return w == 1 ? log(p) : log1p(-p)
end



@inline function lse_with_base0_row(row::AbstractVector{<:Real})
    # row has length K1 = (# non-reference categories); base category has logit 0
    m = 0.0
    @inbounds for j in 1:length(row)
        v = row[j]
        if v > m; m = v; end
    end
    s = exp(-m)               # base category contribution
    @inbounds for j in 1:length(row)
        s += exp(row[j] - m)
    end
    return log(s) + m
end

# ---- log-likelihood with random effects, using preallocated logits ----
function multinomial_loglik_with_re!(logits::AbstractMatrix{Float64},
                                     X::AbstractMatrix{Float64}, y::AbstractVector{Int},
                                     alpha_coefs::AbstractMatrix{Float64},
                                     s_effects::AbstractMatrix{Float64})
    @inbounds begin
        # logits := X * alpha'   (n×p * p×K1 => n×K1)
        mul!(logits, X, transpose(alpha_coefs))

        # add RE in place (only up to min columns available)
        K1 = size(logits, 2)
        q  = min(K1, size(s_effects, 2))
        for j in 1:q
            @. logits[:, j] = logits[:, j] + s_effects[:, j]
        end

        # accumulate log-likelihood row-wise
        ll = 0.0
        n = size(X, 1)
        for i in 1:n
            yi = y[i]
            focal = yi < K1 ? logits[i, yi + 1] : 0.0
            ll += focal - lse_with_base0_row(@view logits[i, :])
        end
        return ll
    end
end

@inline function hierarchical_bayesian_regression!(
    β_out::Vector{Float64},
    X::StridedMatrix{Float64},
    y::StridedVector{Float64},
    ws::HBRegWS,
    τ;               
    λ::Float64=0.01                     # ridge prior precision
)

       @inbounds begin
        k  = size(X,2)

        # -- XtX := τ·XᵀX  (use BLAS.syrk!, ½ the flops & writes) ----------
        #   syrk! only fills upper-triangular part of XtX, but cholesky!
        #   understands that, so no copy is needed.
        BLAS.syrk!('U', 'T', τ, X, 0.0, ws.XtX)

        # -- add λI (fast diagonal stride) ----------------------------------
        @simd for d ∈ diagind(ws.XtX); ws.XtX[d] += λ; end
        # @simd for d in diagind(ws.XtX); ws.XtX[d] += λ * τ; end  # <— scale λ by τ

        # -- rhs := τ·Xᵀy  --------------------------------------------------
        BLAS.gemv!('T', τ, X, y, 0.0, ws.Xty)

        # -- factor & solve -------------------------------------------------
        F = cholesky!(Symmetric(ws.XtX, :U))   # uses the upper part only
        β_out .= F \ ws.Xty                        # posterior mean

        # draw: β = μ + L⁻ᵀ z  (z ~ N(0,I))
        randn!(ws.z)
        ldiv!(F.U, ws.z)                       # z ← L⁻ᵀ z
        β_out .+= ws.z
    end
    return β_out
end

# ----- stable log-sum-exp over non-ref logits plus base=0 -----
@inline function lse_with_base0(v::AbstractVector{<:Real})
    # v has length K (non-reference categories); base category has logit 0
    m = 0.0
    @inbounds for j in 1:length(v)
        x = v[j]
        if x > m; m = x; end
    end
    s = exp(-m)  # base contribution
    @inbounds for j in 1:length(v)
        s += exp(v[j] - m)
    end
    return log(s) + m
end

# ----- log-likelihood for one (user,day) block; no allocations -----
function re_block_loglik!(
    indices::AbstractVector{Int},        # absolute t indices (may include t<=1)
    g_star_flat::AbstractVector{Int},
    Xmat::AbstractMatrix{Float64},
    alpha_coefs::Array{Float64,3},       # (from_g, K, p) where K = n_G-1
    s_vec::AbstractVector{Float64},      # length K
    tmp::AbstractVector{Float64}         # length K (workspace)
)
    @inbounds @views begin
        K = length(s_vec)
        ll = 0.0
        for t in indices
            t <= 1 && continue                 # no previous state to condition on
            g_prev = g_star_flat[t-1]
            next_g = g_star_flat[t]
            A = alpha_coefs[g_prev+1, :, :]    # K×p view
            x = Xmat[t, :]                     # p  view
            mul!(tmp, A, x)                    # tmp .= A*x
            for k in 1:K
                tmp[k] += s_vec[k]             # add RE in place
            end
            focal = (next_g < K) ? tmp[next_g+1] : 0.0
            ll += focal - lse_with_base0(tmp)
        end
        return ll
    end
end

"""
Sample z_i ~ N(mu_i, 1) truncated at [0, ∞) if is_one[i]==true,
otherwise truncated at (-∞, 0]. Writes into `out`.
"""

function sample_truncated_normal_batch!(out::AbstractVector{Float64},
                                       mu::AbstractVector{Float64},
                                       is_one::AbstractVector{Bool})
    @inbounds for i in eachindex(out)
        m = mu[i]
        if is_one[i]  # W==1  => z >= 0
            pL = cdf(STDN, -m)                 # Φ((0 - μ)/1)
            u  = pL + (1.0 - pL) * rand()
        else          # W==0  => z <= 0
            pU = cdf(STDN, -m)
            u  = pU * rand()
        end
        u = clamp(u, P_EPS, 1 - P_EPS)        # avoid ±Inf from quantile
        out[i] = m + quantile(STDN, u)
    end
    return out
end

"""
Draw β ~ N(μ, Λ^{-1}), with Λ = λ I + X'X and μ = Λ^{-1} X'y.
- Filters out rows where y or any X entry is non-finite.
- Adds diagonal jitter if Λ is numerically non-PD.
Returns (β, ok::Bool).
"""

function safe_ridge_normal_draw(X::AbstractMatrix{Float64},
                                y::AbstractVector{Float64};
                                lambda::Float64 = 10.0,    # stronger ridge (higher, informative) helps stability
                                jitter0::Float64 = 1e-10,
                                max_tries::Int = 8)
    n, k = size(X)
    # mask non-finite rows
    mask = trues(n)
    @inbounds for i in 1:n
        yi = y[i]
        xi = @view X[i, :]
        if !isfinite(yi)
            mask[i] = false
        else
            for j in 1:k
                if !isfinite(xi[j]); mask[i] = false; break; end
            end
        end
    end
    if !all(mask)
        X = X[mask, :]; y = y[mask]
    end
    n = size(X,1)
    if n == 0
        return fill(NaN, size(X,2)), false
    end

    XtX = X' * X
    Xty = X' * y
    jitter = jitter0
    for _ in 1:max_tries
        Λ = Symmetric(XtX + (lambda + jitter) * I)
        F = cholesky(Λ; check=false)
        if isposdef(F)
            μ = F \ Xty
            z = randn(size(X,2))
            v = F.U \ z
            return μ + v, true
        end
        jitter *= 10
    end
    return fill(NaN, size(X,2)), false
end



#=============================================================#
#====================== Normalization ========================#
#=============================================================#



"Normalize in place ONLY on the given mask for the given cols; returns the μ,σ used."
function normalize_variables!(Var_Mat,design_colnames, cols::Vector{Symbol}; mask::AbstractVector{Bool})
    @assert length(mask) == size(Var_Mat, 1)   # FIX: used the global `df`
    μ = Dict{Symbol,Float64}(); σ = Dict{Symbol,Float64}()
    for c in cols
        idx = findfirst(==(c), design_colnames)
        if idx !== nothing
            v = Var_Mat[mask, idx]
            μc, σc = mean(v), std(v)
            μ[c] = μc; σ[c] = σc
            if !(σc ≈ 0)
                Var_Mat[mask, idx] .= (v .- μc) ./ σc
            end
        end
    end
    return StdStats(μ, σ)
end
"Build a NormBlockSpec from the model's colnames, the intercept symbol, the set of standardized columns, and the μ/σ used."
function make_norm_block_spec(
    design_colnames::Vector{Symbol},
    intercept_sym::Symbol,
    norm_cols::Vector{Symbol},  # ONLY the columns you actually standardized
    stats::StdStats
)::NormBlockSpec
    idx0 = findfirst(==(Symbol(intercept_sym)), design_colnames)
    idx0 === nothing && error("Intercept column $(intercept_sym) was not found in design columns.")

    slope_idx = Int[]
    μv = Float64[]; σv = Float64[]

    # Respect the order of norm_cols given by you (and skip any that aren't in this design)
    for c in norm_cols
        idx = findfirst(==(c), design_colnames)
        if idx !== nothing
            push!(slope_idx, idx)
            push!(μv, get(stats.μ, c, 0.0))
            push!(σv, get(stats.σ, c, 1.0))
        end
    end

    return NormBlockSpec(idx0, slope_idx, μv, σv)
end
"Inverse-transform one coefficient vector *in place* from standardized-X to original-X scale."
function inverse_transform_linear_vector_from_stdscale!(
    b::AbstractVector{Float64}, spec::NormBlockSpec
)
    # 1) slopes back to original: b_j(orig) = b_j(std) / σ_j
    @inbounds for t in eachindex(spec.slope_idx)
        idx = spec.slope_idx[t]
        b[idx] = b[idx] / spec.σ[t]
    end
    # 2) intercept back to original: b0(orig) = b0(std) - Σ b_j(orig)*μ_j
    shift = 0.0
    @inbounds for t in eachindex(spec.slope_idx)
        idx = spec.slope_idx[t]
        shift += b[idx] * spec.μ[t]
    end
    b[spec.intercept_idx] = b[spec.intercept_idx] - shift
    return b
end

"Inverse-transform a whole block of M×p draws (each row one draw) in place."
function inverse_transform_block_from_stdscale!(B::AbstractMatrix{Float64}, spec::NormBlockSpec)
    @inbounds for m in 1:size(B,1)
        inverse_transform_linear_vector_from_stdscale!(view(B, m, :), spec)
    end
    return B
end

using Printf

# --- Helpers ---------------------------------------------------------------

"Ensure a spec is compatible with a coefficient block B (M×p)."
function _assert_spec_compatible(B::AbstractMatrix{<:Real}, spec::NormBlockSpec)
    p = size(B, 2)
    @assert 1 ≤ spec.intercept_idx ≤ p  "Intercept index $(spec.intercept_idx) out of bounds for p=$p."
    bad = [j for j in spec.slope_idx if j < 1 || j > p]
    @assert isempty(bad) "Spec slope_idx $(bad) not present in this block (p=$p)."
    return nothing
end

"""
Choose display indices of length ≤ var_count that always include the intercept.
If intercept is not in the first `var_count`, we replace the last element with the intercept and keep size fixed.
"""
function _display_idx(p::Int, var_count::Union{Nothing,Int}, intercept_idx::Int)
    if isnothing(var_count) || var_count >= p
        return collect(1:p)
    end
    keep = collect(1:var_count)
    if intercept_idx ∉ keep
        keep[end] = intercept_idx               # keep same length
        sort!(keep)                             # keep display order monotone
        keep = unique(keep)                     # just in case
        # If you prefer to allow +1 column instead of replacing the last one, do:
        # keep = sort!(unique(vcat(keep, intercept_idx)))
    end
    return keep
end

"Transform on full M×p vector first (if needed), then slice to display indices."
function _transform_full_then_slice(
    raw_block::AbstractArray,  # e.g., view or Array like draws[:beta][sel, g+1, :]
    spec::Union{NormBlockSpec,Nothing},
    var_count::Union{Nothing,Int},
    do_invert::Bool
)
    B_full = Array(raw_block)                       # ensure a mutable matrix M×p
    p = size(B_full, 2)
    if do_invert
        @assert spec !== nothing "Normalization provided; matching spec must be passed."
        _assert_spec_compatible(B_full, spec)
        inverse_transform_block_from_stdscale!(B_full, spec)
        disp_idx = _display_idx(p, var_count, spec.intercept_idx)
    else
        # No inversion needed; we don't know intercept index without a spec.
        # Assume intercept is at column 1 if you standardized nothing.
        disp_idx = isnothing(var_count) ? collect(1:p) : collect(1:min(var_count, p))
    end
    return B_full, disp_idx
end



##############################################################################################
#########################            sampling functions            ###########################
##############################################################################################


function sample_strata!(
    data::FullyAsymmetricOptimizedPanelData, g_star_flat::Vector{Int},
    alpha_tweet_draw::Array{Float64,3}, alpha_retweet_draw::Array{Float64,3},
    gamma_tweet_draw::Matrix{Float64}, gamma_retweet_draw::Matrix{Float64},
    beta_draw::Matrix{Float64}, sigma_y_draw::Vector{Float64},
    y_c_t_effects_curr::Vector{Float64}, y_i_t_effects_curr::Vector{Float64},
    w_i_t_tweet_effects_curr::Vector{Float64}, w_i_t_retweet_effects_curr::Vector{Float64},
    s_i_t_tweet_effects_curr::Matrix{Float64}, s_i_t_retweet_effects_curr::Matrix{Float64},
    mu_R_curr::AbstractMatrix{Float64}, Sigma_R_curr::AbstractArray{Float64,3}
)
    # FIX: retweet-characteristic emission densities (were missing from the strata posterior)
    n_G = data.n_G
    emis = [MvNormal(Vector(mu_R_curr[g, :]), Symmetric(Matrix(Sigma_R_curr[g, :, :]))) for g in 1:n_G]

    # FIX: no more fixed-seed RNG vector rebuilt on every call (same uniforms every iteration)
    #      and no rngs[threadid()] (unsafe under @threads). Each task uses its own
    #      task-local RNG, seeded from the global seed -> thread-safe and reproducible.
    Threads.@threads for i in eachindex(data.individual_indices)
        r = data.individual_indices[i]
        isempty(r) && continue
        sample_individual_strata!(
            data, r, g_star_flat,
            alpha_tweet_draw, alpha_retweet_draw,
            gamma_tweet_draw, gamma_retweet_draw,
            beta_draw, sigma_y_draw,
            y_c_t_effects_curr, y_i_t_effects_curr,
            w_i_t_tweet_effects_curr, w_i_t_retweet_effects_curr,
            s_i_t_tweet_effects_curr, s_i_t_retweet_effects_curr,
            emis, Random.default_rng()
        )
    end
    return nothing
end

function sample_individual_strata!(
    data::FullyAsymmetricOptimizedPanelData, individual_range::UnitRange{Int},
    g_star_flat::Vector{Int},
    alpha_tweet_draw::Array{Float64,3}, alpha_retweet_draw::Array{Float64,3},
    gamma_tweet_draw::Matrix{Float64}, gamma_retweet_draw::Matrix{Float64},
    beta_draw::Matrix{Float64}, sigma_y_draw::Vector{Float64},
    y_c_t_effects::Vector{Float64}, y_i_t_effects::Vector{Float64},
    w_i_t_tweet_effects::Vector{Float64}, w_i_t_retweet_effects::Vector{Float64},
    s_i_t_tweet_effects::Matrix{Float64}, s_i_t_retweet_effects::Matrix{Float64},
    emis::AbstractVector{<:MvNormal},
    rng::AbstractRNG
)
    @inbounds @views begin
        tmp3 = zeros(Float64, 3)  # reused scratch for 3 non-reference logits
        range_length = length(individual_range)
        range_length == 0 && return

        # Loop directly on absolute time indices
        for (t_rel, t_abs) in enumerate(individual_range)
            g1 = data.lg1_flat[t_abs]
            g2 = data.lg2_flat[t_abs]
            if g1 == g2
                g_star_flat[t_abs] = g1
                continue
            end

            # indices and RE used at this time
            ict = data.c_t_indices[t_abs]
            iit = data.i_t_indices[t_abs]
            y_c_t = y_c_t_effects[ict]
            y_i_t = y_i_t_effects[iit]
            w_t_tweet = w_i_t_tweet_effects[iit]
            w_t_ret   = w_i_t_retweet_effects[iit]
            s_tweet   = s_i_t_tweet_effects[iit, :]
            s_ret     = s_i_t_retweet_effects[iit, :]
            w_now     = data.W_flat[t_abs]

            # RE for the t -> t+1 transition belong to obs t+1's user-day (FIX: was day t)
            has_next = t_rel < range_length
            iit_next = has_next ? data.i_t_indices[t_abs + 1] : iit
            s_tweet_next = s_i_t_tweet_effects[iit_next, :]
            s_ret_next   = s_i_t_retweet_effects[iit_next, :]

            # helper: log posterior for one candidate
            @inline function logpost(candidate::Int)
                lp = 0.0

                if w_now == 0
                    # Outcome (tweets only)
                    xout = data.X_outcome_flat[t_abs, :]
                    μ = dot(xout, beta_draw[candidate+1, :]) + y_c_t + y_i_t
                    σ2 = sigma_y_draw[candidate+1]^2
                    d  = data.Y_flat[t_abs] - μ
                    lp += -0.5 * (d*d/σ2 + LOG2PI + log(σ2))
                else
                    # FIX: retweet characteristics (retweets only)
                    lp += logpdf(emis[candidate+1], data.Y_retweet_flat[t_abs, :])
                end

                # Transition from previous + treatment (if not first period)
                if t_rel > 1
                    prev_g = g_star_flat[t_abs - 1]
                    prev_w = data.W_flat[t_abs - 1]
                    if prev_w == 0
                        α  = alpha_tweet_draw[prev_g+1, :, :]
                        xt = data.X_transition_tweet_flat[t_abs, :]
                        se = s_tweet
                    else
                        α  = alpha_retweet_draw[prev_g+1, :, :]
                        xt = data.X_transition_retweet_flat[t_abs, :]
                        se = s_ret
                    end
                    lp += transition_ll!(tmp3, α, xt, se, candidate)

                    # Treatment assignment likelihood
                    if prev_w == 0
                        xtw = data.X_treatment_tweet_flat[t_abs, :]
                        lin = dot(xtw, gamma_tweet_draw[candidate+1, :]) + w_t_tweet
                    else
                        xtr = data.X_treatment_retweet_flat[t_abs, :]
                        lin = dot(xtr, gamma_retweet_draw[candidate+1, :]) + w_t_ret
                    end
                    lp += probit_loglik(w_now, lin)
                end

                # Transition to next (if not last period)
                if has_next
                    next_g = g_star_flat[t_abs + 1]
                    if w_now == 0
                        α  = alpha_tweet_draw[candidate+1, :, :]
                        xt = data.X_transition_tweet_flat[t_abs + 1, :]
                        se = s_tweet_next
                    else
                        α  = alpha_retweet_draw[candidate+1, :, :]
                        xt = data.X_transition_retweet_flat[t_abs + 1, :]
                        se = s_ret_next
                    end
                    lp += transition_ll!(tmp3, α, xt, se, next_g)   # FIX: RE now in the normalizer
                end

                return lp
            end

            # compute log posteriors and sample between the two
            lp1 = logpost(g1)
            lp2 = logpost(g2)
            p1  = inv(1 + exp(lp2 - lp1))    # numerically stable two-class
            g_star_flat[t_abs] = (rand(rng) < p1) ? g1 : g2
        end
    end
    return nothing
end

function update_alpha_parameters!(data::FullyAsymmetricOptimizedPanelData,
                                  g_star_flat::Vector{Int},
                                  alpha_tweet_coefs::Array{Float64,3},
                                  alpha_retweet_coefs::Array{Float64,3},
                                  s_i_t_tweet_effects_curr::Matrix{Float64},
                                  s_i_t_retweet_effects_curr::Matrix{Float64},
                                  adaptation_dict::Dict, s; rng::AbstractRNG = Random.default_rng())

    @inbounds @views begin
        alpha_tweet_new   = copy(alpha_tweet_coefs)
        alpha_retweet_new = copy(alpha_retweet_coefs)
        # ---- CONTROL (W=0) ----
        for from_stratum in 0:3
            idxs = data.transition_indices[(0, from_stratum)]
            X  = Matrix(data.X_transition_tweet_flat[idxs, :])
            y  = g_star_flat[idxs]
            y = @. g_star_flat[idxs] + 1
            K1, p = size(alpha_tweet_coefs[from_stratum+1, :, :])
            S  = Matrix(s_i_t_tweet_effects_curr[data.i_t_indices[idxs], 1:K1])
            key = (:control, from_stratum)
            info = get!(adaptation_dict, key, AdaptationInfo())
            info.misc[:iter] = s
            if !haskey(info.misc, :logeps)
                seed_eps_from_X!(info, X)  # <- DO this once per block
            end
        
            coefs_cur = alpha_tweet_coefs[from_stratum+1, :, :]
        
            if size(X,1) < 5
                # prior-only update (X,S,y empty)
                X0 = zeros(Float64, 0, size(X,2))
                S0 = zeros(Float64, 0, K1)
                y0 = Int[]  # no data
                coefs_new, ll_new = mala_block_update_with_re!(X0, y0, coefs_cur, S0, info; rng=rng)
            else
                coefs_new, ll_new = mala_block_update_with_re!(X, y, coefs_cur, S, info; rng=rng)
            end
            alpha_tweet_new[from_stratum+1, :, :] = coefs_new
        end

        # ---- TREATMENT (W=1) ----
        for from_stratum in 0:3
            idxs = data.transition_indices[(1, from_stratum)]   # ← add this
            X  = Matrix(data.X_transition_retweet_flat[idxs, :])
            y  = g_star_flat[idxs]
            y = @. g_star_flat[idxs] + 1
            K1, p = size(alpha_retweet_coefs[from_stratum+1, :, :])
            S  = Matrix(s_i_t_retweet_effects_curr[data.i_t_indices[idxs], 1:K1])
            key = (:treat, from_stratum)
            info = get!(adaptation_dict, key, AdaptationInfo())
            info.misc[:iter] = s
            if !haskey(info.misc, :logeps)
                seed_eps_from_X!(info, X)  # <- DO this once per block
            end
            coefs_cur = alpha_retweet_coefs[from_stratum+1, :, :]
            # just before mala_block_update_with_re! for treatment:
            # @assert all( data.W_flat[data.tw[idxs] .- 1] .== 1 )  "W_{t-1}≠1 in treat block"
            # @assert all( g_star_flat[data.raw_indices[idxs] .- 1] .== from_stratum+1 ) "g_{t-1} mismatch"
            @assert all( (1 .<= y) .& (y .<= 4) ) "y out of range 1..4"
        
            if size(X,1) < 10
                X0 = zeros(Float64, 0, size(X,2))
                S0 = zeros(Float64, 0, K1)
                y0 = Int[]
                coefs_new, ll_new = mala_block_update_with_re!(X0, y0, coefs_cur, S0, info; rng=rng)
            else
                coefs_new, ll_new = mala_block_update_with_re!(X, y, coefs_cur, S, info; rng=rng)
            end
            alpha_retweet_new[from_stratum+1, :, :] = coefs_new
        end
        return alpha_tweet_new, alpha_retweet_new, adaptation_dict
    end
end
# --- hyperpriors (tight, stable) ---
const _σ_int  = 1.0     # intercept sd
const _σ_slp  = 0.5     # slope sd
const _σ2_int = _σ_int^2
const _σ2_slp = _σ_slp^2

# Numerically stable softmax returning K probs (K1+baseline)
@inline function _softmax_row!(dest::AbstractVector{Float64}, η::AbstractVector{Float64})
    # η has length K1 (baseline=0); dest length K1+1
    K1 = length(η); K = K1 + 1
    # compute max for stability (incl baseline 0)
    m = max(0.0, maximum(η))
    # baseline
    s = exp(-m); dest[K] = s
    @inbounds for k in 1:K1
        v = exp(η[k] - m); dest[k] = v; s += v
    end
    invs = 1.0 / s
    @inbounds for k in 1:K; dest[k] *= invs; end
    return dest
end

# Log-lik + gradient wrt a K1×p coefficient block (with RE offsets S)
function multinomial_ll_grad_with_re!(X::AbstractMatrix{Float64},        # n×p
                                      y::AbstractVector{Int},            # 1..K (K=K1+1)
                                      coefs::AbstractMatrix{Float64},    # K1×p
                                      S::AbstractMatrix{Float64},        # n×K1  (centered REs)
                                      ll_out::Base.RefValue{Float64},    # return slot
                                      G_out::AbstractMatrix{Float64})    # K1×p  (grad)
    @inbounds begin
        n, p = size(X); K1, p2 = size(coefs); @assert p==p2
        K = K1 + 1
        fill!(G_out, 0.0)
        ll = 0.0

        # work buffers
        η  = Vector{Float64}(undef, K1)
        pK = Vector{Float64}(undef, K)

        # one-hot minus prob residual for K1 classes
        for i in 1:n
            # η_k = (X[i,:]⋅coefs[k,:]) + S[i,k]
            @inbounds for k in 1:K1
                η[k] = dot(view(coefs,k,:), view(X,i,:)) + S[i,k]
            end
            _softmax_row!(pK, η)  # p over K classes

            yi = y[i]
            ll += log( max(pK[yi], eps()) )

            # residuals r_k = 1{yi==k} - p_k  (for k=1..K1 only)
            @inbounds for k in 1:K1
                rk = (yi == k ? 1.0 : 0.0) - pK[k]
                # accumulate grad: sum_i r_k * X[i,:]
                for j in 1:p
                    G_out[k,j] += rk * X[i,j]
                end
            end
            # baseline contributes via −p_baseline but no parameters here
        end

        ll_out[] = ll
        return nothing
    end
end

# Cheap diagonal preconditioner (approx Fisher diag + prior)
function diag_preconditioner(X::AbstractMatrix{Float64},
                             coefs::AbstractMatrix{Float64},
                             S::AbstractMatrix{Float64})
    n, p = size(X); K1, p2 = size(coefs); @assert p == p2
    η  = Vector{Float64}(undef, K1)
    pK = Vector{Float64}(undef, K1+1)
    w_acc = zeros(K1)

    if n > 0
        @inbounds for i in 1:n
            for k in 1:K1
                η[k] = dot(view(coefs,k,:), view(X,i,:)) + S[i,k]
            end
            _softmax_row!(pK, η)
            for k in 1:K1
                w_acc[k] += pK[k]*(1.0 - pK[k])
            end
        end
        @. w_acc = w_acc / n
    end

    # ---- NEW: don’t let Fisher vanish when softmax saturates
    w_floor = 1e-3
    @. w_acc = max(w_acc, w_floor)

    col2 = vec(sum(abs2, X; dims=1))  # p
    M = similar(coefs)
    @inbounds for k in 1:K1, j in 1:p
        prior_prec = (j==1 ? 1/_σ2_int : 1/_σ2_slp)
        fisher = w_acc[k] * col2[j] + prior_prec
        M[k,j] = 1.0 / max(fisher, 1e-8)
    end
    return M
end


# Preconditioned MALA proposal for one block
#
# FIX: the forward proposal and the density used in the MH ratio now match exactly.
#   Before: forward noise variance ϵ²·GAIN·M but log_q used ϵ²·M; forward drift used GAIN·M
#   and was clipped, backward drift used M and was not; θ' was clamped to ±12 (an atom
#   the ratio ignored); and M was evaluated only at θ (it depends on θ).
# Now: q(θ'|θ) = N(μ(θ), V(θ)) with μ(θ) = θ + clip(ϵ²/2 · M̃(θ)·∇logπ(θ)), V(θ) = ϵ²·M̃(θ),
#   M̃ = GAIN·M, the same function for the forward and backward moves; proposals outside
#   ±COEF_BOUND are rejected (equivalent to a truncated prior) instead of clamped.
const MALA_GAIN  = 2.0
const DRIFT_CLIP = 1.0      # max drift = DRIFT_CLIP × noise sd, per element
const COEF_BOUND = 12.0

function _logpost_and_grad(X, y, coefs, S)
    K1, p = size(coefs)
    ll_ref = Ref(0.0)
    G = zeros(K1, p)
    multinomial_ll_grad_with_re!(X, y, coefs, S, ll_ref, G)
    lp = ll_ref[]
    @inbounds for j in 1:p, k in 1:K1
        σ2 = (j == 1 ? _σ2_int : _σ2_slp)
        θ  = coefs[k, j]
        lp    += -0.5 * θ * θ / σ2
        G[k,j] += -θ / σ2
    end
    return lp, G
end

function _mala_mean_var(θ::AbstractMatrix{Float64}, G::AbstractMatrix{Float64},
                        M::AbstractMatrix{Float64}, ϵ::Float64)
    Mg    = MALA_GAIN .* M
    V     = (ϵ^2) .* Mg
    drift = (ϵ^2 / 2) .* Mg .* G
    maxst = DRIFT_CLIP .* sqrt.(V)
    drift = clamp.(drift, -maxst, maxst)
    return θ .+ drift, V
end

_log_q(x, μ, V) = sum(@. -0.5 * (x - μ)^2 / V - 0.5 * log(2π * V))

function mala_block_update_with_re!(X::AbstractMatrix{Float64}, y::AbstractVector{Int},
                                    current_coefs::AbstractMatrix{Float64},
                                    s_effects::AbstractMatrix{Float64},
                                    info::AdaptationInfo; rng::AbstractRNG)

    θ = Matrix(current_coefs)
    ϵ = mala_eps!(info)  # bounded, initialized if needed

    # --- current state ---
    lp_cur, G = _logpost_and_grad(X, y, θ, s_effects)
    M         = diag_preconditioner(X, θ, s_effects)
    μ_f, V_f  = _mala_mean_var(θ, G, M, ϵ)

    # --- forward proposal ---
    Z = similar(θ); randn!(rng, Z)
    θ_prop = μ_f .+ sqrt.(V_f) .* Z

    accepted = false
    lp_out   = lp_cur
    if all(abs.(θ_prop) .<= COEF_BOUND)
        # --- proposal state + reverse move (same functions, evaluated at θ') ---
        lp_prop, Gp = _logpost_and_grad(X, y, θ_prop, s_effects)
        Mp          = diag_preconditioner(X, θ_prop, s_effects)
        μ_b, V_b    = _mala_mean_var(θ_prop, Gp, Mp, ϵ)

        log_ratio = (lp_prop - lp_cur) + (_log_q(θ, μ_b, V_b) - _log_q(θ_prop, μ_f, V_f))
        if isfinite(log_ratio) && log(rand(rng)) < log_ratio
            accepted = true
            lp_out   = lp_prop
        end
    end
    θ_out = accepted ? θ_prop : θ

    # --- bookkeeping + adaptation (adaptation stops at burn-in via :frozen/:warmup_done) ---
    update_adaptation_re!(info, accepted, lp_out)
    mala_adapt!(info, accepted; a_star=0.574)
    _ = rescue_eps!(info)
    return θ_out, lp_out
end


function update_adaptation_re!(info::AdaptationInfo, accepted::Bool, ll::Float64)
    # record outcome
    push!(info.acceptances, accepted)
    push!(info.recent_ll,   ll)
    info.n_attempts  += 1
    info.n_accepted  += accepted ? 1 : 0

    # keep sliding window (50)
    if length(info.acceptances) > 50
        info.acceptances = info.acceptances[end-49:end]
        info.recent_ll   = info.recent_ll[end-49:end]
    end

    # compute recent acceptance (window last 20)
    if !isempty(info.acceptances)
        w = min(length(info.acceptances), 20)
        recent = view(info.acceptances, (length(info.acceptances)-w+1):length(info.acceptances))
        r = sum(recent) / w
        if isfinite(r)
            # exponential moving average for display
            α = 0.2
            info.acceptance_rate = (1-α)*info.acceptance_rate + α*r
        end
    end

    # Important: do NOT tune `info.scale` here when using MALA.
    # MALA step-size is adapted inside the proposer via `info.misc[:eps]`.
    return nothing
end

function mala_eps!(info::AdaptationInfo; eps0=0.05, eps_min=0.001, eps_max=0.8)
    if !haskey(info.misc, :logeps)
        info.misc[:logeps] = log(eps0)
        info.misc[:iter]   = 0
        info.misc[:frozen] = false
        info.misc[:warmup_done] = false
    end
    ϵ = exp(info.misc[:logeps])
    return clamp(ϵ, eps_min, eps_max)
end


function rescue_eps!(info::AdaptationInfo; low=0.30, high=0.70,
                     eps_min=0.001, eps_max=0.8)
    if get(info.misc, :frozen, false) || get(info.misc, :warmup_done, false)
        # Do nothing once frozen / post-warmup
        return haskey(info.misc, :logeps) ? exp(info.misc[:logeps]) : mala_eps!(info)
    end

    if !haskey(info.misc, :logeps); _ = mala_eps!(info); end
    ε = exp(info.misc[:logeps])
    r = getfield(info, :acceptance_rate)
    if isfinite(r)
        if r < low
            ε = max(ε * 0.5, eps_min)
        elseif r > high
            ε = min(ε * (1.2 + 2.0*(r - high)), eps_max)
        end
        info.misc[:logeps] = log(ε)
    end
    return ε
end



function seed_eps_from_X!(info::AdaptationInfo, X::AbstractMatrix; c=0.04, eps_min=0.001, eps_max=0.10)
    n, _ = size(X)
    s = sqrt(sum(abs2, X) / max(n,1))
    info.misc[:logeps] = log( clamp(c / max(s, 1e-6), eps_min, eps_max) )
end

function mala_adapt!(info::AdaptationInfo, accepted::Bool;
                     a_star::Float64=0.574, c::Float64=0.05,
                     eps_min::Float64=0.005, eps_max::Float64=0.20)
    if !haskey(info.misc, :logeps); _ = mala_eps!(info); end
    if get(info.misc, :frozen, false); return; end
    # stop adapting after warmup if you want:
    if get(info.misc, :warmup_done, false); return; end

    t = info.misc[:iter] = info.misc[:iter] + 1
    γ = c / sqrt(t)
    info.misc[:logeps] += γ * ((accepted ? 1.0 : 0.0) - a_star)

    # keep within bounds
    log_lo, log_hi = log(eps_min), log(eps_max)
    info.misc[:logeps] = clamp(info.misc[:logeps], log_lo, log_hi)
    return
end

function freeze_mala!(adaptation_dict::Dict)
    for (_, info) in adaptation_dict
        if !haskey(info.misc, :logeps); _ = mala_eps!(info); end
        info.misc[:frozen] = true
    end
end
function unfreeze_mala!(adaptation_dict::Dict)
    for (_, info) in adaptation_dict
        if !haskey(info.misc, :logeps); _ = mala_eps!(info); end
        info.misc[:frozen] = false
    end
end

mala_status(info::AdaptationInfo) = (;
    eps      = haskey(info.misc,:logeps) ? exp(info.misc[:logeps]) : NaN,
    frozen   = get(info.misc, :frozen, false),
    acc_recent = getfield(info, :acceptance_rate)  # or info.acceptance_rate if field exists
)

# # ---- proposal step with reused buffers ----
# function regularized_block_update_with_re!(X::AbstractMatrix{Float64}, y::AbstractVector{Int},
#                                            current_coefs::AbstractMatrix{Float64},
#                                            s_effects::AbstractMatrix{Float64},
#                                            info::AdaptationInfo, n_obs::Int,
#                                            logits::AbstractMatrix{Float64},
#                                            proposal_flat::Vector{Float64},
#                                            proposed_coefs::AbstractMatrix{Float64};
#                                            rng::AbstractRNG = Random.default_rng())
#     @inbounds begin
#         K1, p = size(current_coefs)                    # K1 = non-ref categories
#         ll_current = multinomial_loglik_with_re!(logits, X, y, current_coefs, s_effects)

#         # proposal_flat := vec(current) + scale * randn!
#         # copy current into proposal_flat
#         for j in 1:p, i in 1:K1
#             proposal_flat[(j-1)*K1 + i] = current_coefs[i, j]
#         end
#         randn!(rng, proposal_flat)
#         for j in 1:p, i in 1:K1
#             idx = (j-1)*K1 + i
#             proposal_flat[idx] = current_coefs[i, j] + info.scale * proposal_flat[idx]
#         end

#         # reshape into proposed_coefs (with clamp in-place)
#         for j in 1:p, i in 1:K1
#             proposed_coefs[i, j] = clamp(proposal_flat[(j-1)*K1 + i], -15.0, 15.0)
#         end

#         ll_proposed = multinomial_loglik_with_re!(logits, X, y, proposed_coefs, s_effects)

#         # weak Gaussian prior centered at 0
#         μ0  = 0.0
#         # σ2  = 4.0
#         σ2_int   = 9.0   # sd  on intercept column
#         σ2_slope = 4.0   # sd  on slopes (since X are normalized)

#         pc  = 0.0
#         pp  = 0.0
#         for j in 1:p, i in 1:K1
#             σ2c = (j == 1 ? σ2_int : σ2_slope)
#             zc = current_coefs[i, j]  - μ0; pc -= 0.5 * (zc*zc) / σ2c
#             σ2p = (j == 1 ? σ2_int : σ2_slope)
#             zp = proposed_coefs[i, j] - μ0; pp -= 0.5 * (zp*zp) / σ2p
#         end

#         log_ratio = (ll_proposed - ll_current) + (pp - pc)
#         if isfinite(log_ratio) && log_ratio > -50.0
#             acc = log_ratio >= 0 ? 1.0 : exp(log_ratio)
#             if rand(rng) < acc
#                 update_adaptation_re!(info, true, ll_proposed)
#                 return proposed_coefs, true, ll_proposed
#             end
#         end
#         update_adaptation_re!(info, false, ll_current)
#         return current_coefs, false, ll_current
#     end
# end


#  adaptation info structure and acceptance rate tracking

# function update_adaptation_aggressive!(info::AdaptationInfo, accepted::Bool, ll::Float64)
# function update_adaptation_re!(info::AdaptationInfo, accepted::Bool, ll::Float64)
#     """More aggressive adaptation for better mixing"""
#     push!(info.acceptances, accepted)
#     push!(info.recent_ll, ll)
#     info.n_attempts += 1
#     if accepted
#         info.n_accepted += 1
#     end
    
#     # Keep only recent history
#     if length(info.acceptances) > 50
#         info.acceptances = info.acceptances[end-49:end]
#         info.recent_ll = info.recent_ll[end-49:end]
#     end
    
#     # More aggressive adaptive scaling
#     if length(info.acceptances) >= 20
#         recent_rate = mean(info.acceptances[max(1, end-19):end])
        
#         # Target acceptance rate: 0.3-0.5 for multivariate proposals
#         if recent_rate < 0.15
#             info.scale *= 0.8
#         elseif recent_rate < 0.25
#             info.scale *= 0.95
#         elseif recent_rate > 0.6
#             info.scale *= 1.15
#         elseif recent_rate > 0.45
#             info.scale *= 1.05
#         # Sweet spot 0.25-0.45: small adjustments
#         elseif recent_rate < 0.3
#             info.scale *= 0.98
#         elseif recent_rate > 0.4
#             info.scale *= 1.02
#         end
        
#         info.acceptance_rate = recent_rate
#     end
    
#     # Less conservative bounds - allow larger proposals
#     info.scale = clamp(info.scale, 0.005, 2.0)  # Much higher upper bound
# end
# function update_adaptation!(info::AdaptationInfo, accepted::Bool; target=0.28)
#     info.n_attempts += 1
#     info.n_accepted += accepted ? 1 : 0
#     # Robbins–Monro on log-scale
#     η = 1.0 / (10.0 + info.n_attempts)   # stepsize decays
#     log_scale = log(info.scale) + η * ((accepted ? 1.0 : 0.0) - target)
#     info.scale = clamp(exp(log_scale), 1e-4, 5.0)
#     info.acceptance_rate = info.n_accepted / info.n_attempts
#     return info
# end

function update_adaptation!(info::AdaptationInfo, accepted::Bool, ll::Float64)
    """Update adaptation information"""
    push!(info.acceptances, accepted)
    push!(info.recent_ll, ll)
    info.n_attempts += 1
    if accepted
        info.n_accepted += 1
    end
    
    # Keep only recent history
    if length(info.acceptances) > 100
        info.acceptances = info.acceptances[end-99:end]
        info.recent_ll = info.recent_ll[end-99:end]
    end

    # FIX: stop adapting the RW scale after burn-in (it used to adapt forever)
    get(info.misc, :frozen, false) && return info.scale

    # Adaptive scaling - more aggressive
    if length(info.acceptances) >= 20
        recent_rate = mean(info.acceptances[max(1, end-19):end])
        
        if recent_rate < 0.15  # Too low
            info.scale *= 0.7
        elseif recent_rate < 0.20  # Still low
            info.scale *= 0.9
        elseif recent_rate > 0.6  # Too high
            info.scale *= 1.3
        elseif recent_rate > 0.4  # Good range
            info.scale *= 1.05
        end
        
        # Update acceptance rate
        info.acceptance_rate = recent_rate
    end
    
    # Constrain scale
    # info.scale = clamp(info.scale, 0.001, 0.5)
    info.scale = clamp(info.scale, 0.01, 1)
end


# ----- single MH update for one s-vector (tweet OR retweet); in-place & buffered -----
function mh_update_s!(
    indices::AbstractVector{Int},
    g_star_flat::AbstractVector{Int},
    Xmat::AbstractMatrix{Float64},
    alpha_coefs::Array{Float64,3},
    s_vec::AbstractVector{Float64},      # mutated in place
    sigma_vec::AbstractVector{Float64},
    info::AdaptationInfo,
    tmp::AbstractVector{Float64},        # length K workspace
    proposal::AbstractVector{Float64};   # length K workspace
    rng::AbstractRNG = Random.default_rng()
)
    @inbounds begin
        # If this block has no usable observations (all t<=1), draw from prior
        has_data = false
        for t in indices
            if t > 1; has_data = true; break; end
        end
        if !has_data
            randn!(rng, s_vec)
            # for k in 1:length(s_vec)
            #     s_vec[k] *= sigma_vec[k]
            # end
            @inbounds @simd for k in eachindex(s_vec)
                s_vec[k] *= sigma_vec[k]     # s = σ .* ϵ
            end
            return s_vec, info
        end

        # current posterior log-prob
        ll_cur = re_block_loglik!(indices, g_star_flat, Xmat, alpha_coefs, s_vec, tmp)
        pen_cur = 0.0
        for k in 1:length(s_vec)
            r = s_vec[k] / sigma_vec[k]
            pen_cur += r*r
        end
        lp_cur = ll_cur - 0.5 * pen_cur

        # proposal: s' = s + scale * N(0, I)
        randn!(rng, proposal)
        # for k in 1:length(s_vec)
        #     proposal[k] = s_vec[k] + info.scale * proposal[k]
        # end
        @inbounds @simd for k in eachindex(proposal)
            proposal[k] = s_vec[k] + info.scale * sigma_vec[k] * proposal[k]
        end

        ll_prop = re_block_loglik!(indices, g_star_flat, Xmat, alpha_coefs, proposal, tmp)
        pen_prop = 0.0
        for k in 1:length(proposal)
            r = proposal[k] / sigma_vec[k]
            pen_prop += r*r
        end
        lp_prop = ll_prop - 0.5 * pen_prop

        loga = lp_prop - lp_cur
        if isfinite(loga) && log(rand(rng)) < loga
            update_adaptation!(info, true, lp_prop)
            for k in 1:length(s_vec)
                s_vec[k] = proposal[k]
            end
        else
            update_adaptation!(info, false, lp_cur)
        end
        # target_for(K) = K==1 ? 0.44 : (K<=3 ? 0.35 : (K<=10 ? 0.28 : 0.234))

        # if isfinite(loga) && log(rand(rng)) < loga
        #     s_vec .= proposal
        #     update_adaptation!(info, true; target=target_for(length(s_vec)))
        # else
        #     update_adaptation!(info, false; target=target_for(length(s_vec)))
        # end
        return s_vec, info
    end
end

# ----- main driver; in-place, no filtered copies or collect() -----
function update_s_i_t_effects!(
    data::FullyAsymmetricOptimizedPanelData,
    g_star_flat::Vector{Int},
    alpha_tweet_curr::Array{Float64,3},
    alpha_retweet_curr::Array{Float64,3},
    sigma_s_i_t_tweet_curr::Vector{Float64},
    sigma_s_i_t_retweet_curr::Vector{Float64},
    s_i_t_tweet_effects_prev::Matrix{Float64},
    s_i_t_retweet_effects_prev::Matrix{Float64},
    adaptation_re::Dict;
    rng::AbstractRNG = Random.default_rng()
)
    @inbounds @views begin
        s_i_t_tweet_new   = copy(s_i_t_tweet_effects_prev)
        s_i_t_retweet_new = copy(s_i_t_retweet_effects_prev)

        K = size(s_i_t_tweet_new, 2)               # n_G-1
        tmp      = Vector{Float64}(undef, K)       # shared work buffers
        proposal = Vector{Float64}(undef, K)

        for it_idx in 1:data.n_i_t
            # ---- tweet (prev W=0) ----
            idxs_t = data.tweet_obs_by_it[it_idx]  # no allocation; we skip t<=1 inside MH
            key_t  = (:control, it_idx)
            info_t = get!(adaptation_re, key_t, AdaptationInfo())
            s_row_t = s_i_t_tweet_new[it_idx, :]   # row view, updated in place

            mh_update_s!(idxs_t, g_star_flat, data.X_transition_tweet_flat, alpha_tweet_curr,
                         s_row_t, sigma_s_i_t_tweet_curr, info_t, tmp, proposal; rng=rng)
            adaptation_re[key_t] = info_t
            # s_i_t_tweet_new[it_idx] = clamp(s_i_t_tweet_new[it_idx], -5.0, 5.0)

            # ---- retweet (prev W=1) ----
            idxs_r = data.retweet_obs_by_it[it_idx]
            key_r  = (:treat, it_idx)
            info_r = get!(adaptation_re, key_r, AdaptationInfo())
            s_row_r = s_i_t_retweet_new[it_idx, :]
            # s_i_t_retweet_new[it_idx] = clamp(s_i_t_retweet_new[it_idx], -5.0, 5.0)

            mh_update_s!(idxs_r, g_star_flat, data.X_transition_retweet_flat, alpha_retweet_curr,
                         s_row_r, sigma_s_i_t_retweet_curr, info_r, tmp, proposal; rng=rng)
            adaptation_re[key_r] = info_r
        end

        return s_i_t_tweet_new, s_i_t_retweet_new, adaptation_re
    end
end

function recenter_s_parameters!(alpha_tweet_new, alpha_retweet_new,s_i_t_tweet_new, s_i_t_retweet_new,data)
    # ---------- recenter & intercept-shift ----------
    for g in 1:(data.n_G-1)
        m = mean(s_i_t_tweet_new[:,g])
        s_i_t_tweet_new[:,g] .-= m
        alpha_tweet_new[:,g, 1] .+= m        # keep likelihood unchanged
    
        m = mean(s_i_t_retweet_new[:,g])
        s_i_t_retweet_new[:,g] .-= m
        alpha_retweet_new[:,g, 1] .+= m        # keep likelihood unchanged
    end
end


function update_beta!(
    data::FullyAsymmetricOptimizedPanelData,
    g_star_flat::Vector{Int},                # (unused here; can be removed if not needed elsewhere)
    beta::Matrix{Float64},                   # <-- updated IN-PLACE
    sigma_y_prev::Vector{Float64},           # (unused here)
    y_c_t_effects_curr::Vector{Float64},
    y_i_t_effects_curr::Vector{Float64};
    λ_global::Float64 = .1,                 # ridge on global fit
    λ_stratum::Float64 = 1.0,                # prior precision per stratum (ridge)
    min_obs_pad::Int = 5,                    # need at least k + min_obs_pad rows for stratum fit
    seed::Int = 0,                           # reproducible per-call RNG for threads
    use_threads::Bool = true
)
    n_G, k = data.n_G, data.k_outcome

    # --- 1) Precompute y residuals for ALL obs: y_tilde = y - (c_t + i_t) ---
    @views begin
        y_flat        = data.Y_flat
        c_idx         = data.c_t_indices
        i_idx         = data.i_t_indices
    end
    y_tilde_flat = similar(data.Y_flat)  # one allocation for the sweep
    @inbounds @simd for obs in eachindex(y_flat)
        y_tilde_flat[obs] = y_flat[obs] - (y_c_t_effects_curr[c_idx[obs]] + y_i_t_effects_curr[i_idx[obs]])
    end

    # --- 2) Collect all (untreated) indices once (no repeated append! loops) ---
    # If you can pre-store this in `data.all_outcome_indices`, use that instead.
    all_idx = Vector{Int}()
    sizehint!(all_idx, sum(length(data.outcome_indices[g]) for g in 0:(n_G-1)))
    for g in 0:(n_G-1)
        append!(all_idx, data.outcome_indices[g])
    end

    # --- 3) Global ridge regression (shrinkage target) ---
    global_beta = zeros(k)
    if length(all_idx) > 2k
        Xg = data.X_outcome_flat[all_idx, :]
        yg = y_tilde_flat[all_idx]

        # Workspace for global fit (thread-agnostic, done once)
        XtX_g = Matrix{Float64}(undef, k, k)
        Xty_g = Vector{Float64}(undef, k)

        # XtX_g = Xg'Xg ; Xty_g = Xg'yg
        BLAS.gemm!('T','N', 1.0, Xg, Xg, 0.0, XtX_g)
        for d in 1:k
            XtX_g[d,d] += λ_global
        end
        BLAS.gemv!('T', 1.0, Xg, yg, 0.0, Xty_g)

        Fg = cholesky!(Symmetric(XtX_g))
        global_beta .= Fg \ Xty_g
        
    else
        # Not enough data; intercept-only fallback
        if !isempty(all_idx)
            global_beta[1] = mean(@view data.Y_flat[all_idx])
        end
    end

    # --- 4) Per-stratum updates  ---
    # Prepare a per-thread workspace (tiny: O(k^2) + O(k))
    rng = seed == 0 ? Random.default_rng() : MersenneTwister(seed)
    nT  = use_threads ? nthreads() : 1
    ws_per_thread = [HBRegWS(zeros(k,k), zeros(k), zeros(k)) for _ in 1:nT]
    # ws_per_thread = [HBRegWS(Matrix{Float64}(undef, k, k), 
    #                      Vector{Float64}(undef, k), 
    #                      Vector{Float64}(undef, k)) for _ in 1:nT]
    # for ws in ws_per_thread
    #     @assert size(ws.XtX) == (k, k) "Workspace XtX wrong size: $(size(ws.XtX)) vs ($k, $k)"
    #     @assert length(ws.Xty) == k "Workspace Xty wrong size: $(length(ws.Xty)) vs $k"
    #     @assert length(ws.z) == k "Workspace z wrong size: $(length(ws.z)) vs $k"
    # end
    # We'll fill beta[g+1, :] in-place
    for g in 0:(n_G-1)
        tid = threadid()
        ws  = ws_per_thread[tid]
        idx = data.outcome_indices[g]
        n_g = length(idx)
        τg  = 1.0 / (sigma_y_prev[g+1]^2 + 1e-12)

        if n_g >= (k + min_obs_pad)
            Xg = data.X_outcome_flat[idx, :]  # Instead of copy()
            yg = y_tilde_flat[idx]
 
            # sample β_g ~ N(μ, Λ^{-1}) with ridge prior λ_stratum I
            βg = Vector{Float64}(undef, k)
            hierarchical_bayesian_regression!(βg, Xg, yg, ws,τg;λ=λ_stratum)
            @inbounds beta[g + 1, :] .= βg
        else
            @inbounds beta[g + 1, :] .= global_beta
        end
    end

    return beta  # updated in-place
end


function update_y_i_t_effects!(data::FullyAsymmetricOptimizedPanelData,
                               g_star_flat::Vector{Int},
                               beta_current::Matrix{Float64},
                               sigma_y_current::Vector{Float64},
                               sigma_y_i_t_current::Float64,
                               y_i_t_effects_prev::Vector{Float64},
                               y_c_t_effects_curr::Vector{Float64})

    y_i_t_effects_new = copy(y_i_t_effects_prev)
    predicted = Float64[]
    residuals = Float64[]

    for it_idx in 1:data.n_i_t
        obs_indices = data.it_obs_indices[it_idx]
        n_obs = length(obs_indices)

        if n_obs > 0
            resize!(predicted, n_obs)
            resize!(residuals, n_obs)

            @inbounds for j in 1:n_obs
                obs_idx = obs_indices[j]
                g_t = g_star_flat[obs_idx]
                X = @view data.X_outcome_flat[obs_idx, :]
                predicted[j] = dot(X, beta_current[g_t + 1, :]) + y_c_t_effects_curr[data.c_t_indices[obs_idx]]
                residuals[j] = data.Y_flat[obs_idx] - predicted[j]
            end

            # FIX: posterior mean was sum(r)/prec_post (missing the 1/σ² weights), which shrank
            #      the effects by ~σ². Exact conjugate update with stratum-specific σ²:
            precision_lik = 0.0
            weighted_sum  = 0.0
            @inbounds for j in 1:n_obs
                w = 1.0 / sigma_y_current[g_star_flat[obs_indices[j]] + 1]^2
                precision_lik += w
                weighted_sum  += w * residuals[j]
            end
            precision_prior = 1.0 / sigma_y_i_t_current^2
            precision_post = precision_lik + precision_prior

            μ_post = weighted_sum / precision_post
            σ²_post = 1.0 / precision_post
            y_i_t_effects = μ_post + randn() * sqrt(σ²_post)
            y_i_t_effects_new[it_idx] = clamp(y_i_t_effects, -5.0, 5.0)
        else
            y_i_t_effects_new[it_idx] = randn() * sigma_y_i_t_current
        end
    end


    
    return y_i_t_effects_new
end

function update_y_c_t_effects!(data::FullyAsymmetricOptimizedPanelData, 
                               g_star_flat::Vector{Int},
                               beta_current::Matrix{Float64}, 
                               sigma_y_current::Vector{Float64},
                               sigma_y_c_t_current::Float64,
                               y_c_t_effects_prev::Vector{Float64},
                               y_i_t_effects_curr::Vector{Float64})

    y_c_t_effects_new = copy(y_c_t_effects_prev)
    predicted = Float64[]
    residuals = Float64[]

   for ct_idx in 1:data.n_c_t
        obs_indices = data.ct_obs_indices[ct_idx]
        n_obs = length(obs_indices)

        if n_obs > 0
            resize!(predicted, n_obs)
            resize!(residuals, n_obs)

            @inbounds for j in 1:n_obs
                obs_idx = obs_indices[j]
                g_t = g_star_flat[obs_idx]
                X = @view data.X_outcome_flat[obs_idx, :]
                predicted[j] = dot(X, beta_current[g_t + 1, :]) + y_i_t_effects_curr[data.i_t_indices[obs_idx]]
                residuals[j] = data.Y_flat[obs_idx] - predicted[j]
            end

            # FIX: same correction as update_y_i_t_effects! (weights 1/σ²_g)
            precision_lik = 0.0
            weighted_sum  = 0.0
            @inbounds for j in 1:n_obs
                w = 1.0 / sigma_y_current[g_star_flat[obs_indices[j]] + 1]^2
                precision_lik += w
                weighted_sum  += w * residuals[j]
            end
            precision_prior = 1.0 / sigma_y_c_t_current^2
            precision_post = precision_lik + precision_prior

            μ_post = weighted_sum / precision_post
            σ²_post = 1.0 / precision_post

            y_c_t_effects = μ_post + randn() * sqrt(σ²_post)
            y_c_t_effects_new[ct_idx] = clamp(y_c_t_effects, -5.0, 5.0)
        else
            y_c_t_effects_new[ct_idx] = randn() * sigma_y_c_t_current
        end
    end

    return y_c_t_effects_new


end

function recenter_y_parameters!(beta_new,y_i_t_effects_new,y_c_t_effects_new)
    # ---------- recenter & intercept-shift ----------
    m = mean(y_i_t_effects_new)
    y_i_t_effects_new .-= m
    beta_new[:, 1] .+= m        # keep likelihood unchanged
    m = mean(y_c_t_effects_new)
    y_c_t_effects_new .-= m
    beta_new[:, 1] .+= m        # keep likelihood unchanged
end



# Enhanced data preparation for gamma estimation
function prepare_gamma_data!(data::FullyAsymmetricOptimizedPanelData, g_star_flat::Vector{Int})
    """Prepare data specifically for gamma estimation with proper indexing"""
    
    # Clear existing treatment indices
    for key in keys(data.treatment_indices)
        empty!(data.treatment_indices[key])
    end
    
    # Rebuild treatment assignment indices with proper logic
    for (i, individual_range) in enumerate(data.individual_indices)
        range_length = length(individual_range)
        
        if range_length <= 1
            continue  # Need at least 2 periods for treatment assignment
        end
        
        # Skip first period (no previous state to condition on)
        for t_rel in 1:(range_length-1)
            t_abs = individual_range[1] + t_rel 
            
            # Current stratum (for treatment assignment)
            g = g_star_flat[t_abs]
            
            # Add to treatment indices
            if haskey(data.treatment_indices, (g, 1))
                push!(data.treatment_indices[(g, 1)], t_abs)
            end
        end
    end
end



# ---- (a) Sample W* given current γ and w (Albert–Chib, probit) ----
function sample_Wstar_all!(
    data::FullyAsymmetricOptimizedPanelData,
    g_star_flat::Vector{Int},
    γ_tweet::Matrix{Float64}, γ_retweet::Matrix{Float64},
    w_tweet::Vector{Float64},  w_retweet::Vector{Float64}
)
    W_star_tweet   = fill(NaN, data.n_obs)
    W_star_retweet = fill(NaN, data.n_obs)

    for (i, inds) in enumerate(data.individual_indices)
        isempty(inds) && continue
        for t in inds
            data.has_prev_flat[t] || continue   # FIX: skip every user's first obs, not only t == 1
            gprev = g_star_flat[t-1] + 1
            if data.W_flat[t-1] == 0
                μ = dot( data.X_treatment_tweet_flat[t, :], γ_tweet[g_star_flat[t]+1, :]) +
                    w_tweet[data.i_t_indices[t]]
                is1 = (data.W_flat[t] == 1)
                # truncated N(μ,1): [0,∞) if is1 else (-∞,0]
                if is1
                    pL = cdf(STDN, -μ); u = clamp(pL + (1-pL)*rand(), P_EPS, 1-P_EPS)
                else
                    pU = cdf(STDN, -μ); u = clamp(pU*rand(), P_EPS, 1-P_EPS)
                end
                W_star_tweet[t] = μ + quantile(STDN, u)
            else
                μ = dot( data.X_treatment_retweet_flat[t, :],  γ_retweet[g_star_flat[t]+1, :]) +
                    w_retweet[data.i_t_indices[t]]
                is1 = (data.W_flat[t] == 1)
                if is1
                    pL = cdf(STDN, -μ); u = clamp(pL + (1-pL)*rand(), P_EPS, 1-P_EPS)
                else
                    pU = cdf(STDN, -μ); u = clamp(pU*rand(), P_EPS, 1-P_EPS)
                end
                W_star_retweet[t] = μ + quantile(STDN, u)
            end
        end
    end
    return W_star_tweet, W_star_retweet
end


function update_w_i_t_effects!(
    data::FullyAsymmetricOptimizedPanelData,
    g_star_flat::Vector{Int},
    gamma_tweet_curr::Matrix{Float64},
    gamma_retweet_curr::Matrix{Float64},
    sigma_w_i_t_tweet_curr::Float64,
    sigma_w_i_t_retweet_curr::Float64,
    w_i_t_tweet_prev::Vector{Float64},
    w_i_t_retweet_prev::Vector{Float64},
    W_star_tweet::Vector{Float64},
    W_star_retweet::Vector{Float64}
)
    @inbounds @views begin
        # we overwrite every entry; no need to copy the prev vectors
        w_tweet_new   = Vector{Float64}(undef, data.n_i_t)
        w_retweet_new = Vector{Float64}(undef, data.n_i_t)

        prec_prior_t = 1.0 / (sigma_w_i_t_tweet_curr^2)
        prec_prior_r = 1.0 / (sigma_w_i_t_retweet_curr^2)

        Threads.@threads for it_idx in 1:data.n_i_t
            # -------- tweet block (prev W = 0) --------
            sum_resid = 0.0
            n = 0
            for t in data.tweet_obs_by_it[it_idx]
                # guard in case t==1 exists in the list
                if t > 1
                    wst = W_star_tweet[t]
                    if isfinite(wst)
                        xrow  = data.X_treatment_tweet_flat[t, :]
                        grow  = gamma_tweet_curr[g_star_flat[t] + 1, :]
                        sum_resid += wst - dot(xrow, grow)
                        n += 1
                    end
                end
            end
            if n > 0
                prec_post = n + prec_prior_t
                μ_post    = sum_resid / prec_post
                w_tweet = μ_post + randn() / sqrt(prec_post)
                w_tweet_new[it_idx] = clamp(w_tweet, -5.0, 5.0)
            else
                w_tweet_new[it_idx] = randn() * sigma_w_i_t_tweet_curr
            end

            # -------- retweet block (prev W = 1) --------
            sum_resid = 0.0
            n = 0
            for t in data.retweet_obs_by_it[it_idx]
                if t > 1
                    wsr = W_star_retweet[t]
                    if isfinite(wsr)
                        xrow  = data.X_treatment_retweet_flat[t, :]
                        grow  = gamma_retweet_curr[g_star_flat[t] + 1, :]
                        sum_resid += wsr - dot(xrow, grow)
                        n += 1
                    end
                end
            end
            if n > 0
                prec_post = n + prec_prior_r
                μ_post    = sum_resid / prec_post
                w_retweet = μ_post + randn() / sqrt(prec_post)
                w_retweet_new[it_idx] = clamp(w_retweet, -5.0, 5.0)
            else
                w_retweet_new[it_idx] = randn() * sigma_w_i_t_retweet_curr
            end
        end

        
        return w_tweet_new, w_retweet_new
    end
end



# function update_gamma!(
#     data::FullyAsymmetricOptimizedPanelData,
#     g_star_flat::Vector{Int},
#     W_star_tweet::Vector{Float64}, W_star_retweet::Vector{Float64},
#     w_tweet::Vector{Float64},      w_retweet::Vector{Float64},
#     γ_tweet_prev::Matrix{Float64}, γ_retweet_prev::Matrix{Float64};
#     lambda::Float64 = 1.0
# )
#     γ_tweet_new   = copy(γ_tweet_prev)
#     γ_retweet_new = copy(γ_retweet_prev)
#     n_G = data.n_G

#     for g in 0:(n_G-1)
#         idx = get(data.treatment_indices, (g, 1), Int[])
#         isempty(idx) && continue

#         # prev W = 0
#         tweet_idx = [t for t in idx if t > 1 && data.W_flat[t-1] == 0 && isfinite(W_star_tweet[t])]
#         if length(tweet_idx) ≥ 3
#             Xg  = data.X_treatment_tweet_flat[tweet_idx, :]
#             rez = W_star_tweet[tweet_idx] .- w_tweet[data.i_t_indices[tweet_idx]]
#             β, ok = safe_ridge_normal_draw(Xg, rez; lambda=lambda)
#             if ok && all(isfinite.(β)); γ_tweet_new[g+1, :] = β; end
#         end

#         # prev W = 1
#         retweet_idx = [t for t in idx if t > 1 && data.W_flat[t-1] == 1 && isfinite(W_star_retweet[t])]
#         if length(retweet_idx) ≥ 3
#             Xg  = data.X_treatment_retweet_flat[retweet_idx, :]
#             rez = W_star_retweet[retweet_idx] .- w_retweet[data.i_t_indices[retweet_idx]]
#             β, ok = safe_ridge_normal_draw(Xg, rez; lambda=lambda)
#             if ok && all(isfinite.(β)); γ_retweet_new[g+1, :] = β; end
#         end
#     end
#     return γ_tweet_new, γ_retweet_new
# end

const LAMBDA_TWEET               = 1.0       # unchanged
const LAMBDA_RETWEET_S12         = 25.0      # stronger ridge for retweet, strata 1–2
const LAMBDA_RETWEET_S34         = 50.0      # even stronger for retweet, strata 3–4
const LAMBDA_MULT_IF_LARGE       = 5.0       # fallback multiplier if |β| too big
const BETA_ABS_CLAMP             = 10.0      # cap coefficients (η≈±10 is already saturated)
const SAFE_MIN_N                 = 3         # keep your current small-sample gate

function update_gamma!(
    data::FullyAsymmetricOptimizedPanelData,
    g_star_flat::Vector{Int},
    W_star_tweet::Vector{Float64}, W_star_retweet::Vector{Float64},
    w_tweet::Vector{Float64},      w_retweet::Vector{Float64},
    γ_tweet_prev::Matrix{Float64}, γ_retweet_prev::Matrix{Float64};
    lambda::Float64 = 1.0   # kept for backward-compat; used only for tweet
)
    γ_tweet_new   = copy(γ_tweet_prev)
    γ_retweet_new = copy(γ_retweet_prev)
    n_G = data.n_G

    Threads.@threads for g in 0:(n_G-1)
        idx = get(data.treatment_indices, (g, 1), Int[])
        isempty(idx) && continue

        # -----------------------------------------
        # prev W = 0  (tweet gate)  -- unchanged
        # -----------------------------------------
        tweet_idx = [t for t in idx if t > 1 && data.W_flat[t-1] == 0 && isfinite(W_star_tweet[t])]
        if length(tweet_idx) ≥ SAFE_MIN_N
            Xg  = data.X_treatment_tweet_flat[tweet_idx, :]
            rez = W_star_tweet[tweet_idx] .- w_tweet[data.i_t_indices[tweet_idx]]
            β, ok = safe_ridge_normal_draw(Xg, rez; lambda=lambda)  # same λ as before
            if ok && all(isfinite.(β))
                γ_tweet_new[g+1, :] = clamp.(β, -BETA_ABS_CLAMP, BETA_ABS_CLAMP)
            end
        end

        # -----------------------------------------
        # prev W = 1  (retweet gate)  -- small but key changes
        # -----------------------------------------
        retweet_idx = [t for t in idx if t > 1 && data.W_flat[t-1] == 1 && isfinite(W_star_retweet[t])]
        if length(retweet_idx) ≥ SAFE_MIN_N
            Xg  = data.X_treatment_retweet_flat[retweet_idx, :]
            rez = W_star_retweet[retweet_idx] .- w_retweet[data.i_t_indices[retweet_idx]]

            # stronger ridge for strata 3 & 4 (g=2 or 3), otherwise moderate
            lam = (g+1 ≥ 3) ? LAMBDA_RETWEET_S34 : LAMBDA_RETWEET_S12

            β, ok = safe_ridge_normal_draw(Xg, rez; lambda=lam)
            # FIX: removed the "redraw with 5× λ if |β| is large" step — a prior that depends
            #      on the draw is not a valid Gibbs step. The clamp stays as a numerical guard only.
            if ok && all(isfinite.(β))
                γ_retweet_new[g+1, :] = clamp.(β, -BETA_ABS_CLAMP, BETA_ABS_CLAMP)
            end
        end
    end
    return γ_tweet_new, γ_retweet_new
end


function recenter_w_parameters!(γ_tweet_new, γ_retweet_new,w_i_t_tweet_new, w_i_t_retweet_new)
    # ---------- recenter & intercept-shift ----------
    m = mean(w_i_t_tweet_new)
    w_i_t_tweet_new .-= m
    γ_tweet_new[:, 1] .+= m        # keep likelihood unchanged

    m = mean(w_i_t_retweet_new)
    w_i_t_retweet_new .-= m
    γ_retweet_new[:, 1] .+= m        # keep likelihood unchanged
end


# Fixed variance update functions
# FIX (prior): IG(4, 1) has prior mean σ² = 1/3 and pulled small RE sds up (σ_y_c_t ≈ 0.11
#      when the truth is 0.05). Default is now a weak IG(2, 0.01); change a0/b0 if needed.
const RE_IG_A0 = 2.0
const RE_IG_B0 = 0.01

function update_sigma_y_c_t!(y_c_t_effects::Vector{Float64}; a0=RE_IG_A0, b0=RE_IG_B0)
    effects_clean = y_c_t_effects[isfinite.(y_c_t_effects)]
    if length(effects_clean) == 0
        return 0.1
    end
    
    a, b = a0, b0
    a_post = max(a + length(effects_clean) / 2, 0.1)
    b_post = max(b + sum(effects_clean.^2) / 2, 1e-8)   # FIX: a 0.1 floor acted as a strong prior
    
    result = sqrt(rand(InverseGamma(a_post, b_post)))
    return clamp(result, 0.01, 10.0)
end

function update_sigma_y_i_t!(y_i_t_effects::Vector{Float64}; a0=RE_IG_A0, b0=RE_IG_B0)
    effects_clean = y_i_t_effects[isfinite.(y_i_t_effects)]
    if length(effects_clean) == 0
        return 0.1
    end
    
    a, b = a0, b0
    a_post = max(a + length(effects_clean) / 2, 0.1)
    b_post = max(b + sum(effects_clean.^2) / 2, 1e-8)   # FIX: a 0.1 floor acted as a strong prior
    
    result = sqrt(rand(InverseGamma(a_post, b_post)))
    return clamp(result, 0.01, 10.0)
end

function update_sigma_w_i_t!(w_i_t_effects::Vector{Float64}; a0=RE_IG_A0, b0=RE_IG_B0)
    # Clean the effects first - remove NaN and Inf values
    w_i_t_effects_clean = w_i_t_effects[isfinite.(w_i_t_effects)]
    
    if length(w_i_t_effects_clean) == 0
        return 0.1  # Default value if no valid effects
    end
    
    a, b = a0, b0
    a_post = a + length(w_i_t_effects_clean) / 2
    b_post = b + sum(w_i_t_effects_clean.^2) / 2
    
    # Ensure parameters are valid and positive
    a_post = max(a_post, 0.1)
    b_post = max(b_post, 1e-8)
    
    result = sqrt(rand(InverseGamma(a_post, b_post)))
    return clamp(result, 0.01, 10.0)  # Keep in reasonable bounds
end

function update_sigma_s_i_t!(s_i_t_effects::Matrix{Float64}; a0=RE_IG_A0, b0=RE_IG_B0)
    n_categories = size(s_i_t_effects, 2)
    sigmas = zeros(n_categories)
    
    for k in 1:n_categories
        effects_k = s_i_t_effects[:, k]
        a, b = a0, b0
        a_post = a + length(effects_k) / 2
        b_post = b + sum(effects_k.^2) / 2
        sigmas[k] = sqrt(rand(InverseGamma(a_post, b_post)))
    end
    
    return sigmas
end


"""
Quick pooled residual-variance estimate for σ_y prior scale S0.
Fits a small ridge on W==0 outcome rows and returns SSR and σ2_hat.
"""
function pooled_sigma2_guess(data; λ=10.0)
    idx = findall(data.W_flat .== 0)
    if length(idx) < size(data.X_outcome_flat,2) + 5
        return 1.0  # conservative fallback
    end
    X = data.X_outcome_flat[idx, :]
    y = data.Y_flat[idx]
    XtX = X'X + λ*I(size(X,2))
    β   = XtX \ (X'y)
    r   = y .- X*β
    σ2  = var(r; corrected=true)
    return isfinite(σ2) && σ2 > 0 ? σ2 : 1.0
end

function update_sigma!(
    data, g_star_flat, β::Matrix{Float64}, y_c_t::Vector{Float64}, y_i_t::Vector{Float64};
    ν0::Float64=8.0, S0::Float64=1.0, σ2_floor::Float64=0.001, σ2_cap::Float64=225.0
)
    nG = data.n_G
    sigma_new = similar(view(β, :, 1))  # Vector{Float64} length nG

    for g in 0:(nG-1)
        idx = data.outcome_indices[g]
        n = length(idx)

        if n ≤ 2
            α0 = ν0/2; β0 = S0/2
            σ2 = rand(InverseGamma(α0, β0))
        else
            X = data.X_outcome_flat[idx, :]
            y = data.Y_flat[idx]
            μ = X * β[g+1, :]

            r = similar(y)
            @inbounds for j in eachindex(idx)
                obs = idx[j]
                r[j] = y[j] - μ[j] - y_c_t[data.c_t_indices[obs]] - y_i_t[data.i_t_indices[obs]]
            end

            # Check for NaNs / Infs
            if any(isnan.(r)) || any(isinf.(r))
                @warn "Residuals contain NaN/Inf" g=g n=n
                @warn "β[g+1,:]" βrow=β[g+1, :]
                @warn "μ stats" min=minimum(μ) max=maximum(μ) anynan=any(isnan.(μ))
                @warn "y stats" min=minimum(y) max=maximum(y) anynan=any(isnan.(y))
                @warn "y_c_t, y_i_t" yc=y_c_t[data.c_t_indices[idx]] yi=y_i_t[data.i_t_indices[idx]]
            end

            SS   = max(sum(r.^2), 0.0)

            νn   = ν0 + n
            Sn   = S0 + SS
            αn   = νn/2
            βn   = Sn/2

            if αn <= 0 || βn <= 0 || isnan(αn) || isnan(βn)
                @warn "Invalid InverseGamma params" g=g αn=αn βn=βn n=n SS=SS
            end

            σ2   = rand(InverseGamma(αn, βn))
        end

        σ2 = clamp(σ2, σ2_floor, σ2_cap)
        
        if isnan(σ2)
            @error "σ2 became NaN after sampling" g=g
        end

        sigma_new[g+1] = sqrt(σ2)
    end

    return sigma_new
end


# NIW posterior helper
function _niw_posterior(pr::NIWPrior, X::AbstractMatrix)
    n, k = size(X)
    if n == 0
        return vec(pr.m0), pr.κ0, pr.ν0, Matrix(pr.S0)
    end
    m0   = vec(pr.m0)            # k
    S0   = Matrix(pr.S0)         # k×k
    xbar = vec(mean(X; dims=1))  # k

    # center columns
    Xc = X .- permutedims(xbar)  # n×k
    C  = Xc' * Xc                # k×k

    κn = pr.κ0 + n
    νn = pr.ν0 + n
    m̂ = (pr.κ0*m0 + n*xbar) / κn
    d  = xbar .- m0
    Ŝ  = S0 + C + (pr.κ0*n/κn) * (d * d')  # k×k

    return m̂, κn, νn, Ŝ
end

# sample (μ_g, Σ_g) for each g from NIW posterior
function update_retweet_emission_params!(
    data, g_star_flat::AbstractVector{Int},
    μ_R::Matrix{Float64},             # G × k_R
    Σ_R::Array{Float64,3},            # G × k_R × k_R
    prior::NIWPrior
)
    @assert size(μ_R,2) == data.k_retweet_char
    @assert size(Σ_R)   == (size(μ_R,1), data.k_retweet_char, data.k_retweet_char)
    @assert length(prior.m0) == data.k_retweet_char
    @assert size(prior.S0)   == (data.k_retweet_char, data.k_retweet_char)

    R = data.Y_retweet_flat        # n_obs × k_R
    kR = data.k_retweet_char
    G  = size(μ_R,1)

    @inbounds for g in 0:(G-1)
        # rows with W_t==1 and current stratum g
        idx = findall(i -> data.W_flat[i]==1 && g_star_flat[i]==g, 1:data.n_obs)

        if isempty(idx)
            # draw from PRIOR
            Σg = rand(InverseWishart(prior.ν0, Matrix(prior.S0)))
            Σ_R[g+1, :, :] .= Σg
            μ_R[g+1, :]    .= rand(MvNormal(vec(prior.m0), Symmetric(Σg / prior.κ0)))
        else
            # posterior NIW with group data
            Xg = R[idx, :]                        # n_g × k_R
            m̂, κn, νn, Ŝ = _niw_posterior(prior, Xg)
            Σg = rand(InverseWishart(νn, Ŝ))      # Σ | X
            Σ_R[g+1, :, :] .= Σg
            μ_R[g+1, :]    .= rand(MvNormal(m̂, Symmetric(Σg / κn)))  # μ | Σ, X
        end
    end
    return μ_R, Σ_R
end

# ------------------ helpers ------------------

function intercept_perm_from_reference_prediction(β::AbstractMatrix{<:Real})
    preds = β[:,1]
    p12 = preds[1] ≤ preds[2] ? (1,2) : (2,1)
    p34 = preds[3] ≤ preds[4] ? (3,4) : (4,3)
    return [p12[1], p12[2], p34[1], p34[2]]
end


function intercept_perm_from_reference_prob(γr::AbstractMatrix{<:Real})
    preds = γr[:,1]
    p13 = preds[1] >= preds[3] ? (1,3) : (3,1)
    p24 = preds[2] >= preds[4] ? (2,4) : (4,2)
    # FIX: pairs are (1,3) and (2,4), so they go to positions (1,3) and (2,4).
    #      The old layout [p12..., p34...] returned [1,3,2,4] (a swap) when nothing needed changing.
    return [p13[1], p24[1], p13[2], p24[2]]
end
const BASE  = 4                       # baseline destination (class 4)

@inline Φ(z) = cdf(STDN, z)


function perm_from_reference_prediction(β::AbstractMatrix{<:Real}, x_ref::AbstractVector{<:Real};ref_cols = 1)
    preds = β[:,1:ref_cols] * x_ref[1:ref_cols]
    p12 = preds[1] ≤ preds[2] ? (1,2) : (2,1)
    p34 = preds[3] ≤ preds[4] ? (3,4) : (4,3)
    return [p12[1], p12[2], p34[1], p34[2]]
end


function perm_from_reference_prob(γr::AbstractMatrix{<:Real}, x_ref::AbstractVector{<:Real};ref_cols = 1)
    
    logits = γr[:,1:ref_cols] * x_ref[1:ref_cols]
    if ref_cols > 1
        m = maximum(logits)
        w = exp.(logits .- m)
        preds = w ./ sum(w)  # reference probabilities for each stratum (vector length K)
    else 
        preds = logits
    end
 
    p13 = preds[1] >= preds[3] ? (1,3) : (3,1)
    p24 = preds[2] >= preds[4] ? (2,4) : (4,2)
    # FIX: pairs are (1,3) and (2,4), so they go to positions (1,3) and (2,4).
    #      The old layout [p12..., p34...] returned [1,3,2,4] (a swap) when nothing needed changing.
    return [p13[1], p24[1], p13[2], p24[2]]
end

# If you don't have x_ref handy, this makes a sensible one from your data (W==0 mean row)
function make_beta_xref_from_data(data)
    k = size(data.X_outcome_flat, 2)
    x_ref = zeros(k)
    mask = (data.W_flat .== 0)
    if any(mask)
        x_ref .= vec(mean(data.X_outcome_flat[mask, :], dims=1))
    else
        x_ref .= vec(mean(data.X_outcome_flat, dims=1))
    end
    # force intercept to 1 if present as the first column
    x_ref[1] = 1.0
    return x_ref
end

# If you don't have x_ref handy, this makes a sensible one from your data (W==0 mean row)
function make_gamma_xref_from_data(data,df)
    k = size(data.X_treatment_retweet_flat, 2)
    x_ref = zeros(k)
    mask = data.has_prev_flat .& (data.W_1_flat .== 1)   # FIX: from `data`, not `df`
    if any(mask)
        x_ref .= vec(mean(data.X_treatment_retweet_flat[mask, :], dims=1))
    else
        x_ref .= vec(mean(data.X_treatment_retweet_flat, dims=1))
    end
    # force intercept to 1 if present as the first column
    x_ref[1] = 1.0
    return x_ref
end

# ----- alpha permutation helpers -----

# Conjugate alpha by a label permutation and re-baseline to class G.
# A has shape (G, K1, p) with K1 = G-1, rows=from_state, cols=dest(excluding baseline)

@inline function _fix_baseline_label(P::Vector{Int}, base::Int=BASE)
    P[base] == base && return P
    j = findfirst(==(base), P)::Int
    Q = copy(P); Q[j], Q[base] = Q[base], Q[j]
    return Q
end

function _permute_alpha_block(A::Array{Float64,3}, perm::Vector{Int})
    G, K1, p = size(A); @assert K1 == G-1 "α must be G×(G-1)×p"
    @assert length(perm) == G
    P = _fix_baseline_label(perm, BASE)   # <-- keep label 4 as the baseline label
    bpos = findfirst(==(BASE), P)::Int    # where label 4 ends up among destination rows

    B = similar(A)
    @inbounds for f_old in 1:G
        # Build full G×p with old baseline row (label 4) == 0
        Afull = zeros(G, p)
        for d in 1:K1
            @views Afull[d, :] .= A[f_old, d, :]
        end
        # Permute destination labels (rows) with P
        Afull_p = Afull[P, :]

        # Re-baseline by subtracting the row where label 4 sits after perm (bpos)
        @views begin
            base_row = Afull_p[bpos, :]
            for d in 1:G
                Afull_p[d, :] .-= base_row
            end
        end

        # Pack back (drop the baseline destination row) and permute "from" → f_new
        f_new = P[f_old]
        d_new = 1
        for d in 1:G
            d == bpos && continue
            @views B[f_new, d_new, :] .= Afull_p[d, :]
            d_new += 1
        end
    end

    # Invariants (cheap safety checks)
    @assert P[BASE] == BASE "Baseline label 4 moved!"
    # Baseline row now zeros for every from-state:
    @inbounds for f in 1:G
        Afull_chk = zeros(G, p)
        for d in 1:K1
            @views Afull_chk[d, :] .= B[f, d, :]
        end
        @assert all(isapprox.(Afull_chk[BASE, :], 0.0; atol=1e-10))
    end

    return B
end

# s-effects (n_it × K1): permute destination labels and re-base against baseline COLUMN
function permute_s_cols(S::AbstractMatrix{<:Real}, P::Vector{Int})
    n, K1 = size(S); G = K1 + 1
    Pinv = invperm(P)

    # expand to n×G with baseline col = 0
    full = zeros(Float64, n, G)
    t = 1
    @inbounds for g in 1:G
        g == BASE && continue
        @views full[:, g] .= S[:, t]
        t += 1
    end

    # permute destination labels
    fullp = similar(full)
    @inbounds for gt in 1:G
        @views fullp[:, gt] .= full[:, Pinv[gt]]
    end

    # re-base by subtracting baseline column, then drop it
    out = zeros(Float64, n, K1)
    base_col = @view fullp[:, BASE]
    t = 1
    @inbounds for g in 1:G
        g == BASE && continue
        @views out[:, t] .= fullp[:, g] .- base_col   # column-wise subtract
        t += 1
    end
    return out
end


# apply inverse permutation to 0-based labels g[idxs], i.e., map ℓ -> invP[ℓ+1]-1
function apply_invperm_to_labels0!(g::AbstractVector{<:Integer},
                                   invP::AbstractVector{<:Integer},
                                   idxs)
    @inbounds for j in idxs
        ℓ = g[j]             # ℓ ∈ {0,1,2,3}
        g[j] = invP[ℓ + 1] - 1
    end
    return g
end

function adjust_strata_perm!(Pβ::AbstractVector{<:Integer},
                             Pγ::AbstractVector{<:Integer},
                             g_star_flat::AbstractVector{<:Integer},
                             data)

    @assert length(Pβ) == 4 && length(Pγ) == 4 "Permutations must be length 4."
    @assert all(∈(1:4), Pβ) && all(∈(1:4), Pγ) "Perm entries must be in 1:4."
    @assert all(∈(0:3), g_star_flat) "g_star_flat must contain labels in 0:3."

    # previous action (0=tweet, 1=retweet)
    wprev = if hasproperty(data, :W_t_1_flat)
        getfield(data, :W_t_1_flat)
    elseif hasproperty(data, :W_1_flat)
        getfield(data, :W_1_flat)
    else
        error("data must have :W_t_1_flat or :W_1_flat")
    end
    @assert length(wprev) == length(g_star_flat) "Length mismatch: wprev vs g_star_flat."

    invPβ = invert_perm(Pβ)   # maps old 1..4 -> new 1..4
    invPγ = invert_perm(Pγ)

    idx_tweet   = findall(==(0), wprev)
    idx_retweet = findall(==(1), wprev)

    if !isempty(idx_tweet)
        apply_invperm_to_labels0!(g_star_flat, invPβ, idx_tweet)
    end
    if !isempty(idx_retweet)
        apply_invperm_to_labels0!(g_star_flat, invPγ, idx_retweet)
    end
    return g_star_flat
end
function invert_perm(P::AbstractVector{<:Integer})
    @assert length(P) == 4 "Expected a 4-element permutation."
    invP = similar(P)
    @inbounds for (pos, val) in pairs(P)   # pos=new position, val=old label (1..4)
        invP[val] = pos                    # old label -> new label
    end
    return invP
end
function relabel_current_draw!(
    β_new::AbstractMatrix{Float64},
    γ_tweet_new::AbstractMatrix{Float64},
    γ_retweet_new::AbstractMatrix{Float64},
    σ_new::AbstractVector{Float64},
    α_tweet_new::Array{Float64,3},
    α_retweet_new::Array{Float64,3},
    s_tweet_new::AbstractMatrix{Float64},
    s_retweet_new::AbstractMatrix{Float64},
    μ_R_new::AbstractMatrix{Float64},
    Σ_R_new::Array{Float64,3},
    g_star_flat,
    data,beta_x_ref,gamma_x_ref;intercept_based=false
)
    # 1) β-based within-pair permutation
    if intercept_based
        Pβ = intercept_perm_from_reference_prediction(β_new)   # your function
        Pγ = intercept_perm_from_reference_prob(γ_retweet_new)   # length 4
    else
        Pβ = perm_from_reference_prediction(β_new, beta_x_ref)   # your function
        Pγ = perm_from_reference_prob(γ_retweet_new, gamma_x_ref)   # length 4
    end

    σ_new[:]               = σ_new[Pβ]
    β_new[:, :]            = β_new[Pβ, :]
    γ_tweet_new[:, :]      = γ_tweet_new[Pβ, :]
    γ_retweet_new[:, :]    = γ_retweet_new[Pγ, :]
    α_tweet_new[:, :, :]   = _permute_alpha_block(α_tweet_new,   Pβ)
    α_retweet_new[:, :, :] = _permute_alpha_block(α_retweet_new, Pγ)
    s_tweet_new[:, :]      = permute_s_cols(s_tweet_new,   Pβ)
    s_retweet_new[:, :]    = permute_s_cols(s_retweet_new, Pγ)
    μ_R_new[:, :]          = μ_R_new[Pγ, :]
    Σ_R_new[:, :, :]       = Σ_R_new[Pγ, :, :]

    adjust_strata_perm!(Pβ, Pγ, g_star_flat, data)
    
    return nothing
end
#########################################################################################
#########################            GIBBS SAMPLER            ###########################
#########################################################################################



"""
Standardize the design matrices in place (if `normalize`) and build the block specs
used to transform draws back to the original scale.

FIX: this used to be copied into both the resume and the fresh branch, and everything
it defined (normalization_cols, the specs, the x-refs) was undefined when
normalize=false, which crashed the sampler. Masks now come from `data` (not `df`), so
rows always line up, and rows without a previous post are left out.
"""
function setup_normalization!(data, df; normalize::Bool)
    if !normalize
        # FIX: x-ref return values used to be discarded (x-refs were all zeros)
        return (normalization_cols = Dict{Symbol,Any}(), beta = nothing,
                gamma_tweet = nothing, gamma_retweet = nothing,
                alpha_tweet = nothing, alpha_retweet = nothing,
                beta_x_ref  = make_beta_xref_from_data(data),
                gamma_x_ref = make_gamma_xref_from_data(data, df))
    end
    nc = data.normalization_cols
    mask_outcome      = data.W_flat .== 0
    mask_control_from = data.has_prev_flat .& (data.W_1_flat .== 0)
    mask_treat_from   = data.has_prev_flat .& (data.W_1_flat .== 1)

    β_cols  = nc[:beta_cols];         γt_cols = nc[:gamma_tweet_cols]
    γr_cols = nc[:gamma_retweet_cols]; αt_cols = nc[:alpha_tweet_cols]
    αr_cols = nc[:alpha_retweet_cols]

    β_stats  = normalize_variables!(data.X_outcome_flat,            data.outcome_cols,       β_cols;  mask=mask_outcome)
    γt_stats = normalize_variables!(data.X_treatment_tweet_flat,    data.treat_tweet_cols,   γt_cols; mask=mask_control_from)
    γr_stats = normalize_variables!(data.X_treatment_retweet_flat,  data.treat_retweet_cols, γr_cols; mask=mask_treat_from)
    αt_stats = normalize_variables!(data.X_transition_tweet_flat,   data.trans_tweet_cols,   αt_cols; mask=mask_control_from)
    αr_stats = normalize_variables!(data.X_transition_retweet_flat, data.trans_retweet_cols, αr_cols; mask=mask_treat_from)

    # x-refs on the standardized scale (computed after standardizing)
    return (normalization_cols = nc,
            beta          = make_norm_block_spec(data.outcome_cols,       :X_intercept, β_cols,  β_stats),
            gamma_tweet   = make_norm_block_spec(data.treat_tweet_cols,   :X_intercept, γt_cols, γt_stats),
            gamma_retweet = make_norm_block_spec(data.treat_retweet_cols, :X_intercept, γr_cols, γr_stats),
            alpha_tweet   = make_norm_block_spec(data.trans_tweet_cols,   :X_intercept, αt_cols, αt_stats),
            alpha_retweet = make_norm_block_spec(data.trans_retweet_cols, :X_intercept, αr_cols, αr_stats),
            beta_x_ref    = make_beta_xref_from_data(data),
            gamma_x_ref   = make_gamma_xref_from_data(data, df))
end

function gibbs_sampler(df; 
                                      true_params=Dict(), 
                                      n_iter=50000, 
                                      burn=25000, 
                                      rows_to_print=3,
                                      progress_freq=2000, 
                                      seed=42, 
                                      recenter = true,
                                      early_stop=true,
                                      min_iter=1000, 
                                      check_freq=2000, 
                                      display_results=true,
                                      normalize=false,
                                      checkpoint_freq=5000,  # New parameter
                                      checkpoint_base_name="gibbs_checkpoint",  # New parameter
                                      resume_from_checkpoint=true,  # New parameter
                                      auto_cleanup=true,  # New parameter
                                      force_recompute_data=false,
                                      relabel=true,       # relabelling on (as in the original)
                                      keep_re_draws::Bool=true)  # false: keep only the last 3 random-effect chunks (saves GBs of disk)
    
    println("Starting improved Gibbs sampler with chunked checkpointing...")
    start_time    = time()
    ckpt_dir = checkpoint_base_name

    # ---------- Resume or initialize ----------
    resumed = resume_from_checkpoint ? load_latest_checkpoint_chunked(ckpt_dir) : nothing
    skip_first_boundary_carry = false
    if resumed !== nothing
        ck = resumed.ckpt
        chunk_size = resumed.chunk_size
        current_chunk_number = resumed.chunk_num
        start_iter = ck.iteration + 1


        # Recover state
        draws             = ck.draws
        rebuffer_draws_to_chunk_size!(draws, chunk_size)
        skip_first_boundary_carry = true   # <-- key line
        g_star_flat       = ck.g_star_flat
        adaptation_dict   = ck.adaptation_dict
        adaptation_dict_re= ck.adaptation_dict_re
        convergence_history = ck.convergence_history
        func_times        = ck.func_times
        total_elapsed     = ck.total_elapsed
        start_time        = ck.start_time

        # Rebuffer to fixed chunk_size, keeping only last row in position 1

        println("!!!!! Checkpoint found. Starting from iteration $(start_iter)...")
        Random.seed!(seed + start_iter)   # FIX: resumed runs were unseeded
        if start_iter > burn              # FIX: never adapt again after burn-in on resume
            freeze_mala!(adaptation_dict);    for (_, info) in adaptation_dict;    info.misc[:warmup_done] = true; end
            for (_, info) in adaptation_dict_re; info.misc[:frozen] = true; end
        end
        data = get_data(df, ckpt_dir; true_params=true_params, force_recompute=force_recompute_data)

        nrm = setup_normalization!(data, df; normalize=normalize)

        n_G = data.n_G
        k_outcome            = data.k_outcome
        k_transition_tweet   = data.k_transition_tweet
        k_transition_retweet = data.k_transition_retweet
        k_treatment_tweet    = data.k_treatment_tweet
        k_treatment_retweet  = data.k_treatment_retweet
        k_retweet_char       = data.k_retweet_char

        sigma_y_S0 = initialize_parameters(data).sigma_y_S0  # only prior scale needed here

    else
        # Fresh run
        Random.seed!(seed)
        total_elapsed = 0.0
        data = get_data(df, ckpt_dir; true_params=true_params, force_recompute=force_recompute_data)

        nrm = setup_normalization!(data, df; normalize=normalize)

        n_G = data.n_G
        k_outcome            = data.k_outcome
        k_transition_tweet   = data.k_transition_tweet
        k_transition_retweet = data.k_transition_retweet
        k_treatment_tweet    = data.k_treatment_tweet
        k_treatment_retweet  = data.k_treatment_retweet
        k_retweet_char       = data.k_retweet_char

        init_params = initialize_parameters(data)
        sigma_y_S0  = init_params.sigma_y_S0

        func_times = Dict{Symbol, Float64}()

        # Initialize g_star_flat (simple heuristic as in your code)
        g_star_flat = zeros(Int, data.n_obs)
        # FIX: the old "closest mean" heuristic compared Y to the same mean for both
        #      candidates and so always picked lg1; start from a random feasible label instead
        for i in 1:data.n_obs
            g_star_flat[i] = rand((data.lg1_flat[i], data.lg2_flat[i]))
        end
        update_precomputed_indices!(data, g_star_flat)

        # Allocate chunk-sized buffers
        chunk_size = checkpoint_freq
        current_chunk_number = 1
        draws = Dict{Symbol,Any}()

        draws[:alpha_tweet]      = Array{Float64,4}(undef, chunk_size, n_G, n_G-1, k_transition_tweet)
        draws[:alpha_retweet]    = Array{Float64,4}(undef, chunk_size, n_G, n_G-1, k_transition_retweet)
        draws[:gamma_tweet]      = Array{Float64,3}(undef, chunk_size, n_G, k_treatment_tweet)
        draws[:gamma_retweet]    = Array{Float64,3}(undef, chunk_size, n_G, k_treatment_retweet)
        draws[:beta]             = Array{Float64,3}(undef, chunk_size, n_G, k_outcome)
        draws[:sigma_y]          = Array{Float64,2}(undef, chunk_size, n_G)
        draws[:mu_R]    = Array{Float64,3}(undef, chunk_size, data.n_G, k_retweet_char)                 # FIX: was n_iter rows
        draws[:Sigma_R] = Array{Float64,4}(undef, chunk_size, data.n_G, k_retweet_char, k_retweet_char)

        # draws[:G]          = Array{Float64,2}(undef, chunk_size)

        # Random effects + their σ
        draws[:sigma_y_c_t]        = Array{Float64,1}(undef, chunk_size)
        draws[:sigma_y_i_t]        = Array{Float64,1}(undef, chunk_size)
        draws[:sigma_w_i_t_tweet]  = Array{Float64,1}(undef, chunk_size)
        draws[:sigma_w_i_t_retweet]= Array{Float64,1}(undef, chunk_size)
        draws[:sigma_s_i_t_tweet]  = Array{Float64,2}(undef, chunk_size, n_G-1)
        draws[:sigma_s_i_t_retweet]= Array{Float64,2}(undef, chunk_size, n_G-1)

        draws[:y_c_t_effects]     = Array{Float64,2}(undef, chunk_size, data.n_c_t)
        draws[:y_i_t_effects]     = Array{Float64,2}(undef, chunk_size, data.n_i_t)
        draws[:w_i_t_tweet_effects]= Array{Float64,2}(undef, chunk_size, data.n_i_t)
        draws[:w_i_t_retweet_effects]= Array{Float64,2}(undef, chunk_size, data.n_i_t)
        draws[:s_i_t_tweet_effects]= Array{Float64,3}(undef, chunk_size, data.n_i_t, n_G-1)
        draws[:s_i_t_retweet_effects]= Array{Float64,3}(undef, chunk_size, data.n_i_t, n_G-1)

        # Initialize first row with init_params
        i0 = 1
        draws[:alpha_tweet][i0, :, :, :]   = init_params.alpha_tweet
        draws[:alpha_retweet][i0, :, :, :] = init_params.alpha_retweet
        draws[:beta][i0, :, :]             = init_params.beta
        draws[:gamma_tweet][i0, :, :]      = init_params.gamma_tweet
        draws[:gamma_retweet][i0, :, :]    = init_params.gamma_retweet
        draws[:sigma_y][i0, :]             = init_params.sigma_y

        draws[:sigma_y_c_t][i0]            = init_params.sigma_y_c_t
        draws[:sigma_y_i_t][i0]            = init_params.sigma_y_i_t
        draws[:sigma_w_i_t_tweet][i0]      = init_params.sigma_w_i_t_tweet
        draws[:sigma_w_i_t_retweet][i0]    = init_params.sigma_w_i_t_retweet
        draws[:sigma_s_i_t_tweet][i0, :]   = init_params.sigma_s_i_t_tweet
        draws[:sigma_s_i_t_retweet][i0, :] = init_params.sigma_s_i_t_retweet

        draws[:y_c_t_effects][i0, :]       = randn(data.n_c_t) .* init_params.sigma_y_c_t
        draws[:y_i_t_effects][i0, :]       = randn(data.n_i_t) .* init_params.sigma_y_i_t
        draws[:w_i_t_tweet_effects][i0, :] = randn(data.n_i_t) .* init_params.sigma_w_i_t_tweet
        draws[:w_i_t_retweet_effects][i0, :]= randn(data.n_i_t) .* init_params.sigma_w_i_t_retweet
        draws[:s_i_t_tweet_effects][i0, :, :]  = randn(data.n_i_t, n_G-1) .* (init_params.sigma_s_i_t_tweet')
        draws[:s_i_t_retweet_effects][i0, :, :] = randn(data.n_i_t, n_G-1) .* (init_params.sigma_s_i_t_retweet')
        
        draws[:mu_R][1,:,:] .= 0.0
        draws[:Sigma_R][1,:,:,:].=0.0
 
        for g in 1:data.n_G
            draws[:Sigma_R][1,g,:,:] .= I(k_retweet_char)
        end

        adaptation_dict    = Dict{Tuple{Symbol,Int}, AdaptationInfo}()
        adaptation_dict_re = Dict{Tuple{Symbol,Int}, AdaptationInfo}()
        convergence_history = Any[]

        start_iter = 1
    end
    niw_prior = NIWPrior(zeros(k_retweet_char), 0.05, k_retweet_char + 2, 1.0*Matrix(I, k_retweet_char, k_retweet_char))

    elapsed   = time() - start_time
    println("Prepration done in $(round(elapsed, digits=1))s")

    println("Starting the sampling process...")
    start_time    = time()
    # ---------- Main loop ----------
    for s in start_iter:n_iter
        i = row_for(s, chunk_size)
        if i == 1 && s > 1
            if skip_first_boundary_carry
                # We already placed the last draw into row 1 during resume.
                skip_first_boundary_carry = false
            else
                # Before starting a new chunk, copy last row of previous chunk to row 1
                carry_forward_last_draw!(draws, chunk_size)
            end
        end

    
        ip = i - 1
        if ip == 0   # happens when i == 1
            ip = 1   # because we just copied the last draw into row 1
        end

        # Extract current parameter states from previous iteration row (ip)
        α_tweet_curr     = draws[:alpha_tweet][ip, :, :, :]
        α_retweet_curr   = draws[:alpha_retweet][ip, :, :, :]
        β_curr           = draws[:beta][ip, :, :]
        γ_tweet_curr     = draws[:gamma_tweet][ip, :, :]
        γ_retweet_curr   = draws[:gamma_retweet][ip, :, :]
        σ_curr           = draws[:sigma_y][ip, :]
        y_c_t_effects_curr      = draws[:y_c_t_effects][ip, :]
        y_i_t_effects_curr      = draws[:y_i_t_effects][ip, :]
        w_i_t_tweet_effects_curr= draws[:w_i_t_tweet_effects][ip, :]
        w_i_t_retweet_effects_curr=draws[:w_i_t_retweet_effects][ip, :]
        s_i_t_tweet_effects_curr= draws[:s_i_t_tweet_effects][ip, :, :]
        s_i_t_retweet_effects_curr=draws[:s_i_t_retweet_effects][ip, :, :]
        σ_y_c_t_curr     = draws[:sigma_y_c_t][ip]
        σ_y_i_t_curr     = draws[:sigma_y_i_t][ip]
        σ_w_i_t_tweet_curr = draws[:sigma_w_i_t_tweet][ip]
        σ_w_i_t_retweet_curr= draws[:sigma_w_i_t_retweet][ip]
        σ_s_i_t_tweet_curr = draws[:sigma_s_i_t_tweet][ip, :]
        σ_s_i_t_retweet_curr= draws[:sigma_s_i_t_retweet][ip, :]
        μ_R_curr = draws[:mu_R][ip,:,:]
        Σ_R_curr= draws[:Sigma_R][ip,:,:,:]        

        # sample strata & refresh indices
        t0 = time(); sample_strata!(data, g_star_flat, α_tweet_curr, α_retweet_curr,
                                    γ_tweet_curr, γ_retweet_curr, β_curr, σ_curr,
                                    y_c_t_effects_curr, y_i_t_effects_curr,
                                    w_i_t_tweet_effects_curr, w_i_t_retweet_effects_curr,
                                    s_i_t_tweet_effects_curr, s_i_t_retweet_effects_curr,
                                    μ_R_curr, Σ_R_curr)
        func_times[:sample_strata!] = get(func_times, :sample_strata!, 0.0) + (time() - t0)

        t0 = time(); update_precomputed_indices!(data, g_star_flat)
        func_times[:update_precomputed_indices!] = get(func_times, :update_precomputed_indices!, 0.0) + (time() - t0)

        # s_i_t effects
        t0 = time()
        s_i_t_tweet_effects_new, s_i_t_retweet_effects_new, adaptation_info_re =
            update_s_i_t_effects!(data, g_star_flat, α_tweet_curr, α_retweet_curr,
                                  σ_s_i_t_tweet_curr, σ_s_i_t_retweet_curr,
                                  s_i_t_tweet_effects_curr, s_i_t_retweet_effects_curr, adaptation_dict_re)
        func_times[:update_s_i_t_effects!] = get(func_times, :update_s_i_t_effects!, 0.0) + (time() - t0)

        # alpha
        t0 = time()
        α_tweet_new, α_retweet_new, adaptation_info =
            update_alpha_parameters!(data, g_star_flat, α_tweet_curr, α_retweet_curr,
                                     s_i_t_tweet_effects_new, s_i_t_retweet_effects_new, adaptation_dict,s)
        func_times[:update_alpha_parameters!] = get(func_times, :update_alpha_parameters!, 0.0) + (time() - t0)
        if recenter
            recenter_s_parameters!(α_tweet_new, α_retweet_new, s_i_t_tweet_effects_new, s_i_t_retweet_effects_new, data)
        end
        # draws[:alpha_tweet][i, :, :, :]   = α_tweet_new
        # draws[:alpha_retweet][i, :, :, :] = α_retweet_new
        # draws[:s_i_t_tweet_effects][i, :, :]  = s_i_t_tweet_effects_new
        # draws[:s_i_t_retweet_effects][i, :, :] = s_i_t_retweet_effects_new

        # beta
        t0 = time()
        y_c_t_effects_new = update_y_c_t_effects!(data, g_star_flat, β_curr, σ_curr, σ_y_c_t_curr, y_c_t_effects_curr, y_i_t_effects_curr)
        func_times[:update_y_c_t_effects!] = get(func_times, :update_y_c_t_effects!, 0.0) + (time() - t0)

        t0 = time()
        y_i_t_effects_new = update_y_i_t_effects!(data, g_star_flat, β_curr, σ_curr, σ_y_i_t_curr, y_i_t_effects_curr, y_c_t_effects_new)
        func_times[:update_y_i_t_effects!] = get(func_times, :update_y_i_t_effects!, 0.0) + (time() - t0)

        t0 = time()
        β_new = update_beta!(data, g_star_flat, β_curr, σ_curr, y_c_t_effects_new, y_i_t_effects_new)
        func_times[:update_beta!] = get(func_times, :update_beta!, 0.0) + (time() - t0)
        if recenter
            recenter_y_parameters!(β_new, y_i_t_effects_new, y_c_t_effects_new)
        end
        # draws[:beta][i, :, :]        = β_new
        draws[:y_c_t_effects][i, :]  = y_c_t_effects_new
        draws[:y_i_t_effects][i, :]  = y_i_t_effects_new

        # gamma prep + updates
        t0 = time(); prepare_gamma_data!(data, g_star_flat)
        func_times[:prepare_gamma_data!] = get(func_times, :prepare_gamma_data!, 0.0) + (time() - t0)

        t0 = time()
        W_star_tweet, W_star_retweet = sample_Wstar_all!(data, g_star_flat, γ_tweet_curr, γ_retweet_curr,
                                                         w_i_t_tweet_effects_curr, w_i_t_retweet_effects_curr)
        func_times[:sample_w_star!] = get(func_times, :sample_w_star!, 0.0) + (time() - t0)

        t0 = time()
        w_i_t_tweet_effects_new, w_i_t_retweet_effects_new =
            update_w_i_t_effects!(data, g_star_flat, γ_tweet_curr, γ_retweet_curr,
                                  σ_w_i_t_tweet_curr, σ_w_i_t_retweet_curr,
                                  w_i_t_tweet_effects_curr, w_i_t_retweet_effects_curr,
                                  W_star_tweet, W_star_retweet)
        func_times[:update_w_i_t_effects!] = get(func_times, :update_w_i_t_effects!, 0.0) + (time() - t0)

        t0 = time()
        γ_tweet_new, γ_retweet_new =
            update_gamma!(data, g_star_flat, W_star_tweet, W_star_retweet,
                          w_i_t_tweet_effects_new, w_i_t_retweet_effects_new,
                          γ_tweet_curr, γ_retweet_curr; lambda=10.0)
        func_times[:update_gamma!] = get(func_times, :update_gamma!, 0.0) + (time() - t0)
        if recenter
            recenter_w_parameters!(γ_tweet_new, γ_retweet_new, w_i_t_tweet_effects_new, w_i_t_retweet_effects_new)
        end
        # draws[:gamma_tweet][i, :, :]   = γ_tweet_new
        # draws[:gamma_retweet][i, :, :] = γ_retweet_new
        draws[:w_i_t_tweet_effects][i, :]  = w_i_t_tweet_effects_new
        draws[:w_i_t_retweet_effects][i, :] = w_i_t_retweet_effects_new

        # variance params
        t0 = time(); σ_y_c_t_new = update_sigma_y_c_t!(y_c_t_effects_new)
        func_times[:update_sigma_y_c_t!] = get(func_times, :update_sigma_y_c_t!, 0.0) + (time() - t0)
        draws[:sigma_y_c_t][i] = σ_y_c_t_new

        t0 = time(); σ_y_i_t_new = update_sigma_y_i_t!(y_i_t_effects_new)
        func_times[:update_sigma_y_i_t!] = get(func_times, :update_sigma_y_i_t!, 0.0) + (time() - t0)
        draws[:sigma_y_i_t][i] = σ_y_i_t_new

        t0 = time(); σ_w_i_t_tweet_new = update_sigma_w_i_t!(w_i_t_tweet_effects_new)
        func_times[:update_sigma_w_i_t!] = get(func_times, :update_sigma_w_i_t!, 0.0) + (time() - t0)
        draws[:sigma_w_i_t_tweet][i] = σ_w_i_t_tweet_new

        t0 = time(); σ_w_i_t_retweet_new = update_sigma_w_i_t!(w_i_t_retweet_effects_new)
        func_times[:update_sigma_w_i_t!] += time() - t0
        draws[:sigma_w_i_t_retweet][i] = σ_w_i_t_retweet_new

        t0 = time(); σ_s_i_t_tweet_new = update_sigma_s_i_t!(s_i_t_tweet_effects_new)
        func_times[:update_sigma_s_i_t!] = get(func_times, :update_sigma_s_i_t!, 0.0) + (time() - t0)
        draws[:sigma_s_i_t_tweet][i, :] = σ_s_i_t_tweet_new

        t0 = time(); σ_s_i_t_retweet_new = update_sigma_s_i_t!(s_i_t_retweet_effects_new)
        func_times[:update_sigma_s_i_t!] += time() - t0
        draws[:sigma_s_i_t_retweet][i, :] = σ_s_i_t_retweet_new

        t0 = time(); σ_new = update_sigma!(data, g_star_flat, β_new, y_c_t_effects_new, y_i_t_effects_new; ν0=6.0, S0=sigma_y_S0)
        func_times[:update_sigma!] = get(func_times, :update_sigma!, 0.0) + (time() - t0)
        # draws[:sigma_y][i, :] = σ_new

        μ_R_new, Σ_R_new = update_retweet_emission_params!(data, g_star_flat, μ_R_curr, Σ_R_curr, niw_prior)
    
        # draws[:mu_R][s, :, :]       = μ_R_new
        # draws[:Sigma_R][s, :, :, :] = Σ_R_new

        # label-switching canonicalization on the *current row*
        # β_perm = canonical_perm_from_beta(β_new)

        # Relabelling (on by default, as in the original). Two bug fixes are kept:
        #   - perm_from_reference_prob returns the identity when strata are already ordered
        #     (it used to return [1,3,2,4], swapping strata 2 and 3 every iteration);
        #   - beta_x_ref / gamma_x_ref are the data means (they used to be all zeros, so Pβ
        #     never did anything).
        # Set relabel=false in the gibbs_sampler call to switch it off.
        if relabel
            relabel_current_draw!(β_new, γ_tweet_new, γ_retweet_new, σ_new,
                                  α_tweet_new, α_retweet_new,
                                  s_i_t_tweet_effects_new, s_i_t_retweet_effects_new,
                                  μ_R_new, Σ_R_new, g_star_flat, data,
                                  nrm.beta_x_ref, nrm.gamma_x_ref; intercept_based=false)
        end

        
        # now save to draws[i, …] (already in canonical labels)
        draws[:sigma_y][i, :]            = σ_new
        draws[:beta][i, :, :]            = β_new
        draws[:gamma_tweet][i, :, :]     = γ_tweet_new
        draws[:gamma_retweet][i, :, :]   = γ_retweet_new
        draws[:alpha_tweet][i, :, :, :]  = α_tweet_new
        draws[:alpha_retweet][i, :, :, :] = α_retweet_new
        draws[:s_i_t_tweet_effects][i, :, :]  = s_i_t_tweet_effects_new
        draws[:s_i_t_retweet_effects][i, :, :] = s_i_t_retweet_effects_new
        draws[:mu_R][i, :, :]            = μ_R_new
        draws[:Sigma_R][i, :, :, :]      = Σ_R_new
        # draws[:G][i]                     = g_star_flat
        # β_perm = perm_from_reference_prediction(β_new, x_ref)

        # draws[:beta][i, :, :]          = β_new[ β_perm, :]
        # draws[:gamma_tweet][i, :, :]   = γ_tweet_new[ β_perm, :]
        # draws[:gamma_retweet][i, :, :] = γ_retweet_new[ β_perm, :]
        # draws[:alpha_tweet][i, :, :, :]   = α_tweet_new[ β_perm, :, :]
        # draws[:alpha_retweet][i, :, :, :] = α_retweet_new[ β_perm, :, :]
        # draws[:sigma_y][i, :]          = σ_new[ β_perm]

        # draws[:mu_R][s,:, :] = μ_R_new[β_perm,:]
        # draws[:Sigma_R][s, :,:,:] = Σ_R_new[β_perm,:,:]

        # progress + summaries
        if s % progress_freq == 0
            elapsed   = time() - start_time + total_elapsed
            remaining = ((elapsed / s) * (n_iter - s))/60
            println("Iteration $s/$n_iter, Elapsed: $(round(elapsed, digits=1))s, Remaining: $(round(remaining, digits=1)) min")
            println("Function time breakdown:")
            for (k, v) in sort(collect(func_times), by=x->-x[2])
                println("  $(k): $(round(v, digits=2))s")
            end
            print_acceptance_diagnostics(adaptation_dict; block_sizes=block_sizes_from_data(data))

            # FIX: one path for both settings; compare only the rows filled in this chunk
            if display_results
                compare_draws_chunked(draws, df, s; ckpt_dir=ckpt_dir, chunk_size=chunk_size,
                    burn=burn,   # FIX: burn was not passed, so burn-in draws were included
                    true_params=true_params, var_count=rows_to_print,
                    normalization_cols=nrm.normalization_cols,
                    beta_spec=nrm.beta,
                    gamma_tweet_spec=nrm.gamma_tweet,
                    gamma_retweet_spec=nrm.gamma_retweet,
                    alpha_tweet_spec=nrm.alpha_tweet,
                    alpha_retweet_spec=nrm.alpha_retweet)
            end
            write_draw_summaries_chunked(ckpt_dir, draws, s;
                burn=burn, normalization_cols=nrm.normalization_cols,
                true_params=true_params, n_G=n_G, concise=true, all_draws=false, chunk_size=chunk_size,
                beta_spec=nrm.beta,
                gamma_tweet_spec=nrm.gamma_tweet,
                gamma_retweet_spec=nrm.gamma_retweet,
                alpha_tweet_spec=nrm.alpha_tweet,
                alpha_retweet_spec=nrm.alpha_retweet)
        end

        # checkpoint & rotate chunk
        if s == burn
            freeze_mala!(adaptation_dict)   # stop adapting eps per block
            # mark warmup done too, if you want that distinction
            for (_, info) in adaptation_dict
                info.misc[:warmup_done] = true
            end
            for (_, info) in adaptation_dict_re   # FIX: freeze the s-effect RW scales too
                info.misc[:frozen] = true
            end
        end
        if s % checkpoint_freq == 0 && s < n_iter
            GC.gc()
            current_chunk_number = div(s, chunk_size)
            write_checkpoint_chunked(ckpt_dir, draws, s;
                g_star=g_star_flat,
                adap=clean_adaptation_dict(adaptation_dict),
                adap_re=clean_adaptation_dict(adaptation_dict_re),
                conv_hist=convergence_history,
                times=func_times,
                base_seed=seed,
                start_time=start_time,
                elapsed=time()-start_time,
                chunk_num=current_chunk_number,
                chunk_size=chunk_size)
            cleanup_old_checkpoints(ckpt_dir,current_iter=s,keep_last=3,chunk_size=chunk_size,protect_iter_range=(keep_re_draws ? (burn, n_iter) : nothing))
        end

        # (Optional) early stop checks here…
    end

    # ---------- Final flush ----------
    GC.gc()
    final_chunk = ceil(Int, n_iter / chunk_size)
    write_checkpoint_chunked(ckpt_dir, draws, n_iter;
        g_star=g_star_flat,
        adap=clean_adaptation_dict(adaptation_dict),
        adap_re=clean_adaptation_dict(adaptation_dict_re),
        conv_hist=convergence_history,
        times=func_times,
        base_seed=seed,
        start_time=start_time,
        elapsed=time()-start_time,
        chunk_num=final_chunk,
        chunk_size=chunk_size)

    write_draw_summaries_chunked(ckpt_dir, draws, n_iter;
        burn=burn, normalization_cols=nrm.normalization_cols,
        true_params=true_params, n_G=n_G, chunk_size=chunk_size, concise=true, all_draws=true,
        beta_spec=nrm.beta,
        gamma_tweet_spec=nrm.gamma_tweet,
        gamma_retweet_spec=nrm.gamma_retweet,
        alpha_tweet_spec=nrm.alpha_tweet,
        alpha_retweet_spec=nrm.alpha_retweet)
    # FIX: full-chain recovery table (post burn-in, all saved chunks in iteration order)
    if display_results && !isempty(true_params)
        compare_draws_chunked(draws, df, n_iter; ckpt_dir=ckpt_dir, chunk_size=chunk_size,
            all_draws=true, burn=burn,
            true_params=true_params, var_count=nothing,
            normalization_cols=nrm.normalization_cols,
            beta_spec=nrm.beta,
            gamma_tweet_spec=nrm.gamma_tweet,
            gamma_retweet_spec=nrm.gamma_retweet,
            alpha_tweet_spec=nrm.alpha_tweet,
            alpha_retweet_spec=nrm.alpha_retweet)
    end
    cleanup_old_checkpoints(ckpt_dir,current_iter=n_iter,keep_last=3,chunk_size=chunk_size,protect_iter_range=(keep_re_draws ? (burn, n_iter) : nothing))
    
    println("----------\n Sampling finished – results in $(ckpt_dir)")
    # also return the normalization specs, so reports back-transform with exactly these μ/σ
    specs = normalize ? (beta = nrm.beta, gamma_tweet = nrm.gamma_tweet, gamma_retweet = nrm.gamma_retweet,
                         alpha_tweet = nrm.alpha_tweet, alpha_retweet = nrm.alpha_retweet) : nothing
    return draws, g_star_flat, data, convergence_history, specs
end

#########################################################################################
####################      CI / COVERAGE EXCEL REPORT (end of run)      ##################
#########################################################################################
"""
    write_ci_coverage_excel(draws, n_iter, burn; kwargs...)

Writes an Excel workbook with three tabs:
  * `estimates` — one row per parameter: true value, mean, median, sd, 90% and 95%
    credible intervals, whether each interval covers the truth, bias, ESS and R̂.
  * `coverage`  — for each parameter group (beta, gamma_tweet, alpha_tweet, sigma_y, …):
    how many parameters have a true value and what percent are covered by the 90% and
    95% intervals (all parameters, and well-mixed ones only). Plus an OVERALL row.
  * `coverage_by_stratum` — the same, split by stratum (the first index).
  * `info` — iterations, burn-in, number of draws used, normalization on/off.

Draws: if `draws` holds all `n_iter` rows, rows `burn+1:n_iter` are used. Otherwise
(the sampler only keeps the current chunk in memory) the saved chunks in `ckpt_dir`
are loaded and every draw with iteration > `burn` is used.

Normalization: with `normalize=true`, beta / gamma / alpha draws are transformed back to
the original covariate scale before the intervals are computed. The transform specs are
rebuilt from the cached raw data in `ckpt_dir` (pass `df`), or passed in via `specs`.
"""
function write_ci_coverage_excel(draws, n_iter::Int, burn::Int;
                                 file::AbstractString,
                                 true_params::AbstractDict = Dict{String,Any}(),
                                 ckpt_dir::Union{Nothing,AbstractString} = nothing,
                                 chunk_size::Union{Nothing,Int} = nothing,
                                 normalize::Bool = false,
                                 df = nothing,
                                 specs = nothing,
                                 data = nothing,            # optional: panel data, only for predictor names
                                 include_effects::Bool = false)

    # ---------- 1. post burn-in draws ----------
    arrays = Dict{Symbol,Any}(k => v for (k, v) in draws if v isa AbstractArray &&
                              (include_effects || !occursin("effects", String(k))))
    nrows_mem = isempty(arrays) ? 0 : minimum(size(A, 1) for A in values(arrays))
    if nrows_mem >= n_iter
        keep = (burn + 1):n_iter
        D = Dict{Symbol,Any}(k => _rows(A, keep) for (k, A) in arrays)
        first_it, last_it = burn + 1, n_iter
    else
        ckpt_dir === nothing && error("draws hold only $(nrows_mem) rows; pass ckpt_dir (and chunk_size) to load the saved chunks")
        cs = chunk_size === nothing ? nrows_mem : chunk_size
        which = include_effects ? collect(keys(arrays)) : LIGHT_DRAW_KEYS
        Dall, its = load_aligned_draws(ckpt_dir, cs; which_keys = which)
        keep = findall(i -> burn < i <= n_iter, its)
        isempty(keep) && error("no saved draws after burn-in ($(burn)) in $(ckpt_dir)")
        D = Dict{Symbol,Any}(k => _rows(A, keep) for (k, A) in Dall)
        first_it, last_it = its[keep[1]], its[keep[end]]
    end
    n_draws = size(first(values(D)), 1)

    # ---------- 2. normalization specs + predictor names ----------
    colnames = Dict{Symbol,Vector{Symbol}}()
    if data !== nothing
        colnames = Dict(:beta => data.outcome_cols,
                        :gamma_tweet => data.treat_tweet_cols, :gamma_retweet => data.treat_retweet_cols,
                        :alpha_tweet => data.trans_tweet_cols, :alpha_retweet => data.trans_retweet_cols,
                        :mu_R => data.Y_retweet_flat_cols, :Sigma_R => data.Y_retweet_flat_cols)
    end
    if normalize && specs === nothing
        (df === nothing || ckpt_dir === nothing) &&
            error("normalize=true: pass `specs`, or `df` and `ckpt_dir` so they can be rebuilt")
        raw  = get_data(df, ckpt_dir)                       # cached RAW design matrices
        specs = setup_normalization!(raw, df; normalize=true)
        colnames = Dict(:beta => raw.outcome_cols,
                        :gamma_tweet => raw.treat_tweet_cols, :gamma_retweet => raw.treat_retweet_cols,
                        :alpha_tweet => raw.trans_tweet_cols, :alpha_retweet => raw.trans_retweet_cols,
                        :mu_R => raw.Y_retweet_flat_cols, :Sigma_R => raw.Y_retweet_flat_cols)
    end
    spec_of = Dict{Symbol,Any}()
    if normalize && specs !== nothing
        spec_of = Dict{Symbol,Any}(:beta => specs.beta,
                                   :gamma_tweet => specs.gamma_tweet, :gamma_retweet => specs.gamma_retweet,
                                   :alpha_tweet => specs.alpha_tweet, :alpha_retweet => specs.alpha_retweet)
    end

    # ---------- 3. one row per parameter ----------
    est = DataFrame(group = String[], index = String[], stratum = Union{Missing,Int}[],
                    predictor = Union{Missing,String}[],
                    true_val = Union{Missing,Float64}[], mean = Float64[], median = Float64[], sd = Float64[],
                    q2_5 = Float64[], q5 = Float64[], q95 = Float64[], q97_5 = Float64[],
                    covered_90 = Union{Missing,Bool}[], covered_95 = Union{Missing,Bool}[],
                    bias = Union{Missing,Float64}[], ess = Float64[], rhat = Float64[],
                    well_mixed = Bool[])

    stratum_keys = (:beta, :gamma_tweet, :gamma_retweet, :alpha_tweet, :alpha_retweet,
                    :sigma_y, :mu_R, :Sigma_R)

    for key in sort(collect(keys(D)); by = String)
        A  = D[key]
        nd = ndims(A)
        tp = get(true_params, String(key), nothing)
        spec = get(spec_of, key, nothing)

        blocks = Tuple{Tuple,Matrix{Float64}}[]
        if nd == 1
            push!(blocks, ((), reshape(Float64.(A), :, 1)))
        else
            for I in CartesianIndices(size(A)[2:end-1])
                B = Matrix{Float64}(A[:, Tuple(I)..., :])
                if spec !== nothing
                    _assert_spec_compatible(B, spec)
                    inverse_transform_block_from_stdscale!(B, spec)   # back to raw-X scale
                end
                push!(blocks, (Tuple(I), B))
            end
        end

        names_k = get(colnames, key, nothing)
        for (lead, B) in blocks, j in 1:size(B, 2)
            idx = nd == 1 ? () : (lead..., j)
            x = @view B[:, j]
            q = quantile(x, [0.025, 0.05, 0.5, 0.95, 0.975])
            tv = tp === nothing ? missing : _true_at(tp, idx)
            ess = _batch_means_ess(x); rh = _split_rhat(x)
            push!(est, (
                group      = String(key),
                index      = isempty(idx) ? "" : "[" * join(idx, ",") * "]",
                stratum    = (key in stratum_keys && !isempty(idx)) ? idx[1] : missing,
                predictor  = (names_k !== nothing && !isempty(idx) && j <= length(names_k)) ? String(names_k[j]) : missing,
                true_val   = tv,
                mean       = mean(x), median = q[3], sd = std(x),
                q2_5 = q[1], q5 = q[2], q95 = q[4], q97_5 = q[5],
                covered_90 = tv === missing ? missing : (q[2] <= tv <= q[4]),
                covered_95 = tv === missing ? missing : (q[1] <= tv <= q[5]),
                bias       = tv === missing ? missing : mean(x) - tv,
                ess = ess, rhat = rh,
                well_mixed = ess >= COVERAGE_MIN_ESS && (isnan(rh) || rh <= COVERAGE_MAX_RHAT),
            ))
        end
    end

    # ---------- 4. coverage summaries ----------
    pct(v) = isempty(v) ? missing : round(100 * mean(v); digits = 1)
    function summarize(sub::AbstractDataFrame)
        s  = sub[.!ismissing.(sub.true_val), :]
        wm = s[s.well_mixed, :]
        (n_params = nrow(sub), n_with_truth = nrow(s),
         pct_covered_90 = pct(collect(skipmissing(s.covered_90))),
         pct_covered_95 = pct(collect(skipmissing(s.covered_95))),
         n_well_mixed = nrow(wm),
         pct_covered_90_well_mixed = pct(collect(skipmissing(wm.covered_90))),
         pct_covered_95_well_mixed = pct(collect(skipmissing(wm.covered_95))),
         mean_abs_bias = nrow(s) == 0 ? missing : round(mean(abs, skipmissing(s.bias)); digits = 4))
    end

    cov = DataFrame()
    for g in unique(est.group)
        push!(cov, merge((group = g,), summarize(est[est.group .== g, :])); promote = true)
    end
    push!(cov, merge((group = "OVERALL",), summarize(est)); promote = true)

    cov_s = DataFrame()
    for g in unique(est.group), st in sort(unique(skipmissing(est.stratum)))
        sub = est[(est.group .== g) .& coalesce.(est.stratum .== st, false), :]
        nrow(sub) == 0 && continue
        push!(cov_s, merge((group = g, stratum = st), summarize(sub)); promote = true)
    end

    info = DataFrame(item  = ["n_iter", "burn", "iterations used", "draws used", "normalized (back-transformed)",
                              "nominal coverage", "well-mixed rule", "written"],
                     value = [string(n_iter), string(burn), "$(first_it)–$(last_it)", string(n_draws),
                              string(normalize), "90% and 95%",
                              "ESS ≥ $(COVERAGE_MIN_ESS) and R̂ ≤ $(COVERAGE_MAX_RHAT)", string(Dates.now())])

    # ---------- 5. write ----------
    mkpath(dirname(abspath(file)))
    XLSX.openxlsx(file, mode = "w") do xf
        ws = xf[1]; XLSX.rename!(ws, "estimates"); XLSX.writetable!(ws, est)
        XLSX.writetable!(XLSX.addsheet!(xf, "coverage"), cov)
        nrow(cov_s) > 0 && XLSX.writetable!(XLSX.addsheet!(xf, "coverage_by_stratum"), cov_s)
        XLSX.writetable!(XLSX.addsheet!(xf, "info"), info)
    end
    println("✓ CI / coverage workbook written to $(abspath(file))")
    return est, cov
end
