# =============================================================================
#  Simulated test data + panel construction  — fixed version (2026-09-25)
#  Drop-in replacement for the block in
#  "76-LSI-centeredRE-ordered-julia-240804-retweet chars.jl"
#  (from `struct RetweetMVNParams` through `ychar_expectation`).
#
#  NOTE: the struct definitions changed -> restart the Julia session, and
#  rebuild any cached processed_data.jld2 (get_data(...; force_recompute=true)).
# =============================================================================
using Random, Statistics, LinearAlgebra, StatsBase, Distributions
using DataFrames, PrettyTables, StaticArrays

# -----------------------------------------------------------------------------
# 0. Column specification — single source of truth for BOTH the simulator and
#    prepare_data, so the DGP and the estimation design matrices always have
#    the same columns in the same order (true_params line up with the draws).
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
                              verbose::Bool=true)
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

    alpha_true_tweet   = randn(rng, n_G, n_G-1, k_transition_tweet) .*
                         reshape(coef_scales(spec.trans_tweet), 1, 1, :)
    alpha_true_retweet = randn(rng, n_G, n_G-1, k_transition_retweet) .*
                         reshape(coef_scales(spec.trans_retweet), 1, 1, :)
    gamma_true_tweet   = randn(rng, n_G, k_treatment_tweet)   .* coef_scales(spec.treat_tweet)'
    gamma_true_retweet = randn(rng, n_G, k_treatment_retweet) .* coef_scales(spec.treat_retweet)'
    beta_true          = randn(rng, n_G, k_outcome) .* coef_scales(spec.outcome; base=0.5, sq=0.1, intercept=1.0)'
    sigma_true         = [0.1, 0.05, 0.07, 0.09]
    retweet_params_true = make_retweet_mvn_params(n_G, k_retweet_char;
                                                  sd=[0.4, 0.7], ρ=0.2, delta=0.8)

    # intercept orderings (same as before)
    beta_true[:, 1]          .= [-0.1, 0.35, 0.15, 0.55]   # b1 < b2, b3 < b4
    gamma_true_tweet[:, 1]   .= [-0.2, 0.25, 0.15, 0.45]   # b1 < b2, b3 < b4
    gamma_true_retweet[:, 1] .= [ 0.2, 0.35, -0.15, 0.15]  # b1 > b3, b2 > b4

    # ---------------- random effects (centered per column) ----------------
    c_t_indices, n_c_t = index_pairs(topic, day)
    i_t_indices, n_i_t = index_pairs(individual_id, day)

    sigma_y_c_t         = 0.05
    sigma_y_i_t         = 0.02
    sigma_w_i_t_tweet   = 0.02
    sigma_w_i_t_retweet = 0.03
    sigma_s_i_t_tweet   = 0.02
    sigma_s_i_t_retweet = 0.01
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
                W[t] = rand(rng) < 0.4 ? 1 : 0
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
        "sigma_s_i_t_tweet"     => sigma_s_i_t_tweet,
        "sigma_s_i_t_retweet"   => sigma_s_i_t_retweet,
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
# 4. Run the simulation
# -----------------------------------------------------------------------------
df, true_params = demonstrate_model(; seed=1234)
basic_info = true_params          # old name, kept for downstream code

show_summary(summarize_variables(df, "Y", ==(0); by=:W_t))   # tweets: outcome Y
show_summary(summarize_variables(df, "Y", ==(1); by=:W_t))   # retweets: retweet characteristics
show_summary(summarize_variables(df, "X_", ==(0)))           # rows after a tweet
show_summary(summarize_variables(df, "X_", ==(1)))           # rows after a retweet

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
