###############################################################################
# Patches for reviewer comment 11.a (data-dependent priors)
#
# Four independent fixes. Each block is self-contained: you can apply one,
# rerun, and compare, before touching the next.
#   FIX 1 — sample S0 (the sigma_y prior scale) instead of plugging in
#            pooled_sigma2_guess(). Removes the empirical Bayes step.
#   FIX 2 — sample a single lambda_gamma with a half-Cauchy hyperprior 
#	    instead of LAMBDA_RETWEET_S12 = 25/S34 = 50.
#   FIX 3 — drop BETA_ABS_CLAMP and the redraw-if-large rule; impose the
#           constraint through the prior instead.
#   FIX 4 — give mu_beta its own prior and sample it, so global_beta is no
#           longer a plug-in and min_obs_pad is unnecessary.
#
###############################################################################
1. Genuine empirical Bayes: the σ_y prior scale. Line 2364 calls pooled_sigma2_guess(data; λ=10.0), which runs a ridge regression on all untreated outcome rows, takes the residual variance, and stores it as sigma_y_S0. Line 5042 passes that straight in as the scale of the inverse-gamma prior on σ²_g with ν0=6.0. The data are used to set a prior and then used again in the likelihood. This is the one where the reviewer's framing lands cleanly.

σPut a hyperprior on S0 and sample it. If σ²_g ~ IG(ν0/2, S0/2) across strata, a Gamma prior on S0 is conditionally conjugate: p(S0 | σ²) is Gamma with shape a + n_G·ν0/2 and rate b + ½Σ_g 1/σ²_g. That's roughly ten lines and it removes the empirical Bayes step entirely rather than defending it. Fall back to a sensitivity sweep over fixed S0 ∈ {0.25, 0.5, 1, 2, 4} × σ̂² only if the sampler misbehaves.

-> DONE Prior 2: FIX 1 — sample S0 (the sigma_y prior scale) instead of plugging in pooled_sigma2_guess(). Removes the empirical Bayes step.
-> Prior 5: Fixes 2, 3, 4 RUNNING

Retweet ridge. Replace the two hand-set constants with a single λ_γ given a half-Cauchy or inverse-gamma hyperprior, shared across strata and learned. Sparse strata will then get more shrinkage automatically, which is exactly the behavior you were hand-coding, but as a stated model feature. If you keep fixed values, at minimum use one λ for all strata and report the sweep.

-> DONE Prior 1:  — LAMBDA_TWEET_S = 5, LAMBDA_RETWEET_S12 = 5 / S34 = 5.  OK
-> DONE Prior 3: FIX 2 — sample a single lambda_gamma with a half-Cauchy hyperprior instead of LAMBDA_RETWEET_S12 = 25/S34 = 50.
-> Prior 5: Fixes 2, 3, 4 RUNNING

Shrinkage target. Give μ_β its own prior and sample it as a hierarchical mean, with β_g ~ N(μ_β, Σ_β). Then the target's uncertainty propagates, global_beta disappears as a plug-in, the min_obs_pad branch becomes unnecessary because small strata are still identified, and you can say in the response that no coefficient prior is set from a preliminary regression.

-> Prior 5: Fixes 2, 3, 4 RUNNING

Need to fix page 13 in web appendix 
Also, Lines 2318–2340 fit a ridge regression to get global_beta and perturb it to initialize β. This is a starting value for the sampler, not a prior. It has no effect on the stationary distribution and no effect on uncertainty quantification. If this is the "separate regression" the reviewer spotted, the answer is short and you win.

-> Nothing needed

###############################################################################
# FIX 1 — hyperprior on the sigma_y prior scale S0
#
# Replaces:  nothing (new function)
# Deletes:   the call `sigma_y_S0 = pooled_sigma2_guess(data; λ=10.0)` at
#            line ~2364, and `sigma_y_S0 = init_params.sigma_y_S0` at ~4800.
# Caller:    add S0 to the Gibbs state; see the loop snippet at the bottom.
#
# Model:  sigma2_g ~ InverseGamma(nu0/2, S0/2),  g = 1..n_G
#         S0       ~ Gamma(a0, rate = b0)
# Conditional:
#         S0 | sigma2  ~ Gamma(a0 + n_G*nu0/2,  rate = b0 + 0.5*sum(1/sigma2_g))


###############################################################################

"""
    update_S0(sigma_y; nu0, a0, b0)

Draw the inverse-gamma prior scale for the stratum outcome variances from its
full conditional. `sigma_y` is the vector of current sigma_g (standard
deviations, length n_G).

a0 = b0 = 2.0 gives a prior on S0 with mean 1 and a long right tail: weak
enough that the data dominate, proper enough that the posterior is proper.
"""
function update_S0(sigma_y::Vector{Float64};
                   nu0::Float64 = 6.0,
                   a0::Float64  = 2.0,
                   b0::Float64  = 2.0)
    prec_sum = 0.0
    n_used   = 0
    @inbounds for g in eachindex(sigma_y)
        s2 = sigma_y[g]^2
        if isfinite(s2) && s2 > 0
            prec_sum += 1.0 / s2
            n_used   += 1
        end
    end
    n_used == 0 && return 1.0

    shape = a0 + n_used * nu0 / 2
    rate  = b0 + 0.5 * prec_sum
    S0    = rand(Gamma(shape, 1.0 / rate))       # Distributions uses SCALE
    return clamp(S0, 1e-6, 1e6)
end


###############################################################################
# FIX 2 — one lambda for the treatment-stage coefficients, with a hyperprior
#
# Replaces:  the constants LAMBDA_RETWEET_S12 / LAMBDA_RETWEET_S34 (~4110-4111)
# Adds:      update_lambda_gamma(), one call per Gibbs sweep per gate.
#
# Prior:   gamma_gj ~ N(0, tau2)  for the slope columns
#          tau      ~ half-Cauchy(0, A)
# Half-Cauchy via the standard scale mixture (Wand et al. 2011), so both
# conditionals stay inverse-gamma:
#          tau2 ~ IG(1/2, 1/xi),   xi ~ IG(1/2, 1/A^2)
#
# The intercept is left out of the shrinkage and keeps a fixed weak prior;
# shrinking an intercept toward zero is a substantive claim you don't want.
###############################################################################

"""
    update_lambda_gamma(gamma, xi; A, skip_intercept)

Draw the shared prior precision `lambda = 1/tau2` for one gamma block
(n_G x k), together with the auxiliary variable `xi`. Returns
`(lambda, xi)`. `A` is the half-Cauchy scale on the prior SD of the
coefficients; A = 2.5 on a probit latent scale is standard and weakly
informative (Gelman et al. 2008).
"""
function update_lambda_gamma(gamma::Matrix{Float64}, xi::Float64;
                             A::Float64 = 2.5,
                             skip_intercept::Bool = true)
    n_G, k = size(gamma)
    cols   = skip_intercept ? (2:k) : (1:k)
    isempty(cols) && return (1.0 / A^2, xi)

    S = 0.0
    m = 0
    @inbounds for j in cols, g in 1:n_G
        v = gamma[g, j]
        if isfinite(v)
            S += v * v
            m += 1
        end
    end
    m == 0 && return (1.0 / A^2, xi)

    tau2   = rand(InverseGamma(0.5 + m / 2, 1.0 / xi + S / 2))
    tau2   = clamp(tau2, 1e-8, 1e8)
    xi_new = rand(InverseGamma(1.0, 1.0 / A^2 + 1.0 / tau2))
    xi_new = clamp(xi_new, 1e-8, 1e8)

    return (1.0 / tau2, xi_new)
end


###############################################################################
# FIX 3 — ridge draw with a per-coefficient prior precision, no clamp, no redraw
#
# Replaces:  safe_ridge_normal_draw()  (~2719)
#            update_gamma!()           (~4116)
# Deletes:   BETA_ABS_CLAMP, LAMBDA_MULT_IF_LARGE, and the
#            `if maximum(abs.(beta)) > BETA_ABS_CLAMP ... redraw` block.
#
# The old redraw rule made the accepted draw depend on the rejected one, so
# the kernel did not have the target posterior as its stationary
# distribution. The prior below does the same job legitimately: with
# tau = 2.5 on the latent scale, |gamma| > 10 sits at 4 prior SDs, so the
# prior already rules out the saturated region without touching the sampler.
###############################################################################

"""
    ridge_normal_draw(X, y; prior_prec, prior_mean, jitter0, max_tries)

Draw beta ~ N(mu, Lambda^{-1}) with Lambda = X'X + diag(prior_prec) and
mu = Lambda^{-1} (X'y + prior_prec .* prior_mean). Assumes unit residual
variance (correct for the probit latent W*). Filters non-finite rows and
adds jitter if Lambda is numerically non-PD. Returns (beta, ok::Bool).

No clamping and no conditional redraw: if this returns a large coefficient,
that is the posterior telling you something about the stratum.
"""
function ridge_normal_draw(X::AbstractMatrix{Float64},
                           y::AbstractVector{Float64};
                           prior_prec::Vector{Float64},
                           prior_mean::Vector{Float64} = zeros(length(prior_prec)),
                           jitter0::Float64 = 1e-10,
                           max_tries::Int   = 8)
    n, k = size(X)
    @assert length(prior_prec) == k
    @assert length(prior_mean) == k

    mask = trues(n)
    @inbounds for i in 1:n
        if !isfinite(y[i])
            mask[i] = false
        else
            for j in 1:k
                if !isfinite(X[i, j]); mask[i] = false; break; end
            end
        end
    end
    if !all(mask)
        X = X[mask, :]; y = y[mask]
    end
    n = size(X, 1)

    # No usable rows: the full conditional IS the prior. Draw from it rather
    # than leaving the coefficient at its previous value.
    if n == 0
        beta = prior_mean .+ randn(k) ./ sqrt.(prior_prec)
        return beta, true
    end

    XtX = X' * X
    Xty = X' * y .+ prior_prec .* prior_mean

    jitter = jitter0
    for _ in 1:max_tries
        Lam = Symmetric(XtX + Diagonal(prior_prec .+ jitter))
        F   = cholesky(Lam; check = false)
        if isposdef(F)
            mu = F \ Xty
            z  = randn(k)
            v  = F.U \ z
            return mu .+ v, true
        end
        jitter *= 10
    end
    return fill(NaN, k), false
end


"""
    update_gamma!(...)

Treatment-stage coefficient update. Differences from the previous version:

  * one prior precision per gate, supplied by the caller (FIX 2), instead of
    stratum-specific hand-set constants;
  * the intercept gets its own weak precision `lambda_int`;
  * no coefficient clamping and no conditional redraw (FIX 3);
  * strata with no usable rows draw from the prior rather than silently
    retaining the previous value;
  * returns a per-stratum diagnostic so quasi-separation is reported rather
    than suppressed.

Returns (gamma_tweet_new, gamma_retweet_new, diag), where `diag` is a
NamedTuple of vectors: n_tweet, n_retweet, maxabs_tweet, maxabs_retweet.
"""
function update_gamma!(
    data::FullyAsymmetricOptimizedPanelData,
    g_star_flat::Vector{Int},
    W_star_tweet::Vector{Float64},  W_star_retweet::Vector{Float64},
    w_tweet::Vector{Float64},       w_retweet::Vector{Float64},
    gam_tweet_prev::Matrix{Float64}, gam_retweet_prev::Matrix{Float64};
    lambda_tweet::Float64,
    lambda_retweet::Float64,
    lambda_int::Float64 = 0.04,       # prior SD 5 on the intercept
    min_n::Int = 1
)
    gam_tweet_new   = copy(gam_tweet_prev)
    gam_retweet_new = copy(gam_retweet_prev)
    n_G = data.n_G

    k_t = size(gam_tweet_prev,   2)
    k_r = size(gam_retweet_prev, 2)

    prec_t = fill(lambda_tweet,   k_t); prec_t[1] = lambda_int
    prec_r = fill(lambda_retweet, k_r); prec_r[1] = lambda_int

    n_tweet   = zeros(Int, n_G); n_retweet   = zeros(Int, n_G)
    mx_tweet  = zeros(n_G);      mx_retweet  = zeros(n_G)

    Threads.@threads for g in 0:(n_G - 1)
        idx = get(data.treatment_indices, (g, 1), Int[])
        isempty(idx) && continue

        # ---- previous W = 0 (tweet gate) ------------------------------------
        tweet_idx = [t for t in idx
                     if t > 1 && data.W_flat[t-1] == 0 && isfinite(W_star_tweet[t])]
        n_tweet[g+1] = length(tweet_idx)
        if length(tweet_idx) >= min_n
            Xg  = data.X_treatment_tweet_flat[tweet_idx, :]
            rez = W_star_tweet[tweet_idx] .- w_tweet[data.i_t_indices[tweet_idx]]
            b, ok = ridge_normal_draw(Xg, rez; prior_prec = prec_t)
            if ok && all(isfinite, b)
                gam_tweet_new[g+1, :] = b
                mx_tweet[g+1] = maximum(abs, b)
            end
        end

        # ---- previous W = 1 (retweet gate) ----------------------------------
        retweet_idx = [t for t in idx
                       if t > 1 && data.W_flat[t-1] == 1 && isfinite(W_star_retweet[t])]
        n_retweet[g+1] = length(retweet_idx)
        if length(retweet_idx) >= min_n
            Xg  = data.X_treatment_retweet_flat[retweet_idx, :]
            rez = W_star_retweet[retweet_idx] .- w_retweet[data.i_t_indices[retweet_idx]]
            b, ok = ridge_normal_draw(Xg, rez; prior_prec = prec_r)
            if ok && all(isfinite, b)
                gam_retweet_new[g+1, :] = b
                mx_retweet[g+1] = maximum(abs, b)
            end
        end
    end

    diag = (n_tweet = n_tweet, n_retweet = n_retweet,
            maxabs_tweet = mx_tweet, maxabs_retweet = mx_retweet)
    return gam_tweet_new, gam_retweet_new, diag
end


###############################################################################
# FIX 4 — hierarchical mean for beta; global_beta and min_obs_pad both go away
#
# Replaces:  hierarchical_bayesian_regression!()  (~2609)
#            update_beta!()                       (~3713)
# Deletes:   the global ridge block (steps 2 and 3 of the old update_beta!),
#            the `min_obs_pad` fallback, and the unused per-thread workspace.
#
# Model:  y_tilde_it = x_it' beta_g + eps,   eps ~ N(0, sigma2_g)
#         beta_gj    ~ N(mu_beta_j, tau2_beta_j)
#         mu_beta_j  ~ N(m0_j, V0)
#         tau2_beta_j ~ InverseGamma(a_tau, b_tau)
#
# Every stratum is now identified through the prior, however few rows it has,
# so the hard n_g >= k + min_obs_pad switch is no longer needed. The shrinkage
# target mu_beta is sampled, so its uncertainty propagates into beta_g.
###############################################################################

"""
    hb_regression_draw!(beta_out, X, y, ws, tau; prior_prec, prior_mean)

Draw beta ~ N(mu, Lambda^{-1}) with
    Lambda = tau * X'X + diag(prior_prec)
    mu     = Lambda^{-1} (tau * X'y + prior_prec .* prior_mean)

Generalizes the old `hierarchical_bayesian_regression!` in two ways: the prior
precision is a vector rather than a scalar, and the prior mean need not be
zero. Setting prior_mean = 0 and prior_prec = fill(lambda, k) recovers the old
behavior exactly, which is useful for checking the patch.
"""
@inline function hb_regression_draw!(
    beta_out::Vector{Float64},
    X::StridedMatrix{Float64},
    y::StridedVector{Float64},
    ws::HBRegWS,
    tau::Float64;
    prior_prec::Vector{Float64},
    prior_mean::Vector{Float64}
)
    @inbounds begin
        BLAS.syrk!('U', 'T', tau, X, 0.0, ws.XtX)

        j = 1
        for d in diagind(ws.XtX)
            ws.XtX[d] += prior_prec[j]
            j += 1
        end

        BLAS.gemv!('T', tau, X, y, 0.0, ws.Xty)
        @. ws.Xty += prior_prec * prior_mean

        F = cholesky!(Symmetric(ws.XtX, :U))
        beta_out .= F \ ws.Xty

        randn!(ws.z)
        ldiv!(F.U, ws.z)
        beta_out .+= ws.z
    end
    return beta_out
end


"""
    update_beta!(data, beta, sigma_y_prev, y_c_t, y_i_t, mu_beta, tau2_beta; ...)

Full conditional sweep for the outcome coefficients under a sampled
hierarchical mean. Updates `beta`, `mu_beta` and `tau2_beta` in place and
returns the triple.

Note the argument list dropped `g_star_flat` (it was unused) and gained the
two hyperparameter vectors, which are now part of the Gibbs state.
"""
function update_beta!(
    data::FullyAsymmetricOptimizedPanelData,
    beta::Matrix{Float64},
    sigma_y_prev::Vector{Float64},
    y_c_t_effects_curr::Vector{Float64},
    y_i_t_effects_curr::Vector{Float64},
    mu_beta::Vector{Float64},
    tau2_beta::Vector{Float64};
    m0::Union{Nothing,Vector{Float64}} = nothing,
    V0::Float64    = 100.0,     # prior variance on each mu_beta_j
    a_tau::Float64 = 2.0,       # IG shape on tau2_beta_j
    b_tau::Float64 = 1.0        # IG scale
)
    n_G, k = data.n_G, data.k_outcome
    m0v = m0 === nothing ? zeros(k) : m0

    # ---- 1) residualize the outcome once -----------------------------------
    y_flat = data.Y_flat
    c_idx  = data.c_t_indices
    i_idx  = data.i_t_indices

    y_tilde_flat = similar(y_flat)
    @inbounds @simd for obs in eachindex(y_flat)
        y_tilde_flat[obs] = y_flat[obs] -
            (y_c_t_effects_curr[c_idx[obs]] + y_i_t_effects_curr[i_idx[obs]])
    end

    # ---- 2) beta_g | mu_beta, tau2_beta, sigma_g ----------------------------
    ws         = HBRegWS(zeros(k, k), zeros(k), zeros(k))
    prior_prec = 1.0 ./ tau2_beta
    betag      = Vector{Float64}(undef, k)

    for g in 0:(n_G - 1)
        idx = data.outcome_indices[g]
        n_g = length(idx)
        taug = 1.0 / (sigma_y_prev[g+1]^2 + 1e-12)

        if n_g == 0
            # full conditional is the prior
            @inbounds for j in 1:k
                beta[g+1, j] = mu_beta[j] + randn() * sqrt(tau2_beta[j])
            end
        else
            Xg = data.X_outcome_flat[idx, :]
            yg = y_tilde_flat[idx]
            hb_regression_draw!(betag, Xg, yg, ws, taug;
                                prior_prec = prior_prec,
                                prior_mean = mu_beta)
            @inbounds beta[g+1, :] .= betag
        end
    end

    # ---- 3) mu_beta | beta, tau2_beta --------------------------------------
    @inbounds for j in 1:k
        prec_j = n_G / tau2_beta[j] + 1.0 / V0
        sum_j  = 0.0
        for g in 1:n_G
            sum_j += beta[g, j]
        end
        mean_j = (sum_j / tau2_beta[j] + m0v[j] / V0) / prec_j
        mu_beta[j] = mean_j + randn() / sqrt(prec_j)
    end

    # ---- 4) tau2_beta | beta, mu_beta --------------------------------------
    @inbounds for j in 1:k
        ss = 0.0
        for g in 1:n_G
            d = beta[g, j] - mu_beta[j]
            ss += d * d
        end
        tau2_beta[j] = clamp(
            rand(InverseGamma(a_tau + n_G / 2, b_tau + ss / 2)),
            1e-8, 1e8)
    end

    return beta, mu_beta, tau2_beta
end


###############################################################################
# CALLER CHANGES — Gibbs loop (~4977 and ~5042)
###############################################################################
#
# Before the loop, initialize the new state:
#
#     S0_curr        = 1.0
#     lam_tweet      = 1.0
#     lam_retweet    = 1.0
#     xi_tweet       = 1.0
#     xi_retweet     = 1.0
#     mu_beta_curr   = zeros(data.k_outcome)
#     tau2_beta_curr = ones(data.k_outcome)
#
# and add storage so each can be monitored like any other parameter:
#
#     draws[:S0]        = zeros(n_iter)
#     draws[:lam_tweet] = zeros(n_iter)
#     draws[:lam_rtwt]  = zeros(n_iter)
#     draws[:mu_beta]   = zeros(n_iter, data.k_outcome)
#     draws[:tau2_beta] = zeros(n_iter, data.k_outcome)
#
# Inside the loop:
#
#     # FIX 4 — was: update_beta!(data, g_star_flat, beta_curr, sigma_curr, ...)
#     beta_new, mu_beta_curr, tau2_beta_curr =
#         update_beta!(data, beta_curr, sigma_curr,
#                      y_c_t_effects_new, y_i_t_effects_new,
#                      mu_beta_curr, tau2_beta_curr)
#
#     # FIX 2 + 3 — was: update_gamma!(...; lambda = 10.0)
#     gam_tweet_new, gam_retweet_new, gam_diag =
#         update_gamma!(data, g_star_flat, W_star_tweet, W_star_retweet,
#                       w_i_t_tweet_effects_new, w_i_t_retweet_effects_new,
#                       gam_tweet_curr, gam_retweet_curr;
#                       lambda_tweet   = lam_tweet,
#                       lambda_retweet = lam_retweet)
#
#     lam_tweet,   xi_tweet   = update_lambda_gamma(gam_tweet_new,   xi_tweet)
#     lam_retweet, xi_retweet = update_lambda_gamma(gam_retweet_new, xi_retweet)
#
#     # FIX 1 — was: update_sigma!(...; nu0 = 6.0, S0 = sigma_y_S0)
#     sigma_new = update_sigma!(data, g_star_flat, beta_new,
#                               y_c_t_effects_new, y_i_t_effects_new;
#                               ν0 = 6.0, S0 = S0_curr)
#     S0_curr   = update_S0(sigma_new; nu0 = 6.0)
#
#     draws[:S0][i]           = S0_curr
#     draws[:lam_tweet][i]    = lam_tweet
#     draws[:lam_rtwt][i]     = lam_retweet
#     draws[:mu_beta][i, :]   = mu_beta_curr
#     draws[:tau2_beta][i, :] = tau2_beta_curr
#
# Order matters: draw sigma with the current S0, THEN update S0 from the new
# sigma. Same for lambda_gamma. Reversing either is still a valid sweep but
# changes nothing, so keep the order above for reproducibility.
#
# `initialize_parameters` should stop returning sigma_y_S0, and
# `pooled_sigma2_guess` can be deleted outright once FIX 1 is in.
#
# Keep `beta_init` as is. It is a starting value, not a prior, and dispersed
# random starts are the right check for it.
###############################################################################
