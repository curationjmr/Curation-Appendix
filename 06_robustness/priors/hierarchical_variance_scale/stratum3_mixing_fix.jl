###############################################################################
# stratum3_mixing_fix.jl
#
# PART A — replacement random-effect updates for 76_V35_julia_20260828_AllData_prior2.jl
#   Paste over the originals (lines ~3812–3905), or `include` this file AFTER the
#   main file. Signatures match exactly, so these methods overwrite the old ones.
#
#   Bug in the originals:  μ_post = sum(residuals) / precision_post
#   Correct conditional:   μ_post = (Σ_j r_j / σ²_{g(j)}) / (Σ_j 1/σ²_{g(j)} + 1/σ²_RE)
#   The old draw is too large by a factor of about mean(σ²_g). When σ²_g > 1, the
#   random effects overshoot, β compensates in the opposite direction, and the
#   next random-effect draw overshoots again. That is the period-2 sawtooth. The
#   stratum with the largest σ_y is affected most. Recentering then pushes the
#   random-effect mean into every intercept, so the error also drifts slowly
#   through β.
#
#   The clamp(-5, 5) is also removed. Truncating a conditional draw means the
#   sampler no longer targets the posterior.
###############################################################################

function update_y_i_t_effects!(data::FullyAsymmetricOptimizedPanelData,
                               g_star_flat::Vector{Int},
                               beta_current::Matrix{Float64},
                               sigma_y_current::Vector{Float64},      # SDs, length n_G
                               sigma_y_i_t_current::Float64,
                               y_i_t_effects_prev::Vector{Float64},
                               y_c_t_effects_curr::Vector{Float64})
    y_new      = copy(y_i_t_effects_prev)
    prec_prior = 1.0 / sigma_y_i_t_current^2
    X, Y       = data.X_outcome_flat, data.Y_flat

    @inbounds for it_idx in 1:data.n_i_t
        obs = data.it_obs_indices[it_idx]
        if isempty(obs)
            y_new[it_idx] = randn() * sigma_y_i_t_current
            continue
        end
        num = 0.0; prec_lik = 0.0
        for o in obs
            g    = g_star_flat[o] + 1
            w    = 1.0 / sigma_y_current[g]^2
            pred = dot(view(X, o, :), view(beta_current, g, :)) +
                   y_c_t_effects_curr[data.c_t_indices[o]]
            num      += w * (Y[o] - pred)
            prec_lik += w
        end
        prec_post     = prec_lik + prec_prior
        y_new[it_idx] = num / prec_post + randn() / sqrt(prec_post)
    end
    return y_new
end

function update_y_c_t_effects!(data::FullyAsymmetricOptimizedPanelData,
                               g_star_flat::Vector{Int},
                               beta_current::Matrix{Float64},
                               sigma_y_current::Vector{Float64},
                               sigma_y_c_t_current::Float64,
                               y_c_t_effects_prev::Vector{Float64},
                               y_i_t_effects_curr::Vector{Float64})
    y_new      = copy(y_c_t_effects_prev)
    prec_prior = 1.0 / sigma_y_c_t_current^2
    X, Y       = data.X_outcome_flat, data.Y_flat

    @inbounds for ct_idx in 1:data.n_c_t
        obs = data.ct_obs_indices[ct_idx]
        if isempty(obs)
            y_new[ct_idx] = randn() * sigma_y_c_t_current
            continue
        end
        num = 0.0; prec_lik = 0.0
        for o in obs
            g    = g_star_flat[o] + 1
            w    = 1.0 / sigma_y_current[g]^2
            pred = dot(view(X, o, :), view(beta_current, g, :)) +
                   y_i_t_effects_curr[data.i_t_indices[o]]
            num      += w * (Y[o] - pred)
            prec_lik += w
        end
        prec_post     = prec_lik + prec_prior
        y_new[ct_idx] = num / prec_post + randn() / sqrt(prec_post)
    end
    return y_new
end


###############################################################################
# PART B — diagnostics. Run in the results-preparation script after
#   draws, data = simulation_data_preparation(...)
#
# NOTE: draws[:beta][:, 3, 2] is stratum 3, column 2 = X_log_length_CURRENT_chain
#       (the slope). The intercept is column 1 (X_intercept).
#       Also, draws[:beta] has been inverse-transformed, so the reported
#       intercept = b0_std − Σ b_j μ_j/σ_j and inherits every slope's mixing.
###############################################################################
using Statistics

function stratum_mixing_report(draws, data; g::Int=3, col::Int=2, burn::Int=1000,
                               n_iter::Int=size(draws[:beta], 1), top::Int=10)
    it  = (burn+1):n_iter
    B   = draws[:beta][it, g, :]
    tgt = B[:, col]

    ac(x, l) = cor(x[1:end-l], x[1+l:end])
    println("β[$g,$col]:  ac1 = ", round(ac(tgt,1), digits=3),
            "   ac2 = ", round(ac(tgt,2), digits=3),
            "   (ac2 > ac1 ⇒ period-2 oscillation)")

    # 1) Which σ_y is largest? The overshoot factor is ≈ σ²_g.
    if haskey(draws, :sigma_y)
        σ̄ = vec(mean(draws[:sigma_y][it, :], dims=1))
        println("mean σ_y by stratum: ", round.(σ̄, digits=3),
                "   σ²: ", round.(σ̄ .^ 2, digits=3))
    else
        println("draws[:sigma_y] not loaded (light=true?) — reload with light=false")
    end

    # 2) Parameters most correlated with the plotted one
    cands = Dict{String,Vector{Float64}}()
    for j in axes(B, 2); j == col || (cands["β[$g,$j]"] = B[:, j]); end
    for h in axes(draws[:beta], 2); h == g || (cands["β[$h,$col]"] = draws[:beta][it, h, col]); end
    for s in (:sigma_y_i_t, :sigma_y_c_t, :S0)
        haskey(draws, s) && (cands[string(s)] = vec(draws[s][it, :]))
    end
    haskey(draws, :sigma_y) && (cands["σ_y[$g]"] = draws[:sigma_y][it, g])
    ranked = sort(collect(cands), by = kv -> -abs(cor(tgt, kv[2])))
    println("\nTop correlations with β[$g,$col]:")
    for (k, v) in ranked[1:min(top, end)]
        println("  ", rpad(k, 18), round(cor(tgt, v), digits=3))
    end

    # 3) How much of X[:, col] varies within i_t cells, among stratum-g rows?
    #    If this is ~0, the slope is identified only between cells and trades
    #    off against y_i_t_effects.
    x   = data.X_outcome_flat[:, col]
    rows_g = Set(data.outcome_indices[g-1])
    ss_w = 0.0; ss_t = 0.0; xs = Float64[]
    for ix in data.it_obs_indices
        sub = [x[o] for o in ix if o in rows_g]
        isempty(sub) && continue
        m = mean(sub); ss_w += sum(abs2, sub .- m); append!(xs, sub)
    end
    ss_t = sum(abs2, xs .- mean(xs))
    println("\nwithin-i_t share of var(X[:, $col]) in stratum $g: ",
            round(ss_w / ss_t, digits=3))
    return ranked
end

# usage:
#   stratum_mixing_report(draws, data; g=3, col=2, burn=1000, n_iter=30000)
#   stratum_mixing_report(draws, data; g=3, col=1, burn=1000, n_iter=30000)  # the intercept
