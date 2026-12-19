# Zero-RE prediction: all outcome and transition random-effect offsets are zero.
# Optional combined sensitivity: #5, #6 and #10.
# Active driver: run_analysis_distribution_raw. Memory improvements common to all variants.
# Run each variant in a fresh Julia process; output folders are separate.
# julia - import and setup functions
# import Pkg; Pkg.add("NPZ")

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

# ── data I/O & tabulation ───────────────────────────────────────────────
using DataFrames, XLSX, FilePathsBase, PrettyTables, CSV, DuckDB, DBInterface, Parquet, Tables
using SHA
using JLD2, Serialization                      # binary / checkpoint files

# ── performance helpers / SIMD / threading ──────────────────────────────
using LoopVectorization, Tullio
using Base.Threads                               # @threads, nthreads()
# LinearAlgebra.BLAS.set_num_threads(1)            # keep BLAS single-threaded

# ── Bayesian output inspection & plotting ───────────────────────────────
using MCMCChains, StatsPlots, Plots
using MCMCChains: mcse, ess, rhat
using Logging
global_logger(SimpleLogger(stderr, Logging.Error))

# Add thread-safe RNG (required for parallel sampling)
function make_thread_safe_rngs(base_seed::Int)
    rngs = [Random.MersenneTwister(base_seed + tid * 123456) for tid in 1:Threads.nthreads()]
    return rngs
end


# Which reply-timing horizon to control for. Ratio_1hr / 3hr / 6hr / 8hr /
# 10hr / 12hr are all present in the panel; the design column is named after it.
const RATIO_COL = "Ratio_3hr"
const RATIO_SYM = Symbol("X_" * RATIO_COL)

# Include the coverage indicator alongside the ratio (dummy-variable
# adjustment). Set false to drop it -- then unobserved rows enter as ratio = 0,
# which is a real value on the ratio's scale, so this is only for diagnostics.
const INCLUDE_HAS_RATIO_DUMMY = true

# The estimation window. Must match what the panel was built with. The panel has
# to be a contiguous PREFIX of each author's sequence: transitions are built on
# row adjacency, so an interior hole silently corrupts them.
const WINDOW_START = DateTime(2019, 1, 1)
const WINDOW_END   = DateTime(2019, 7, 1)   # exclusive



# BLAS.set_num_threads(1)
Threads.nthreads()  

# julia - needed functions
"""
REAL DATA VERSION: 
- Uses actual Twitter data instead of simulation
- Parameters are INITIAL VALUES for estimation, not "true" values  
- Random effects should be estimated during MCMC, not pre-generated
- Some simulation components commented out but preserved for reference
"""

function sim_panel_sequence(parquet_path;dir_path, seed::Int=42)
    """Load and prepare real Twitter data with fully asymmetric covariate sets"""
    Random.seed!(seed)

    # Read the real CSV file - using the same path that works in Python
    # dir_path_Pankhuri = "/Users/malh0004/Dropbox/ContentCuration_SocialNetworks/"
    # dir_path_Mina = "/Users/minaameri/Dropbox/Work/Shared Research/ContentCuration_SocialNetworks/"
    # dir_path = isdir(dir_path_Pankhuri) ? dir_path_Pankhuri : dir_path_Mina

    
    # subset_path = "all_controls_v3_100usersRAND200k.csv"
    # subset_path = "all_controls_2501105_100usersRANDall200k.csv"
    
    # # Check if the trimmed file already exists
    # if isfile(subset_path)
    #     println("Loading existing 200k sample dataset...")
    #     df_raw = CSV.read(subset_path, DataFrame)
    # else
    #     println("Sample file not found. Loading original dataset...")

        # df_full = CSV.read(dir_path * "JMR Revisions/Code PK/All controls/all_controls_v3.csv", DataFrame)
        # df_full = DataFrame(Parquet.File(dir_path * "JMR Revisions/Code PK/All controls/all_controls_v1.parquet"))

        # --- Load parquet via DuckDB ---
        con = DuckDB.DB()
        df_full = DataFrame(DBInterface.execute(con, "SELECT * FROM read_parquet(?)", (parquet_path,)))
        
       # --- Parse created_at into DateTime column ---
        fmt = dateformat"yyyy-mm-dd HH:MM:SS"
        
        df_full.created_time = if eltype(df_full.created_at) <: DateTime
            df_full.created_at
        elseif eltype(df_full.created_at) <: AbstractString
            DateTime.(df_full.created_at, fmt)
        else
            DateTime.(string.(df_full.created_at), fmt)
        end
        
        # --- Sort by author and time ---
        sort!(df_full, ["author.id", "created_time"])  # assumes column is "author_id" not "author.id"
        
        # --- Add lag columns by individual ---
        grouped = groupby(df_full, "author.id")
        
        df_full.lag_current_RETWEET_chain = combine(grouped, 
            "current_RETWEET_chain" => (x -> lag(x, 1)) => :lag_current_RETWEET_chain
        ).lag_current_RETWEET_chain
        
        df_full.lag_current_TWEET_chain = combine(grouped, 
            "current_TWEET_chain" => (x -> lag(x, 1)) => :lag_current_TWEET_chain
        ).lag_current_TWEET_chain
        
        df_full.lag_prev_RETWEET_chain = combine(grouped, 
            "prev_RETWEET_chain" => (x -> lag(x, 1)) => :lag_prev_RETWEET_chain
        ).lag_prev_RETWEET_chain
        
        df_full.lag_prev_TWEET_chain = combine(grouped, 
            "prev_TWEET_chain" => (x -> lag(x, 1)) => :lag_prev_TWEET_chain
        ).lag_prev_TWEET_chain

        # df_full.lag_average_like_count_current_TWEET_chain = combine(grouped, 
        #     "average_like_count_current_TWEET_chain" => (x -> lag(x, 1)) => :lag_average_like_count_current_TWEET_chain
        # ).lag_average_like_count_current_TWEET_chain
        
        # df_full.lag_average_like_count_current_RETWEET_chain = combine(grouped, 
        #     "average_like_count_current_RETWEET_chain" => (x -> lag(x, 1)) => :lag_average_like_count_current_RETWEET_chain
        # ).lag_average_like_count_current_RETWEET_chain

        df_full.lag_average_like_count_prev_TWEET_chain = combine(grouped, 
            "average_like_count_prev_TWEET_chain" => (x -> lag(x, 1)) => :lag_average_like_count_prev_TWEET_chain
        ).lag_average_like_count_prev_TWEET_chain
        
        df_full.lag_average_like_count_prev_RETWEET_chain = combine(grouped, 
            "average_like_count_prev_RETWEET_chain" => (x -> lag(x, 1)) => :lag_average_like_count_prev_RETWEET_chain
        ).lag_average_like_count_prev_RETWEET_chain

        
        # --- Randomly subsample individuals ---
        length_PREVIOUS_chain =(ifelse.(df_full[!, "is_retweet"] .> 0,Float64.(coalesce.(df_full[!, :prev_TWEET_chain], 0)),Float64.(coalesce.(df_full[!, :prev_RETWEET_chain], 0))))

        lagged_daily_followers = coalesce.(df_full[!, "author.public_metrics.followers_count"],0.0)
        mask = (length_PREVIOUS_chain .> 0) .& (lagged_daily_followers .> 1000)
        # mask = ( 100000 .<= lagged_daily_followers .<1000000 ) .& (length_PREVIOUS_chain.>0)
        # mask = ( lagged_daily_followers .<100000 ) .& (length_PREVIOUS_chain.>0)
        # mask = ( lagged_daily_followers .>=1000000 ) .& (length_PREVIOUS_chain.>0)
        individual_ids = unique(Int.(df_full[mask,"author.id"]))
        rng = MersenneTwister(seed)
        #rand_ids = StatsBase.sample(rng, sort(unique(individual_ids)), 50; replace=false, ordered=true)
        #println(" Selected user IDs (for reproducibility check):")
        #println(rand_ids)

        mask = in.(Int.(df_full[!,"author.id"]), Ref(individual_ids))
        df_raw_shrink = df_full[mask, :]
        
        # --- Randomly subsample rows ---
        #selected = StatsBase.sample(rng, 1:nrow(df_raw_shrink), min(400000,nrow(df_raw_shrink)); replace=false, ordered=true)
        df_raw = df_raw_shrink#[selected, :]
        #CSV.write(subset_path, df_raw)
   #end
    # df_raw = CSV.read(file_path, DataFrame)
    
    # Limit to 10,000 rows for testing/faster execution
    # df_raw = df_raw[1:min(100000, nrow(df_raw)), :]

        println("Saving sample dataset...")
        #CSV.write(subset_path, df_raw)
   #end
    # df_raw = CSV.read(file_path, DataFrame)
    
    # Limit to 10,000 rows for testing/faster execution
    # df_raw = df_raw[1:min(100000, nrow(df_raw)), :]
    
    println("Loaded $(nrow(df_raw)) raw observations")
    
    # Use existing author IDs from the data
    individual_id = Int.(df_raw[!, "author.id"])
    
    # Parse dates and create day variable - handle your specific datetime format
    # created_at = DateTime.(df_raw[!, "created_at"], "yyyy-mm-dd HH:MM:SS")
    fmt = dateformat"yyyy-mm-dd HH:MM:SS"  # only used if strings
    created_at = if eltype(df_raw[!, "created_at"]) <: DateTime
        df_raw[!, "created_at"]
    elseif eltype(df_raw[!, "created_at"]) <: AbstractString
        DateTime.(df_raw[!, "created_at"], fmt)
    else
        # Fallback: parse from string for any other type (e.g., DuckDB might return something string-like)
        DateTime.(string.(df_raw[!, "created_at"]), fmt)
    end
        
#----------------------------------------------------------------------
    # day = Dates.dayofyear.(created_at)
    start_date = Date("2019-01-01")    
    day = Dates.value.(Date.(created_at) .- start_date) .+ 1

    # ---- window guard ------------------------------------------------------
    # The panel must be a contiguous prefix of each author's sequence. If rows
    # from outside the configured window are present, the panel was not built
    # the way this script assumes.
    let lo = minimum(created_at), hi = maximum(created_at)
        println(">> data window: ", lo, "  ..  ", hi,
                "   (", length(unique(Date.(created_at))), " distinct days)")
        if lo < WINDOW_START || hi >= WINDOW_END
            error("Data falls outside the configured window " *
                  "[$(WINDOW_START), $(WINDOW_END)). Rebuild the panel with " *
                  "build_H1_2019_ratio_panel.py --start/--end, or adjust " *
                  "WINDOW_START / WINDOW_END at the top of this file.")
        end
    end
#----------------------------------------------------------------------

    
    # Create observation numbers within individuals
    df_temp = DataFrame(individual_id=individual_id, created_at=created_at)
    sort!(df_temp, [:individual_id, :created_at])
    gdf = groupby(df_temp, :individual_id)
    i_obs_number = vcat([1:nrow(subdf) for subdf in gdf]...)
    
    # Filter to users with sufficient observations
    user_counts = combine(groupby(df_temp, :individual_id), nrow => :count)
    valid_users = user_counts[user_counts.count .>= 10, :individual_id]
    valid_mask = in.(individual_id, Ref(Set(valid_users)))
    
    # Apply filter to all variables
    individual_id = individual_id[valid_mask]
    day = day[valid_mask]
    created_at = created_at[valid_mask]
    i_obs_number = i_obs_number[valid_mask]
    df_raw = df_raw[valid_mask, :]
    
    # Renumber individual IDs to be consecutive
    unique_ids = unique(individual_id)
    id_mapping = Dict(old_id => new_id for (new_id, old_id) in enumerate(unique_ids))
    individual_id = [id_mapping[id] for id in individual_id]
    
    n_individuals = length(unique_ids)
    total_obs = length(individual_id)
    
    # Create basic DataFrame structure
    df = DataFrame(
        individual_id = individual_id, 
        i_obs_number = i_obs_number, 
        day = day
    )
    
    # Map topic variable without using CategoricalArrays - handle missing values
    if "topic" in names(df_raw)
        # Replace missing topics with "unknown"
        topic_clean = coalesce.(df_raw[!, "topic"], "unknown")
        unique_topics = unique(topic_clean)
        topic_mapping = Dict(topic => i for (i, topic) in enumerate(unique_topics))
        df.topic = [topic_mapping[topic] for topic in topic_clean]
        n_topics = length(unique_topics)
    else
        df.topic = ones(Int, total_obs)
        n_topics = 1
    end
    
    n_day = length(unique(day))
    n_G = 4

    # Map real covariates to expected names
    df.X_is_weekend = Float64.(coalesce.(df_raw[!, "is_weekend"], 0.0))
    h = hour.(created_at)  # 0–23 integer hours
    df.X_t_8_12am  = Int.( (8  .<= h) .& (h .< 12) )   # 08:00–11:59
    df.X_t_12_4pm  = Int.( (12 .<= h) .& (h .< 16) )   # 12:00–15:59
    df.X_t_4_8pm   = Int.( (16 .<= h) .& (h .< 20) )   # 16:00–19:59
    df.X_t_8_12pm  = Int.( (20 .<= h) .& (h .<= 23) )  # 20:00–23:59

    df.X_log_time_since_last_post = log1p.(Float64.(coalesce.(df_raw[!, "time_since_last_post"], 0)))

    # post characteristics
    df.X_is_quote = Int.(coalesce.(df_raw[!, "is_quote"], false))
    df.X_quote_similarity = Float64.(coalesce.(df_raw[!, "quote_similarity_tfidf"], false))
    df.X_log_quote_popularity = log1p.(Float64.(coalesce.(df_raw[!, "Tweet_Likes"], 0)))
    df.X_log_similarity_score = log1p.(Float64.(coalesce.(df_raw[!, "similarity_score_past_14d"], 0)))
    df.X_log_word_count = log1p.(Float64.(coalesce.(df_raw[!, "word_count"], 0)))
    df.X_log_hashtag_count = log1p.(Float64.(coalesce.(df_raw[!, "hashtag_count"], 0)))
    df.X_log_mention_count = log1p.(Float64.(coalesce.(df_raw[!, "mention_count"], 0)))
    df.X_log_emoji_count = log1p.(Float64.(coalesce.(df_raw[!, "emoji_count"], 0)))
    df.X_log_ad_count = log1p.(Float64.(coalesce.(df_raw[!, "ad_count"], 0)))
    df.X_log_media_count = log1p.(Float64.(coalesce.(df_raw[!, "media_count"], 0)))
    df.X_log_url_count = log1p.(Float64.(coalesce.(df_raw[!, "url_count"], 0)))
    # ---- reply-timing control (dummy-variable adjustment) ------------------
    # Ratio_Xhr is the share of a tweet's replies that arrived within X hours.
    # It exists only for original tweets that got at least one reply AND were
    # captured by the reply scrape -- roughly 19% of outcome-equation rows here.
    # Dropping the uncovered rows would tear holes in the middle of every
    # author's sequence and corrupt the state transitions, so instead every row
    # is kept and the control enters as:
    #     X_<RATIO_COL> = has_ratio * Ratio     (0 where unobserved)
    #     X_has_ratio   = 1{Ratio observed}
    # The ratio slope is identified off covered rows; the dummy absorbs the
    # level difference for the rest.
    if !(RATIO_COL in names(df_raw)) || !("has_ratio" in names(df_raw))
        error("Panel is missing $(RATIO_COL) and/or has_ratio. This script " *
              "expects the panel produced by build_H1_2019_ratio_panel.py.")
    end
    df.X_has_ratio = Float64.(coalesce.(df_raw[!, "has_ratio"], 0))
    df[!, RATIO_SYM] = df.X_has_ratio .* Float64.(coalesce.(df_raw[!, RATIO_COL], 0.0))

    let is_orig = df_raw[!, "is_retweet"] .== 0,
        obs     = df[df.X_has_ratio .> 0, RATIO_SYM]
        println(">> reply-timing control: ", RATIO_COL,
                INCLUDE_HAS_RATIO_DUMMY ? " (+ X_has_ratio dummy)" : " (no dummy)")
        println("   coverage: ",
                round(100 * mean(df.X_has_ratio), digits=1), "% of all rows, ",
                round(100 * sum(df.X_has_ratio[is_orig]) / max(sum(is_orig), 1),
                      digits=1), "% of original-tweet (outcome) rows")
        if isempty(obs) || std(obs) ≈ 0
            error("$(RATIO_COL) is missing or constant where observed - it " *
                  "cannot enter the design. Rebuild the panel with " *
                  "build_H1_2019_ratio_panel.py.")
        end
        println("   where observed: mean=", round(mean(obs), digits=4),
                "  sd=", round(std(obs), digits=4))
        if !INCLUDE_HAS_RATIO_DUMMY
            println("   NOTE: X_has_ratio is NOT in the design; unobserved rows ",
                    "therefore enter as ratio = 0, a real value on this scale.")
        end
    end

    wc = Float64.(coalesce.(df_raw[!, "word_count"], 0))
    hc = Float64.(coalesce.(df_raw[!, "hashtag_count"], 0))
    ec = Float64.(coalesce.(df_raw[!, "emoji_count"], 0))
    mc = Float64.(coalesce.(df_raw[!, "mention_count"], 0))
    
    # avoid divide-by-zero: only divide where wc > 0, else 0.0
    df.X_hashtag_ratio  = ifelse.(wc .> 0, hc ./ wc, 0.0)
    df.X_emoji_ratio    = ifelse.(wc .> 0, ec ./ wc, 0.0)
    df.X_mention_ratio  = ifelse.(wc .> 0, mc ./ wc, 0.0)    # Embedding columns (assumes columns are named "embedding_0" through "embedding_49" in df_raw)
    for i in 0:49
        col_name_raw = Symbol("embedding_$(i)")
        col_name_out = Symbol("X_embedding_$(i)")
        df[!, col_name_out] = Float64.(coalesce.(df_raw[!, col_name_raw], 0.0))
    end
     # Create average embedding variables for past 14 days (0-49)
    for i in 0:49
        col_name = "average_embedding_past_14d_$(i)"
        var_name = Symbol("X_average_embedding_past_14d_$(i)")
        df[!, var_name] = Float64.(coalesce.(df_raw[!, col_name], 0.0))
    end
    df.X_sentiment_score = Float64.(coalesce.(df_raw[!, "sentiment_score"], 0.0))
    
    for i in 0:19
        col_name_raw = Symbol("emb_$(i)")
        col_name_out = Symbol("X_node_embedding$(i)")
        df[!, col_name_out] = Float64.(coalesce.(df_raw[!, col_name_raw], 0.0))
    end

    # Add Category covariate
    category_clean = coalesce.(df_raw[!, "Category"], "unknown")
    unique_categories = unique(category_clean)
    categories_to_create = unique_categories[1:end-1] # Exclude the last category to avoid multicollinearity
    for cat in categories_to_create
        col_name = Symbol("X_category_$cat")
        df[!, col_name] = category_clean .== cat
    end

    # creator characteristics
    gender_clean = coalesce.(df_raw[!, "Gender"], "unknown")
    unique_genders = unique(gender_clean)
    # println(unique_genders)
    gender_mapping = Dict(gender => (i-1) for (i, gender) in enumerate(unique_genders))
    df.X_gender = Float64.([gender_mapping[gender] for gender in gender_clean]) 
    df.X_has_gender = Int.([x <= 1 for x in df.X_gender])  
    df.X_gender[df.X_gender .> 1] .= 0  
    df.X_is_verified = Float64.(coalesce.(df_raw[!, "author.verified"], 0.0))
    df.lagged_daily_followers = coalesce.(df_raw[!, "lagged_daily_followers"],df_raw[!, "daily_followers"])
    df.lagged_daily_followers = coalesce.(df.lagged_daily_followers,df_raw[!, "author.public_metrics.followers_count"])
    df.lagged_daily_followers .= max.(df.lagged_daily_followers, 1000)
    df.X_log_lagged_daily_followers_count = log1p.(df.lagged_daily_followers)
    df.X_log_in_degree = log1p.(Float64.(coalesce.(df_raw[!, "in_degree"], 0)))
    df.X_log_age_account = log1p.(Float64.(coalesce.(df_raw[!, "age_account"], 0)))
    df.X_log_eigenvector = log1p.(Float64.(coalesce.(df_raw[!, "eigenvector"], 0)))
    df.X_log_betweenness = log1p.(Float64.(coalesce.(df_raw[!, "betweenness"], 0)))
    df.X_log_authority_score = log1p.(Float64.(coalesce.(df_raw[!, "authority_score"], 0)))
    df.X_log_follower_to_following_ratio = log1p.(Float64.(coalesce.(df_raw[!, "follower_to_following_ratio"], 0)))
    df.X_log_follower_impressions = log1p.(Float64.(coalesce.(df_raw[!, "follower_impressions"], 0)))
    
    df.X_intercept = ones(total_obs)

    # treatment
    W = Int.(df_raw[!, "is_retweet"])
    W_t = W
    W_t_1 = Int.(df_raw[!, "previous_is_retweet"]) 
    println(mean(W))
    println(mean(W_t_1))

    # ---- SANITY CHECK: both treatment arms must be populated -------------
    # If is_retweet is constant (e.g. the input parquet contains only original
    # tweets), the retweet arm of the model has no data: gamma_retweet /
    # alpha_retweet are identified by the prior only, several retweet-chain
    # covariates become exactly constant, and normalization later divides by
    # sigma = 0 -> Inf/NaN draws -> "quantiles are undefined in presence of
    # NaNs" when the first posterior summary is written.
    let mW = mean(W), mW1 = mean(W_t_1)
        if !(0.0 < mW < 1.0)
            error("is_retweet is constant in the input data (mean(W) = $mW): " *
                  "there are no retweet observations, so the retweet arm of the " *
                  "model cannot be estimated. Rebuild the input parquet so that " *
                  "retweet rows are retained (left-join the Ratio_Xhr controls " *
                  "onto the full panel instead of inner-joining the " *
                  "original-tweets-only file).")
        end
        if !(0.0 < mW1 < 1.0)
            error("previous_is_retweet is constant in the input data (mean = $mW1).")
        end
        if abs(mW - mW1) > 0.05
            println("!! WARNING: mean(is_retweet)=", mW, " but ",
                    "mean(previous_is_retweet)=", mW1, ". The lagged treatment ",
                    "flag may refer to rows that are absent from the panel.")
        end
    end
    # ----------------------------------------------------------------------

    # controls for all models
    df.X_log_posts_past_14d_excl_t = log1p.(Float64.(coalesce.(df_raw[!, "posts_past_14d_excl_t"], 0)))   
    df.X_log_avg_likes_TWEETs_past_14d_excl_t = log1p.(Float64.(coalesce.(df_raw[!, "avg_likes_TWEETs_past_14d_excl_t"], 0)))
    df.X_log_content_variety_past_14d = log1p.(Float64.(coalesce.(df_raw[!, "content_variety_past_14d"], 0)))
    df.X_trend_intensity = (Float64.(coalesce.(df_raw[!, "trend_intensity"], 0)))
    df.X_trending_hashtag = (Float64.(coalesce.(df_raw[!, "trending_hashtag"], 0)))


    
    # retweets characteristics, for all models
    df.X_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain = log1p.(Float64.(coalesce.(df_raw[!, "lag_average_ratio_retweet_popularity_of_RETWEET_chain"], 0)))   
    df.X_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain = log1p.(Float64.(coalesce.(df_raw[!, "lag_average_retweeted_username_follower_count_of_RETWEET_chain"], 0)))
    df.X_lag_average_similarity_score_past_14d_of_RETWEET_chain = (Float64.(coalesce.(df_raw[!, "lag_average_similarity_score_past_14d_of_RETWEET_chain"], 0)))
    df.X_lag_average_trend_intensity_of_RETWEET_chain = (Float64.(coalesce.(df_raw[!, "lag_average_trend_intensity_of_RETWEET_chain"], 0)))
    df.X_lag_average_bio_similarity_of_RETWEET_chain = (Float64.(coalesce.(df_raw[!, "lag_average_bio_similarity_of_RETWEET_chain"], 0)))
    df.X_lag_log_average_word_count_of_RETWEET_chain = (Float64.(coalesce.(df_raw[!, "lag_average_word_count_of_RETWEET_chain"], 0)))
    df.X_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain=log1p.(Float64.(coalesce.(df_raw[:,"lag_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain"], 0)))
    df.X_lag_log_average_overlap_count_edges_of_RETWEET_chain=log1p.(Float64.(coalesce.(df_raw[:,"lag_average_overlap_count_edges_of_RETWEET_chain"], 0)))
    


    # Combining the chain length variables betweet tweet and retweet versions    
    # outcome versions (no lag)
    df_raw.X_length_CURRENT_chain = ifelse.(W_t .> 0, Float64.(coalesce.(df_raw[!, :current_RETWEET_chain], 0)),Float64.(coalesce.(df_raw[!, :current_TWEET_chain], 0))) .+1 
    df.X_log_length_CURRENT_chain = log.(ifelse.(W_t .> 0, Float64.(coalesce.(df_raw[!, :current_RETWEET_chain], 0)),Float64.(coalesce.(df_raw[!, :current_TWEET_chain], 0))) .+1 .+1)
    df.X_log_length_CURRENT_chain_sq = df.X_log_length_CURRENT_chain .* df.X_log_length_CURRENT_chain
    df.X_log_length_PREVIOUS_chain =log.(ifelse.(W_t .> 0,Float64.(coalesce.(df_raw[!, :prev_TWEET_chain], 0)),Float64.(coalesce.(df_raw[!, :prev_RETWEET_chain], 0))).+1)
    df.X_log_length_PREVIOUS_chain_sq = df.X_log_length_PREVIOUS_chain .* df.X_log_length_PREVIOUS_chain

    df.X_log_length_CURRENT_x_length_PREV = df.X_log_length_CURRENT_chain .* df.X_log_length_PREVIOUS_chain
    df.X_log_length_CURRENT_sq_x_length_PREV = df.X_log_length_CURRENT_chain_sq .* df.X_log_length_PREVIOUS_chain
    df.X_log_length_CURRENT_x_length_PREV_sq = df.X_log_length_CURRENT_chain .* df.X_log_length_PREVIOUS_chain_sq
    df.X_log_length_CURRENT_sq_x_length_PREV_sq = df.X_log_length_CURRENT_chain_sq .* df.X_log_length_PREVIOUS_chain_sq

    focal_post_like_portion  = ifelse.(df_raw.X_length_CURRENT_chain .> 0, Float64.(coalesce.(df_raw[!, "public_metrics.like_count"], 0.0)) ./ df_raw.X_length_CURRENT_chain, 0.0)
    df.X_log_average_like_count_CURRENT_chain = log.(ifelse.(W_t .> 0, 
                                                            Float64.(coalesce.(df_raw.average_like_count_current_RETWEET_chain, 0)), 
                                                            Float64.(coalesce.(df_raw.average_like_count_current_TWEET_chain, 0)))
                                                    - focal_post_like_portion
                                                    .+1)
    df.X_not_first_tweet_of_chain = ifelse.((W_t .== 0) .&& (df_raw.X_length_CURRENT_chain .>1),1,0)
    df.X_log_average_like_count_PREVIOUS_chain =log.(ifelse.(W_t_1 .> 0, Float64.(coalesce.(df_raw.lag_average_like_count_prev_TWEET_chain, 0)), Float64.(coalesce.(df_raw.lag_average_like_count_prev_RETWEET_chain, 0))).+1)
    df.X_log_length_CURRENT_x_average_like_count_PREV = df.X_log_average_like_count_PREVIOUS_chain .* df.X_log_length_CURRENT_chain
    df.X_log_length_CURRENT_x_retweet_popularity = df.X_log_length_CURRENT_chain .* df.X_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain
    df.X_log_length_CURRENT_x_retweet_followers  = df.X_log_length_CURRENT_chain .* df.X_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain
    df.X_log_length_CURRENT_x_retweet_similarity_score_past_14d = df.X_log_length_CURRENT_chain .* df.X_lag_average_similarity_score_past_14d_of_RETWEET_chain

    # other models
    df.X_lag_log_length_PREVIOUS_chain =log.(ifelse.(W_t_1 .> 0,Float64.(coalesce.(df_raw.lag_prev_TWEET_chain, 0)),Float64.(coalesce.(df_raw.lag_prev_RETWEET_chain, 0))).+1)
    df.X_lag_log_length_PREVIOUS_chain_sq = df.X_log_length_PREVIOUS_chain .* df.X_log_length_PREVIOUS_chain
    df.X_lag_log_length_CURRENT_chain = log.(ifelse.(W_t_1 .> 0, Float64.(coalesce.(df_raw[!, :lag_current_RETWEET_chain], 0)),Float64.(coalesce.(df_raw[!, :lag_current_TWEET_chain], 0))) .+1 .+1)
    df.X_lag_log_length_CURRENT_chain_sq = df.X_log_length_CURRENT_chain .* df.X_log_length_CURRENT_chain

    df.X_lag_log_length_CURRENT_x_length_PREV = df.X_lag_log_length_CURRENT_chain .* df.X_lag_log_length_PREVIOUS_chain
    df.X_lag_log_length_CURRENT_sq_x_length_PREV = df.X_lag_log_length_CURRENT_chain_sq .* df.X_lag_log_length_PREVIOUS_chain
    df.X_lag_log_length_CURRENT_x_length_PREV_sq = df.X_lag_log_length_CURRENT_chain .* df.X_lag_log_length_PREVIOUS_chain_sq
    df.X_lag_log_length_CURRENT_sq_x_length_PREV_sq = df.X_lag_log_length_CURRENT_chain_sq .* df.X_lag_log_length_PREVIOUS_chain_sq

    # Add hinge features: (L - c)_+ = max(0, L - c)
    # (0.20,0.40,.5, 0.60, .7,0.80,.9)
    # current,retweet(1.0, 2.0000000000000004, 3.0, 3.999999999999999, 5.999999999999999, 9.000000000000002, 14.999999999999998)
    # current,tweet(2.0000000000000004, 3.999999999999999, 8.000000000000002, 16.0, 47.00000000000001, 14170.0, 45323.000000000015)
    # prev,retweet(1.0, 1.0, 1.0, 2.0000000000000004, 3.0, 3.999999999999999, 6.999999999999998)
    # prev,tweet(1.0, 1.0, 1.0, 2.0000000000000004, 2.0000000000000004, 3.999999999999999, 6.999999999999998)
    knots_hinge = [1, 2, 3, 4, 8, 16]
    for c in 1:length(knots_hinge)
        cname = Symbol("X_log_length_CURRENT_chain_section_", replace(string(Int(round(c))), "," => ""))
        df[!, cname] = max.(0.0, df.X_log_length_CURRENT_chain .- log1p(knots_hinge[c]))
        cname = Symbol("X_lag_log_length_CURRENT_chain_section_", replace(string(Int(round(c))), "," => ""))
        df[!, cname] = max.(0.0, df.X_lag_log_length_CURRENT_chain .- log1p(knots_hinge[c]))
        cname = Symbol("X_log_length_PREVIOUS_chain_section_", replace(string(Int(round(c))), "," => ""))
        df[!, cname] = max.(0.0, df.X_log_length_PREVIOUS_chain .- log1p(knots_hinge[c]))
        cname = Symbol("X_lag_log_length_PREVIOUS_chain_section_", replace(string(Int(round(c))), "," => ""))
        df[!, cname] = max.(0.0, df.X_lag_log_length_PREVIOUS_chain .- log1p(knots_hinge[c]))
    end

    for i in 1:length(knots_hinge), j in 1:length(knots_hinge)
        cname = Symbol("X_log_length_inter_curr_", i, "_prev_", j)
        df[!, cname] = df[!, Symbol("X_log_length_CURRENT_chain_section_", i)] .* df[!, Symbol("X_log_length_PREVIOUS_chain_section_", j)]
        cname = Symbol("X_lag_log_length_inter_curr_", i, "_prev_", j)
        df[!, cname] = df[!, Symbol("X_lag_log_length_CURRENT_chain_section_", i)] .* df[!, Symbol("X_lag_log_length_PREVIOUS_chain_section_", j)]
    end


    
    df.X_lag_log_average_like_count_CURRENT_chain = log.(ifelse.(W_t_1 .> 0, Float64.(coalesce.(df_raw.lag_average_like_count_current_RETWEET_chain, 0)), Float64.(coalesce.(df_raw.lag_average_like_count_current_TWEET_chain, 0))).+1)
    df.X_lag_log_average_like_count_PREVIOUS_chain =log.(ifelse.(W_t_1 .> 0, Float64.(coalesce.(df_raw.lag_average_like_count_prev_TWEET_chain, 0)), Float64.(coalesce.(df_raw.lag_average_like_count_prev_RETWEET_chain, 0))).+1)
    df.X_lag_log_length_CURRENT_x_average_like_count_PREV = df.X_log_average_like_count_PREVIOUS_chain .* df.X_lag_log_length_CURRENT_chain
    
    df.X_lag_log_length_CURRENT_x_retweet_popularity = df.X_lag_log_length_CURRENT_chain .* df.X_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain
    df.X_lag_log_length_CURRENT_x_retweet_followers  = df.X_lag_log_length_CURRENT_chain .* df.X_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain
    df.X_lag_log_length_CURRENT_x_retweet_similarity_score_past_14d = df.X_lag_log_length_CURRENT_chain .* df.X_lag_average_similarity_score_past_14d_of_RETWEET_chain

    # intermediate outcome
    # #calculate z based on each individual median . Convert mentions to binary using each individual's median cutoff
    mentions_raw = Float64.(coalesce.(df_raw[!, "mentions_since_last_post"], 0.0))
    # df.Y_mentions = mentions_raw
    
    # Calculate Z based on each individual's median
    z_individual_median = zeros(Int, length(mentions_raw))
    for individual in unique(individual_id)
        individual_mask = individual_id .== individual
        individual_mentions = mentions_raw[individual_mask]
        
        if length(individual_mentions) > 1
            individual_median = median(individual_mentions)
            z_individual_median[individual_mask] = Int.(individual_mentions .> individual_median)
        else
            # For individuals with only one observation, use global median as fallback
            z_individual_median[individual_mask] = Int.(individual_mentions .> median(mentions_raw))
        end
    end

    z_binary = Int.(mentions_raw .>= 1.0)
    Z = z_individual_median
    # Z = z_binary


    # outcome    
    likes = Float64.(coalesce.(df_raw[!, "public_metrics.like_count"], 0.0))
    followers = df.lagged_daily_followers
    Y = log.(likes .+ 1)
    Y_ratio = likes./followers
    Y_logratio = log.(likes./followers .+1)
    Y_logscaledratio = log.((likes*1000)./followers .+1)

    df.Y_log_likes = log1p.(df_raw[:,"public_metrics.like_count"])
    df.Y_log_retweeted_username_follower_count = log1p.(coalesce.(df_raw[:,"retweeted_username_follower_count"],0.0))
    df.Y_log_retweet_popularity = log1p.(coalesce.(df_raw[:,"retweet_popularity"],0.0))
    df.Y_bio_similarity = (coalesce.(df_raw[:,"bio_similarity"],0.0))
    df.Y_similarity_score_past_14d = df_raw[:,"similarity_score_past_14d"]
    df.Y_trend_intensity = (Float64.(coalesce.(df_raw[!, "trend_intensity"], 0)))
    df.Y_trending_hashtag = (Float64.(coalesce.(df_raw[!, "trending_hashtag"], 0)))
    df.Y_log_word_count = log1p.(Float64.(coalesce.(df_raw[!, "word_count"], 0)))
    df.Y_log_hashtag_count = log1p.(Float64.(coalesce.(df_raw[!, "hashtag_count"], 0)))
    df.Y_log_follower_ratio_retweeted_user_focal_user = log1p.(Float64.(coalesce.(df_raw[!, "follower_ratio_retweeted_user_focal_user"], 0)))
    df.Y_log_overlap_count_edges = log1p.(Float64.(coalesce.(df_raw[!, "overlap_count_edges"], 0)))

    
    # Create latent groups based on empirical patterns
    z_lookup = [0 0; 0 1; 1 0; 1 1]
    G = zeros(Int, total_obs)
    
    # Map (W,Z) combinations to groups
    for t in 1:total_obs
        wz_combo = [W[t], Z[t]]
        for g in 0:3
            if z_lookup[g+1, :] == wz_combo
                G[t] = g
                break
            end
        end
    end

    # Finalize dataframe with real data (using existing chain variables)
    df.W_t = W
    df.W_t_1 = W_t_1
    df.Z_t = Z
    # df.Y = Y
    df.Y=Y_logscaledratio
    # df.Y_ratio=Y_ratio
    # df.Y_logratio=Y_logratio
    # df.Y_logscaledratio=Y_logscaledratio
    
    println("Y when low vs high mention: ", mean(df[(Z.==1).&(W.==0),:Y]), "   ", mean(df[(Z.==0).&(W.==0),:Y]))
    
    df.true_stratum = G
    # Chain variables already set from data above
    
    df.g1 = ifelse.((W_t_1 .== 0) .& (Z .== 0), 0,
             ifelse.((W_t_1 .== 0) .& (Z .== 1), 2,
             ifelse.((W_t_1 .== 1) .& (Z .== 0), 0, 1)))

    df.g2 = ifelse.((W_t_1 .== 0) .& (Z .== 0), 1,
             ifelse.((W_t_1 .== 0) .& (Z .== 1), 3,
             ifelse.((W_t_1 .== 1) .& (Z .== 0), 2, 3)))
    
 
    
    # Get actual dimensions from data
    T_i = [sum(df.individual_id .== i) for i in 1:n_individuals]
    

    # ──────────────────────────────────────────────────────────────────────────
    # Keep *only* the columns the code needs to save memory
    # ──────────────────────────────────────────────────────────────────────────
    essential_syms = Symbol[
        :individual_id, :i_obs_number, :topic, :day,
        :W_t, :W_t_1, :Z_t, :Y, :g1, :g2
    ]
    # every column whose name begins with "X_"
    # x_syms = filter(col -> startswith(String(col), "X_"), names(df))
    x_syms = Symbol.( filter(col -> startswith(col, "X_"), names(df)) )
    y_syms = Symbol.( filter(col -> startswith(col, "Y_"), names(df)) )

    # in-place column selection (destroys the others and saves memory)
    select!(df, Cols(vcat(essential_syms, x_syms, y_syms)))
    # cols = Vector{Symbol}(vcat(essential_syms, x_syms))  # guarantee homogeneity
    # select!(df, cols)        # in-place, keeps only these columns

    
    println("Prepared $(nrow(df)) observations for $(n_individuals) individuals")
    println("Outcome range: $(minimum(Y)) to $(maximum(Y))")
    println("Treatment proportion (retweet): $(mean(W))")
    println("Mentions proportion: $(mean(Z))")

    # For real data, return only dataframe and basic info
    basic_info = Dict(
        "n_individuals" => n_individuals,
        "T_i" => T_i)
    return df, basic_info
end


function compute_asymmetric_transition_probs(X_t::Vector{Float64}, from_stratum::Int, 
                                           alpha_coefs::Array{Float64,3}, s_i_t_effect)
    """Compute transition probabilities using treatment-specific covariates"""
    # Get coefficients for this source stratum
    coefs = alpha_coefs[from_stratum+1, :, :]  # Julia is 1-indexed
    
    # Compute logits (reference category = last stratum)
    logits = coefs * X_t + s_i_t_effect
    
    # Add zero for reference category
    logits_full = vcat(logits, 0.0)
    
    # Softmax to get probabilities
    max_logit = maximum(logits_full)
    exp_logits = exp.(logits_full .- max_logit)
    return exp_logits ./ sum(exp_logits)
end

function demonstrate_model(parquet_path;dir_path, simulation_only::Bool=false)
    """Demonstrate the fully asymmetric model structure with real data"""    
    println("="^80)
    println("FULLY ASYMMETRIC MODEL DEMONSTRATION WITH REAL DATA")
    println("="^80)    
    # Load real data
    println("Loading and processing real Twitter data...")
    df, basic_info = sim_panel_sequence(parquet_path;dir_path=dir_path,seed=42)  # Changed initial_params to basic_info
    return df, basic_info  # Changed to basic_info
end

function summarize_variables(df::DataFrame, prefix::String, condition::Function)
    # Handle missings and filter
    mask = map(x -> !ismissing(x) && condition(x), df.W_t_1)
    df_filtered = df[mask, :]

    # Select relevant columns
    selected_cols = filter(col -> startswith(String(col), prefix), names(df_filtered))

    # Prepare summary table
    summary = DataFrame(Variable = String[], Mean = Float64[], Std = Float64[],
                        Min = Float64[],p2 = Float64[],p4 = Float64[],p6 = Float64[],p8 = Float64[], Max = Float64[], N = Int[])

    for col in selected_cols
        coldata = df_filtered[!, col]
        data = skipmissing(coldata)
        qs = quantile(data, (0.20,0.40, 0.60, 0.80))
        push!(summary, (
            Variable = String(col),
            Mean = mean(data),
            Std = std(data),
            Min = minimum(data),
            p2 = qs[1],
            p4 = qs[2],
            p6 = qs[3],
            p8 = qs[4],
            Max = maximum(data),
            N = count(!ismissing, coldata)
        ))  # ✅ push a NamedTuple, not a DataFrame
    end

    mask = map(x -> !ismissing(x) && condition(x), df.W_t)
    df_filtered = df[mask, :]
    
    for col in selected_cols
        coldata = df_filtered[!, col]
        data = skipmissing(coldata)
        qs = quantile(data, (0.20,0.40, 0.60, 0.80))
        push!(summary, (
            Variable = String(col),
            Mean = mean(data),
            Std = std(data),
            Min = minimum(data),
            p2 = qs[1],
            p4 = qs[2],
            p6 = qs[3],
            p8 = qs[4],
            Max = maximum(data),
            N = count(!ismissing, coldata)
        ))  # ✅ push a NamedTuple, not a DataFrame
    end

    return summary
end
#panel construction 
# Enhanced data structure with fully asymmetric parameters
# Read-only Float64 matrix backed by existing DataFrame columns.
# Each row access converts to the same Float64 scale as the original matrix.
struct SimulationColumnMatrix <: AbstractMatrix{Float64}
    cols::Vector{AbstractVector}
    n::Int
end
Base.size(A::SimulationColumnMatrix) = (A.n, length(A.cols))
Base.IndexStyle(::Type{SimulationColumnMatrix}) = IndexCartesian()
@inline function Base.getindex(A::SimulationColumnMatrix, i::Int, j::Int)
    @boundscheck checkbounds(A, i, j)
    @inbounds return Float64(A.cols[j][i])
end
simulation_matrix(df, cols) =
    SimulationColumnMatrix(AbstractVector[df[!, c] for c in cols], nrow(df))

struct FullyAsymmetricOptimizedPanelData
    individuals::Vector{Int}
    n_individuals::Int
    n_obs::Int
    n_topics::Int  
    n_day::Int    
    n_c_t::Int  # topic-day combinations
    n_i_t::Int  # user-day combinations
    day::Vector{Int64}
    
    # Flat arrays for better cache performance
    individual_indices::Vector{UnitRange{Int}}
    W_flat::Vector{Int}
    W_1_flat
    Z_flat::Vector{Int}
    Y_flat::Vector{Float64}
    lg1_flat::Vector{Int}
    lg2_flat::Vector{Int}
    Y_retweet_flat
   
    # FULLY ASYMMETRIC COVARIATE MATRICES
    X_outcome_flat::AbstractMatrix{Float64}
    X_transition_tweet_flat::AbstractMatrix{Float64}
    X_transition_retweet_flat::AbstractMatrix{Float64}
    X_treatment_tweet_flat::AbstractMatrix{Float64}
    X_treatment_retweet_flat::AbstractMatrix{Float64}
    
    # Precomputed indices
    transition_indices::Dict{Tuple{Int,Int}, Vector{Int}}
    treatment_indices::Dict{Tuple{Int,Int}, Vector{Int}}
    outcome_indices::Dict{Int, Vector{Int}}
    c_t_indices::Vector{Int}  # topic-day indices for each observation
    i_t_indices::Vector{Int}  # user-day indices for each observation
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
    normalization_cols

    # Fully asymmetric dimensions
    k_outcome::Int
    k_transition_tweet::Int
    k_transition_retweet::Int
    k_treatment_tweet::Int
    k_treatment_retweet::Int
    k_retweet_char
    n_G::Int

    # # simulation column indexing 
    # pre


end

#Specify variables - PK


# Read the saved estimation column names only on a coefficient/design mismatch.
# Do not use the saved (possibly normalized) matrices for counterfactuals.
function cf_saved_outcome_schema(path)
    saved = JLD2.load(path, "data")
    return (outcome=Symbol.(collect(saved.outcome_cols)),
            tweet=Symbol.(collect(saved.trans_tweet_cols)),
            retweet=Symbol.(collect(saved.trans_retweet_cols)),
            ychar=Symbol.(collect(saved.Y_retweet_flat_cols)))
end

function prepare_data(df::DataFrame;true_params=Dict(),
                      posterior_draws=nothing, estimation_dir=nothing)
    """Prepare panel data """
    
    # Sort for consistency
    sort!(df, [:individual_id, :i_obs_number])
    # O(n) range builder over the sorted ids
    function build_ranges_sorted(ids::AbstractVector{<:Integer})
        n = length(ids)
        ranges = Vector{UnitRange{Int}}()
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
    
    individual_indices = build_ranges_sorted(df.individual_id)
    n_individuals      = length(individual_indices)    
    individuals = [df.individual_id[first(r)] for r in individual_indices]
    n_obs = nrow(df)
    n_topics = length(unique(df.topic))
    n_day = length(unique(df.day))
    day = df.day

    println("Preparing panel for estimation...")
    
    # Extract flat arrays
    W_flat = df.W_t
    W_1_flat = df.W_t_1
    Z_flat = df.Z_t
    Y_flat = df.Y
    lg1_flat = df.g1
    lg2_flat = df.g2
    
    variable_sets = Dict()
    variable_sets[:creator_characteristics] = [
        :X_gender,  :X_is_verified, Symbol.(filter(col -> occursin("X_category_", String(col)), names(df)))..., #:X_has_gender,:X_log_age_account, 
        :X_log_lagged_daily_followers_count,
        :X_log_follower_to_following_ratio,:X_log_follower_impressions, #:X_log_in_degree, :X_log_eigenvector, :X_log_betweenness, 
        Symbol.(filter(col -> occursin("X_node_embedding", String(col)), names(df)))...,
    ]
    variable_sets[:creator_recent_posting] = [
        :X_log_posts_past_14d_excl_t, :X_log_avg_likes_TWEETs_past_14d_excl_t,#:X_log_content_variety_past_14d
        Symbol.(filter(col -> occursin("X_average_embedding_past_14d_", String(col)), names(df)))...,
    ]
    variable_sets[:Post_time] = [
        :X_is_weekend, :X_t_8_12am, :X_t_12_4pm, :X_t_4_8pm, :X_t_8_12pm, :X_log_time_since_last_post,
    ]
    variable_sets[:focal_tweet_characteristics] = [
        :X_sentiment_score, :X_is_quote,:X_log_quote_popularity,:X_quote_similarity, #:X_log_similarity_score,
        :X_hashtag_ratio, :X_emoji_ratio, :X_mention_ratio,:X_trend_intensity , Symbol.(filter(col -> occursin("X_embedding_", String(col)), names(df)))...,
        #:X_log_word_count, # :X_log_hashtag_count,:X_trending_hashtag, :X_log_mention_count, :X_log_emoji_count,# :X_log_ad_count
        :X_not_first_tweet_of_chain,:X_log_media_count,:X_log_url_count,
        # reply-timing control + its coverage indicator (outcome equation only)
        RATIO_SYM, (INCLUDE_HAS_RATIO_DUMMY ? [:X_has_ratio] : Symbol[])...,
    ]
    variable_sets[:retweet_chain_char] =  [
        :X_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain, #:X_log_length_CURRENT_x_retweet_popularity,#:X_dummy_length_CURRENT_x_retweet_popularity,
        :X_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain,# :X_log_length_CURRENT_x_retweet_followers,#:X_dummy_length_CURRENT_x_retweet_followers,
        :X_lag_average_similarity_score_past_14d_of_RETWEET_chain, #:X_log_length_CURRENT_x_retweet_similarity,:X_dummy_length_CURRENT_x_retweet_similarity_score_past_14d,
        :X_lag_average_trend_intensity_of_RETWEET_chain,
        :X_lag_average_bio_similarity_of_RETWEET_chain,
        :X_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain,
        :X_lag_log_average_word_count_of_RETWEET_chain,
        :X_lag_log_average_overlap_count_edges_of_RETWEET_chain,
    ]

    
    # -------------------------------------------------------------------
    # 1. OUTCOME MODEL  (untreated rows, g-specific slopes βg)
    # -------------------------------------------------------------------
    outcome_cols = [
        :X_intercept,
        #------------- Chain length --------------#        
        :X_log_length_CURRENT_chain, :X_log_length_PREVIOUS_chain, :X_log_length_CURRENT_chain_sq, :X_log_length_PREVIOUS_chain_sq,
        :X_log_length_CURRENT_x_length_PREV, :X_log_length_CURRENT_sq_x_length_PREV, :X_log_length_CURRENT_x_length_PREV_sq, :X_log_length_CURRENT_sq_x_length_PREV_sq, 
        # Symbol.(filter(col -> occursin("X_log_length_CURRENT_chain_hinge_", String(col)), names(df)))...,Symbol.(filter(col -> occursin("X_log_length_PREVIOUS_chain_hinge_", String(col)), names(df)))...,
        #--------- Chain characteristics ---------#       
        :X_log_average_like_count_CURRENT_chain, :X_log_average_like_count_PREVIOUS_chain, #:X_log_length_CURRENT_x_average_like_count_PREV,#:X_dummy_length_CURRENT_x_average_like_count_PREV,
        variable_sets[:retweet_chain_char]...,
        #----------------- Other -----------------#
        variable_sets[:creator_characteristics]...,
        variable_sets[:creator_recent_posting]...,
        variable_sets[:Post_time]...,
        variable_sets[:focal_tweet_characteristics]...,
    ]

    
    # -------------------------------------------------------------------
    # 2. TRANSITION MODEL – previous W == 0 (tweet)    αtweet
    # -------------------------------------------------------------------
    trans_tweet_cols = [
        :X_intercept,
        #------------- Chain length --------------#        
        :X_lag_log_length_CURRENT_chain, :X_lag_log_length_PREVIOUS_chain, :X_lag_log_length_CURRENT_chain_sq, :X_lag_log_length_PREVIOUS_chain_sq, #:X_log_length_CURRENT_x_length_PREV,#:X_dummy_length_CURRENT_chain,:X_dummy_length_CURRENT_x_length_PREV,
        :X_lag_log_length_CURRENT_x_length_PREV, :X_lag_log_length_CURRENT_sq_x_length_PREV, :X_lag_log_length_CURRENT_x_length_PREV_sq, :X_lag_log_length_CURRENT_sq_x_length_PREV_sq, 
        # Symbol.(filter(col -> occursin("X_lag_log_length_CURRENT_chain_hinge_", String(col)), names(df)))...,Symbol.(filter(col -> occursin("X_lag_log_length_PREVIOUS_chain_hinge_", String(col)), names(df)))...,
        #--------- Chain characteristics ---------#       
        :X_lag_log_average_like_count_CURRENT_chain, :X_lag_log_average_like_count_PREVIOUS_chain, #:X_lag_log_length_CURRENT_x_average_like_count_PREV,#:X_dummy_length_CURRENT_x_average_like_count_PREV,
        variable_sets[:retweet_chain_char]...,
        #----------------- Other -----------------#
        variable_sets[:creator_characteristics]...,
        variable_sets[:creator_recent_posting]...,
        variable_sets[:Post_time]...,
    ]
    
    
    # -------------------------------------------------------------------
    # 3. TRANSITION MODEL – previous W == 1 (retweet)  αretweet
    # -------------------------------------------------------------------
    trans_retweet_cols = [
        :X_intercept,
        #------------- Chain length --------------#        
        :X_lag_log_length_CURRENT_chain, :X_lag_log_length_PREVIOUS_chain, :X_lag_log_length_CURRENT_chain_sq, :X_lag_log_length_PREVIOUS_chain_sq, #:X_log_length_CURRENT_x_length_PREV,#:X_dummy_length_CURRENT_chain,:X_dummy_length_CURRENT_x_length_PREV,
        :X_lag_log_length_CURRENT_x_length_PREV, :X_lag_log_length_CURRENT_sq_x_length_PREV, :X_lag_log_length_CURRENT_x_length_PREV_sq, :X_lag_log_length_CURRENT_sq_x_length_PREV_sq, 
        # Symbol.(filter(col -> occursin("X_lag_log_length_CURRENT_chain_hinge_", String(col)), names(df)))...,Symbol.(filter(col -> occursin("X_lag_log_length_PREVIOUS_chain_hinge_", String(col)), names(df)))...,
        #--------- Chain characteristics ---------#       
        :X_lag_log_average_like_count_CURRENT_chain, :X_lag_log_average_like_count_PREVIOUS_chain, #:X_lag_log_length_CURRENT_x_average_like_count_PREV,#:X_dummy_length_CURRENT_x_average_like_count_PREV,
        variable_sets[:retweet_chain_char]...,
        #----------------- Other -----------------#
        variable_sets[:creator_characteristics]...,
        variable_sets[:creator_recent_posting]...,
        variable_sets[:Post_time]...,
    ]
    
    # -------------------------------------------------------------------
    # 4.  TREATMENT-assignment models (γtweet / γretweet)
    # -------------------------------------------------------------------
    treat_tweet_cols = [
        :X_intercept,
        #------------- Chain length --------------#        
        :X_lag_log_length_CURRENT_chain, :X_lag_log_length_PREVIOUS_chain, :X_lag_log_length_CURRENT_chain_sq, :X_lag_log_length_PREVIOUS_chain_sq, #:X_log_length_CURRENT_x_length_PREV,#:X_dummy_length_CURRENT_chain,:X_dummy_length_CURRENT_x_length_PREV,
        :X_lag_log_length_CURRENT_x_length_PREV, :X_lag_log_length_CURRENT_sq_x_length_PREV, :X_lag_log_length_CURRENT_x_length_PREV_sq, :X_lag_log_length_CURRENT_sq_x_length_PREV_sq, 
        # Symbol.(filter(col -> occursin("X_lag_log_length_CURRENT_chain_hinge_", String(col)), names(df)))...,Symbol.(filter(col -> occursin("X_lag_log_length_PREVIOUS_chain_hinge_", String(col)), names(df)))...,
        #--------- Chain characteristics ---------#       
        :X_lag_log_average_like_count_CURRENT_chain, :X_lag_log_average_like_count_PREVIOUS_chain, #:X_lag_log_length_CURRENT_x_average_like_count_PREV,#:X_dummy_length_CURRENT_x_average_like_count_PREV,
        variable_sets[:retweet_chain_char]...,
        #----------------- Other -----------------#
        variable_sets[:creator_characteristics]...,
        variable_sets[:creator_recent_posting]...,
        variable_sets[:Post_time]...,
    ]

    treat_retweet_cols = [
        :X_intercept,
        #------------- Chain length --------------#        
        :X_lag_log_length_CURRENT_chain, :X_lag_log_length_PREVIOUS_chain, :X_lag_log_length_CURRENT_chain_sq, :X_lag_log_length_PREVIOUS_chain_sq, #:X_log_length_CURRENT_x_length_PREV,#:X_dummy_length_CURRENT_chain,:X_dummy_length_CURRENT_x_length_PREV,
        :X_lag_log_length_CURRENT_x_length_PREV, :X_lag_log_length_CURRENT_sq_x_length_PREV, :X_lag_log_length_CURRENT_x_length_PREV_sq, :X_lag_log_length_CURRENT_sq_x_length_PREV_sq, 
        # Symbol.(filter(col -> occursin("X_lag_log_length_CURRENT_chain_hinge_", String(col)), names(df)))...,Symbol.(filter(col -> occursin("X_lag_log_length_PREVIOUS_chain_hinge_", String(col)), names(df)))...,
        #--------- Chain characteristics ---------#       
        :X_lag_log_average_like_count_CURRENT_chain, :X_lag_log_average_like_count_PREVIOUS_chain, #:X_lag_log_length_CURRENT_x_average_like_count_PREV,#:X_dummy_length_CURRENT_x_average_like_count_PREV,
        variable_sets[:retweet_chain_char]...,
        #----------------- Other -----------------#
        variable_sets[:creator_characteristics]...,
        variable_sets[:creator_recent_posting]...,
        variable_sets[:Post_time]...,
    ]

    Y_retweet_flat_cols = [
        :Y_log_likes, 
        :Y_similarity_score_past_14d, 
        :Y_log_retweeted_username_follower_count, 
        :Y_log_retweet_popularity,
        :Y_bio_similarity,
        :Y_trend_intensity,
        :Y_log_word_count,
        :Y_log_hashtag_count,
        :Y_log_follower_ratio_retweeted_user_focal_user,
        :Y_log_overlap_count_edges
    ]


    # Match the outcome design to the checkpoint BEFORE building matrices
    # and before undoing coefficient normalization. Never trim beta by position.
    if posterior_draws !== nothing
        k_beta = size(posterior_draws[:beta], 3)
        if length(outcome_cols) != k_beta
            estimation_dir === nothing && error("Provide estimation_dir to resolve the beta/design mismatch.")
            schema_path = joinpath(estimation_dir, "processed_data.jld2")
            isfile(schema_path) || error(
                "Outcome design has $(length(outcome_cols)) columns but beta has $k_beta. " *
                "Cannot verify the fitted column order: missing $schema_path. " *
                "Use the matching estimation checkpoint/panel; do not truncate beta.")
            schema = cf_saved_outcome_schema(schema_path)
            GC.gc()
            length(schema.outcome) == k_beta || error(
                "Saved processed_data outcome schema does not match beta width $k_beta. " *
                "Check that the posterior chunks and processed_data belong to the same fit.")
            schema.tweet == trans_tweet_cols &&
                schema.retweet == trans_retweet_cols &&
                schema.ychar == Y_retweet_flat_cols || error(
                "Saved transition/retweet-characteristic column order differs from this script. " *
                "Check the estimation checkpoint and input panel.")
            # Only allow the expected discrepancy: the two optional reply-timing
            # controls (or one of them). Do not silently change other regressors.
            optional = Set([RATIO_SYM, :X_has_ratio])
            filter(c -> !(c in optional), outcome_cols) ==
                filter(c -> !(c in optional), schema.outcome) || error(
                "Outcome schema differs beyond the reply-timing controls. " *
                "Check that this panel and checkpoint use the same model specification.")
            missing_cols = setdiff(schema.outcome, Symbol.(names(df)))
            isempty(missing_cols) || error("Fitted outcome columns missing in panel: $missing_cols")
            println("Outcome schema aligned to fitted beta: ",
                    length(outcome_cols), " -> ", k_beta, " columns. ",
                    "Removed: ", setdiff(outcome_cols, schema.outcome),
                    "; added: ", setdiff(schema.outcome, outcome_cols))
            outcome_cols = schema.outcome
        end
    end

    # -------------------------------------------------------------------
    # Design matrices  (intercept column is added on the fly)
    # -------------------------------------------------------------------
    X_outcome_flat            = Matrix(select(df, outcome_cols))
    X_transition_tweet_flat   = Matrix(select(df, trans_tweet_cols))
    X_transition_retweet_flat = Matrix(select(df, trans_retweet_cols))
    X_treatment_tweet_flat    = Matrix(select(df, treat_tweet_cols))
    X_treatment_retweet_flat  = Matrix(select(df, treat_retweet_cols))

    Y_retweet_flat            = Matrix(select(df, Y_retweet_flat_cols))

    
    # Update dimensions
    k_outcome = size(X_outcome_flat, 2)
    k_transition_tweet = size(X_transition_tweet_flat, 2)
    k_transition_retweet = size(X_transition_retweet_flat, 2)
    k_treatment_tweet = size(X_treatment_tweet_flat, 2)
    k_treatment_retweet = size(X_treatment_retweet_flat, 2)
    k_retweet_char = size(Y_retweet_flat, 2)

    # Build individual index ranges
    individual_indices = Vector{UnitRange{Int}}(undef, n_individuals)
    current_start = 1
    for (i, individual_id) in enumerate(individuals)
        count = sum(df.individual_id .== individual_id)
        individual_indices[i] = current_start:(current_start + count - 1)
        current_start += count
    end
    
    # === Initialize dictionaries and counters ===
    all_outcome_idx = 

    c_t_dict = Dict{Tuple{Int, Int}, Int}()
    i_t_dict = Dict{Tuple{Int, Int}, Int}()
    
    c_t_indices = Vector{Int}(undef, n_obs)
    i_t_indices = Vector{Int}(undef, n_obs)
    
    tweet_obs_by_it = Vector{Vector{Int}}()
    retweet_obs_by_it = Vector{Vector{Int}}()
    ct_obs_indices = Vector{Vector{Int}}()
    it_obs_indices = Vector{Vector{Int}}()
    
    n_c_t = 0
    n_i_t = 0
    
    @inbounds for t in 1:n_obs
        c_t_key = (df.topic[t], df.day[t])
        i_t_key = (df.individual_id[t], df.day[t])
    
        # Assign c_t index
        if !haskey(c_t_dict, c_t_key)
            n_c_t += 1
            c_t_dict[c_t_key] = n_c_t
            push!(ct_obs_indices, Int[])
        end
        c_t = c_t_dict[c_t_key]
        c_t_indices[t] = c_t
    
        # Assign i_t index
        if !haskey(i_t_dict, i_t_key)
            n_i_t += 1
            i_t_dict[i_t_key] = n_i_t
            push!(it_obs_indices, Int[])
            push!(tweet_obs_by_it, Int[])
            push!(retweet_obs_by_it, Int[])
        end
        i_t = i_t_dict[i_t_key]
        i_t_indices[t] = i_t
    
        # For W == 0 observations, store topic-day and user-day outcome indices
        if W_flat[t] == 0
            push!(ct_obs_indices[c_t], t)
            push!(it_obs_indices[i_t], t)
        end
    
        # For tweet/retweet transition indexing (look back one step)
        if t > 1
            if df.W_t[t - 1] == 0
                push!(tweet_obs_by_it[i_t], t)
            elseif df.W_t[t - 1] == 1
                push!(retweet_obs_by_it[i_t], t)
            end
        end
    end

        
    #normalizing variables
    normalization_cols =     Dict{Symbol, Any}()
    
    generic_vars = [:X_log_lagged_daily_followers_count,  :X_log_follower_to_following_ratio, #:X_log_in_degree, :X_log_eigenvector, :X_log_betweenness, 
         :X_log_posts_past_14d_excl_t, :X_log_avg_likes_TWEETs_past_14d_excl_t,:X_log_content_variety_past_14d, :X_log_follower_impressions,
         :X_log_time_since_last_post
    ]
    
    # ------------------------------------------------------------------
    # 1.  β  (outcome model)
    # ------------------------------------------------------------------
    normalize_outcome_Xcols = [
            #------------- Chain length --------------#        
            :X_log_length_CURRENT_chain, :X_log_length_PREVIOUS_chain,:X_log_length_CURRENT_chain_sq, :X_log_length_PREVIOUS_chain_sq, :X_log_length_CURRENT_x_length_PREV,#:X_dummy_length_CURRENT_chain,:X_dummy_length_CURRENT_x_length_PREV,
            :X_log_length_CURRENT_x_length_PREV, :X_log_length_CURRENT_sq_x_length_PREV, :X_log_length_CURRENT_x_length_PREV_sq, :X_log_length_CURRENT_sq_x_length_PREV_sq, 
            Symbol.(filter(col -> occursin("X_log_length_CURRENT_chain_hinge_", String(col)), names(df)))...,Symbol.(filter(col -> occursin("X_log_length_PREVIOUS_chain_hinge_", String(col)), names(df)))...,
            #--------- Chain characteristics ---------#       
            :X_log_average_like_count_CURRENT_chain, :X_log_average_like_count_PREVIOUS_chain, :X_log_length_CURRENT_x_average_like_count_PREV,#:X_dummy_length_CURRENT_x_average_like_count_PREV,

            variable_sets[:retweet_chain_char]...,
        
            generic_vars...,
        
            :X_log_quote_popularity,:X_quote_similarity, #:X_log_similarity_score, #:X_sentiment_score, 
            #:X_log_word_count, 
            :X_log_hashtag_count, :X_log_mention_count, :X_log_emoji_count, :X_log_ad_count,
            :X_log_media_count,:X_log_url_count,
    ]

 


    # append!(normalize_outcome_Xcols,
    #         [Symbol("X_embedding_$(i)")                for i in 0:49])
    # append!(normalize_outcome_Xcols,
    #         [Symbol("X_average_embedding_past_14d_$(i)") for i in 0:49])
    
    normalization_cols[:beta_cols] = normalize_outcome_Xcols
    
    
    # ------------------------------------------------------------------
    # 2.  γ_tweet   (treatment initiation – previous W = 0)
    # ------------------------------------------------------------------
    normalization_cols[:gamma_tweet_cols] = [
            #------------- Chain length --------------#        
            :X_lag_log_length_CURRENT_chain, :X_lag_log_length_PREVIOUS_chain, :X_lag_log_length_CURRENT_chain_sq, :X_lag_log_length_PREVIOUS_chain_sq, :X_lag_log_length_CURRENT_x_length_PREV,#:X_dummy_length_CURRENT_chain,:X_dummy_length_CURRENT_x_length_PREV,
            :X_lag_log_length_CURRENT_x_length_PREV, :X_lag_log_length_CURRENT_sq_x_length_PREV, :X_lag_log_length_CURRENT_x_length_PREV_sq, :X_lag_log_length_CURRENT_sq_x_length_PREV_sq, 
            Symbol.(filter(col -> occursin("X_lag_log_length_CURRENT_chain_hinge_", String(col)), names(df)))...,Symbol.(filter(col -> occursin("X_lag_log_length_PREVIOUS_chain_hinge_", String(col)), names(df)))...,
            #--------- Chain characteristics ---------#       
            :X_lag_log_average_like_count_CURRENT_chain, :X_lag_log_average_like_count_PREVIOUS_chain, :X_lag_log_length_CURRENT_x_average_like_count_PREV,:X_dummy_length_CURRENT_x_average_like_count_PREV,

            variable_sets[:retweet_chain_char]...,
    
            generic_vars...,
    ]
    
    
    # ------------------------------------------------------------------
    # 3.  γ_retweet  (treatment continuation – previous W = 1)
    # ------------------------------------------------------------------
    normalization_cols[:gamma_retweet_cols] = [
            #------------- Chain length --------------#        
            :X_lag_log_length_CURRENT_chain, :X_lag_log_length_PREVIOUS_chain, :X_lag_log_length_CURRENT_chain_sq, :X_lag_log_length_PREVIOUS_chain_sq, :X_lag_log_length_CURRENT_x_length_PREV,#:X_dummy_length_CURRENT_chain,:X_dummy_length_CURRENT_x_length_PREV,
            :X_lag_log_length_CURRENT_x_length_PREV, :X_lag_log_length_CURRENT_sq_x_length_PREV, :X_lag_log_length_CURRENT_x_length_PREV_sq, :X_lag_log_length_CURRENT_sq_x_length_PREV_sq, 
            Symbol.(filter(col -> occursin("X_lag_log_length_CURRENT_chain_hinge_", String(col)), names(df)))...,Symbol.(filter(col -> occursin("X_lag_log_length_PREVIOUS_chain_hinge_", String(col)), names(df)))...,
            #--------- Chain characteristics ---------#       
            :X_lag_log_average_like_count_CURRENT_chain, :X_lag_log_average_like_count_PREVIOUS_chain, :X_lag_log_length_CURRENT_x_average_like_count_PREV,:X_dummy_length_CURRENT_x_average_like_count_PREV,

            variable_sets[:retweet_chain_char]...,
            generic_vars...,
    
    ]
    
    
    # ------------------------------------------------------------------
    # 4.  α  (state-transition regressors)
    # ------------------------------------------------------------------
    normalization_cols[:alpha_tweet_cols] = [
            #------------- Chain length --------------#        
            :X_lag_log_length_CURRENT_chain, :X_lag_log_length_PREVIOUS_chain, :X_lag_log_length_CURRENT_chain_sq, :X_lag_log_length_PREVIOUS_chain_sq, :X_lag_log_length_CURRENT_x_length_PREV,#:X_dummy_length_CURRENT_chain,:X_dummy_length_CURRENT_x_length_PREV,
            :X_lag_log_length_CURRENT_x_length_PREV, :X_lag_log_length_CURRENT_sq_x_length_PREV, :X_lag_log_length_CURRENT_x_length_PREV_sq, :X_lag_log_length_CURRENT_sq_x_length_PREV_sq, 
            Symbol.(filter(col -> occursin("X_lag_log_length_CURRENT_chain_hinge_", String(col)), names(df)))...,Symbol.(filter(col -> occursin("X_lag_log_length_PREVIOUS_chain_hinge_", String(col)), names(df)))...,
            #--------- Chain characteristics ---------#       
            :X_lag_log_average_like_count_CURRENT_chain, :X_lag_log_average_like_count_PREVIOUS_chain, :X_lag_log_length_CURRENT_x_average_like_count_PREV,:X_dummy_length_CURRENT_x_average_like_count_PREV,

            variable_sets[:retweet_chain_char]...,
    
            generic_vars...,
    
    ]
    
    normalization_cols[:alpha_retweet_cols] = [
            #------------- Chain length --------------#        
            :X_lag_log_length_CURRENT_chain, :X_lag_log_length_PREVIOUS_chain, :X_lag_log_length_CURRENT_chain_sq, :X_lag_log_length_PREVIOUS_chain_sq, :X_lag_log_length_CURRENT_x_length_PREV,#:X_dummy_length_CURRENT_chain,:X_dummy_length_CURRENT_x_length_PREV,
            :X_lag_log_length_CURRENT_x_length_PREV, :X_lag_log_length_CURRENT_sq_x_length_PREV, :X_lag_log_length_CURRENT_x_length_PREV_sq, :X_lag_log_length_CURRENT_sq_x_length_PREV_sq, 
            Symbol.(filter(col -> occursin("X_lag_log_length_CURRENT_chain_hinge_", String(col)), names(df)))...,Symbol.(filter(col -> occursin("X_lag_log_length_PREVIOUS_chain_hinge_", String(col)), names(df)))...,
            #--------- Chain characteristics ---------#       
            :X_lag_log_average_like_count_CURRENT_chain, :X_lag_log_average_like_count_PREVIOUS_chain, :X_lag_log_length_CURRENT_x_average_like_count_PREV,:X_dummy_length_CURRENT_x_average_like_count_PREV,

            variable_sets[:retweet_chain_char]...,
    
            generic_vars...,
    
    ]
    

    
    # Initialize stratum-based indices
    
    transition_indices = Dict{Tuple{Int,Int}, Vector{Int}}()
    treatment_indices = Dict{Tuple{Int,Int}, Vector{Int}}()
    outcome_indices = Dict{Int, Vector{Int}}()

    for treatment in 0:1, stratum in 0:3
        transition_indices[(treatment, stratum)] = Int[]
        treatment_indices[(stratum, 1)] = Int[]
    end
    for stratum in 0:3
        outcome_indices[stratum] = Int[]
    end

    n_G = 4
    
    return FullyAsymmetricOptimizedPanelData(
        individuals, n_individuals, n_obs, n_topics, n_day, n_c_t, n_i_t, day,
        individual_indices, W_flat,W_1_flat, Z_flat, Y_flat, lg1_flat, lg2_flat,Y_retweet_flat,
        X_outcome_flat, X_transition_tweet_flat, X_transition_retweet_flat,
        X_treatment_tweet_flat, X_treatment_retweet_flat,
        transition_indices, treatment_indices, outcome_indices, 
        c_t_indices, i_t_indices,
        tweet_obs_by_it, retweet_obs_by_it, ct_obs_indices, it_obs_indices,
        outcome_cols, trans_tweet_cols, trans_retweet_cols, treat_tweet_cols, treat_retweet_cols,Y_retweet_flat_cols,variable_sets,normalization_cols,
        k_outcome, k_transition_tweet, k_transition_retweet,
        k_treatment_tweet, k_treatment_retweet,k_retweet_char, n_G, 
        # pre
     )
end





function ychar_expectation(mu_R, pre, k_R::Int, p::SVector{4,Float64};
                           override::NamedTuple=NamedTuple())
    # symbol->index map once
    idxmap = Dict{Symbol,Int}(
        :Y_log_likes => pre.Y_log_likes,
        :Y_log_retweet_popularity => pre.Y_log_retweet_popularity,
        :Y_log_retweeted_username_follower_count => pre.Y_log_retweeted_username_follower_count,
        :Y_similarity_score_past_14d => pre.Y_similarity_score_past_14d,
        :Y_bio_similarity => pre.Y_bio_similarity,
        :Y_log_follower_ratio_retweeted_user_focal_user => pre.Y_log_follower_ratio_retweeted_user_focal_user,
        :Y_trend_intensity => pre.Y_trend_intensity,
        :Y_log_word_count => pre.Y_log_word_count,
        :Y_log_overlap_count_edges => pre.Y_log_overlap_count_edges,
    )
    # build index->value override dict
    ov_by_idx = Dict{Int,Float64}()
    for (sym, val) in pairs(override)
        @assert haskey(idxmap, sym) "Unknown override symbol: $(sym)"
        ov_by_idx[idxmap[sym]] = Float64(val)
    end

    # raw (no expm1) dims
    rawJ = (pre.Y_similarity_score_past_14d,
            pre.Y_bio_similarity,
            pre.Y_trend_intensity)

    ychar = Vector{Float64}(undef, k_R)
    @inbounds for j in 1:k_R
        if haskey(ov_by_idx, j)
            ychar[j] = ov_by_idx[j]                # hard-set from override
            continue
        end
        if !(j in rawJ)
            e1 = max(expm1(mu_R[1,j]), 0.0)
            e2 = max(expm1(mu_R[2,j]), 0.0)
            e3 = max(expm1(mu_R[3,j]), 0.0)
            e4 = max(expm1(mu_R[4,j]), 0.0)
            ychar[j] = p[1]*e1 + p[2]*e2 + p[3]*e3 + p[4]*e4
        else
            e1 = mu_R[1,j]; e2 = mu_R[2,j]; e3 = mu_R[3,j]; e4 = mu_R[4,j]
            ychar[j] = p[1]*e1 + p[2]*e2 + p[3]*e3 + p[4]*e4
        end
    end
    return ychar
end

# simulation variable construction
"""
Create fast integer lookups for sequence dependent columns + average-masks.
Call once in `prepare_data` and stash in a NamedTuple you pass around,
or add the fields to your data struct if you prefer.
"""
mutable struct CharAvgState{T}
    sum_run_R :: Vector{T}   # running sum within current retweet chain
    len_run_R :: Int         # current retweet-chain length
    avg_prev_R:: Vector{T}   # average of the last completed retweet chain
end

struct SimCache{T}
    eligible::Vector{Int}
    eligible_ranges::Vector{UnitRange{Int}}
    max_starts::Vector{Int}
    tweet_idx::Vector{Int}
    μ_outcome::Matrix{T}
    μ_tt::Matrix{T}
    μ_tr::Matrix{T}
end

function build_sim_cache(
    df,
    data::FullyAsymmetricOptimizedPanelData,
    sequence::AbstractVector{<:Integer};
    pre,                                    # (you don't use it here; can drop)
    T::Type{<:AbstractFloat}=Float64, compute_means::Bool=true
)
    inds = data.individual_indices
    nind = length(inds)
    Tlen = length(sequence)

    eligible = Int[]; max_starts = Int[]; eligible_ranges = UnitRange{Int}[]
    @inbounds for i in 1:nind
        r = inds[i]
        ms = length(r) - Tlen + 1 - 1
        if ms > 0
            push!(eligible, i); push!(max_starts, ms); push!(eligible_ranges, r[2:end])
        end
    end
    tweet_idx = findall(==(0), sequence)
    if !compute_means
        # Active prefix root uses observed rows, not these cached means.
        return SimCache{T}(eligible, eligible_ranges, max_starts, tweet_idx,
                           zeros(T,0,0), zeros(T,0,0), zeros(T,0,0))
    end

    μ_outcome = Matrix{T}(undef, nind, data.k_outcome)
    μ_tt      = Matrix{T}(undef, nind, data.k_transition_tweet)
    μ_tr      = Matrix{T}(undef, nind, data.k_transition_retweet)

    @inbounds for i in 1:nind
        r  = inds[i]
        W  = @view data.W_flat[r]
        W_t_1 = df.W_t_1[r]
        Xo = @view data.X_outcome_flat[r, :]
        Xt = @view data.X_transition_tweet_flat[r, :]
        Xr = @view data.X_transition_retweet_flat[r, :]
        # ctrl_ix = findall(==(0), W)

        # μo = vec(mean(!isempty(ctrl_ix) ? @view(Xo[ctrl_ix, :]) : Xo, dims=1))
        # μt = vec(mean(!isempty(ctrl_ix) ? @view(Xt[ctrl_ix, :]) : Xt, dims=1))
        # μr = vec(mean(!isempty(ctrl_ix) ? @view(Xr[ctrl_ix, :]) : Xr, dims=1))

        outcome_ix = findall(==(0), W)
        ctrl_ix = findall(==(0), W_t_1)
        treat_ix = findall(==(1), W_t_1)

        μo = vec(mean(!isempty(outcome_ix) ? @view(Xo[outcome_ix, :]) : Xo, dims=1))
        μt = vec(mean(!isempty(ctrl_ix) ? @view(Xt[ctrl_ix, :]) : Xt, dims=1))
        μr = vec(mean(!isempty(treat_ix) ? @view(Xr[treat_ix, :]) : Xr, dims=1))

        # ensure element type matches T (especially if T ≠ Float64)
        @views μ_outcome[i, :] .= T.(μo)
        @views μ_tt[i,      :] .= T.(μt)
        @views μ_tr[i,      :] .= T.(μr)
    end

    return SimCache{T}(eligible, eligible_ranges, max_starts, tweet_idx, μ_outcome, μ_tt, μ_tr)
end


function build_index_cache(outcome_cols,
                           trans_tweet_cols,
                           trans_retweet_cols,
                           Y_retweet_flat_cols)
    ##################################################
    # sequence dependent covariates
    # map each column Symbol -> integer index

    # ----------------- helpers -----------------
    idxmap(cols) = Dict(c => i for (i,c) in enumerate(cols))
    # Safe index lookup
    function safe_idx(map::Dict{Symbol,Int}, key::Symbol)
        return haskey(map, key) ? map[key] : nothing
    end
    
    out_map  = idxmap(outcome_cols)
    tw_map   = idxmap(trans_tweet_cols)
    rt_map   = idxmap(trans_retweet_cols)
    ychar_index_map         = idxmap(Y_retweet_flat_cols)
    
    # ----------------- OUTCOME -----------------

    
    X_log_length_CURRENT_chain          = safe_idx(out_map, :X_log_length_CURRENT_chain)
    X_log_length_PREVIOUS_chain          = safe_idx(out_map, :X_log_length_PREVIOUS_chain)
    X_log_length_CURRENT_chain_sq          = safe_idx(out_map, :X_log_length_CURRENT_chain_sq)
    X_log_length_PREVIOUS_chain_sq          = safe_idx(out_map, :X_log_length_PREVIOUS_chain_sq)

    X_log_length_CURRENT_x_length_PREV        = safe_idx(out_map, :X_log_length_CURRENT_x_length_PREV)
    X_log_length_CURRENT_sq_x_length_PREV        = safe_idx(out_map, :X_log_length_CURRENT_sq_x_length_PREV)
    X_log_length_CURRENT_x_length_PREV_sq    = safe_idx(out_map, :X_log_length_CURRENT_x_length_PREV_sq)
    X_log_length_CURRENT_sq_x_length_PREV_sq    = safe_idx(out_map, :X_log_length_CURRENT_sq_x_length_PREV_sq)

    X_not_first_tweet_of_chain = safe_idx(out_map,:X_not_first_tweet_of_chain)

    # --------------- TRANSITION - tweet (W=0) ---------------

    TT_X_lag_log_length_CURRENT_chain          = safe_idx(tw_map, :X_lag_log_length_CURRENT_chain)
    TT_X_lag_log_length_PREVIOUS_chain          = safe_idx(tw_map, :X_lag_log_length_PREVIOUS_chain)
    TT_X_lag_log_length_CURRENT_chain_sq          = safe_idx(tw_map, :X_lag_log_length_CURRENT_chain_sq)
    TT_X_lag_log_length_PREVIOUS_chain_sq          = safe_idx(tw_map, :X_lag_log_length_PREVIOUS_chain_sq)
    TT_X_lag_log_length_CURRENT_x_length_PREV        = safe_idx(tw_map, :X_lag_log_length_CURRENT_x_length_PREV)

    TT_X_lag_log_length_CURRENT_x_length_PREV        = safe_idx(tw_map, :X_lag_log_length_CURRENT_x_length_PREV)
    TT_X_lag_log_length_CURRENT_sq_x_length_PREV        = safe_idx(tw_map, :X_lag_log_length_CURRENT_sq_x_length_PREV)
    TT_X_lag_log_length_CURRENT_x_length_PREV_sq    = safe_idx(tw_map, :X_lag_log_length_CURRENT_x_length_PREV_sq)
    TT_X_lag_log_length_CURRENT_sq_x_length_PREV_sq    = safe_idx(tw_map, :X_lag_log_length_CURRENT_sq_x_length_PREV_sq)

    # TT_X_not_first_tweet_of_chain = safe_idx(tw_map,:X_not_first_tweet_of_chain)

    # --------------- TRANSITION - retweet (W=1) --------------

    RT_X_lag_log_length_CURRENT_chain          = safe_idx(rt_map, :X_lag_log_length_CURRENT_chain)
    RT_X_lag_log_length_PREVIOUS_chain          = safe_idx(rt_map, :X_lag_log_length_PREVIOUS_chain)
    RT_X_lag_log_length_CURRENT_chain_sq          = safe_idx(rt_map, :X_lag_log_length_CURRENT_chain_sq)
    RT_X_lag_log_length_PREVIOUS_chain_sq          = safe_idx(rt_map, :X_lag_log_length_PREVIOUS_chain_sq)
    
    RT_X_lag_log_length_CURRENT_x_length_PREV        = safe_idx(rt_map, :X_lag_log_length_CURRENT_x_length_PREV)
    RT_X_lag_log_length_CURRENT_sq_x_length_PREV        = safe_idx(rt_map, :X_lag_log_length_CURRENT_sq_x_length_PREV)
    RT_X_lag_log_length_CURRENT_x_length_PREV_sq    = safe_idx(rt_map, :X_lag_log_length_CURRENT_x_length_PREV_sq)
    RT_X_lag_log_length_CURRENT_sq_x_length_PREV_sq    = safe_idx(rt_map, :X_lag_log_length_CURRENT_sq_x_length_PREV_sq)

    # RT_X_not_first_tweet_of_chain = safe_idx(rt_map,:X_not_first_tweet_of_chain)

    # --------------- hinge vars --------------
    knots_hinge = [1, 2, 3, 4, 8, 16]
    
    X_outcome_length_CURRENT_section  = [safe_idx(out_map,  Symbol("X_log_length_CURRENT_chain_section_",  c)) for c in 1:length(knots_hinge)]
    X_outcome_length_PREVIOUS_section = [safe_idx(out_map,  Symbol("X_log_length_PREVIOUS_chain_section_", c)) for c in 1:length(knots_hinge)]
    
    X_outcome_length_inter_curr_prev = [
        safe_idx(out_map, Symbol("X_log_length_inter_curr_", i, "_prev_", j))
        for i in 1:length(knots_hinge), j in 1:length(knots_hinge)
    ]
    X_outcome_log_length_inter_curr_prev_0  = [safe_idx(out_map, Symbol("X_log_length_inter_curr_", c, "_prev_0")) for c in 1:length(knots_hinge)]
    X_outcome_log_length_inter_curr_0_prev  = [safe_idx(out_map, Symbol("X_log_length_inter_curr_0", "_prev_", c)) for c in 1:length(knots_hinge)]
    
    TT_X_lag_length_CURRENT_section  = [safe_idx(tw_map, Symbol("X_lag_log_length_CURRENT_chain_section_",  c)) for c in 1:length(knots_hinge)]
    TT_X_lag_length_PREVIOUS_section = [safe_idx(tw_map, Symbol("X_lag_log_length_PREVIOUS_chain_section_", c)) for c in 1:length(knots_hinge)]
    
    TT_X_lag_log_length_inter_curr_prev = [
        safe_idx(tw_map, Symbol("X_lag_log_length_inter_curr_", i, "_prev_", j))
        for i in 1:length(knots_hinge), j in 1:length(knots_hinge)
    ]
    TT_X_lag_log_length_inter_curr_prev_0  = [safe_idx(tw_map, Symbol("X_lag_log_length_inter_curr_", c, "_prev_0")) for c in 1:length(knots_hinge)]
    TT_X_lag_log_length_inter_curr_0_prev  = [safe_idx(tw_map, Symbol("X_lag_log_length_inter_curr_0", "_prev_", c)) for c in 1:length(knots_hinge)]
    
    RT_X_lag_length_CURRENT_section  = [safe_idx(rt_map, Symbol("X_lag_log_length_CURRENT_chain_section_",  c)) for c in 1:length(knots_hinge)]
    RT_X_lag_length_PREVIOUS_section = [safe_idx(rt_map, Symbol("X_lag_log_length_PREVIOUS_chain_section_", c)) for c in 1:length(knots_hinge)]
    
    RT_X_lag_log_length_inter_curr_prev = [
        safe_idx(rt_map, Symbol("X_lag_log_length_inter_curr_", i, "_prev_", j))
        for i in 1:length(knots_hinge), j in 1:length(knots_hinge)
    ]

    RT_X_lag_log_length_inter_curr_prev_0  = [safe_idx(rt_map, Symbol("X_lag_log_length_inter_curr_", c, "_prev_0")) for c in 1:length(knots_hinge)]
    RT_X_lag_log_length_inter_curr_0_prev  = [safe_idx(rt_map, Symbol("X_lag_log_length_inter_curr_0", "_prev_", c)) for c in 1:length(knots_hinge)]

    

    # --------------- likes --------------
    X_log_average_like_count_CURRENT_chain = safe_idx(out_map, :X_log_average_like_count_CURRENT_chain)
    X_log_average_like_count_PREVIOUS_chain = safe_idx(out_map, :X_log_average_like_count_PREVIOUS_chain)
    X_log_length_CURRENT_x_average_like_count_PREV = safe_idx(out_map, :X_log_length_CURRENT_x_average_like_count_PREV)
    
    TT_X_lag_log_average_like_count_CURRENT_chain = safe_idx(tw_map, :X_lag_log_average_like_count_CURRENT_chain)
    TT_X_lag_log_average_like_count_PREVIOUS_chain = safe_idx(tw_map, :X_lag_log_average_like_count_PREVIOUS_chain)
    TT_X_lag_log_length_CURRENT_x_average_like_count_PREV = safe_idx(tw_map, :X_lag_log_length_CURRENT_x_average_like_count_PREV)

    RT_X_lag_log_average_like_count_CURRENT_chain = safe_idx(rt_map, :X_lag_log_average_like_count_CURRENT_chain)
    RT_X_lag_log_average_like_count_PREVIOUS_chain = safe_idx(rt_map, :X_lag_log_average_like_count_PREVIOUS_chain)
    RT_X_lag_log_length_CURRENT_x_average_like_count_PREV = safe_idx(rt_map, :X_lag_log_length_CURRENT_x_average_like_count_PREV)


    # --------------- retweet char vars --------------
    Y_log_likes                             = ychar_index_map[:Y_log_likes]
    Y_similarity_score_past_14d             = ychar_index_map[:Y_similarity_score_past_14d]
    Y_log_retweeted_username_follower_count = ychar_index_map[:Y_log_retweeted_username_follower_count]
    Y_log_retweet_popularity                = ychar_index_map[:Y_log_retweet_popularity]
    Y_bio_similarity                  = ychar_index_map[:Y_bio_similarity]
    Y_log_word_count                        = ychar_index_map[:Y_log_word_count]
    Y_log_hashtag_count                     = ychar_index_map[:Y_log_hashtag_count]
    Y_trend_intensity                       = ychar_index_map[:Y_trend_intensity]
    Y_log_follower_ratio_retweeted_user_focal_user = ychar_index_map[:Y_log_follower_ratio_retweeted_user_focal_user]
    Y_log_overlap_count_edges                       = ychar_index_map[:Y_log_overlap_count_edges]

    X_log_length_CURRENT_x_retweet_popularity     = safe_idx(out_map, :X_log_length_CURRENT_x_retweet_popularity)
    X_log_length_CURRENT_x_retweet_followers      = safe_idx(out_map, :X_log_length_CURRENT_x_retweet_followers)
    X_log_length_CURRENT_x_retweet_similarity     = safe_idx(out_map, :X_log_length_CURRENT_x_retweet_similarity)
    
    X_lag_average_similarity_score_past_14d_of_RETWEET_chain                  = safe_idx(out_map, :X_lag_average_similarity_score_past_14d_of_RETWEET_chain)
    X_lag_average_trend_intensity_of_RETWEET_chain                  = safe_idx(out_map, :X_lag_average_trend_intensity_of_RETWEET_chain)
    X_lag_average_bio_similarity_of_RETWEET_chain                  = safe_idx(out_map, :X_lag_average_bio_similarity_of_RETWEET_chain)
    X_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain                  = safe_idx(out_map, :X_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain)
    X_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain               = safe_idx(out_map, :X_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain)
    X_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain         = safe_idx(out_map, :X_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain)
    X_lag_log_average_word_count_of_RETWEET_chain         = safe_idx(out_map, :X_lag_log_average_word_count_of_RETWEET_chain)
    X_lag_log_average_overlap_count_edges_of_RETWEET_chain         = safe_idx(out_map, :X_lag_log_average_overlap_count_edges_of_RETWEET_chain)

    TT_X_lag_log_length_CURRENT_x_retweet_popularity     = safe_idx(tw_map, :X_lag_log_length_CURRENT_x_retweet_popularity)
    TT_X_lag_log_length_CURRENT_x_retweet_followers      = safe_idx(tw_map, :X_lag_log_length_CURRENT_x_retweet_followers)
    TT_X_lag_log_length_CURRENT_x_retweet_similarity     = safe_idx(tw_map, :X_lag_log_length_CURRENT_x_retweet_similarity)
    
    TT_X_lag_average_similarity_score_past_14d_of_RETWEET_chain                  = safe_idx(tw_map, :X_lag_average_similarity_score_past_14d_of_RETWEET_chain)
    TT_X_lag_average_trend_intensity_of_RETWEET_chain                  = safe_idx(tw_map, :X_lag_average_trend_intensity_of_RETWEET_chain)
    TT_X_lag_average_bio_similarity_of_RETWEET_chain                  = safe_idx(tw_map, :X_lag_average_bio_similarity_of_RETWEET_chain)
    TT_X_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain                  = safe_idx(tw_map, :X_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain)
    TT_X_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain               = safe_idx(tw_map, :X_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain)
    TT_X_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain         = safe_idx(tw_map, :X_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain)
    TT_X_lag_log_average_word_count_of_RETWEET_chain         = safe_idx(tw_map, :X_lag_log_average_word_count_of_RETWEET_chain)
    TT_X_lag_log_average_overlap_count_edges_of_RETWEET_chain         = safe_idx(tw_map, :X_lag_log_average_overlap_count_edges_of_RETWEET_chain)

    RT_X_lag_average_trend_intensity_of_RETWEET_chain                  = safe_idx(rt_map, :X_lag_average_trend_intensity_of_RETWEET_chain)
    RT_X_lag_average_bio_similarity_of_RETWEET_chain                  = safe_idx(rt_map, :X_lag_average_bio_similarity_of_RETWEET_chain)
    RT_X_lag_average_similarity_score_past_14d_of_RETWEET_chain                  = safe_idx(rt_map, :X_lag_average_similarity_score_past_14d_of_RETWEET_chain)
    RT_X_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain                  = safe_idx(rt_map, :X_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain)
    RT_X_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain               = safe_idx(rt_map, :X_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain)
    RT_X_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain         = safe_idx(rt_map, :X_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain)
    RT_X_lag_log_average_word_count_of_RETWEET_chain         = safe_idx(rt_map, :X_lag_log_average_word_count_of_RETWEET_chain)
    RT_X_lag_log_average_overlap_count_edges_of_RETWEET_chain         = safe_idx(rt_map, :X_lag_log_average_overlap_count_edges_of_RETWEET_chain)

    RT_X_lag_log_length_CURRENT_x_retweet_popularity     = safe_idx(rt_map, :X_lag_log_length_CURRENT_x_retweet_popularity)
    RT_X_lag_log_length_CURRENT_x_retweet_followers      = safe_idx(rt_map, :X_lag_log_length_CURRENT_x_retweet_followers)
    RT_X_lag_log_length_CURRENT_x_retweet_similarity     = safe_idx(rt_map, :X_lag_log_length_CURRENT_x_retweet_similarity)


    # # ----------------- “AVERAGE” masks -----------------
    variable_sets = data.variable_sets

    avg_char_outcome_syms = Symbol[
        :X_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain,
        :X_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain,
        :X_lag_average_similarity_score_past_14d_of_RETWEET_chain,
        :X_lag_average_trend_intensity_of_RETWEET_chain,
        :X_lag_average_bio_similarity_of_RETWEET_chain,
        :X_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain,
        :X_lag_log_average_word_count_of_RETWEET_chain,
        :X_lag_log_average_overlap_count_edges_of_RETWEET_chain
    ]
    avg_char_outcome_idxs = [out_map[s] for s in avg_char_outcome_syms]

    avg_out_syms = Set([
        :X_intercept,
        # :X_log_average_like_count_CURRENT_chain,
        # :X_log_average_like_count_PREVIOUS_chain,
        # variable_sets[:retweet_chain_char]...,
        variable_sets[:creator_characteristics]...,
        variable_sets[:creator_recent_posting]...,
        variable_sets[:Post_time]...,
        variable_sets[:focal_tweet_characteristics]...,
    ])
    avg_idx_out = findall(c -> (c in avg_out_syms), outcome_cols)

    avg_tt_syms = Set([
        :X_intercept,
        # :X_lag_log_average_like_count_CURRENT_chain,
        # :X_lag_log_average_like_count_PREVIOUS_chain,
        # variable_sets[:retweet_chain_char]...,
        variable_sets[:creator_characteristics]...,
        variable_sets[:creator_recent_posting]...,
        variable_sets[:Post_time]...,
    ])
    avg_idx_tt = findall(c -> (c in avg_tt_syms), trans_tweet_cols)

    avg_rt_syms = Set([
        :X_intercept,
        # :X_lag_log_average_like_count_CURRENT_chain,
        # :X_lag_log_average_like_count_PREVIOUS_chain,
        # variable_sets[:retweet_chain_char]...,
        variable_sets[:creator_characteristics]...,
        variable_sets[:creator_recent_posting]...,
        variable_sets[:Post_time]...,
    ])
    avg_idx_rt = findall(c -> (c in avg_rt_syms), trans_retweet_cols)


    return (
        outcome_index_map       = out_map,
        trans_tweet_index_map   = tw_map,
        trans_retweet_index_map = rt_map,
        ychar_index_map         = ychar_index_map,


        # outcome “hot” indices
        X_outcome_log_length_CURRENT_chain                      = X_log_length_CURRENT_chain,
        X_outcome_log_length_PREVIOUS_chain                     = X_log_length_PREVIOUS_chain,
        X_outcome_log_length_CURRENT_chain_sq                   = X_log_length_CURRENT_chain_sq,
        X_outcome_log_length_PREVIOUS_chain_sq                  = X_log_length_PREVIOUS_chain_sq,
        X_outcome_log_length_CURRENT_x_length_PREV              = X_log_length_CURRENT_x_length_PREV,        
        X_outcome_log_length_CURRENT_sq_x_length_PREV           = X_log_length_CURRENT_sq_x_length_PREV,   
        X_outcome_log_length_CURRENT_x_length_PREV_sq           = X_log_length_CURRENT_x_length_PREV_sq,
        X_outcome_log_length_CURRENT_sq_x_length_PREV_sq        = X_log_length_CURRENT_sq_x_length_PREV_sq,

        # tweet transition “hot” indices
        X_trans_tweet_lag_log_length_CURRENT_chain                      = TT_X_lag_log_length_CURRENT_chain,
        X_trans_tweet_lag_log_length_PREVIOUS_chain                     = TT_X_lag_log_length_PREVIOUS_chain,
        X_trans_tweet_lag_log_length_CURRENT_chain_sq                   = TT_X_lag_log_length_CURRENT_chain_sq,
        X_trans_tweet_lag_log_length_PREVIOUS_chain_sq                  = TT_X_lag_log_length_PREVIOUS_chain_sq,
        X_trans_tweet_lag_log_length_CURRENT_x_length_PREV              = TT_X_lag_log_length_CURRENT_x_length_PREV,        
        X_trans_tweet_lag_log_length_CURRENT_sq_x_length_PREV           = TT_X_lag_log_length_CURRENT_sq_x_length_PREV,   
        X_trans_tweet_lag_log_length_CURRENT_x_length_PREV_sq           = TT_X_lag_log_length_CURRENT_x_length_PREV_sq,
        X_trans_tweet_lag_log_length_CURRENT_sq_x_length_PREV_sq        = TT_X_lag_log_length_CURRENT_sq_x_length_PREV_sq,

        X_trans_retweet_lag_log_length_CURRENT_chain                      = RT_X_lag_log_length_CURRENT_chain,
        X_trans_retweet_lag_log_length_PREVIOUS_chain                     = RT_X_lag_log_length_PREVIOUS_chain,
        X_trans_retweet_lag_log_length_CURRENT_chain_sq                   = RT_X_lag_log_length_CURRENT_chain_sq,
        X_trans_retweet_lag_log_length_PREVIOUS_chain_sq                  = RT_X_lag_log_length_PREVIOUS_chain_sq,
        X_trans_retweet_lag_log_length_CURRENT_x_length_PREV              = RT_X_lag_log_length_CURRENT_x_length_PREV,        
        X_trans_retweet_lag_log_length_CURRENT_sq_x_length_PREV           = RT_X_lag_log_length_CURRENT_sq_x_length_PREV,   
        X_trans_retweet_lag_log_length_CURRENT_x_length_PREV_sq           = RT_X_lag_log_length_CURRENT_x_length_PREV_sq,
        X_trans_retweet_lag_log_length_CURRENT_sq_x_length_PREV_sq        = RT_X_lag_log_length_CURRENT_sq_x_length_PREV_sq,
       
        X_outcome_not_first_tweet_of_chain                              = X_not_first_tweet_of_chain,
        # X_trans_tweet_not_first_tweet_of_chain                              = TT_X_not_first_tweet_of_chain,
        # X_trans_retweet_not_first_tweet_of_chain                              = RT_X_not_first_tweet_of_chain,
        # =====  hinge indices =====
        X_outcome_length_CURRENT_section             = X_outcome_length_CURRENT_section,
        X_outcome_length_PREVIOUS_section            = X_outcome_length_PREVIOUS_section,
        X_outcome_length_inter_curr_prev           = X_outcome_length_inter_curr_prev,
        X_outcome_log_length_inter_curr_prev_0           = X_outcome_log_length_inter_curr_prev_0,
        X_outcome_log_length_inter_curr_0_prev           = X_outcome_log_length_inter_curr_0_prev,

        X_trans_tweet_lag_length_CURRENT_section             = TT_X_lag_length_CURRENT_section,
        X_trans_tweet_lag_length_PREVIOUS_section            = TT_X_lag_length_PREVIOUS_section,
        X_trans_tweet_lag_log_length_inter_curr_prev           = TT_X_lag_log_length_inter_curr_prev,
        X_trans_tweet_lag_log_length_inter_curr_prev_0           = TT_X_lag_log_length_inter_curr_prev_0,
        X_trans_tweet_lag_log_length_inter_curr_0_prev           = TT_X_lag_log_length_inter_curr_0_prev,

        X_trans_retweet_lag_length_CURRENT_section             = RT_X_lag_length_CURRENT_section,
        X_trans_retweet_lag_length_PREVIOUS_section            = RT_X_lag_length_PREVIOUS_section,
        X_trans_retweet_lag_log_length_inter_curr_prev           = RT_X_lag_log_length_inter_curr_prev,
        X_trans_retweet_lag_log_length_inter_curr_prev_0           = RT_X_lag_log_length_inter_curr_prev_0,
        X_trans_retweet_lag_log_length_inter_curr_0_prev           = RT_X_lag_log_length_inter_curr_0_prev,

        # =====  likes indices =====

        X_outcome_log_average_like_count_CURRENT_chain          = X_log_average_like_count_CURRENT_chain,
        X_outcome_log_average_like_count_PREVIOUS_chain         = X_log_average_like_count_PREVIOUS_chain,
        X_outcome_log_length_CURRENT_x_average_like_count_PREV  = X_log_length_CURRENT_x_average_like_count_PREV,
        X_trans_tweet_lag_log_average_like_count_CURRENT_chain          = TT_X_lag_log_average_like_count_CURRENT_chain,
        X_trans_tweet_lag_log_average_like_count_PREVIOUS_chain         = TT_X_lag_log_average_like_count_PREVIOUS_chain,
        X_trans_tweet_lag_log_length_CURRENT_x_average_like_count_PREV  = TT_X_lag_log_length_CURRENT_x_average_like_count_PREV,
        X_trans_retweet_lag_log_average_like_count_CURRENT_chain          = RT_X_lag_log_average_like_count_CURRENT_chain,
        X_trans_retweet_lag_log_average_like_count_PREVIOUS_chain         = RT_X_lag_log_average_like_count_PREVIOUS_chain,
        X_trans_retweet_lag_log_length_CURRENT_x_average_like_count_PREV  = RT_X_lag_log_length_CURRENT_x_average_like_count_PREV,

        # =====  retweet char indices =====
        # Y-char indices
        Y_log_likes = Y_log_likes,
        Y_similarity_score_past_14d = Y_similarity_score_past_14d,
        Y_log_retweeted_username_follower_count = Y_log_retweeted_username_follower_count,
        Y_log_retweet_popularity = Y_log_retweet_popularity,
        Y_bio_similarity = Y_bio_similarity,
        Y_log_word_count = Y_log_word_count,
        Y_log_hashtag_count = Y_log_hashtag_count,
        Y_trend_intensity = Y_trend_intensity,
        Y_log_follower_ratio_retweeted_user_focal_user = Y_log_follower_ratio_retweeted_user_focal_user,
        Y_log_overlap_count_edges = Y_log_overlap_count_edges,
      
        # X-char indices
        X_outcome_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain =safe_idx(out_map, :X_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain),
        X_outcome_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain =safe_idx(out_map, :X_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain),
        X_outcome_lag_average_similarity_score_past_14d_of_RETWEET_chain =safe_idx(out_map, :X_lag_average_similarity_score_past_14d_of_RETWEET_chain),
        X_outcome_lag_average_trend_intensity_of_RETWEET_chain =safe_idx(out_map, :X_lag_average_trend_intensity_of_RETWEET_chain),
        X_outcome_lag_average_bio_similarity_of_RETWEET_chain =safe_idx(out_map, :X_lag_average_bio_similarity_of_RETWEET_chain),
        X_outcome_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain =safe_idx(out_map, :X_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain),
        X_outcome_lag_log_average_word_count_of_RETWEET_chain = safe_idx(out_map, :X_lag_log_average_word_count_of_RETWEET_chain),
        X_outcome_lag_log_average_overlap_count_edges_of_RETWEET_chain = safe_idx(out_map, :X_lag_log_average_overlap_count_edges_of_RETWEET_chain),
        
        X_trans_tweet_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain = TT_X_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain,
        X_trans_tweet_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain = TT_X_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain,
        X_trans_tweet_lag_average_similarity_score_past_14d_of_RETWEET_chain = TT_X_lag_average_similarity_score_past_14d_of_RETWEET_chain,
        X_trans_tweet_lag_average_trend_intensity_of_RETWEET_chain= TT_X_lag_average_trend_intensity_of_RETWEET_chain,
        X_trans_tweet_lag_average_bio_similarity_of_RETWEET_chain= TT_X_lag_average_bio_similarity_of_RETWEET_chain,
        X_trans_tweet_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain= TT_X_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain,
        X_trans_tweet_lag_log_average_word_count_of_RETWEET_chain = TT_X_lag_log_average_word_count_of_RETWEET_chain,
        X_trans_tweet_lag_log_average_overlap_count_edges_of_RETWEET_chain = TT_X_lag_log_average_overlap_count_edges_of_RETWEET_chain,

        X_trans_retweet_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain = RT_X_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain,
        X_trans_retweet_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain = RT_X_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain,
        X_trans_retweet_lag_average_similarity_score_past_14d_of_RETWEET_chain = RT_X_lag_average_similarity_score_past_14d_of_RETWEET_chain,
        X_trans_retweet_lag_average_trend_intensity_of_RETWEET_chain= RT_X_lag_average_trend_intensity_of_RETWEET_chain,
        X_trans_retweet_lag_average_bio_similarity_of_RETWEET_chain= RT_X_lag_average_bio_similarity_of_RETWEET_chain,
        X_trans_retweet_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain= RT_X_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain,
        X_trans_retweet_lag_log_average_word_count_of_RETWEET_chain = RT_X_lag_log_average_word_count_of_RETWEET_chain,
        X_trans_retweet_lag_log_average_overlap_count_edges_of_RETWEET_chain = RT_X_lag_log_average_overlap_count_edges_of_RETWEET_chain,

        X_outcome_log_length_CURRENT_x_retweet_popularity       = X_log_length_CURRENT_x_retweet_popularity,
        X_outcome_log_length_CURRENT_x_retweet_followers        = X_log_length_CURRENT_x_retweet_followers,
        X_outcome_log_length_CURRENT_x_retweet_similarity       = X_log_length_CURRENT_x_retweet_similarity,
        X_trans_tweet_lag_log_length_CURRENT_x_retweet_popularity       = TT_X_lag_log_length_CURRENT_x_retweet_popularity,
        X_trans_tweet_lag_log_length_CURRENT_x_retweet_followers        = TT_X_lag_log_length_CURRENT_x_retweet_followers,
        X_trans_tweet_lag_log_length_CURRENT_x_retweet_similarity       = TT_X_lag_log_length_CURRENT_x_retweet_similarity,
        X_trans_retweet_lag_log_length_CURRENT_x_retweet_popularity       = RT_X_lag_log_length_CURRENT_x_retweet_popularity,
        X_trans_retweet_lag_log_length_CURRENT_x_retweet_followers        = RT_X_lag_log_length_CURRENT_x_retweet_followers,
        X_trans_retweet_lag_log_length_CURRENT_x_retweet_similarity       = RT_X_lag_log_length_CURRENT_x_retweet_similarity,

        # OUTCOME retweet-char average targets (3 columns)
        avg_char_outcome_idxs = avg_char_outcome_idxs,

        # average masks
        avg_idx_outcome       = avg_idx_out,
        avg_idx_trans_tweet   = avg_idx_tt,
        avg_idx_trans_retweet = avg_idx_rt
    )
end
# Safe assignment helper
@inline function safe_assign!(A::AbstractMatrix, idx::Union{Int,Nothing}, vals)
    idx === nothing && return
    A[:, idx] .= vals
end
@inline function safe_assign_view!(
    A::AbstractMatrix,
    dest_idx::Union{Int,Nothing},
    src_A::AbstractMatrix,
    src_idx::Union{Int,Nothing},
    vals_fn::Function;
    time_point=nothing
)
    (dest_idx === nothing || src_idx === nothing) && return
    rows = time_point === nothing ? axes(A, 1) :
           (time_point isa Integer ? (time_point:time_point) : time_point)
    A[rows, dest_idx] .= vals_fn(@view src_A[rows, src_idx])
end


@inline getif_row(A::AbstractMatrix, row::Int, idx::Union{Int,Nothing}, default::Float64=0.0) =
    (idx === nothing ? default : Float64(A[row, idx]))

@inline safe_assign_rows!(A::AbstractMatrix, idx::Union{Int,Nothing}, vals, t::Int) =
    (idx === nothing ? nothing : (A[1:t, idx] .= vals))



function construct_simulation_covariates_outcome_independant!(
    X_outcome, X_transition_tweet, X_transition_retweet,Y_retweet_char,
    data::FullyAsymmetricOptimizedPanelData,
    sequence, i, T, individual_range; pre, simcache::SimCache
)
    @inbounds begin
        # Per-individual cached means
        μo_i = @view simcache.μ_outcome[i, :]
        μt_i = @view simcache.μ_tt[i, :]
        μr_i = @view simcache.μ_tr[i, :]

        # Fill average columns (broadcast row-wise)
        X_outcome[:, pre.avg_idx_outcome]                 .= μo_i[pre.avg_idx_outcome]'
        X_transition_tweet[:, pre.avg_idx_trans_tweet]    .= μt_i[pre.avg_idx_trans_tweet]'
        X_transition_retweet[:, pre.avg_idx_trans_retweet].=  μr_i[pre.avg_idx_trans_retweet]'

        # counterfactual chain bookkeeping

        len_curr = zeros(T)
        len_prev = zeros(T)
        len_curr[1] = 1
        len_prev[1] = max(round(exp(X_outcome[1,pre.X_outcome_log_length_PREVIOUS_chain]))-1,0.0)
        for j in 2:(T)
                if sequence[j] != sequence[j-1]
                    len_prev[j] = len_curr[j-1]
                    len_curr[j] = 1
                else
                    len_prev[j] = len_prev[j-1]
                    len_curr[j] = len_curr[j-1] + 1
                end
        end

        log_len_curr = log.(len_curr .+ 1) 
        log_len_prev = log.(len_prev .+ 1)
        
        # TT_lag_cur = vcat(X_transition_tweet[1, pre.X_trans_tweet_lag_log_length_CURRENT_chain],log_len_curr[1:(T-1)])
        # TT_lag_prev = vcat(X_transition_tweet[1, pre.X_trans_tweet_lag_log_length_PREVIOUS_chain],log_len_prev[1:(T-1)])
        # RT_lag_cur = vcat(X_transition_retweet[1, pre.X_trans_retweet_lag_log_length_CURRENT_chain],log_len_curr[1:(T-1)])
        # RT_lag_prev = vcat(X_transition_retweet[1, pre.X_trans_retweet_lag_log_length_PREVIOUS_chain],log_len_prev[1:(T-1)])
        # pre-state lengths (before t=1)
        log_len_curr_pre = log1p( (sequence[1] == 0) ? 0 : 0 )  # usually 0 (no tweet placed yet)
        log_len_prev_pre = log1p( max(round(Int, exp(X_outcome[1, pre.X_outcome_log_length_PREVIOUS_chain]) - 1), 0) )
        
        TT_lag_cur  = vcat(log_len_curr_pre, log_len_curr[1:end-1])
        TT_lag_prev = vcat(log_len_prev_pre, log_len_prev[1:end-1])
        RT_lag_cur  = vcat(log_len_curr_pre, log_len_curr[1:end-1])
        RT_lag_prev = vcat(log_len_prev_pre, log_len_prev[1:end-1])
        @assert isapprox(TT_lag_cur[1], log_len_curr_pre; atol=1e-12)
        @assert isapprox(TT_lag_prev[1], log_len_prev_pre; atol=1e-12)

        @assert isapprox(X_outcome[1, pre.X_outcome_log_length_PREVIOUS_chain], log_len_prev_pre; atol=1e-12)

        # ---- outcome ----
        safe_assign!(X_outcome, pre.X_outcome_log_length_CURRENT_chain, log_len_curr)
        safe_assign!(X_outcome, pre.X_outcome_log_length_PREVIOUS_chain, log_len_prev)
        safe_assign!(X_outcome, pre.X_outcome_log_length_CURRENT_chain_sq, log_len_curr.^2)
        safe_assign!(X_outcome, pre.X_outcome_log_length_PREVIOUS_chain_sq, log_len_prev.^2)
        
        safe_assign!(X_outcome, pre.X_outcome_log_length_CURRENT_x_length_PREV, log_len_curr.*log_len_prev)
        safe_assign!(X_outcome, pre.X_outcome_log_length_CURRENT_sq_x_length_PREV, log_len_curr.^2 .* log_len_prev)
        safe_assign!(X_outcome, pre.X_outcome_log_length_CURRENT_x_length_PREV_sq, log_len_curr .* log_len_prev.^2)
        safe_assign!(X_outcome, pre.X_outcome_log_length_CURRENT_sq_x_length_PREV_sq, log_len_curr.^2 .* log_len_prev.^2)

        # ---- transition (tweet) ----
        safe_assign!(X_transition_tweet, pre.X_trans_tweet_lag_log_length_CURRENT_chain, TT_lag_cur)
        safe_assign!(X_transition_tweet, pre.X_trans_tweet_lag_log_length_PREVIOUS_chain,TT_lag_prev )
        safe_assign!(X_transition_tweet, pre.X_trans_tweet_lag_log_length_CURRENT_chain_sq, TT_lag_cur.^2)
        safe_assign!(X_transition_tweet, pre.X_trans_tweet_lag_log_length_PREVIOUS_chain_sq, TT_lag_prev.^2)
    
        safe_assign!(X_transition_tweet, pre.X_trans_tweet_lag_log_length_CURRENT_x_length_PREV, TT_lag_cur.*TT_lag_prev)
        safe_assign!(X_transition_tweet, pre.X_trans_tweet_lag_log_length_CURRENT_sq_x_length_PREV, TT_lag_cur.^2 .* TT_lag_prev)
        safe_assign!(X_transition_tweet, pre.X_trans_tweet_lag_log_length_CURRENT_x_length_PREV_sq, TT_lag_cur .* TT_lag_prev.^2)
        safe_assign!(X_transition_tweet, pre.X_trans_tweet_lag_log_length_CURRENT_sq_x_length_PREV_sq, TT_lag_cur.^2 .* TT_lag_prev.^2)
        # ---- transition (retweet) ----
        safe_assign!(X_transition_retweet, pre.X_trans_retweet_lag_log_length_CURRENT_chain,RT_lag_cur )
        safe_assign!(X_transition_retweet, pre.X_trans_retweet_lag_log_length_PREVIOUS_chain, RT_lag_prev)
        safe_assign!(X_transition_retweet, pre.X_trans_retweet_lag_log_length_CURRENT_chain_sq, RT_lag_cur.^2)
        safe_assign!(X_transition_retweet, pre.X_trans_retweet_lag_log_length_PREVIOUS_chain_sq, RT_lag_prev.^2)
     
        safe_assign!(X_transition_retweet, pre.X_trans_retweet_lag_log_length_CURRENT_x_length_PREV, RT_lag_cur.*RT_lag_prev)
        safe_assign!(X_transition_retweet, pre.X_trans_retweet_lag_log_length_CURRENT_sq_x_length_PREV, RT_lag_cur.^2 .* RT_lag_prev)
        safe_assign!(X_transition_retweet, pre.X_trans_retweet_lag_log_length_CURRENT_x_length_PREV_sq, RT_lag_cur .* RT_lag_prev.^2)
        safe_assign!(X_transition_retweet, pre.X_trans_retweet_lag_log_length_CURRENT_sq_x_length_PREV_sq, RT_lag_cur.^2 .* RT_lag_prev.^2)

        not_first_tweet = (len_curr.>1) .& (sequence.==0)
        safe_assign!(X_outcome, pre.X_outcome_not_first_tweet_of_chain,not_first_tweet )
        # --- Hinge features (sequence-aware knots) ---        
        knots_hinge = [1, 2, 3, 4, 8, 16]

        D_curr = [max(0.0,log_len_curr - log1p(knots_hinge[c])) for c in 1:length(knots_hinge)]
        D_prev = [max(0.0,log_len_prev - log1p(knots_hinge[c])) for c in 1:length(knots_hinge)]
        TT_D_curr = [max(0.0,TT_lag_cur - log1p(knots_hinge[c])) for c in 1:length(knots_hinge)]
        TT_D_prev = [max(0.0,TT_lag_prev - log1p(knots_hinge[c])) for c in 1:length(knots_hinge)]
        RT_D_curr = [max(0.0,RT_lag_cur - log1p(knots_hinge[c])) for c in 1:length(knots_hinge)]
        RT_D_prev = [max(0.0,RT_lag_prev - log1p(knots_hinge[c])) for c in 1:length(knots_hinge)]

        for c in 1:length(knots_hinge) 
            safe_assign_rows!(X_outcome, pre.X_outcome_length_CURRENT_section[c],  D_curr[c], T)
            safe_assign_rows!(X_outcome, pre.X_outcome_length_PREVIOUS_section[c], D_prev[c], T)
            safe_assign_rows!(X_transition_tweet, pre.X_trans_tweet_lag_length_CURRENT_section[c],  TT_D_curr[c], T)
            safe_assign_rows!(X_transition_tweet, pre.X_trans_tweet_lag_length_PREVIOUS_section[c], TT_D_prev[c], T)
            safe_assign_rows!(X_transition_retweet, pre.X_trans_retweet_lag_length_CURRENT_section[c],  RT_D_curr[c], T)
            safe_assign_rows!(X_transition_retweet, pre.X_trans_retweet_lag_length_PREVIOUS_section[c], RT_D_prev[c], T)
        end

        for i in 1:length(knots_hinge), j in 1:length(knots_hinge)
            safe_assign_rows!(X_outcome, pre.X_outcome_length_inter_curr_prev[i,j], D_curr[i] .* D_prev[j], T)
            safe_assign_rows!(X_transition_tweet, pre.X_trans_tweet_lag_log_length_inter_curr_prev[i,j], TT_D_curr[i] .* TT_D_prev[j], T)
            safe_assign_rows!(X_transition_retweet, pre.X_trans_retweet_lag_log_length_inter_curr_prev[i,j], RT_D_curr[i] .* RT_D_prev[j], T)
        end
        for i in 1:length(knots_hinge)
            safe_assign_rows!(X_outcome,  pre.X_outcome_log_length_inter_curr_prev_0[i], D_curr[i] .* log_len_prev, T)
            safe_assign_rows!(X_outcome,  pre.X_outcome_log_length_inter_curr_0_prev[i], log_len_curr .* D_prev[i], T)

            safe_assign_rows!(X_transition_tweet,  pre.X_trans_tweet_lag_log_length_inter_curr_prev_0[i], TT_D_curr[i] .* TT_lag_prev, T)
            safe_assign_rows!(X_transition_tweet,  pre.X_trans_tweet_lag_log_length_inter_curr_0_prev[i], TT_lag_cur .* TT_D_prev[i], T)

            safe_assign_rows!(X_transition_retweet,  pre.X_trans_retweet_lag_log_length_inter_curr_prev_0[i], RT_D_curr[i] .* RT_lag_prev, T)
            safe_assign_rows!(X_transition_retweet,  pre.X_trans_retweet_lag_log_length_inter_curr_0_prev[i], RT_lag_cur .* RT_D_prev[i], T)

        end
            
 
    end
    return nothing
end
@inline function safe_set!(A::AbstractMatrix{<:Real}, t::Int, j::Int, x::Real)
    A[t, j] = (isfinite(x) ? x : 0.0)
end
# functions for simulation for baseline/distribution effects

# ---------------------------
# Core types & small utilities
# ---------------------------

struct RollingState
    len_curr::Int
    len_prev::Int
    last_action::Int                # 0 or 1

    # tweet outcomes (current & previous chains)
    sum_like::Float64
    chain_len_tweet::Int
    cur_avg_like_outcome::Float64
    prev_avg_like_outcome::Float64

    # transition-side running averages
    cur_avg_like_transition::Float64
    prev_avg_like_transition::Float64

    # retweet characteristics running avg for current retweet chain
    char_sum::Vector{Float64}       # length = data.k_retweet_char
    char_chain_len::Int
    retweet_avg_char_last::Vector{Float64}
end

mutable struct PrefixNode
    t::Int
    p::SVector{4,Float64}                         # mixture at start of step t
    state::RollingState                           # accumulators
    Xo_row::Vector{Float64}                       # X_outcome[t,:]
    Xt_row::Vector{Float64}                       # X_transition_tweet[t,:]
    Xr_row::Vector{Float64}                       # X_transition_retweet[t,:]
    Ey_t::SVector{4,Float64}                      # expected tweet outcome by stratum at t
    At_t::SMatrix{4,4,Float64}                    # tweet kernel at t
    Ar_t::SMatrix{4,4,Float64}                    # retweet kernel at t
    children::Dict{Int,PrefixNode}                # 0 or 1 -> next node
    ey_if_tweet_from_parent::Float64   # <= NEW (NaN for retweet branches)
end

mutable struct OutcomeLogger
    sequence_id::Vector{Int}
    draw_id::Vector{Int}
    start_id::Vector{Int}
    t::Vector{Int}
    outcome::Vector{Float64}        # expected tweet outcome at each 0
end


# ---------------------------
# Sequence loader + reporting
# ---------------------------
@inline function setif!(x::AbstractVector, i, v)
    i === nothing && return
    x[i] = v
end
# Convert a cell to Int if possible; otherwise return nothing
@inline function _cell_to_int(v)
    v === nothing && return nothing
    v === missing && return nothing
    v isa AbstractString && isempty(strip(v)) && return nothing

    if v isa Integer
        return Int(v)
    elseif v isa AbstractFloat
        return isfinite(v) ? Int(round(v)) : nothing
    elseif v isa AbstractString
        s = strip(v)
        try
            return parse(Int, s)
        catch
            return nothing
        end
    else
        return nothing
    end
end


# --- robust digit extraction (no Int64 overflow) ---
function _cell_to_digit_string(v)::Union{String,Nothing}
    v === nothing && return nothing
    v === missing && return nothing
    if v isa Integer
        return string(v)
    elseif v isa AbstractFloat
        isfinite(v) || return nothing
        try
            return string(BigInt(round(BigFloat(v))))
        catch
            # Fallback: strip scientific notation via formatted string
            return @sprintf("%.0f", v)
        end
    elseif v isa AbstractString
        s = strip(v)
        s == "" && return nothing
        s = replace(s, r"[,\s]" => "")
        if occursin(r"[eE]", s)
            try
                return string(BigInt(round(parse(BigFloat, s))))
            catch
                return s
            end
        else
            return s
        end
    else
        try
            return string(v)
        catch
            return nothing
        end
    end
end

# Parse a string of digits into a Vector{Int} of 0/1 (ignore non-binary chars)
_parse_bits(s::AbstractString) = [ch == '1' ? 1 : 0 for ch in s if ch == '0' || ch == '1']

function load_sequences_table_from_xlsx(path::AbstractString; sheet=1, seq_col::Symbol=:sequence)
    xf = XLSX.readxlsx(path)
    ws = xf[sheet]

    tbl = XLSX.gettable(ws; infer_eltypes=false)
    df  = DataFrame(tbl)

    # --- find the sequence column case-insensitively (works for String or Symbol names) ---
    colnames = names(df)
    wanted   = lowercase(String(seq_col))
    seq_name = nothing
    for n in colnames
        if lowercase(String(n)) == wanted
            seq_name = n
            break
        end
    end
    @assert seq_name !== nothing "Column '$(String(seq_col))' not found. Available: $(colnames)"

    # (Optional) normalize all column names to Symbols, without names!:
    # old = names(df)
    # new = Symbol.(string.(old))  # ensure Symbols
    # rename!(df, Dict(old .=> new))

    # stable id
    df.seq_id = collect(1:nrow(df))

    # extract and parse sequences from the located column
    col = df[!, seq_name]
    seq_str  = Vector{Union{String,Nothing}}(undef, nrow(df))
    seq_bits = Vector{Vector{Int}}(undef, nrow(df))

    @inbounds for i in 1:nrow(df)
        s = _cell_to_digit_string(col[i])
        seq_str[i]  = s
        seq_bits[i] = s === nothing ? Int[] : _parse_bits(s)
    end

    df.sequence_str  = seq_str
    df.sequence_bits = seq_bits

    # drop rows with empty/missing sequences (optional)
    filter!(row -> !isempty(row.sequence_bits), df)

    return df
end


# --- logger persistence (module-free to avoid redefinition warnings) ---
import Serialization: serialize, deserialize

# function save_logger_bin(logger::OutcomeLogger, path::AbstractString)
#     open(path, "w") do io
#         serialize(io, logger)
#     end
#     return path
# end


function save_logger_bin(logger::OutcomeLogger, path::AbstractString)
    df = DataFrame(sequence_id=logger.sequence_id,
                   draw_id=logger.draw_id,
                   start_id=logger.start_id,
                   t=logger.t,
                   outcome=logger.outcome)
    ppath = endswith(path, ".parquet") ? path : path * ".parquet"
    Parquet.write_parquet(ppath, df; compression_codec=:zstd)  # or :snappy
    return ppath
end


# function load_logger_bin(path::AbstractString)::OutcomeLogger
#     open(path) do io
#         return deserialize(io)::OutcomeLogger
#     end
# end


# ---------- summarize (sequence_id, t) = per-zero stats ----------
function summarize_zero_outcomes(logger::OutcomeLogger; alpha::Float64=0.05)
    G = Dict{Tuple{Int,Int}, Vector{Float64}}()
    nrows = length(logger.t)
    @inbounds for k in 1:nrows
        key = (logger.sequence_id[k], logger.t[k])
        push!(get!(G, key, Float64[]), logger.outcome[k])
    end

    K = collect(keys(G)); sort!(K)
    n = length(K)

    seq_id  = Vector{Int}(undef, n)
    t_vec   = Vector{Int}(undef, n)
    n_vec   = Vector{Int}(undef, n)
    mean_v  = Vector{Float64}(undef, n)
    lo_v    = Vector{Float64}(undef, n)
    hi_v    = Vector{Float64}(undef, n)

    qlo = alpha/2; qhi = 1 - alpha/2
    @inbounds for (i,(sid, tt)) in enumerate(K)
        vals = G[(sid, tt)]
        seq_id[i] = sid
        t_vec[i]  = tt
        n_vec[i]  = length(vals)
        mean_v[i] = mean(vals)
        lo_v[i]   = quantile(vals, qlo)
        hi_v[i]   = quantile(vals, qhi)
    end

    return (sequence_id = seq_id, t = t_vec, n = n_vec, mean = mean_v, ci_lo = lo_v, ci_hi = hi_v)
end

# helper: turn Vector{Int} like [0,1,1,0] into "0110"
_bits_to_string(bits) = isempty(bits) ? "" : join((b == 1 ? "1" : "0" for b in bits))

# helper: build a tiny (sequence_id, sequence) table from seq_meta
# turn Vector{Int} like [0,1,1,0] into "0110"
_bits_to_string(bits) = isempty(bits) ? "" : join((b == 1 ? "1" : "0" for b in bits))

function _sequence_lookup_from_meta(seq_meta::DataFrame)
    meta = DataFrame(seq_meta)  # safe copy

    # normalize / create key column :sequence_id
    if :sequence_id ∈ names(meta)
        # ok
    elseif :seq_id ∈ names(meta)
        rename!(meta, :seq_id => :sequence_id)
    else
        @warn "seq_meta missing :sequence_id/:seq_id — assuming row-order IDs (1:nrow)."
        meta.sequence_id = collect(1:nrow(meta))
    end

    # build the sequence string
    seq_col = Vector{String}(undef, nrow(meta))
    for i in 1:nrow(meta)
        s = ""
        if :sequence_bits ∈ names(meta)
            bits = meta.sequence_bits[i]
            if bits !== nothing
                try
                    s = _bits_to_string(bits)
                catch
                    s = ""
                end
            end
        end
        if s == "" && :sequence_str ∈ names(meta)
            s = String(replace(coalesce(meta.sequence_str[i], ""), r"[^01]" => ""))
        end
        if s == "" && :sequence ∈ names(meta)
            s = String(replace(coalesce(meta.sequence[i], ""), r"[^01]" => ""))
        end
        seq_col[i] = s
    end

    unique(DataFrame(sequence_id = meta.sequence_id, sequence = seq_col))
end

function write_zero_stats_xlsx(logger::OutcomeLogger, xlsx_path::AbstractString;
                               alpha::Float64=0.05, sheet::AbstractString="per_zero_stats",
                               seq_meta::Union{Nothing,DataFrame}=nothing)

    stats = summarize_zero_outcomes(logger; alpha=alpha)
    stats_df = DataFrame(stats)  # :sequence_id, :t, :n, :mean, :ci_lo, :ci_hi

    if seq_meta !== nothing
        seq_lookup = _sequence_lookup_from_meta(seq_meta)
        stats_df   = leftjoin(stats_df, seq_lookup; on=:sequence_id)
    end

    # write: base stats + optional :sequence
    base = [:sequence_id, :t, :n, :mean, :ci_lo, :ci_hi]
    extra = (:sequence ∈ names(stats_df)) ? [:sequence] : Symbol[]
    cols = vcat(base, extra)

    XLSX.openxlsx(xlsx_path, mode="w") do xf
        XLSX.addsheet!(xf, sheet)
        ws = xf[sheet]
        for (j, h) in enumerate(string.(cols))
            XLSX.setdata!(ws, 1, j, h)
        end
        for i in 1:nrow(stats_df)
            XLSX.setdata!(ws, i+1, 1, stats_df.sequence_id[i])
            XLSX.setdata!(ws, i+1, 2, stats_df.t[i])
            XLSX.setdata!(ws, i+1, 3, stats_df.n[i])
            XLSX.setdata!(ws, i+1, 4, stats_df.mean[i])
            XLSX.setdata!(ws, i+1, 5, stats_df.ci_lo[i])
            XLSX.setdata!(ws, i+1, 6, stats_df.ci_hi[i])
            if !isempty(extra)
                XLSX.setdata!(ws, i+1, 7, stats_df.sequence[i])
            end
        end
    end
    return xlsx_path
end



_default_results_df_fn(logger) =
    getproperty(logger, :df)  # e.g., if you already keep a DataFrame inside
    # If not, replace with: return zero_stats_dataframe(logger)
    # or build a DataFrame from the fields you already have.


# Turn logger → DataFrame
logger_df(logger::OutcomeLogger) = DataFrame(
    sequence_id = logger.sequence_id,
    draw_id     = logger.draw_id,
    start_id    = logger.start_id,
    t           = logger.t,
    outcome     = logger.outcome
)

# Write merged files (CSV + XLSX) by joining on :sequence_id
function write_outputs_with_meta!(
    logger::OutcomeLogger, seq_meta::DataFrame;
    outdir::AbstractString,
    csv_name::AbstractString  = "tweet_counterfactuals.csv",
    xlsx_name::AbstractString = "tweet_counterfactuals_summary.xlsx",
    drop_meta_cols::Vector{Symbol} = [:sequence_bits, :sequence_str] # drop heavy cols
)
    isdir(outdir) || mkpath(outdir)
    res = logger_df(logger)

    @assert haskey(res, :sequence_id)
    @assert hasproperty(seq_meta, :seq_id)

    meta = select(seq_meta, Not(drop_meta_cols))
    meta = rename(meta, :seq_id => :sequence_id)
    res  = leftjoin(res, meta, on=:sequence_id)

    CSV.write(joinpath(outdir, csv_name), res)

    try
        XLSX.openxlsx(joinpath(outdir, xlsx_name), mode="w") do xf
            XLSX.writetable!(xf, "results_with_meta", Tables.columntable(res); overwrite=true)
        end
    catch e
        @warn "XLSX write failed" exception=(e, catch_backtrace())
    end

    return res
end

OutcomeLogger() = OutcomeLogger(Int[], Int[], Int[], Int[], Float64[])

@inline function log_tweet_outcome!(
    logger::OutcomeLogger, sequence_id::Int, draw_id::Int, start_id::Int, t::Int, outcome::Float64
)
    push!(logger.sequence_id, sequence_id)
    push!(logger.draw_id, draw_id)
    push!(logger.start_id, start_id)
    push!(logger.t, t)
    push!(logger.outcome, outcome)
    return nothing
end

mutable struct ProgressPing
    start_ns::UInt64
    last_ns::UInt64
    every_steps::Int
    label::String
end
function ProgressPing(; every_steps::Int=1000, label::String="sim")
    now = time_ns()
    ProgressPing(now, now, every_steps, label)
end
@inline function maybe_ping!(pp::ProgressPing, step::Int)
    if step % pp.every_steps == 0
        now = time_ns()
        dt  = (now - pp.last_ns) / 1e9
        total = (now - pp.start_ns) / 1e9
        @info("[$(pp.label)] step=$(step)  Δt=$(round(dt,digits=2))s  total=$(round(total,digits=1))s")
        pp.last_ns = now
    end
end

# ---------- Logger IO ----------
function save_logger_csv(logger::OutcomeLogger, path::AbstractString)
    open(path, "w") do io
        println(io, "sequence_id,draw_id,start_id,t,outcome")
        n = length(logger.t)
        @inbounds for i in 1:n
            @printf(io, "%d,%d,%d,%d,%.17g\n",
                    logger.sequence_id[i], logger.draw_id[i], logger.start_id[i],
                    logger.t[i], logger.outcome[i])
        end
    end
    return path
end

function reset_logger!(logger::OutcomeLogger)
    empty!(logger.sequence_id); empty!(logger.draw_id); empty!(logger.start_id)
    empty!(logger.t); empty!(logger.outcome)
    return logger
end

# --- helpers (standalone) ---
@inline function safe_assign!(A::AbstractMatrix, idx::Union{Int,Nothing}, vals)
    idx === nothing && return
    A[:, idx] .= vals
end

@inline function safe_assign_view!(
    A::AbstractMatrix,
    dest_idx::Union{Int,Nothing},
    src_A::AbstractMatrix,
    src_idx::Union{Int,Nothing},
    vals_fn::Function; time_point=nothing
)
    (dest_idx === nothing || src_idx === nothing) && return
    rows = time_point === nothing ? axes(A, 1) :
           (time_point isa Integer ? (time_point:time_point) : time_point)
    A[rows, dest_idx] .= vals_fn(@view src_A[rows, src_idx])
end


@inline function _uniform_prior_over_range(lg1::Int, lg2::Int, ::Type{T}=Float64) where {T<:AbstractFloat}
    # Uniform over the TWO admissible 0-based strata, not every integer between them.
    @assert 0 <= lg1 <= 3 && 0 <= lg2 <= 3 && lg1 != lg2
    p = zeros(T, 4)
    p[lg1+1] = T(0.5)
    p[lg2+1] = T(0.5)
    return p
end

# scalar-assign only if the index exists
@inline setif!(v::AbstractVector, idx::Union{Int,Nothing}, val) =
    (idx === nothing ? nothing : (v[idx] = val))
@inline getif(v::AbstractVector, idx::Union{Int,Nothing}, default::Float64=0.0) =
    (idx === nothing ? default : Float64(v[idx]))

if !isdefined(@__MODULE__, :_uniform_prior_over_range)
    @inline _uniform_prior_over_range(lg1, lg2, ::Type{T}=Float64) where {T<:AbstractFloat} =
        (one(T)/4, one(T)/4, one(T)/4, one(T)/4)
end

@inline _get_or_zero(A::AbstractVector, idx::Union{Int,Nothing}) = (idx === nothing ? 0.0 : Float64(A[idx]))

@inline function _softmax3_baseline(l1::T, l2::T, l3::T)::NTuple{4,T} where {T<:AbstractFloat}
    m = max(max(l1,l2), max(l3, zero(T)))
    e1 = exp(l1 - m); e2 = exp(l2 - m); e3 = exp(l3 - m); e4 = exp(-m)
    s  = e1 + e2 + e3 + e4
    return (e1/s, e2/s, e3/s, e4/s)
end

PrefixNode(t,p,state,Xo_row,Xt_row,Xr_row,Ey_t,At_t,Ar_t) =
    PrefixNode(t,p,state,Xo_row,Xt_row,Xr_row,Ey_t,At_t,Ar_t, Dict{Int,PrefixNode}(), NaN)

# The outcome model fits log1p(1000 * likes / followers), whereas recursive
# average-like covariates represent RAW like counts. Convert only for the
# rolling like-count state; reported counterfactual outcomes stay on the
# original 1000*likes/followers scale.
@inline function _expected_raw_likes(scaled_expected::Real, Xo_row, pre)
    follower_idx = pre.outcome_index_map[:X_log_lagged_daily_followers_count]
    followers = max(expm1(Xo_row[follower_idx]), 0.0)
    return max(Float64(scaled_expected), 0.0) * (followers / 1000.0)
end

@inline function build_kernels_and_Ey_for_row(
    Xo_row::AbstractVector{<:Real},
    Xt_row::AbstractVector{<:Real},
    Xr_row::AbstractVector{<:Real},
    β, σ, αt, αr
)
    μ1 = dot(Xo_row, @view β[1, :]); μ2 = dot(Xo_row, @view β[2, :])
    μ3 = dot(Xo_row, @view β[3, :]); μ4 = dot(Xo_row, @view β[4, :])
    Ey = @SVector [expm1(μ1 + 0.5*σ[1]^2),
                   expm1(μ2 + 0.5*σ[2]^2),
                   expm1(μ3 + 0.5*σ[3]^2),
                   expm1(μ4 + 0.5*σ[4]^2)]

    rows_t = ntuple(gp -> begin
        (q1,q2,q3,q4) = _softmax3_baseline( dot( αt[gp,1,:], Xt_row),
                                            dot( αt[gp,2,:], Xt_row),
                                            dot( αt[gp,3,:], Xt_row) )
        @SVector [q1,q2,q3,q4]
    end, 4)
    # Julia/StaticArrays constructors fill column-major; specify (from, to) explicitly.
    At = SMatrix{4,4,Float64,16}(ntuple(k ->
        rows_t[(k-1) % 4 + 1][(k-1) ÷ 4 + 1], 16))

    rows_r = ntuple(gp -> begin
        (q1,q2,q3,q4) = _softmax3_baseline( dot( αr[gp,1,:], Xr_row),
                                            dot( αr[gp,2,:], Xr_row),
                                            dot( αr[gp,3,:], Xr_row) )
        @SVector [q1,q2,q3,q4]
    end, 4)
    Ar = SMatrix{4,4,Float64,16}(ntuple(k ->
        rows_r[(k-1) % 4 + 1][(k-1) ÷ 4 + 1], 16))

    return Ey, At, Ar
end
# --- add these tiny helpers near your other @inline utilities ---
@inline idx_or_nothing(a, i) =
    (a isa AbstractVector && 1 <= i <= length(a)) ? a[i] : nothing

@inline idx2_or_nothing(A, i, j) =
    (A isa AbstractMatrix &&
     1 <= i <= size(A,1) && 1 <= j <= size(A,2)) ? A[i,j] : nothing

function extend_prefix!(
    node::PrefixNode, action::Int,
    data, pre,
    αt, αr, β, σ, mu_R, k_R::Int;
    retweet_override::NamedTuple=NamedTuple(),force_positive=true
)
    # aliases (pre-t)
    p    = node.p
    Ey_t = node.Ey_t
    At_t = node.At_t
    Ar_t = node.Ar_t
    st   = node.state

    # (1) Outcome at t if tweet
    EY_t_prov = _expected_raw_likes(max(dot(p, Ey_t), 0.0), node.Xo_row, pre)

    EY_if_tweet_at_t = 0.0
    if action == 0
        Xo_t_if_tweet = copy(node.Xo_row)

        len_curr_if_tweet = (st.last_action != 0) ? 1 : (st.len_curr + 1)
        len_prev_if_tweet = (st.last_action != 0) ? st.len_curr : st.len_prev
        llc = log1p(len_curr_if_tweet)
        llp = log1p(len_prev_if_tweet)

        Xo_t_if_tweet[pre.X_outcome_log_length_CURRENT_chain]  = llc
        Xo_t_if_tweet[pre.X_outcome_log_length_PREVIOUS_chain] = llp

        setif!(Xo_t_if_tweet, pre.X_outcome_log_length_CURRENT_chain_sq,            llc^2)
        setif!(Xo_t_if_tweet, pre.X_outcome_log_length_PREVIOUS_chain_sq,           llp^2)
        setif!(Xo_t_if_tweet, pre.X_outcome_log_length_CURRENT_x_length_PREV,       llc*llp)
        setif!(Xo_t_if_tweet, pre.X_outcome_log_length_CURRENT_sq_x_length_PREV,    (llc^2)*llp)
        setif!(Xo_t_if_tweet, pre.X_outcome_log_length_CURRENT_x_length_PREV_sq,    llc*(llp^2))
        setif!(Xo_t_if_tweet, pre.X_outcome_log_length_CURRENT_sq_x_length_PREV_sq, (llc^2)*(llp^2))
        setif!(Xo_t_if_tweet, pre.X_outcome_not_first_tweet_of_chain, (llc > 1) && (action == 0))
        
        let knots_hinge = [1,2,3,4,8,16]
            D_curr = (c->max(0.0, llc - log1p(c))).(knots_hinge)
            D_prev = (c->max(0.0, llp - log1p(c))).(knots_hinge)
            for c in 1:length(knots_hinge)
                setif!(Xo_t_if_tweet, idx_or_nothing(pre.X_outcome_length_CURRENT_section,  c), D_curr[c])
                setif!(Xo_t_if_tweet, idx_or_nothing(pre.X_outcome_length_PREVIOUS_section, c), D_prev[c])
            end
            for i in 1:length(knots_hinge), j in 1:length(knots_hinge)
                setif!(Xo_t_if_tweet, idx2_or_nothing(pre.X_outcome_length_inter_curr_prev, i, j),
                       D_curr[i]*D_prev[j])
            end
            for i in 1:length(knots_hinge)
                idx = pre.X_outcome_log_length_inter_curr_prev_0[i]; idx === nothing || setif!(Xo_t_if_tweet, idx, D_curr[i] .* llp)
                idx = pre.X_outcome_log_length_inter_curr_0_prev[i]; idx === nothing || setif!(Xo_t_if_tweet, idx, llc .* D_prev[i])
            end
        end

        if st.last_action == 0
            new_sum = st.sum_like + EY_t_prov
            new_len = st.chain_len_tweet + 1
            cur_avg_if_tweet  = new_sum / new_len
            prev_avg_if_tweet = st.prev_avg_like_outcome
        else
            cur_avg_if_tweet  = EY_t_prov
            prev_avg_if_tweet = st.retweet_avg_char_last[pre.Y_log_likes]
        end
        Xo_t_if_tweet[pre.X_outcome_log_average_like_count_CURRENT_chain]  = log1p(cur_avg_if_tweet)
        Xo_t_if_tweet[pre.X_outcome_log_average_like_count_PREVIOUS_chain] = log1p(prev_avg_if_tweet)
        setif!(Xo_t_if_tweet, pre.X_outcome_log_length_CURRENT_x_average_like_count_PREV,
               llc * Xo_t_if_tweet[pre.X_outcome_log_average_like_count_PREVIOUS_chain])

        μ1 = dot(Xo_t_if_tweet, @view β[1, :]);  μ2 = dot(Xo_t_if_tweet, @view β[2, :])
        μ3 = dot(Xo_t_if_tweet, @view β[3, :]);  μ4 = dot(Xo_t_if_tweet, @view β[4, :])
        Ey1 = expm1(μ1 + 0.5*σ[1]^2); Ey2 = expm1(μ2 + 0.5*σ[2]^2)
        Ey3 = expm1(μ3 + 0.5*σ[3]^2); Ey4 = expm1(μ4 + 0.5*σ[4]^2)
        if force_positive
            EY_if_tweet_at_t = max(p[1]*Ey1 + p[2]*Ey2 + p[3]*Ey3 + p[4]*Ey4, 0.0)
        else
            EY_if_tweet_at_t = (p[1]*Ey1 + p[2]*Ey2 + p[3]*Ey3 + p[4]*Ey4)
        end
    end

    # (2) Sensitivity: defer propagation until the post-action covariates are ready.

    # (3) Update rolling state
    prev_len_curr  = st.len_curr
    prev_len_prev  = st.len_prev
    prev_last_act  = st.last_action
    prev_ret_avg   = st.retweet_avg_char_last
    prev_char_sum  = st.char_sum
    prev_char_len  = st.char_chain_len

    Ey_prev = (action == 0) ? _expected_raw_likes(EY_if_tweet_at_t, Xo_t_if_tweet, pre) : 0.0

    ychar_t = nothing
    if action == 1
        ychar_t = ychar_expectation(mu_R, pre, k_R, p; override=retweet_override)
    end

    len_curr = (action != prev_last_act) ? 1 : (prev_len_curr + 1)
    len_prev = (action != prev_last_act) ? prev_len_curr : prev_len_prev

    if action != prev_last_act
        if action == 0 # 1→0
            sum_like            = Ey_prev
            chain_len_tweet     = 1
            cur_avg_like_out    = Ey_prev
            prev_avg_like_out   = prev_ret_avg[pre.Y_log_likes]
            cur_avg_like_trans  = (st.cur_avg_like_outcome > 0 ? st.cur_avg_like_outcome : Ey_prev)
            prev_avg_like_trans = st.cur_avg_like_transition
            char_sum            = zeros(Float64, k_R)
            char_chain_len      = 0
            ret_avg_char_last   = prev_ret_avg
        else           # 0→1
            sum_like            = st.sum_like
            chain_len_tweet     = st.chain_len_tweet
            cur_avg_like_out    = 0.0
            prev_avg_like_out   = st.cur_avg_like_outcome
            char_sum            = copy(prev_ret_avg)
            char_chain_len      = 1
            ret_avg_char_last   = copy(prev_ret_avg)
            cur_avg_like_trans  = ret_avg_char_last[pre.Y_log_likes]
            prev_avg_like_trans = st.cur_avg_like_transition
        end
    else
        if action == 0 # 0→0
            new_sum_like        = st.sum_like + Ey_prev
            new_chain_len       = st.chain_len_tweet + 1
            cur_avg_like_out    = new_sum_like / new_chain_len
            sum_like            = new_sum_like
            chain_len_tweet     = new_chain_len
            prev_avg_like_out   = st.prev_avg_like_outcome
            cur_avg_like_trans  = cur_avg_like_out
            prev_avg_like_trans = st.prev_avg_like_transition
            char_sum            = st.char_sum
            char_chain_len      = st.char_chain_len
            ret_avg_char_last   = prev_ret_avg
        else           # 1→1
            new_char_sum        = prev_char_sum .+ ychar_t
            new_char_len        = prev_char_len + 1
            new_char_avg        = new_char_sum ./ max(new_char_len, 1)
            sum_like            = st.sum_like
            chain_len_tweet     = st.chain_len_tweet
            cur_avg_like_out    = 0.0
            prev_avg_like_out   = st.cur_avg_like_outcome
            cur_avg_like_trans  = new_char_avg[pre.Y_log_likes]
            prev_avg_like_trans = st.prev_avg_like_transition
            char_sum            = new_char_sum
            char_chain_len      = new_char_len
            ret_avg_char_last   = new_char_avg
        end
    end

    st_next = RollingState(
        len_curr, len_prev, action,
        sum_like, chain_len_tweet,
        cur_avg_like_out, prev_avg_like_out,
        cur_avg_like_trans, prev_avg_like_trans,
        char_sum, char_chain_len, ret_avg_char_last
    )

    # (4) Build next-row designs
    Xo_next = copy(node.Xo_row)
    Xt_next = copy(node.Xt_row)
    Xr_next = copy(node.Xr_row)

    log_len_curr = log1p(st_next.len_curr)
    log_len_prev = log1p(st_next.len_prev)

    Xo_next[pre.X_outcome_log_length_CURRENT_chain]  = log_len_curr
    Xo_next[pre.X_outcome_log_length_PREVIOUS_chain] = log_len_prev
    setif!(Xo_next, pre.X_outcome_log_length_CURRENT_chain_sq,            log_len_curr^2)
    setif!(Xo_next, pre.X_outcome_log_length_PREVIOUS_chain_sq,           log_len_prev^2)
    setif!(Xo_next, pre.X_outcome_log_length_CURRENT_x_length_PREV,       log_len_curr*log_len_prev)
    setif!(Xo_next, pre.X_outcome_log_length_CURRENT_sq_x_length_PREV,    (log_len_curr^2)*log_len_prev)
    setif!(Xo_next, pre.X_outcome_log_length_CURRENT_x_length_PREV_sq,    log_len_curr*(log_len_prev^2))
    setif!(Xo_next, pre.X_outcome_log_length_CURRENT_sq_x_length_PREV_sq, (log_len_curr^2)*(log_len_prev^2))

    Xt_next[pre.X_trans_tweet_lag_log_length_CURRENT_chain]  = log_len_curr
    Xt_next[pre.X_trans_tweet_lag_log_length_PREVIOUS_chain] = log_len_prev
    setif!(Xt_next, pre.X_trans_tweet_lag_log_length_CURRENT_chain_sq,            log_len_curr^2)
    setif!(Xt_next, pre.X_trans_tweet_lag_log_length_PREVIOUS_chain_sq,           log_len_prev^2)
    setif!(Xt_next, pre.X_trans_tweet_lag_log_length_CURRENT_x_length_PREV,       log_len_curr*log_len_prev)
    setif!(Xt_next, pre.X_trans_tweet_lag_log_length_CURRENT_sq_x_length_PREV,    (log_len_curr^2)*log_len_prev)
    setif!(Xt_next, pre.X_trans_tweet_lag_log_length_CURRENT_x_length_PREV_sq,    log_len_curr*(log_len_prev^2))
    setif!(Xt_next, pre.X_trans_tweet_lag_log_length_CURRENT_sq_x_length_PREV_sq, (log_len_curr^2)*(log_len_prev^2))

    Xr_next[pre.X_trans_retweet_lag_log_length_CURRENT_chain]  = log_len_curr
    Xr_next[pre.X_trans_retweet_lag_log_length_PREVIOUS_chain] = log_len_prev
    setif!(Xr_next, pre.X_trans_retweet_lag_log_length_CURRENT_chain_sq,            log_len_curr^2)
    setif!(Xr_next, pre.X_trans_retweet_lag_log_length_PREVIOUS_chain_sq,           log_len_prev^2)
    setif!(Xr_next, pre.X_trans_retweet_lag_log_length_CURRENT_x_length_PREV,       log_len_curr*log_len_prev)
    setif!(Xr_next, pre.X_trans_retweet_lag_log_length_CURRENT_sq_x_length_PREV,    (log_len_curr^2)*log_len_prev)
    setif!(Xr_next, pre.X_trans_retweet_lag_log_length_CURRENT_x_length_PREV_sq,    log_len_curr*(log_len_prev^2))
    setif!(Xr_next, pre.X_trans_retweet_lag_log_length_CURRENT_sq_x_length_PREV_sq, (log_len_curr^2)*(log_len_prev^2))

    setif!(Xo_next, pre.X_outcome_not_first_tweet_of_chain, (st_next.len_curr > 1) && (action == 0))

    let knots_hinge = [1,2,3,4,8,16]
        D_curr = (c->max(0.0, log_len_curr - log1p(c))).(knots_hinge)
        D_prev = (c->max(0.0, log_len_prev - log1p(c))).(knots_hinge)
        for c in 1:length(knots_hinge)
            setif!(Xo_next, idx_or_nothing(pre.X_outcome_length_CURRENT_section,  c), D_curr[c])
            setif!(Xo_next, idx_or_nothing(pre.X_outcome_length_PREVIOUS_section, c), D_prev[c])
            setif!(Xt_next, idx_or_nothing(pre.X_trans_tweet_lag_length_CURRENT_section,  c), D_curr[c])
            setif!(Xt_next, idx_or_nothing(pre.X_trans_tweet_lag_length_PREVIOUS_section, c), D_prev[c])
            setif!(Xr_next, idx_or_nothing(pre.X_trans_retweet_lag_length_CURRENT_section,  c), D_curr[c])
            setif!(Xr_next, idx_or_nothing(pre.X_trans_retweet_lag_length_PREVIOUS_section, c), D_prev[c])
        end
        for i in 1:length(knots_hinge), j in 1:length(knots_hinge)
            setif!(Xo_next, idx2_or_nothing(pre.X_outcome_length_inter_curr_prev, i, j), D_curr[i]*D_prev[j])
            setif!(Xt_next, idx2_or_nothing(pre.X_trans_tweet_lag_log_length_inter_curr_prev, i, j), D_curr[i]*D_prev[j])
            setif!(Xr_next, idx2_or_nothing(pre.X_trans_retweet_lag_log_length_inter_curr_prev, i, j), D_curr[i]*D_prev[j])
        end
        for i in 1:length(knots_hinge)
            setif!(Xo_next, pre.X_outcome_log_length_inter_curr_prev_0[i], D_curr[i] .* log_len_prev)
            setif!(Xo_next, pre.X_outcome_log_length_inter_curr_0_prev[i], log_len_curr .* D_prev[i])
            setif!(Xt_next, pre.X_trans_tweet_lag_log_length_inter_curr_prev_0[i], D_curr[i] .* log_len_prev)
            setif!(Xt_next, pre.X_trans_tweet_lag_log_length_inter_curr_0_prev[i], log_len_curr .* D_curr[i])
            setif!(Xr_next, pre.X_trans_retweet_lag_log_length_inter_curr_prev_0[i], D_curr[i] .* log_len_prev)
            setif!(Xr_next, pre.X_trans_retweet_lag_log_length_inter_curr_0_prev[i], log_len_curr .* D_curr[i])
        end
    end

    Xo_next[pre.X_outcome_log_average_like_count_CURRENT_chain]   = log1p(st_next.cur_avg_like_outcome)
    Xo_next[pre.X_outcome_log_average_like_count_PREVIOUS_chain]  = log1p(st_next.prev_avg_like_outcome)
    Xt_next[pre.X_trans_tweet_lag_log_average_like_count_CURRENT_chain]  = log1p(st_next.cur_avg_like_transition)
    Xt_next[pre.X_trans_tweet_lag_log_average_like_count_PREVIOUS_chain] = log1p(st_next.prev_avg_like_transition)
    Xr_next[pre.X_trans_retweet_lag_log_average_like_count_CURRENT_chain]  = log1p(st_next.cur_avg_like_transition)
    Xr_next[pre.X_trans_retweet_lag_log_average_like_count_PREVIOUS_chain] = log1p(st_next.prev_avg_like_transition)

    Xo_next[pre.X_outcome_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain] = log1p(st_next.retweet_avg_char_last[pre.Y_log_retweet_popularity])
    Xo_next[pre.X_outcome_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain] = log1p(st_next.retweet_avg_char_last[pre.Y_log_retweeted_username_follower_count])
    Xo_next[pre.X_outcome_lag_average_similarity_score_past_14d_of_RETWEET_chain] = (st_next.retweet_avg_char_last[pre.Y_similarity_score_past_14d])
    Xo_next[pre.X_outcome_lag_average_bio_similarity_of_RETWEET_chain]            = (st_next.retweet_avg_char_last[pre.Y_bio_similarity])
    Xo_next[pre.X_outcome_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain] = log1p(st_next.retweet_avg_char_last[pre.Y_log_follower_ratio_retweeted_user_focal_user])
    Xo_next[pre.X_outcome_lag_average_trend_intensity_of_RETWEET_chain]           = (st_next.retweet_avg_char_last[pre.Y_trend_intensity])
    Xo_next[pre.X_outcome_lag_log_average_word_count_of_RETWEET_chain]            = log1p(st_next.retweet_avg_char_last[pre.Y_log_word_count])
    Xo_next[pre.X_outcome_lag_log_average_overlap_count_edges_of_RETWEET_chain]            = log1p(st_next.retweet_avg_char_last[pre.Y_log_overlap_count_edges])

    
    setif!(Xo_next, pre.X_outcome_log_length_CURRENT_x_average_like_count_PREV,log_len_curr * Xo_next[pre.X_outcome_log_average_like_count_PREVIOUS_chain])

    Xt_next[pre.X_trans_tweet_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain] = log1p(st_next.retweet_avg_char_last[pre.Y_log_retweet_popularity])
    Xt_next[pre.X_trans_tweet_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain] = log1p(st_next.retweet_avg_char_last[pre.Y_log_retweeted_username_follower_count])
    Xt_next[pre.X_trans_tweet_lag_average_similarity_score_past_14d_of_RETWEET_chain] = (st_next.retweet_avg_char_last[pre.Y_similarity_score_past_14d])
    Xt_next[pre.X_trans_tweet_lag_average_bio_similarity_of_RETWEET_chain]            = (st_next.retweet_avg_char_last[pre.Y_bio_similarity])
    Xt_next[pre.X_trans_tweet_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain] = log1p(st_next.retweet_avg_char_last[pre.Y_log_follower_ratio_retweeted_user_focal_user])
    Xt_next[pre.X_trans_tweet_lag_average_trend_intensity_of_RETWEET_chain]           = (st_next.retweet_avg_char_last[pre.Y_trend_intensity])
    Xt_next[pre.X_trans_tweet_lag_log_average_word_count_of_RETWEET_chain]            = log1p(st_next.retweet_avg_char_last[pre.Y_log_word_count])
    Xt_next[pre.X_trans_tweet_lag_log_average_overlap_count_edges_of_RETWEET_chain]            = log1p(st_next.retweet_avg_char_last[pre.Y_log_overlap_count_edges])

    Xr_next[pre.X_trans_retweet_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain] = log1p(st_next.retweet_avg_char_last[pre.Y_log_retweet_popularity])
    Xr_next[pre.X_trans_retweet_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain] = log1p(st_next.retweet_avg_char_last[pre.Y_log_retweeted_username_follower_count])
    Xr_next[pre.X_trans_retweet_lag_average_similarity_score_past_14d_of_RETWEET_chain] = (st_next.retweet_avg_char_last[pre.Y_similarity_score_past_14d])
    Xr_next[pre.X_trans_retweet_lag_average_bio_similarity_of_RETWEET_chain]            = (st_next.retweet_avg_char_last[pre.Y_bio_similarity])
    Xr_next[pre.X_trans_retweet_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain] = log1p(st_next.retweet_avg_char_last[pre.Y_log_follower_ratio_retweeted_user_focal_user])
    Xr_next[pre.X_trans_retweet_lag_average_trend_intensity_of_RETWEET_chain]           = (st_next.retweet_avg_char_last[pre.Y_trend_intensity])
    Xr_next[pre.X_trans_retweet_lag_log_average_word_count_of_RETWEET_chain]            = log1p(st_next.retweet_avg_char_last[pre.Y_log_word_count])
    Xr_next[pre.X_trans_retweet_lag_log_average_overlap_count_edges_of_RETWEET_chain]            = log1p(st_next.retweet_avg_char_last[pre.Y_log_overlap_count_edges])

    # (5) Recompute for t+1
    Ey_next, At_next, Ar_next = build_kernels_and_Ey_for_row(Xo_next, Xt_next, Xr_next, β, σ, αt, αr)
    # Sensitivity only: use post-action transition covariates.
    pnext = (action == 0) ? (p' * At_next)' : (p' * Ar_next)'

    # (6) Child
    child = PrefixNode(node.t + 1, pnext, st_next, Xo_next, Xt_next, Xr_next, Ey_next, At_next, Ar_next)
    child.ey_if_tweet_from_parent = (action == 0) ? EY_if_tweet_at_t : NaN
    node.children[action] = child
    return child
end


function make_root_node!(
    data, pre, simcache, draws, idx, i, first_abs, sequence::Vector{Int}
)::PrefixNode
    Xo1  = zeros(Float64, data.k_outcome)
    Xt1  = zeros(Float64, data.k_transition_tweet)
    Xr1  = zeros(Float64, data.k_transition_retweet)
    Yr1  = zeros(Float64, data.k_retweet_char)

    Xo1 .= @view data.X_outcome_flat[first_abs, :]
    Xt1 .= @view data.X_transition_tweet_flat[first_abs, :]
    Xr1 .= @view data.X_transition_retweet_flat[first_abs, :]
    Yr1 .= @view data.Y_retweet_flat[first_abs, :]

    # Intentionally retained as requested: shared-root initialization is unchanged.
    a1 = sequence[1]
    st0 = RollingState(
        0,
        max(round(Int, exp(Xo1[pre.X_outcome_log_length_PREVIOUS_chain]) - 1), 0),
        a1,
        0.0,
        (a1 == 0 ? 1 : 0),
        0.0,
        expm1(Xo1[pre.X_outcome_log_average_like_count_PREVIOUS_chain]),
        expm1(Xt1[pre.X_trans_tweet_lag_log_average_like_count_CURRENT_chain]),
        expm1(Xt1[pre.X_trans_tweet_lag_log_average_like_count_PREVIOUS_chain]),
        zeros(Float64, data.k_retweet_char),
        (a1 == 1 ? 1 : 0),
        (a1 == 0 ? begin
            v = zeros(Float64, data.k_retweet_char)
            v[pre.Y_log_likes]                      = expm1(Xo1[pre.X_outcome_log_average_like_count_PREVIOUS_chain])
            v[pre.Y_log_retweet_popularity]         = expm1(Xo1[pre.X_outcome_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain])
            v[pre.Y_log_retweeted_username_follower_count] = expm1(Xo1[pre.X_outcome_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain])
            v[pre.Y_similarity_score_past_14d]      = Xo1[pre.X_outcome_lag_average_similarity_score_past_14d_of_RETWEET_chain]
            v[pre.Y_bio_similarity] = Xo1[pre.X_outcome_lag_average_bio_similarity_of_RETWEET_chain]
            v[pre.Y_log_follower_ratio_retweeted_user_focal_user] = expm1(Xo1[pre.X_outcome_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain])
            v[pre.Y_trend_intensity] = Xo1[pre.X_outcome_lag_average_trend_intensity_of_RETWEET_chain]
            v[pre.Y_log_word_count] = expm1(Xo1[pre.X_outcome_lag_log_average_word_count_of_RETWEET_chain])
            v[pre.Y_log_overlap_count_edges] = expm1(Xo1[pre.X_outcome_lag_log_average_overlap_count_edges_of_RETWEET_chain])
            v
        end : copy(Yr1))
    )

    αt  = @views draws[:alpha_tweet][idx, :, :, :]
    αr  = @views draws[:alpha_retweet][idx, :, :, :]
    β   = @views draws[:beta][idx, :, :]
    σ   = @views draws[:sigma_y][idx, :]

    Ey1, At1, Ar1 = build_kernels_and_Ey_for_row(Xo1, Xt1, Xr1, β, σ, αt, αr)
    lg1 = data.lg1_flat[first_abs]; lg2 = data.lg2_flat[first_abs]
    p1  = SVector{4,Float64}(_uniform_prior_over_range(lg1, lg2, Float64))

    return PrefixNode(1, p1, st0, Xo1, Xt1, Xr1, Ey1, At1, Ar1)
end

function evaluate_sequences_with_prefix_reuse!(
    sequences::Vector{Vector{Int}},
    seq_ids::Vector{Int},
    data, pre, simcache,
    draws, idx, i, first_abs;
    logger::Union{Nothing,OutcomeLogger}=nothing,
    draw_id::Int=1,
    start_id::Int=1,
    pp::Union{Nothing,ProgressPing}=nothing,
    retweet_override::NamedTuple=NamedTuple(),
    force_positive = true
)
    @assert length(sequences) == length(seq_ids)
    Tlen = length(sequences[1])

    root = make_root_node!(data, pre, simcache, draws, idx, i, first_abs, sequences[1])

    αt = view(draws[:alpha_tweet],   idx, :, :, :)
    αr = view(draws[:alpha_retweet], idx, :, :, :)
    β  = view(draws[:beta],          idx, :, :)
    σ  = view(draws[:sigma_y],       idx, :)
    μR = view(draws[:mu_R],          idx, :, :)

    cache = Dict{UInt64,PrefixNode}(UInt64(1) => root)
    EY_if_tweet_all = Vector{Vector{Float64}}(undef, length(sequences))
    step = 0

    for (sidx, seq) in enumerate(sequences)
        seq_id = seq_ids[sidx]
        @assert length(seq) == Tlen "All sequences in a bucket must share the same length"

        key = UInt64(1)  # sentinel encodes prefix length, including leading zeros
        node = root
        EY_row = Vector{Float64}(undef, Tlen)

        @inbounds for t in 1:Tlen
            bit = seq[t]
            @assert bit == 0 || bit == 1 "Treatment sequences must be binary"
            @assert t <= 63 "UInt64 prefix key supports at most 63 actions"
            key = (key << 1) | UInt64(bit)

            child = get(cache, key, nothing)
            if child === nothing
                child = extend_prefix!(node, bit, data, pre, αt, αr, β, σ, μR, data.k_retweet_char;
                                       retweet_override=retweet_override,force_positive=force_positive)
                cache[key] = child
            end
            node = child

            if seq[t] == 0
                EY_row[t] = node.ey_if_tweet_from_parent
                logger !== nothing && log_tweet_outcome!(logger, seq_id, draw_id, start_id, t, EY_row[t])
            else
                EY_row[t] = 0.0
            end
            step += 1
            pp === nothing || maybe_ping!(pp, step)
        end
        EY_if_tweet_all[sidx] = EY_row
    end

    return EY_if_tweet_all
end


############################
# Logger merge (thread-safe)
############################
@inline function merge_loggers!(dest::OutcomeLogger, src::OutcomeLogger)
    isempty(src.t) && return dest
    append!(dest.sequence_id, src.sequence_id)
    append!(dest.draw_id,     src.draw_id)
    append!(dest.start_id,    src.start_id)
    append!(dest.t,           src.t)
    append!(dest.outcome,     src.outcome)
    return dest
end


function compute_distribution_additive_estimated_treatment_effects(
    draws, df, data, sequences;
    burn::Int,
    n_draws::Int,
    seed::Int,
    n_mc::Int=100, n_iter::Int=0,
    pre, simcache,
    use_rb::Bool=true,
    n_sample_starts::Int,
    avg_over_starts::Bool,
    shared_logger::Union{Nothing,OutcomeLogger}=nothing,
    seq_ids::Vector{Int},
    retweet_override::NamedTuple=NamedTuple(),
    force_positive = true
)
    @assert length(sequences) == length(seq_ids)

    idxs_by_len = Dict{Int, Vector{Int}}()
    for (j, s) in enumerate(sequences)
        push!(get!(idxs_by_len, length(s), Int[]), j)
    end
    isempty(idxs_by_len) && return shared_logger === nothing ? OutcomeLogger() : shared_logger

    eligible        = simcache.eligible
    eligible_ranges = simcache.eligible_ranges
    max_starts      = simcache.max_starts
    n_elig          = length(eligible)
    if n_elig == 0
        return shared_logger === nothing ? OutcomeLogger() : shared_logger
    end

    @assert haskey(draws, :beta)
    n_total = size(draws[:beta], 1)
    n_total == 0 && return (shared_logger === nothing ? OutcomeLogger() : shared_logger)

    @assert 0 <= burn < n_total "burn must leave at least one posterior draw"
    n_take = min(n_draws, n_total - burn)
    rng = MersenneTwister(seed)
    selected = StatsBase.sample(rng, burn+1:n_total, n_take; replace=false, ordered=true)

    println("Processing $n_take draws over $n_elig eligible users ...")
    chunk_logs = Vector{OutcomeLogger}(undef, n_take)

    Threads.@threads for d in 1:n_take
        idx = selected[d]
        tlogger = OutcomeLogger()

        @inbounds for el = 1:n_elig
            i  = eligible[el]
            ir = eligible_ranges[el]
            ms = max_starts[el]

            rngd = MersenneTwister(hash((seed, idx, el)))
            starts = avg_over_starts ? (1:ms) :
                     StatsBase.sample(rngd, 1:ms, min(n_sample_starts, ms); replace=false, ordered=true)

            for start_rel in starts
                first_abs = ir[1] + (start_rel - 1)
                for L in sort!(collect(keys(idxs_by_len)))
                    idxsL    = idxs_by_len[L]
                    seqsL    = [sequences[j] for j in idxsL]
                    seqidsL  = [seq_ids[j]   for j in idxsL]

                    evaluate_sequences_with_prefix_reuse!(
                        seqsL, seqidsL,
                        data, pre, simcache,
                        draws, idx, i, first_abs;
                        logger=tlogger, draw_id=idx, start_id=start_rel,
                        pp=nothing,
                        retweet_override=retweet_override,
                        force_positive=force_positive
                    )
                end
            end
            GC.gc()
        end

        chunk_logs[d] = tlogger
    end

    if shared_logger !== nothing
        for tlog in chunk_logs
            merge_loggers!(shared_logger, tlog)
        end
        return shared_logger
    else
        merged = OutcomeLogger()
        for tlog in chunk_logs
            merge_loggers!(merged, tlog)
        end
        return merged
    end
end
function run_analysis_distribution(ckpt_dir::AbstractString, draws, df, data, sequences, seq_ids;
    seqdf=nothing,
    burn::Int=4000,
    n_draws::Int=500,
    n_iter=15000,
    light_save::Bool=true,
    sim_iterations::Int=100,
    seed::Int=42, use_rae_blackwellize::Bool=true,
    avg_over_starts::Bool=false, n_sample_starts::Int=10,
    # outputs
    log_zeros::Bool=true,
    outdir::AbstractString = pwd(),
    csv_name::AbstractString  = "tweet_counterfactuals.csv",
    xlsx_name::AbstractString = "tweet_counterfactuals_summary.xlsx",
    bin_name::AbstractString  = "tweet_counterfactuals.parquet",
    ci_alpha::Float64 = 0.05,
    save_csv::Bool = true,
    save_xlsx::Bool = true,
    save_bin::Bool = true,
    chunk_size::Int = 500,
    seq_meta::Union{Nothing,DataFrame}=nothing,
    results_df_fn::Function=_default_results_df_fn,
    retweet_override::NamedTuple=NamedTuple(),
    force_positive = true
)
    println("="^80, "\nStarting Simulation (streamed draws)\n", "="^80, "\n", "="^60)
    Random.seed!(seed)
    isdir(ckpt_dir) || mkpath(ckpt_dir)

    pre = build_index_cache(data.outcome_cols, data.trans_tweet_cols,
                            data.trans_retweet_cols, data.Y_retweet_flat_cols)

    Lmax = maximum(length.(sequences))
    simcache = build_sim_cache(df, data, ones(Int, Lmax); pre=pre)

    shared_logger = log_zeros ? OutcomeLogger() : nothing

    merged_logger = compute_distribution_additive_estimated_treatment_effects(
        draws, df, data, sequences;
        burn=burn, n_draws=n_draws, seed=seed,
        n_mc=sim_iterations, n_iter=n_iter,
        pre=pre, simcache=simcache,
        use_rb=use_rae_blackwellize,
        n_sample_starts=n_sample_starts,
        avg_over_starts=avg_over_starts,
        shared_logger=shared_logger,
        seq_ids=seq_ids,
        retweet_override=retweet_override,
        force_positive=force_positive
    )

    if merged_logger !== nothing
        isdir(outdir) || mkpath(outdir)
        xlsx_path = joinpath(outdir, xlsx_name)
        bin_path  = joinpath(outdir, bin_name)
        save_xlsx && write_zero_stats_xlsx(merged_logger, xlsx_path; seq_meta=seqdf)
        save_bin  && save_logger_bin(merged_logger, bin_path)
        @info "Wrote outputs" xlsx_path bin_path
    end
    return merged_logger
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

function compare_draws_chunked(draws, df, iter;
                               ckpt_dir,
                               true_params=Dict(), var_count=3, normalization_cols=Dict(),all_draws=false,chunk_size,
                               beta_spec=nothing,
                               gamma_tweet_spec=nothing,
                               gamma_retweet_spec=nothing,
                               alpha_tweet_spec=nothing,
                               alpha_retweet_spec=nothing)
    if all_draws 
        draws = load_all_draws(ckpt_dir; include_current=draws)
    else
        iter = chunk_size
        burn = 0
    end
    compare_draws(draws, df, iter;
                  true_params=true_params, var_count=var_count,
                  normalization_cols=normalization_cols,
                  beta_spec=beta_spec,
                  gamma_tweet_spec=gamma_tweet_spec,
                  gamma_retweet_spec=gamma_retweet_spec,
                  alpha_tweet_spec=alpha_tweet_spec,
                  alpha_retweet_spec=alpha_retweet_spec)
end

# Helper: apply transform when spec is present; otherwise identity + column indices
@inline function _maybe_transform_full_then_slice(block::AbstractMatrix,
                                                  spec::Union{NormBlockSpec,Nothing},
                                                  var_count::Union{Nothing,Int},
                                                  do_invert::Bool)
    if spec !== nothing && do_invert
        # Uses your existing implementation (expects a Matrix)
        return _transform_full_then_slice(block, spec, var_count, do_invert)
    else
        p = size(block, 2)
        idx = var_count === nothing ? collect(1:p) : collect(1:min(p, var_count))
        return block, idx
    end
end

function compare_draws(
    draws, df, iter;
    burn::Int=1,
    true_params::Dict=Dict(),
    var_count::Union{Nothing,Int}=nothing,
    normalization_cols::Dict=Dict(),
    beta_spec::Union{NormBlockSpec,Nothing}=nothing,
    gamma_tweet_spec::Union{NormBlockSpec,Nothing}=nothing,
    gamma_retweet_spec::Union{NormBlockSpec,Nothing}=nothing,
    alpha_tweet_spec::Union{NormBlockSpec,Nothing}=nothing,
    alpha_retweet_spec::Union{NormBlockSpec,Nothing}=nothing
)
    println("\nParameter Recovery Analysis\n" * "="^80)

    # Validate burn/iter against any array's iteration length
    n_iter_total = maximum(size(A,1) for A in values(draws) if A isa AbstractArray)
    @assert 1 ≤ burn < iter ≤ n_iter_total "burn/iter must satisfy 1 ≤ burn < iter ≤ $n_iter_total"
    sel = (burn+1):iter
    do_invert = !isempty(normalization_cols)

    get_stats(samples::AbstractVector{<:Real}, true_value::Real) = begin
        m = mean(samples)
        lo, hi = quantile(samples, (0.025, 0.975))
        (m, lo, hi, lo <= true_value <= hi, m - true_value)
    end

    # Skip heavy RE arrays; compare everything else
    skip_keys = Set(k for k in keys(draws) if occursin("effects", String(k)))

    # Map specs by key
    spec_of = Dict(
        :beta           => beta_spec,
        :gamma_tweet    => gamma_tweet_spec,
        :gamma_retweet  => gamma_retweet_spec,
        :alpha_tweet    => alpha_tweet_spec,
        :alpha_retweet  => alpha_retweet_spec
    )

    group_summary = Dict{Symbol,Tuple{Float64,Float64}}()

    for (key, arr_any) in draws
        key in skip_keys && continue
        arr = arr_any::AbstractArray
        nd  = ndims(arr)

        println("\n" * "="^80)
        println(uppercase(String(key)), " PARAMETERS")
        println("="^80)
        @printf("%-22s %-10s %-25s %-10s %-10s\n",
                "Parameter", "True", "Estimated [95% CI]", "Coverage", "Bias")
        println("-"^80)

        covs = Float64[]; abias = Float64[]

        # Cases by dimensionality:
        # 1D: (#iter,)          -> scalar series
        # 2D: (#iter, P)        -> P predictors (no group dim)
        # 3D: (#iter, G, P)     -> group + predictors
        # 4D: (#iter, G1, G2, P)-> two groups + predictors
        if nd == 1
            # e.g., sigma_y_c_t over iterations (rare to compare to truths; we still print)
            vals = @view arr[sel]
            true_val = try
                tp = true_params[String(key)]
                tp isa Number ? tp : 0.0
            catch
                0.0
            end
            m, lo, hi, covered, bias = get_stats(vals, true_val)
            @printf("%-22s %-10.4f %-25s %-10s %-10.4f\n",
                    string(key), true_val,
                    "$(round(m, digits=4)) [$(round(lo, digits=4)), $(round(hi, digits=4))]",
                    covered ? "✓" : "✗", bias)
            push!(covs, covered); push!(abias, abs(bias))

        elseif nd == 2
            # predictors axis last
            block = @view arr[sel, :]
            spec  = get(spec_of, key, nothing)
            blockT, idxs = _maybe_transform_full_then_slice(block, spec, var_count, do_invert)
            for j in idxs
                true_val = try
                    tp = true_params[String(key)]
                    tp isa AbstractArray ? tp[j] : 0.0
                catch; 0.0; end
                samples = @view blockT[:, j]
                m, lo, hi, covered, bias = get_stats(samples, true_val)
                @printf("%-22s %-10.4f %-25s %-10s %-10.4f\n",
                        "$(key)[$(j-1)]", true_val,
                        "$(round(m, digits=4)) [$(round(lo, digits=4)), $(round(hi, digits=4))]",
                        covered ? "✓" : "✗", bias)
                push!(covs, covered); push!(abias, abs(bias))
            end

        elseif nd == 3
            # e.g., beta/gamma_*: (#iter, G, P)
            G, P = size(arr, 2), size(arr, 3)
            spec = get(spec_of, key, nothing)
            for g in 1:G
                block = @view arr[sel, g, :]
                block2d = reshape(block, length(sel), P)  # ensure Matrix
                blockT, idxs = _maybe_transform_full_then_slice(block2d, spec, var_count, do_invert)
                for j in idxs
                    true_val = try
                        tp = true_params[String(key)]
                        tp isa AbstractArray ? tp[g, j] : 0.0
                    catch; 0.0; end
                    samples = @view blockT[:, j]
                    m, lo, hi, covered, bias = get_stats(samples, true_val)
                    @printf("%-22s %-10.4f %-25s %-10s %-10.4f\n",
                            "$(key)[$(g-1),$(j-1)]", true_val,
                            "$(round(m, digits=4)) [$(round(lo, digits=4)), $(round(hi, digits=4))]",
                            covered ? "✓" : "✗", bias)
                    push!(covs, covered); push!(abias, abs(bias))
                end
            end

        elseif nd == 4
            # e.g., alpha_*: (#iter, G1, G2, P)
            G1, G2, P = size(arr, 2), size(arr, 3), size(arr, 4)
            spec = get(spec_of, key, nothing)
            for g1 in 1:G1, g2 in 1:G2
                block = @view arr[sel, g1, g2, :]
                block2d = reshape(block, length(sel), P)
                blockT, idxs = _maybe_transform_full_then_slice(block2d, spec, var_count, do_invert)
                for j in idxs
                    true_val = try
                        tp = true_params[String(key)]
                        tp isa AbstractArray ? tp[g1, g2, j] : 0.0
                    catch; 0.0; end
                    samples = @view blockT[:, j]
                    m, lo, hi, covered, bias = get_stats(samples, true_val)
                    @printf("%-22s %-10.4f %-25s %-10s %-10.4f\n",
                            "$(key)[$(g1-1)→$(g2-1),$(j-1)]", true_val,
                            "$(round(m, digits=4)) [$(round(lo, digits=4)), $(round(hi, digits=4))]",
                            covered ? "✓" : "✗", bias)
                    push!(covs, covered); push!(abias, abs(bias))
                end
            end

        else
            @warn "Skipping key $key with unsupported ndims=$nd"
            continue
        end

        println("-"^80)
        @printf("%s SUMMARY: Coverage Rate: %.1f%%, Mean |Bias|: %.4f\n",
                uppercase(String(key)), mean(covs)*100, mean(abias))
        group_summary[key] = (mean(covs)*100, mean(abias))
    end

    println("\n" * "="^80)
    println("OVERALL PARAMETER RECOVERY SUMMARY\n" * "="^80)
    @printf("%-25s %-15s %-15s\n", "Parameter Group", "Coverage Rate", "Mean |Bias|")
    println("-"^80)

    all_cov = Float64[]; all_abs = Float64[]
    for (key, (cov, ab)) in group_summary
        @printf("%-25s %-15.1f %-15.4f\n", String(key), cov, ab)
        push!(all_cov, cov/100); push!(all_abs, ab)
    end
    println("-"^80)
    @printf("%-25s %-15.1f%% %-15.4f\n", "OVERALL", mean(all_cov)*100, mean(all_abs))
end


checkpoint_file(dir::AbstractString, iter::Integer) =
    joinpath(dir, "checkpoint_iter_$(iter).jld2")


checkpoint_metafile(dir::AbstractString, iter::Integer) =
    joinpath(dir, "checkpoint_meta_iter_$(iter).jld2")


# Helper: remove older checkpoint files matching a pattern with a single (\d+) capture
function _cleanup_pattern!(checkpoint_dir::AbstractString, pat::Regex;
                           current_iter::Int, keep_last::Int)
    isdir(checkpoint_dir) || return
    files = Tuple{String,Int}[]
    for f in readdir(checkpoint_dir)
        if (m = match(pat, f)) !== nothing
            it = parse(Int, m.captures[1])
            it <= current_iter && push!(files, (joinpath(checkpoint_dir,f), it))
        end
    end
    sort!(files, by = x -> x[2], rev = true)
    for (fp, _) in files[keep_last+1:(end)]
        try rm(fp); catch; end
    end
    return
end

# Main: call helper for all of your checkpoint artifact patterns
function cleanup_old_checkpoints(checkpoint_dir::AbstractString;
                                 current_iter::Int,
                                 keep_last::Int = 1)
    # List any additional patterns here; each must capture the iteration with (\d+)
    patterns = Regex[
        r"checkpoint_meta_iter(\d+)\.jld2$",
    ]
    for pat in patterns
        _cleanup_pattern!(checkpoint_dir, pat; current_iter=current_iter, keep_last=keep_last)
    end
    patterns = Regex[
        r"s_i_t_tweet_effects_chunk(\d+)\.jld2$",
        r"s_i_t_retweet_effects_chunk(\d+)\.jld2$",
        r"w_i_t_tweet_effects_chunk(\d+)\.jld2$",
        r"w_i_t_retweet_effects_chunk(\d+)\.jld2$",
        r"y_i_t_effects_chunk(\d+)\.jld2$",
        r"y_c_t_effects_chunk(\d+)\.jld2$",
    ]

    for pat in patterns
        _cleanup_pattern!(joinpath(checkpoint_dir, "draw_chunks"), pat; current_iter=current_iter, keep_last=keep_last)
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
# Given iteration s and chunk_size, returns row index in [1, chunk_size]
row_for(s, chunk_size) = ((s - 1) % chunk_size) + 1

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
    # 1) Metadata (small)
    meta_path = joinpath(ckpt_dir, "checkpoint_meta_iter$(iter).jld2")
    mkpath(dirname(meta_path))
    ckpt = GibbsCheckpoint(iter, nothing, g_star, adap, adap_re,
                           conv_hist, times, base_seed,
                           start_time, elapsed)
    @save meta_path ckpt chunk_num chunk_size

    # 2) Draws (only the filled rows of this chunk)
    filled = row_for(iter, chunk_size)
    chunk_dir = joinpath(ckpt_dir, "draw_chunks")
    mkpath(chunk_dir)
    for (k, arr) in draws
        fname = joinpath(chunk_dir, "$(k)_chunk$(chunk_num).jld2")
        Aview = _front_slice(arr, filled)
        JLD2.jldopen(fname, "w"; compress=true) do f
            f[String(k)] = Aview
        end
    end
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
    necessary_keys = [:alpha_tweet, :alpha_retweet, :beta, :sigma_y, :mu_R,
                      :sigma_y_c_t, :sigma_y_i_t,
                      :sigma_s_i_t_tweet, :sigma_s_i_t_retweet]
    files = readdir(chunk_dir; join=true)
    bykey = Dict{Symbol, Vector{String}}()
    for f in files
        base = basename(f)
        occursin("_chunk", base) || continue
        key = Symbol(split(base, "_chunk")[1])
        if light && !(key in necessary_keys)
            continue   # skip if not necessary
        end
        push!(get!(bykey, key, String[]), f)
    end

    all = Dict{Symbol,Any}()
    for (k, flist) in bykey
        parts = Vector{Array}()
        for f in sort(flist)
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
        draws = load_all_draws(ckpt_dir)
    else
        iter = min(chunk_size,iter)
        burn = 0
    end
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
            tv = try
                if haskey(true_sym, par)
                    true_val = true_sym[par]
                    if true_val isa AbstractArray  > 0
                        getindex(true_val,(1))
                    elseif true_val isa Number  == 0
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
            stats_df   = summarystats(chains)       # ChainDataFrame
        
            # Each column is a Vector{Float64} of length 1
            mcse_val      = stats_df[:,:mcse][1]
            ess_bulk_val  = stats_df[:,:ess_bulk][1]
            ess_tail_val  = stats_df[:,:ess_tail][1]
            rhat_val      = stats_df[:,:rhat][1]
            
            push!(all_summary_rows, (; name=String(par), index=idx_str,
                                      true_val=tv,mean=μ, sd=σ, q2_5=qlo, q97_5=qhi,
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
            
                # Each column is a Vector{Float64} of length 1
                mcse_val      = stats_df[:,:mcse]
                ess_bulk_val  = stats_df[:,:ess_bulk]
                ess_tail_val  = stats_df[:,:ess_tail]
                rhat_val      = stats_df[:,:rhat]
                
                push!(all_summary_rows, (; name=String(par), index=idx_str,
                                          true_val=tv,mean=μ, sd=σ, q2_5=qlo, q97_5=qhi,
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

    if !force_recompute && isfile(filepath)
        @load filepath data  # loads variable named `data` into scope
        return data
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
    
    return (alpha_tweet = alpha_tweet_init,
            alpha_retweet = alpha_retweet_init,
            beta = beta_init,
            gamma_tweet = gamma_tweet_init,
            gamma_retweet = gamma_retweet_init,
            sigma_y = sigma_y_init,
            sigma_y_i_t = 0.2,
            sigma_y_c_t = 0.1,
            sigma_w_i_t_tweet = 0.2,
            sigma_w_i_t_retweet = 0.05,
            sigma_s_i_t_tweet = fill(0.05, n_G-1),
            sigma_s_i_t_retweet = fill(0.1, n_G-1),
            sigma_y_S0 = sigma_y_S0)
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
    # tmp3 := α * x  (3×p * p)
    mul!(tmp3, α, x)  # fills length-3 vector
    logitk = (target_g < 3) ? (tmp3[target_g+1] + s_eff[target_g+1]) : 0.0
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
    @assert length(mask) == nrow(df)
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
    s_i_t_tweet_effects_curr::Matrix{Float64}, s_i_t_retweet_effects_curr::Matrix{Float64};
    rngs = nothing
)
    @inbounds begin
        if rngs === nothing
            rngs = [Random.MersenneTwister(0xC0FFEE + tid) for tid in 1:(2*Threads.nthreads())]
        end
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
                rngs[Threads.threadid()]
            )
        end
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
            s_tweet   =  s_i_t_tweet_effects[iit, :]
            s_ret     =  s_i_t_retweet_effects[iit, :]
            
            # helper: log posterior for one candidate
            @inline function logpost(candidate::Int)
                lp = 0.0

                # Outcome (only when W==0, as in your code)
                if data.W_flat[t_abs] == 0
                    xout = data.X_outcome_flat[t_abs, :]
                    μ = dot(xout, beta_draw[candidate+1, :]) + y_c_t + y_i_t
                    σ2 = sigma_y_draw[candidate+1]^2
                    d  = data.Y_flat[t_abs] - μ
                    lp += -0.5 * (d*d/σ2 + LOG2PI + log(σ2))
                end

                # Transition from previous (if not first period)
                if t_rel > 1
                    prev_g = g_star_flat[t_abs - 1]
                    prev_w = data.W_flat[t_abs - 1]
                    if prev_w == 0
                        α  =  alpha_tweet_draw[prev_g+1, :, :]
                        xt =  data.X_transition_tweet_flat[t_abs, :]
                        se = s_tweet
                    else
                        α  =  alpha_retweet_draw[prev_g+1, :, :]
                        xt =  data.X_transition_retweet_flat[t_abs, :]
                        se = s_ret
                    end
                    lp += transition_ll!(tmp3, α, xt, se, candidate)

                    # Treatment assignment likelihood
                    if prev_w == 0
                        xtw = data.X_treatment_tweet_flat[t_abs, :]
                        lin = dot(xtw, gamma_tweet_draw[candidate+1, :]) + w_t_tweet
                    else
                        xtr =  data.X_treatment_retweet_flat[t_abs, :]
                        lin = dot(xtr,  gamma_retweet_draw[candidate+1, :]) + w_t_ret
                    end
                    lp += probit_loglik(data.W_flat[t_abs], lin)
                end

                # Transition to next (if not last period)
                if t_rel < range_length
                    next_g = g_star_flat[t_abs + 1]
                    curr_w = data.W_flat[t_abs]
                    if curr_w == 0
                        α  =  alpha_tweet_draw[candidate+1, :, :]
                        xt =  data.X_transition_tweet_flat[t_abs + 1, :]
                        se = s_tweet
                    else
                        α  =  alpha_retweet_draw[candidate+1, :, :]
                        xt =  data.X_transition_retweet_flat[t_abs + 1, :]
                        se = s_ret
                    end
                    # Probability of transitioning TO next_g from candidate
                    mul!(tmp3, α, xt)
                    logitk = (next_g < 3) ? (tmp3[next_g+1] + se[next_g+1]) : 0.0
                    lse    = logsumexp3_with_base0(tmp3)
                    lp += (logitk - lse)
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
function mala_block_update_with_re!(X::AbstractMatrix{Float64}, y::AbstractVector{Int},
                                    current_coefs::AbstractMatrix{Float64},
                                    s_effects::AbstractMatrix{Float64},
                                    info::AdaptationInfo; rng::AbstractRNG)

    K1, p = size(current_coefs)

    # --- gradient & logpost at current ---
    ll_cur_ref = Ref(0.0)
    G = zeros(K1, p)
    multinomial_ll_grad_with_re!(X, y, current_coefs, s_effects, ll_cur_ref, G)
    ll_cur = ll_cur_ref[]

    # Gaussian priors
    @inbounds for j in 1:p, k in 1:K1
        σ2 = (j==1 ? _σ2_int : _σ2_slp)
        θ  = current_coefs[k,j]
        ll_cur += -0.5*(θ*θ)/σ2
        G[k,j]  += -(θ/σ2)
    end

    # --- diagonal preconditioner ---
    M = diag_preconditioner(X, current_coefs, s_effects)   # K1×p
    ϵ = mala_eps!(info)  # bounded, initialized if needed

    # --- forward proposal: θ' = θ + (ϵ^2/2) M⊙G + ϵ sqrt(M)⊙z ---
    Z = similar(current_coefs); randn!(rng, Z)
    θ  = current_coefs

    # sqrtM = sqrt.(M)
    # drift = (ϵ^2/2.0) .* (M .* G)
    MALA_GAIN = 2.0
    sqrtM = sqrt.(MALA_GAIN .* M)
    drift = (ϵ^2/2.0) .* (MALA_GAIN .* M .* G)
    # ---- NEW: drift clipping (trust region)
    c = 1.0  # max drift = c × noise-scale per element
    @inbounds for j in 1:p, k in 1:K1
        max_step = c * ϵ * sqrtM[k,j]
        d = drift[k,j]
        if d >  max_step; drift[k,j] =  max_step
        elseif d < -max_step; drift[k,j] = -max_step
        end
    end
    
    θ_prop = θ .+ drift .+ ϵ .* (sqrtM .* Z)
    
    # clamp logits to avoid extreme rows
    @inbounds for j in 1:p, k in 1:K1
        θ_prop[k,j] = clamp(θ_prop[k,j], -12.0, 12.0)
    end

    # --- logpost at proposal & reverse gradient ---
    ll_prop_ref = Ref(0.0)
    Gp = zeros(K1, p)
    multinomial_ll_grad_with_re!(X, y, θ_prop, s_effects, ll_prop_ref, Gp)
    ll_prop = ll_prop_ref[]
    @inbounds for j in 1:p, k in 1:K1
        σ2 = (j==1 ? _σ2_int : _σ2_slp)
        θv = θ_prop[k,j]
        ll_prop += -0.5*(θv*θv)/σ2
        Gp[k,j]  += -(θv/σ2)
    end

    # --- MH correction terms ---
    μ_f = θ .+ drift
    μ_b = θ_prop .+ (ϵ^2/2.0) .* (M .* Gp)

    @inline function log_q(x, μ)
        s = 0.0
        @inbounds for j in 1:p, k in 1:K1
            v = ϵ^2 * M[k,j]
            d = x[k,j] - μ[k,j]
            s += -0.5*(d*d)/v - 0.5*log(2π*v)
        end
        return s
    end
    log_q_f = log_q(θ_prop, μ_f)
    log_q_b = log_q(θ,     μ_b)

    log_ratio = (ll_prop - ll_cur) + (log_q_b - log_q_f)
    acc_prob  = isfinite(log_ratio) ? min(1.0, exp(log_ratio)) : 0.0
    accepted  = rand(rng) < acc_prob

    θ_out  = accepted ? θ_prop : θ
    ll_out = accepted ? ll_prop : ll_cur

    # --- bookkeeping + adaptation ---
    update_adaptation_re!(info, accepted, ll_out)   # keeps rolling acceptance_rate
    mala_adapt!(info, accepted; a_star=0.574)       # Robbins–Monro on logeps
    _ = rescue_eps!(info)
    return θ_out, ll_out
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

            σ² = mean(sigma_y_current[g_star_flat[obs_indices] .+ 1] .^ 2)
            precision_lik = n_obs / σ²
            precision_prior = 1.0 / sigma_y_i_t_current^2
            precision_post = precision_lik + precision_prior

            μ_post = sum(residuals) / precision_post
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

            σ² = mean(sigma_y_current[g_star_flat[obs_indices] .+ 1] .^ 2)
            precision_lik = n_obs / σ²
            precision_prior = 1.0 / sigma_y_c_t_current^2
            precision_post = precision_lik + precision_prior

            μ_post = sum(residuals) / precision_post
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
            t == 1 && continue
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
            if ok && all(isfinite.(β))
                # if still large, redraw once with bigger λ
                if maximum(abs.(β)) > BETA_ABS_CLAMP
                    β2, ok2 = safe_ridge_normal_draw(Xg, rez; lambda=lam * LAMBDA_MULT_IF_LARGE)
                    if ok2 && all(isfinite.(β2))
                        β = β2
                    end
                end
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
function update_sigma_y_c_t!(y_c_t_effects::Vector{Float64})
    effects_clean = y_c_t_effects[isfinite.(y_c_t_effects)]
    if length(effects_clean) == 0
        return 0.1
    end
    
    a, b = 4.0, 1.0
    a_post = max(a + length(effects_clean) / 2, 0.1)
    b_post = max(b + sum(effects_clean.^2) / 2, 0.1)
    
    result = sqrt(rand(InverseGamma(a_post, b_post)))
    return clamp(result, 0.01, 10.0)
end

function update_sigma_y_i_t!(y_i_t_effects::Vector{Float64})
    effects_clean = y_i_t_effects[isfinite.(y_i_t_effects)]
    if length(effects_clean) == 0
        return 0.1
    end
    
    a, b = 4.0, 1.0
    a_post = max(a + length(effects_clean) / 2, 0.1)
    b_post = max(b + sum(effects_clean.^2) / 2, 0.1)
    
    result = sqrt(rand(InverseGamma(a_post, b_post)))
    return clamp(result, 0.01, 10.0)
end

function update_sigma_w_i_t!(w_i_t_effects::Vector{Float64})
    # Clean the effects first - remove NaN and Inf values
    w_i_t_effects_clean = w_i_t_effects[isfinite.(w_i_t_effects)]
    
    if length(w_i_t_effects_clean) == 0
        return 0.1  # Default value if no valid effects
    end
    
    a, b = 4.0, 1.0
    a_post = a + length(w_i_t_effects_clean) / 2
    b_post = b + sum(w_i_t_effects_clean.^2) / 2
    
    # Ensure parameters are valid and positive
    a_post = max(a_post, 0.1)
    b_post = max(b_post, 0.1)
    
    result = sqrt(rand(InverseGamma(a_post, b_post)))
    return clamp(result, 0.01, 10.0)  # Keep in reasonable bounds
end

function update_sigma_s_i_t!(s_i_t_effects::Matrix{Float64})
    n_categories = size(s_i_t_effects, 2)
    sigmas = zeros(n_categories)
    
    for k in 1:n_categories
        effects_k = s_i_t_effects[:, k]
        a, b = 2.0, 1.0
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
    p12 = preds[1] >= preds[3] ? (1,3) : (3,1)
    p34 = preds[2] >= preds[4] ? (2,4) : (4,2)
    return [p12[1], p12[2], p34[1], p34[2]]
end
const BASE  = 4                       # baseline destination (class 4)
const CROSS = [3,4,1,2]               # cross-pair flip: (1,2) <-> (3,4)
const STDN  = Normal()

@inline Φ(z) = cdf(STDN, z)


# Compose permutations in "indexing" convention: rows_new = rows_old[P, :]
@inline _cross_compose(P::Vector{Int}) = _CROSS[P]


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
 
    p12 = preds[1] >= preds[3] ? (1,3) : (3,1)
    p34 = preds[2] >= preds[4] ? (2,4) : (4,2)
    return [p12[1], p12[2], p34[1], p34[2]]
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
    mask = (df.W_t_1 .== 1)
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
const BASE = 4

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
                                      auto_cleanup=true)  # New parameter
    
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
        data = get_data(df, ckpt_dir; true_params=true_params)

        # normalization blocks if needed
        if normalize
            normalization_cols = data.normalization_cols
            mask_outcome      = df.W_t .== 0
            mask_control_from = df.W_t_1 .== 0
            mask_treat_from   = df.W_t_1 .== 1

            β_cols  = normalization_cols[:beta_cols]
            γt_cols = normalization_cols[:gamma_tweet_cols]
            γr_cols = normalization_cols[:gamma_retweet_cols]
            αt_cols = normalization_cols[:alpha_tweet_cols]
            αr_cols = normalization_cols[:alpha_retweet_cols]

            β_stats  = normalize_variables!(data.X_outcome_flat,           data.outcome_cols,       β_cols;  mask=mask_outcome)
            γt_stats = normalize_variables!(data.X_treatment_tweet_flat,   data.treat_tweet_cols,   γt_cols; mask=mask_control_from)
            γr_stats = normalize_variables!(data.X_treatment_retweet_flat, data.treat_retweet_cols, γr_cols; mask=mask_treat_from)
            αt_stats = normalize_variables!(data.X_transition_tweet_flat,  data.trans_tweet_cols,   αt_cols; mask=mask_control_from)
            αr_stats = normalize_variables!(data.X_transition_retweet_flat,data.trans_retweet_cols, αr_cols; mask=mask_treat_from)

            beta_block_spec         = make_norm_block_spec(data.outcome_cols,        :X_intercept, β_cols,  β_stats)
            gamma_tweet_block_spec  = make_norm_block_spec(data.treat_tweet_cols,    :X_intercept, γt_cols, γt_stats)
            gamma_retweet_block_spec= make_norm_block_spec(data.treat_retweet_cols,  :X_intercept, γr_cols, γr_stats)
            alpha_tweet_block_spec  = make_norm_block_spec(data.trans_tweet_cols,    :X_intercept, αt_cols, αt_stats)
            alpha_retweet_block_spec= make_norm_block_spec(data.trans_retweet_cols,  :X_intercept, αr_cols, αr_stats)

            beta_x_ref = zeros(Float64, length(data.outcome_cols))
            make_beta_xref_from_data(data)
            gamma_x_ref = zeros(Float64, length(data.treat_retweet_cols))
            make_gamma_xref_from_data(data,df)


        end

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
        data = get_data(df, ckpt_dir; true_params=true_params)

        # normalization blocks if needed
        if normalize
            normalization_cols = data.normalization_cols
            mask_outcome      = df.W_t .== 0
            mask_control_from = df.W_t_1 .== 0
            mask_treat_from   = df.W_t_1 .== 1

            β_cols  = normalization_cols[:beta_cols]
            γt_cols = normalization_cols[:gamma_tweet_cols]
            γr_cols = normalization_cols[:gamma_retweet_cols]
            αt_cols = normalization_cols[:alpha_tweet_cols]
            αr_cols = normalization_cols[:alpha_retweet_cols]

            β_stats  = normalize_variables!(data.X_outcome_flat,           data.outcome_cols,       β_cols;  mask=mask_outcome)
            γt_stats = normalize_variables!(data.X_treatment_tweet_flat,   data.treat_tweet_cols,   γt_cols; mask=mask_control_from)
            γr_stats = normalize_variables!(data.X_treatment_retweet_flat, data.treat_retweet_cols, γr_cols; mask=mask_treat_from)
            αt_stats = normalize_variables!(data.X_transition_tweet_flat,  data.trans_tweet_cols,   αt_cols; mask=mask_control_from)
            αr_stats = normalize_variables!(data.X_transition_retweet_flat,data.trans_retweet_cols, αr_cols; mask=mask_treat_from)

            beta_block_spec         = make_norm_block_spec(data.outcome_cols,        :X_intercept, β_cols,  β_stats)
            gamma_tweet_block_spec  = make_norm_block_spec(data.treat_tweet_cols,    :X_intercept, γt_cols, γt_stats)
            gamma_retweet_block_spec= make_norm_block_spec(data.treat_retweet_cols,  :X_intercept, γr_cols, γr_stats)
            alpha_tweet_block_spec  = make_norm_block_spec(data.trans_tweet_cols,    :X_intercept, αt_cols, αt_stats)
            alpha_retweet_block_spec= make_norm_block_spec(data.trans_retweet_cols,  :X_intercept, αr_cols, αr_stats)
            
            beta_x_ref = zeros(Float64, length(data.outcome_cols))
            make_beta_xref_from_data(data)
            gamma_x_ref = zeros(Float64, length(data.treat_retweet_cols))
            make_gamma_xref_from_data(data,df)

        
        end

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
        for i in 1:data.n_obs
            candidates = [data.lg1_flat[i], data.lg2_flat[i]]
            if data.W_flat[i] == 0
                y_val    = data.Y_flat[i]
                y_means  = [mean(data.Y_flat[data.W_flat .== 0]) for _ in candidates]
                distances= [abs(y_val - ym) for ym in y_means]
                g_star_flat[i] = candidates[argmin(distances)]
            else
                g_star_flat[i] = rand(candidates)
            end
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
        draws[:mu_R]    = Array{Float64,3}(undef, n_iter, data.n_G, k_retweet_char)
        draws[:Sigma_R] = Array{Float64,4}(undef, n_iter, data.n_G, k_retweet_char, k_retweet_char)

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
                                    s_i_t_tweet_effects_curr, s_i_t_retweet_effects_curr)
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

        relabel_current_draw!(β_new, γ_tweet_new, γ_retweet_new, σ_new,
                              α_tweet_new, α_retweet_new,
                              s_i_t_tweet_effects_new, s_i_t_retweet_effects_new,
                              μ_R_new, Σ_R_new,g_star_flat,data,beta_x_ref,gamma_x_ref;intercept_based=false)

        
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

            if !isempty(normalization_cols)
                if display_results
                    compare_draws(draws, df, s; #ckpt_dir=ckpt_dir,
                        true_params=true_params, var_count=rows_to_print,#chunk_size=chunk_size,
                        normalization_cols=normalization_cols,
                        beta_spec=beta_block_spec,
                        gamma_tweet_spec=gamma_tweet_block_spec,
                        gamma_retweet_spec=gamma_retweet_block_spec,
                        alpha_tweet_spec=alpha_tweet_block_spec,
                        alpha_retweet_spec=alpha_retweet_block_spec)
                end
                write_draw_summaries_chunked(ckpt_dir, draws, s;
                    burn=burn, normalization_cols=normalization_cols,
                    true_params=true_params, n_G=n_G,concise=true,all_draws = false, chunk_size=chunk_size,
                    beta_spec=beta_block_spec,
                    gamma_tweet_spec=gamma_tweet_block_spec,
                    gamma_retweet_spec=gamma_retweet_block_spec,
                    alpha_tweet_spec=alpha_tweet_block_spec,
                    alpha_retweet_spec=alpha_retweet_block_spec)
            else
                if display_results
                    compare_draws_chunked(draws, df, s; ckpt_dir=ckpt_dir,chunk_size=chunk_size,
                        true_params=true_params, var_count=rows_to_print)
                end
                write_draw_summaries_chunked(ckpt_dir, draws, s;
                    burn=burn, true_params=true_params, n_G=n_G, chunk_size=chunk_size,concise=true,all_draws = false)
            end
        end

       # checkpoint & rotate chunk
        if s == burn
            freeze_mala!(adaptation_dict)   # stop adapting eps per block
            # mark warmup done too, if you want that distinction
            for (_, info) in adaptation_dict
                info.misc[:warmup_done] = true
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
            cleanup_old_checkpoints(ckpt_dir,current_iter=s,keep_last=3)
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

    if !isempty(normalization_cols)
        write_draw_summaries_chunked(ckpt_dir, draws, n_iter;
            burn=burn, normalization_cols=normalization_cols,
            true_params=true_params, n_G=n_G,chunk_size=chunk_size, concise=true,all_draws = true,
            beta_spec=beta_block_spec,
            gamma_tweet_spec=gamma_tweet_block_spec,
            gamma_retweet_spec=gamma_retweet_block_spec,
            alpha_tweet_spec=alpha_tweet_block_spec,
            alpha_retweet_spec=alpha_retweet_block_spec)
    else
        write_draw_summaries_chunked(ckpt_dir, draws, n_iter;
            burn=burn, true_params=true_params, n_G=n_G, chunk_size=chunk_size,concise=true,all_draws = true)
    end
    cleanup_old_checkpoints(ckpt_dir,current_iter=n_iter,keep_last=3)
    
    println("----------\n Sampling finished – results in $(ckpt_dir)")
    return draws, g_star_flat, data, convergence_history
end


############################
# RAW-LOGGING VARIANT (no overwrites)
############################

# ---------------------------------
# 1. Logger that keeps raw outcomes
# ---------------------------------
mutable struct OutcomeLoggerRaw
    sequence_id::Vector{Int}
    draw_id::Vector{Int}
    start_id::Vector{Int}
    t::Vector{Int}
    outcome::Vector{Float64}        # floored (or whatever you use in state)
    raw_outcome::Vector{Float64}    # unfloored (can be < 0)
end

OutcomeLoggerRaw() = OutcomeLoggerRaw(Int[], Int[], Int[], Int[], Float64[], Float64[])

@inline function log_tweet_outcome_raw!(
    logger::OutcomeLoggerRaw,
    sequence_id::Int,
    draw_id::Int,
    start_id::Int,
    t::Int,
    outcome::Float64,
    raw_outcome::Float64
)
    push!(logger.sequence_id, sequence_id)
    push!(logger.draw_id,     draw_id)
    push!(logger.start_id,    start_id)
    push!(logger.t,           t)
    push!(logger.outcome,     outcome)
    push!(logger.raw_outcome, raw_outcome)
    return nothing
end

function reset_logger_raw!(logger::OutcomeLoggerRaw)
    empty!(logger.sequence_id)
    empty!(logger.draw_id)
    empty!(logger.start_id)
    empty!(logger.t)
    empty!(logger.outcome)
    empty!(logger.raw_outcome)
    return logger
end

@inline function merge_loggers_raw!(dest::OutcomeLoggerRaw, src::OutcomeLoggerRaw)
    isempty(src.t) && return dest
    append!(dest.sequence_id, src.sequence_id)
    append!(dest.draw_id,     src.draw_id)
    append!(dest.start_id,    src.start_id)
    append!(dest.t,           src.t)
    append!(dest.outcome,     src.outcome)
    append!(dest.raw_outcome, src.raw_outcome)
    return dest
end

# Turn logger → DataFrame
logger_df_raw(logger::OutcomeLoggerRaw) = DataFrame(;
    sequence_id = logger.sequence_id,
    draw_id     = logger.draw_id,
    start_id    = logger.start_id,
    t           = logger.t,
    outcome     = logger.outcome,
    raw_outcome = logger.raw_outcome,
    copycols=false
)

# Parquet writer for raw logger
function save_logger_bin_raw(logger::OutcomeLoggerRaw, path::AbstractString)
    df = logger_df_raw(logger)
    ppath = endswith(path, ".parquet") ? path : path * ".parquet"
    Parquet.write_parquet(ppath, df; compression_codec=:zstd)
    return ppath
end

# CSV writer (if you want it)
function save_logger_csv_raw(logger::OutcomeLoggerRaw, path::AbstractString)
    open(path, "w") do io
        println(io, "sequence_id,draw_id,start_id,t,outcome,raw_outcome")
        n = length(logger.t)
        @inbounds for i in 1:n
            @printf(io, "%d,%d,%d,%d,%.17g,%.17g\n",
                    logger.sequence_id[i], logger.draw_id[i], logger.start_id[i],
                    logger.t[i], logger.outcome[i], logger.raw_outcome[i])
        end
    end
    return path
end

# Per-zero summary based on floored outcome (like original)
function summarize_zero_outcomes_raw(logger::OutcomeLoggerRaw; alpha::Float64=0.05)
    G = Dict{Tuple{Int,Int}, Vector{Float64}}()
    nrows = length(logger.t)
    @inbounds for k in 1:nrows
        key = (logger.sequence_id[k], logger.t[k])
        push!(get!(G, key, Float64[]), logger.outcome[k])  # use floored outcome for CI
    end

    K = collect(keys(G)); sort!(K)
    n = length(K)

    seq_id  = Vector{Int}(undef, n)
    t_vec   = Vector{Int}(undef, n)
    n_vec   = Vector{Int}(undef, n)
    mean_v  = Vector{Float64}(undef, n)
    lo_v    = Vector{Float64}(undef, n)
    hi_v    = Vector{Float64}(undef, n)

    qlo = alpha/2; qhi = 1 - alpha/2
    @inbounds for (i,(sid, tt)) in enumerate(K)
        vals = G[(sid, tt)]
        seq_id[i] = sid
        t_vec[i]  = tt
        n_vec[i]  = length(vals)
        mean_v[i] = mean(vals)
        lo_v[i]   = quantile(vals, qlo)
        hi_v[i]   = quantile(vals, qhi)
    end

    return (sequence_id = seq_id, t = t_vec, n = n_vec,
            mean = mean_v, ci_lo = lo_v, ci_hi = hi_v)
end

function write_zero_stats_xlsx_raw(logger::OutcomeLoggerRaw, xlsx_path::AbstractString;
                                   alpha::Float64=0.05,
                                   sheet::AbstractString="per_zero_stats_raw",
                                   seq_meta::Union{Nothing,DataFrame}=nothing)

    stats = summarize_zero_outcomes_raw(logger; alpha=alpha)
    stats_df = DataFrame(stats)
    return write_zero_stats_xlsx_raw(stats_df, xlsx_path; sheet=sheet, seq_meta=seq_meta)
end

function write_zero_stats_xlsx_raw(stats_df::DataFrame, xlsx_path::AbstractString;
                                   sheet::AbstractString="per_zero_stats_raw",
                                   seq_meta::Union{Nothing,DataFrame}=nothing)
    if seq_meta !== nothing
        seq_lookup = _sequence_lookup_from_meta(seq_meta)  # your original helper
        stats_df   = leftjoin(stats_df, seq_lookup; on=:sequence_id)
    end

    base = [:sequence_id, :t, :n, :mean, :ci_lo, :ci_hi]
    extra = (:sequence ∈ names(stats_df)) ? [:sequence] : Symbol[]
    cols = vcat(base, extra)

    XLSX.openxlsx(xlsx_path, mode="w") do xf
        XLSX.addsheet!(xf, sheet)
        ws = xf[sheet]
        for (j, h) in enumerate(string.(cols))
            XLSX.setdata!(ws, 1, j, h)
        end
        for i in 1:nrow(stats_df)
            XLSX.setdata!(ws, i+1, 1, stats_df.sequence_id[i])
            XLSX.setdata!(ws, i+1, 2, stats_df.t[i])
            XLSX.setdata!(ws, i+1, 3, stats_df.n[i])
            XLSX.setdata!(ws, i+1, 4, stats_df.mean[i])
            XLSX.setdata!(ws, i+1, 5, stats_df.ci_lo[i])
            XLSX.setdata!(ws, i+1, 6, stats_df.ci_hi[i])
            if !isempty(extra)
                XLSX.setdata!(ws, i+1, 7, stats_df.sequence[i])
            end
        end
    end
    return xlsx_path
end

# ---------------------------------
# 2. PrefixNode variant with raw E[Y]
# ---------------------------------
mutable struct PrefixNodeRaw
    t::Int
    p::SVector{4,Float64}
    state::RollingState
    Xo_row::Vector{Float64}
    Xt_row::Vector{Float64}
    Xr_row::Vector{Float64}
    Ey_t::SVector{4,Float64}
    At_t::SMatrix{4,4,Float64}
    Ar_t::SMatrix{4,4,Float64}
    children::Dict{Int,PrefixNodeRaw}
    ey_if_tweet_from_parent::Float64     # floored (if force_positive)
    ey_if_tweet_from_parent_raw::Float64 # unfloored
end

PrefixNodeRaw(t,p,state,Xo_row,Xt_row,Xr_row,Ey_t,At_t,Ar_t) =
    PrefixNodeRaw(t,p,state,Xo_row,Xt_row,Xr_row,Ey_t,At_t,Ar_t,
                  Dict{Int,PrefixNodeRaw}(), NaN, NaN)

# ---------------------------------
# 3. extend_prefix_raw! (core logic)
# ---------------------------------
function extend_prefix_raw!(
    node::PrefixNodeRaw, action::Int,
    data, pre,
    αt, αr, β, σ, mu_R, k_R::Int;
    retweet_override::NamedTuple=NamedTuple(),
    force_positive::Bool=true
)
    # aliases (pre-t)
    p    = node.p
    Ey_t = node.Ey_t
    At_t = node.At_t
    Ar_t = node.Ar_t
    st   = node.state

    # (1) Outcome at t if tweet – provisional EY_t_prov uses floored dot(p, Ey_t)
    EY_t_prov = _expected_raw_likes(max(dot(p, Ey_t), 0.0), node.Xo_row, pre)

    EY_if_tweet_at_t_raw  = 0.0
    EY_if_tweet_at_t      = 0.0

    if action == 0
        Xo_t_if_tweet = copy(node.Xo_row)

        len_curr_if_tweet = (st.last_action != 0) ? 1 : (st.len_curr + 1)
        len_prev_if_tweet = (st.last_action != 0) ? st.len_curr : st.len_prev
        llc = log1p(len_curr_if_tweet)
        llp = log1p(len_prev_if_tweet)

        Xo_t_if_tweet[pre.X_outcome_log_length_CURRENT_chain]  = llc
        Xo_t_if_tweet[pre.X_outcome_log_length_PREVIOUS_chain] = llp

        setif!(Xo_t_if_tweet, pre.X_outcome_log_length_CURRENT_chain_sq,            llc^2)
        setif!(Xo_t_if_tweet, pre.X_outcome_log_length_PREVIOUS_chain_sq,           llp^2)
        setif!(Xo_t_if_tweet, pre.X_outcome_log_length_CURRENT_x_length_PREV,       llc*llp)
        setif!(Xo_t_if_tweet, pre.X_outcome_log_length_CURRENT_sq_x_length_PREV,    (llc^2)*llp)
        setif!(Xo_t_if_tweet, pre.X_outcome_log_length_CURRENT_x_length_PREV_sq,    llc*(llp^2))
        setif!(Xo_t_if_tweet, pre.X_outcome_log_length_CURRENT_sq_x_length_PREV_sq, (llc^2)*(llp^2))
        setif!(Xo_t_if_tweet, pre.X_outcome_not_first_tweet_of_chain, (llc > 1) && (action == 0))

        let knots_hinge = [1,2,3,4,8,16]
            D_curr = (c->max(0.0, llc - log1p(c))).(knots_hinge)
            D_prev = (c->max(0.0, llp - log1p(c))).(knots_hinge)
            for c in 1:length(knots_hinge)
                setif!(Xo_t_if_tweet, idx_or_nothing(pre.X_outcome_length_CURRENT_section,  c), D_curr[c])
                setif!(Xo_t_if_tweet, idx_or_nothing(pre.X_outcome_length_PREVIOUS_section, c), D_prev[c])
            end
            for i in 1:length(knots_hinge), j in 1:length(knots_hinge)
                setif!(Xo_t_if_tweet,
                       idx2_or_nothing(pre.X_outcome_length_inter_curr_prev, i, j),
                       D_curr[i]*D_prev[j])
            end
            for i in 1:length(knots_hinge)
                idx = pre.X_outcome_log_length_inter_curr_prev_0[i]
                idx === nothing || setif!(Xo_t_if_tweet, idx, D_curr[i] .* llp)
                idx = pre.X_outcome_log_length_inter_curr_0_prev[i]
                idx === nothing || setif!(Xo_t_if_tweet, idx, llc .* D_prev[i])
            end
        end

        if st.last_action == 0
            new_sum = st.sum_like + EY_t_prov     # uses floored EY_t_prov
            new_len = st.chain_len_tweet + 1
            cur_avg_if_tweet  = new_sum / new_len
            prev_avg_if_tweet = st.prev_avg_like_outcome
        else
            cur_avg_if_tweet  = EY_t_prov
            prev_avg_if_tweet = st.retweet_avg_char_last[pre.Y_log_likes]
        end
        Xo_t_if_tweet[pre.X_outcome_log_average_like_count_CURRENT_chain]  = log1p(cur_avg_if_tweet)
        Xo_t_if_tweet[pre.X_outcome_log_average_like_count_PREVIOUS_chain] = log1p(prev_avg_if_tweet)
        setif!(Xo_t_if_tweet, pre.X_outcome_log_length_CURRENT_x_average_like_count_PREV,
               llc * Xo_t_if_tweet[pre.X_outcome_log_average_like_count_PREVIOUS_chain])

        μ1 = dot(Xo_t_if_tweet, @view β[1, :]);  μ2 = dot(Xo_t_if_tweet, @view β[2, :])
        μ3 = dot(Xo_t_if_tweet, @view β[3, :]);  μ4 = dot(Xo_t_if_tweet, @view β[4, :])
        Ey1 = expm1(μ1 + 0.5*σ[1]^2); Ey2 = expm1(μ2 + 0.5*σ[2]^2)
        Ey3 = expm1(μ3 + 0.5*σ[3]^2); Ey4 = expm1(μ4 + 0.5*σ[4]^2)

        EY_if_tweet_at_t_raw = (p[1]*Ey1 + p[2]*Ey2 + p[3]*Ey3 + p[4]*Ey4)
        EY_if_tweet_at_t     = force_positive ? max(EY_if_tweet_at_t_raw, 0.0) : EY_if_tweet_at_t_raw
    end

    # (2) Sensitivity: defer propagation until the post-action covariates are ready.

    # (3) Update rolling state
    prev_len_curr  = st.len_curr
    prev_len_prev  = st.len_prev
    prev_last_act  = st.last_action
    prev_ret_avg   = st.retweet_avg_char_last
    prev_char_sum  = st.char_sum
    prev_char_len  = st.char_chain_len

    Ey_prev = (action == 0) ? _expected_raw_likes(EY_if_tweet_at_t, Xo_t_if_tweet, pre) : 0.0

    ychar_t = nothing
    if action == 1
        ychar_t = ychar_expectation(mu_R, pre, k_R, p; override=retweet_override)
    end

    len_curr = (action != prev_last_act) ? 1 : (prev_len_curr + 1)
    len_prev = (action != prev_last_act) ? prev_len_curr : prev_len_prev

    if action != prev_last_act
        if action == 0 # 1→0
            sum_like            = Ey_prev
            chain_len_tweet     = 1
            cur_avg_like_out    = Ey_prev
            prev_avg_like_out   = prev_ret_avg[pre.Y_log_likes]
            cur_avg_like_trans  = (st.cur_avg_like_outcome > 0 ? st.cur_avg_like_outcome : Ey_prev)
            prev_avg_like_trans = st.cur_avg_like_transition
            char_sum            = zeros(Float64, k_R)
            char_chain_len      = 0
            ret_avg_char_last   = prev_ret_avg
        else           # 0→1
            sum_like            = st.sum_like
            chain_len_tweet     = st.chain_len_tweet
            cur_avg_like_out    = 0.0
            prev_avg_like_out   = st.cur_avg_like_outcome
            char_sum            = copy(prev_ret_avg)
            char_chain_len      = 1
            ret_avg_char_last   = copy(prev_ret_avg)
            cur_avg_like_trans  = ret_avg_char_last[pre.Y_log_likes]
            prev_avg_like_trans = st.cur_avg_like_transition
        end
    else
        if action == 0 # 0→0
            new_sum_like        = st.sum_like + Ey_prev
            new_chain_len       = st.chain_len_tweet + 1
            cur_avg_like_out    = new_sum_like / new_chain_len
            sum_like            = new_sum_like
            chain_len_tweet     = new_chain_len
            prev_avg_like_out   = st.prev_avg_like_outcome
            cur_avg_like_trans  = cur_avg_like_out
            prev_avg_like_trans = st.prev_avg_like_transition
            char_sum            = st.char_sum
            char_chain_len      = st.char_chain_len
            ret_avg_char_last   = prev_ret_avg
        else           # 1→1
            new_char_sum        = prev_char_sum .+ ychar_t
            new_char_len        = prev_char_len + 1
            new_char_avg        = new_char_sum ./ max(new_char_len, 1)
            sum_like            = st.sum_like
            chain_len_tweet     = st.chain_len_tweet
            cur_avg_like_out    = 0.0
            prev_avg_like_out   = st.cur_avg_like_outcome
            cur_avg_like_trans  = new_char_avg[pre.Y_log_likes]
            prev_avg_like_trans = st.prev_avg_like_transition
            char_sum            = new_char_sum
            char_chain_len      = new_char_len
            ret_avg_char_last   = new_char_avg
        end
    end

    st_next = RollingState(
        len_curr, len_prev, action,
        sum_like, chain_len_tweet,
        cur_avg_like_out, prev_avg_like_out,
        cur_avg_like_trans, prev_avg_like_trans,
        char_sum, char_chain_len, ret_avg_char_last
    )

    # (4) Build next-row designs (same as your original extend_prefix!)
    Xo_next = copy(node.Xo_row)
    Xt_next = copy(node.Xt_row)
    Xr_next = copy(node.Xr_row)

    log_len_curr = log1p(st_next.len_curr)
    log_len_prev = log1p(st_next.len_prev)

    # ... same big block as original to update Xo_next, Xt_next, Xr_next ...
    # I’ll keep it identical to your code to avoid bugs:

    Xo_next[pre.X_outcome_log_length_CURRENT_chain]  = log_len_curr
    Xo_next[pre.X_outcome_log_length_PREVIOUS_chain] = log_len_prev
    setif!(Xo_next, pre.X_outcome_log_length_CURRENT_chain_sq,            log_len_curr^2)
    setif!(Xo_next, pre.X_outcome_log_length_PREVIOUS_chain_sq,           log_len_prev^2)
    setif!(Xo_next, pre.X_outcome_log_length_CURRENT_x_length_PREV,       log_len_curr*log_len_prev)
    setif!(Xo_next, pre.X_outcome_log_length_CURRENT_sq_x_length_PREV,    (log_len_curr^2)*log_len_prev)
    setif!(Xo_next, pre.X_outcome_log_length_CURRENT_x_length_PREV_sq,    log_len_curr*(log_len_prev^2))
    setif!(Xo_next, pre.X_outcome_log_length_CURRENT_sq_x_length_PREV_sq, (log_len_curr^2)*(log_len_prev^2))

    Xt_next[pre.X_trans_tweet_lag_log_length_CURRENT_chain]  = log_len_curr
    Xt_next[pre.X_trans_tweet_lag_log_length_PREVIOUS_chain] = log_len_prev
    setif!(Xt_next, pre.X_trans_tweet_lag_log_length_CURRENT_chain_sq,            log_len_curr^2)
    setif!(Xt_next, pre.X_trans_tweet_lag_log_length_PREVIOUS_chain_sq,           log_len_prev^2)
    setif!(Xt_next, pre.X_trans_tweet_lag_log_length_CURRENT_x_length_PREV,       log_len_curr*log_len_prev)
    setif!(Xt_next, pre.X_trans_tweet_lag_log_length_CURRENT_sq_x_length_PREV,    (log_len_curr^2)*log_len_prev)
    setif!(Xt_next, pre.X_trans_tweet_lag_log_length_CURRENT_x_length_PREV_sq,    log_len_curr*(log_len_prev^2))
    setif!(Xt_next, pre.X_trans_tweet_lag_log_length_CURRENT_sq_x_length_PREV_sq, (log_len_curr^2)*(log_len_prev^2))

    Xr_next[pre.X_trans_retweet_lag_log_length_CURRENT_chain]  = log_len_curr
    Xr_next[pre.X_trans_retweet_lag_log_length_PREVIOUS_chain] = log_len_prev
    setif!(Xr_next, pre.X_trans_retweet_lag_log_length_CURRENT_chain_sq,            log_len_curr^2)
    setif!(Xr_next, pre.X_trans_retweet_lag_log_length_PREVIOUS_chain_sq,           log_len_prev^2)
    setif!(Xr_next, pre.X_trans_retweet_lag_log_length_CURRENT_x_length_PREV,       log_len_curr*log_len_prev)
    setif!(Xr_next, pre.X_trans_retweet_lag_log_length_CURRENT_sq_x_length_PREV,    (log_len_curr^2)*log_len_prev)
    setif!(Xr_next, pre.X_trans_retweet_lag_log_length_CURRENT_x_length_PREV_sq,    log_len_curr*(log_len_prev^2))
    setif!(Xr_next, pre.X_trans_retweet_lag_log_length_CURRENT_sq_x_length_PREV_sq, (log_len_curr^2)*(log_len_prev^2))

    setif!(Xo_next, pre.X_outcome_not_first_tweet_of_chain, (st_next.len_curr > 1) && (action == 0))

    let knots_hinge = [1,2,3,4,8,16]
        D_curr = (c->max(0.0, log_len_curr - log1p(c))).(knots_hinge)
        D_prev = (c->max(0.0, log_len_prev - log1p(c))).(knots_hinge)
        for c in 1:length(knots_hinge)
            setif!(Xo_next, idx_or_nothing(pre.X_outcome_length_CURRENT_section,  c), D_curr[c])
            setif!(Xo_next, idx_or_nothing(pre.X_outcome_length_PREVIOUS_section, c), D_prev[c])
            setif!(Xt_next, idx_or_nothing(pre.X_trans_tweet_lag_length_CURRENT_section,  c), D_curr[c])
            setif!(Xt_next, idx_or_nothing(pre.X_trans_tweet_lag_length_PREVIOUS_section, c), D_prev[c])
            setif!(Xr_next, idx_or_nothing(pre.X_trans_retweet_lag_length_CURRENT_section,  c), D_curr[c])
            setif!(Xr_next, idx_or_nothing(pre.X_trans_retweet_lag_length_PREVIOUS_section, c), D_prev[c])
        end
        for i in 1:length(knots_hinge), j in 1:length(knots_hinge)
            setif!(Xo_next, idx2_or_nothing(pre.X_outcome_length_inter_curr_prev, i, j), D_curr[i]*D_prev[j])
            setif!(Xt_next, idx2_or_nothing(pre.X_trans_tweet_lag_log_length_inter_curr_prev, i, j), D_curr[i]*D_prev[j])
            setif!(Xr_next, idx2_or_nothing(pre.X_trans_retweet_lag_log_length_inter_curr_prev, i, j), D_curr[i]*D_prev[j])
        end
        for i in 1:length(knots_hinge)
            setif!(Xo_next, pre.X_outcome_log_length_inter_curr_prev_0[i], D_curr[i] .* log_len_prev)
            setif!(Xo_next, pre.X_outcome_log_length_inter_curr_0_prev[i], log_len_curr .* D_prev[i])
            setif!(Xt_next, pre.X_trans_tweet_lag_log_length_inter_curr_prev_0[i], D_curr[i] .* log_len_prev)
            setif!(Xt_next, pre.X_trans_tweet_lag_log_length_inter_curr_0_prev[i], log_len_curr .* D_curr[i])
            setif!(Xr_next, pre.X_trans_retweet_lag_log_length_inter_curr_prev_0[i], D_curr[i] .* log_len_prev)
            setif!(Xr_next, pre.X_trans_retweet_lag_log_length_inter_curr_0_prev[i], log_len_curr .* D_curr[i])
        end
    end

    Xo_next[pre.X_outcome_log_average_like_count_CURRENT_chain]   = log1p(st_next.cur_avg_like_outcome)
    Xo_next[pre.X_outcome_log_average_like_count_PREVIOUS_chain]  = log1p(st_next.prev_avg_like_outcome)
    Xt_next[pre.X_trans_tweet_lag_log_average_like_count_CURRENT_chain]  = log1p(st_next.cur_avg_like_transition)
    Xt_next[pre.X_trans_tweet_lag_log_average_like_count_PREVIOUS_chain] = log1p(st_next.prev_avg_like_transition)
    Xr_next[pre.X_trans_retweet_lag_log_average_like_count_CURRENT_chain]  = log1p(st_next.cur_avg_like_transition)
    Xr_next[pre.X_trans_retweet_lag_log_average_like_count_PREVIOUS_chain] = log1p(st_next.prev_avg_like_transition)

    Xo_next[pre.X_outcome_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain] = log1p(st_next.retweet_avg_char_last[pre.Y_log_retweet_popularity])
    Xo_next[pre.X_outcome_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain] = log1p(st_next.retweet_avg_char_last[pre.Y_log_retweeted_username_follower_count])
    Xo_next[pre.X_outcome_lag_average_similarity_score_past_14d_of_RETWEET_chain] = (st_next.retweet_avg_char_last[pre.Y_similarity_score_past_14d])
    Xo_next[pre.X_outcome_lag_average_bio_similarity_of_RETWEET_chain]            = (st_next.retweet_avg_char_last[pre.Y_bio_similarity])
    Xo_next[pre.X_outcome_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain] = log1p(st_next.retweet_avg_char_last[pre.Y_log_follower_ratio_retweeted_user_focal_user])
    Xo_next[pre.X_outcome_lag_average_trend_intensity_of_RETWEET_chain]           = (st_next.retweet_avg_char_last[pre.Y_trend_intensity])
    Xo_next[pre.X_outcome_lag_log_average_word_count_of_RETWEET_chain]            = log1p(st_next.retweet_avg_char_last[pre.Y_log_word_count])
    Xo_next[pre.X_outcome_lag_log_average_overlap_count_edges_of_RETWEET_chain]   = log1p(st_next.retweet_avg_char_last[pre.Y_log_overlap_count_edges])

    setif!(Xo_next, pre.X_outcome_log_length_CURRENT_x_average_like_count_PREV,
           log_len_curr * Xo_next[pre.X_outcome_log_average_like_count_PREVIOUS_chain])

    Xt_next[pre.X_trans_tweet_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain] = log1p(st_next.retweet_avg_char_last[pre.Y_log_retweet_popularity])
    Xt_next[pre.X_trans_tweet_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain] = log1p(st_next.retweet_avg_char_last[pre.Y_log_retweeted_username_follower_count])
    Xt_next[pre.X_trans_tweet_lag_average_similarity_score_past_14d_of_RETWEET_chain] = (st_next.retweet_avg_char_last[pre.Y_similarity_score_past_14d])
    Xt_next[pre.X_trans_tweet_lag_average_bio_similarity_of_RETWEET_chain]            = (st_next.retweet_avg_char_last[pre.Y_bio_similarity])
    Xt_next[pre.X_trans_tweet_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain] = log1p(st_next.retweet_avg_char_last[pre.Y_log_follower_ratio_retweeted_user_focal_user])
    Xt_next[pre.X_trans_tweet_lag_average_trend_intensity_of_RETWEET_chain]           = (st_next.retweet_avg_char_last[pre.Y_trend_intensity])
    Xt_next[pre.X_trans_tweet_lag_log_average_word_count_of_RETWEET_chain]            = log1p(st_next.retweet_avg_char_last[pre.Y_log_word_count])
    Xt_next[pre.X_trans_tweet_lag_log_average_overlap_count_edges_of_RETWEET_chain]   = log1p(st_next.retweet_avg_char_last[pre.Y_log_overlap_count_edges])

    Xr_next[pre.X_trans_retweet_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain] = log1p(st_next.retweet_avg_char_last[pre.Y_log_retweet_popularity])
    Xr_next[pre.X_trans_retweet_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain] = log1p(st_next.retweet_avg_char_last[pre.Y_log_retweeted_username_follower_count])
    Xr_next[pre.X_trans_retweet_lag_average_similarity_score_past_14d_of_RETWEET_chain] = (st_next.retweet_avg_char_last[pre.Y_similarity_score_past_14d])
    Xr_next[pre.X_trans_retweet_lag_average_bio_similarity_of_RETWEET_chain]            = (st_next.retweet_avg_char_last[pre.Y_bio_similarity])
    Xr_next[pre.X_trans_retweet_lag_log_average_follower_ratio_retweeted_user_focal_user_of_RETWEET_chain] = log1p(st_next.retweet_avg_char_last[pre.Y_log_follower_ratio_retweeted_user_focal_user])
    Xr_next[pre.X_trans_retweet_lag_average_trend_intensity_of_RETWEET_chain]           = (st_next.retweet_avg_char_last[pre.Y_trend_intensity])
    Xr_next[pre.X_trans_retweet_lag_log_average_word_count_of_RETWEET_chain]            = log1p(st_next.retweet_avg_char_last[pre.Y_log_word_count])
    Xr_next[pre.X_trans_retweet_lag_log_average_overlap_count_edges_of_RETWEET_chain]   = log1p(st_next.retweet_avg_char_last[pre.Y_log_overlap_count_edges])

    # (5) Recompute for t+1
    Ey_next, At_next, Ar_next = build_kernels_and_Ey_for_row(Xo_next, Xt_next, Xr_next, β, σ, αt, αr)
    # Sensitivity only: use post-action transition covariates.
    pnext = (action == 0) ? (p' * At_next)' : (p' * Ar_next)'

    # (6) Child
    child = PrefixNodeRaw(node.t + 1, pnext, st_next, Xo_next, Xt_next, Xr_next, Ey_next, At_next, Ar_next)
    if action == 0
        child.ey_if_tweet_from_parent     = EY_if_tweet_at_t
        child.ey_if_tweet_from_parent_raw = EY_if_tweet_at_t_raw
    else
        child.ey_if_tweet_from_parent     = NaN
        child.ey_if_tweet_from_parent_raw = NaN
    end
    node.children[action] = child
    return child
end

# ---------------------------------
# 4. Root node builder (raw variant)
# ---------------------------------
# Root initialization is retained. RE realizations are supplied through coefficients.
# Each realization stays fixed across the hypothetical sequence at a start.
function make_root_node_raw!(
    data, pre, simcache, draws, idx, i, first_abs, sequence::Vector{Int}; coefficients
)::PrefixNodeRaw
    Xo1  = zeros(Float64, data.k_outcome)
    Xt1  = zeros(Float64, data.k_transition_tweet)
    Xr1  = zeros(Float64, data.k_transition_retweet)
    Yr1  = zeros(Float64, data.k_retweet_char)

    Xo1 .= @view data.X_outcome_flat[first_abs, :]
    Xt1 .= @view data.X_transition_tweet_flat[first_abs, :]
    Xr1 .= @view data.X_transition_retweet_flat[first_abs, :]
    Yr1 .= @view data.Y_retweet_flat[first_abs, :]

    # Intentionally retained as requested: shared-root initialization is unchanged.
    a1 = sequence[1]
    st0 = RollingState(
        0,
        max(round(Int, exp(Xo1[pre.X_outcome_log_length_PREVIOUS_chain]) - 1), 0),
        a1,
        0.0,
        (a1 == 0 ? 1 : 0),
        0.0,
        expm1(Xo1[pre.X_outcome_log_average_like_count_PREVIOUS_chain]),
        expm1(Xt1[pre.X_trans_tweet_lag_log_average_like_count_CURRENT_chain]),
        expm1(Xt1[pre.X_trans_tweet_lag_log_average_like_count_PREVIOUS_chain]),
        zeros(Float64, data.k_retweet_char),
        (a1 == 1 ? 1 : 0),
        (a1 == 0 ? begin
            v = zeros(Float64, data.k_retweet_char)
            v[pre.Y_log_likes]                      = expm1(Xo1[pre.X_outcome_log_average_like_count_PREVIOUS_chain])
            v[pre.Y_log_retweet_popularity]         = expm1(Xo1[pre.X_outcome_lag_log_average_ratio_retweet_popularity_of_RETWEET_chain])
            v[pre.Y_log_retweeted_username_follower_count] = expm1(Xo1[pre.X_outcome_lag_log_average_retweeted_username_follower_count_of_RETWEET_chain])
            v[pre.Y_similarity_score_past_14d]      = Xo1[pre.X_outcome_lag_average_similarity_score_past_14d_of_RETWEET_chain]
            v[pre.Y_bio_similarity] = Xo1[pre.X_outcome_lag_average_bio_similarity_of_RETWEET_chain]
            v[pre.Y_log_follower_ratio_retweeted_user_focal_user] = expm1(Xo1[pre.X_outcome_lag_log_average_follower_ratio_retweeted_user_focal_user])
            v[pre.Y_trend_intensity] = Xo1[pre.X_outcome_lag_average_trend_intensity_of_RETWEET_chain]
            v[pre.Y_log_word_count] = expm1(Xo1[pre.X_outcome_lag_log_average_word_count_of_RETWEET_chain])
            v[pre.Y_log_overlap_count_edges] = expm1(Xo1[pre.X_outcome_lag_log_average_overlap_count_edges_of_RETWEET_chain])
            v
        end : copy(Yr1))
    )

    αt, αr, β, σ = coefficients

    Ey1, At1, Ar1 = build_kernels_and_Ey_for_row(Xo1, Xt1, Xr1, β, σ, αt, αr)
    lg1 = data.lg1_flat[first_abs]; lg2 = data.lg2_flat[first_abs]
    p1  = SVector{4,Float64}(_uniform_prior_over_range(lg1, lg2, Float64))

    return PrefixNodeRaw(1, p1, st0, Xo1, Xt1, Xr1, Ey1, At1, Ar1)
end

# ---------------------------------
# 5. Sequence evaluator (raw logger)
# ---------------------------------
function evaluate_sequences_with_prefix_reuse_raw!(
    sequences::Vector{Vector{Int}},
    seq_ids::Vector{Int},
    data, pre, simcache,
    draws, idx, i, first_abs;
    logger::Union{Nothing,OutcomeLoggerRaw}=nothing,
    draw_id::Int=1,
    start_id::Int=1,
    pp::Union{Nothing,ProgressPing}=nothing,
    retweet_override::NamedTuple=NamedTuple(),
    force_positive::Bool=true,
    coefficients=nothing,
    prefix_caches=nothing,
    collect_predictions::Bool=true
)
    @assert length(sequences) == length(seq_ids)
    Tlen = length(sequences[1])

    coefficients === nothing && error("Pass the fixed-effect coefficients with zero RE offsets.")
    coeff = coefficients
    root_action = sequences[1][1]
    cache = prefix_caches === nothing ? Dict{UInt64,PrefixNodeRaw}() :
            get!(prefix_caches, root_action, Dict{UInt64,PrefixNodeRaw}())
    root = get!(cache, UInt64(1)) do
        make_root_node_raw!(data, pre, simcache, draws, idx, i, first_abs, sequences[1];
                              coefficients=coeff)
    end

    αt, αr, β, σ = coeff
    μR = view(draws[:mu_R],          idx, :, :)

    EY_if_tweet_all = collect_predictions ? Vector{Vector{Float64}}(undef, length(sequences)) : nothing
    step = 0

    for (sidx, seq) in enumerate(sequences)
        seq_id = seq_ids[sidx]
        @assert length(seq) == Tlen "All sequences in a bucket must share the same length"

        key = UInt64(1)  # sentinel encodes prefix length, including leading zeros
        node = root
        EY_row = collect_predictions ? Vector{Float64}(undef, Tlen) : nothing

        @inbounds for t in 1:Tlen
            bit = seq[t]
            @assert bit == 0 || bit == 1 "Treatment sequences must be binary"
            @assert t <= 63 "UInt64 prefix key supports at most 63 actions"
            key = (key << 1) | UInt64(bit)

            child = get(cache, key, nothing)
            if child === nothing
                child = extend_prefix_raw!(node, bit, data, pre, αt, αr, β, σ, μR, data.k_retweet_char;
                                           retweet_override=retweet_override,
                                           force_positive=force_positive)
                cache[key] = child
            end
            node = child

            if seq[t] == 0
                collect_predictions && (EY_row[t] = node.ey_if_tweet_from_parent)
                if logger !== nothing
                    log_tweet_outcome_raw!(
                        logger,
                        seq_id, draw_id, start_id, t,
                        node.ey_if_tweet_from_parent,      # floored
                        node.ey_if_tweet_from_parent_raw   # raw
                    )
                end
            else
                collect_predictions && (EY_row[t] = 0.0)
            end
            step += 1
            pp === nothing || maybe_ping!(pp, step)
        end
        collect_predictions && (EY_if_tweet_all[sidx] = EY_row)
    end

    return EY_if_tweet_all
end

# ---------------------------------
# 6. Full simulation wrapper (raw)
# ---------------------------------
const CF_ZERO_RE_INPUT_KEYS = (:beta,:alpha_tweet,:alpha_retweet,:sigma_y,:mu_R)
function cf_validate_zero_re_draws(draws,data)
    for key in CF_ZERO_RE_INPUT_KEYS
        haskey(draws,key) || error("Missing required posterior history $key")
    end
    # Fail before normalization/threaded prediction if any coefficient width is wrong.
    for (key, dim, expected) in (
        (:beta, 3, data.k_outcome),
        (:alpha_tweet, 4, data.k_transition_tweet),
        (:alpha_retweet, 4, data.k_transition_retweet),
        (:mu_R, 3, data.k_retweet_char))
        actual = size(draws[key], dim)
        actual == expected || error(
            "$key coefficient width $actual does not match design width $expected. " *
            "Use the matching estimation checkpoint and rebuild simulation data.")
    end
    n = size(draws[:beta],1) - get(draws,:cf_sigma_burn,0)
    n > 0 || error("No post-burn residual-sigma draws available")
    size(draws[:sigma_y]) == (n,data.n_G) || error("sigma_y post-burn shape mismatch")
    all(x->isfinite(x) && x>=0,draws[:sigma_y]) || error("Invalid residual sigma_y")
    return nothing
end
function cf_zero_re_coefficients(draws,idx)
    sigma_idx = idx - get(draws,:cf_sigma_burn,0)
    1 <= sigma_idx <= size(draws[:sigma_y],1) || error("Draw outside loaded sigma_y coverage")
    # One compact copy per posterior draw; reuse for all users and starts.
    # No RE offsets are added. Residual outcome sigma_y remains in the model.
    return (copy(view(draws[:alpha_tweet],idx,:,:,:)),
            copy(view(draws[:alpha_retweet],idx,:,:,:)),
            copy(view(draws[:beta],idx,:,:)),view(draws[:sigma_y],sigma_idx,:))
end

function compute_distribution_additive_estimated_treatment_effects_raw(
    draws, df, data, sequences;
    burn::Int,
    n_draws::Int,
    seed::Int,
    n_mc::Int=100, n_iter::Int=0,
    pre, simcache,
    use_rb::Bool=true,
    n_sample_starts::Int,
    avg_over_starts::Bool,
    shared_logger::Union{Nothing,OutcomeLoggerRaw}=nothing,
    seq_ids::Vector{Int},
    retweet_override::NamedTuple=NamedTuple(),
    friend_tier = nothing,
    posting_tier = nothing,
    force_positive::Bool=true,
    chunk_sink=nothing,
    draw_batch_size::Int=8,
    batch_ready=(first_d, last_d)->false,
    gc_every_batches::Int=8
)
    cf_validate_zero_re_draws(draws, data)
    burn >= get(draws, :cf_sigma_burn, 0) || error("Simulation burn precedes loaded sigma coverage; reload with the requested burn")
    @assert length(sequences) == length(seq_ids)

    idxs_by_len = Dict{Int, Vector{Int}}()
    for (j, s) in enumerate(sequences)
        push!(get!(idxs_by_len, length(s), Int[]), j)
    end
    isempty(idxs_by_len) && return shared_logger === nothing ? OutcomeLoggerRaw() : shared_logger
    
    eligible        = simcache.eligible           # Vector{Int}
    eligible_ranges = simcache.eligible_ranges    # Vector{<:AbstractRange}
    max_starts      = simcache.max_starts         # Vector{Int}

    # ------------------------------------------------------------------
    # Optional filtering by follower "tier"
    # ------------------------------------------------------------------
    friends_tiers = Dict(
        1 => (45_000,   55_000),
        2 => (90_000,  110_000),
        3 => (450_000, 550_000),
        4 => (900_000, 1_100_000),
    )
    
    if friend_tier !== nothing
        # @assert haskey(friends_tiers, friends_tier) "Invalid friends_tier: $friends_tier"
 
        haskey(friends_tiers, friend_tier) || error("Invalid friend_tier")
        low, high = friends_tiers[friend_tier]
    
        # If this is actually log-followers, either:
        #   followers = exp.(df_full.X_log_lagged_daily_followers_count)
        # or redefine (low, high) in log units.
        followers = exp.(df.X_log_lagged_daily_followers_count) .- 1
    
        mask_followers = (followers .>= low) .& (followers .< high)
    
        # author.id here should correspond to "eligible" ids
        individual_ids = unique(Int.(df[mask_followers, :individual_id]))
    
        # filter eligible + its companion arrays using the *same* mask
        elig_mask = in.(eligible, Ref(individual_ids))
    
        eligible        = eligible[elig_mask]
        eligible_ranges = eligible_ranges[elig_mask]
        max_starts      = max_starts[elig_mask]
    end

    # ------------------------------------------------------------------
    # Optional filtering by posting frequency "tier"
    # ------------------------------------------------------------------

     if posting_tier !== nothing

    freq_ids = CSV.read(joinpath(Root, "HIGH_LOW_FREQ_IDs.csv"), DataFrame)
    # if the CSV column is literally "author.id", rename it to match df:
    # rename!(freq_ids, Symbol("author.id") => :author_id)

    # one row per individual: individual_id <-> author_id
    id_map = unique(df[!, [:individual_id, :author_id]])

    freq_m = innerjoin(freq_ids, id_map, on = :author_id)

    keep = coalesce.(freq_m.high_freq_d .== posting_tier, false)
    individual_ids = Set(Int.(freq_m.individual_id[keep]))


    elig_mask = in.(eligible, Ref(individual_ids))

    elig_mask       = [e in individual_ids for e in eligible]
    eligible        = eligible[elig_mask]
    eligible_ranges = eligible_ranges[elig_mask]
    max_starts      = max_starts[elig_mask]
    end
    
    # Recompute n_elig after any filtering
    n_elig = length(eligible)
    if n_elig == 0
        return shared_logger === nothing ? OutcomeLoggerRaw() : shared_logger
    end
    
    @assert haskey(draws, :beta)
    n_total = size(draws[:beta], 1)
    n_total == 0 && return (shared_logger === nothing ? OutcomeLoggerRaw() : shared_logger)
    
    @assert 0 <= burn < n_total "burn must leave at least one posterior draw"
    n_take = min(n_draws, n_total - burn)
    rng    = MersenneTwister(seed)
    selected = StatsBase.sample(rng, burn+1:n_total, n_take; replace=false, ordered=true)
    
    buckets = [(sequences[js], seq_ids[js]) for L in sort!(collect(keys(idxs_by_len)))
               for js in (idxs_by_len[L],)]
    println("Processing $n_take draws over $n_elig eligible users (RAW logger)...")
    draw_batch_size > 0 || error("draw_batch_size must be positive")
    merged = shared_logger === nothing ? OutcomeLoggerRaw() : shared_logger
    batches_computed = 0
    for first_d in 1:draw_batch_size:n_take
        last_d = min(first_d + draw_batch_size - 1, n_take)
        if batch_ready(first_d,last_d)
            println("Reusing completed posterior draws $first_d:$last_d")
            continue
        end
        logs = Vector{OutcomeLoggerRaw}(undef,last_d-first_d+1)
        Threads.@threads for local_d in eachindex(logs)
            d = first_d + local_d - 1
            idx = selected[d]
            logger = OutcomeLoggerRaw()
            coefficients = cf_zero_re_coefficients(draws,idx)
            @inbounds for el in 1:n_elig
                i, ir, ms = eligible[el], eligible_ranges[el], max_starts[el]
                rngd = MersenneTwister(hash((seed,idx,el)))
                starts = avg_over_starts ? (1:ms) :
                    StatsBase.sample(rngd,1:ms,min(n_sample_starts,ms);replace=false,ordered=true)
                for start_rel in starts
                    first_abs = ir[1] + start_rel - 1
                    prefix_caches = Dict{Int,Dict{UInt64,PrefixNodeRaw}}()
                    for (seqsL,seqidsL) in buckets
                        evaluate_sequences_with_prefix_reuse_raw!(
                            seqsL,seqidsL,data,pre,simcache,draws,idx,i,first_abs;
                            logger=logger,draw_id=idx,start_id=start_rel,pp=nothing,
                            retweet_override=retweet_override,force_positive=force_positive,
                            coefficients=coefficients,prefix_caches=prefix_caches,
                            collect_predictions=false)
                    end
                end
            end
            logs[local_d] = logger
        end
        total = logs[1]
        for logger in @view logs[2:end]
            merge_loggers_raw!(total,logger)
        end
        empty!(logs)
        if chunk_sink === nothing
            merge_loggers_raw!(merged,total)
        else
            chunk_sink(total,first_d,last_d)
        end
        batches_computed += 1
        gc_every_batches > 0 && batches_computed % gc_every_batches == 0 && GC.gc()
    end
    return chunk_sink === nothing ? merged : nothing
end

# Persistent counterfactual checkpoint helpers. SHA input hashing streams bytes.
struct CFHashIO <: IO
    ctx::SHA.SHA2_256_CTX
end
Base.isopen(::CFHashIO) = true
Base.iswritable(::CFHashIO) = true
Base.write(io::CFHashIO, x::UInt8) = (SHA.update!(io.ctx, (x,)); 1)
function Base.unsafe_write(io::CFHashIO, p::Ptr{UInt8}, n::UInt)
    SHA.update!(io.ctx, unsafe_wrap(Vector{UInt8}, p, Int(n); own=false))
    return Int(n)
end
function cf_input_fingerprint(value)
    io = CFHashIO(SHA.SHA2_256_CTX())
    serialize(io, value)
    return bytes2hex(SHA.digest!(io.ctx))
end
function cf_atomic_serialize(path, value)
    partial = path * ".partial"
    open(partial, "w") do io
        serialize(io, value)
        flush(io)
    end
    mv(partial, path; force=true)
end
function cf_open_export_db(memory_limit, spill_dir)
    con = DuckDB.DB()
    try
        # DuckDB.jl registers Julia threads as external threads. Keep its defaults.
        DBInterface.execute(con, "SET preserve_insertion_order=true")
        quote_sql(x) = "'" * replace(x, "'" => "''") * "'"
        DBInterface.execute(con, "SET memory_limit=" * quote_sql(memory_limit))
        DBInterface.execute(con, "SET temp_directory=" * quote_sql(spill_dir))
        DBInterface.execute(con, "SELECT 1")
        return con
    catch
        DBInterface.close!(con)
        rethrow()
    end
end

function run_analysis_distribution_raw(ckpt_dir::AbstractString, draws, df, data, sequences, seq_ids;
    seqdf=nothing,
    burn::Int=4000,
    n_draws::Int=500,
    n_iter=15000,
    light_save::Bool=true,
    sim_iterations::Int=100,
    seed::Int=42, use_rae_blackwellize::Bool=true,
    avg_over_starts::Bool=false, n_sample_starts::Int=10,
    # outputs
    log_zeros::Bool=true,
    outdir::AbstractString = pwd(),
    csv_name::AbstractString  = "tweet_counterfactuals_raw.csv",
    xlsx_name::AbstractString = "tweet_counterfactuals_summary_raw.xlsx",
    bin_name::AbstractString  = "tweet_counterfactuals_raw.parquet",
    ci_alpha::Float64 = 0.05,
    save_csv::Bool = true,
    save_xlsx::Bool = true,
    save_bin::Bool = true,
    chunk_size::Int = 500,
    seq_meta::Union{Nothing,DataFrame}=nothing,
    retweet_override::NamedTuple=NamedTuple(),
    friend_tier = nothing,
    posting_tier = nothing,
    force_positive::Bool=true,
    draw_batch_size::Int=8,
    duckdb_memory_limit::String="8GB",
    checkpoint_dir::Union{Nothing,AbstractString}=nothing,
    gc_every_batches::Int=8,
)
    cf_validate_zero_re_draws(draws, data)
    burn >= get(draws, :cf_sigma_burn, 0) || error("Simulation burn precedes loaded sigma coverage; reload with the requested burn")
    draw_batch_size > 0 || error("draw_batch_size must be positive")
    gc_every_batches >= 0 || error("gc_every_batches must be nonnegative")
    println("="^80, "\nStarting RAW Simulation (all RE offsets = 0)\n", "="^80, "\n", "="^60)
    Random.seed!(seed)
    isdir(ckpt_dir) || mkpath(ckpt_dir)

    pre = build_index_cache(data.outcome_cols, data.trans_tweet_cols,
                            data.trans_retweet_cols, data.Y_retweet_flat_cols)

    Lmax = maximum(length.(sequences))
    simcache = build_sim_cache(df, data, ones(Int, Lmax); pre=pre, compute_means=false)

    # Existing in-memory interface remains available if no parquet requested.
    if !save_bin
        logger = compute_distribution_additive_estimated_treatment_effects_raw(
            draws, df, data, sequences; burn=burn, n_draws=n_draws, seed=seed,
            n_mc=sim_iterations, n_iter=n_iter, pre=pre, simcache=simcache,
            use_rb=use_rae_blackwellize, n_sample_starts=n_sample_starts,
            avg_over_starts=avg_over_starts, seq_ids=seq_ids,
            retweet_override=retweet_override, friend_tier=friend_tier,
            posting_tier=posting_tier, force_positive=force_positive,
            draw_batch_size=draw_batch_size,
            gc_every_batches=gc_every_batches)
        mkpath(outdir)
        save_xlsx && write_zero_stats_xlsx_raw(logger, joinpath(outdir,xlsx_name);
                                               seq_meta=seqdf, alpha=ci_alpha)
        return logger
    end

    mkpath(outdir)
    # Keep temporary chunks, merged output, and DuckDB spill outside OneDrive.
    scratch_root = joinpath(homedir(), "LSI_scratch")
    mkpath(scratch_root)
    # A stable directory survives exceptions and Julia restarts. Never auto-delete it.
    run_key = bytes2hex(SHA.sha256(abspath(joinpath(outdir, bin_name))))[1:16]
    tmp = checkpoint_dir === nothing ? joinpath(scratch_root, "cf_zero_re_" * run_key) : abspath(checkpoint_dir)
    mkpath(tmp)
    lock_dir = joinpath(tmp, "RUNNING.lock")
    isdir(lock_dir) && error("Checkpoint directory is in use: $lock_dir. If a previous Julia process crashed, remove only this lock directory after confirming it has stopped.")
    mkdir(lock_dir)
    con = nothing
    try
        # Preflight DuckDB BEFORE doing any expensive simulation.
        con = cf_open_export_db(duckdb_memory_limit, joinpath(tmp, "spill"))
        println("Checkpoint directory: ", tmp)
        println("Checking input fingerprint (streaming; no full input copy)...")
        tier_file = posting_tier === nothing ? nothing :
                    open(SHA.sha256, joinpath(Root, "HIGH_LOW_FREQ_IDs.csv"))
        fingerprint = cf_input_fingerprint(("cf-zero-re-v1", string(VERSION),
            burn, n_draws, seed, avg_over_starts, n_sample_starts, sequences, seq_ids,
            retweet_override, friend_tier, posting_tier, force_positive,
            draw_batch_size, get(draws, :cf_sigma_burn, 0), tier_file, data, df,
            [(k, draws[k]) for k in CF_ZERO_RE_INPUT_KEYS]))
        manifest = joinpath(tmp, "manifest.jls")
        if isfile(manifest)
            deserialize(manifest) == fingerprint || error(
                "Checkpoint inputs/settings differ. Use a NEW checkpoint_dir for this run; existing results were retained.")
        else
            isempty(filter(f->startswith(f, "chunk_"), readdir(tmp))) ||
                error("Unidentified chunks exist without a manifest; use a new checkpoint_dir")
            cf_atomic_serialize(manifest, fingerprint)
        end
        paths = String[]
        batch_ready = function(first_d, last_d)
            path = joinpath(tmp, @sprintf("chunk_%09d.parquet", first_d))
            marker = path * ".done"
            isfile(path) && isfile(marker) || return false
            record = deserialize(marker)
            record.last_d == last_d || error("Checkpoint batch range mismatch: $path")
            (filesize(path) == record.bytes && open(SHA.sha256, path) == record.sha) ||
                error("Checkpoint failed integrity check: $path. Move this chunk and its .done file aside to recompute it.")
            push!(paths, path)
            return true
        end
        sink = function(chunk, first_d, last_d)
            path = joinpath(tmp, @sprintf("chunk_%09d.parquet", first_d))
            partial = path * ".partial.parquet"
            save_logger_bin_raw(chunk, partial)
            mv(partial, path; force=true)
            cf_atomic_serialize(path * ".done", (last_d=last_d, rows=length(chunk.t),
                bytes=filesize(path), sha=open(SHA.sha256, path)))
            println("Saved zero-RE draws $first_d:$last_d ($(length(chunk.t)) rows)")
            push!(paths, path)
            return nothing
        end
        compute_distribution_additive_estimated_treatment_effects_raw(
            draws, df, data, sequences; burn=burn, n_draws=n_draws, seed=seed,
            n_mc=sim_iterations, n_iter=n_iter, pre=pre, simcache=simcache,
            use_rb=use_rae_blackwellize, n_sample_starts=n_sample_starts,
            avg_over_starts=avg_over_starts, seq_ids=seq_ids,
            retweet_override=retweet_override, friend_tier=friend_tier,
            posting_tier=posting_tier, force_positive=force_positive,
            chunk_sink=sink, draw_batch_size=draw_batch_size,
            batch_ready=batch_ready, gc_every_batches=gc_every_batches)
        isempty(paths) && error("No counterfactual draws were generated")
        sort!(paths) # completed and new batches may have been discovered in different order
        bin_path = joinpath(outdir, bin_name)
        partial_path = joinpath(tmp, "final.parquet")
        sqlquote(x) = "'" * replace(x, "'" => "''") * "'"
        list_sql = "[" * join(sqlquote.(paths), ",") * "]"
        rm(partial_path; force=true) # only incomplete merged output; retain every chunk
        export_marker = joinpath(tmp, "export.done")
        export_ok = false
        if isfile(export_marker) && isfile(bin_path)
            record = deserialize(export_marker)
            export_ok = record.path == abspath(bin_path) && record.bytes == filesize(bin_path) &&
                        record.mtime == mtime(bin_path)
        end
        if !export_ok
            # Scan the ordered chunk list with insertion-order preservation.
            # Avoid a global external sort of the entire simulation log.
            DBInterface.execute(con,
                "COPY (SELECT sequence_id, draw_id, start_id, t, outcome, raw_outcome " *
                "FROM read_parquet(" * list_sql * ")) TO " * sqlquote(partial_path) *
                " (FORMAT PARQUET, COMPRESSION ZSTD)")
            mv(partial_path, bin_path; force=true)
            cf_atomic_serialize(export_marker, (path=abspath(bin_path),
                bytes=filesize(bin_path), mtime=mtime(bin_path)))
        else
            println("Reusing completed final Parquet export")
        end
            if save_xlsx
                # One sequence/time group at a time: exact quantiles without retaining
                # the full prediction log. Same floored outcome as the legacy summary.
                relation = "read_parquet(" * sqlquote(bin_path) * ")"
                keys_df = DataFrame(DBInterface.execute(con,
                    "SELECT DISTINCT sequence_id,t FROM " * relation * " ORDER BY sequence_id,t"))
                stats = DataFrame(sequence_id=Int[], t=Int[], n=Int[],
                    mean=Float64[], ci_lo=Float64[], ci_hi=Float64[])
                for row in eachrow(keys_df)
                    vals = DataFrame(DBInterface.execute(con,
                        "SELECT outcome FROM " * relation * " WHERE sequence_id=? AND t=?",
                        (row.sequence_id, row.t))).outcome
                    push!(stats, (Int(row.sequence_id), Int(row.t), length(vals),
                        mean(vals), quantile(vals,ci_alpha/2), quantile(vals,1-ci_alpha/2)))
                end
                write_zero_stats_xlsx_raw(stats, joinpath(outdir,xlsx_name); seq_meta=seqdf)
            end
        println("Wrote counterfactual parquet: ", bin_path)
        # Intentionally do not reload the entire output into RAM.
        return bin_path
    catch
        println(stderr, "Run interrupted. Completed batches retained in: ", tmp,
                "\nRerun with the same inputs/settings to resume.")
        rethrow()
    finally
        try
            con === nothing || DBInterface.close!(con)
        finally
            rm(lock_dir; recursive=true, force=true)
        end
    end
end

# Reproduce legacy normalization statistics (including repeated entries),
# one column at a time. Do NOT mutate the original raw simulation design.
function simulation_legacy_stats(A, design_cols, norm_cols; mask)
    mu = Dict{Symbol,Float64}()
    sd = Dict{Symbol,Float64}()
    for c in unique(norm_cols)
        j = findfirst(==(c), design_cols)
        j === nothing && continue
        v = A[mask,j]
        for _ in 1:count(==(c), norm_cols)
            m, z = mean(v), std(v)
            mu[c], sd[c] = m, z
            if !(z ≈ 0)
                v .= (v .- m) ./ z
            end
        end
    end
    return StdStats(mu, sd)
end

function simulation_data_preparation(results_dir, df;light=true, burn::Int)
    all_draws = load_all_draws_for_simulation(results_dir;light=light, burn=burn)
    data = prepare_data(df; posterior_draws=all_draws, estimation_dir=results_dir)
    cf_validate_zero_re_draws(all_draws, data)
    norms = data.normalization_cols
    mask_o = df.W_t .== 0
    mask_t = df.W_t_1 .== 0
    mask_r = df.W_t_1 .== 1
    bo = simulation_legacy_stats(data.X_outcome_flat, data.outcome_cols,
                                 norms[:beta_cols]; mask=mask_o)
    at = simulation_legacy_stats(data.X_transition_tweet_flat, data.trans_tweet_cols,
                                 norms[:alpha_tweet_cols]; mask=mask_t)
    ar = simulation_legacy_stats(data.X_transition_retweet_flat, data.trans_retweet_cols,
                                 norms[:alpha_retweet_cols]; mask=mask_r)
    bs = make_norm_block_spec(data.outcome_cols, :X_intercept, norms[:beta_cols], bo)
    ts = make_norm_block_spec(data.trans_tweet_cols, :X_intercept, norms[:alpha_tweet_cols], at)
    rs = make_norm_block_spec(data.trans_retweet_cols, :X_intercept, norms[:alpha_retweet_cols], ar)
    # Gamma is not used under an imposed treatment sequence.
    for g in 1:data.n_G
        inverse_transform_block_from_stdscale!(view(all_draws[:beta], :, g, :), bs)
        for k in 1:data.n_G-1
            inverse_transform_block_from_stdscale!(view(all_draws[:alpha_tweet], :, g, k, :), ts)
            inverse_transform_block_from_stdscale!(view(all_draws[:alpha_retweet], :, g, k, :), rs)
        end
    end
    return all_draws, data
end

# Fixed coefficients retain global draw IDs. Only residual sigma_y is loaded post-burn.
# Realized RE files and all RE-scale histories are ignored.
function load_all_draws_for_simulation(ckpt_dir::String; light=true, burn::Int)
    burn >= 0 || error("burn must be nonnegative")
    chunk_dir = joinpath(ckpt_dir,"draw_chunks")
    bykey = Dict(k=>Dict{Int,String}() for k in CF_ZERO_RE_INPUT_KEYS)
    for f in readdir(chunk_dir;join=true)
        m = match(r"^(.+)_chunk(\d+)\.jld2$",basename(f))
        m === nothing && continue
        key = Symbol(m.captures[1])
        haskey(bykey,key) || continue
        number = parse(Int,m.captures[2])
        haskey(bykey[key],number) && error("Duplicate $key checkpoint chunk $number")
        bykey[key][number] = f
    end
    nums = sort!(collect(keys(bykey[:beta])))
    isempty(nums) && error("No beta checkpoints in $chunk_dir")
    nums == collect(1:last(nums)) || error("Missing beta checkpoint chunks")
    fixed_keys = (:beta,:alpha_tweet,:alpha_retweet,:mu_R)
    for key in fixed_keys
        sort!(collect(keys(bykey[key]))) == nums || error("Missing/mismatched checkpoint chunks for $key")
    end
    draws = Dict{Symbol,Any}()
    sizes = Int[]
    for key in fixed_keys
        parts = Array[]
        for (j,number) in enumerate(nums)
            part = JLD2.load(bykey[key][number],String(key))
            if key == :beta
                size(part,1)>0 || error("Empty beta chunk $number")
                push!(sizes,size(part,1))
            else
                size(part,1)==sizes[j] || error("Draw count mismatch for $key chunk $number")
            end
            push!(parts,part)
        end
        draws[key] = vcat(parts...)
        empty!(parts)
        GC.gc()
    end
    total = sum(sizes)
    burn < total || error("burn must leave at least one posterior draw")
    for key in (:sigma_y,)
        parts = Array[]
        first_draw = 1
        for (j,number) in enumerate(nums)
            last_draw = first_draw + sizes[j] - 1
            if last_draw > burn
                haskey(bykey[key],number) || error("Missing post-burn $key chunk $number")
                # Never open wholly burned chunks. A compressed boundary chunk may
                # need decompression, but retain only its post-burn rows.
                part = JLD2.load(bykey[key][number],String(key))
                size(part,1)==sizes[j] || error("Draw count mismatch for $key chunk $number")
                first_row = max(1,burn-first_draw+2)
                tail = ntuple(_->Colon(),ndims(part)-1)
                push!(parts,part[first_row:end,tail...])
                part = nothing
            end
            first_draw = last_draw + 1
        end
        draws[key] = vcat(parts...)
        empty!(parts)
        GC.gc()
    end
    draws[:cf_sigma_burn] = burn
    return draws
end

# julia - loading data for simulation


##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
# for running on mac
dir_path_Pankhuri = "/Users/malh0004/Dropbox/ContentCuration_SocialNetworks/"
dir_path_Mina = "/Users/minaameri/Dropbox (Personal)/Work/Shared Research/ContentCuration_SocialNetworks/"
dir_path_Mina2 = "/Users/mameri/Library/CloudStorage/Dropbox-Personal/Work/Shared Research/ContentCuration_SocialNetworks"
dropbox_path = if isdir(dir_path_Pankhuri)
    dir_path_Pankhuri
elseif isdir(dir_path_Mina)
    dir_path_Mina
elseif isdir(dir_path_Mina2)
    dir_path_Mina2
else
    error("Project directory not found in any of the three locations.")
end
Root= dir_path
Root = @__DIR__
println(Root)
    
results_folder = joinpath("/Users/minaameri/Dropbox (Personal)/Work/Shared Research/ContentCuration_SocialNetworks/Codes/LSI/Robustness/Control_for_portion_within_X_hours")
joinpath(Root, "")
raw_df_file_path = joinpath(Root,"all_controls_v3_H1_2019_with_ratio.parquet")
##############################################


n_iter = 50000
burn = 10000
starting_Seed = 42
chain_number = 1


# CALL THE DEMONSTRATION FUNCTION
df, basic_info = demonstrate_model(raw_df_file_path;dir_path = Root, simulation_only=true)
true_params = basic_info  # Rename for compatibility for downstream use

# summary_results = summarize_variables(df, "Y", x -> x == 0)
# pretty_table(summary_results, header = ["Variable", "Mean", "Std Dev", "Min", "p2","p4","p6","p8", "Max", "N"], formatters = ft_round(3))

# summary_results = summarize_variables(df, "Y", x -> x == 1)
# pretty_table(summary_results, header = ["Variable", "Mean", "Std Dev", "Min", "p2","p4","p6","p8", "Max", "N"], formatters = ft_round(3))

# summary_results = summarize_variables(df, "X_", x -> x == 0)
# pretty_table(summary_results, header = ["Variable", "Mean", "Std Dev", "Min","p2","p4","p6","p8", "Max", "N"], formatters = ft_round(3))

# summary_results = summarize_variables(df, "X_", x -> x == 1)
# pretty_table(summary_results, header = ["Variable", "Mean", "Std Dev", "Min","p2","p4","p6","p8", "Max", "N"], formatters = ft_round(3))
GC.gc()

results_path=results_folder * "/chain_$chain_number"
draws, data = simulation_data_preparation(results_path,df;light=true, burn=burn)

println("loaded data from $results_path")

println("reverted back from normalized coefficients.")
GC.gc()

##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
# julia 

n_iter = 20000
burn = 10000
chain_counts = 1
chain_list =  [draws[:beta][(burn+1):n_iter,1,1] for r in 1:chain_counts]
single_chain_diagnostics(chain_list)

chain_list =  [draws[:beta][(burn+1):n_iter,2,1] for r in 1:chain_counts]
single_chain_diagnostics(chain_list)

chain_list =  [draws[:beta][(burn+1):n_iter,3,1] for r in 1:chain_counts]
single_chain_diagnostics(chain_list)

chain_list =  [draws[:beta][(burn+1):n_iter,4,1] for r in 1:chain_counts]
single_chain_diagnostics(chain_list)


##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
##############################################
# julia - length effect
# ---------------------------
# Load sequences
chain_number =1       
ckpt_dir = results_folder * "/chain_$chain_number"
seqdf = load_sequences_table_from_xlsx(joinpath(dropbox_path, "Codes/LSI/Estimation/counterfactual_excels", "counterfactual_characteristics-test.xlsx");sheet=1, seq_col=:sequence)
sequences = seqdf.sequence_bits
seq_ids   = seqdf.seq_id



logger = run_analysis_distribution_raw(
    ckpt_dir,  draws, df, data, sequences, seq_ids;seqdf=seqdf,
    n_iter = n_iter,
    burn = burn,
    n_draws = 1000,                 # sample 1000 post-burn posterior draws
    draw_batch_size = 8,           # lower to 2 or 4 if memory is constrained
    duckdb_memory_limit = "40GB",   # disk-backed final parquet merge
    seed = 42,
    avg_over_starts = false,
    n_sample_starts = 30,
    force_positive = true,
    outdir = joinpath(ckpt_dir, "Counterfactuals/261209_Length_Distribution-zero_RE"),
    csv_name  = "tweet_counterfactuals.csv",
    xlsx_name = "tweet_counterfactuals_summary.xlsx",
    bin_name  = "tweet_counterfactuals.parquet",
)

