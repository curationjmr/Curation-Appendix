using DataFrames
using Statistics
using DuckDB
using DBInterface
using Printf
using CSV
using Dates

# ============================================================
# 1. FILE PATHS
# ============================================================

# Use the same parquet_path as in your existing estimation code.
# Uncomment and specify it if it is not already defined.

parquet_path =joinpath(dropbox_path, "JMR Revisions/Code PK/All controls", "all_controls_v3_impressions_quotes.parquet")

final_ids_path = "/Users/minaameri/Dropbox (Personal)/Work/Shared Research/ContentCuration_SocialNetworks/JMR Revisions/Models/Round 2 Robustness/Final Dataset/final_tweet_ids.parquet"

output_dir = joinpath(
    dirname(final_ids_path),
    "Mention_Distribution_Final_Sample"
)

mkpath(output_dir)

# ============================================================
# 2. LOAD ORIGINAL DATA
#
# Read only the columns necessary for:
#   - Replicating the original sample selection
#   - Preserving original author IDs
#   - Calculating mention and follower statistics
# ============================================================

con = DuckDB.DB()

df_raw = DataFrame(
    DBInterface.execute(
        con,
        """
        SELECT
            "author.id",
            "author.public_metrics.followers_count",
            "mentions_since_last_post",
            "created_at",
            "is_retweet",
            "prev_TWEET_chain",
            "prev_RETWEET_chain"
        FROM read_parquet(?)
        """,
        (parquet_path,)
    )
)

println("Loaded original observations: ", nrow(df_raw))

# ============================================================
# 3. LOAD FINAL AUTHOR IDs
# ============================================================

final_ids_df = DataFrame(
    DBInterface.execute(
        con,
        """
        SELECT DISTINCT
            CAST("author.id" AS VARCHAR) AS author_id
        FROM read_parquet(?)
        WHERE "author.id" IS NOT NULL
        """,
        (final_ids_path,)
    )
)

DBInterface.close!(con)

final_author_ids = Set(final_ids_df.author_id)

println(
    "Unique authors in final dataset: ",
    length(final_author_ids)
)

# ============================================================
# 4. REPLICATE ORIGINAL DATA PREPARATION
# ============================================================

# Parse dates using the same approach as the estimation code

fmt = dateformat"yyyy-mm-dd HH:MM:SS"

df_raw.created_time = if eltype(df_raw.created_at) <: DateTime

    df_raw.created_at

elseif eltype(df_raw.created_at) <: AbstractString

    DateTime.(df_raw.created_at, fmt)

else

    DateTime.(string.(df_raw.created_at), fmt)

end

# Sort by original author ID and time

sort!(
    df_raw,
    ["author.id", "created_time"]
)

# ============================================================
# 5. REPLICATE ORIGINAL CREATOR ELIGIBILITY FILTER
#
# Same criteria as your estimation code:
#   - At least one observation with previous chain length > 0
#   - More than 1,000 followers at that observation
#
# Retain ALL observations belonging to eligible creators.
# ============================================================

length_previous_chain = ifelse.(

    df_raw[!, "is_retweet"] .> 0,

    Float64.(
        coalesce.(df_raw.prev_TWEET_chain, 0)
    ),

    Float64.(
        coalesce.(df_raw.prev_RETWEET_chain, 0)
    )
)

followers_raw = Float64.(
    coalesce.(
        df_raw[!, "author.public_metrics.followers_count"],
        0.0
    )
)

eligibility_mask = (
    (length_previous_chain .> 0) .&
    (followers_raw .> 1000)
)

eligible_author_ids = Set(
    Int.(df_raw[eligibility_mask, "author.id"])
)

# Keep all observations from eligible creators

keep_mask = in.(

    Int.(df_raw[!, "author.id"]),

    Ref(eligible_author_ids)
)

deleteat!(
    df_raw,
    findall(!, keep_mask)
)

println(
    "\nObservations after eligibility filter: ",
    nrow(df_raw)
)

println(
    "Creators after eligibility filter: ",
    length(unique(df_raw[!, "author.id"]))
)

# ============================================================
# 6. REPLICATE MINIMUM OBSERVATION REQUIREMENT
#
# Same as original estimation:
# retain creators with at least 10 observations.
# ============================================================

user_counts = combine(

    groupby(df_raw, "author.id"),

    nrow => :n_observations
)

valid_users = Set(
    user_counts[
        user_counts.n_observations .>= 10,
        "author.id"
    ]
)

valid_mask = in.(

    df_raw[!, "author.id"],

    Ref(valid_users)
)

deleteat!(
    df_raw,
    findall(!, valid_mask)
)

println(
    "\nObservations after minimum observation filter: ",
    nrow(df_raw)
)

println(
    "Creators after minimum observation filter: ",
    length(unique(df_raw[!, "author.id"]))
)

# ============================================================
# 7. PRESERVE ORIGINAL AUTHOR IDs AND REINDEXED IDs
#
# Replicate exactly the original individual_id mapping,
# but preserve the original Twitter author IDs as well.
# ============================================================

original_author_ids = Int.(
    df_raw[!, "author.id"]
)

unique_ids = unique(original_author_ids)

id_mapping = Dict(

    old_id => new_id

    for (new_id, old_id) in enumerate(unique_ids)
)

individual_id = [
    id_mapping[id]
    for id in original_author_ids
]

# Save creator ID mapping

id_mapping_df = DataFrame(

    individual_id = collect(1:length(unique_ids)),

    author_id = unique_ids
)

# ============================================================
# 8. CONSTRUCT PROCESSED DATAFRAME
#
# Preserve both ID systems and raw variables.
# ============================================================

df = DataFrame(

    individual_id = individual_id,

    author_id = original_author_ids,

    created_at = df_raw.created_time,

    mentions_raw = Float64.(
        coalesce.(
            df_raw[!, "mentions_since_last_post"],
            0.0
        )
    ),

    followers_raw = Float64.(
        coalesce.(
            df_raw[!, "author.public_metrics.followers_count"],
            0.0
        )
    )
)

# Observation number within each creator

transform!(

    groupby(df, :individual_id),

    eachindex => :i_obs_number
)

# Day variable, consistent with original estimation

start_date = Date("2019-01-01")

df.day = Dates.value.(
    Date.(df.created_at) .- start_date
) .+ 1

# ============================================================
# 9. CALCULATE ORIGINAL CREATOR-SPECIFIC MEDIANS
#
# Before dropping the five excluded creators.
# This also reproduces the original definition of Z.
# ============================================================

original_creator_stats = combine(

    groupby(df, [:individual_id, :author_id]),

    :mentions_raw => median => :original_median_mentions,

    :followers_raw => median => :original_median_followers,

    nrow => :n_observations
)

df = leftjoin(

    df,

    select(
        original_creator_stats,
        :individual_id,
        :original_median_mentions
    ),

    on = :individual_id,

    validate = (false, true),

    order = :left
)

# Same definition as original model

df.Z_t = Int.(

    df.mentions_raw .> df.original_median_mentions
)

# ============================================================
# 10. FILTER USING ORIGINAL TWITTER AUTHOR IDs
#
# IMPORTANT:
# final_ids_df.author_id is matched with df.author_id,
# NOT with df.individual_id.
# ============================================================

processed_author_ids = Set(
    string.(df.author_id)
)

excluded_author_ids = setdiff(

    processed_author_ids,

    final_author_ids
)

unmatched_author_ids = setdiff(

    final_author_ids,

    processed_author_ids
)

println("\n", "="^75)
println("CREATOR ID VERIFICATION")
println("="^75)

println(
    "Original processed creators: ",
    length(processed_author_ids)
)

println(
    "Final dataset creators:      ",
    length(final_author_ids)
)

println(
    "Excluded creators:           ",
    length(excluded_author_ids)
)

println(
    "Excluded author IDs:         ",
    collect(excluded_author_ids)
)

println(
    "Unmatched final author IDs:  ",
    length(unmatched_author_ids)
)

if !isempty(unmatched_author_ids)

    println(
        "Unmatched IDs: ",
        collect(unmatched_author_ids)
    )

end

@assert isempty(unmatched_author_ids) "Some final authors are not present in the processed dataset."

# Apply creator filter

keep_mask = in.(

    string.(df.author_id),

    Ref(final_author_ids)
)

df_final = df[keep_mask, :]

# ============================================================
# 11. VERIFY FINAL SAMPLE
# ============================================================

println("\n", "="^75)
println("FINAL SAMPLE VERIFICATION")
println("="^75)

println(
    "Original creators:     ",
    length(unique(df.author_id))
)

println(
    "Retained creators:     ",
    length(unique(df_final.author_id))
)

println(
    "Excluded creators:     ",
    length(excluded_author_ids)
)

println(
    "Original observations: ",
    nrow(df)
)

println(
    "Retained observations: ",
    nrow(df_final)
)

println(
    "Excluded observations: ",
    sum(.!keep_mask)
)

@assert length(unique(df_final.author_id)) == 731

# ============================================================
# 12. CONSTRUCT DATAFRAME FOR MEDIAN ANALYSIS
# ============================================================

d = DataFrame(

    creator = df_final.author_id,

    individual_id = df_final.individual_id,

    mentions = df_final.mentions_raw,

    followers = df_final.followers_raw,

    Z_original = df_final.Z_t
)

# ============================================================
# 13. CALCULATE CREATOR-SPECIFIC MEDIANS
# ============================================================

creator_stats = combine(

    groupby(d, [:creator, :individual_id]),

    :mentions => median => :median_mentions,

    :followers => median => :median_followers,

    :mentions => mean => :mean_mentions,

    :mentions => std => :sd_mentions,

    :mentions => (x -> 100 * mean(x .== 0)) =>
        :pct_zero_mentions,

    nrow => :n_observations
)

# ============================================================
# 14. CLASSIFY CREATORS BY SIZE
#
# Based on each creator's median follower count.
# ============================================================

creator_stats.size_group = map(
    creator_stats.median_followers
) do f

    if f < 100_000

        "Below 100K"

    elseif f < 1_000_000

        "100K-1M"

    else

        "1M and above"

    end

end

# Merge creator-specific medians into observations

d = leftjoin(

    d,

    select(
        creator_stats,
        :creator,
        :median_mentions,
        :median_followers,
        :size_group
    ),

    on = :creator,

    validate = (false, true),

    order = :left
)

# ============================================================
# 15. CONSTRUCT Z AND MEDIAN COMPARISONS
# ============================================================

d.below_median = d.mentions .< d.median_mentions

d.equal_median = d.mentions .== d.median_mentions

d.above_median = d.mentions .> d.median_mentions

d.Z = Int.(d.above_median)

println(
    "\nPercentage of Z values that changed: ",
    100 * mean(d.Z .!= d.Z_original)
)

# Since we drop entire creators, their medians
# and Z values should remain unchanged.

@assert all(d.Z .== d.Z_original)

# ============================================================
# 16. SUMMARY STATISTICS FUNCTION
# ============================================================

function mention_summary(obs, creators, group_name)

    m = obs.mentions

    cm = creators.median_mentions

    return (

        creator_size = group_name,

        n_creators = nrow(creators),

        n_observations = nrow(obs),

        # ----------------------------------------------------
        # Observation-level mention counts
        # ----------------------------------------------------

        mention_mean = mean(m),

        mention_sd = std(m),

        mention_median = median(m),

        pct_zero_mentions =
            100 * mean(m .== 0),

        # ----------------------------------------------------
        # Distribution of creator-specific medians
        # ----------------------------------------------------

        creator_median_mean = mean(cm),

        creator_median_sd = std(cm),

        creator_median_median = median(cm),

        pct_zero_median =
            100 * mean(cm .== 0),

        # ----------------------------------------------------
        # Observations relative to creator-specific median
        # ----------------------------------------------------

        pct_below_creator_median =
            100 * mean(obs.below_median),

        pct_equal_creator_median =
            100 * mean(obs.equal_median),

        pct_above_creator_median =
            100 * mean(obs.above_median),

        pct_Z_one =
            100 * mean(obs.Z),

        pct_original_Z_one =
            100 * mean(obs.Z_original),

        pct_Z_mismatch =
            100 * mean(obs.Z .!= obs.Z_original)

    )

end

# ============================================================
# 17. CALCULATE OVERALL AND SIZE-GROUP STATISTICS
# ============================================================

results = DataFrame([

    mention_summary(
        d,
        creator_stats,
        "Overall"
    )

])

size_groups = [

    "Below 100K",

    "100K-1M",

    "1M and above"

]

for group_name in size_groups

    obs_group = filter(

        :size_group => ==(group_name),

        d
    )

    creator_group = filter(

        :size_group => ==(group_name),

        creator_stats
    )

    if isempty(creator_group)

        @warn "No creators in group $group_name"

        continue

    end

    push!(

        results,

        mention_summary(

            obs_group,

            creator_group,

            group_name
        )
    )

end

# Verify sample totals

@assert sum(results.n_creators[2:end]) ==
        results.n_creators[1]

@assert sum(results.n_observations[2:end]) ==
        results.n_observations[1]

# ============================================================
# 18. DISPLAY MAIN TABLE
# ============================================================

main_cols = [

    :creator_size,

    :n_creators,

    :n_observations,

    :mention_mean,

    :mention_sd,

    :mention_median,

    :pct_zero_mentions,

    :creator_median_mean,

    :creator_median_sd,

    :creator_median_median,

    :pct_zero_median

]

main_table = select(results, main_cols)

println("\n", "="^75)
println("DISTRIBUTION OF MENTIONS ACROSS CREATOR SIZE GROUPS")
println("="^75)

show(

    main_table;

    allcols = true,

    allrows = true
)

println()

# ============================================================
# 19. DISPLAY ADDITIONAL STATISTICS FOR Z
# ============================================================

z_table = select(

    results,

    :creator_size,

    :pct_below_creator_median,

    :pct_equal_creator_median,

    :pct_above_creator_median,

    :pct_Z_one,

    :pct_original_Z_one,

    :pct_Z_mismatch
)

println("\n", "="^75)
println("MENTIONS RELATIVE TO CREATOR-SPECIFIC MEDIANS")
println("="^75)

show(

    z_table;

    allcols = true,

    allrows = true
)

println()

# ============================================================
# 20. EXAMINE THE FIVE EXCLUDED CREATORS
# ============================================================

excluded_df = df[.!keep_mask, :]

excluded_stats = combine(

    groupby(
        excluded_df,
        [:individual_id, :author_id]
    ),

    nrow => :n_observations,

    :mentions_raw => mean => :mean_mentions,

    :mentions_raw => median => :median_mentions,

    :followers_raw => median => :median_followers,

    :mentions_raw => (x -> 100 * mean(x .== 0)) =>
        :pct_zero_mentions
)

println("\n", "="^75)
println("EXCLUDED CREATORS")
println("="^75)

show(

    excluded_stats;

    allcols = true,

    allrows = true
)

println()

# ============================================================
# 21. PRINT OVERALL SUMMARY FOR REVIEWER RESPONSE
# ============================================================

r = results[1, :]

println("\n", "="^75)
println("OVERALL SUMMARY")
println("="^75)

@printf(
    "Creators: %d\n",
    r.n_creators
)

@printf(
    "Observations: %d\n",
    r.n_observations
)

@printf(
    "Mean mentions: %.2f\n",
    r.mention_mean
)

@printf(
    "SD of mentions: %.2f\n",
    r.mention_sd
)

@printf(
    "Median mentions: %.2f\n",
    r.mention_median
)

@printf(
    "Observations with zero mentions: %.2f%%\n",
    r.pct_zero_mentions
)

@printf(
    "Mean creator-specific median: %.2f\n",
    r.creator_median_mean
)

@printf(
    "SD of creator-specific medians: %.2f\n",
    r.creator_median_sd
)

@printf(
    "Median of creator-specific medians: %.2f\n",
    r.creator_median_median
)

@printf(
    "Creators with zero median: %.2f%%\n",
    r.pct_zero_median
)

@printf(
    "Observations below creator median: %.2f%%\n",
    r.pct_below_creator_median
)

@printf(
    "Observations equal to creator median: %.2f%%\n",
    r.pct_equal_creator_median
)

@printf(
    "Observations above creator median: %.2f%%\n",
    r.pct_above_creator_median
)

@printf(
    "Observations with Z = 1: %.2f%%\n",
    r.pct_Z_one
)

# ============================================================
# 22. GENERATE COMPLETE LATEX TABLE
# ============================================================

function comma_format(n::Integer)

    replace(

        string(n),

        r"(?<=\d)(?=(\d{3})+$)" => ","
    )

end

function generate_latex_table(io, results)

    println(io, raw"\begin{table}[h!]")
    println(io, raw"\centering")
    println(io, raw"\small")

    println(
        io,
        raw"\caption{Distribution of Mentions Across Creator Size Groups}"
    )

    println(
        io,
        raw"\label{resp_tab:mentions_distribution_ae}"
    )

    println(
        io,
        raw"\scalebox{0.81}{\begin{tabular}{lrrrrrrrrrr}"
    )

    println(io, raw"\toprule")

    println(
        io,
        raw"& & & \multicolumn{4}{c}{Mention Counts} & \multicolumn{4}{c}{Creator-Specific Medians} \\"
    )

    println(
        io,
        raw"\cmidrule(lr){4-7}\cmidrule(lr){8-11}"
    )

    println(
        io,
        raw"Creator Size & Creators & Observations & Mean & SD & Median & \shortstack{\% Zero\\Mentions} & Mean & SD & Median & \shortstack{\% Zero\\Median} \\"
    )

    println(io, raw"\midrule")

    for r in eachrow(results)

        @printf(

            io,

            "%-15s & %s & %s & %.2f & %.2f & %g & %.2f\\%% & %.2f & %.2f & %g & %.2f\\%% \\\\\n",

            r.creator_size,

            comma_format(r.n_creators),

            comma_format(r.n_observations),

            r.mention_mean,

            r.mention_sd,

            r.mention_median,

            r.pct_zero_mentions,

            r.creator_median_mean,

            r.creator_median_sd,

            r.creator_median_median,

            r.pct_zero_median
        )

        if r.creator_size == "Overall"

            println(io, raw"\midrule")

        end

    end

    println(io, raw"\bottomrule")

    println(io, raw"\end{tabular}}%")

    println(io, raw"\begin{flushleft}")

    println(io, raw"\vspace{-0.25cm}")

    println(io, raw"\footnotesize")

    println(
        io,
        raw"\textit{Notes:} Creator size is defined by the creator's median follower count. Statistics under Mention Counts are calculated across all observations within each creator size group. Statistics under Creator-Specific Medians summarize the distribution of individual creators' median mention counts. Zero Mentions and Zero Median report the percentages of observations with zero mentions and creators with a median mention count of zero, respectively."
    )

    println(io, raw"\end{flushleft}")

    println(io, raw"\end{table}")

end

println("\n", "="^75)
println("LATEX TABLE")
println("="^75)

generate_latex_table(stdout, results)

# ============================================================
# 23. SAVE RESULTS
# ============================================================

CSV.write(

    joinpath(
        output_dir,
        "mention_distribution_summary.csv"
    ),

    results
)

CSV.write(

    joinpath(
        output_dir,
        "mention_distribution_main_table.csv"
    ),

    main_table
)

CSV.write(

    joinpath(
        output_dir,
        "creator_specific_medians.csv"
    ),

    creator_stats
)

CSV.write(

    joinpath(
        output_dir,
        "mentions_relative_to_median.csv"
    ),

    z_table
)

CSV.write(

    joinpath(
        output_dir,
        "excluded_creators.csv"
    ),

    excluded_stats
)

CSV.write(

    joinpath(
        output_dir,
        "creator_id_mapping.csv"
    ),

    id_mapping_df
)

latex_path = joinpath(

    output_dir,

    "mention_distribution_table.tex"
)

open(latex_path, "w") do io

    generate_latex_table(io, results)

end

println("\n", "="^75)
println("ANALYSIS COMPLETE")
println("="^75)

println("Results saved to: ", output_dir)

println("LaTeX table saved to: ", latex_path)