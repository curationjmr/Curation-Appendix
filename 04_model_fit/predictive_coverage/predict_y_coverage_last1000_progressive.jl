# Predicted Y and posterior predictive coverage using your observed-data PPC filter.
# Paste/include this whole file in Julia: random-order draws, coverage every five draws.
# Interrupt and rerun to resume from the last completed checkpoint.
# To use multiple threads in a NEW Julia process: julia --threads=8 predict_y_coverage_last1000_progressive.jl
# No estimation, counterfactual sequences, or simulated residuals.
# Coverage is exact for the empirical posterior mixture, via predictive CDF at observed Y.
module PredictedYCoverageProgressive
using LinearAlgebra, Statistics, Distributions, DataFrames, CSV, JLD2
using Random, Serialization, SHA, UUIDs

const CHAIN_DIR = "/Users/mameri/Library/CloudStorage/OneDrive-UniversityofPittsburgh/Curation/Codes/Estimation/LSI_gibbs_results/260909_model77_V35_scaledY_all_800users_15kburn/chain_1"
const LAST_ITER = 40000
const LEVELS = (0.50,0.80,0.90,0.95)

struct NormBlockSpec
    intercept_idx::Int
    slope_idx::Vector{Int}
    μ::Vector{Float64}
    σ::Vector{Float64}
end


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


function _assert_spec_compatible(B::AbstractMatrix{<:Real}, spec::NormBlockSpec)
    p = size(B, 2)
    @assert 1 ≤ spec.intercept_idx ≤ p  "Intercept index $(spec.intercept_idx) out of bounds for p=$p."
    bad = [j for j in spec.slope_idx if j < 1 || j > p]
    @assert isempty(bad) "Spec slope_idx $(bad) not present in this block (p=$p)."
    return nothing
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


const PPC_REQUIRED_KEYS = (
    :alpha_tweet, :alpha_retweet, :gamma_tweet, :gamma_retweet,
    :beta, :sigma_y, :s_i_t_tweet_effects, :s_i_t_retweet_effects,
    :w_i_t_tweet_effects, :w_i_t_retweet_effects,
    :y_i_t_effects, :y_c_t_effects,
)

"""Read only the small scalar chunk_size, never the checkpoint state."""
function ppc_saved_chunk_size(ckpt_dir)
    entries = Tuple{Int,String}[]
    for path in readdir(ckpt_dir; join=true)
        m = match(r"^checkpoint_meta_iter(\d+)\.jld2$", basename(path))
        m === nothing || push!(entries, (parse(Int, m[1]), path))
    end
    isempty(entries) && error("No checkpoint metadata. Supply chunk_size explicitly.")
    sort!(entries; by=first)
    sizes = [Int(JLD2.load(path, "chunk_size")) for (_, path) in entries]
    length(unique(sizes)) == 1 || error("Saved chunk sizes differ; iteration mapping requires an explicit manifest.")
    only(unique(sizes))
end

"""
Match the notebook's coefficient unnormalization, keeping prediction data on
its original scale. Only one temporary design-matrix copy is used at a time.
"""
# function ppc_normalization_specs(data, df)
#     normcols = data.normalization_cols
#     specs = Dict{Symbol,Any}()
#     blocks = (
#         (:beta, :X_outcome_flat, :outcome_cols, :beta_cols, df.W_t .== 0),
#         (:gamma_tweet, :X_treatment_tweet_flat, :treat_tweet_cols, :gamma_tweet_cols, df.W_t_1 .== 0),
#         (:gamma_retweet, :X_treatment_retweet_flat, :treat_retweet_cols, :gamma_retweet_cols, df.W_t_1 .== 1),
#         (:alpha_tweet, :X_transition_tweet_flat, :trans_tweet_cols, :alpha_tweet_cols, df.W_t_1 .== 0),
#         (:alpha_retweet, :X_transition_retweet_flat, :trans_retweet_cols, :alpha_retweet_cols, df.W_t_1 .== 1),
#     )
#     for (key, matrixname, colname, normkey, mask) in blocks
#         X = copy(getproperty(data, matrixname))
#         cols = getproperty(data, colname)
#         stats = normalize_variables!(X, cols, normcols[normkey]; mask=mask)
#         specs[key] = make_norm_block_spec(cols, :X_intercept, normcols[normkey], stats)
#         X = nothing
#         GC.gc()
#     end
#     specs
# end

function ppc_unscale_selected!(draws, n_G, specs)
    readjust_draws_for_writing!(draws, n_G;
        beta_spec=specs[:beta],
        gamma_tweet_spec=specs[:gamma_tweet],
        gamma_retweet_spec=specs[:gamma_retweet],
        alpha_tweet_spec=specs[:alpha_tweet],
        alpha_retweet_spec=specs[:alpha_retweet])
    draws
end

function ppc_report_stored_lag_differences(data, outdir)
    records = NamedTuple[]
    total_links = 0
    for (creator, rows) in enumerate(data.individual_indices)
        for j in 2:length(rows)
            total_links += 1
            prev, t = rows[j-1], rows[j]
            if data.W_1_flat[t] != data.W_flat[prev]
                push!(records,(;creator,previous_row=prev,current_row=t,
                    previous_retained_W=data.W_flat[prev],stored_lag=data.W_1_flat[t]))
            end
        end
    end
    report = isempty(records) ? DataFrame(creator=Int[],previous_row=Int[],current_row=Int[],previous_retained_W=Int[],stored_lag=Int[]) : DataFrame(records)
    CSV.write(joinpath(outdir,"stored_lag_vs_retained_W.csv"),report)
    println("Stored lag differs on $(nrow(report)) of $total_links retained-row links.")
    println("Prediction follows estimation: previous retained W selects transition/treatment blocks; stored lag is unchanged.")
    return report
end

# Exact inverse of the supplied sampler's ordered normalization lists.
# Load after its NormBlockSpec, readjust_draws_for_writing!, and prediction helpers.
using Statistics, LinearAlgebra, DataFrames

function ppc_replay_norm_spec(X,design_cols,normcols,mask;block=:unknown)
    size(X,1)==length(mask) || error("Normalization mask length mismatch")
    ix0=findfirst(==(:X_intercept),design_cols)
    ix0===nothing && error("Missing intercept in $block")
    rows=findall(mask)
    length(rows)>=2 || error("Too few normalization rows in $block")
    indices=Int[]; means=Float64[]; scales=Float64[]; audit=NamedTuple[]
    for c in unique(normcols)
        idx=findfirst(==(c),design_cols)
        idx===nothing && continue
        # Replay only this column, rather than copying the full design matrix.
        v=Float64.(X[rows,idx])
        all(isfinite,v) || error("Nonfinite normalization values for $block/$c")
        passes=count(==(c),normcols)
        effective_mu=0.0; effective_sd=1.0; applied=0
        first_mu=NaN;first_sd=NaN;last_mu=NaN;last_sd=NaN
        for pass in 1:passes
            mu=mean(v); sd=std(v)
            isfinite(mu) && isfinite(sd) || error("Invalid normalization statistics for $block/$c")
            pass==1 && (first_mu=mu;first_sd=sd)
            last_mu=mu;last_sd=sd
            # Match sampler exactly: a zero-SD column is left unchanged.
            if !(sd ≈ 0)
                effective_mu+=effective_sd*mu
                effective_sd*=sd
                v .= (v .- mu)./sd
                applied+=1
            end
        end
        idx==ix0 && applied>0 && error("Normalized intercept is not supported")
        if idx!=ix0
            push!(indices,idx);push!(means,effective_mu);push!(scales,effective_sd)
        end
        push!(audit,(;block=string(block),variable=string(c),design_index=idx,
            normalization_passes=passes,applied_passes=applied,
            first_mean=first_mu,first_sd,last_mean=last_mu,last_sd,
            effective_mean=effective_mu,effective_sd))
    end
    NormBlockSpec(ix0,indices,means,scales),audit
end

function ppc_normalization_specs(data,df)
    specs=Dict{Symbol,Any}(); audit=NamedTuple[]
    blocks=(
      (:beta,:X_outcome_flat,:outcome_cols,:beta_cols,data.W_flat.==0),
      (:gamma_tweet,:X_treatment_tweet_flat,:treat_tweet_cols,:gamma_tweet_cols,data.W_1_flat.==0),
      (:gamma_retweet,:X_treatment_retweet_flat,:treat_retweet_cols,:gamma_retweet_cols,data.W_1_flat.==1),
      (:alpha_tweet,:X_transition_tweet_flat,:trans_tweet_cols,:alpha_tweet_cols,data.W_1_flat.==0),
      (:alpha_retweet,:X_transition_retweet_flat,:trans_retweet_cols,:alpha_retweet_cols,data.W_1_flat.==1))
    for (key,matrixname,colname,normkey,mask) in blocks
        spec,records=ppc_replay_norm_spec(getproperty(data,matrixname),getproperty(data,colname),
                                       data.normalization_cols[normkey],mask;block=key)
        specs[key]=spec;append!(audit,records)
    end
    specs[:normalization_audit]=DataFrame(audit)
    specs
end

# Normalize-on-a-mask requires special handling at retained/stored lag mismatches.
# Coefficients are inverted globally. At rows the sampler left unnormalized,
# use the affine preimage so the same original sampler linear predictor results.
# Call ONCE on freshly loaded/rebuilt raw data, after constructing the specs.
function ppc_match_masked_unscaling!(data,specs)
    from0=Int[];from1=Int[]
    for rows in data.individual_indices
        for j in 2:length(rows)
            t=rows[j]; prev=rows[j-1];w=data.W_flat[prev]
            if data.W_1_flat[t]!=w
                push!(w==0 ? from0 : from1,t)
            end
        end
    end
    for (key,matrixname,rows) in (
        (:gamma_tweet,:X_treatment_tweet_flat,from0),
        (:alpha_tweet,:X_transition_tweet_flat,from0),
        (:gamma_retweet,:X_treatment_retweet_flat,from1),
        (:alpha_retweet,:X_transition_retweet_flat,from1))
        X=getproperty(data,matrixname);spec=specs[key]
        for j in eachindex(spec.slope_idx)
            idx=spec.slope_idx[j];mu=spec.μ[j];sd=spec.σ[j]
            for t in rows
                X[t,idx]=mu+sd*X[t,idx]
            end
        end
    end
    (;from0=length(from0),from1=length(from1))
end



function ppc_valid_cache_layout(entries, total_bytes)
    spans = sort(collect(values(entries));by=e->e.offset)
    last_end = 0
    for e in spans
        e.offset >= last_end || return false
        all(d -> d > 0,e.dims) || return false
        prod(big.(e.dims))*8 == e.bytes || return false
        e.offset <= total_bytes && 0 <= e.bytes <= total_bytes-e.offset || return false
        last_end = e.offset+e.bytes
    end
    !isempty(spans) && last_end == total_bytes
end

# Bound writes and check both return counts and actual on-disk length.
function ppc_write_record(io,payload)
    offset = position(io)
    bytes = reinterpret(UInt8,vec(payload))
    for lo in 1:65536:length(bytes)
        part = view(bytes,lo:min(lo+65535,length(bytes)))
        written = write(io,part)
        written == length(part) || error("Short cache write: $written of $(length(part)) bytes")
    end
    flush(io)
    position(io) == offset+sizeof(payload) || error("Cache write did not advance by the expected byte count")
    stat(io).size >= offset+sizeof(payload) || error("Cache payload was not fully written to disk")
    offset
end


function get_data(unused, dir)
    path=joinpath(dir,"processed_data.jld2")
    isfile(path) || error("Missing saved estimation data: $path")
    JLD2.load(path,"data")
end


# A function boundary ensures the large source array cannot remain in the caller.
# Only independent copies of selected rows are written to the disk cache.
function extract_selected_chunk!(io, entries, path, key, chosen, cs;
        load_chunk=JLD2.load)
    A = try
        load_chunk(path,string(key))
    catch err
        err isa InterruptException && rethrow()
        error("Cannot read source draw file $path: " * sprint(showerror,err))
    end
    A isa AbstractArray{<:Real} || error("$key is not numeric")
    0 < size(A,1) <= cs || error("Unexpected row count in $path")
    trailing=ntuple(_->Colon(),ndims(A)-1)
    for id in chosen
        row=mod1(id,cs)
        row <= size(A,1) || error("Iteration $id is not filled in $path")
        payload=Float64.(Array(view(A,row:row,trailing...)))
        all(isfinite,payload) || error("Nonfinite draw $id in $key")
        offset=ppc_write_record(io,payload)
        entries[(key,id)]=(;offset,dims=size(payload),bytes=sizeof(payload),
            checksum=bytes2hex(sha256(reinterpret(UInt8,vec(payload)))))
    end
    nothing # Never return A or views into A.
end

# Allocated once for the RE=0 pass from observed-data dimensions; no RE files.
function run_saved_y_coverage(ckpt_dir; folder_name="Y_coverage_last1000_progressive",
        burn::Int=39000,last_iter::Int=40000,draw_stride::Int=1,
        chunk_size=nothing,progress_every::Int=5,max_new_draws::Int=typemax(Int),shuffle_draws::Bool=true,seed::Int=20261213,
        cache_root=joinpath(homedir(),".cache","lsi_prediction"))
    use_re=true
    required_keys=PPC_REQUIRED_KEYS
    batch_size=1
    outdir=joinpath(ckpt_dir,"Prediction_selective",folder_name)
    0 ≤ burn < last_iter || error("Require 0 ≤ burn < last_iter")
    draw_stride > 0 || error("draw_stride must be positive")
    cs = isnothing(chunk_size) ? ppc_saved_chunk_size(ckpt_dir) : Int(chunk_size)
    cs > 0 || error("chunk_size must be positive")
    folder = joinpath(ckpt_dir,"draw_chunks")
    # Filename-based absolute iteration mapping from your checkpoint writer.
    # If chunks were renumbered after dropping burn-in, do not use this mapping.
    files = Dict{Tuple{Symbol,Int},String}()
    for path in readdir(folder; join=true)
        m = match(r"^(.+)_chunk(\d+)\.jld2$",basename(path))
        m === nothing && continue
        key = Symbol(m[1])
        key in required_keys || continue
        files[(key,parse(Int,m[2]))] = path
    end

    # Read only scalar metadata, not the serialized checkpoint state.
    meta_iters = Int[]
    for path in readdir(ckpt_dir; join=true)
        m = match(r"^checkpoint_meta_iter(\d+)\.jld2$",basename(path))
        m === nothing || push!(meta_iters,parse(Int,m[1]))
    end
    isempty(meta_iters) && error("No checkpoint metadata found")
    last_iter ≤ maximum(meta_iters) || error("last_iter exceeds latest saved checkpoint")

    candidates = [id for id in (burn+1):last_iter
        if all(key -> haskey(files,(key,cld(id,cs))), required_keys)]
    ids = collect((burn+1):draw_stride:last_iter)
    all(in(Set(candidates)), ids) || error("Missing saved chunks in requested regular iteration grid")
    length(ids) >= 8 || error("Need at least 8 regularly spaced draws")
    n_draws=length(ids)
    mkpath(outdir)
    CSV.write(joinpath(outdir,"selected_draw_ids.csv"),DataFrame(draw_id=ids))

    # Cache raw (standardized coefficient) draws: prediction/normalization edits
    # can safely reuse extraction. Source identity includes path, size and mtime.
    chunks = sort(unique(cld.(ids,cs)))
    sources = [(key=string(key),chunk=c,path=realpath(files[(key,c)]),
                bytes=stat(files[(key,c)]).size,mtime=stat(files[(key,c)]).mtime)
               for key in required_keys for c in chunks]
    manifest = (;version=3,julia_version=string(VERSION),burn,last_iter,n_draws,use_re,chunk_size=cs,ids,sources)
    digest = bytes2hex(sha256(repr(manifest)))
    cache = joinpath(cache_root,"selected_$(digest).bin")
    mkpath(dirname(cache))
    indexfile = cache * ".index"
    entries = Dict{Tuple{Symbol,Int},Any}()
    reuse = false
    if isfile(cache) && isfile(indexfile)
        try
            index = deserialize(indexfile)
            entries = index.entries
            reuse = index.manifest == manifest && filesize(cache) == index.bytes &&
                ppc_valid_cache_layout(entries,index.bytes) &&
                all(haskey(entries,(key,id)) for key in required_keys for id in ids) &&
                open(cache,"r") do io
                    readline(io) == index.token
                end
        catch err
            err isa InterruptException && rethrow()
            println(stderr,"Cannot read selected-draw cache: ",cache,
                    "\n",sprint(showerror,err),"\nRebuilding from source chunks.")
        end
    end
    println("Mode: ", use_re ? "saved RE" : "RE=0 (no RE files read)")
    println("Selected $(length(ids)) iterations: $(first(ids)):$(draw_stride):$(last(ids))")
    println("Selected-draw cache path: ",cache)
    if reuse
        println("Reusing selected draws: ",cache)
    else
        println("No valid completed cache for this selection; checking saved extraction progress.")
        tmp = cache * ".partial"
        tmpindex = tmp * ".index"
        empty!(entries)
        token = "PPC_SELECTED_V2_" * randstring(32)
        resume_bytes = 0
        if isfile(tmp) && isfile(tmpindex)
            try
                saved = deserialize(tmpindex)
                valid = saved.manifest == manifest && filesize(tmp) >= saved.bytes &&
                    ppc_valid_cache_layout(saved.entries,saved.bytes) &&
                    open(tmp,"r") do io
                        readline(io) == saved.token
                    end
                if valid
                    entries = Dict{Tuple{Symbol,Int},Any}(saved.entries)
                    token = saved.token
                    resume_bytes = saved.bytes
                    println("Resuming extraction: ",length(entries)," parameter/draw records already saved.")
                end
            catch err
                err isa InterruptException && rethrow()
                println(stderr,"Cannot resume partial cache: ",sprint(showerror,err))
            end
        end
        # Only one extraction for this selection should run at a time.
        try
            open(tmp,resume_bytes > 0 ? "r+" : "w") do f
                if resume_bytes > 0
                    truncate(f,resume_bytes)
                    seekend(f)
                else
                    println(f,token)
                end
                for key in required_keys, c in chunks
                    chosen = filter(id -> cld(id,cs)==c,ids)
                    if all(haskey(entries,(key,id)) for id in chosen)
                        println("Already cached: ",key," chunk ",c)
                        continue
                    end
                    path = files[(key,c)]
                    println("Extracting ",key," from ",basename(path)); flush(stdout)
                    extract_selected_chunk!(f,entries,path,key,chosen,cs)
                    GC.gc() # Source chunk is out of scope before the next load.
                    flush(f)
                    progress_tmp, progress_io = mktemp(dirname(cache)); close(progress_io)
                    try
                        serialize(progress_tmp,(;manifest,entries,token,bytes=position(f)))
                        mv(progress_tmp,tmpindex;force=true)
                    finally
                        isfile(progress_tmp) && rm(progress_tmp)
                    end
                    GC.gc()
                end
                all(stat(x.path).size==x.bytes && stat(x.path).mtime==x.mtime for x in sources) ||
                    error("Source chunks changed during extraction; rerun after sampling finishes")
            end
            ppc_valid_cache_layout(entries,filesize(tmp)) || error("Cache byte ranges failed validation; not publishing")
            serialize(tmpindex,(;manifest,entries,token,bytes=filesize(tmp)))
            # Publish the index last. Token/size checks reject mismatched pairs.
            mv(tmp,cache;force=true)
            mv(tmpindex,indexfile;force=true)
        catch
            println(stderr,"Extraction stopped. Completed source files remain cached for the next run at ",tmp)
            rethrow()
        end
        println("Saved reusable selected draws: ",cache)
    end

    phase_start=time()
    println("Loading processed_data.jld2 (may wait for OneDrive)...");flush(stdout)
    data = get_data(nothing,ckpt_dir)
    println("Data ready in ",round(time()-phase_start;digits=1)," seconds. Checking retained-row lags...");flush(stdout)
    ppc_report_stored_lag_differences(data,outdir)
    data.n_G == 4 || error("Prediction filter requires four strata")

    println("Computing normalization statistics for five design matrices...");flush(stdout)
    phase_start=time()
    specs = ppc_normalization_specs(data,nothing)
    if specs isa AbstractDict && haskey(specs,:normalization_audit)
        CSV.write(joinpath(outdir,"normalization_replay_audit.csv"),specs[:normalization_audit])
        adjustments=ppc_match_masked_unscaling!(data,specs)
        println("Matched sampler normalization at lag-mismatch rows: ",adjustments)
    end
    println("Normalization statistics ready in ",round(time()-phase_start;digits=1)," seconds. Starting prediction...");flush(stdout)
    acc=coverage_accumulator(data)
    draw_summary=DataFrame(draw_id=Int[],mean_predicted_Y=Float64[])
    progress_every>0 && max_new_draws>0 || error("Progress interval and draw limit must be positive")
    dp=joinpath(ckpt_dir,"processed_data.jld2")
    processing_ids=shuffle_draws ? shuffle(MersenneTwister(seed),copy(ids)) : copy(ids)
    atomic_output(p->CSV.write(p,DataFrame(processing_position=1:length(ids),draw_id=processing_ids)),joinpath(outdir,"draw_processing_order.csv"))
    signature=(version=2,shuffle_draws=shuffle_draws,seed=seed,digest=digest,data_path=abspath(dp),data_size=stat(dp).size,data_mtime=stat(dp).mtime)
    checkpoint=joinpath(outdir,"prediction_checkpoint.bin")
    completed=0
    if isfile(checkpoint)
        saved=open(deserialize,checkpoint)
        saved.signature==signature || error("Prediction checkpoint inputs changed; use a different output folder")
        completed=length(saved.draw_ids)
        saved.draw_ids==processing_ids[1:completed] || error("Checkpoint draw IDs differ")
        for key in (:sum_mean,:sum_second,:sum_cdf)
            values=getproperty(saved,key)
            length(values)==length(acc.rows) && all(isfinite,values) || error("Invalid prediction checkpoint")
            copyto!(getproperty(acc,key),values)
        end
        draw_summary=saved.draw_summary
        println("Resuming after $completed completed predictions")
    end
    start_completed=completed
    stop_at=completed+min(max_new_draws,length(ids)-completed)
    started=time()
    println("Prediction threads: ",Threads.nthreads(),"; observed Y rows: ",length(acc.rows))
    for lo in (completed+1):batch_size:stop_at
        hi = min(lo+batch_size-1,length(ids))
        chosen = processing_ids[lo:hi]
        draw_started=time()
        batch = Dict{Symbol,Any}()
        for key in required_keys
            parts = try
                open(cache,"r") do f
                    map(chosen) do id
                        entry = entries[(key,id)]
                        payload = Array{Float64}(undef,entry.dims)
                        sizeof(payload) == entry.bytes || error("Invalid cache dimensions")
                        seek(f,entry.offset)
                        read!(f,payload)
                        bytes2hex(sha256(reinterpret(UInt8,vec(payload)))) == entry.checksum ||
                            error("Cache checksum mismatch for $key at iteration $id")
                        payload
                    end
                end
            catch err
                err isa InterruptException && rethrow()
                error("Selected-draw CACHE became unreadable: $cache (bytes=$(stat(cache).size)). " *
                      "Prediction stopped; rerun to rebuild an invalid cache. " * sprint(showerror,err))
            end
            batch[key] = length(parts)==1 ? only(parts) : cat(parts...;dims=1)
        end
        read_seconds=time()-draw_started
        ppc_unscale_selected!(batch,data.n_G,specs)
        predict_started=time()
        mean_y=predict_y_coverage!(acc,data,batch)
        predict_seconds=time()-predict_started
        println("Draw $(only(chosen)): cache read/checksum $(round(read_seconds;digits=2)) s; prediction $(round(predict_seconds;digits=2)) s");flush(stdout)
        push!(draw_summary,(only(chosen),mean_y))
        batch=nothing
        # RE arrays are released every draw; avoid forcing a full GC every draw.
        if hi % progress_every == 0 || hi == stop_at
            state=(;signature,draw_ids=processing_ids[1:hi],draw_summary,
                sum_mean=acc.sum_mean,sum_second=acc.sum_second,sum_cdf=acc.sum_cdf)
            atomic_output(checkpoint) do path
                open(f->serialize(f,state),path,"w")
            end
            save_interim_coverage(acc,data,hi,length(ids),outdir,draw_summary)
            GC.gc()
            elapsed=time()-started
            println("Predicted $hi/$(length(ids)); elapsed $(round(elapsed/60;digits=1)) min; estimated remaining $(round(elapsed/(hi-start_completed)*(length(ids)-hi)/60;digits=1)) min")
            flush(stdout)
        end
    end
    if stop_at<length(ids)
        println("Pilot finished at $stop_at draws; checkpoint saved. Call PredictedYCoverageProgressive.main() to resume.")
        return (;selected_draw_ids=processing_ids[1:stop_at],outdir,complete=false)
    end
    sort!(draw_summary,:draw_id) # Restore posterior order for downstream trace diagnostics.
    save_y_coverage(acc,data,length(ids),outdir,draw_summary)
    (;selected_draw_ids=ids,outdir)
end

# Store O(observations) sums, never an observations × posterior-draw matrix.
function coverage_accumulator(data)
    data.n_G==4 || error("Expected four latent strata")
    rows=findall(==(0),data.W_flat)
    isempty(rows) && error("No W=0 observations with defined outcome")
    all(isfinite,data.Y_flat[rows]) || error("Observed Y contains nonfinite values")
    slot=zeros(Int,data.n_obs);slot[rows]=1:length(rows)
    creator=zeros(Int,length(rows));seen=falses(data.n_obs)
    for (i,rr) in enumerate(data.individual_indices),t in rr
        1<=t<=data.n_obs || error("Invalid observed row")
        seen[t] && error("Observed row belongs to multiple creators")
        seen[t]=true
        slot[t]>0 && (creator[slot[t]]=i)
        data.W_flat[t] in (0,1) || error("Invalid W")
        g1=data.lg1_flat[t]+1;g2=data.lg2_flat[t]+1
        1<=g1<=4 && 1<=g2<=4 && g1!=g2 || error("Invalid candidate strata at row $t")
    end
    all(seen) || error("Creator indexing does not cover the observed panel")
    n=length(rows)
    (;rows,slot,creator,sum_mean=zeros(n),sum_second=zeros(n),sum_cdf=zeros(n))
end

@inline function normalize4!(dest,logw)
    m=max(logw[1],logw[2],logw[3],logw[4])
    isfinite(m) || error("Nonfinite/zero total filtering likelihood")
    total=0.0
    @inbounds for g in 1:4
        dest[g]=exp(logw[g]-m);total+=dest[g]
    end
    @inbounds for g in 1:4;dest[g]/=total;end
    nothing
end

# Same forecast timing, state weights, RE indexing, clipping, and Gaussian outcome
# as placebo_prediction_with_y. Reuse four-element buffers and parallelize creators.
function predict_y_coverage!(acc,data,batch)
    a0=@view batch[:alpha_tweet][1,:,:,:];a1=@view batch[:alpha_retweet][1,:,:,:]
    s0=@view batch[:s_i_t_tweet_effects][1,:,:];s1=@view batch[:s_i_t_retweet_effects][1,:,:]
    g0=@view batch[:gamma_tweet][1,:,:];g1=@view batch[:gamma_retweet][1,:,:]
    w0=@view batch[:w_i_t_tweet_effects][1,:];w1=@view batch[:w_i_t_retweet_effects][1,:]
    beta=@view batch[:beta][1,:,:];sig=@view batch[:sigma_y][1,:]
    yi=@view batch[:y_i_t_effects][1,:];yc=@view batch[:y_c_t_effects][1,:]
    # Function barrier: specialize the hot loop on concrete array types, rather
    # than propagating Dict{Symbol,Any} into billions of scalar operations.
    predict_y_coverage_kernel!(acc,data,a0,a1,s0,s1,g0,g1,w0,w1,beta,sig,yi,yc)
end

function predict_y_coverage_kernel!(acc,data,a0,a1,s0,s1,g0,g1,w0,w1,beta,sig,yi,yc)
    all(x->isfinite(x)&&x>0,sig) || error("Invalid outcome SD")
    inverse_sig=1.0 ./ sig;logsig=log.(sig);normal=Normal()
    creator_means=zeros(length(data.individual_indices))
    Threads.@threads for i in eachindex(data.individual_indices)
        rows=data.individual_indices[i]
        q=fill(0.25,4);nextq=zeros(4);logw=zeros(4);weights=zeros(4);logits=zeros(4)
        total_y=0.0
        # Bounded matrix tiles replace repeated strided scalar dot products.
        tile=4096
        buffers=[Matrix{Float64}(undef,tile,k) for k in (12,12,4,4,4)]
        matrices=(data.X_transition_tweet_flat,data.X_transition_retweet_flat,
            data.X_treatment_tweet_flat,data.X_treatment_retweet_flat,data.X_outcome_flat)
        coefficients=(reshape(a0,12,size(a0,3)),reshape(a1,12,size(a1,3)),g0,g1,beta)
        for firstrow in 1:tile:length(rows)
            lastrow=min(firstrow+tile-1,length(rows));nr=lastrow-firstrow+1
            rr=view(rows,firstrow:lastrow)
            contiguous=last(rr)-first(rr)+1==nr && issorted(rr)
            for b in 1:5
                xx=contiguous ? view(matrices[b],first(rr):last(rr),:) : Matrix(view(matrices[b],rr,:))
                mul!(view(buffers[b],1:nr,:),xx,transpose(coefficients[b]))
            end
        for j in firstrow:lastrow
            t=rows[j];localrow=j-firstrow+1
            c1=data.lg1_flat[t]+1;c2=data.lg2_flat[t]+1
            if j>1
                prev=rows[j-1];wt=data.W_flat[prev]
                X=wt==0 ? data.X_transition_tweet_flat : data.X_transition_retweet_flat
                a=wt==0 ? a0 : a1;s=wt==0 ? s0 : s1
                fill!(nextq,0.0)
                for g in 1:4
                    for h in 1:3
                        eta=s[data.i_t_indices[t],h]
                        eta+=buffers[wt==0 ? 1 : 2][localrow,g+4*(h-1)]
                        logits[h]=eta
                    end
                    logits[4]=0.0
                    normalize4!(weights,logits)
                    for h in 1:4;nextq[h]+=q[g]*weights[h];end
                end
                q.=nextq
            end
            fill!(logw,-Inf)
            for g in (c1,c2)
                logw[g]=log(q[g])
                if j>1
                    prev=rows[j-1];wt=data.W_flat[prev]
                    X=wt==0 ? data.X_treatment_tweet_flat : data.X_treatment_retweet_flat
                    gamma=wt==0 ? g0 : g1;re=wt==0 ? w0 : w1
                    eta=re[data.i_t_indices[t]]
                    eta+=buffers[wt==0 ? 3 : 4][localrow,g]
                    p=clamp(cdf(normal,eta),1e-8,1-1e-8)
                    logw[g]+=data.W_flat[t]==1 ? log(p) : log1p(-p)
                end
            end
            if data.W_flat[t]==0
                # Forecast weights condition on current Z and W, BEFORE own Y.
                normalize4!(weights,logw)
                mu1=yi[data.i_t_indices[t]]+yc[data.c_t_indices[t]];mu2=mu1
                mu1+=buffers[5][localrow,c1];mu2+=buffers[5][localrow,c2]
                z1=(data.Y_flat[t]-mu1)*inverse_sig[c1]
                z2=(data.Y_flat[t]-mu2)*inverse_sig[c2]
                m=weights[c1]*mu1+weights[c2]*mu2
                m2=weights[c1]*(mu1^2+sig[c1]^2)+weights[c2]*(mu2^2+sig[c2]^2)
                prob=weights[c1]*cdf(normal,z1)+weights[c2]*cdf(normal,z2)
                all(isfinite,(m,m2,prob)) || error("Nonfinite prediction at row $t")
                ix=acc.slot[t]
                acc.sum_mean[ix]+=m;acc.sum_second[ix]+=m2;acc.sum_cdf[ix]+=prob
                total_y+=m
                # Only now use observed Y to filter subsequent observed rows.
                logw[c1]+=-0.5*z1*z1-logsig[c1]-0.5*log(2*pi)
                logw[c2]+=-0.5*z2*z2-logsig[c2]-0.5*log(2*pi)
            end
            normalize4!(q,logw)
        end
        end # matrix tile; filtering history persists across tiles
        creator_means[i]=total_y
    end
    sum(creator_means)/length(acc.rows)
end

function atomic_output(f,path)
    tmp=path*".tmp_"*string(uuid4())
    try
        f(tmp);mv(tmp,path;force=true)
    finally
        isfile(tmp) && rm(tmp)
    end
end

# Small interim summaries only: avoid rewriting millions of prediction rows per batch.
function save_interim_coverage(acc,data,n_draws,target_draws,outdir,draw_summary)
    n=length(acc.rows);nc=length(data.individual_indices)
    counts=zeros(Int,nc);hits=zeros(Int,nc,length(LEVELS));sq=zeros(nc)
    for ix in eachindex(acc.rows)
        creator=acc.creator[ix];counts[creator]+=1
        p=clamp(acc.sum_cdf[ix]/n_draws,0.0,1.0)
        for k in eachindex(LEVELS)
            level=LEVELS[k]
            hits[creator,k]+=(1-level)/2<=p<=1-(1-level)/2
        end
        sq[creator]+=(data.Y_flat[acc.rows[ix]]-acc.sum_mean[ix]/n_draws)^2
    end
    coverage=DataFrame(n_draws=fill(n_draws,length(LEVELS)),
        target_draws=fill(target_draws,length(LEVELS)),
        provisional=fill(n_draws<target_draws,length(LEVELS)),
        nominal_coverage=collect(LEVELS),n_observations=fill(n,length(LEVELS)),
        n_covered=vec(sum(hits;dims=1)),empirical_coverage=vec(sum(hits;dims=1))./n,
        rmse=fill(sqrt(sum(sq)/n),length(LEVELS)))
    creators=DataFrame(creator_index=Int[],n_draws=Int[],n_observations=Int[],
        coverage_50=Float64[],coverage_80=Float64[],coverage_90=Float64[],coverage_95=Float64[],rmse=Float64[])
    for i in 1:nc
        counts[i]==0 && continue
        push!(creators,(i,n_draws,counts[i],(hits[i,:]./counts[i])...,sqrt(sq[i]/counts[i])))
    end
    history_path=joinpath(outdir,"coverage_progress.csv")
    history=isfile(history_path) ? CSV.read(history_path,DataFrame) : coverage[1:0,:]
    filter!(row->row.n_draws<n_draws,history)
    append!(history,coverage)
    for (name,table) in (("coverage_progress.csv",history),("coverage_so_far.csv",coverage),
            ("creator_coverage_so_far.csv",creators),
            ("per_draw_mean_predicted_y_so_far.csv",sort(draw_summary,:draw_id)))
        atomic_output(p->CSV.write(p,table),joinpath(outdir,name))
    end
    println("Coverage using $n_draws/$target_draws draws and all $n observed outcomes (provisional until complete):")
    show(stdout,MIME("text/plain"),coverage);println();flush(stdout)
    nothing
end

function save_y_coverage(acc,data,n_draws,outdir,draw_summary)
    n=length(acc.rows);ncreators=length(data.individual_indices)
    counts=zeros(Int,ncreators);hits=zeros(Int,ncreators,length(LEVELS))
    sum_error=zeros(ncreators);sum_sq_error=zeros(ncreators);sum_abs_error=zeros(ncreators)
    observed_sum=0.0;observed_sq=0.0
    atomic_output(joinpath(outdir,"predicted_y_and_coverage.csv")) do path
        open(path,"w") do io
            println(io,"row_id,creator_index,observed_y,predicted_y,predictive_sd,predictive_cdf_at_y,covered_50,covered_80,covered_90,covered_95")
            for ix in eachindex(acc.rows)
                t=acc.rows[ix];i=acc.creator[ix];y=data.Y_flat[t]
                mu=acc.sum_mean[ix]/n_draws
                variance=max(0.0,acc.sum_second[ix]/n_draws-mu^2)
                p=clamp(acc.sum_cdf[ix]/n_draws,0.0,1.0)
                covered=map(level->(1-level)/2<=p<=1-(1-level)/2,LEVELS)
                counts[i]+=1
                for k in eachindex(LEVELS);hits[i,k]+=covered[k];end
                e=y-mu;sum_error[i]+=e;sum_sq_error[i]+=e^2;sum_abs_error[i]+=abs(e)
                observed_sum+=y;observed_sq+=y^2
                println(io,join((t,i,y,mu,sqrt(variance),p,covered...),','))
            end
        end
    end
    coverage=DataFrame(nominal_coverage=collect(LEVELS),n_observations=fill(n,length(LEVELS)),
        n_covered=vec(sum(hits;dims=1)),empirical_coverage=vec(sum(hits;dims=1))./n)
    coverage.coverage_gap=coverage.empirical_coverage.-coverage.nominal_coverage
    sst=observed_sq-observed_sum^2/n
    accuracy=DataFrame(n_observations=n,n_draws=n_draws,mean_error=sum(sum_error)/n,
        rmse=sqrt(sum(sum_sq_error)/n),mae=sum(sum_abs_error)/n,
        r_squared=sst>0 ? 1-sum(sum_sq_error)/sst : missing)
    creator_table=DataFrame(creator_index=Int[],n_observations=Int[],coverage_50=Float64[],
        coverage_80=Float64[],coverage_90=Float64[],coverage_95=Float64[],rmse=Float64[])
    for i in 1:ncreators
        counts[i]==0 && continue
        push!(creator_table,(i,counts[i],(hits[i,:]./counts[i])...,sqrt(sum_sq_error[i]/counts[i])))
    end
    for (filename,table) in (("coverage_summary.csv",coverage),("prediction_accuracy.csv",accuracy),
            ("coverage_by_creator.csv",creator_table),("per_draw_mean_predicted_y.csv",draw_summary))
        atomic_output(p->CSV.write(p,table),joinpath(outdir,filename))
    end
    settings=DataFrame(setting=["Draw range","Draw count","Outcome population","Coverage method",
        "Predictive uncertainty","Prediction conditioning","Units","Interpretation","Creator identifier","Memory and saved predictions"],
        value=["$(minimum(draw_summary.draw_id)):$(maximum(draw_summary.draw_id)) (processed IDs saved separately)",string(n_draws),
        "All observed W=0 rows, including each creator's first row.",
        "Equal-tailed posterior predictive coverage: alpha/2 <= mean_draws F(Y_observed | draw, history, Z, W=0) <= 1-alpha/2. Endpoints are not computed.",
        "Gaussian residual noise, candidate-state uncertainty, posterior coefficients, and matched saved random effects are included analytically.",
        "Forecast before using current Y; observed previous Y updates the filter for later rows. Same four-state filter and normalization replay as the referenced PPC file.",
        "Same scale as data.Y_flat; no clipping, exponentiation, or extra multiplier.",
        "In-sample conditional predictive coverage. Not held-out validation or a confidence interval for the mean. A high coverage value alone does not imply good prediction.",
        "creator_index is the index in data.individual_indices, not an external author ID.",
        "Saved per-observation posterior mean, predictive SD, CDF and coverage flags. No per-observation-by-draw prediction matrix. Source RE chunks are extracted one at a time; selected rows are disk-cached."])
    atomic_output(p->CSV.write(p,settings),joinpath(outdir,"coverage_settings.csv"))
    display(coverage);display(accuracy)
    println("Predicted Y and coverage saved to: ",outdir)
    nothing
end

function main(;ckpt_dir=CHAIN_DIR,last_iter::Int=LAST_ITER,
        cache_root=joinpath(homedir(),".cache","lsi_prediction"),progress_every::Int=5,max_new_draws::Int=typemax(Int),shuffle_draws::Bool=true,seed::Int=20261213)
    last_iter>=1000 || error("Need at least 1,000 saved posterior iterations")
    progress_every>0 || error("progress_every must be positive")
    # The original model/predictor uses small linear predictors; avoid nested BLAS threading.
    previous_threads=BLAS.get_num_threads()
    try
        BLAS.set_num_threads(1)
        run_saved_y_coverage(ckpt_dir;burn=last_iter-1000,last_iter=last_iter,draw_stride=1,
            folder_name="Y_coverage_iter_$(last_iter)_last1000_progressive",cache_root=cache_root,progress_every=progress_every,max_new_draws=max_new_draws,shuffle_draws=shuffle_draws,seed=seed)
    finally
        BLAS.set_num_threads(previous_threads)
    end
end
end # module

# RUN LAST 1,000 DRAWS. Remove this line only if loading definitions for testing.
y_coverage_result = PredictedYCoverageProgressive.main()
