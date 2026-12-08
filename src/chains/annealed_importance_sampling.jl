"""
    track_weight_and_configure_measure!(cur_step, partition, total_steps, weight,
                                        measure, path, scores)

Pre-step hook for annealed importance sampling. Advance `measure` one annealing
step via `configure_measure!(path, measure, scores, cur_step/total_steps)` — the
same `AnnealPath` seam annealed SMC and parallel tempering use (see
`anneal_path.jl`) — and accumulate the log importance weight in place.

The increment is `log[ν_new(τ)/ν_old(τ)]`, the log-density ratio of the current
`partition` under the measure after vs. before the modification. `get_log_energy`
returns an *energy*, not a log-density — the target is `ν(τ) ∝ exp(−get_log_energy)`
(see `get_delta_energy`, and §6 of the Cycle Walk paper, which defines
`ν_γ(τ) ∝ π(ξ_τ)/Tree(ξ_τ)^γ ∝ exp(−γ·J_Tree − J)` with that exponent being exactly what
`get_log_energy` sums). So the increment is `e1 - e2`, the NEGATIVE of the change in
energy. Getting this backwards makes AIS estimate `Z_base/Z_target` instead of
`Z_target/Z_base`; `test_annealed_importance_sampling.jl` pins it against the exactly
known `log Z(1)/Z(0) = log(117/654)` on the 4×4 test graph.
"""
function track_weight_and_configure_measure!(
    cur_step::Int,
    partition::LinkCutPartition,
    total_steps::Int,
    weight::MutableFloat,
    measure::Measure,
    path::AnnealPath,
    scores::NTuple{K,Function}
) where {K}
    e1 = get_log_energy(partition, measure)
    configure_measure!(path, measure, scores, cur_step / total_steps)
    e2 = get_log_energy(partition, measure)
    weight.value += e1 - e2      # log[ν_new/ν_old]; ν ∝ exp(−energy), so NOT e2 - e1
end

"""
    track_weight_record_path!(cur_step, partition, total_steps, weight, measure,
                              path, scores, recorders, stride, buffers)

Annealing prestep hook used when path recording is enabled. Does everything
[`track_weight_and_configure_measure!`](@ref) does, and additionally, every `stride`
steps (and on the final step), appends each [`PathRecorder`](@ref)'s value to its
buffer in `buffers`: the built-ins read the running `weight`, this step's `delta`, or
the schedule fraction, and an `:observable` recorder evaluates its `f(partition)` on
the current annealing partition.
"""
function track_weight_record_path!(
    cur_step::Int,
    partition::LinkCutPartition,
    total_steps::Int,
    weight::MutableFloat,
    measure::Measure,
    path::AnnealPath,
    scores::NTuple{K,Function},
    recorders::Vector{PathRecorder},
    stride::Int,
    buffers::Dict{String, Vector{Any}}
) where {K}
    e1 = get_log_energy(partition, measure)
    configure_measure!(path, measure, scores, cur_step / total_steps)
    e2 = get_log_energy(partition, measure)
    delta = e1 - e2              # see track_weight_and_configure_measure! on the sign
    weight.value += delta
    if cur_step % stride == 0 || cur_step == total_steps
        for r in recorders
            val = r.kind === :log_weight     ? weight.value :
                  r.kind === :delta_log_weight ? delta :
                  r.kind === :schedule_frac   ? cur_step / total_steps :
                  r.f(partition)            # :observable
            push!(buffers[r.desc], val)
        end
    end
end

"""
    anneal_sample!(partition, proposal, base_measure, path, scores,
                   steps_per_annealing, seed, run_diagnostics)

Anneal one base-chain sample toward the target measure and return
`(log_weight, path_buffers)`: its log importance weight, and — when `path_recorders`
is non-empty — a `Dict` of the per-sample annealing-path buffers (otherwise `nothing`).
`partition` is mutated in place (callers pass a deep copy of the base-chain state), the
annealing chain runs on its own `PCG.PCGStateOneseq(UInt64, seed)`, and `base_measure`
is deep-copied before being annealed, so concurrent calls share no mutable state. With
no path recorders this runs the original weight-only hook, adding no cost.
"""
function anneal_sample!(
    partition::LinkCutPartition,
    proposal::Union{Function,Vector{Tuple{T, Function}}},
    base_measure::Measure,
    path::AnnealPath,
    scores::NTuple{K,Function},
    steps_per_annealing::Int,
    seed::UInt64,
    run_diagnostics::RunDiagnostics;
    path_recorders::Vector{PathRecorder}=PathRecorder[],
    path_target_points::Int=50
) where {T <: Real, K}
    log_weight = MutableFloat(0.0)
    annealing_measure = deepcopy(base_measure)
    annealing_rng = PCG.PCGStateOneseq(UInt64, seed)
    if isempty(path_recorders)
        run_metropolis_hastings!(partition, proposal, annealing_measure,
                                 steps_per_annealing, annealing_rng;
                                 output_initial=false,
                                 run_diagnostics=run_diagnostics,
                                 prestepf=track_weight_and_configure_measure!,
                                 prestepargs=(partition, steps_per_annealing,
                                              log_weight, annealing_measure,
                                              path, scores))
        return log_weight.value, nothing
    end
    stride = max(1, div(steps_per_annealing, max(path_target_points, 1)))
    buffers = Dict{String, Vector{Any}}(r.desc => Any[] for r in path_recorders)
    run_metropolis_hastings!(partition, proposal, annealing_measure,
                             steps_per_annealing, annealing_rng;
                             output_initial=false,
                             run_diagnostics=run_diagnostics,
                             prestepf=track_weight_record_path!,
                             prestepargs=(partition, steps_per_annealing,
                                          log_weight, annealing_measure,
                                          path, scores, path_recorders,
                                          stride, buffers))
    return log_weight.value, buffers
end

"""
    run_annealed_importance_sampling!(partition, proposal, measure,
                                      total_steps, base_steps_per_sample,
                                      steps_per_annealing, rng;
                                      path=nothing, writer=nothing,
                                      run_diagnostics=RunDiagnostics(),
                                      ntasks=1, first_sample=1, base_burn_in=0)

Run annealed importance sampling (AIS) and return the vector of log importance
weights, one per annealing run.

`path` (default: `linear_path` from `measure`'s target weights — the same
convention [`run_annealed_smc!`](@ref) uses) is the [`AnnealPath`](@ref) the
annealing schedule follows: `configure_measure!(path, measure, scores, 0.0)` must
give the base measure, and `configure_measure!(path, measure, scores, 1.0)` the
target. A bare `t ↦ NTuple` function is wrapped as a `LinearPath` automatically. The
base chain runs on `partition` under the base measure for `base_steps_per_sample`
Metropolis–Hastings steps between samples; each sample is then deep-copied and
annealed toward the target for `steps_per_annealing` steps while
[`track_weight_and_configure_measure!`](@ref) accumulates its log weight. The base
chain takes `total_steps` steps in all, so `total_steps ÷ base_steps_per_sample`
annealing runs are performed, after `base_burn_in` base-chain steps that produce no
sample (without them the first sample is taken `base_steps_per_sample` steps after
`partition`'s starting plan, which must then already be typical of the base measure).

The base chain runs in place: on return, `partition` and `rng` hold its final state,
which [`save_checkpoint`](@ref) can store so that a later run continues the same base
chain (see `examples/run_ais_extend.jl`). `first_sample` numbers the samples: they are
`"sample<first_sample>"`, `"sample<first_sample + 1>"`, …, so an extension's samples
continue the parent's numbering.

Annealing runs execute on `ntasks` concurrent tasks (use `julia -t N` to give
them threads). Each run gets an independent RNG seeded from a draw made
sequentially on the base chain's `rng`, so the log weights are reproducible and
identical for every `ntasks`.

Note the scaling ceiling: the base chain is **serial** — it must produce sample `i`
before sample `i` can be annealed — so by Amdahl the speedup is capped at

    (base_steps_per_sample + steps_per_annealing) / base_steps_per_sample

independent of how many threads are available. With `base_steps_per_sample=200` and
`steps_per_annealing=800` that is 5×, and `ntasks` beyond 5 buys nothing. Raise
`steps_per_annealing` (better annealing *and* more parallel headroom) or lower
`base_steps_per_sample` (cheaper, but more correlated base samples) to lift it.

If a `writer` is supplied — construct it with
`weight_type=Float64` — sample `i` is written as map `"sample<first_sample + i - 1>"` with its log
importance weight as the map's weight, and maps land on disk in sample order
regardless of which task finishes first.
"""
function run_annealed_importance_sampling!(
    partition::LinkCutPartition,
    proposal::Union{Function,Vector{Tuple{T, Function}}},
    measure::Measure,
    total_steps::Int,
    base_steps_per_sample::Int,
    steps_per_annealing::Int,
    rng::AbstractRNG;
    path::Union{AnnealPath,Function,Nothing}=nothing,
    writer::Union{Writer, Nothing}=nothing,
    run_diagnostics::RunDiagnostics=RunDiagnostics(),
    ntasks::Int=1,
    seed=nothing,
    first_sample::Int=1,
    base_burn_in::Int=0,
)::Vector{Float64} where T <: Real
    @assert ntasks >= 1
    first_sample >= 1 || throw(ArgumentError("first_sample must be ≥ 1, got $first_sample"))
    base_burn_in >= 0 || throw(ArgumentError("base_burn_in must be ≥ 0, got $base_burn_in"))

    scores, target_w = measure_scores_and_targets(measure)
    K = length(scores)
    path === nothing && (path = linear_path(target_w))
    path isa Function && (path = LinearPath{K}(path))   # bare t↦NTuple ⇒ linear

    # Stamp this run's metadata onto the atlas header before any sample is written.
    if writer !== nothing
        stamp_run_metadata!(writer,
            annealed_importance_sampling_run_metadata(
                measure, total_steps, base_steps_per_sample, steps_per_annealing;
                seed=seed, path=path, proposal=proposal, ntasks=ntasks,
                first_sample=first_sample, base_burn_in=base_burn_in))
    end

    # The spanning-forest energy takes a log-determinant per district, which calls
    # into (OpenBLAS) LAPACK. BLAS defaults to many threads, so with several
    # annealing tasks each launching its own BLAS pool the machine is massively
    # oversubscribed (observed: a multi-task run running *slower* than a single
    # task). Annealing parallelism is already across runs, and the per-district
    # matrices are small, so pin BLAS to one thread for the duration of a
    # multi-task run and restore the previous setting on exit.
    prev_blas_threads = BLAS.get_num_threads()
    ntasks > 1 && BLAS.set_num_threads(1)
    try

    base_measure = deepcopy(measure)
    configure_measure!(path, base_measure, scores, 0.0)

    # per-sample annealing-path recording, configured on the writer (empty => off)
    path_recorders = writer === nothing ? PathRecorder[] : writer.path_recorders
    path_target_points = writer === nothing ? 50 : writer.path_target_points

    outer_steps = div(total_steps, base_steps_per_sample)
    log_weights = Vector{Float64}(undef, outer_steps)

    work_channel = Channel{Tuple{Int, LinkCutPartition, UInt64,
                                 RunDiagnostics}}(ntasks)
    map_channel = Channel{Any}(2*ntasks)

    # lone consumer of map_channel: holds back out-of-order arrivals so maps
    # reach the file in sample order
    writer_task = Threads.@spawn begin
        pending = Dict{Int, Any}()
        next_map = 1
        for (idx, out_map) in map_channel
            pending[idx] = out_map
            while haskey(pending, next_map)
                add_map(writer, pop!(pending, next_map))
                next_map += 1
            end
        end
    end
    bind(map_channel, writer_task)

    workers = [Threads.@spawn(
        for (idx, sample, seed, diagnostics) in work_channel
            log_weight, path_buffers =
                anneal_sample!(sample, proposal, base_measure,
                               path, scores, steps_per_annealing,
                               seed, diagnostics;
                               path_recorders=path_recorders,
                               path_target_points=path_target_points)
            log_weights[idx] = log_weight
            if writer !== nothing
                out_map = build_output_map(writer, sample,
                                           "sample"*string(first_sample + idx - 1),
                                           log_weight, diagnostics;
                                           extra_data=path_buffers)
                put!(map_channel, (idx, out_map))
            end
        end) for _ in 1:ntasks]
    foreach(t -> bind(work_channel, t), workers)

    try
        # base-chain burn-in: steps at the base measure that produce no sample
        base_burn_in > 0 &&
            run_metropolis_hastings!(partition, proposal, base_measure, base_burn_in, rng)
        for ii = 1:outer_steps
            run_metropolis_hastings!(partition, proposal, base_measure,
                                     base_steps_per_sample, rng)
            seed = rand(rng, UInt64)
            put!(work_channel, (ii, clone_for_annealing(partition), seed,
                                deepcopy(run_diagnostics)))
        end
    catch e
        # a dead worker closes work_channel (via bind) and put! throws; fall
        # through so the waits below surface the worker's own error
        e isa InvalidStateException || rethrow()
    finally
        close(work_channel)
    end
    foreach(wait, workers)
    close(map_channel)
    wait(writer_task)

    return log_weights

    finally
        ntasks > 1 && BLAS.set_num_threads(prev_blas_threads)
    end
end
