# =============================================================================
# Run metadata builders
#
# Each sampler entry point (run_metropolis_hastings!, run_annealed_importance_sampling!,
# run_annealed_smc!) has a matching builder here that returns a `Dict{String, Any}`
# describing the run: the human-readable `"chain.run"` tag plus a nested
# `"chain.parameters"` dict of the settings that define the run (schedule, walker
# count, chain lengths, resampling, annealing endpoints, seed, proposal, …).
#
# The Atlas file writes its parameter dict (the file's third line) to disk the moment
# the `Writer` is constructed, so these builders are meant to be called BEFORE the
# writer and their result passed through `Writer(...; additional_parameters=...)`.
# The target measure itself (energies, weights, population bounds, constraints) is
# already recorded by the writer, so the builders add only run/annealing-specific info.
# =============================================================================

"""
The atlas parameter that says how the maps' weights are recorded. The annealed samplers
(annealed importance sampling and annealed SMC) set it to `"logarithmic"`: each map's
weight is the natural log of its importance weight. Without it, weights are plain
(linear) weights, as in every other run, where each map weighs 1. AtlasUtilities reads it.
"""
const MAP_WEIGHTS_KEY = "map weights"

"""
    describe_proposal(proposal) -> Any

Human-readable description of a `run_*!` proposal argument: the proposal's registered
name (see [`name_proposal!`](@ref)) for a single closure, or a vector of
`Dict("weight"=>w, "proposal"=>name)` for a weighted mixture (in mixture order).
"""
describe_proposal(proposal::Function) = proposal_name(proposal)
function describe_proposal(proposal::Vector{Tuple{T, Function}}) where {T<:Real}
    return [Dict{String, Any}("weight" => w, "proposal" => proposal_name(f))
            for (w, f) in proposal]
end

# A mixed walk (see `run_mixed_walk!`): one entry per walk.
function describe_proposal(walks::AbstractVector{<:NamedTuple})
    return [Dict{String, Any}("share" => w.share, "block" => w.block,
                              "proposal" => describe_proposal(w.proposal))
            for w in walks]
end

# Label for one energy/score function: its measure description if set, else its name.
function _score_label(measure::Measure, f::Function)
    d = get(measure.descriptions, f, "")
    return isempty(d) ? string(f) : d
end

# Map an ordered `scores` tuple and matching weight tuple to a label => weight dict.
function _label_weights(scores, wtuple, measure::Measure)
    return Dict{String, Any}(_score_label(measure, scores[k]) => wtuple[k]
                             for k in eachindex(scores))
end

# All of a measure's term weights, labelled by score description/name.
function _weights_dict(measure::Measure)
    return Dict{String, Any}(_score_label(measure, f) => w
                             for (f, w) in measure.weights)
end

_total_steps(steps::Integer) = steps
_total_steps(steps::Tuple{Integer, Integer}) = steps[2] - steps[1]

# Record `seed` under "seed" only when one was supplied (the automatic path may not
# have it, since a run function sees only the rng object, not its original seed).
_maybe_seed!(params, seed) = (seed !== nothing && (params["seed"] = seed); params)

"""
    metropolis_hastings_run_metadata(proposal, steps;
                                     seed=nothing, output_freq=250, extra=Dict())

Build the run-metadata dict for a standard Metropolized CycleWalk run
([`run_metropolis_hastings!`](@ref)). `run_metropolis_hastings!` stamps this
automatically; call it directly only to precompute the dict. `extra` is merged into the
parameters dict; `seed` is recorded when given.
"""
function metropolis_hastings_run_metadata(
    proposal::Union{Function, Vector{Tuple{T, Function}}},
    steps::Union{Integer, Tuple{Integer, Integer}};
    seed=nothing,
    output_freq::Int=250,
    extra::AbstractDict=Dict{String, Any}(),
) where {T<:Real}
    params = Dict{String, Any}(
        "function"    => "run_metropolis_hastings!",
        "steps"       => _total_steps(steps),
        "output_freq" => output_freq,
        "proposal"    => describe_proposal(proposal),
        "threads"     => Threads.nthreads(),
    )
    _maybe_seed!(params, seed)
    merge!(params, Dict{String, Any}(extra))
    return Dict{String, Any}(
        "chain.run"        => "standard metropolized CycleWalk",
        "chain.parameters" => params,
    )
end

"""
    CycleWalk.mixed_walk_run_metadata(walks, steps; seed=nothing, output_freq=250)

Build the run-metadata dict for a mixed-walk run (`CycleWalk.run_mixed_walk!`), which
stamps it automatically.
"""
function mixed_walk_run_metadata(
    walks::AbstractVector{<:NamedTuple},
    steps::Union{Integer, Tuple{Integer, Integer}};
    seed=nothing,
    output_freq::Int=250,
)
    params = Dict{String, Any}(
        "function"    => "run_mixed_walk!",
        "steps"       => _total_steps(steps),
        "output_freq" => output_freq,
        "proposal"    => describe_proposal(walks),
        "threads"     => Threads.nthreads(),
    )
    _maybe_seed!(params, seed)
    return Dict{String, Any}(
        "chain.run"        => "mixed-walk metropolized CycleWalk",
        "chain.parameters" => params,
    )
end

"""
    annealed_importance_sampling_run_metadata(measure, total_steps,
        base_steps_per_sample, steps_per_annealing;
        seed=nothing, path=nothing, proposal=nothing, ntasks=1, first_sample=1,
        base_burn_in=0, extra=Dict())

Build the run-metadata dict for an annealed-importance-sampling CycleWalk run
([`run_annealed_importance_sampling!`](@ref)). `run_annealed_importance_sampling!`
stamps this automatically. The annealing-path endpoints (`weights_at(path, 0)` and
`weights_at(path, 1)`, labelled by score) are recorded directly — `path` mirrors the
driver's own default (`linear_path` from the target weights when `nothing`).
`first_sample` (the number of the run's first sample, past 1 for an extension) and
`base_burn_in` (base-chain steps before the first sample) are recorded too.

Unlike AIS's old `modify_measure!` closure, an `AnnealPath` is introspectable by
construction (the same seam `run_annealed_smc!` and `run_parallel_tempering!` use),
so there is no opaque schedule to sample defensively or a label that could disagree
with what the run actually did.
"""
function annealed_importance_sampling_run_metadata(
    measure::Measure,
    total_steps::Integer,
    base_steps_per_sample::Integer,
    steps_per_annealing::Integer;
    seed=nothing,
    path::Union{AnnealPath, Function, Nothing}=nothing,
    proposal::Union{Function, Vector, Nothing}=nothing,
    ntasks::Int=1,
    first_sample::Integer=1,
    base_burn_in::Integer=0,
    extra::AbstractDict=Dict{String, Any}(),
)
    scores, target_w = measure_scores_and_targets(measure)
    K = length(scores)
    p = path === nothing ? linear_path(target_w) :
        path isa Function ? LinearPath{K}(path) : path

    params = Dict{String, Any}(
        "function"              => "run_annealed_importance_sampling!",
        "total_steps"           => total_steps,
        "base_steps_per_sample" => base_steps_per_sample,
        "steps_per_annealing"   => steps_per_annealing,
        "n_samples"             => div(total_steps, base_steps_per_sample),
        "first_sample"          => first_sample,
        "base_burn_in"          => base_burn_in,
        "ntasks"                => ntasks,
        "threads"               => Threads.nthreads(),
        "weights.base"          => _label_weights(scores, weights_at(p, 0.0), measure),
        "weights.target"        => _label_weights(scores, weights_at(p, 1.0), measure),
    )
    _maybe_seed!(params, seed)
    proposal !== nothing && (params["proposal"] = describe_proposal(proposal))
    merge!(params, Dict{String, Any}(extra))
    return Dict{String, Any}(
        "chain.run"        => "annealed importance sampling CycleWalk",
        "chain.parameters" => params,
        MAP_WEIGHTS_KEY    => "logarithmic",
    )
end

# Schedule-specific fields for an annealed-SMC run.
function _schedule_metadata(s::FixedSchedule)
    return Dict{String, Any}(
        "kind"       => "fixed",
        "grid"       => copy(s.grid),
        "blocks"     => length(s.grid) - 1,
        "ess_frac"   => s.ess_frac,
        "resampling" => "adaptive: resample when ESS < ess_frac * N",
    )
end
function _schedule_metadata(s::AdaptiveTempering)
    return Dict{String, Any}(
        "kind"        => "adaptive",
        "ess_target"  => s.ess_target,
        "resampling"  => "every step (coupled)",
    )
end

"""
    annealed_smc_run_metadata(measure, schedule, n_particles, rejuv_steps;
        seed=nothing, path=nothing, proposal=nothing, init_steps=0, collect_steps=0,
        collect_every=100, resample_before_collect=true, extra=Dict())

Build the run-metadata dict for an annealed-SMC CycleWalk run
([`run_annealed_smc!`](@ref)). `run_annealed_smc!` stamps this automatically. The
schedule (fixed grid / adaptive tempering, with its resampling rule), the annealing-path
endpoints (`weights_at(path, 0)` and `weights_at(path, 1)`, labelled by score), the
walker count, rejuvenation/init lengths, and any post-anneal amplification settings are
all recorded. `path` mirrors the driver's default (`linear_path` from the target weights
when `nothing`). `run_annealed_smc!` adds the run's final `logZ`, its estimate of
`log(Z_target/Z_base)`, as `"chain.logZ"` before stamping.
"""
function annealed_smc_run_metadata(
    measure::Measure,
    schedule::AnnealSchedule,
    n_particles::Integer,
    rejuv_steps::Integer;
    seed=nothing,
    path::Union{AnnealPath, Function, Nothing}=nothing,
    proposal::Union{Function, Vector, Nothing}=nothing,
    init_steps::Int=0,
    collect_steps::Int=0,
    collect_every::Int=100,
    resample_before_collect::Bool=true,
    extra::AbstractDict=Dict{String, Any}(),
)
    scores, target_w = annealed_smc_scores_and_targets(measure)
    K = length(scores)
    p = path === nothing ? linear_path(target_w) :
        path isa Function ? LinearPath{K}(path) : path

    params = Dict{String, Any}(
        "function"                => "run_annealed_smc!",
        "schedule"                => _schedule_metadata(schedule),
        "n_particles"             => n_particles,
        "rejuv_steps"             => rejuv_steps,
        "init_steps"              => init_steps,
        "collect_steps"           => collect_steps,
        "collect_every"           => collect_every,
        "resample_before_collect" => resample_before_collect,
        "threads"                 => Threads.nthreads(),
        "weights.base"            => _label_weights(scores, weights_at(p, 0.0), measure),
        "weights.target"          => _label_weights(scores, weights_at(p, 1.0), measure),
    )
    _maybe_seed!(params, seed)
    proposal !== nothing && (params["proposal"] = describe_proposal(proposal))
    merge!(params, Dict{String, Any}(extra))
    return Dict{String, Any}(
        "chain.run"        => "annealed sequential monte carlo CycleWalk",
        "chain.parameters" => params,
        MAP_WEIGHTS_KEY    => "logarithmic",
    )
end

"""
    parallel_tempering_run_metadata(measure, lattice, swap_interval, n_rounds;
        seed=nothing, path=nothing, proposal=nothing, backend=SerialBackend(proposal),
        init_steps=0, write_rungs=:target, output_every=1, heat_bath=nothing,
        extra=Dict())

Build the run-metadata dict for a parallel-tempering CycleWalk run
([`run_parallel_tempering!`](@ref)). `run_parallel_tempering!` stamps this
automatically. Records the β-lattice, the swap scheme, the backend and its worker
count, the hot- and target-rung weight endpoints (`weights_at` at `lattice[1]` and
`lattice[end]`, labelled by score — mirrors `annealed_smc_run_metadata`'s
`weights.base`/`weights.target`), and the heat bath's configuration when present.

The Atlas header is written once, before the first map (like every other sampler's
metadata), so it cannot carry the diagnostics a run only *finishes* with (swap rates,
round trips, straggler gap) — those belong to whatever reads `PTDiagnostics` after the
run (see `examples/validation/smoke_pt.jl`), not to this header.
"""
function parallel_tempering_run_metadata(
    measure::Measure,
    lattice::BetaLattice,
    swap_interval::Integer,
    n_rounds::Integer;
    seed=nothing,
    path::Union{AnnealPath, Function, Nothing}=nothing,
    proposal::Union{Function, Vector, Nothing}=nothing,
    backend::PTBackend=SerialBackend(proposal),
    init_steps::Int=0,
    write_rungs::Symbol=:target,
    output_every::Int=1,
    heat_bath::Union{HeatBath, Nothing}=nothing,
    extra::AbstractDict=Dict{String, Any}(),
)
    scores, target_w = measure_scores_and_targets(measure)
    K = length(scores)
    p = path === nothing ? linear_path(target_w) :
        path isa Function ? LinearPath{K}(path) : path

    params = Dict{String, Any}(
        "function"       => "run_parallel_tempering!",
        "betas"          => copy(lattice.betas),
        "n_rungs"        => length(lattice),
        "swap_interval"  => swap_interval,
        "n_rounds"       => n_rounds,
        "total_steps"    => swap_interval * n_rounds,
        "swap_scheme"    => "deterministic even/odd (non-reversible, DEO)",
        "backend"        => backend_name(backend),
        "workers"        => backend_workers(backend),
        "init_steps"     => init_steps,
        "write_rungs"    => String(write_rungs),
        "output_every"   => output_every,
        "heat_bath"      => heat_bath === nothing ? nothing :
                            Dict{String, Any}("source"    => heat_bath.source_path,
                                              "rung"       => heat_bath.rung,
                                              "n_samples"  => length(heat_bath.samples),
                                              "weights"    => _weights_dict(heat_bath.measure)),
        "threads"        => Threads.nthreads(),
        "weights.hot"    => _label_weights(scores, weights_at(p, lattice[1]),   measure),
        "weights.target" => _label_weights(scores, weights_at(p, lattice[end]), measure),
    )
    _maybe_seed!(params, seed)
    proposal !== nothing && (params["proposal"] = describe_proposal(proposal))
    merge!(params, Dict{String, Any}(extra))
    return Dict{String, Any}(
        "chain.run"        => "parallel tempering CycleWalk",
        "chain.parameters" => params,
    )
end
