# =============================================================================
# Mixed walks: alternate blocks of different Metropolis–Hastings walks
#
# The driver only schedules. Every step is still run by `run_metropolis_hastings!`,
# so a run of a single walk never comes through here and pays nothing for it.
#
# The one thing it does between walks is rebuild the state a walk may leave in a form
# another cannot use: the BUD walk can leave the edges of one district pair in
# `cross_district_edges` pointing different ways, and the cycle walk assumes they all
# point the same way. (The BUD walk's marked tree needs nothing here: it is redrawn
# by the walk itself when the plan has changed under it.)
# =============================================================================

# Put the partition in the form any walk can start from. The district tree count the
# BUD walk caches is dropped too: otherwise every move another walk accepts would keep
# it up to date, and it is rebuilt when next asked for.
function _reset_between_walks!(partition::LinkCutPartition)
    empty!(partition.cross_district_edges)
    find_cross_district_edges!(partition)
    delete!(partition.energy_data, LogDistrictTreesData)
    foreach(reset_update_buffer!, values(partition.energy_data))
    return partition
end

function _check_mixed_walks(walks)
    isempty(walks) && throw(ArgumentError("a mixed walk needs at least one walk"))
    for walk in walks
        walk.share > 0 || throw(ArgumentError("every walk's share must be positive"))
        (walk.block isa Integer && walk.block >= 1) ||
            throw(ArgumentError("every walk's block must be a positive integer"))
        check_proposals_weights(walk.proposal)
        walk.proposal isa Vector || continue
        names = [proposal_name(f) for (_, f) in walk.proposal]
        ("bud_walk" in names && any(!=("bud_walk"), names)) && throw(ArgumentError(
            "the BUD walk cannot share an entry with another walk; give it its own"))
    end
    isapprox(sum(walk.share for walk in walks), 1) ||
        throw(ArgumentError("the walks' shares must sum to 1"))
    return
end

# Draw the index of the next block's walk from the cumulative probabilities.
function _draw_walk(cumulative::Vector{Float64}, rng::AbstractRNG)
    u = rand(rng)
    i = findfirst(>(u), cumulative)
    return i === nothing ? length(cumulative) : i
end

"""
    CycleWalk.run_mixed_walk!(partition, walks, measure, steps, rng;
                              writer=nothing, output_freq=250,
                              run_diagnostics=RunDiagnostics(),
                              output_initial=true, seed=nothing)

Sample with several walks that take turns in blocks. `walks` is a vector of
`(share=…, block=…, proposal=…)` named tuples: `proposal` is anything
[`run_metropolis_hastings!`](@ref) accepts, `block` is the number of steps it runs
each time it is picked, and `share` is the fraction of all steps it should take on
average. The shares must sum to 1.

Before each block a walk is picked at random, with probability proportional to
`share / block`, without looking at the current plan; each walk must leave the same
distribution invariant, which is not checked. A walk picked several times in a row
runs those blocks as one stretch. Between stretches the partition's cross-district
edges are rebuilt, so that one walk's bookkeeping cannot break the next. The BUD walk
must have an entry to itself.

`steps`, `writer`, `output_freq`, `run_diagnostics`, `output_initial` and `seed` are
as for [`run_metropolis_hastings!`](@ref): steps are numbered continuously across
blocks, and the schedule is drawn from `rng`.

This function is not exported, and its arguments may still change.
"""
function run_mixed_walk!(
    partition::LinkCutPartition,
    walks::AbstractVector{<:NamedTuple},
    measure::Measure,
    steps::Union{Int,Tuple{Int,Int}},
    rng::AbstractRNG;
    writer::Union{Writer, Nothing}=nothing,
    output_freq::Int=250,
    run_diagnostics::RunDiagnostics=RunDiagnostics(),
    output_initial::Bool=true,
    seed=nothing
)
    _check_mixed_walks(walks)
    # picked per block, so a walk with longer blocks is picked less often
    rates = [walk.share / walk.block for walk in walks]
    cumulative = cumsum(rates ./ sum(rates))

    # stamped here, so the header describes the mixture and not its first block
    writer === nothing || stamp_run_metadata!(writer,
        mixed_walk_run_metadata(walks, steps; seed=seed, output_freq=output_freq))

    initial_step, final_step = set_step_bounds(steps)
    step = initial_step
    next = _draw_walk(cumulative, rng)
    while step <= final_step
        current = next
        walk = walks[current]
        stretch = walk.block
        next = _draw_walk(cumulative, rng)
        while next == current && step + stretch <= final_step
            stretch += walk.block
            next = _draw_walk(cumulative, rng)
        end
        stop = min(step + stretch - 1, final_step)

        _reset_between_walks!(partition)
        run_block!(range, writer) = run_metropolis_hastings!(
            partition, walk.proposal, measure, range, rng; writer=writer,
            output_freq=output_freq, run_diagnostics=run_diagnostics,
            output_initial=output_initial && range[1] == initial_step)

        # `run_metropolis_hastings!` writes no map for its first step when that step
        # proposes nothing. Here a block's first step is an ordinary step of the run,
        # so run it on its own and write its map from here.
        from = step
        while writer !== nothing && from <= stop && from != initial_step &&
              mod(from, output_freq) == 0
            run_block!((from, from), nothing)
            output(partition, measure, from, 0, writer, run_diagnostics)
            from += 1
        end
        from <= stop && run_block!((from, stop), writer)
        step = stop + 1
    end
    _reset_between_walks!(partition)
    return
end
