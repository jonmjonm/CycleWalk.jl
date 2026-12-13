# Comparing a run about to be started with the run recorded in an Atlas header, for
# whoever restarts or extends one: `run_cyclewalk_extend.jl`, or a script of your own.
# Neither function is exported.

# The energies of a measure as sorted `name => weight` pairs. Zero weights do not change
# the measure and are dropped. An unnamed function is called "#12" or so, a number that
# differs from one session to the next, so all of those are given the same name.
function _energy_list(names, weights)
    label(name) = startswith(name, '#') ? "(unnamed energy)" :
                  replace(name, r"^(Main|CycleWalk)\." => "")
    return sort!([label(String(n)) => Float64(w)
                  for (n, w) in zip(names, weights) if w != 0])
end

_describe(energies) = isempty(energies) ? "no energies" :
    join(["$name = $weight" for (name, weight) in energies], ", ")

"""
    CycleWalk.atlas_mismatches(atlas, measure, constraints, partition) -> Vector{String}

Compare a run with the one recorded in the header of `atlas`, the path of an Atlas file
or its header parameters, and describe each difference in the energies and their
weights, the number of districts, the population bounds and the seats of each district
(see [`set_district_seats!`](@ref)). An empty result means that none was found.

The header does not record the map, its edge weights, other constraints or the settings
inside an energy, so an empty result does not prove that two runs are the same. This
function is not exported. See also [`CycleWalk.check_matches_atlas`](@ref).
"""
function atlas_mismatches(
    header::AbstractDict,
    measure::Measure,
    constraints::Constraints,
    partition::LinkCutPartition
)
    for key in ("energies", "energy weights", "districts", "population bounds")
        haskey(header, key) || throw(ArgumentError(
            "the Atlas header records no \"$key\"; was it written by CycleWalk?"))
    end
    problems = String[]

    recorded = _energy_list(header["energies"], header["energy weights"])
    scores = collect(measure.scores)
    mine = _energy_list([measure.descriptions[s] for s in scores],
                        [measure.weights[s] for s in scores])
    same = length(recorded) == length(mine) &&
        all(first(a) == first(b) && isapprox(last(a), last(b); rtol=1e-12)
            for (a, b) in zip(recorded, mine))
    same || push!(problems, "energies: the atlas has $(_describe(recorded)); " *
                            "this run has $(_describe(mine))")

    header["districts"] == partition.num_dists || push!(problems,
        "districts: the atlas has $(header["districts"]); " *
        "this run has $(partition.num_dists)")

    bounds = [constraints.population_constraint.min_pop,
              constraints.population_constraint.max_pop]
    old_bounds = [Int(x) for x in header["population bounds"]]
    old_bounds == bounds || push!(problems,
        "population bounds: the atlas has $old_bounds; this run has $bounds")

    # absent from atlases of single-member runs, and from those written before seats
    recorded_seats = get(header, "district seats", nothing)
    recorded_seats === nothing || (recorded_seats = Int[Int(s) for s in recorded_seats])
    recorded_seats == constraints.seats || push!(problems,
        "district seats: the atlas has $(something(recorded_seats, "none")); " *
        "this run has $(something(constraints.seats, "none"))")
    return problems
end

function atlas_mismatches(path::AbstractString, args...)
    io = smartOpen(path, "r")
    header = try
        openAtlas(io).atlasParam
    finally
        close(io)
    end
    return atlas_mismatches(header, args...)
end

"""
    CycleWalk.check_matches_atlas(atlas, measure, constraints, partition)

Throw an `ArgumentError` if the run differs from the one recorded in `atlas`, as judged
by [`CycleWalk.atlas_mismatches`](@ref). Call it before restarting a run from a script
of your own. This function is not exported.

```julia
CycleWalk.check_matches_atlas("old.jsonl.gz", measure, constraints, partition)
```
"""
function check_matches_atlas(atlas, measure::Measure, constraints::Constraints,
                             partition::LinkCutPartition)
    problems = atlas_mismatches(atlas, measure, constraints, partition)
    isempty(problems) || throw(ArgumentError(
        "this run does not match the atlas:\n  " * join(problems, "\n  ")))
    return nothing
end
