
using CycleWalk
using RandomNumbers
using Test

const testdir = dirname(@__FILE__)


function is_close(a,b)
    if a > 0.01
        0.9 <= a/b && a/b <= 1.1
    else 
        0.6 <= a/b && a/b <= 1.4
    end 
end


# ---------------------------------------------------------------------------------------------------------
# Monte Carlo checks of a chain's distribution against exact probabilities.
#
# A chain's observed frequencies scatter around the exact probabilities by an amount set by the chain's own
# statistical error, which depends on the class's probability and on how correlated successive draws are.
# A fixed relative tolerance (is_close) is either too tight for some classes, so a valid chain fails by chance
# (and a seeded chain is not bit-identical across CI machines, so "by chance" happens), or too loose for
# others. These checks instead measure each frequency's standard error from the run itself, by batch means:
# split the run into consecutive batches, and use the spread of the batch frequencies. A class passes when the
# observed frequency is within MC_Z standard errors of the exact probability (plus 1e-9 for rounding).
# ---------------------------------------------------------------------------------------------------------

"Standard errors allowed. With 50 batches, a correct chain fails one check with probability about 4e-5."
const MC_Z = 4.5
const MC_BATCHES = 50

"""
    mc_frequency(series, isin; nbatches=MC_BATCHES) -> (phat, se)

The fraction `phat` of the draws in `series` for which `isin(draw)` holds, and its standard error `se`,
estimated by batch means (`nbatches` consecutive, equal batches; a remainder at the end is dropped).
"""
function mc_frequency(series::AbstractVector, isin; nbatches::Int=MC_BATCHES)
    b = length(series) ÷ nbatches
    b >= 1 || throw(ArgumentError("need at least $nbatches draws, got $(length(series))"))
    batch = [count(isin, @view series[(j - 1) * b + 1:j * b]) / b for j in 1:nbatches]
    phat = sum(batch) / nbatches
    se = sqrt(sum((m - phat)^2 for m in batch) / (nbatches - 1) / nbatches)
    return phat, se
end

"""
    mc_matches(series, classes, exact; z=MC_Z, label="") -> Bool

Check a chain against an exact distribution over classes. `classes(draw)` maps a draw to its class, and
`exact` maps each class to its exact probability. True when every draw's class is in `exact` and, for every
class, the observed frequency is within `z` standard errors (`mc_frequency`) of the exact probability. Logs
the classes that fail.
"""
function mc_matches(series::AbstractVector, classes, exact::AbstractDict; z::Real=MC_Z, label="")
    ok = true
    unknown = setdiff(Set(classes(d) for d in series), keys(exact))
    if !isempty(unknown)
        @info "Monte Carlo check: draws outside the exact distribution" label unknown
        ok = false
    end
    for c in sort(collect(keys(exact)); by=string)
        phat, se = mc_frequency(series, d -> classes(d) == c)
        # 1e-9 absorbs rounding in the exact probabilities, e.g. a single class whose exact probability
        # sums to 0.9999999999999989 while every draw is in it (se = 0).
        if !(abs(phat - exact[c]) <= z * se + 1e-9)
            @info "Monte Carlo check failed" label class=c observed=phat exact=exact[c] se zscore=(phat - exact[c]) / se
            ok = false
        end
    end
    return ok
end

"""
    get_observed_cut_edges(graph, constraints, num_districts, measure=Measure(); cycle_steps, ...,
                           seed=1241909, series=nothing) -> Dict

Run a chain and count how often each total cut-edge weight is visited. If `series` is a vector, each step's
cut-edge weight is also pushed onto it, in order, for `mc_matches`.
"""
function get_observed_cut_edges(
    graph::MultiLevelGraph, 
    constraints::Constraints,
    num_districts::Int, 
    measure::Measure=Measure();
    cycle_steps::Int=50_000,
    cycle_walk_frac::Float64 = 0.1,
    cut_edge_field = "connections",
    walk::Symbol = :lifted,
    seed::Integer = 1241909,
    series::Union{Nothing,AbstractVector} = nothing
)::Dict
    rng = PCG.PCGStateOneseq(UInt64, seed)
    partition = LinkCutPartition(graph, constraints, num_districts; rng=rng)

    cycle_walk = walk == :bud ? build_bud_walk(constraints) :
                                build_lifted_tree_cycle_walk(constraints)
    internal_walk = build_internal_forest_walk(constraints)
    proposal = [(cycle_walk_frac, cycle_walk), 
                (1.0-cycle_walk_frac, internal_walk)]
         
    instep = Int(floor(1.0/cycle_walk_frac))
    edge_cut_counts = Dict{Int64, Int64}()
    for ii = 1:cycle_steps
        run_metropolis_hastings!(partition, proposal, measure, instep, rng);
        cut_edges = get_cut_edge_sum(partition, column=cut_edge_field)
        edge_cut_counts[cut_edges] = get(edge_cut_counts, cut_edges, 0) + 1
        series === nothing || push!(series, cut_edges)
    end

    return edge_cut_counts
end 



small_square_json = joinpath(testdir, "test_graphs", "4x4pct_2x2cnty.json")
small_square_node_data = Set(["county", "pct", "pop", "area", "border_length"])
small_square_base_graph = BaseGraph(small_square_json, "pop", 
                                    inc_node_data=small_square_node_data,
                                    area_col="area",
                                    node_border_col="border_length", 
                                    edge_perimeter_col="length")
small_square_graph = MultiLevelGraph(small_square_base_graph, ["pct"])

# a plain population constraint on the small square graph, for tests that just need a
# valid partition to evaluate energies on
measure_constraints = initialize_constraints()
add_constraint!(measure_constraints,
                PopulationConstraint(small_square_graph, 4, 0.1))


include(joinpath(testdir, "test_linkcuttree.jl"))
include(joinpath(testdir, "test_option_b.jl"))
include(joinpath(testdir, "test_cuttable_edges.jl"))
include(joinpath(testdir, "test_bud_walk_helpers.jl"))
include(joinpath(testdir, "test_annealed_importance_sampling.jl"))
include(joinpath(testdir, "test_annealed_smc.jl"))
include(joinpath(testdir, "test_parallel_tempering.jl"))
include(joinpath(testdir, "test_run_metadata.jl"))
include(joinpath(testdir, "test_measure.jl"))
include(joinpath(testdir, "test_log_forest_count.jl"))
include(joinpath(testdir, "test_derived_columns.jl"))
include(joinpath(testdir, "test_modify_edge_weights.jl"))
include(joinpath(testdir, "test_config_helpers.jl"))
include(joinpath(testdir, "test_extend.jl"))
include(joinpath(testdir, "test_checkpoint.jl"))
include(joinpath(testdir, "test_atlas_check.jl"))
include(joinpath(testdir, "test_runner_scripts.jl"))
@testset verbose = true "vra" begin
    include(joinpath(testdir, "test_vra.jl"))
end
include(joinpath(testdir, "test_docs_coverage.jl"))
@testset verbose = true "observables_and_diagnostics" begin
    include(joinpath(testdir, "test_observables_diagnostics.jl"))
end

tests = [
    "small_square_p88_unweighted",
    "small_square_p88_weighted",
    "small_square_p88_polsby_popper",
    "small_square_p88_bud_walk", # uses helpers from the weighted/polsby_popper cases
    "test_mixed_walk", # uses helpers from the bud walk and weighted cases
    "test_two_tree_fraction", # uses helpers from the bud walk and polsby_popper cases
    "test_constraints",
    "test_district_seats",
    "test_district_seats_cycle_walk",
    "test_district_seats_config", # uses helpers from test_district_seats
    "test_district_seats_bud_walk", # uses helpers from the seat, cycle walk and mixed walk cases
    "test_budgeted_region_constraint",
    "test_budgeted_region_mfr_translation",
    ]
for t in tests
    @testset verbose = true "$t" begin
        tp = joinpath(testdir, "test_cases","$(t).jl")
        include(tp)
    end
end;
