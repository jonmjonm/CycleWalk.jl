# Tests for `CycleWalk.run_mixed_walk!`, the cycle walk and BUD walk taking turns.
#
# Uses `enumerate_small_square_plans`, `exact_plan_distribution`, `canonical_plan` and
# `test_plan_distribution` from small_square_p88_bud_walk.jl,
# `weight_small_square_base_graph` from small_square_p88_weighted.jl and
# `modify_edge_len_small_square_base_graph` from small_square_p88_polsby_popper.jl, so
# this file must be included after those.

using AtlasIO

function cycle_bud_walks(constraints; bud_share, bud_block)
    cycle = [(0.1, build_two_tree_cycle_walk(constraints)),
             (0.9, build_one_tree_cycle_walk(constraints))]
    return [(share=1.0-bud_share, block=1, proposal=cycle),
            (share=bud_share, block=bud_block,
             proposal=build_bud_walk(constraints))]
end

"""
Whether `partition.cross_district_edges` is what a fresh computation from the district
labels gives, edge directions included.
"""
function boundary_edges_are_fresh(partition)
    held = partition.cross_district_edges
    fresh = deepcopy(partition)
    empty!(fresh.cross_district_edges)
    CycleWalk.find_cross_district_edges!(fresh)
    as_pairs(d) = Dict(k => Set((e.src, e.dst) for e in v) for (k, v) in d)
    return as_pairs(held) == as_pairs(fresh.cross_district_edges)
end

@testset "mixed walk keeps the exact plan distribution" begin
    constraints = initialize_constraints()
    add_constraint!(constraints, PopulationConstraint(4,4))
    plans = enumerate_small_square_plans()
    graph = weight_small_square_base_graph()
    for gamma in (0.0, 0.5)
        measure = Measure()
        gamma > 0 && push_energy!(measure, get_log_spanning_forests, gamma)
        exact = exact_plan_distribution(graph, plans, gamma, 0.0)
        rng = PCG.PCGStateOneseq(UInt64, 1241909)
        partition = LinkCutPartition(graph, constraints, 4; rng=rng)
        walks = cycle_bud_walks(constraints; bud_share=0.5, bud_block=7)
        counts = Dict{Tuple{Vararg{Int}}, Int}()
        records = 300_000
        for _ in 1:records
            CycleWalk.run_mixed_walk!(partition, walks, measure, 10, rng)
            plan = canonical_plan(partition.node_to_dist)
            counts[plan] = get(counts, plan, 0) + 1
        end
        @test all(haskey(exact, p) for p in keys(counts))
        tv = 0.5 * sum(abs(get(counts, p, 0)/records - pr) for (p, pr) in exact)
        @test tv < 0.035
    end
end

# Compactness is cached on the partition, and the cache outlives a switch of walks.
@testset "mixed walk with compactness keeps the exact plan distribution" begin
    constraints = initialize_constraints()
    add_constraint!(constraints, PopulationConstraint(4,4))
    plans = enumerate_small_square_plans()
    graph = modify_edge_len_small_square_base_graph()
    # strong enough to move the distribution by about 0.2 in total variation, weak
    # enough that the chain still moves freely between plans
    iso_weight = 0.02
    walks = cycle_bud_walks(constraints; bud_share=0.5, bud_block=7)
    mixed!(partition, measure, steps, rng) =
        CycleWalk.run_mixed_walk!(partition, walks, measure, steps, rng)
    for gamma in (0.0, 0.5)
        measure = Measure()
        gamma > 0 && push_energy!(measure, get_log_spanning_forests, gamma)
        push_energy!(measure, get_isoperimetric_score, iso_weight)
        test_plan_distribution(graph, constraints, measure, gamma, iso_weight, plans;
                               advance! =mixed!, thin=10,
                               label="mixed walk, compactness, gamma=$gamma")
    end
end

# Switching walks without rebuilding the boundary edges corrupts a partition of this
# size within a few thousand switches (the 4x4 grid is too small to show it).
@testset "mixed walk keeps a large partition consistent" begin
    ct = joinpath(testdir, "..", "examples", "data", "ct", "CT_pct20.json")
    graph = CycleWalk.Graph(ct, "POP20", "NAME";
        inc_node_data=Set(["COUNTY", "NAME", "POP20", "area", "border_length"]),
        area_col="area", node_border_col="border_length",
        edge_perimeter_col="length")
    constraints = initialize_constraints()
    add_constraint!(constraints, PopulationConstraint(graph, 5, 0.02))
    rng = PCG.PCGStateOneseq(UInt64, 11)
    partition = LinkCutPartition(graph, constraints, 5; rng=rng)
    walks = cycle_bud_walks(constraints; bud_share=0.5, bud_block=100)
    for _ in 1:20
        CycleWalk.run_mixed_walk!(partition, walks, Measure(), 20_000, rng)
        @test boundary_edges_are_fresh(partition)
        @test satisfies_constraints(partition, constraints; check_population=true)
    end
end

@testset "mixed walk writes every map and describes itself" begin
    constraints = initialize_constraints()
    add_constraint!(constraints, PopulationConstraint(4,4))
    walks = cycle_bud_walks(constraints; bud_share=0.5, bud_block=3)
    for output_freq in (1, 4)
        rng = PCG.PCGStateOneseq(UInt64, 5)
        partition = LinkCutPartition(small_square_graph, constraints, 4; rng=rng)
        path = tempname()*".jsonl"
        writer = Writer(Measure(), constraints, partition, path)
        CycleWalk.run_mixed_walk!(partition, walks, Measure(), 400, rng;
                                  writer=writer, output_freq=output_freq, seed=5)
        close_writer(writer)
        io = smartOpen(path, "r")
        atlas = openAtlas(io)
        names = String[]
        while !eof(io)
            push!(names, nextMap(atlas).name)
        end
        close(io)
        # the initial map, then one every `output_freq` steps, none lost or doubled
        grid = filter(s -> s > 1, collect(output_freq:output_freq:400))
        @test names == ["step$s" for s in vcat(1, grid)]
        @test atlas.atlasParam["chain.run"] == "mixed-walk metropolized CycleWalk"
        recorded = atlas.atlasParam["chain.parameters"]["proposal"]
        @test [w["block"] for w in recorded] == [1, 3]
        rm(path)
    end
end

@testset "mixed walk refuses walks it cannot run" begin
    constraints = initialize_constraints()
    add_constraint!(constraints, PopulationConstraint(4,4))
    rng = PCG.PCGStateOneseq(UInt64, 5)
    partition = LinkCutPartition(small_square_graph, constraints, 4; rng=rng)
    run(walks) = CycleWalk.run_mixed_walk!(partition, walks, Measure(), 10, rng)
    bud = build_bud_walk(constraints)
    one = build_one_tree_cycle_walk(constraints)
    @test_throws ArgumentError run([(share=0.5, block=1, proposal=bud)])
    @test_throws ArgumentError run([(share=1.0, block=0, proposal=bud)])
    @test_throws ArgumentError run(
        [(share=1.0, block=1, proposal=[(0.5, bud), (0.5, one)])])
    @test !isdefined(@__MODULE__, :run_mixed_walk!)   # not exported
end
