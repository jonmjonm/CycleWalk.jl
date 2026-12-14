# Tests for the performant-VRA energy, report and district target.

# a private copy of the 4x4 graph, since these tests add vote columns to it
vra_base_graph = BaseGraph(small_square_json, "pop",
                           inc_node_data=small_square_node_data,
                           area_col="area",
                           node_border_col="border_length",
                           edge_perimeter_col="length")

# (primary, general) stages, minority-preferred candidate first
vra_test_elections = [(("p1_a", "p1_b"), ("g1_a", "g1_b")),
                      (("p2_a", "p2_b"), ("g2_a", "g2_b"))]

# (a, b) votes per node, by the district the node starts in, for each stage.
# Districts 1 and 2 have four (equal population) nodes each, so district totals
# are four times these and margins are the same as the per-node margins.
vra_test_votes = Dict(
    #        d1       d2      d3      d4
    "p1" => [(3, 1), (1, 2), (1, 4), (3, 1)],  # margins 0, 0.5, 0.75, 0
    "g1" => [(3, 1), (3, 1), (1, 4), (9, 10)], # margins 0, 0,   0.75, 0.1
    "p2" => [(3, 1), (3, 1), (1, 4), (3, 1)],  # margins 0, 0,   0.75, 0
    "g2" => [(3, 1), (3, 1), (1, 4), (3, 1)],  # margins 0, 0,   0.75, 0
)

function build_vra_test_partition(votes)
    graph = MultiLevelGraph(vra_base_graph, ["pct"])
    constraints = initialize_constraints()
    add_constraint!(constraints, PopulationConstraint(graph, 4, 0.1))
    rng = PCG.PCGStateOneseq(UInt64, 8675309)
    partition = LinkCutPartition(graph, constraints, 4; rng=rng)
    for (node, district) in enumerate(partition.node_to_dist)
        attributes = partition.graph.node_attributes[node]
        for (stage, district_votes) in votes
            attributes[stage*"_a"], attributes[stage*"_b"] =
                district_votes[district]
        end
    end
    return partition, constraints, rng
end

# give every node 100 people, `mino` of them in the minority
function set_vra_test_pops!(mino)
    for node = 1:vra_base_graph.num_nodes
        vra_base_graph.node_attributes[node]["total"] = 100
        vra_base_graph.node_attributes[node]["mino"] = mino
    end
end

# the VRA score computed from scratch, without any of the energy's caches
function brute_force_vra_score(partition, elections, target, weights)
    score = 0.0
    for (ei, election) in enumerate(elections)
        district_scores = map(1:partition.num_dists) do di
            nodes = findall(==(di), partition.node_to_dist)
            sum(election) do stage
                totals = [sum(partition.graph.node_attributes[n][candidate]
                              for n in nodes) for candidate in stage]
                (maximum(totals) - totals[1])/maximum(totals)
            end
        end
        score += weights[ei]*sum(sort(district_scores)[1:target])
    end
    return score
end

@testset "get_target_vra_districts" begin
    set_vra_test_pops!(30)
    target(n) = get_target_vra_districts(vra_base_graph, n, "total", "mino")

    # a 30% minority share, rounded down
    @test target(1) == 0
    @test target(4) == 1
    @test target(10) == 3
    @test target(14) == 4
end

@testset "build_performant_vra_score" begin
    partition, constraints, rng = build_vra_test_partition(vra_test_votes)
    score(target; weights=[1.0, 1.0]) =
        build_performant_vra_score(vra_base_graph, vra_test_elections;
                                   target_districts=target,
                                   weights=weights)(partition)

    # sorted district scores are [0, 0.1, 0.5, 1.5] for the first election and
    # [0, 0, 0, 1.5] for the second
    @test score(1) == 0
    @test score(2) ≈ 0.1
    @test score(3) ≈ 0.6
    @test score(4) ≈ 2.1 + 1.5
    @test score(4; weights=[2.0, 0.5]) ≈ 2.0*2.1 + 0.5*1.5

    # the target can be derived from population columns instead
    set_vra_test_pops!(75)
    derived = build_performant_vra_score(vra_base_graph, vra_test_elections;
                                         num_dists=4, total_pop_col="total",
                                         mino_pop_col="mino")
    @test derived(partition) ≈ score(3)
    @test_throws AssertionError build_performant_vra_score(vra_base_graph,
                                                          vra_test_elections)

    # the incrementally updated cache should agree with a full recomputation
    f = build_performant_vra_score(vra_base_graph, vra_test_elections;
                                   target_districts=3)
    measure = Measure()
    push_energy!(measure, f, 1.0)
    proposal = [(0.5, build_lifted_tree_cycle_walk(constraints)),
                (0.5, build_internal_forest_walk(constraints))]
    initial_assignment = copy(partition.node_to_dist)
    num_changes = 0
    for _ = 1:200
        previous = copy(partition.node_to_dist)
        run_metropolis_hastings!(partition, proposal, measure, 1, rng)
        num_changes += previous != partition.node_to_dist
        @test f(partition) ≈ brute_force_vra_score(partition,
                                    vra_test_elections, 3, [1.0, 1.0])
    end
    @test num_changes > 0
    @test initial_assignment != partition.node_to_dist
end

@testset "build_performant_vra_report" begin
    partition, _, _ = build_vra_test_partition(vra_test_votes)
    report(; kwargs...) =
        build_performant_vra_report(vra_base_graph, vra_test_elections;
                                    target_districts=2, kwargs...)(partition)

    # district 1 performs in both elections, districts 2 and 4 only in the 
    # second, and district 3 in neither. The report is the target followed by
    # a map from (weighted) elections performed to the number of districts
    @test report() == [2, Dict(2.0 => 1, 1.0 => 2)]

    # weights set how much each election counts towards a district's total
    @test report(weights=[2.0, 1.0]) == [2, Dict(3.0 => 1, 1.0 => 2)]

    set_vra_test_pops!(75)
    derived = build_performant_vra_report(vra_base_graph, vra_test_elections;
                                          num_dists=4, total_pop_col="total",
                                          mino_pop_col="mino")
    @test derived(partition)[1] == 3
end
