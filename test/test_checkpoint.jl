# Tests for end-of-run checkpoints (src/io/checkpoint.jl).

@testset "checkpoints" begin
    graph = small_square_graph
    graph_file = small_square_json
    constraints = measure_constraints
    proposal = [(0.5, build_lifted_tree_cycle_walk(constraints)),
                (0.5, build_internal_forest_walk(constraints))]
    make_measure() = (m = Measure();
                      push_energy!(m, get_log_spanning_forests, 1.0);
                      push_energy!(m, get_isoperimetric_score, 0.3); m)

    forest(p) = Set(Set((CycleWalk.src(e), CycleWalk.dst(e)))
                    for r in p.district_roots
                    for e in CycleWalk.get_connected_edge_list(p.lct.nodes[r]))

    # the boundary edges, ignoring which end of each is listed first
    boundary(p) = Dict(pair => Set(Set((e.src, e.dst)) for e in edges)
                       for (pair, edges) in p.cross_district_edges)

    function run_and_save(dir; tag=nothing, walk=proposal)
        rng = PCG.PCGStateOneseq(UInt64, 91)
        partition = LinkCutPartition(graph, constraints, 4; rng=rng)
        run_metropolis_hastings!(partition, walk, make_measure(), 2_000, rng)
        path = checkpoint_path(joinpath(dir, "a.jsonl.gz"); tag=tag)
        save_checkpoint(path, partition, rng; step=2_000, proposal=walk,
                        graph_file=graph_file,
                        config="x = 1\n", metadata=Dict("segment" => 1))
        return path, partition, rng
    end

    @testset "file names" begin
        @test checkpoint_path("d/a.jsonl.gz") == "d/a.jsonl.gz.checkpoint.json"
        @test checkpoint_path("d/a.jsonl.gz"; tag="warm-1") ==
              "d/a.jsonl.gz.warm-1.checkpoint.json"
        @test_throws ArgumentError checkpoint_path("a"; tag="x/y")
        @test_throws ArgumentError checkpoint_path("a"; tag="")
    end

    @testset "a restored chain has the saved state" begin
        mktempdir() do dir
            path, partition, rng = run_and_save(dir; tag="t")
            cp = load_checkpoint(path)
            @test cp.step == 2_000
            @test cp.config == "x = 1\n"
            @test cp.metadata["segment"] == 1

            restored = restore_partition(cp, graph; graph_file=graph_file)
            @test restored.node_to_dist == partition.node_to_dist
            @test restored.district_roots == partition.district_roots
            @test forest(restored) == forest(partition)
            @test boundary(restored) == boundary(partition)
            @test get_log_energy(restored, make_measure()) ≈
                  get_log_energy(partition, make_measure())
            @test restore_rng(cp).state == rng.state
        end
    end

    @testset "restarting twice gives the same chain: $name" for (name, walk) in
            (("cycle walk", proposal), ("bud walk", build_bud_walk(constraints)))
        mktempdir() do dir
            path, saved, _ = run_and_save(dir; walk=walk)
            @test boundary(restore_partition(load_checkpoint(path), graph)) ==
                  boundary(saved)
            function resume()
                cp = load_checkpoint(path)
                p = restore_partition(cp, graph)
                rng = restore_rng(cp)
                run_metropolis_hastings!(p, walk, make_measure(),
                                         (cp.step + 1, cp.step + 5_000), rng)
                @test satisfies_constraints(p, constraints; check_population=true)
                return p.node_to_dist, rng.state
            end
            @test resume() == resume()
        end
    end

    @testset "the BUD marked tree and the walk's name are saved" begin
        mktempdir() do dir
            path, partition, _ = run_and_save(dir; walk=build_bud_walk(constraints))
            cp = load_checkpoint(path)
            @test cp.data["proposal"] == "bud_walk"
            tree(p) = p.energy_data[CycleWalk.QuotientTreeData]
            restored = restore_partition(cp, graph)
            @test tree(restored).edges == tree(partition).edges
            @test tree(restored).ends == tree(partition).ends
            @test tree(restored).identifier == restored.identifier

            path, _, _ = run_and_save(dir)
            cp = load_checkpoint(path)
            @test [x["proposal"] for x in cp.data["proposal"]] ==
                  ["two_tree_cycle_walk", "one_tree_cycle_walk"]
            @test !haskey(restore_partition(cp, graph).energy_data,
                          CycleWalk.QuotientTreeData)
        end
    end

    @testset "mismatches are refused" begin
        mktempdir() do dir
            path, partition, _ = run_and_save(dir)
            other = joinpath(dir, "other.json")
            write(other, read(graph_file, String) * "\n")
            @test_throws ArgumentError restore_partition(load_checkpoint(path), graph;
                                                         graph_file=other)
            write(other, "{}")
            @test_throws ArgumentError load_checkpoint(other)
            @test_throws ArgumentError load_checkpoint(joinpath(dir, "missing.json"))
            @test_throws ArgumentError save_checkpoint(
                path, partition, PCG.PCGStateOneseq(UInt32, 1); step=1)
        end
    end
end
