# Tests for `CycleWalk.check_matches_atlas`, which compares a run about to be restarted
# with the one an Atlas header records.

@testset "checking a run against an atlas" begin
    constraints = initialize_constraints()
    add_constraint!(constraints, PopulationConstraint(4, 4))
    partition = LinkCutPartition(small_square_graph, constraints, 4;
                                 rng=PCG.PCGStateOneseq(UInt64, 1))
    measure_of(pairs...) = begin
        m = Measure()
        for (energy, weight) in pairs
            push_energy!(m, energy, weight; allow_zero=true)
        end
        m
    end
    measure = measure_of(get_log_spanning_forests => 0.5,
                         get_isoperimetric_score => 0.3)
    differences(atlas, m=measure, c=constraints, p=partition) =
        CycleWalk.atlas_mismatches(atlas, m, c, p)

    mktempdir() do dir
        path = joinpath(dir, "run.jsonl.gz")
        writer = Writer(measure, constraints, partition, path)
        run_metropolis_hastings!(partition, build_bud_walk(constraints), measure, 10,
                                 PCG.PCGStateOneseq(UInt64, 2); writer=writer)
        close_writer(writer)

        @test isempty(differences(path))
        @test CycleWalk.check_matches_atlas(path, measure, constraints,
                                            partition) === nothing

        for other in (measure_of(get_log_spanning_forests => 0.5),   # one missing
                      measure_of(get_log_spanning_forests => 0.5,    # other weight
                                 get_isoperimetric_score => 0.4),
                      Measure())
            @test only(differences(path, other)) |> startswith("energies:")
            @test_throws ArgumentError CycleWalk.check_matches_atlas(
                path, other, constraints, partition)
        end

        wider = initialize_constraints()
        add_constraint!(wider, PopulationConstraint(3, 5))
        @test only(differences(path, measure, wider)) |>
              startswith("population bounds:")

        two = initialize_constraints()
        add_constraint!(two, PopulationConstraint(8, 8))
        halves = LinkCutPartition(small_square_graph, two, 2;
                                  rng=PCG.PCGStateOneseq(UInt64, 3))
        @test any(startswith("districts:"), differences(path, measure, two, halves))
    end

    header(m) = Dict{String, Any}(
        "energies" => [m.descriptions[s] for s in m.scores],
        "energy weights" => [m.weights[s] for s in m.scores],
        "districts" => 4, "population bounds" => [4, 4])
    # a zero weight does not change the measure
    padded = measure_of(get_log_spanning_forests => 0.5,
                        get_isoperimetric_score => 0.3, get_log_linking_edges => 0.0)
    @test isempty(differences(header(padded)))
    # unnamed functions are numbered differently in every session
    unnamed(w) = (m = Measure(); push_energy!(m, (a...; k...) -> 0.0, w); m)
    recorded = header(unnamed(1.0))
    recorded["energies"] = ["#12345"]
    @test isempty(differences(recorded, unnamed(1.0)))
    @test !isempty(differences(recorded, unnamed(2.0)))
    @test_throws ArgumentError differences(Dict{String, Any}())
end
