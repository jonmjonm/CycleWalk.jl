# Multi-member districts, phase 4: running them from a TOML config. The `[plans]` keys
# `district_seats` and `initial_plan` (examples/parameterUtils.jl), what the runners
# refuse, the Atlas header, the check that a restart matches its atlas, and checkpoints.
# Uses the 4x4 grid (16 nodes of population 1) from runtests.jl and `seat_constraints`
# from test_district_seats.jl.

isdefined(Main, :plan_district_seats) ||
    include(joinpath(dirname(testdir), "examples", "parameterUtils.jl"))

# the node names of the 4x4 grid, in node order
grid_names() = [string(small_square_base_graph.node_attributes[ni]["pct"])
                for ni in 1:small_square_base_graph.num_nodes]

# a plan of the 4x4 grid as each node's district, written to a CSV file
function write_plan_csv(path, districts; names=grid_names())
    open(path, "w") do io
        println(io, "pct,district,note")
        for (name, d) in zip(names, districts)
            println(io, "\"", name, "\",", d, ",x")   # grid names hold commas
        end
    end
    return path
end

# the districts of a partition as a set of node sets, which ignores the labels
districting(p) = Set(Set(findall(==(d), p.node_to_dist)) for d in 1:p.num_dists)

# a valid plan of the grid into 4 districts of 4 nodes (node order is not row order,
# so a plan cannot be written down by node number)
grid_plan4() = LinkCutPartition(small_square_graph, measure_constraints, 4;
                                rng=PCG.PCGStateOneseq(UInt64, 3)).node_to_dist

@testset "district_seats and num_dists in [plans]" begin
    plans(kv...) = Dict{String, Any}(kv...)
    @test plan_district_seats(plans("num_dists" => 4)) == (nothing, 4, 4)
    @test plan_district_seats(plans("district_seats" => [4, 5, 5])) == ([4, 5, 5], 3, 14)
    # num_dists may be the number of districts or of seats, so a single-member config
    # takes seats from the command line alone
    @test plan_district_seats(plans("district_seats" => [4, 5, 5], "num_dists" => 3)) ==
          ([4, 5, 5], 3, 14)
    @test plan_district_seats(plans("district_seats" => [4, 5, 5], "num_dists" => 14)) ==
          ([4, 5, 5], 3, 14)
    @test_throws ErrorException plan_district_seats(
        plans("district_seats" => [4, 5, 5], "num_dists" => 5))
    @test_throws ErrorException plan_district_seats(plans())
    for bad in (Int[], [2, 0], [1.5, 2], "4,5,5", 4)
        @test_throws ErrorException plan_district_seats(plans("district_seats" => bad))
    end

    @test initial_plan_path(plans()) === nothing
    @test initial_plan_path(plans("initial_plan" => "a/b.csv")) == "a/b.csv"
    @test initial_plan_path(plans("initial_plan" => ["a", "b.csv"])) ==
          joinpath("a", "b.csv")
    @test_throws ErrorException initial_plan_path(plans("initial_plan" => 3))
end

@testset "what a seated run refuses" begin
    specs = [CycleWalk.EnergySpec("get_log_spanning_forests"; weight=1.0)]
    @test refuse_with_district_seats("cycle_walk", specs) === nothing
    @test_throws ErrorException refuse_with_district_seats("bud", specs)
    @test_throws ErrorException refuse_with_district_seats("cycle_bud", specs)
    for name in ("build_coi_score", "CycleWalk.build_mcd_score")
        @test_throws ErrorException refuse_with_district_seats(
            "cycle_walk", [CycleWalk.EnergySpec(name; weight=0.5)])
    end

    # the other runners do not read the keys, so they refuse them
    @test refuse_plan_keys(Dict("plans" => Dict{String, Any}("num_dists" => 4)),
                           "x.jl") === nothing
    for key in ("district_seats", "initial_plan")
        @test_throws ErrorException refuse_plan_keys(
            Dict("plans" => Dict{String, Any}(key => 1)), "x.jl")
    end
end

@testset "derive_params with district_seats" begin
    params = TOML.parsefile(joinpath(dirname(testdir), "examples", "toml",
                                     "param_grid4x4.toml"))
    params["plans"]["map_directory"] = [testdir, "test_graphs"]
    params["plans"]["map_file"] = "4x4pct_2x2cnty.json"
    params["plans"]["district_seats"] = [2, 1, 1]
    delete!(params["plans"], "num_dists")
    p = derive_params(params, "cfg.toml"; make_output_dir=false)
    @test (p.district_seats, p.num_dists, p.num_seats) == ([2, 1, 1], 3, 4)
    @test p.initial_plan === nothing
    @test endswith(p.atlasName, "_2treeCycleWalk_0.3_seats2-1-1.jsonl.gz")

    params["mcmc"]["proposal"] = "bud"
    params["mcmc"]["steps"] = 10
    params["run"]["out_freq"] = 5
    delete!(params["mcmc"], "cycle_walk_steps")
    delete!(params["mcmc"], "two_cycle_walk_frac")
    delete!(params["run"], "cycle_walk_out_freq")
    @test_throws ErrorException derive_params(params, "cfg.toml"; make_output_dir=false)

    # without seats nothing changes
    params = TOML.parsefile(joinpath(dirname(testdir), "examples", "toml",
                                     "param_grid4x4.toml"))
    params["plans"]["map_directory"] = [testdir, "test_graphs"]
    params["plans"]["map_file"] = "4x4pct_2x2cnty.json"
    p = derive_params(params, "cfg.toml"; make_output_dir=false)
    @test (p.district_seats, p.num_dists, p.num_seats) == (nothing, 4, 4)
    @test !occursin("_seats", p.atlasName)
end

@testset "reading a plan from CSV" begin
    @test csv_fields("a,b,c") == ["a", "b", "c"]
    @test csv_fields("\"DAVIDSON_12,14\",3,4\r") == ["DAVIDSON_12,14", "3", "4"]
    @test csv_fields("\"say \"\"hi\"\"\",1") == ["say \"hi\"", "1"]
    @test csv_fields("a,,c") == ["a", "", "c"]

    mktempdir() do dir
        names = grid_names()
        districts = [1 + (i - 1) ÷ 4 for i in 1:16]
        path = write_plan_csv(joinpath(dir, "plan.csv"), districts)
        plan = read_plan_csv(path, "pct")
        @test plan == Dict((n,) => d for (n, d) in zip(names, districts))

        @test_throws ErrorException read_plan_csv(path, "uid")       # no such column
        @test_throws ErrorException read_plan_csv(joinpath(dir, "none.csv"), "pct")
        twice = write_plan_csv(joinpath(dir, "twice.csv"), [1, 1];
                               names=[names[1], names[1]])
        @test_throws ErrorException read_plan_csv(twice, "pct")
        word = write_plan_csv(joinpath(dir, "word.csv"), ["one"]; names=names[1:1])
        @test_throws ErrorException read_plan_csv(word, "pct")
    end
end

@testset "constraints and initial plan from a config" begin
    base = (pop_dev=0.0, initial_plan=nothing)
    c = build_run_constraints(small_square_graph,
                              (; base..., num_seats=4, district_seats=nothing))
    @test !has_district_seats(c) && c.population_constraint.max_pop == 4
    c = build_run_constraints(small_square_graph,
                              (; base..., num_seats=4, district_seats=[2, 1, 1]))
    @test c.seats == [2, 1, 1] && c.population_constraint.max_pop == 4   # per seat

    p = (; base..., num_seats=4, num_dists=3, district_seats=[2, 1, 1])
    drawn = build_initial_partition(small_square_graph, c, p,
                                    PCG.PCGStateOneseq(UInt64, 5))
    @test district_pops(drawn) == [8, 4, 4]

    mktempdir() do dir
        # the drawn plan, written with its 2-seat district labelled 3
        swap = [3, 2, 1]
        path = write_plan_csv(joinpath(dir, "plan.csv"),
                              [swap[d] for d in drawn.node_to_dist])
        loaded = build_initial_partition(small_square_graph, c,
                                         (; p..., initial_plan=path),
                                         PCG.PCGStateOneseq(UInt64, 6))
        @test districting(loaded) == districting(drawn)
        @test district_pops(loaded) == [8, 4, 4]       # relabelled to fit the seats

        # a plan that does not fit the seats, or has another number of districts
        stripes = grid_plan4()
        four = write_plan_csv(joinpath(dir, "four.csv"), stripes)
        @test_throws ErrorException build_initial_partition(
            small_square_graph, c, (; p..., initial_plan=four),
            PCG.PCGStateOneseq(UInt64, 6))

        # without seats the plan is used with its own labels
        single = build_run_constraints(small_square_graph,
                                       (; base..., num_seats=4, district_seats=nothing))
        loaded = build_initial_partition(
            small_square_graph, single,
            (; base..., num_seats=4, num_dists=4, district_seats=nothing,
             initial_plan=four), PCG.PCGStateOneseq(UInt64, 6))
        @test loaded.node_to_dist == stripes
    end
end

@testset "a supplied plan must be a plan of the graph" begin
    names = grid_names()
    stripes = grid_plan4()
    plan(ds; ns=names) = Dict{Tuple{Vararg{String}}, Int}((n,) => d
                                                          for (n, d) in zip(ns, ds))
    check(a) = CycleWalk.check_supplied_plan(small_square_base_graph, "pct", a)
    @test check(plan(stripes)) === nothing
    @test_throws ArgumentError check(plan(stripes[1:15]; ns=names[1:15]))   # missing
    extra = plan(stripes)
    extra[("not a node",)] = 1
    @test_throws ArgumentError check(extra)
    @test_throws ArgumentError check(plan(replace(stripes, 4 => 5)))        # 1,2,3,5
    # two corners (the nodes of degree 2, no two adjacent) as one district
    g = small_square_base_graph.simple_graph
    corner = filter(v -> length(CycleWalk.neighbors(g, v)) == 2, 1:16)
    corners = fill(2, 16)
    corners[corner[1:2]] .= 1
    @test_throws ArgumentError check(plan(corners))
    @test_throws ArgumentError LinkCutPartition(
        small_square_graph, measure_constraints, plan(corners))
end

@testset "atlas header, atlas check and checkpoints with seats" begin
    c = seat_constraints([2, 1, 1])
    rng = PCG.PCGStateOneseq(UInt64, 17)
    partition = LinkCutPartition(small_square_graph, c, 3; rng=rng)
    mktempdir() do dir
        path = joinpath(dir, "seats.jsonl.gz")
        writer = Writer(Measure(), c, partition, path; include_script=false)
        close_writer(writer)
        AIO = CycleWalk.AtlasIO
        io = AIO.smartOpen(path, "r")
        header = AIO.openAtlas(io).atlasParam
        close(io)
        @test header["districts"] == 3
        @test header["district seats"] == [2, 1, 1]
        @test header["representatives"] == 4
        @test header["population bounds"] == [4, 4]
        @test header["district population bounds"] == [[8, 8], [4, 4], [4, 4]]

        @test isempty(CycleWalk.atlas_mismatches(path, Measure(), c, partition))
        other = seat_constraints([1, 2, 1])
        @test length(CycleWalk.atlas_mismatches(path, Measure(), other, partition)) == 1
        # a single-member run is not the same run either
        single = initialize_constraints()
        add_constraint!(single, PopulationConstraint(small_square_graph, 4, 0.0))
        @test any(contains("district seats"),
                  CycleWalk.atlas_mismatches(path, Measure(), single, partition))

        walk = build_two_tree_cycle_walk(c)
        run_metropolis_hastings!(partition, walk, Measure(), 200, rng)
        cp = checkpoint_path(path)
        save_checkpoint(cp, partition, rng; step=200, district_seats=c.seats)
        saved = load_checkpoint(cp)
        restored = restore_partition(saved, small_square_graph; district_seats=[2, 1, 1])
        @test restored.node_to_dist == partition.node_to_dist
        @test_throws ArgumentError restore_partition(saved, small_square_graph;
                                                     district_seats=[1, 2, 1])
        @test_throws ArgumentError restore_partition(saved, small_square_graph)
        # and a checkpoint without seats cannot restart a seated run
        save_checkpoint(cp, partition, rng; step=200)
        @test_throws ArgumentError restore_partition(load_checkpoint(cp),
                                                     small_square_graph;
                                                     district_seats=[2, 1, 1])
    end
end
