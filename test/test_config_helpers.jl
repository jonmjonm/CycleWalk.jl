# Tests for the config plumbing the example runners share (examples/parameterUtils.jl):
# the generic `--set` command-line overrides, the file-name tag that keeps a sweep from
# writing every point to one path, and the guard that refuses to truncate an Atlas that
# is already there.
#
# These live in examples/, which has its own environment that Pkg.test() never runs, so
# the file is included directly here.

using TOML, UnPack
using DataStructures: OrderedDict
include(joinpath(dirname(@__DIR__), "examples", "parameterUtils.jl"))

@testset "config helpers" begin
    @testset "take_flag! removes a flag ArgMacros was not told about" begin
        argv = ["cfg.toml", "--overwrite", "--thread_id", "3"]
        @test take_flag!(argv, "--overwrite")
        @test argv == ["cfg.toml", "--thread_id", "3"]
        @test !take_flag!(argv, "--overwrite")
        @test argv == ["cfg.toml", "--thread_id", "3"]
        # every occurrence, not just the first
        repeated = ["--overwrite", "a", "--overwrite"]
        @test take_flag!(repeated, "--overwrite")
        @test repeated == ["a"]
    end

    @testset "--set is lifted out of ARGS and typed by TOML" begin
        argv = ["cfg.toml", "--set", "measure.vra_weight=2.0",
                "--thread_id", "3", "--set", "plans.num_dists=4"]
        overrides = take_set_overrides!(argv)
        # what ArgMacros goes on to parse no longer contains them
        @test argv == ["cfg.toml", "--thread_id", "3"]
        @test collect(keys(overrides)) == ["measure.vra_weight", "plans.num_dists"]
        # TOML's own types, not strings
        @test overrides["measure.vra_weight"] === 2.0
        @test overrides["plans.num_dists"] === 4
    end

    @testset "values get the types the config file would have given them" begin
        @test parse_toml_value("2.0") === 2.0
        @test parse_toml_value("4") === 4
        @test parse_toml_value("1e6") === 1.0e6
        @test parse_toml_value("true") === true
        @test parse_toml_value("[\"a\", \"b\"]") == ["a", "b"]
        @test parse_toml_value("\"quoted\"") == "quoted"
        # text that is not valid TOML is taken as a plain string, so a description
        # does not have to survive shell quoting
        @test parse_toml_value("hello") == "hello"
        @test parse_toml_value("a description with spaces") ==
              "a description with spaces"
    end

    @testset "--set applies to the parsed config" begin
        params = Dict{String, Any}(
            "measure" => Dict{String, Any}("gamma" => 1.0),
            "plans"   => Dict{String, Any}("num_dists" => 2))
        apply_set_overrides!(params, OrderedDict{String, Any}(
            "measure.gamma"      => 3.0,      # an existing key
            "measure.vra_weight" => 2.0,      # a new one: the point of --set
            "plans.num_dists"    => 4))
        @test params["measure"]["gamma"] == 3.0
        @test params["measure"]["vra_weight"] == 2.0
        @test params["plans"]["num_dists"] == 4
    end

    @testset "--set refuses what it cannot mean" begin
        params = Dict{String, Any}("measure" => Dict{String, Any}("gamma" => 1.0))

        # tables are fixed, so a table that does not exist is a typo, not a section
        err = try
            apply_set_overrides!(params,
                OrderedDict{String, Any}("measur.gamma" => 2.0)); nothing
        catch e; e end
        @test err !== nothing
        @test occursin("measur", err.msg)
        @test occursin("measure", err.msg)      # says what tables there are

        # a value set twice, two ways, is an error rather than a silent winner
        err2 = try
            apply_set_overrides!(params, OrderedDict{String, Any}("measure.gamma" => 2.0);
                named_flags=Dict("measure.gamma" => (3.0, "--gamma"))); nothing
        catch e; e end
        @test err2 !== nothing
        @test occursin("--gamma", err2.msg)

        # …but the same flag left unset is no conflict
        apply_set_overrides!(params, OrderedDict{String, Any}("measure.gamma" => 2.0);
                             named_flags=Dict("measure.gamma" => (nothing, "--gamma")))
        @test params["measure"]["gamma"] == 2.0
    end

    @testset "malformed --set is rejected" begin
        @test_throws ErrorException take_set_overrides!(["--set"])
        @test_throws ErrorException take_set_overrides!(["--set", "novalue"])
        @test_throws ErrorException take_set_overrides!(["--set", "gamma=2.0"])
    end

    @testset "the file name carries every parameter the measure reads" begin
        cfg = Dict{String, Any}(
            "gamma" => 1.0, "vra_weight" => 2.0, "unused" => 7.0,
            "energy" => [
                Dict{String, Any}("name" => "get_log_spanning_forests",
                                  "weight" => "gamma"),
                Dict{String, Any}("name" => "get_log_district_trees",
                                  "weight" => "2*vra_weight")])
        specs = energy_specs(cfg)
        pars = measure_parameters(cfg)

        # gamma is excluded: the runners tag it themselves, from the measure
        @test parameter_tag(specs, pars) == "_vra_weight2.0"
        # a parameter nothing reads cannot change the target, so it is not in the name
        @test !occursin("unused", parameter_tag(specs, pars))

        # two points of a sweep must not produce the same tag
        low  = parameter_tag(specs, merge(pars, Dict("vra_weight" => 2.0)))
        high = parameter_tag(specs, merge(pars, Dict("vra_weight" => 5.0)))
        @test low != high

        # exact formatting: %g would print these the same and let them collide
        a = parameter_tag(specs, merge(pars, Dict("vra_weight" => 0.3333333)))
        b = parameter_tag(specs, merge(pars, Dict("vra_weight" => 0.3333334)))
        @test a != b
        @test parameter_tag(specs, merge(pars, Dict("vra_weight" => 0.1+0.2))) ==
              "_vra_weight0.30000000000000004"

        # a zero weight contributes no energy, so it contributes no tag
        @test parameter_tag(specs, merge(pars, Dict("vra_weight" => 0))) == ""
        # sorted, so one config always gives one path
        multi = energy_specs(Dict{String, Any}(
            "b_param" => 1.0, "a_param" => 2.0,
            "energy" => [
                Dict{String, Any}("name" => "get_log_spanning_forests",
                                  "weight" => "b_param"),
                Dict{String, Any}("name" => "get_log_district_trees",
                                  "weight" => "a_param")]))
        @test parameter_tag(multi, Dict{String, Any}("a_param" => 2.0,
                                                     "b_param" => 1.0)) ==
              "_a_param2.0_b_param1.0"
    end

    @testset "ensure_writable refuses to truncate an existing atlas" begin
        mktempdir() do dir
            path = joinpath(dir, "atlas.jsonl.gz")

            # nothing there yet: fine
            @test ensure_writable(path, "w") == path

            write(path, "existing output")
            err = try ensure_writable(path, "w"); nothing catch e; e end
            @test err !== nothing
            @test occursin("already exists", err.msg)
            @test read(path, String) == "existing output"   # untouched

            # explicitly asked for, or appending, or a different path: allowed
            @test ensure_writable(path, "w"; overwrite=true) == path
            @test ensure_writable(path, "a") == path
            @test ensure_writable(joinpath(dir, "other.jsonl.gz"), "w") ==
                  joinpath(dir, "other.jsonl.gz")
        end
    end
end

@testset "annealing start flags of the SMC runner" begin
    forests, iso = "get_log_spanning_forests", "get_isoperimetric_score"
    specs() = [EnergySpec(forests; weight="gamma"),
               EnergySpec(iso; weight=0.3, weight_path="0.3*t")]
    apply!(s, value, temper="linear"; energy=forests) =
        apply_start_flag!(s, energy, "gamma_start", value, temper; flag="--gamma-start")

    s = apply!(specs(), 0.5)
    @test energy_weight_start(s, forests, Dict()) == 0.5
    @test s[1].weight == "gamma"
    # a linear run does not read weight_path, so the start replaces it
    s = apply!(specs(), 0.1; energy=iso)
    @test (s[2].weight_start, s[2].weight_path) == (0.1, nothing)
    # no flag: nothing changes, under either temper
    @test apply!(specs(), nothing, "path")[1].weight_start === nothing
    # a flag that could have no effect is an error
    @test_throws ArgumentError apply!(specs(), 0.5, "path")
    @test_throws ArgumentError apply!(specs()[2:2], 0.5)
    # a config that names the parameter already reads it from [measure]
    named = [EnergySpec(forests; weight="gamma", weight_start="2*gamma_start")]
    @test apply!(named, 0.5)[1].weight_start == "2*gamma_start"
end

@testset "walk, edge weight and graph settings of the TOML runners" begin
    cycle = Dict{String, Any}(
        "mcmc" => Dict{String, Any}("cycle_walk_steps" => 100,
                                    "two_cycle_walk_frac" => 0.5),
        "run"  => Dict{String, Any}("cycle_walk_out_freq" => 10))
    w = walk_parameters(cycle)
    @test (w.walk, w.steps, w.outfreq, w.length_key) ==
          ("cycle_walk", 200, 20, "cycle_walk_steps")

    bud = Dict{String, Any}(
        "mcmc" => Dict{String, Any}("proposal" => "bud", "steps" => 1e3),
        "run"  => Dict{String, Any}("out_freq" => 50))
    w = walk_parameters(bud)
    @test (w.walk, w.steps, w.outfreq, w.length_key) == ("bud", 1000, 50, "steps")
    @test (w.wilson_prob, w.updown_steps) == (0.0, 0)
    bud["mcmc"]["cycle_walk_steps"] = 5
    @test_throws ErrorException walk_parameters(bud)
    delete!(bud["mcmc"], "cycle_walk_steps")
    bud["mcmc"]["bud_share"] = 0.2
    @test_throws ErrorException walk_parameters(bud)
    delete!(bud["mcmc"], "bud_share")
    bud["mcmc"]["proposal"] = "bad"
    @test_throws ErrorException walk_parameters(bud)

    both = Dict{String, Any}(
        "mcmc" => Dict{String, Any}("proposal" => "cycle_bud", "steps" => 1e3,
                                    "two_cycle_walk_frac" => 0.1,
                                    "bud_share" => 0.2, "bud_block" => 100),
        "run" => Dict{String, Any}("out_freq" => 50))
    w = walk_parameters(both)
    @test (w.walk, w.steps, w.outfreq, w.length_key) ==
          ("cycle_bud", 1000, 50, "steps")
    @test (w.two_cycle_walk_frac, w.bud_share, w.bud_block) == (0.1, 0.2, 100)
    for (key, value) in ("bud_share" => 1.0, "bud_block" => 0,
                         "cycle_walk_steps" => 5)
        bad = deepcopy(both)
        bad["mcmc"][key] = value
        @test_throws ErrorException walk_parameters(bad)
    end

    @test edge_weight_settings(Dict{String, Any}()) === nothing
    table(t) = Dict{String, Any}("edge_weights" => Dict{String, Any}(t...))
    @test edge_weight_settings(table(["column" => "county", "cross_scale" => 4])) ==
          (column="county", cross_scale=4.0)
    @test_throws ErrorException edge_weight_settings(table(["column" => "county"]))
    @test_throws ErrorException edge_weight_settings(
        table(["column" => "county", "cross_scale" => 0]))

    # only edges that cross the column's boundaries are scaled
    p = (pctGraphPath=small_square_json, pop_col="pop",
         node_data=small_square_node_data, area_col="area",
         node_border_col="border_length", edge_perimeter_col="length",
         geo_units=["pct"], edge_weights=(column="county", cross_scale=4.0))
    base_graph, graph = build_run_graph(Dict{String, Any}("plans" => Dict()), p)
    sampled = graph.graphs_by_level[end]
    county(i) = sampled.node_attributes[i]["county"]
    w = sampled.simple_graph.weights
    pairs = [(i, j) for i in 1:16 for j in 1:16 if w[i, j] != 0]
    @test all(w[i, j] == (county(i) == county(j) ? 1.0 : 0.25) for (i, j) in pairs)
    @test any(county(i) != county(j) for (i, j) in pairs)
end
