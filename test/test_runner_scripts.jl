# Runs `examples/run_cyclewalk_toml.jl` and `examples/run_cyclewalk_extend.jl` as a user
# would, each in its own Julia process, once for every `[mcmc] proposal`, on very short
# versions of the shipped Connecticut configs. The scripts activate the project in the
# directory they run from, so they run in a temporary copy of `examples/` whose
# environment points back at this checkout. The copied configs themselves are shortened,
# so that the extension, which reads the config recorded in the atlas, sees the same
# settings as the run did. `examples/run_asmc_toml.jl` is run once, for the flags that
# set where its annealing starts, and `examples/run_ais_toml.jl` and
# `examples/run_ais_extend.jl` once each way an AIS atlas can be extended.

using TOML

"""
Copy what the runner scripts need from `examples/` into `work`.
"""
function copy_runner_examples(work)
    repo = dirname(testdir)
    examples = joinpath(repo, "examples")
    for file in ("run_cyclewalk_toml.jl", "run_cyclewalk_extend.jl",
                 "runtimeParameters.jl", "parameterUtils.jl", "run_asmc_toml.jl",
                 "run_ais_toml.jl", "run_ais_extend.jl", "aisUtils.jl",
                 joinpath("toml", "param_annealed_smc_grid.toml"),
                 joinpath("toml", "param_ais_grid.toml"),
                 joinpath("data", "grid", "grid_graph_10_by_10.json"),
                 joinpath("toml", "param_ct.toml"),
                 joinpath("toml", "param_ct_bud.toml"),
                 joinpath("toml", "param_ct_cycle_bud.toml"),
                 joinpath("data", "ct", "CT_pct20.json"))
        mkpath(dirname(joinpath(work, file)))
        cp(joinpath(examples, file), joinpath(work, file))
    end
    project = TOML.parsefile(joinpath(examples, "Project.toml"))
    project["sources"]["CycleWalk"]["path"] = repo
    open(io -> TOML.print(io, project), joinpath(work, "Project.toml"), "w")
end

"""
Set `settings` (`(table, key) => value`) in the copied config `work/toml/config`.
"""
function shorten_config!(work, config, settings)
    path = joinpath(work, "toml", config)
    params = TOML.parsefile(path)
    for ((table, key), value) in settings
        params[table][key] = value
    end
    open(io -> TOML.print(io, params), path, "w")
end

"""
The header parameters of an atlas.
"""
function atlas_header(path)
    AIO = CycleWalk.AtlasIO
    io = AIO.smartOpen(path, "r")
    atlas = AIO.openAtlas(io)
    close(io)
    return atlas.atlasParam
end

"""
Take the list of command-line settings out of an atlas header, which leaves what a
runner that did not record them would have written.
"""
function forget_cli_overrides!(path)
    AIO = CycleWalk.AtlasIO
    io = AIO.smartOpen(path, "r")
    lines = readlines(io)
    close(io)
    found = findfirst(contains("\"cli_overrides\""), lines)
    header = CycleWalk.JSON.parse(lines[found])
    delete!(header, "cli_overrides")
    lines[found] = CycleWalk.JSON.json(header)
    io = AIO.smartOpen(path, "w")
    foreach(line -> println(io, line), lines)
    close(io)
end

"""
Run `script` in `work` with `args`, and say whether it succeeded; print the end of its
output if it did not.
"""
function runs_cleanly(work, script, args; expect_failure=false)
    julia = joinpath(Sys.BINDIR, Base.julia_exename())
    env = copy(ENV)
    # `Pkg.test` points these at its sandbox; the scripts choose their own project
    delete!(env, "JULIA_LOAD_PATH")
    delete!(env, "JULIA_PROJECT")
    log = joinpath(work, "script.log")
    command = Cmd(`$julia --startup-file=no $script $args`; dir=work)
    # one handle for both streams: opened twice, they overwrite each other
    ok = open(log, "w") do io
        success(pipeline(setenv(command, env; dir=work), stdout=io, stderr=io))
    end
    ok || expect_failure ||
        @info "$script failed" args output=join(last(readlines(log), 40), "\n")
    return ok
end

"""
The sample numbers of the maps of an AIS atlas, and whether it says its weights are
logarithmic.
"""
function atlas_samples(path)
    AIO = CycleWalk.AtlasIO
    io = AIO.smartOpen(path, "r")
    atlas = AIO.openAtlas(io)
    maps = AIO.nextMaps(atlas)
    close(io)
    return [parse(Int, chopprefix(m.name, "sample")) for m in maps],
           get(atlas.atlasParam, "map weights", nothing) == "logarithmic"
end

"""
The chain steps of the maps in an atlas, and whether every map assigns every node to
one of `num_dists` districts.
"""
function atlas_steps(path, num_dists)
    AIO = CycleWalk.AtlasIO
    io = AIO.smartOpen(path, "r")
    maps = AIO.nextMaps(AIO.openAtlas(io))
    close(io)
    complete = all(Set(values(m.districting)) == Set(1:num_dists) for m in maps)
    return [parse(Int, chopprefix(m.name, "step")) for m in maps], complete
end

# [sources], which ties the copied environment to this checkout, needs Julia 1.11
if VERSION < v"1.11"
    @info "skipping the runner script tests: they need Julia 1.11 or later"
else
    @testset "runner scripts" begin
        mktempdir() do work
            copy_runner_examples(work)
            # every run: 2000 chain steps, a map every 500; every extension: 1000 more
            short_bud = [("mcmc", "steps") => 2000, ("run", "out_freq") => 500]
            short_cycle = [("mcmc", "cycle_walk_steps") => 200,
                           ("run", "cycle_walk_out_freq") => 50]
            cases = [
                # restart from the last map, into a new segment
                (config="param_ct.toml", name="ct_cycleWalk", short=short_cycle,
                 extend=["--add_cycle_walk_steps", "100"], segment=true),
                # restart from the checkpoint, into a new segment
                (config="param_ct_bud.toml", name="ct_budWalk", short=short_bud,
                 extend=["--add_steps", "1000", "--from_checkpoint"], segment=true),
                # restart from the checkpoint, appending to the atlas
                (config="param_ct_cycle_bud.toml", name="ct_cycleBud", short=short_bud,
                 extend=["--add_steps", "1000", "--from_checkpoint",
                         "--mode", "append"], segment=false),
            ]
            output = joinpath(work, "output", "ct")
            atlases() = filter(f -> endswith(f, ".jsonl.gz"),
                               isdir(output) ? readdir(output) : String[])
            @testset "$(case.config)" for case in cases
                shorten_config!(work, case.config, case.short)
                args = [joinpath("toml", case.config),
                        "--set", "run.save_checkpoint=true"]
                @test runs_cleanly(work, "run_cyclewalk_toml.jl", args)
                written = filter(startswith(case.name), atlases())
                @test length(written) == 1
                length(written) == 1 || continue
                atlas = joinpath(output, only(written))
                @test atlas_steps(atlas, 5) == ([1, 500, 1000, 1500, 2000], true)

                @test runs_cleanly(work, "run_cyclewalk_extend.jl",
                                   vcat(atlas, case.extend))
                if case.segment
                    new = setdiff(filter(startswith(case.name), atlases()), written)
                    @test length(new) == 1
                    length(new) == 1 || continue
                    @test atlas_steps(joinpath(output, only(new)), 5) ==
                          ([2500, 3000], true)
                else
                    @test atlas_steps(atlas, 5) ==
                          ([1, 500, 1000, 1500, 2000, 2500, 3000], true)
                end
            end

            # A restart without a checkpoint has to apply what the command line changed.
            @testset "extension keeps command-line settings" begin
                weights(path) = atlas_header(path)["energy weights"]
                # run `script` and return the one atlas it adds
                function added(script, args)
                    before = atlases()
                    @test runs_cleanly(work, script, args)
                    return joinpath(output, only(setdiff(atlases(), before)))
                end
                extend(atlas, more...) = vcat(atlas, "--add_cycle_walk_steps", "100",
                                              more...)

                parent = added("run_cyclewalk_toml.jl",
                    [joinpath("toml", "param_ct.toml"), "--iso_weight", "0.3",
                     "--thread_id", "7", "--set", "run.description=kept"])
                listed = atlas_header(parent)["cli_overrides"]
                @test listed["measure.iso_weight"] == 0.3
                @test listed["run.thread_id"] == 7
                @test listed["run.description"] == "kept"

                second = added("run_cyclewalk_extend.jl", extend(parent))
                @test weights(second) == [0.3]
                @test atlas_header(second)["rng_seed"] == 454190 + 15123*7 + 7919*2
                # and a segment hands the settings on to the next
                third = added("run_cyclewalk_extend.jl", extend(second))
                @test weights(third) == [0.3]
                @test atlas_header(third)["rng_seed"] == 454190 + 15123*7 + 7919*3

                # an atlas without the list: stop, until told what the run used
                rm(second); rm(third)
                forget_cli_overrides!(parent)
                before = atlases()
                @test !runs_cleanly(work, "run_cyclewalk_extend.jl", extend(parent);
                                    expect_failure=true)
                @test occursin("this would not continue the run",
                               read(joinpath(work, "script.log"), String))
                @test atlases() == before
                repaired = added("run_cyclewalk_extend.jl",
                                 extend(parent, "--set", "measure.iso_weight=0.3"))
                @test weights(repaired) == [0.3]
                # thread_id comes back from the seed
                @test atlas_header(repaired)["rng_seed"] ==
                      454190 + 15123*7 + 7919*2

                # a deliberate change has to be asked for, and gets its own file
                rm(repaired)
                changed = added("run_cyclewalk_extend.jl",
                    extend(parent, "--set", "measure.iso_weight=0.5",
                           "--change_target"))
                @test weights(changed) == [0.5]
                @test !runs_cleanly(work, "run_cyclewalk_extend.jl",
                    extend(parent, "--change_target", "--mode", "append");
                    expect_failure=true)
            end

            # Multi-member districts, given on the command line: a run, its extension
            # from the checkpoint, what is refused, and a new run from a CSV plan.
            @testset "multi-member districts" begin
                log_text() = read(joinpath(work, "script.log"), String)
                function added(script, args)
                    before = atlases()
                    @test runs_cleanly(work, script, args)
                    return joinpath(output, only(setdiff(atlases(), before)))
                end
                ct = joinpath("toml", "param_ct.toml")
                seats = ["--set", "plans.district_seats=[2,2,1]"]

                atlas = added("run_cyclewalk_toml.jl",
                    vcat(ct, seats, "--set", "run.atlasNameBase=ct_seats",
                         "--set", "run.save_checkpoint=true"))
                @test endswith(atlas, "_seats2-2-1.jsonl.gz")
                header = atlas_header(atlas)
                @test header["districts"] == 3
                @test header["district seats"] == [2, 2, 1]
                @test header["representatives"] == 5
                @test atlas_steps(atlas, 3)[2]

                seg = added("run_cyclewalk_extend.jl",
                    [atlas, "--add_cycle_walk_steps", "100", "--from_checkpoint"])
                @test atlas_header(seg)["district seats"] == [2, 2, 1]
                @test atlas_steps(seg, 3)[2]

                # other seats than the checkpoint's are refused
                @test !runs_cleanly(work, "run_cyclewalk_extend.jl",
                    [seg, "--add_cycle_walk_steps", "100", "--from_checkpoint",
                     "--set", "plans.district_seats=[1,2,2]"]; expect_failure=true)
                @test occursin("was saved with district seats", log_text())

                # the cycle and BUD walks in turn, with seats
                mixed = added("run_cyclewalk_toml.jl",
                    vcat(joinpath("toml", "param_ct_cycle_bud.toml"), seats,
                         "--set", "run.atlasNameBase=ct_seats_mixed"))
                @test occursin("_seats2-2-1", basename(mixed))
                @test atlas_header(mixed)["district seats"] == [2, 2, 1]
                @test atlas_steps(mixed, 3)[2]

                # a new run from the atlas' last plan, written as CSV; the seats are
                # in another order, so the plan's districts are relabelled to fit
                AIO = CycleWalk.AtlasIO
                io = AIO.smartOpen(seg, "r")
                last_map = AIO.nextMaps(AIO.openAtlas(io))[end]
                close(io)
                open(joinpath(work, "start.csv"), "w") do csv
                    println(csv, "NAME,district")
                    for ((name,), d) in last_map.districting
                        println(csv, "\"", replace(name, "\"" => "\"\""), "\",", d)
                    end
                end
                started = added("run_cyclewalk_toml.jl",
                    [ct, "--set", "plans.district_seats=[1,2,2]",
                     "--set", "plans.initial_plan=\"start.csv\"",
                     "--set", "run.atlasNameBase=ct_start"])
                header = atlas_header(started)
                @test header["district seats"] == [1, 2, 2]
                @test header["initial_plan"] == "start.csv"
                @test header["initial_plan_sha256"] ==
                      CycleWalk._graph_hash(joinpath(work, "start.csv"))
                @test atlas_steps(started, 3)[2]
            end

            @testset "AIS extension" begin
                # 5 samples, annealed 20 steps each
                shorten_config!(work, "param_ais_grid.toml",
                                [("ais", "total_steps") => 100,
                                 ("ais", "steps_per_annealing") => 20])
                grid = joinpath(work, "output", "grid")
                ais_atlases() = filter(f -> endswith(f, ".jsonl.gz"),
                                       isdir(grid) ? readdir(grid) : String[])
                @test runs_cleanly(work, "run_ais_toml.jl",
                                   [joinpath("toml", "param_ais_grid.toml")])
                parent = joinpath(grid, only(ais_atlases()))
                @test atlas_samples(parent) == (collect(1:5), true)
                @test isfile(CycleWalk.checkpoint_path(parent))
                log_text() = read(joinpath(work, "script.log"), String)

                # from the checkpoint, into a new segment, and on from that segment
                @test runs_cleanly(work, "run_ais_extend.jl", [parent, "-n", "3"])
                seg2 = joinpath(grid, only(setdiff(ais_atlases(), [basename(parent)])))
                @test endswith(seg2, "_seg2.jsonl.gz")
                @test atlas_samples(seg2) == ([6, 7, 8], true)
                @test runs_cleanly(work, "run_ais_extend.jl", [seg2, "-n", "2"])
                seg3 = replace(seg2, "_seg2" => "_seg3")
                @test atlas_samples(seg3) == ([9, 10], true)
                @test length(atlas_header(seg3)["chain.history"]) == 2

                # what an extension refuses
                refused(args...) = !runs_cleanly(work, "run_ais_extend.jl",
                                                 [parent, "-n", "2", args...];
                                                 expect_failure=true)
                @test refused("--set", "ais.steps_per_annealing=40")
                @test occursin("--change_schedule", log_text())
                @test refused("--set", "measure.gamma=0.5")
                @test occursin("would change what the run samples", log_text())
                @test refused("--fresh")
                @test occursin("needs a --burn_in", log_text())
                @test atlas_samples(parent) == (collect(1:5), true)

                # appended in place, with a longer schedule, then a fresh base chain
                @test runs_cleanly(work, "run_ais_extend.jl",
                    [parent, "-n", "2", "--mode", "append", "--change_schedule",
                     "--set", "ais.steps_per_annealing=40"])
                @test atlas_samples(parent) == (collect(1:7), true)
                @test isfile(parent * ".lineage.json")
                @test runs_cleanly(work, "run_ais_extend.jl",
                    [parent, "-n", "2", "--mode", "rewrite", "--fresh", "-b", "50"])
                @test atlas_samples(parent) == (collect(1:9), true)
                @test atlas_header(parent)["chain.parameters"]["first_sample"] == 8
            end

            @testset "SMC start flags" begin
                args = [joinpath("toml", "param_annealed_smc_grid.toml"),
                        "--particles", "4", "--blocks", "2", "--rejuv", "5",
                        "--init-steps", "5", "--collect-steps", "0",
                        "--gamma-start", "0.5", "--iso-start", "0.2"]
                @test runs_cleanly(work, "run_asmc_toml.jl", args)
                @test occursin("base γ=0.5 iso=0.2",
                               read(joinpath(work, "script.log"), String))
                written = readdir(joinpath(work, "output", "validation"))
                @test occursin("_gammastart0.5_isostart0.2", only(written))
                @test !runs_cleanly(work, "run_asmc_toml.jl",
                                    vcat(args, "--temper", "path");
                                    expect_failure=true)
                @test occursin("--gamma-start applies to temper",
                               read(joinpath(work, "script.log"), String))
            end
        end
    end
end
