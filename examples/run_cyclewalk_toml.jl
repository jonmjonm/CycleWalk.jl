# Example script to run CycleWalk with parameters from a TOML file. `[mcmc] proposal`
# picks the walk: the cycle walk (default), the BUD walk, or "cycle_bud", which takes
# turns between them.
#
# julia run_cyclewalk_toml.jl toml/param_ct.toml
# julia run_cyclewalk_toml.jl toml/param_ct_bud.toml
# julia run_cyclewalk_toml.jl toml/param_ct_cycle_bud.toml
# julia run_cyclewalk_toml.jl toml/param_grid10x10.toml
# julia run_cyclewalk_toml.jl toml/param_hex10x10.toml
# julia run_cyclewalk_toml.jl toml/param_nc_seats.toml     # multi-member districts
# julia run_cyclewalk_toml.jl toml/param_grid4x4.toml --thread_id 200 --two_cycle_walk_frac .1 --cycle_walk_steps 1e4

import Pkg
Pkg.activate(".")
Pkg.instantiate()

using RandomNumbers
using CycleWalk
using LinearAlgebra

using UnPack, TOML, ArgMacros
include("runtimeParameters.jl") # see this file for parsing commandline args and passed toml data.
                                # It also set some variables derived from the toml data or commandline args

# optionally pin BLAS threads (the spanning-forest log-determinant is BLAS-bound;
# threaded BLAS can speed a single serial chain on large-district graphs)
blas_threads > 0 && BLAS.set_num_threads(blas_threads)


base_graph, graph = build_run_graph(params, derived_params)

# the population constraint, per seat, and the seat vector of a multi-member run
constraints = build_run_constraints(graph, derived_params)

rng = PCG.PCGStateOneseq(UInt64, rng_seed)
# a random plan, or the one [plans] initial_plan names
partition = build_initial_partition(graph, constraints, derived_params, rng);
# record where a supplied plan came from, so the run can be traced to its start
if initial_plan !== nothing
    ad_param["initial_plan"] = initial_plan
    ad_param["initial_plan_sha256"] = CycleWalk._graph_hash(initial_plan)
end

proposal, main_walk = build_run_proposal(derived_params, constraints)

measure = build_measure(measure_specs, measure_params;
                        context=(graph=graph, base_graph=base_graph,
                                 num_dists=num_dists, pop_col=pop_col))

@show output_file_path
writer = Writer(measure, constraints, partition, output_file_path;
                additional_parameters=ad_param,
                output_districting=output_districting,
                io_mode=io_mode, description=description,
                config_file=toml_config_file,
                atlas_format_version=atlas_format_version)
for stat in writer_stats
    fnct = getfield(CycleWalk, Symbol(stat))
    push_writer!(writer, fnct)
end

run_diagnostics = build_run_diagnostics(derived_params, proposal, main_walk)

walk_title = Dict("bud" => "the BUD walk", "cycle_walk" => "CycleWalk",
                  "cycle_bud" => "CycleWalk mixed with the BUD walk")[walk]
println("\n\nRunning $walk_title with $steps steps, output every $outfreq steps")
walk == "cycle_bud" &&
    println("BUD steps: $(derived_params.bud_share) of all steps, in blocks of " *
            "$(derived_params.bud_block)")
walk == "bud" ||
    println("Using $two_cycle_walk_frac fraction of two_cycle_walk proposals")
println("Using $gamma gamma and $iso_weight iso_weight")
println("Using $num_dists districts and $pop_dev population deviation")
district_seats === nothing ||
    println("Multi-member districts: seats $district_seats, $num_seats in all " *
            "(population deviation per seat)")

run_walk!(derived_params, partition, proposal, measure, steps, rng,
          writer=writer, output_freq=outfreq,
          run_diagnostics=run_diagnostics, seed=rng_seed);
                        
close_writer(writer)
println("CycleWalk completed. Output written to $output_file_path")

# [run] save_checkpoint / checkpoint_tag: save the final state, to restart from with
# `run_cyclewalk_extend.jl <atlas> --from_checkpoint`.
if checkpoint_file !== nothing
    save_checkpoint(checkpoint_file, partition, rng; step=steps, proposal=proposal,
                    graph_file=pctGraphPath,
                    # the config as run, command-line overrides included
                    config=sprint(TOML.print, params),
                    district_seats=district_seats,
                    metadata=Dict{String, Any}(
                        "atlas"                       => basename(output_file_path),
                        "atlas_date"                  => writer.atlas.date,
                        "atlas_format_version"        => atlas_format_version,
                        "segment"                     => 1,
                        "cli_overrides"               => cli_overrides,
                        "rng_seed"                    => rng_seed,
                        length_key                    => run_length,
                        "cumulative_"*length_key      => run_length,
                        "chain.history"               => Any[]))
    println("Checkpoint written to $checkpoint_file")
end

