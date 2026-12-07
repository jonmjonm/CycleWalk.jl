# Example script to run CycleWalk with parameters from a TOML file
#
# julia run_cyclewalk_toml.jl toml/param_ct.toml
# julia run_cyclewalk_toml.jl toml/param_grid10x10.toml
# julia run_cyclewalk_toml.jl toml/param_hex10x10.toml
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


base_graph = BaseGraph(pctGraphPath, pop_col, inc_node_data=node_data,
                       area_col=area_col, node_border_col=node_border_col,
                       edge_perimeter_col=edge_perimeter_col)
# [plans.derive]: named columns computed from existing ones (e.g. a unique node name
# joined from columns that aren't unique alone) — see docs/run_cyclewalk_toml.md.
# Must run before `Graph` below, since geo_units/pop_col/etc. can name a derived
# column, and by the time anything looks a column up it has to already exist.
haskey(params["plans"], "derive") &&
    derive_node_columns!(base_graph, params["plans"]["derive"])
graph = Graph(base_graph, geo_units)

constraints = initialize_constraints()
add_constraint!(constraints, PopulationConstraint(graph, num_dists, pop_dev))

rng = PCG.PCGStateOneseq(UInt64, rng_seed)
partition = LinkCutPartition(graph, constraints, num_dists; rng=rng);

cycle_walk = build_two_tree_cycle_walk(constraints)
internal_walk = build_one_tree_cycle_walk(constraints)
proposal = [(two_cycle_walk_frac, cycle_walk), 
            (1.0-two_cycle_walk_frac, internal_walk)]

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

run_diagnostics = RunDiagnostics()

if params["run"]["run_diagnostics"]==true
    push_diagnostic!(run_diagnostics, cycle_walk, AcceptanceRatios(), 
                    desc = "cycle_walk")
    push_diagnostic!(run_diagnostics, cycle_walk, CycleLengthDiagnostic())
    push_diagnostic!(run_diagnostics, cycle_walk, DeltaNodesDiagnostic())
end
println("\n\nRunning CycleWalk with $steps steps, output every $outfreq steps")
println("Using $two_cycle_walk_frac fraction of two_cycle_walk proposals")
println("Using $gamma gamma and $iso_weight iso_weight")
println("Using $num_dists districts and $pop_dev population deviation")

run_metropolis_hastings!(partition, proposal, measure, steps, rng,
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
                    metadata=Dict{String, Any}(
                        "atlas"                       => basename(output_file_path),
                        "atlas_date"                  => writer.atlas.date,
                        "atlas_format_version"        => atlas_format_version,
                        "segment"                     => 1,
                        "rng_seed"                    => rng_seed,
                        "cycle_walk_steps"            => cycle_walk_steps,
                        "cumulative_cycle_walk_steps" => cycle_walk_steps,
                        "chain.history"               => Any[]))
    println("Checkpoint written to $checkpoint_file")
end

