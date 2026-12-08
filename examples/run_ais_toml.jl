# Run annealed importance sampling (AIS) from a TOML config.
#
#   julia -t 4 run_ais_toml.jl toml/param_ais_ct.toml
#
# A base chain samples the base measure and each retained sample is annealed toward
# the [measure] target while its log importance weight is accumulated. ais.temper
# picks how each energy gets there: "linear" (default) ramps every energy from its
# gamma_start/iso_start (default 0) straight to its target; "path" follows each
# energy's own [[measure.energy]] weight_path expression in t instead (see
# docs/run_pt_toml.md, which documents the shared weight_path mechanism — not
# PT-specific despite the doc's name). Annealing runs execute on `ntasks` concurrent
# tasks — start Julia with threads (-t). See run_ais_ct.jl for the same run
# expressed directly in Julia, and run_cyclewalk_toml.jl for the serial TOML runner.
#
# [ais] base_burn_in (default 0) runs the base chain that many steps before the first
# sample is taken. [run] save_checkpoint / checkpoint_tag save the base chain's final
# state, so that run_ais_extend.jl can add samples drawn from the same base chain.

import Pkg
Pkg.activate(".")
Pkg.instantiate()

using RandomNumbers
using CycleWalk
using TOML, UnPack
using LinearAlgebra

include("parameterUtils.jl") # parameter_tag / ensure_writable / take_flag!
include("aisUtils.jl")       # ais_settings / build_ais_run / ais_writer

# ---------------------------------------------------------------------------
# parse config
# ---------------------------------------------------------------------------
overwrite_output = take_flag!(ARGS, "--overwrite")
length(ARGS) >= 1 ||
    error("usage: julia -t N run_ais_toml.jl <config.toml> [--overwrite]")
params = TOML.parsefile(ARGS[1])
s = ais_settings(params)

# AIS auto-pins BLAS to 1 thread for ntasks>1 (the per-district log-det is small and
# each task otherwise spawns its own BLAS pool). blas_threads is an optional override.
s.blas_threads > 0 && BLAS.set_num_threads(s.blas_threads)

output_file_path = ais_atlas_path(s)
mkpath(dirname(output_file_path))
ensure_writable(output_file_path, s.io_mode; overwrite=overwrite_output)
# named here so that a bad tag stops the run before it starts
checkpoint_file = s.save_checkpoint ?
    checkpoint_path(output_file_path; tag=s.checkpoint_tag) : nothing

# ---------------------------------------------------------------------------
# build graph / partition / proposal / measure / path
# ---------------------------------------------------------------------------
ais_run = build_ais_run(s)
rng_seed = ais_seed(s)
rng = PCG.PCGStateOneseq(UInt64, rng_seed)
partition = LinkCutPartition(ais_run.graph, ais_run.constraints, s.num_dists; rng=rng,
                             verbose=true)

# ---------------------------------------------------------------------------
# writer (weight_type=Float64 so maps carry log importance weights)
# ---------------------------------------------------------------------------
ad_param = Dict{String, Any}("popdev" => s.pop_dev, "segment" => 1)
writer = ais_writer(s, ais_run, partition, output_file_path;
                    config_file=ARGS[1], ad_param=ad_param)

# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
println("running AIS (temper=$(s.temper_kind)) on ", s.ntasks,
        " task(s); outputting here: ", output_file_path)
log_weights = run_annealed_importance_sampling!(
    partition, ais_run.proposal, ais_run.measure, s.total_steps,
    s.base_steps_per_sample, s.steps_per_annealing, rng;
    path=ais_run.path, writer=writer, ntasks=s.ntasks, seed=rng_seed,
    base_burn_in=s.base_burn_in)
close_writer(writer)
print_log_weight_summary(log_weights)

# The base chain ran in place on `partition` and `rng`: they now hold its final state.
if checkpoint_file !== nothing
    n = length(log_weights)
    save_checkpoint(checkpoint_file, partition, rng;
                    step=s.base_burn_in + s.total_steps, proposal=ais_run.proposal,
                    graph_file=s.pctGraphPath,
                    config=sprint(TOML.print, params),
                    metadata=Dict{String, Any}(
                        "sampler"              => AIS_CHECKPOINT_SAMPLER,
                        "atlas"                => basename(output_file_path),
                        "atlas_date"           => writer.atlas.date,
                        "atlas_format_version" => s.atlas_format_version,
                        "segment"              => 1,
                        "rng_seed"             => rng_seed,
                        "samples"              => n,
                        "last_sample"          => n,
                        "steps_per_annealing"  => s.steps_per_annealing,
                        "chain.history"        => Any[]))
    println("Checkpoint of the base chain written to $checkpoint_file")
end
