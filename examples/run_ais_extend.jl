# Add samples to an annealed-importance-sampling atlas written by run_ais_toml.jl.
#
#   julia -t 4 run_ais_extend.jl output/ct/<atlas>.jsonl.gz --add_samples 500
#   julia -t 4 run_ais_extend.jl <atlas>.jsonl.gz -n 500 --mode rewrite
#   julia -t 4 run_ais_extend.jl <atlas>.jsonl.gz -n 500 --tag warm --save_tag next
#   julia -t 4 run_ais_extend.jl <atlas>.jsonl.gz -n 500 --fresh --burn_in 1e4
#   julia -t 4 run_ais_extend.jl <atlas>.jsonl.gz -n 500 --change_schedule \
#       --set ais.steps_per_annealing=4000
#
# AIS anneals copies of a base chain's states; the atlas holds only the annealed copies,
# not the base chain. So an extension continues the base chain from the checkpoint
# run_ais_toml.jl saved at the end of the run ([run] save_checkpoint = true, or a
# checkpoint_tag): "<atlas>.checkpoint.json", or "<atlas>.<tag>.checkpoint.json" with
# --tag. The checkpoint holds the base chain's plan, spanning forest and RNG state, and
# the config the run used, so the new samples come from the same base chain, as if the
# run had been longer. --burn_in runs the base chain that many more steps first.
#
# Without a checkpoint (or with --fresh), a new base chain starts from a fresh plan, and
# --burn_in, the base-chain steps it runs before its first sample, is required: its
# first samples are only right once it is sampling the base measure.
#
# The new samples weigh on the same scale as the parent's: every AIS weight has
# expectation Z_target/Z_base, for any annealing schedule, so long as the base and the
# target are the same. This script therefore refuses any --set that would change the
# measure, the graph or the plans. A different annealing length is statistically sound
# too, but it has to be asked for: --change_schedule with --set
# ais.steps_per_annealing=<n>. --set run.<key>=<value> (ntasks, for one) and --set
# ais.base_steps_per_sample=<n> are free.
#
# The samples continue the parent's numbering: sample<N+1>, sample<N+2>, ….
#
# --mode selects where the new maps go:
#   segment (default)  a new file "<atlas>_seg<n>.jsonl[.gz]" beside the parent
#   rewrite            a new copy of the whole atlas (parent maps + new ones) that
#                      replaces the parent when complete
#   append             appended in place to the parent file. The parent's header cannot
#                      be rewritten, so the lineage (and the config as run) goes in a
#                      "<atlas>.lineage.json" sidecar, which a later extension reads.
# Extending the same checkpoint twice starts two base chains from one state: give the
# second a --new_seed (and a --burn_in) if both are kept.
# A checkpoint is saved at the end, beside the atlas the new maps went to, when the
# config asks for one or --save_tag is given.
import Pkg
Pkg.activate(".")
Pkg.instantiate()

using RandomNumbers
using CycleWalk
using AtlasIO
using LinearAlgebra
using JSON
using TOML, UnPack, ArgMacros

include("parameterUtils.jl") # take_set_overrides! / insert_tag / segment_path
include("aisUtils.jl")       # ais_settings / build_ais_run / ais_writer

set_overrides = take_set_overrides!(ARGS)
args = @dictarguments begin
    @argumentrequired Number add_samples "--add_samples" "-n"
    @argumentdefault Number 0 burn_in "--burn_in" "-b"
    @argumentdefault String "segment" mode "--mode" "-m"
    @argumentoptional String out_override "--out" "-o"
    @argumentoptional String tag "--tag" "-t"
    @argumentoptional String save_tag "--save_tag"
    @argumentflag fresh "--fresh"
    @argumentflag change_schedule "--change_schedule"
    @argumentflag new_seed "--new_seed"
    @argumentoptional Int seed "--seed"
    @positionalrequired String atlas_file
end

atlas_file = args[:atlas_file]
isfile(atlas_file) || error("atlas not found: $atlas_file")
mode = Symbol(args[:mode])
mode in (:segment, :rewrite, :append) ||
    error("--mode must be segment, rewrite or append, got $(args[:mode])")
add_samples = Int(args[:add_samples])
add_samples ≥ 1 || error("--add_samples must be at least 1")
burn_in = Int(args[:burn_in])
burn_in ≥ 0 || error("--burn_in must be ≥ 0")
args[:new_seed] && args[:seed] !== nothing && error("give --new_seed or --seed, not both")
chosen_seed = args[:seed] !== nothing ? args[:seed] :
              args[:new_seed] ? Int(rand(UInt32)) : nothing

# ---------------------------------------------------------------------------------
# The parent: its header, and the checkpoint of its base chain.
# ---------------------------------------------------------------------------------
parent_io = smartOpen(atlas_file, "r")
parent_atlas = openAtlas(parent_io)
close(parent_io)
parent_ap = parent_atlas.atlasParam
occursin("annealed importance sampling", string(get(parent_ap, "chain.run", ""))) ||
    error("$atlas_file was not written by annealed importance sampling; extend " *
          "Metropolis–Hastings atlases with run_cyclewalk_extend.jl")
parent_version = parse(Int, parent_atlas.formatVersion)

checkpoint = nothing
if !args[:fresh]
    cp_file = checkpoint_path(atlas_file; tag=args[:tag])
    if isfile(cp_file)
        checkpoint = load_checkpoint(cp_file)
        get(checkpoint.metadata, "sampler", nothing) == AIS_CHECKPOINT_SAMPLER ||
            error("$cp_file is not the checkpoint of an AIS base chain")
        get(checkpoint.metadata, "atlas", basename(atlas_file)) == basename(atlas_file) ||
            error("$cp_file belongs to $(checkpoint.metadata["atlas"]), not " *
                  basename(atlas_file))
    elseif args[:tag] !== nothing
        error("checkpoint not found: $cp_file")
    end
end
checkpoint === nothing && burn_in == 0 && error(
    (args[:fresh] ? "--fresh starts" : "$atlas_file has no checkpoint " *
     "($(checkpoint_path(atlas_file))), so this extension starts") *
    " a new base chain, which needs a --burn_in: the base-chain steps to run before " *
    "its first sample")

# An append cannot update the parent's header: after the first append, the sidecar the
# previous one wrote is the record of where the chain had got to.
lineage_sidecar = atlas_file * ".lineage.json"
parent_lineage = (checkpoint === nothing && isfile(lineage_sidecar)) ?
                 JSON.parsefile(lineage_sidecar) : nothing
# Where this run's record of the parent comes from: the checkpoint, the sidecar, or
# the header (for a parent that is itself a first run or a segment).
prior = checkpoint !== nothing ? checkpoint.metadata :
        parent_lineage !== nothing ? parent_lineage : parent_ap

# ---------------------------------------------------------------------------------
# The settings: the parent's config, with the few changes an extension may make.
# ---------------------------------------------------------------------------------
if checkpoint !== nothing
    checkpoint.config === nothing && error("$(checkpoint.path) carries no config")
    toml_text = checkpoint.config
    println("using the config saved in $(checkpoint.path)")
elseif parent_lineage !== nothing && haskey(parent_lineage, "toml_config")
    # the header has the first run's config; the last append may have changed it
    toml_text = String(parent_lineage["toml_config"])
    println("using the config recorded in $lineage_sidecar")
else
    haskey(parent_ap, "toml_config") ||
        error("$atlas_file has no \"toml_config\" in its header to rebuild the run from")
    toml_text = String(parent_ap["toml_config"])
    println("using the config embedded in the header of $atlas_file")
end
params = TOML.parse(toml_text)

for path in keys(set_overrides)
    table, key = split(path, '.', limit=2)
    table == "run" && continue
    table == "ais" && key == "base_steps_per_sample" && continue
    table == "ais" && key == "steps_per_annealing" && args[:change_schedule] && continue
    table == "ais" && key == "steps_per_annealing" && error(
        "--set $path changes the annealing schedule; add --change_schedule to do so")
    table == "ais" && key == "total_steps" &&
        error("--set $path: give the number of new samples with --add_samples")
    table == "ais" && key == "base_burn_in" &&
        error("--set $path: give the base chain's burn-in with --burn_in")
    error("--set $path would change what the run samples, so its weights would not " *
          "be on the parent's scale; start a new run instead")
end
apply_set_overrides!(params, set_overrides)
s = ais_settings(params)
s.blas_threads > 0 && BLAS.set_num_threads(s.blas_threads)

# the schedule the parent's samples were annealed with
parent_cp = get(parent_ap, "chain.parameters", Dict{String, Any}())
parent_spa = Int(get(prior, "steps_per_annealing",
                     get(parent_cp, "steps_per_annealing", s.steps_per_annealing)))
schedule_changed = s.steps_per_annealing != parent_spa
schedule_changed && !args[:change_schedule] && error(
    "the parent annealed for $parent_spa steps and this config for " *
    "$(s.steps_per_annealing); pass --change_schedule to change the schedule")

# ---------------------------------------------------------------------------------
# Numbering, segments, seeds.
# ---------------------------------------------------------------------------------
"The largest `N` among the atlas's `sample<N>` maps, read without parsing the maps."
function last_sample_number(path)
    last = 0
    io = smartOpen(path, "r")
    try
        for _ = 1:3            # the header
            readline(io)
        end
        for line in eachline(io)
            m = match(r"\"name\"\s*:\s*\"sample(\d+)\"", line)
            m === nothing || (last = max(last, parse(Int, m.captures[1])))
        end
    finally
        close(io)
    end
    return last
end
parent_last = checkpoint !== nothing ? Int(checkpoint.metadata["last_sample"]) :
              last_sample_number(atlas_file)
first_sample = parent_last + 1
final_sample = parent_last + add_samples

parent_segment = Int(get(prior, "segment", 1))
segment = parent_segment + 1
# A checkpoint carries on its own random stream unless a seed was chosen; a new base
# chain draws one derived from the segment.
rng_seed = chosen_seed !== nothing ? chosen_seed :
           checkpoint !== nothing ? nothing : ais_seed(s) + 7919 * segment

# ---------------------------------------------------------------------------------
# Where the new maps go.
# ---------------------------------------------------------------------------------
rewrite_target = nothing   # :rewrite — the file the finished copy replaces
if args[:out_override] !== nothing
    output_file_path = args[:out_override]
elseif mode == :segment
    output_file_path = segment_path(atlas_file, segment, chosen_seed)
elseif mode == :rewrite
    output_file_path = insert_tag(atlas_file, "_extending")
    rewrite_target = atlas_file
else # :append
    output_file_path = atlas_file
end
if mode != :append && isfile(output_file_path)
    error(mode == :rewrite ?
          "$output_file_path already exists (a previous rewrite may have died); remove " *
          "it before retrying" :
          "$output_file_path already exists; segment $segment appears to have been " *
          "written already")
end
final_atlas = rewrite_target === nothing ? output_file_path : rewrite_target

# named now, so that a bad tag stops the run before it starts; a restart saves under
# the tag it read, so that it never replaces a checkpoint it was not started from
checkpoint_out = (s.save_checkpoint || args[:save_tag] !== nothing) ?
    checkpoint_path(final_atlas;
                    tag=args[:save_tag] !== nothing ? args[:save_tag] :
                        args[:tag] !== nothing ? args[:tag] : s.checkpoint_tag) :
    nothing

# ---------------------------------------------------------------------------------
# Provenance: this extension's record, and the history back to the first run.
# ---------------------------------------------------------------------------------
parent_seed = get(prior, "rng_seed", get(parent_cp, "seed", nothing))
parent_samples = get(prior, "samples", get(prior, "appended_samples",
                     get(parent_cp, "n_samples", nothing)))
prior_history = Any[h for h in get(prior, "chain.history", [])]
parent_record = Dict{String, Any}(
    "atlas"               => basename(atlas_file),
    "segment"             => parent_segment,
    "date"                => parent_atlas.date,
    "samples"             => parent_samples,
    "last_sample"         => parent_last,
    "steps_per_annealing" => parent_spa,
    "rng_seed"            => parent_seed,
)
chain_history = vcat(prior_history, Any[parent_record])
original_atlas = isempty(prior_history) ? basename(atlas_file) :
                 String(prior_history[1]["atlas"])

lineage = Dict{String, Any}(
    "segment"                 => segment,
    "original_atlas"          => original_atlas,
    "extends_atlas"           => basename(atlas_file),
    "extends_atlas_date"      => parent_atlas.date,
    "resumed_from_checkpoint" => checkpoint === nothing ? nothing :
                                 basename(checkpoint.path),
    "fresh_base_chain"        => checkpoint === nothing,
    "sample_range"            => [first_sample, final_sample],
    "rng_seed"                => rng_seed,
    "write_mode"              => String(mode),
    "schedule_changed"        => schedule_changed,
    "cumulative_samples"      => final_sample,
    "chain.history"           => chain_history,
)
ad_param = merge(Dict{String, Any}("popdev" => s.pop_dev), lineage)

# ---------------------------------------------------------------------------------
# Rebuild the run and restore (or start) the base chain.
# ---------------------------------------------------------------------------------
ais_run = build_ais_run(s)
if checkpoint !== nothing
    rng = rng_seed === nothing ? restore_rng(checkpoint) :
          PCG.PCGStateOneseq(UInt64, rng_seed)
    partition = restore_partition(checkpoint, ais_run.graph; graph_file=s.pctGraphPath)
else
    rng = PCG.PCGStateOneseq(UInt64, rng_seed)
    partition = LinkCutPartition(ais_run.graph, ais_run.constraints, s.num_dists; rng=rng)
end
partition.num_dists == s.num_dists || error(
    "the base chain has $(partition.num_dists) districts but the config asks for " *
    "$(s.num_dists)")

# The config is the parent's, so these hold unless the header and config disagree.
problems = CycleWalk.atlas_mismatches(parent_ap, ais_run.measure, ais_run.constraints,
                                      partition)
total_steps = add_samples * s.base_steps_per_sample
run_metadata = annealed_importance_sampling_run_metadata(
    ais_run.measure, total_steps, s.base_steps_per_sample, s.steps_per_annealing;
    seed=rng_seed, path=ais_run.path, proposal=ais_run.proposal, ntasks=s.ntasks,
    first_sample=first_sample, base_burn_in=burn_in)
for end_point in ("weights.base", "weights.target")
    old = get(parent_cp, end_point, nothing)
    new = run_metadata["chain.parameters"][end_point]
    old === nothing || JSON.parse(JSON.json(old)) == JSON.parse(JSON.json(new)) ||
        push!(problems, "$end_point: the atlas has $(JSON.json(old)); this run has " *
                        JSON.json(new))
end
isempty(problems) || error("this would not continue the run in $atlas_file:\n  " *
                           join(problems, "\n  "))
merge!(ad_param, run_metadata)

println("\nextending  $atlas_file")
println("  segment            $parent_segment -> $segment")
println("  mode               $mode -> $output_file_path")
println("  base chain         " * (checkpoint === nothing ?
        "new, from a fresh plan" : "continued from $(basename(checkpoint.path))"))
println("  base burn-in       $burn_in steps")
println("  samples            $first_sample - $final_sample " *
        "($(s.base_steps_per_sample) base steps apart, annealed " *
        "$(s.steps_per_annealing) steps" * (schedule_changed ?
        ", changed from $parent_spa)" : ")"))
println("  rng seed           " *
        (rng_seed === nothing ? "restored from the checkpoint" : "$rng_seed"))
println()

# ---------------------------------------------------------------------------------
# Write.
# ---------------------------------------------------------------------------------
# The writer embeds the config; stage it in a file.
temp_config = tempname() * ".toml"
write(temp_config, sprint(TOML.print, params))
writer = ais_writer(s, ais_run, partition, output_file_path;
                    config_file=temp_config, ad_param=ad_param,
                    io_mode=(mode == :append ? "a" : "w"),
                    write_header=(mode != :append),
                    # one file may hold the parent's maps and these
                    atlas_format_version=parent_version)
rm(temp_config, force=true)

# :rewrite copies the parent's maps in behind the new header.
if mode == :rewrite
    write_header!(writer)
    copy_io = smartOpen(atlas_file, "r")
    for _ = 1:3            # skip the parent's own header
        readline(copy_io)
    end
    for line in eachline(copy_io)
        isempty(strip(line)) || write(writer.atlas.io, line, "\n")
    end
    close(copy_io)
end

log_weights = run_annealed_importance_sampling!(
    partition, ais_run.proposal, ais_run.measure, total_steps,
    s.base_steps_per_sample, s.steps_per_annealing, rng;
    path=ais_run.path, writer=writer, ntasks=s.ntasks, seed=rng_seed,
    first_sample=first_sample, base_burn_in=burn_in)
close_writer(writer)
print_log_weight_summary(log_weights)

if rewrite_target !== nothing
    mv(output_file_path, rewrite_target; force=true)
    output_file_path = rewrite_target
    # the new header records the whole lineage, appends included
    rm(lineage_sidecar; force=true)
end

if mode == :append
    open(lineage_sidecar, "w") do io
        JSON.print(io, merge(lineage, Dict{String, Any}(
            "appended_samples"    => add_samples,
            "last_sample"         => final_sample,
            "steps_per_annealing" => s.steps_per_annealing,
            "toml_config"         => sprint(TOML.print, params))), 2)
    end
    @warn "appended in place: the header of $atlas_file still describes only its " *
          "first run. The lineage of this extension is recorded in $lineage_sidecar."
end
println("AIS extension completed. Output written to $output_file_path")

# The base chain ran in place: `partition` and `rng` hold its final state.
if checkpoint_out !== nothing
    save_checkpoint(checkpoint_out, partition, rng;
                    step=(checkpoint === nothing ? 0 : checkpoint.step) + burn_in +
                         total_steps,
                    proposal=ais_run.proposal, graph_file=s.pctGraphPath,
                    config=sprint(TOML.print, params),
                    metadata=Dict{String, Any}(
                        "sampler"              => AIS_CHECKPOINT_SAMPLER,
                        "atlas"                => basename(output_file_path),
                        "atlas_date"           => mode == :append ?
                                                  parent_atlas.date : writer.atlas.date,
                        "atlas_format_version" => parent_version,
                        "segment"              => segment,
                        "rng_seed"             => rng_seed,
                        "samples"              => add_samples,
                        "last_sample"          => final_sample,
                        "steps_per_annealing"  => s.steps_per_annealing,
                        "cumulative_samples"   => final_sample,
                        "chain.history"        => chain_history))
    println("Checkpoint of the base chain written to $checkpoint_out")
end
