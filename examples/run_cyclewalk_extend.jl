# Extend an existing CycleWalk atlas with more samples, restarting the chain from the
# last plan the atlas recorded.
#
#   julia run_cyclewalk_extend.jl output/grid/<atlas>.jsonl.gz --add_cycle_walk_steps 1e5
#   julia run_cyclewalk_extend.jl <atlas>.jsonl.gz -s 1e5 --burn_in 1e4
#   julia run_cyclewalk_extend.jl <atlas>.jsonl.gz -s 1e5 --mode rewrite
#   julia run_cyclewalk_extend.jl <atlas>.jsonl.gz -s 1e5 --from_checkpoint
#   julia run_cyclewalk_extend.jl <atlas>.jsonl.gz -s 1e5 --tag warm --save_tag next
#   julia run_cyclewalk_extend.jl <atlas>.jsonl.gz -s 1e5 --tag warm --new_seed -b 1e4
#
# The atlas is expected to have been produced by run_cyclewalk_toml.jl, which embeds
# its TOML config in the header under "toml_config"; this script reads that back and
# rebuilds the graph, constraints and measure from it, so the run is defined by the
# atlas alone. Pass --toml to supply a config file instead (only for atlases written
# before config embedding, or to recover from a lost header).
#
# What the original command line set (flags and --set) is listed in the header under
# "cli_overrides" and applied to that config. --set <table>.<key>=<value> works here too.
# Before sampling, the energies and weights, districts, population bounds and walk are
# compared with the parent's header, and a difference stops the run. Use --change_target
# to sample a different measure on purpose (segment mode only), --force for another walk.
#
# For a "bud" or "cycle_bud" run (`[mcmc] proposal`) lengths are chain steps: use
# --add_steps in place of --add_cycle_walk_steps, and --burn_in counts chain steps too.
#
# What is and is not carried across the seam:
#   * the districting of the last recorded map is the starting plan;
#   * the spanning forest is NOT stored in an atlas, so it is redrawn with Wilson's
#     algorithm exactly as a fresh run's initial partition is (a Gibbs refresh of the
#     forest coordinate, recorded in the header as "forest_resampled_at_resume");
#   * the RNG is reseeded deterministically from the segment index, so the extension
#     does not replay the parent's random stream;
#   * step numbering continues from the parent's last map, so map names stay monotone
#     across segments and the output grid stays aligned.
#
# With --from_checkpoint (or --tag <t>, which implies it) the chain restarts instead
# from "<atlas>[.<t>].checkpoint.json": the saved forest, RNG state and final step are
# restored, so none of the first three points above applies. The checkpoint carries its
# own config, so the atlas itself is only needed for --mode rewrite or append. A new
# checkpoint is saved at the end when the config asks for one (run.save_checkpoint) or
# --save_tag is given, under --save_tag if given and otherwise the tag that was loaded.
#
# --new_seed draws a fresh seed (--seed <n> sets one) in place of the stream the
# restart would otherwise use, so that several restarts from one state sample
# different paths. The seed is recorded, and tags the new segment's file name. The
# chains share their starting state, so give them a --burn_in before treating them as
# independent.
#
# --mode selects where the new maps go:
#   segment (default)  a new file "<atlas>_seg<n>.jsonl[.gz]" beside the parent
#   rewrite            a new copy of the whole atlas (parent maps + new ones) that
#                      replaces the parent when complete
#   append             appended in place to the parent file. Fast and keeps one file,
#                      but the parent's header cannot be rewritten, so the lineage is
#                      written to a "<atlas>.lineage.json" sidecar instead.

import Pkg
Pkg.activate(".")
Pkg.instantiate()

using RandomNumbers
using CycleWalk
using AtlasIO
using LinearAlgebra
using JSON

using UnPack, TOML, ArgMacros
include("parameterUtils.jl") # derive_params / print_params

# `--set <table>.<key>=<value>`, repeatable, as run_cyclewalk_toml.jl takes it
set_overrides = take_set_overrides!(ARGS)

args = @dictarguments begin
    @argumentoptional Number add_cycle_walk_steps "--add_cycle_walk_steps" "-s"
    @argumentoptional Number add_steps "--add_steps"
    @argumentdefault Number 0 burn_in "--burn_in" "-b"
    @argumentdefault String "segment" mode "--mode" "-m"
    @argumentoptional String toml_override "--toml"
    @argumentoptional String out_override "--out" "-o"
    @argumentflag force "--force"
    @argumentflag change_target "--change_target"
    @argumentflag from_checkpoint "--from_checkpoint"
    @argumentoptional String tag "--tag" "-t"
    @argumentoptional String save_tag "--save_tag"
    @argumentflag new_seed "--new_seed"
    @argumentoptional Int seed "--seed"
    @positionalrequired String atlas_file
end

atlas_file = args[:atlas_file]
mode = Symbol(args[:mode])
mode in (:segment, :rewrite, :append) ||
    error("--mode must be one of segment, rewrite, append (got \"$(args[:mode])\")")
args[:change_target] && mode != :segment &&
    error("--change_target needs --mode segment: one atlas should not mix samples " *
          "of two measures")

args[:new_seed] && args[:seed] !== nothing &&
    error("--new_seed and --seed both choose the seed; use one")
# an unseeded generator is seeded from the system's entropy
chosen_seed = args[:new_seed] ? rand(PCG.PCGStateOneseq(UInt64), 1:10^9) : args[:seed]

checkpoint = (args[:from_checkpoint] || args[:tag] !== nothing) ?
             load_checkpoint(checkpoint_path(atlas_file; tag=args[:tag])) : nothing
have_atlas = isfile(atlas_file)
if !have_atlas
    checkpoint === nothing && error("atlas not found: $atlas_file")
    mode == :segment || error("atlas not found: $atlas_file (needed by --mode $mode)")
end

# ---------------------------------------------------------------------------------
# Read the parent atlas: its header, its last map, and how many maps it holds.
# ---------------------------------------------------------------------------------
parent_atlas = nothing
parent_ap = Dict{String, Any}()
last_map = nothing
n_parent_maps = nothing
if have_atlas
    println("scanning $atlas_file ...")
    parent_io = smartOpen(atlas_file, "r")
    parent_atlas = openAtlas(parent_io)
    parent_ap = parent_atlas.atlasParam
    last_line = ""
    n_parent_maps = 0
    while !eof(parent_io)
        line = readline(parent_io)
        isempty(strip(line)) && continue
        global last_line = line
        global n_parent_maps += 1
    end
    close(parent_io)
    n_parent_maps > 0 && (last_map = parseBufferToMap(parent_atlas, last_line))
end

# Map names are "step<N>" (see `output` in src/io/writer.jl); the number is the chain
# step the map was written at.
last_map_step = nothing
if last_map !== nothing
    step_match = match(r"^step(\d+)$", last_map.name)
    step_match === nothing || (last_map_step = parse(Int, step_match.captures[1]))
end

if checkpoint === nothing
    n_parent_maps > 0 || error("$atlas_file contains no maps; nothing to resume from")
    # The parent must have recorded districtings, or there is no plan to restart from.
    isempty(last_map.districting) &&
        error("$atlas_file was written with output_districting=false, so it records " *
              "no plans and can only be extended from a checkpoint")
    last_map_step === nothing &&
        error("cannot read a step number from the last map's name " *
              "\"$(last_map.name)\"; this atlas does not look like a " *
              "run_cyclewalk_toml.jl run")
    resume_step = last_map_step

    # Either an original run or an earlier segment of one may be extended.
    parent_script = get(parent_ap, "script_name", "")
    if !(parent_script in ("run_cyclewalk_toml.jl", "run_cyclewalk_extend.jl")) &&
       !args[:force]
        error("$atlas_file was written by \"$parent_script\", not " *
              "run_cyclewalk_toml.jl; pass --force to extend it anyway")
    end
    parent_version = parse(Int, parent_atlas.formatVersion)
    parent_date = parent_atlas.date
else
    resume_step = checkpoint.step
    # Adding to the atlas itself is only right if it has not run past the checkpoint.
    if mode != :segment && last_map_step !== nothing && last_map_step > resume_step
        error("$atlas_file already reaches step $last_map_step, past the " *
              "checkpoint's step $resume_step; use --mode segment")
    end
    parent_version = have_atlas ? parse(Int, parent_atlas.formatVersion) :
                     Int(get(checkpoint.metadata, "atlas_format_version", 1))
    parent_date = have_atlas ? parent_atlas.date :
                  get(checkpoint.metadata, "atlas_date", nothing)
end
last_map_name = last_map === nothing ? nothing : last_map.name

# This script re-derives the run's settings with today's parameterUtils.jl, not the
# copy the parent actually ran. When the parent embedded its includes, compare them
# against what is on disk now and say so if they have drifted. The recorded sources
# are never executed — an atlas is a file that gets passed around, and running code
# out of one would make opening someone else's atlas a way to run their code.
parent_includes = get(parent_ap, "script_includes", nothing)
if parent_includes !== nothing
    drifted = String[]
    for key in keys(parent_includes)
        rel = String(key)
        current = joinpath(@__DIR__, rel)
        isfile(current) || continue
        read(current, String) == String(parent_includes[key]) || push!(drifted, rel)
    end
    isempty(drifted) ||
        @warn "these files have changed since $(basename(atlas_file)) was written, " *
              "so this extension may not derive its settings the way the parent " *
              "run did" drifted
end

# ---------------------------------------------------------------------------------
# Rebuild the run's parameters from the config the parent run embedded in its header.
# ---------------------------------------------------------------------------------
toml_source = ""
if args[:toml_override] !== nothing
    isfile(args[:toml_override]) || error("config not found: $(args[:toml_override])")
    params = TOML.parsefile(args[:toml_override])
    toml_text = read(args[:toml_override], String)
    toml_source = args[:toml_override]
    println("using config from $toml_source (overriding the recorded one)")
elseif checkpoint !== nothing
    checkpoint.config === nothing &&
        error("$(checkpoint.path) carries no config; pass --toml <config.toml>")
    toml_text = checkpoint.config
    params = TOML.parse(toml_text)
    toml_source = checkpoint.path
    println("using the config saved in $toml_source")
elseif haskey(parent_ap, "toml_config")
    toml_text = String(parent_ap["toml_config"])
    params = TOML.parse(toml_text)
    toml_source = String(get(parent_ap, "toml_config_file", "<embedded in atlas>"))
    println("using the config embedded in the atlas header ($toml_source)")
else
    error("$atlas_file has no \"toml_config\" in its header (it predates config " *
          "embedding); pass --toml <config.toml> to supply one")
end

# What the command line set, in the run and its earlier extensions. The recorded config
# file plus this list gives the settings in use; a checkpoint's config already includes
# them, and a config given with --toml replaces both.
lineage_sidecar = atlas_file*".lineage.json"
recorded = if args[:toml_override] !== nothing
    Dict{String, Any}()
elseif checkpoint !== nothing && haskey(checkpoint.metadata, "cli_overrides")
    checkpoint.metadata["cli_overrides"]
elseif checkpoint === nothing && isfile(lineage_sidecar) &&
       haskey(JSON.parsefile(lineage_sidecar), "cli_overrides")
    JSON.parsefile(lineage_sidecar)["cli_overrides"]   # appends cannot update a header
else
    get(parent_ap, "cli_overrides", Dict{String, Any}())
end
cli_overrides = OrderedDict{String, Any}(
    String(k) => recorded[k] for k in sort!(collect(keys(recorded))))
from_header = args[:toml_override] === nothing && checkpoint === nothing
from_header && apply_set_overrides!(params, cli_overrides)

# an Atlas written before flags were listed still shows its thread_id in its seed
if from_header && !haskey(cli_overrides, "run.thread_id")
    thread_id = recover_thread_id(parent_ap,
                                  get(params["run"], "rng_seed_base", 454190))
    if thread_id !== nothing && thread_id != params["run"]["thread_id"]
        println("the parent ran with thread_id $thread_id, read from its seed")
        params["run"]["thread_id"] = cli_overrides["run.thread_id"] = thread_id
    end
end

length_flags = Dict("mcmc.cycle_walk_steps" =>
                        (args[:add_cycle_walk_steps], "--add_cycle_walk_steps"),
                    "mcmc.steps" => (args[:add_steps], "--add_steps"))
apply_set_overrides!(params, set_overrides; named_flags=length_flags)
merge!(cli_overrides, set_overrides)

# Unless --change_target is given, the extension samples what the parent sampled.
# every walk but the cycle walk counts its length in chain steps
raw_steps = get(params["mcmc"], "proposal", "cycle_walk") != "cycle_walk"
add_flag, other_flag = raw_steps ? (:add_steps, :add_cycle_walk_steps) :
                                (:add_cycle_walk_steps, :add_steps)
args[other_flag] === nothing || error(
    "--$other_flag does not apply to this run's walk; use --$add_flag")
length_param = raw_steps ? "steps" : "cycle_walk_steps"
args[add_flag] === nothing || (params["mcmc"][length_param] = args[add_flag])

# The output directory of the parent config is irrelevant here: every mode writes
# beside the parent atlas, so skip creating it.
p = derive_params(params, toml_source; make_output_dir=false,
                  cli_overrides=cli_overrides)
@unpack two_cycle_walk_frac, num_dists, pop_dev, pop_col, measure_specs,
        measure_params, writer_stats, output_districting, description,
        rng_seed_base, blas_threads, thread_id, steps, outfreq, pctGraphPath,
        checkpoint_tag, save_checkpoint_flag, length_key, run_length, ad_param = p
unit = raw_steps ? "steps" : "cycle-walk steps"

burn_in_length = args[:burn_in]
burn_in_steps = Int(ceil(raw_steps ? burn_in_length :
                                     burn_in_length/two_cycle_walk_frac))

# An append cannot update the parent's header, so after the first append the header
# no longer describes the file: the sidecar written by the previous append is the
# authority on where the chain had got to.
parent_lineage = (checkpoint === nothing && mode == :append &&
                  isfile(lineage_sidecar)) ?
                 JSON.parsefile(lineage_sidecar) : nothing
parent_lineage === nothing ||
    println("reading the lineage of previous appends from $lineage_sidecar")

# Segment index and the seed derived from it: every segment of a chain draws from a
# different stream, so an extension continues the chain rather than replaying it.
parent_segment = checkpoint !== nothing ?
                 Int(get(checkpoint.metadata, "segment", 1)) :
                 parent_lineage !== nothing ?
                 Int(parent_lineage["segment"]) : Int(get(parent_ap, "segment", 1))
segment = parent_segment + 1
# Unless a seed was chosen, a checkpoint carries on the parent's random stream (no new
# seed), and an atlas restart derives one from the segment index.
rng_seed = chosen_seed !== nothing ? chosen_seed :
           checkpoint !== nothing ? nothing :
           rng_seed_base + 15123*thread_id + 7919*segment

first_step = resume_step + burn_in_steps + 1
final_step = first_step + steps - 1

blas_threads > 0 && BLAS.set_num_threads(blas_threads)

# ---------------------------------------------------------------------------------
# Where the new maps go.
# ---------------------------------------------------------------------------------
"""
    insert_tag(path, tag; strip_seg=false)

Insert `tag` into an atlas file name, before its `.jsonl[.gz]` extension — the
extension has to be preserved verbatim, since `smartOpen` picks its codec from it.
With `strip_seg`, an existing `_seg<n>` or `_seg<n>_seed<s>` tag is dropped first.
"""
function insert_tag(path::AbstractString, tag::AbstractString; strip_seg::Bool=false)
    dir, file = dirname(path), basename(path)
    i = findfirst(".jsonl", file)
    stem, ext = i === nothing ? (file, "") : (file[1:first(i)-1], file[first(i):end])
    strip_seg && (stem = replace(stem, r"_seg\d+(_seed\d+)?$" => ""))
    return joinpath(dir, stem*tag*ext)
end

"""
    segment_path(path, n, seed=nothing)

Name of the `n`th segment of the chain `path` belongs to, with `_seed<seed>` added when
a seed was chosen, so that restarts with different seeds do not collide. Without a new
seed, the `_seed<s>` of `path` is kept, so each branch keeps its own names. An existing
`_seg<m>` tag is
replaced rather than appended to, so a chain of segments is named `<base>_seg2`,
`<base>_seg3`, … rather than accreting suffixes.
"""
function segment_path(path::AbstractString, n::Integer, seed=nothing)
    if seed === nothing
        m = match(r"_seg\d+_seed(\d+)(?=\.jsonl|$)", basename(path))
        m === nothing || (seed = m.captures[1])
    end
    tag = seed === nothing ? "_seg$(n)" : "_seg$(n)_seed$(seed)"
    return insert_tag(path, tag; strip_seg=true)
end

rewrite_target = nothing   # set in :rewrite mode: the file the finished copy replaces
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
if mode == :rewrite && args[:out_override] === nothing
    isfile(output_file_path) &&
        error("$output_file_path already exists (a previous rewrite may have died); " *
              "remove it before retrying")
end
if mode != :append && output_file_path != atlas_file
    isfile(output_file_path) && mode == :segment &&
        error("$output_file_path already exists; segment $segment appears to have " *
              "been written already")
end

# Named now, so that a bad tag stops the run before it starts. A restart saves under
# the tag it read, so that it never replaces a checkpoint it was not started from.
checkpoint_out = nothing
if save_checkpoint_flag || args[:save_tag] !== nothing
    checkpoint_out = checkpoint_path(
        rewrite_target === nothing ? output_file_path : rewrite_target;
        tag=args[:save_tag] !== nothing ? args[:save_tag] :
            checkpoint !== nothing ? args[:tag] : checkpoint_tag)
end

# ---------------------------------------------------------------------------------
# Provenance: this segment's own record, plus the chain's history back to segment 1.
# ---------------------------------------------------------------------------------
if checkpoint !== nothing
    parent_seed = get(checkpoint.metadata, "rng_seed", nothing)
    parent_steps = get(checkpoint.metadata, length_key, nothing)
    prior_history = Any[h for h in get(checkpoint.metadata, "chain.history", [])]
elseif parent_lineage !== nothing
    # Continuing a chain of appends: the previous append's own record.
    parent_seed = get(parent_lineage, "rng_seed", nothing)
    parent_steps = get(parent_lineage, "appended_"*length_key, nothing)
    prior_history = Any[h for h in get(parent_lineage, "chain.history", [])]
else
    parent_seed = get(parent_ap, "rng_seed", nothing)
    if parent_seed === nothing
        # not `cp`: before Julia 1.12 a script cannot assign over that Base name
        chain_parameters = get(parent_ap, "chain.parameters", nothing)
        parent_seed = chain_parameters isa AbstractDict ?
                      get(chain_parameters, "seed", nothing) : nothing
    end
    parent_steps = get(parent_ap, length_key, nothing)
    prior_history = Any[h for h in get(parent_ap, "chain.history", [])]
end

original_atlas = isempty(prior_history) ? basename(atlas_file) :
                 String(prior_history[1]["atlas"])
parent_record = Dict{String, Any}(
    "atlas"               => basename(atlas_file),
    "segment"             => parent_segment,
    "date"                => parent_date,
    "maps"                => n_parent_maps,
    "final_map"           => last_map_name,
    "final_recorded_step" => resume_step,
    length_key            => parent_steps,
    "rng_seed"            => parent_seed,
)
chain_history = vcat(prior_history, Any[parent_record])

cumulative_length = run_length
for h in chain_history
    s = get(h, length_key, nothing)
    s isa Number && (global cumulative_length += s)
end

merge!(ad_param, Dict{String, Any}(
    "segment"                     => segment,
    "original_atlas"              => original_atlas,
    "extends_atlas"               => basename(atlas_file),
    "extends_atlas_path"          => atlas_file,
    "extends_atlas_date"          => parent_date,
    "resume_step"                 => resume_step,
    "resume_map"                  => checkpoint === nothing ? last_map_name : nothing,
    "resumed_from_checkpoint"     => checkpoint === nothing ? nothing :
                                     basename(checkpoint.path),
    "burn_in_steps"               => burn_in_steps,
    "burn_in_step_range"          => burn_in_steps > 0 ?
                                     [resume_step+1, resume_step+burn_in_steps] : [],
    "step_range"                  => [first_step, final_step],
    "rng_seed"                    => rng_seed,
    "write_mode"                  => String(mode),
    "forest_resampled_at_resume"  => checkpoint === nothing,
    "cumulative_"*length_key      => cumulative_length,
    "chain.history"               => chain_history,
))
raw_steps || (ad_param["burn_in_cycle_walk_steps"] = burn_in_length)

# ---------------------------------------------------------------------------------
# Rebuild the chain and restart it from the checkpoint or the parent's last plan.
# ---------------------------------------------------------------------------------
base_graph, graph = build_run_graph(params, p)

constraints = initialize_constraints()
add_constraint!(constraints, PopulationConstraint(graph, num_dists, pop_dev))

if checkpoint !== nothing
    rng = chosen_seed === nothing ? restore_rng(checkpoint) :
          PCG.PCGStateOneseq(UInt64, chosen_seed)
    partition = restore_partition(checkpoint, graph; graph_file=pctGraphPath)
    partition.num_dists == num_dists ||
        error("the checkpoint has $(partition.num_dists) districts but the config " *
              "asks for $num_dists")
else
    rng = PCG.PCGStateOneseq(UInt64, rng_seed)

    # The atlas records exactly the assignment type the partition constructor takes: a
    # Dict from each node's one-tuple key to its district (see `get_node_map` in
    # src/io/writer.jl and `flatten_assignment` in src/partition/mfr_partition_ext.jl).
    seed_assignment = Dict{Tuple{Vararg{String}}, Int}(last_map.districting)
    partition = LinkCutPartition(MultiLevelPartition(graph, seed_assignment), rng)
    partition.num_dists == num_dists ||
        error("the atlas' last map has $(partition.num_dists) districts but the config " *
              "asks for $num_dists")
    # The constructor labels districts by the link-cut tree's scan order, so restore the
    # labels the parent recorded: district d in this segment is then the same district d
    # the parent wrote out.
    relabel_districts!(partition, seed_assignment)
end
proposal, main_walk = build_run_proposal(p, constraints)

# Do not silently carry on, with this walk, a chain that another walk produced.
if checkpoint !== nothing && checkpoint.data["proposal"] !== nothing && !args[:force]
    # a name, a weighted mixture of names, or a mixed walk's list of either
    walk_names(d) = d isa AbstractString ? [String(d)] :
                    sort!(reduce(vcat, [walk_names(x["proposal"]) for x in d]))
    saved_walk = walk_names(checkpoint.data["proposal"])
    this_walk = walk_names(describe_proposal(proposal))
    saved_walk == this_walk ||
        error("$(checkpoint.path) was saved by a run of $(join(saved_walk, " + ")), " *
              "but this config runs $(join(this_walk, " + ")); pass --force to " *
              "switch walks")
end

measure = build_measure(measure_specs, measure_params;
                        context=(graph=graph, base_graph=base_graph,
                                 num_dists=num_dists, pop_col=pop_col))

# Stop if this would not continue the parent's run: older Atlases do not list every
# setting their command line changed.
if have_atlas
    problems = args[:change_target] ? String[] :
        CycleWalk.atlas_mismatches(parent_ap, measure, constraints, partition)

    # the walk does not change what is sampled, but a different one should be chosen
    old = get(get(parent_ap, "chain.parameters", Dict()), "proposal", nothing)
    chose_walk = args[:force] || any(startswith("mcmc."), keys(set_overrides))
    if old !== nothing && !chose_walk
        new = walk_run_metadata(p, proposal, 1)["chain.parameters"]["proposal"]
        old, new = JSON.json(old), JSON.json(new)
        JSON.parse(old) == JSON.parse(new) ||
            push!(problems, "walk: the atlas has $old; this run has $new")
    end

    isempty(problems) || error(
        "this would not continue the run in $atlas_file:\n  " *
        join(problems, "\n  ") *
        "\nGive the values the run used with --set <table>.<key>=<value> (for " *
        "example --set measure.iso_weight=0.3). To change them on purpose, use " *
        "--change_target for the measure and constraints, --force for the walk.")
end
satisfies_constraints(partition, constraints; check_population=true) ||
    error("the starting plan does not satisfy the config's constraints; it and the " *
          "config do not describe the same run")

# Precompute the run metadata rather than letting run_metropolis_hastings! stamp it,
# so the header is complete before it is written (:rewrite forces it out early, to
# get the parent's maps in behind it).
merge!(ad_param, walk_run_metadata(p, proposal, (first_step, final_step);
                                   seed=rng_seed, output_freq=outfreq))

println("\nextending  $atlas_file")
println("  segment            $parent_segment -> $segment")
println("  mode               $mode -> $output_file_path")
println("  resuming from      " * (checkpoint === nothing ?
        "$last_map_name ($n_parent_maps maps in the parent)" :
        "step $resume_step of $(basename(checkpoint.path))"))
println("  burn in            $burn_in_length $unit ($burn_in_steps steps, unwritten)")
println("  adding             $run_length $unit ($steps steps), output every $outfreq")
println("  steps              $first_step - $final_step")
println("  rng seed           " *
        (rng_seed === nothing ? "restored from the checkpoint" : "$rng_seed"))
println()

# Burn in before the writer exists, so nothing from the burn-in period is recorded.
if burn_in_steps > 0
    println("burning in $burn_in_steps steps ...")
    run_walk!(p, partition, proposal, measure,
              (resume_step+1, resume_step+burn_in_steps), rng)
end

# The embedded config is re-embedded in the new segment. When it came from the parent's
# header rather than from a file on disk, stage it in a temp file for the writer.
config_file = args[:toml_override]
temp_config = nothing
if config_file === nothing
    temp_config = tempname()*".toml"
    write(temp_config, toml_text)
    config_file = temp_config
end

writer = Writer(measure, constraints, partition, output_file_path;
                additional_parameters=ad_param,
                output_districting=output_districting,
                io_mode=(mode == :append ? "a" : "w"),
                write_header=(mode != :append),
                description=description,
                config_file=config_file,
                # an extension keeps the parent's format, whatever the config says:
                # :append and :rewrite put both sets of maps in one file
                atlas_format_version=parent_version)
temp_config === nothing || rm(temp_config, force=true)
for stat in writer_stats
    fnct = getfield(CycleWalk, Symbol(stat))
    push_writer!(writer, fnct)
end

# :rewrite copies the parent's maps in behind the freshly written header, so the
# result is one atlas holding every segment under a header that describes them all.
if mode == :rewrite
    write_header!(writer)
    println("copying $n_parent_maps maps from the parent ...")
    copy_io = smartOpen(atlas_file, "r")
    for _ = 1:3            # skip the parent's own header
        readline(copy_io)
    end
    while !eof(copy_io)
        line = readline(copy_io)
        isempty(strip(line)) && continue
        write(writer.atlas.io, line, "\n")
    end
    close(copy_io)
end

run_diagnostics = build_run_diagnostics(p, main_walk)

run_walk!(p, partition, proposal, measure, (first_step, final_step), rng,
          writer=writer, output_freq=outfreq,
          run_diagnostics=run_diagnostics, seed=rng_seed);

close_writer(writer)

if mode == :rewrite && rewrite_target !== nothing
    mv(output_file_path, rewrite_target; force=true)
    global output_file_path = rewrite_target
end

# An append cannot rewrite the parent's header, so the lineage goes in a sidecar.
if mode == :append
    sidecar = lineage_sidecar
    lineage = Dict{String, Any}(k => ad_param[k] for k in
        ("segment", "original_atlas", "extends_atlas", "resume_step", "resume_map",
         "burn_in_steps", "burn_in_step_range",
         "step_range", "rng_seed", "write_mode", "forest_resampled_at_resume",
         "resumed_from_checkpoint",
         "cumulative_"*length_key, "chain.history"))
    lineage["cli_overrides"] = cli_overrides
    raw_steps || (lineage["burn_in_cycle_walk_steps"] = burn_in_length)
    lineage["appended_"*length_key] = run_length
    open(sidecar, "w") do io
        JSON.print(io, lineage, 2)
    end
    @warn "appended in place: the header of $atlas_file still describes only its " *
          "first segment. The lineage of this extension is recorded in $sidecar."
end

println("CycleWalk extension completed. Output written to $output_file_path")

if checkpoint_out !== nothing
    save_checkpoint(checkpoint_out, partition, rng; step=final_step, proposal=proposal,
                    graph_file=pctGraphPath,
                    config=sprint(TOML.print, params),
                    metadata=Dict{String, Any}(
                        "atlas"                => basename(output_file_path),
                        "atlas_date"           => mode == :append ?
                                                  parent_date : writer.atlas.date,
                        "atlas_format_version" => parent_version,
                        "segment"              => segment,
                        "rng_seed"             => rng_seed,
                        length_key             => run_length,
                        "cumulative_"*length_key => cumulative_length,
                        "cli_overrides"        => cli_overrides,
                        "chain.history"        => chain_history))
    println("Checkpoint written to $checkpoint_out")
end
