## Shared parameter derivation for the TOML-driven example runners.
##
## `runtimeParameters.jl` (used by run_cyclewalk_toml.jl) parses the command line,
## overrides the parsed TOML with it, and then calls `derive_params` here to compute
## everything downstream of the raw config: seeds, step counts, the atlas name and
## output path, and the header's `ad_param` dict. `run_cyclewalk_extend.jl` reuses the
## same function so an extension segment derives its settings exactly as the original
## run did, from the TOML the original run embedded in its atlas header.
##
## Everything derived lives in one NamedTuple so the two callers cannot drift apart.

using UnPack, TOML
using DataStructures: OrderedDict

"""
    derive_params(params, toml_config_file; make_output_dir=true) -> NamedTuple

Compute every quantity the runner scripts derive from a parsed TOML config `params`
(after any command-line overrides have been applied to it): the RNG seed, the total
step count and output frequency implied by `two_cycle_walk_frac`, the atlas name and
output path, the graph path, and the `ad_param` dict recorded in the Atlas header.

`toml_config_file` is recorded in `ad_param` and is otherwise unused. Set
`make_output_dir=false` to skip creating the output directory (a caller that writes
somewhere else, such as an extension segment, does not need it).

Throws if the map file named by the config does not exist, and asserts
`0 ≤ two_cycle_walk_frac ≤ 1`.
"""
function derive_params(
    params::AbstractDict,
    toml_config_file::AbstractString;
    make_output_dir::Bool=true,
    cli_overrides::AbstractDict=Dict{String, Any}()
)
    #load parameters from the (already overridden) TOML dictionary
    @unpack outputDirectory, atlasNameBase = params["run"]
    @unpack thread_id = params["run"]
    walk_settings = walk_parameters(params)
    @unpack walk, two_cycle_walk_frac, wilson_prob, updown_steps, length_key,
            run_length, steps, outfreq = walk_settings
    # `nothing` for the BUD walk, whose lengths are raw step counts
    cycle_walk_steps    = walk == "cycle_walk" ? run_length : nothing
    cycle_walk_out_freq = get(params["run"], "cycle_walk_out_freq", nothing)
    edge_weights = edge_weight_settings(params["plans"])
    @unpack map_directory, map_file = params["plans"]
    @unpack num_dists, pop_dev = params["plans"]
    @unpack node_data, pop_col, geo_units = params["plans"]

    # optional parameters (absent keys take defaults)
    measure_scores     = get(params["measure"], "measure_scores", [])
    # The measure itself is read by CycleWalk (see `energy_specs`), which accepts both
    # the [[measure.energy]] form and the older measure_scores/gamma/iso_weight one.
    measure_specs      = energy_specs(params["measure"])
    measure_params     = measure_parameters(params["measure"])
    # gamma is the weight in front of the log spanning-forest energy, and iso_weight
    # the one in front of the Polsby-Popper score — so read them off the measure
    # rather than out of a config key, which could say something the measure does not
    # (they tag the atlas name, and that tag has to be true).
    gamma      = energy_weight(measure_specs, "get_log_spanning_forests",
                               measure_params)
    iso_weight = energy_weight(measure_specs, "get_isoperimetric_score",
                               measure_params)
    # writer_stats belongs to [run] — it says what each recorded map carries, not what
    # a plan is — and that is where every config puts it and where the AIS/SMC runners
    # read it. [plans] is read as a fallback so a config written against the earlier
    # (mis)reading keeps working rather than silently recording nothing.
    writer_stats       = get(params["run"], "writer_stats",
                             get(params["plans"], "writer_stats", []))
    area_col           = get(params["plans"], "area_col", nothing)
    node_border_col    = get(params["plans"], "node_border_col", nothing)
    edge_perimeter_col = get(params["plans"], "edge_perimeter_col", nothing)
    compress = haskey(params["run"], "compress") ? "."*params["run"]["compress"] : ""

    # optional output / run settings (backward compatible: absent keys take defaults)
    output_districting = get(params["run"], "output_districting", true) # write per-map node→district
    io_mode            = get(params["run"], "io_mode", "w")             # "w" (truncate) or "a" (append)
    description        = get(params["run"], "description", "")          # recorded in the Atlas header
    atlas_format_version = get(params["run"], "atlas_format_version", 1) # Atlas format version, 1 or 2
    rng_seed_base      = get(params["run"], "rng_seed_base", 454190)    # base RNG seed (see rng_seed below)
    blas_threads       = Int(get(params["run"], "blas_threads", 0))     # 0 = leave BLAS default; else pin
    run_diagnostics_flag = params["run"]["run_diagnostics"]
    # end-of-run checkpoint (see `save_checkpoint`); naming a tag turns it on
    checkpoint_tag     = get(params["run"], "checkpoint_tag", nothing)
    save_checkpoint_flag = get(params["run"], "save_checkpoint",
                               checkpoint_tag !== nothing)

    node_data = Set(node_data) # change from vector to Set
    rng_seed = rng_seed_base + 15123*thread_id

    atlasName = atlasNameBase*"_thread"*string(thread_id)
    if walk != "cycle_walk"
        atlasName *= walk == "bud" ? "_budwalk" :
            "_cyclebud"*string(walk_settings.bud_share)*"_block"*
            string(walk_settings.bud_block)*"_2treeCycleWalk_"*string(two_cycle_walk_frac)
        wilson_prob > 0 && (atlasName *= "_wilson"*string(wilson_prob))
        updown_steps > 0 && (atlasName *= "_updown"*string(updown_steps))
    else
        atlasName *= "_cyclewalkVS_2treeCycleWalk_"*string(two_cycle_walk_frac)
    end
    if edge_weights !== nothing
        atlasName *= "_edge"*edge_weights.column*string(edge_weights.cross_scale)
        gamma == 1 && @warn "[plans.edge_weights] has no effect on which plans are " *
            "sampled by the spanning-forest part of the measure at gamma = 1: the " *
            "weighted tree counts cancel the weights. Use gamma < 1."
    end
    if gamma > 0; atlasName *="_gamma"*string(gamma) end
    if iso_weight > 0; atlasName *="_iso"*string(iso_weight) end
    # …and every other parameter the measure reads, so a sweep over a parameter that
    # is not gamma or iso_weight does not write every point to one path
    atlasName *= parameter_tag(measure_specs, measure_params)
    atlasName *= ".jsonl"*compress
    output_file_path = joinpath(outputDirectory... , atlasName)
    make_output_dir && mkpath(dirname(output_file_path))
    # named here so that a bad tag stops the run before it starts
    checkpoint_file = save_checkpoint_flag ?
        checkpoint_path(output_file_path; tag=checkpoint_tag) : nothing

    pctGraphPath = joinpath(map_directory... , map_file)
    isfile(pctGraphPath) || error("map file not found: $pctGraphPath")

    #data to be added to atlas header
    ad_param = Dict{String, Any}(
        "popdev"            => pop_dev,
        "toml_config_file"  => toml_config_file,
        "map_file"          => pctGraphPath,
        "pop_col"           => pop_col,
        "geo_units"         => geo_units,
        "rng_seed_base"     => rng_seed_base,
        "blas_threads"      => blas_threads,
        "run_diagnostics"   => run_diagnostics_flag,
    )
    if walk != "cycle_walk"
        merge!(ad_param, Dict{String, Any}(
            "walk" => walk, "steps" => run_length, "out_freq" => outfreq,
            "wilson_prob" => wilson_prob, "updown_steps" => updown_steps))
        walk == "cycle_bud" && merge!(ad_param, Dict{String, Any}(
            "two_cycle_walk_frac" => two_cycle_walk_frac,
            "bud_share" => walk_settings.bud_share,
            "bud_block" => walk_settings.bud_block))
    else
        ad_param["cycle_walk_steps"] = cycle_walk_steps
        ad_param["cycle_walk_out_freq"] = cycle_walk_out_freq
    end
    edge_weights === nothing || (ad_param["edge_weights"] = Dict{String, Any}(
        "column" => edge_weights.column, "cross_scale" => edge_weights.cross_scale))
    # The header embeds the config *file*, which says nothing about what the command
    # line changed — so a run overridden on the command line would otherwise carry a
    # config that does not describe it.
    isempty(cli_overrides) || (ad_param["cli_overrides"] = cli_overrides)

    return (; gamma, iso_weight, cycle_walk_steps, two_cycle_walk_frac,
            outputDirectory, atlasNameBase, thread_id, cycle_walk_out_freq,
            map_directory, map_file, num_dists, pop_dev, node_data, pop_col,
            geo_units, measure_scores, measure_specs, measure_params, writer_stats,
            area_col, node_border_col,
            edge_perimeter_col, compress, output_districting, io_mode,
            description, atlas_format_version, rng_seed_base, blas_threads, run_diagnostics_flag,
            rng_seed, steps, outfreq, atlasName, output_file_path, pctGraphPath,
            checkpoint_tag, save_checkpoint_flag, checkpoint_file,
            walk, wilson_prob, updown_steps, length_key, run_length, edge_weights,
            bud_share=get(walk_settings, :bud_share, nothing),
            bud_block=get(walk_settings, :bud_block, nothing),
            ad_param)
end

"""
    walk_parameters(params) -> NamedTuple

Read which walk a config runs (`[mcmc] proposal`: `"cycle_walk"` by default, `"bud"`
or `"cycle_bud"`) and how long it runs.

The cycle walk counts length and output frequency in two-tree steps
(`mcmc.cycle_walk_steps`, `run.cycle_walk_out_freq`), converted to chain steps with
`mcmc.two_cycle_walk_frac`. The BUD walk is a single proposal and counts chain steps
(`mcmc.steps`, `run.out_freq`); it also reads `mcmc.wilson_prob` and
`mcmc.updown_steps` (see [`build_bud_walk`](@ref)). `"cycle_bud"` takes turns between
the two: it counts chain steps like the BUD walk, and reads `mcmc.two_cycle_walk_frac`
for its cycle walk steps, `mcmc.bud_share` (the fraction of all steps that are BUD
steps) and `mcmc.bud_block` (how many BUD steps are run at a time).

`length_key` names the unit of `run_length`; `steps` and `outfreq` are chain steps.
"""
function walk_parameters(params::AbstractDict)
    mcmc, run = params["mcmc"], params["run"]
    walk = get(mcmc, "proposal", "cycle_walk")
    if walk == "cycle_walk"
        for key in ("bud_share", "bud_block")
            haskey(mcmc, key) && error(
                "mcmc.$key belongs to proposal = \"cycle_bud\"")
        end
        @unpack cycle_walk_steps, two_cycle_walk_frac = mcmc
        @unpack cycle_walk_out_freq = run
        @assert 0 ≤ two_cycle_walk_frac ≤ 1
        #set number of total steps needed to have correct expected number of cycle_walk_steps
        return (; walk, two_cycle_walk_frac, wilson_prob=0.0, updown_steps=0,
                length_key="cycle_walk_steps", run_length=cycle_walk_steps,
                steps=Int(ceil(cycle_walk_steps/two_cycle_walk_frac)),
                outfreq=Int(floor(cycle_walk_out_freq/two_cycle_walk_frac)))
    elseif walk == "bud" || walk == "cycle_bud"
        mixed = walk == "cycle_bud"
        name = mixed ? "cycle_bud" : "the BUD walk"
        refused = [("mcmc", "cycle_walk_steps"), ("run", "cycle_walk_out_freq")]
        mixed || append!(refused, [("mcmc", "two_cycle_walk_frac"),
                                   ("mcmc", "bud_share"), ("mcmc", "bud_block")])
        for (table, key) in refused
            haskey(params[table], key) && error(
                "$table.$key does not apply to $name, which takes " *
                "mcmc.steps and run.out_freq")
        end
        haskey(mcmc, "steps") && haskey(run, "out_freq") ||
            error("$name needs mcmc.steps and run.out_freq")
        wilson_prob = Float64(get(mcmc, "wilson_prob", 0.0))
        updown_steps = Int(get(mcmc, "updown_steps", 0))
        0 ≤ wilson_prob ≤ 1 || error("mcmc.wilson_prob must be between 0 and 1")
        updown_steps ≥ 0 || error("mcmc.updown_steps cannot be negative")
        outfreq = Int(run["out_freq"])
        outfreq ≥ 1 || error("run.out_freq must be at least 1")
        settings = (; walk, two_cycle_walk_frac=nothing, wilson_prob, updown_steps,
                    length_key="steps", run_length=mcmc["steps"],
                    steps=Int(ceil(mcmc["steps"])), outfreq)
        mixed || return settings
        all(haskey(mcmc, k) for k in
            ("two_cycle_walk_frac", "bud_share", "bud_block")) || error(
            "cycle_bud needs mcmc.two_cycle_walk_frac, mcmc.bud_share and " *
            "mcmc.bud_block")
        two_cycle_walk_frac = mcmc["two_cycle_walk_frac"]
        bud_share = Float64(mcmc["bud_share"])
        bud_block = Int(mcmc["bud_block"])
        0 ≤ two_cycle_walk_frac ≤ 1 ||
            error("mcmc.two_cycle_walk_frac must be between 0 and 1")
        0 < bud_share < 1 || error("mcmc.bud_share must be strictly between 0 and 1")
        bud_block ≥ 1 || error("mcmc.bud_block must be at least 1")
        return merge(settings, (; two_cycle_walk_frac, bud_share, bud_block))
    end
    error("mcmc.proposal must be \"cycle_walk\", \"bud\" or \"cycle_bud\", " *
          "got \"$walk\"")
end

"""
    edge_weight_settings(plans) -> Union{Nothing, NamedTuple}

Read the optional `[plans.edge_weights]` table: `column`, a node column, and
`cross_scale`, the factor by which the weight of every edge joining two different values
of that column is divided.
"""
function edge_weight_settings(plans::AbstractDict)
    haskey(plans, "edge_weights") || return nothing
    table = plans["edge_weights"]
    Set(keys(table)) == Set(["column", "cross_scale"]) ||
        error("[plans.edge_weights] takes exactly the keys column and cross_scale")
    cross_scale = Float64(table["cross_scale"])
    cross_scale > 0 || error("plans.edge_weights.cross_scale must be positive")
    return (; column=String(table["column"]), cross_scale)
end

"""
    build_run_graph(params, p) -> (base_graph, graph)

Build the graph a run samples on from the config `params` and its
[`derive_params`](@ref) result `p`: read the map, add any `[plans.derive]` columns,
apply any `[plans.edge_weights]`, and group by `geo_units`. The runner and the extension
script share this, so that a restart is on the same graph.
"""
function build_run_graph(params::AbstractDict, p)
    base_graph = BaseGraph(p.pctGraphPath, p.pop_col, inc_node_data=p.node_data,
                           area_col=p.area_col, node_border_col=p.node_border_col,
                           edge_perimeter_col=p.edge_perimeter_col)
    # [plans.derive]: named columns computed from existing ones (e.g. a unique node
    # name joined from columns that aren't unique alone), see
    # docs/run_cyclewalk_toml.md. Must come first, since anything below may name one.
    haskey(params["plans"], "derive") &&
        derive_node_columns!(base_graph, params["plans"]["derive"])
    if p.edge_weights !== nothing
        column, cross_scale = p.edge_weights.column, p.edge_weights.cross_scale
        all(haskey(a, column) for a in values(base_graph.node_attributes)) ||
            error("plans.edge_weights.column \"$column\" is not a node column; " *
                  "list it in node_data")
        modify_edge_weights!(base_graph, (g, i, j) -> begin
            weight = g.simple_graph.weights[i, j]
            same = g.node_attributes[i][column] == g.node_attributes[j][column]
            same ? weight : weight / cross_scale
        end)
    end
    return base_graph, CycleWalk.Graph(base_graph, p.geo_units)
end

"""
    build_run_proposal(p, constraints) -> (proposal, main_walk)

The proposal a [`derive_params`](@ref) result `p` asks for, and the closure within it
that diagnostics attach to. For `"cycle_bud"` the proposal is the list of walks that
`CycleWalk.run_mixed_walk!` takes turns between; run it with [`run_walk!`](@ref).
"""
function build_run_proposal(p, constraints)
    build_bud() = build_bud_walk(constraints; wilson_prob=p.wilson_prob,
                                 updown_steps=p.updown_steps)
    if p.walk == "bud"
        bud = build_bud()
        return bud, bud
    end
    cycle_walk = build_two_tree_cycle_walk(constraints)
    internal_walk = build_one_tree_cycle_walk(constraints)
    proposal = [(p.two_cycle_walk_frac, cycle_walk),
                (1.0-p.two_cycle_walk_frac, internal_walk)]
    p.walk == "cycle_walk" && return proposal, cycle_walk
    walks = [(share=1.0-p.bud_share, block=1, proposal=proposal),
             (share=p.bud_share, block=p.bud_block, proposal=build_bud())]
    return walks, cycle_walk
end

"""
    run_walk!(p, partition, proposal, measure, steps, rng; kwargs...)

Run the `proposal` that [`build_run_proposal`](@ref) built for `p` with the sampler it
needs: `CycleWalk.run_mixed_walk!` for `"cycle_bud"`, and
[`run_metropolis_hastings!`](@ref) otherwise.
"""
function run_walk!(p, partition, proposal, measure, steps, rng; kwargs...)
    sampler = p.walk == "cycle_bud" ? CycleWalk.run_mixed_walk! :
                                      run_metropolis_hastings!
    return sampler(partition, proposal, measure, steps, rng; kwargs...)
end

"""
    walk_run_metadata(p, proposal, steps; kwargs...)

The Atlas header metadata that [`run_walk!`](@ref) would record, for a caller that
writes the header before sampling.
"""
function walk_run_metadata(p, proposal, steps; kwargs...)
    build = p.walk == "cycle_bud" ? CycleWalk.mixed_walk_run_metadata :
                                    metropolis_hastings_run_metadata
    return build(proposal, steps; kwargs...)
end

"""
    build_run_diagnostics(p, main_walk) -> RunDiagnostics

The diagnostics `run.run_diagnostics` turns on, for the two-tree cycle walk (in
`"cycle_bud"` too, where they cover its cycle walk steps). The BUD walk records none,
as in `run_bud_ct_county.jl`: asking for them only warns.
"""
function build_run_diagnostics(p, main_walk)
    diagnostics = RunDiagnostics()
    p.run_diagnostics_flag == true || return diagnostics
    if p.walk == "bud"
        @warn "run.run_diagnostics is ignored: the BUD walk records no diagnostics"
        return diagnostics
    end
    push_diagnostic!(diagnostics, main_walk, AcceptanceRatios(), desc = "cycle_walk")
    push_diagnostic!(diagnostics, main_walk, CycleLengthDiagnostic())
    push_diagnostic!(diagnostics, main_walk, DeltaNodesDiagnostic())
    return diagnostics
end

"""
    take_flag!(argv, flag) -> Bool

Remove every occurrence of `flag` from `argv` and report whether there was one.
ArgMacros parses the global `ARGS`, so a flag it does not declare has to be taken out
before it runs or it is reported as an unrecognized argument.
"""
function take_flag!(argv::AbstractVector{String}, flag::AbstractString)
    found = false
    ii = 1
    while ii <= length(argv)
        if argv[ii] == flag
            deleteat!(argv, ii)
            found = true
        else
            ii += 1
        end
    end
    return found
end

"""
    take_set_overrides!(argv) -> Dict{String, Any}

Remove every `--set <table>.<key>=<value>` from `argv` and return them as a `Dict`
from dotted path to parsed value, in the order given.

Values are parsed by TOML itself, so they get exactly the types they would have had in
the config file — `--set mcmc.cycle_walk_steps=1e6` is a float, `--set
plans.num_dists=4` an integer, `--set plans.geo_units='["node_name"]'` an array. Text
that is not valid TOML is taken as a plain string, so `--set run.description=hello`
does not need quoting through the shell.
"""
function take_set_overrides!(argv::AbstractVector{String})
    overrides = OrderedDict{String, Any}()
    ii = 1
    while ii <= length(argv)
        if argv[ii] == "--set"
            ii + 1 <= length(argv) ||
                error("--set needs an argument, as --set <table>.<key>=<value>")
            spec = argv[ii+1]
            deleteat!(argv, ii:ii+1)
            eq = findfirst('=', spec)
            eq === nothing &&
                error("--set $spec is not of the form <table>.<key>=<value>")
            path = strip(spec[1:eq-1])
            text = strip(spec[eq+1:end])
            occursin('.', path) ||
                error("--set $spec: \"$path\" needs a table, as <table>.<key>")
            overrides[path] = parse_toml_value(text)
        else
            ii += 1
        end
    end
    return overrides
end

"""
    parse_toml_value(text) -> Any

Read one TOML value out of `text`, falling back to `text` itself when it is not valid
TOML. Lets a command line supply config values with the types the config file would
have given them, without quoting every string.
"""
function parse_toml_value(text::AbstractString)
    try
        return TOML.parse("value = " * text)["value"]
    catch
        return String(text)
    end
end

"""
    apply_set_overrides!(params, overrides; named_flags=Dict())

Apply `--set` overrides (see [`take_set_overrides!`](@ref)) to the parsed config
`params`, in place.

The table must already exist in the config: `[plans]`, `[measure]` and friends are
fixed, so `--set measur.gamma=2` is a typo, not a new section. Keys within a table are
open, since supplying a *new* parameter is the point — and a mistyped parameter name
surfaces later anyway, when a weight expression names something the measure does not
have.

`named_flags` maps a dotted path to `(value, flag_name)` for the flags declared
separately; a path set both ways is an error rather than a silent winner.
"""
function apply_set_overrides!(params::AbstractDict, overrides::AbstractDict;
                              named_flags::AbstractDict=Dict{String, Any}())
    for (path, value) in overrides
        table, key = split(path, '.', limit=2)
        haskey(params, table) ||
            error("--set $path: the config has no [$table] table (it has: " *
                  "$(join(sort!(collect(String.(keys(params)))), ", ")))")
        if haskey(named_flags, path)
            flag_value, flag_name = named_flags[path]
            flag_value === nothing ||
                error("$flag_name and --set $path both set the same value; use one")
        end
        params[table][key] = value
    end
    return params
end

"""
    record_flags!(overrides, named_flags) -> overrides

Add the named command-line flags that were given to the list of `--set` overrides, each
under the config key it sets. `named_flags` is as for [`apply_set_overrides!`](@ref).
The list is what the Atlas header records under `cli_overrides`: with the config file,
it gives the settings a run used.
"""
function record_flags!(overrides::AbstractDict, named_flags::AbstractDict)
    for (path, (value, _)) in named_flags
        value === nothing || (overrides[path] = value)
    end
    return overrides
end

"""
    recover_thread_id(header, rng_seed_base) -> Union{Int, Nothing}

The `thread_id` a first segment ran with, read back from the seed its header records, or
`nothing` if the header does not settle it. Older Atlases do not list `--thread_id`.
"""
function recover_thread_id(header::AbstractDict, rng_seed_base::Integer)
    Int(get(header, "segment", 1)) == 1 || return nothing
    chain = get(header, "chain.parameters", nothing)
    seed = chain isa AbstractDict ? get(chain, "seed", nothing) : nothing
    seed isa Integer || return nothing
    thread_id, remainder = divrem(seed - rng_seed_base, 15123)
    return remainder == 0 ? Int(thread_id) : nothing
end

"""
    parameter_tag(specs, parameters; exclude=("gamma", "iso_weight")) -> String

The `_name<value>` fragments an atlas file name needs so that two runs whose measures
differ cannot land on the same path: one for every parameter the measure actually
reads (see [`referenced_parameters`](@ref)) that is not already tagged by name, in
sorted order, skipping zeros.

`gamma` and `iso_weight` are excluded by default because the runners tag them
explicitly, from the weights the measure ended up with rather than from a config key.

Values are formatted with `string`, which round-trips exactly. A computed weight can
therefore read `_w0.30000000000000004`; that is the value the run used, and a
shortening format like `%g` would let two genuinely different weights share a name —
the one thing this is here to prevent.
"""
function parameter_tag(specs, parameters::AbstractDict;
                       exclude=("gamma", "iso_weight"))
    tag = ""
    for name in referenced_parameters(specs)
        name in exclude && continue
        value = get(parameters, name, 0)
        value == 0 && continue
        tag *= "_" * name * string(value)
    end
    return tag
end

"""
    apply_start_flag!(specs, energy, parameter, value, temper; flag) -> specs

Apply a command-line starting weight, such as `--gamma-start`, to the annealing run
described by `specs`. A config whose own expressions name `parameter` (e.g.
`weight_start = "gamma_start"`) already reads the value from `[measure]`, and is left
alone. Otherwise the value becomes the `weight_start` of the energy called `energy`.
`value === nothing` means the flag was not given.

Throws if the flag could have no effect: the measure has no such energy, or `temper` is
`"path"`, where each energy's `weight_path` sets where it starts.
"""
function apply_start_flag!(specs, energy::AbstractString, parameter::AbstractString,
                           value, temper::AbstractString; flag::AbstractString)
    (value === nothing || parameter in referenced_parameters(specs)) && return specs
    temper == "linear" ||
        throw(ArgumentError("$flag applies to temper = \"linear\"; with " *
                            "temper = \"$temper\", set the start in weight_path"))
    i = findfirst(spec -> spec.name == energy, specs)
    i === nothing &&
        throw(ArgumentError("$flag was given, but the measure has no \"$energy\" energy"))
    old = specs[i]
    # weight_path is dropped: a linear run does not read it, and a spec cannot have both
    specs[i] = EnergySpec(old.name; weight=old.weight, weight_start=value, args=old.args,
                          kwargs=old.kwargs, context=old.context, desc=old.desc)
    return specs
end

"""
    ensure_writable(path, io_mode; overwrite=false)

Stop a run that would truncate an Atlas that is already there. Naming a run's
parameters into its file name (see [`parameter_tag`](@ref)) keeps most collisions from
happening, but it cannot catch all of them — a literal weight changed in the config,
or a builder given different arguments, leaves the name untouched — and quietly
destroying a finished run's output is a far worse failure than refusing to start.

Only applies when `io_mode` is `"w"`; appending to an existing file is the point of
`"a"`. Pass `overwrite=true` (the runners take `--overwrite`) to truncate anyway.
"""
function ensure_writable(path::AbstractString, io_mode::AbstractString;
                         overwrite::Bool=false)
    (io_mode == "w" && isfile(path) && !overwrite) &&
        error("$path already exists, and this run would truncate it. Pass " *
              "--overwrite to replace it, set io_mode=\"a\" to append, or move it " *
              "aside.")
    return path
end

"""
    print_params(p)

Echo the headline settings of a [`derive_params`](@ref) NamedTuple, as the runner
scripts have always done on startup.
"""
function print_params(p)
    @show p.thread_id
    @show p.steps, p.outfreq
    if p.walk == "cycle_walk"
        @show p.two_cycle_walk_frac, p.cycle_walk_steps
    else
        @show p.walk, p.wilson_prob, p.updown_steps
        p.walk == "cycle_bud" &&
            @show p.two_cycle_walk_frac, p.bud_share, p.bud_block
    end
    @show p.num_dists, p.pop_dev
    @show p.atlasName
    @show p.node_data
    @show p.pctGraphPath
    return nothing
end

# ---------------------------------------------------------------------------------
# Naming the files an extension writes (run_cyclewalk_extend.jl, run_ais_extend.jl).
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
