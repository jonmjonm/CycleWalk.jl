# Shared setup for the annealed-importance-sampling runners, run_ais_toml.jl and
# run_ais_extend.jl: reading a config, naming its atlas, and building the graph,
# partition, walk, measure and annealing path it describes. Both scripts build the run
# here, so an extension samples exactly what the run it extends sampled.
#
# Expects parameterUtils.jl (parameter_tag) to have been included first.

using TOML, UnPack

"""
    ais_settings(params) -> NamedTuple

Read an AIS config (parsed TOML) into the settings the runners use. Fills in the
defaults the config may leave out; `params["measure"]` gets the default energies when it
names none.
"""
function ais_settings(params::AbstractDict)
    # [plans]
    refuse_plan_keys(params, "the AIS runners")
    @unpack num_dists, pop_dev, pop_col, geo_units, node_data = params["plans"]
    @unpack map_directory, map_file = params["plans"]
    area_col           = get(params["plans"], "area_col", nothing)
    node_border_col    = get(params["plans"], "node_border_col", nothing)
    edge_perimeter_col = get(params["plans"], "edge_perimeter_col", nothing)

    # [measure] — each energy's `weight` is its ANNEALING TARGET (t=1) and its
    # `weight_start` the BASE measure the base chain samples (t=0); the base chain must
    # be able to mix under the base. A start of 0 recovers the spanning-forest base. The
    # older gamma/iso_weight + gamma_start/iso_start form is read as the same thing (see
    # `energy_specs`), so existing configs are unaffected.
    haskey(params, "measure") || (params["measure"] = Dict{String, Any}())
    haskey(params["measure"], "measure_scores") ||
        haskey(params["measure"], "energy") ||
        (params["measure"]["measure_scores"] = ["get_log_spanning_forests",
                                                "get_isoperimetric_score"])
    measure_specs  = energy_specs(params["measure"])
    measure_params = measure_parameters(params["measure"])
    # gamma is the weight in front of the log spanning-forest energy and iso_weight the
    # one in front of the Polsby-Popper score, wherever the config put them; these tag
    # the atlas name, so they are read off the measure rather than out of a config key.
    gamma       = energy_weight(measure_specs, "get_log_spanning_forests", measure_params)
    iso_weight  = energy_weight(measure_specs, "get_isoperimetric_score",  measure_params)
    gamma_start = energy_weight_start(measure_specs, "get_log_spanning_forests",
                                      measure_params)
    iso_start   = energy_weight_start(measure_specs, "get_isoperimetric_score",
                                      measure_params)

    # [ais]
    ais = params["ais"]
    temper_kind = get(ais, "temper", "linear")
    temper_kind in ("linear", "path") ||
        error("ais.temper must be \"linear\" or \"path\", got \"$temper_kind\"")

    # [run]
    runp = params["run"]
    two_cycle_walk_frac = get(runp, "two_cycle_walk_frac", 0.1)
    @assert 0 ≤ two_cycle_walk_frac ≤ 1
    ntasks = Int(get(runp, "ntasks", Threads.nthreads()))
    @assert ntasks ≥ 1
    checkpoint_tag = get(runp, "checkpoint_tag", nothing)

    return (
        num_dists = Int(num_dists), pop_dev = pop_dev, pop_col = pop_col,
        geo_units = geo_units, node_data = Set(node_data),
        area_col = area_col, node_border_col = node_border_col,
        edge_perimeter_col = edge_perimeter_col,
        pctGraphPath = joinpath(map_directory..., map_file),
        measure_specs = measure_specs, measure_params = measure_params,
        gamma = gamma, iso_weight = iso_weight,
        gamma_start = gamma_start, iso_start = iso_start,
        temper_kind = temper_kind,
        total_steps = Int(ais["total_steps"]),
        base_steps_per_sample = Int(ais["base_steps_per_sample"]),
        steps_per_annealing = Int(ais["steps_per_annealing"]),
        base_burn_in = Int(get(ais, "base_burn_in", 0)),
        atlasNameBase = runp["atlasNameBase"], outputDirectory = runp["outputDirectory"],
        two_cycle_walk_frac = two_cycle_walk_frac,
        thread_id = Int(get(runp, "thread_id", 1)),
        rng_seed_base = get(runp, "rng_seed_base", 454190),
        ntasks = ntasks,
        blas_threads = Int(get(runp, "blas_threads", 0)),
        output_districting = get(runp, "output_districting", true),
        io_mode = get(runp, "io_mode", "w"),
        description = get(runp, "description", ""),
        atlas_format_version = get(runp, "atlas_format_version", 1),
        compress = haskey(runp, "compress") ? "." * runp["compress"] : "",
        writer_stats = get(runp, "writer_stats", ["get_isoperimetric_scores"]),
        # end-of-run checkpoint of the base chain; naming a tag turns it on
        checkpoint_tag = checkpoint_tag,
        save_checkpoint = get(runp, "save_checkpoint", checkpoint_tag !== nothing),
    )
end

"The seed a run's base chain starts from."
ais_seed(s) = s.rng_seed_base + 15123 * s.thread_id

"""
    ais_atlas_path(s) -> String

Where the run `s` (see [`ais_settings`](@ref)) writes its atlas: tagged with every
setting that changes what it samples, so a sweep does not write two runs to one path.
"""
function ais_atlas_path(s)
    name  = s.atlasNameBase * "_thread" * string(s.thread_id)
    name *= "_ais_2cf" * string(s.two_cycle_walk_frac)
    s.temper_kind == "path" && (name *= "_path")   # "linear" is the default; unflagged
    s.gamma       > 0 && (name *= "_gamma" * string(s.gamma))
    s.iso_weight  > 0 && (name *= "_iso" * string(s.iso_weight))
    s.gamma_start > 0 && (name *= "_gammastart" * string(s.gamma_start))
    s.iso_start   > 0 && (name *= "_isostart" * string(s.iso_start))
    # …and every other parameter the measure reads
    name *= parameter_tag(s.measure_specs, s.measure_params)
    name *= ".jsonl" * s.compress
    return joinpath(s.outputDirectory..., name)
end

"""
    build_ais_run(s) -> NamedTuple

Build the graph, constraints, walk, target measure and annealing path of the run `s`
(see [`ais_settings`](@ref)). The partition is not built here: a new run draws one and
an extension restores one.
"""
function build_ais_run(s)
    isfile(s.pctGraphPath) || error("map file not found: $(s.pctGraphPath)")
    base_graph = BaseGraph(s.pctGraphPath, s.pop_col, inc_node_data=s.node_data,
                           area_col=s.area_col, node_border_col=s.node_border_col,
                           edge_perimeter_col=s.edge_perimeter_col)
    graph = Graph(base_graph, s.geo_units[1])

    constraints = initialize_constraints()
    add_constraint!(constraints, PopulationConstraint(graph, s.num_dists, s.pop_dev))

    cycle_walk    = build_two_tree_cycle_walk(constraints)
    internal_walk = build_one_tree_cycle_walk(constraints)
    proposal = [(s.two_cycle_walk_frac, cycle_walk),
                (1.0 - s.two_cycle_walk_frac, internal_walk)]

    context = (graph=graph, base_graph=base_graph, num_dists=s.num_dists,
               pop_col=s.pop_col)
    if s.temper_kind == "linear"
        measure, ramp = build_annealed_measure(s.measure_specs, s.measure_params;
                                               context=context)
        scores, target_w = annealed_smc_scores_and_targets(measure)
        K = length(scores)
        base_w = ntuple(k -> ramp[scores[k]][1], K)
        path = LinearPath{K}(t -> ntuple(k -> base_w[k] + t * (target_w[k] - base_w[k]),
                                         K))
    else # "path"
        measure, path = build_path_measure(s.measure_specs, s.measure_params;
                                           context=context)
    end
    return (base_graph=base_graph, graph=graph, constraints=constraints,
            proposal=proposal, measure=measure, path=path)
end

"""
    ais_writer(s, ais_run, partition, path; config_file, ad_param, io_mode, write_header,
               atlas_format_version)

The atlas writer of an AIS run: log weights (`weight_type=Float64`) and the run's
`writer_stats`.
"""
function ais_writer(s, ais_run, partition, path; config_file, ad_param,
                    io_mode=s.io_mode, write_header=true,
                    atlas_format_version=s.atlas_format_version)
    writer = Writer(ais_run.measure, ais_run.constraints, partition, path;
                    additional_parameters=ad_param, weight_type=Float64,
                    output_districting=s.output_districting,
                    io_mode=io_mode, write_header=write_header,
                    description=s.description, config_file=config_file,
                    atlas_format_version=atlas_format_version)
    for stat in s.writer_stats
        push_writer!(writer, getfield(CycleWalk, Symbol(stat)))
    end
    return writer
end

"""
    print_log_weight_summary(log_weights)

Print the range of a run's log weights and their effective sample size.
"""
function print_log_weight_summary(log_weights)
    println("collected ", length(log_weights), " samples")
    isempty(log_weights) && return
    # stable: subtract the max before exponentiating
    max_lw = maximum(log_weights)
    w = exp.(log_weights .- max_lw)
    ess = sum(w)^2 / sum(w .^ 2)
    println("log weights: min=", round(minimum(log_weights), digits=3),
            " max=", round(max_lw, digits=3))
    println("effective sample size: ", round(ess, digits=2), " of ", length(log_weights))
end

"What an AIS runner's checkpoint records as its `sampler`: the state is a base chain's."
const AIS_CHECKPOINT_SAMPLER = "annealed importance sampling base chain"
