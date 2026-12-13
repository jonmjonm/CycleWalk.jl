## loads command line parameters
## These override the values in the TOML config file
## Everything downstream of the (overridden) TOML is computed by `derive_params` in
## parameterUtils.jl, which run_cyclewalk_extend.jl shares.

include("parameterUtils.jl") # derive_params / print_params / parameter_tag / --set

# `--set <table>.<key>=<value>` is repeatable, which ArgMacros has no macro for, so
# these are lifted out of ARGS before the declared flags are parsed. Doing it here
# means a new config key never needs a line added to this file to be swept.
cli_overrides = take_set_overrides!(ARGS)
overwrite_output = take_flag!(ARGS, "--overwrite")

args = @dictarguments begin
    @argumentoptional Int thread_id "--thread_id"
    @argumentoptional Number two_cycle_walk_frac "--two_cycle_walk_frac" "-f"
    @argumentoptional Number cycle_walk_steps "--cycle_walk_steps" "-s"
    @argumentoptional Number gamma "--gamma"
    @argumentoptional Number iso_weight "--iso_weight"
    @argumentoptional Int num_dists "--num_dists" "-n"
    @argumentoptional Number pop_dev "--pop_dev" "-p"
    @argumentoptional Bool run_diagnostics "--run_diagnostics" "-d"
    @positionalrequired String toml_config_file
end

toml_config_file=args[:toml_config_file] # set name of TOML config file from arguments
params=TOML.parsefile(toml_config_file) # parse TOML config file



# override TOML config values with command line config values
params["run"]["thread_id"]= args[:thread_id]!=nothing ? args[:thread_id] : params["run"]["thread_id"]
args[:two_cycle_walk_frac] === nothing || (params["mcmc"]["two_cycle_walk_frac"] = args[:two_cycle_walk_frac])
args[:cycle_walk_steps] === nothing || (params["mcmc"]["cycle_walk_steps"] = args[:cycle_walk_steps])
params["measure"]["gamma"]= args[:gamma]!=nothing ? args[:gamma] : get(params["measure"], "gamma", 0.0)
params["measure"]["iso_weight"]= args[:iso_weight]!=nothing ? args[:iso_weight] : get(params["measure"], "iso_weight", 0.0)
params["plans"]["pop_dev"]= args[:pop_dev]!=nothing ? args[:pop_dev] : params["plans"]["pop_dev"]
# num_dists may be absent when [plans] district_seats gives the districts
args[:num_dists] === nothing || (params["plans"]["num_dists"] = args[:num_dists])
params["run"]["run_diagnostics"]= args[:run_diagnostics]!=nothing ? args[:run_diagnostics] : params["run"]["run_diagnostics"]

# ...then the generic overrides, which reach keys no flag above names. A key a flag
# also set is an error rather than a silent winner: a run whose gamma has two answers
# should not pick one.
named_flags = OrderedDict("measure.gamma"          => (args[:gamma], "--gamma"),
                          "measure.iso_weight"     => (args[:iso_weight], "--iso_weight"),
                          "run.thread_id"          => (args[:thread_id], "--thread_id"),
                          "mcmc.two_cycle_walk_frac" => (args[:two_cycle_walk_frac], "--two_cycle_walk_frac"),
                          "mcmc.cycle_walk_steps"  => (args[:cycle_walk_steps], "--cycle_walk_steps"),
                          "plans.num_dists"        => (args[:num_dists], "--num_dists"),
                          "plans.pop_dev"          => (args[:pop_dev], "--pop_dev"),
                          "run.run_diagnostics"    => (args[:run_diagnostics], "--run_diagnostics"))
apply_set_overrides!(params, cli_overrides; named_flags=named_flags)
# from here on the list holds everything the command line set, flags included
record_flags!(cli_overrides, named_flags)

derived_params = derive_params(params, toml_config_file;
                               cli_overrides=cli_overrides)
ensure_writable(derived_params.output_file_path, derived_params.io_mode;
                overwrite=overwrite_output)
# checked before the graph is built, so a wrong path stops the run at once
derived_params.initial_plan === nothing || isfile(derived_params.initial_plan) ||
    error("initial plan not found: $(derived_params.initial_plan)")

@unpack gamma, iso_weight, cycle_walk_steps, two_cycle_walk_frac,
        outputDirectory, atlasNameBase, thread_id, cycle_walk_out_freq,
        map_directory, map_file, num_dists, pop_dev, node_data, pop_col,
        district_seats, num_seats, initial_plan, geo_units, measure_scores, measure_specs, measure_params, writer_stats,
        area_col, node_border_col,
        edge_perimeter_col, compress, output_districting, io_mode,
        description, atlas_format_version, rng_seed_base, blas_threads,
        rng_seed, steps, outfreq, atlasName, output_file_path, pctGraphPath,
        checkpoint_file, walk, length_key, run_length, ad_param = derived_params

print_params(derived_params)
