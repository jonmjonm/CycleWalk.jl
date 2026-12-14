# Sample NC districting plans with a VRA performance score, judged on the 2016
# and 2020 presidential elections.
#
# julia examples/run_vra_nc.jl
# julia examples/run_vra_nc.jl --chamber upper --steps 1e6 --cnty_w 4
#
# Options (defaults in `defaults` below):
#   --chamber       congressional (14 districts), upper (50) or lower (120)
#   --num_dists     override the chamber's number of districts
#   --pop_dev       override the chamber's population deviation
#   --steps         number of cycle walk steps (internal forest steps are extra)
#   --output_freq   cycle walk steps between outputs
#   --vra_weight    override the chamber's weight on the VRA score
#   --iso_weight    weight on the isoperimetric (Polsby-Popper) score
#   --cnty_w        >1 makes spanning trees less likely to cross county lines
#   --thread        run index; changes the random seed and the output name
#   --outpath       output directory

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using RandomNumbers
using CycleWalk

cycle_walk_frac = 0.1

chambers = Dict(
    "congressional" => (num_dists = 14,  pop_dev = 0.02, vra_weight = 30.0),
    "upper"         => (num_dists = 50,  pop_dev = 0.05, vra_weight = 10.0),
    "lower"         => (num_dists = 120, pop_dev = 0.05, vra_weight = 2.0),
)

### Parse variables ###
defaults = Dict{String, Any}(
    "chamber" => "congressional",
    "num_dists" => nothing,
    "pop_dev" => nothing,
    "steps" => 10^5,
    "output_freq" => 500,
    "vra_weight" => nothing,
    "iso_weight" => 0.0,
    "cnty_w" => 1.0,
    "base_seed" => 1029472,
    "mul_seed" => 512339,
    "thread" => 1,
    "outpath" => nothing,
)

function parse_args(args::Vector{String}, defaults::Dict{String, Any})
    iseven(length(args)) || error("every option needs a value: $args")
    params = copy(defaults)
    for ii = 1:2:length(args)
        name = replace(args[ii], r"^--" => "")
        haskey(defaults, name) || error("unrecognized option $(args[ii])")
        params[name] = args[ii+1]
    end
    return params
end

# options given on the command line arrive as strings
to_float(x) = x isa AbstractString ? parse(Float64, x) : Float64(x)
to_int(x) = Int(to_float(x)) # accepts e.g. "1e6"

params = parse_args(ARGS, defaults)
chamber = params["chamber"]
haskey(chambers, chamber) || error("unrecognized chamber $chamber")
num_dists = to_int(something(params["num_dists"], chambers[chamber].num_dists))
pop_dev = to_float(something(params["pop_dev"], chambers[chamber].pop_dev))
vra_weight = to_float(something(params["vra_weight"],
                                chambers[chamber].vra_weight))
iso_weight = to_float(params["iso_weight"])
cnty_w = to_float(params["cnty_w"])
cnty_w >= 1 || error("cnty_w must be at least 1")
thread = to_int(params["thread"])
seed = to_int(params["base_seed"]) + to_int(params["mul_seed"])*thread
steps = Int(round(to_int(params["steps"])/cycle_walk_frac))
output_freq = Int(round(to_int(params["output_freq"])/cycle_walk_frac))

### Elections ###
# A VRA election is a (primary, general) pair of stages, each listing the
# minority-preferred candidate first. Only general election results are used
# here, so the general fills both stages.
pres16 = ("G16_PR_D", "G16_PR_R")
pres20 = ("G20_PR_D", "G20_PR_R")
vra_elections = [(pres16, pres16), (pres20, pres20)]

# the score adds the margins of both stages; 1/2 undoes the repeated general
score_weights = [0.5, 0.5]
# the report counts how many of the elections each district performs in
report_weights = [1.0, 1.0]

### Set graph ###
pct_graph_path = joinpath(@__DIR__, "..", "test", "test_graphs",
                          "NC_pct21.json")
pop_col = "pop2020cen"
node_data = Set(["prec_id", "county", pop_col, "VAP2020cen", "BVAP2020ce",
                 "area", "border_length"])
for election in vra_elections, stage in election
    union!(node_data, stage)
end
base_graph = BaseGraph(pct_graph_path, pop_col, inc_node_data=node_data,
                       area_col="area", node_border_col="border_length",
                       edge_perimeter_col="length")

function county_edge_weight(base_graph, n1, n2)
    weight = base_graph.simple_graph.weights[n1, n2]
    county1 = base_graph.node_attributes[n1]["county"]
    county2 = base_graph.node_attributes[n2]["county"]
    return county1 == county2 ? weight : weight/cnty_w
end
cnty_w > 1 && modify_edge_weights!(base_graph, county_edge_weight)
graph = MultiLevelGraph(base_graph, ["prec_id"])

### Build partition ###
rng = PCG.PCGStateOneseq(UInt64, seed)
constraints = initialize_constraints()
add_constraint!(constraints, PopulationConstraint(graph, num_dists, pop_dev))
partition = LinkCutPartition(graph, constraints, num_dists; rng=rng)

cycle_walk = build_lifted_tree_cycle_walk(constraints)
internal_walk = build_internal_forest_walk(constraints)
proposal = [(cycle_walk_frac, cycle_walk),
            (1.0-cycle_walk_frac, internal_walk)]

### Build measure ###
measure = Measure()
push_energy!(measure, get_isoperimetric_score, iso_weight) # ignored if 0

# target the Black share of the voting age population
target_vra_dists = get_target_vra_districts(base_graph, num_dists,
                                            "VAP2020cen", "BVAP2020ce")
vra_score = build_performant_vra_score(base_graph, vra_elections;
                                       target_districts=target_vra_dists,
                                       weights=score_weights)
vra_report = build_performant_vra_report(base_graph, vra_elections;
                                         target_districts=target_vra_dists,
                                         weights=report_weights)
push_energy!(measure, vra_score, vra_weight, desc="vra_v1_score")

### Output ###
out_name = "vra_"*chamber*"_run"*string(thread)*"_vraw"*string(vra_weight)
out_name *= "_dists"*string(num_dists)*"_popdev"*string(pop_dev)
out_name *= "_cntyw"*string(cnty_w)*"_iso"*string(iso_weight)*".jsonl.gz"
out_dir = something(params["outpath"],
                    joinpath(@__DIR__, "..", "output", "NC", chamber))
mkpath(out_dir)
output_file_path = joinpath(out_dir, out_name)

ad_param = Dict{String, Any}(
    "chamber" => chamber,
    "popdev" => pop_dev,
    "cnty_w_scale" => cnty_w,
    "vra_weight" => vra_weight,
    "vra_elections" => ["G16_PR", "G20_PR"],
    "vra_target_districts" => target_vra_dists,
)
writer = Writer(measure, constraints, partition, output_file_path;
                additional_parameters=ad_param)
push_writer!(writer, get_isoperimetric_scores)
push_writer!(writer, vra_report, desc="vra_v1_report")
push_writer!(writer, vra_score, desc="vra_v1_score")

println("Targeting $target_vra_dists of $num_dists districts; ",
        "writing to $output_file_path")
@time run_metropolis_hastings!(partition, proposal, measure, steps, rng,
                               writer=writer, output_freq=output_freq,
                               seed=seed)
close_writer(writer)
