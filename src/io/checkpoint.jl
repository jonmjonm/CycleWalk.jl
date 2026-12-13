# =============================================================================
# End-of-run checkpoints
#
# A checkpoint is a small JSON file holding the state a Metropolis–Hastings chain
# needs to carry on: the spanning forest, the district labels and roots, the BUD
# walk's marked tree when it has one, the RNG state and the step count, plus
# (optionally) the proposal's name and the run's config. Everything else a
# `LinkCutPartition` holds is recomputed on load. The measure, constraints and
# proposals are not serialized; they are rebuilt from the config.
#
# A restored chain continues the same Markov chain, but it is not draw-for-draw
# identical to a run that never stopped: proposals sample from `Dict`/`Set` hash
# slots, whose layout depends on the history of the containers. Restoring the same
# checkpoint twice does give the same chain.
# =============================================================================

const CHECKPOINT_FORMAT = "CycleWalk checkpoint"
const CHECKPOINT_FORMAT_VERSION = 1
const CHECKPOINT_RNG = "PCGStateOneseq{UInt64}"

"""
    checkpoint_path(atlas_path; tag=nothing) -> String

Name of the checkpoint file belonging to the Atlas at `atlas_path`:
`<atlas_path>.checkpoint.json`, or `<atlas_path>.<tag>.checkpoint.json` with a `tag`.
A tag may hold letters, digits, `_`, `-`, `+` and `.`.
"""
function checkpoint_path(
    atlas_path::AbstractString;
    tag::Union{AbstractString, Nothing}=nothing
)
    tag === nothing && return string(atlas_path, ".checkpoint.json")
    occursin(r"^[A-Za-z0-9_+.\-]+$", tag) || throw(ArgumentError(
        "checkpoint tag \"$tag\" may hold only letters, digits, _ - + and ."))
    return string(atlas_path, ".", tag, ".checkpoint.json")
end

"""
    Checkpoint

A checkpoint read by [`load_checkpoint`](@ref): the `step` the chain had reached, the
`config` text and `metadata` it was saved with, and the raw `data` that
[`restore_partition`](@ref) and [`restore_rng`](@ref) read.
"""
struct Checkpoint
    path::String
    step::Int
    config::Union{String, Nothing}
    metadata::Dict{String, Any}
    data::AbstractDict
end

_graph_hash(path::AbstractString) = bytes2hex(open(sha256, path))

# The name of every node, in node order. Checkpoints refer to nodes by name, so the
# names have to tell the nodes apart.
function _node_names(graph::BaseGraph, node_col::String)
    names = String[string(graph.node_attributes[ni][node_col])
                   for ni = 1:graph.num_nodes]
    allunique(names) || throw(ArgumentError(
        "node column \"$node_col\" does not name nodes uniquely, so a checkpoint " *
        "cannot refer to them"))
    return names
end

"""
    save_checkpoint(path, partition, rng; step, proposal=nothing, graph_file=nothing,
                    config=nothing, metadata=Dict(), district_seats=nothing)

Write the state of a chain to `path`: the spanning forest, district labels and roots of
`partition`, the state of `rng`, and `step`, the last step the chain ran (which need not
be one that was written to an Atlas). The BUD walk's marked tree is saved too when the
partition holds one that is in step with it. `proposal`, when given, is recorded by name
(see [`describe_proposal`](@ref)) so that a restart can tell which walk it came from.
`graph_file`, when given, is hashed so a restart
on a different graph is refused. `config` (the run's TOML text) and `metadata` (any
JSON-serializable entries) are stored as they are. The file is written beside `path`
and moved into place, so an interrupted save leaves no partial checkpoint.
`district_seats`, the seat vector of a multi-member run (`constraints.seats`, see
[`set_district_seats!`](@ref)), is saved so that [`restore_partition`](@ref) can refuse
to continue the chain with different seats.

`rng` must be a `PCG.PCGStateOneseq(UInt64, …)`, as the runner scripts use. Restore
with [`load_checkpoint`](@ref), [`restore_partition`](@ref) and [`restore_rng`](@ref).
"""
function save_checkpoint(
    path::AbstractString,
    partition::LinkCutPartition,
    rng::AbstractRNG;
    step::Integer,
    proposal::Union{Function, Vector, Nothing}=nothing,
    graph_file::Union{AbstractString, Nothing}=nothing,
    config::Union{AbstractString, Nothing}=nothing,
    metadata::AbstractDict=Dict{String, Any}(),
    district_seats::Union{Nothing, AbstractVector{<:Integer}}=nothing
)
    rng isa typeof(PCG.PCGStateOneseq(UInt64, 0)) || throw(ArgumentError(
        "checkpoints support only the $CHECKPOINT_RNG generator, got $(typeof(rng))"))

    names = _node_names(partition.graph, partition.node_col)
    forest = Vector{String}[]
    for root in partition.district_roots
        for e in get_connected_edge_list(partition.lct.nodes[root])
            push!(forest, [names[src(e)], names[dst(e)]])
        end
    end

    # An out-of-step tree would be redrawn before its next use anyway, so leave it out.
    marked = get(partition.energy_data, QuotientTreeData, nothing)
    marked_tree = (marked === nothing || marked.identifier != partition.identifier) ?
        nothing : [[names[u], names[v]] for (u, v) in marked.edges]

    data = OrderedDict{String, Any}(
        "format"          => CHECKPOINT_FORMAT,
        "format_version"  => CHECKPOINT_FORMAT_VERSION,
        "date"            => string(Dates.now()),
        "package.version" => "CycleWalk v" * string(pkgversion(CycleWalk)),
        "julia_version"   => string(VERSION),
        "step"            => step,
        "proposal"        => proposal === nothing ? nothing : describe_proposal(proposal),
        # a string: the state is 128 bits, more than JSON numbers reliably carry
        "rng"             => Dict("type" => CHECKPOINT_RNG,
                                  "state" => string(rng.state)),
        "graph_sha256"    => graph_file === nothing ? nothing : _graph_hash(graph_file),
        "node_col"        => partition.node_col,
        "num_dists"       => partition.num_dists,
        "district_seats"  => district_seats === nothing ? nothing :
                             Int[s for s in district_seats],
        "nodes"           => names,
        "districts"       => partition.node_to_dist,
        "district_roots"  => names[partition.district_roots],
        "forest"          => forest,
        "marked_tree"     => marked_tree,
        "metadata"        => metadata,
        "config"          => config,
    )

    dir = dirname(abspath(path))
    mkpath(dir)
    tmp, io = mktemp(dir)
    try
        JSON.print(io, data)
        close(io)
        mv(tmp, path; force=true)
    finally
        close(io)
        rm(tmp; force=true)
    end
    return path
end

"""
    load_checkpoint(path) -> Checkpoint

Read the checkpoint at `path`, written by [`save_checkpoint`](@ref). Its `config` and
`metadata` are available before any graph is built, so a runner can build the graph the
config names and then call [`restore_partition`](@ref).
"""
function load_checkpoint(path::AbstractString)
    isfile(path) || throw(ArgumentError("checkpoint not found: $path"))
    data = JSON.parsefile(path)
    get(data, "format", nothing) == CHECKPOINT_FORMAT ||
        throw(ArgumentError("$path is not a CycleWalk checkpoint"))
    data["format_version"] == CHECKPOINT_FORMAT_VERSION || throw(ArgumentError(
        "$path has checkpoint format version $(data["format_version"]); this " *
        "CycleWalk reads version $CHECKPOINT_FORMAT_VERSION"))
    config = data["config"]
    return Checkpoint(String(path), Int(data["step"]),
                      config === nothing ? nothing : String(config),
                      Dict{String, Any}(data["metadata"]), data)
end

"""
    restore_rng(checkpoint)

Return a new generator in the state the checkpointed run's generator ended in.
"""
function restore_rng(checkpoint::Checkpoint)
    saved = checkpoint.data["rng"]
    saved["type"] == CHECKPOINT_RNG ||
        throw(ArgumentError("unsupported checkpoint generator $(saved["type"])"))
    rng = PCG.PCGStateOneseq(UInt64, 0)
    # assign the field: passing the value to the constructor would treat it as a seed
    rng.state = parse(UInt128, saved["state"])
    return rng
end

# Put the BUD walk's marked tree back: one cross-district edge per link of a spanning
# tree of the districts.
function _restore_marked_tree!(partition, saved, index, mismatch)
    num_dists = partition.num_dists
    length(saved) == num_dists - 1 ||
        mismatch("the marked tree needs $(num_dists - 1) edges")
    marked = QuotientTreeData(partition)
    joined = IntDisjointSet(num_dists)
    for (s, (u, v)) in enumerate(saved)
        i, j = index[u], index[v]
        has_edge(partition.graph.simple_graph, i, j) || mismatch("no edge $u - $v")
        a, b = partition.node_to_dist[i], partition.node_to_dist[j]
        in_same_set(joined, a, b) &&
            mismatch("the marked edges are not a spanning tree of the districts")
        union!(joined, a, b)
        key = ordered_edge_key(i, j)
        attach_slot!(marked, s, key,
                     Float64(get_weight(partition.graph.simple_graph, key...)),
                     partition.node_to_dist)
    end
    marked.identifier = partition.identifier
    partition.energy_data[QuotientTreeData] = marked
    return partition
end

"""
    restore_partition(checkpoint, graph; graph_file=nothing, district_seats=nothing)
        -> LinkCutPartition

Rebuild the checkpointed `LinkCutPartition` on `graph`: the same spanning forest, with
the same district labels and roots, and the same BUD marked tree if one was saved. Pass `graph_file`, the file `graph` was read from,
to check it against the hash the checkpoint recorded. `district_seats` is the seat vector
the restarted run uses (`constraints.seats`); it must be the one the checkpoint was
saved with, `nothing` for a run without multi-member districts. Throws an
`ArgumentError` when the checkpoint does not fit the graph or the seats. The caller
checks its constraints.
"""
function restore_partition(
    checkpoint::Checkpoint,
    graph::MultiLevelGraph;
    graph_file::Union{AbstractString, Nothing}=nothing,
    district_seats::Union{Nothing, AbstractVector{<:Integer}}=nothing
)
    data = checkpoint.data
    mismatch(what) = throw(ArgumentError(
        "checkpoint $(checkpoint.path) does not match the graph: $what"))

    # absent from checkpoints saved before multi-member districts: those had none
    saved_seats = get(data, "district_seats", nothing)
    saved_seats === nothing || (saved_seats = Int[Int(s) for s in saved_seats])
    want_seats = district_seats === nothing ? nothing : Int[s for s in district_seats]
    saved_seats == want_seats || throw(ArgumentError(
        "checkpoint $(checkpoint.path) was saved with district seats " *
        "$(something(saved_seats, "none")), but this run has " *
        "$(something(want_seats, "none"))"))

    saved_hash = data["graph_sha256"]
    if graph_file !== nothing && saved_hash !== nothing
        _graph_hash(graph_file) == saved_hash ||
            mismatch("$graph_file has changed or is a different file")
    end

    base_graph = graph.graphs_by_level[end]
    node_col = graph.levels[1]
    node_col == data["node_col"] ||
        mismatch("node column is \"$node_col\", saved \"$(data["node_col"])\"")
    names = _node_names(base_graph, node_col)
    index = Dict(name => ni for (ni, name) in enumerate(names))
    num_nodes = base_graph.num_nodes
    saved_names = data["nodes"]
    (length(saved_names) == num_nodes && all(n -> haskey(index, n), saved_names)) ||
        mismatch("the node names differ")

    num_dists = Int(data["num_dists"])
    forest = data["forest"]
    length(forest) == num_nodes - num_dists ||
        mismatch("a forest of $num_dists trees needs $(num_nodes - num_dists) edges")
    edges = map(forest) do (u, v)
        i, j = index[u], index[v]
        has_edge(base_graph.simple_graph, i, j) || mismatch("no edge $u - $v")
        Edge(i, j)
    end

    node_to_dist = zeros(Int, num_nodes)
    for (name, district) in zip(saved_names, data["districts"])
        node_to_dist[index[name]] = district
    end

    pops = Float64[Float64(base_graph.node_attributes[ni][base_graph.pop_col])
                   for ni = 1:num_nodes]
    lct = pop_link_cut_tree(base_graph.simple_graph, edges, pops)
    roots = Int[index[name] for name in data["district_roots"]]
    foreach(r -> evert!(lct.nodes[r]), roots)

    partition = LinkCutPartition(
        num_dists, Dict{Tuple{Int,Int}, Set{SimpleWeightedEdge}}(), roots,
        Dict(r => d for (d, r) in enumerate(roots)),
        Dict{Union{DataType, Tuple{DataType, Tuple}}, AbstractEnergyData}(),
        zeros(Int, num_nodes), zeros(Int, num_nodes), lct, node_col, base_graph,
        pops, 0)
    assign_district_map!(partition)
    partition.node_to_dist == node_to_dist ||
        mismatch("the forest and the district labels disagree")
    partition.node_to_dist_update .= partition.node_to_dist
    find_cross_district_edges!(partition)
    data["marked_tree"] === nothing ||
        _restore_marked_tree!(partition, data["marked_tree"], index, mismatch)
    return partition
end
