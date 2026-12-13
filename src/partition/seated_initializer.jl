# Initial plans for multi-member districts (a seat vector set with
# `set_district_seats!`). MetropolizedForestRecom only draws plans of equal-sized
# districts, so seated plans are drawn here by splitting random spanning trees, or
# supplied by the caller as an assignment.

"""
    random_weighted_neighbor(weights, u, active, rng)

A neighbor `v` of `u` with `active[v]`, chosen with probability proportional to the
edge weight `weights[u, v]` (zero-weight entries are not edges).
"""
function random_weighted_neighbor(
    weights::SparseMatrixCSC{Float64, Int},
    u::Int,
    active::BitVector,
    rng::AbstractRNG,
)::Int
    rows = rowvals(weights)
    vals = nonzeros(weights)
    total = 0.0
    for k in nzrange(weights, u)
        v = rows[k]
        (active[v] && vals[k] > 0) && (total += vals[k])
    end
    total > 0 || throw(ArgumentError("vertex $u has no neighbor in its region"))
    r = rand(rng) * total
    chosen = 0
    for k in nzrange(weights, u)
        v = rows[k]
        (active[v] && vals[k] > 0) || continue
        chosen = v
        r -= vals[k]
        r <= 0 && break
    end
    return chosen
end

"""
    wilson_parents(weights, nodes, active, rng)

A weighted uniform spanning tree of the subgraph induced on `nodes` (the vertices
with `active` set), drawn by Wilson's algorithm. Returns `(root, parent)`, where
`parent[v]` is `v`'s parent toward `root` for every non-root `v` in `nodes`. The
induced subgraph must be connected.
"""
function wilson_parents(
    weights::SparseMatrixCSC{Float64, Int},
    nodes::Vector{Int},
    active::BitVector,
    rng::AbstractRNG,
)
    n = size(weights, 1)
    in_tree = falses(n)
    parent = zeros(Int, n)
    root = nodes[rand(rng, 1:length(nodes))]
    in_tree[root] = true
    for v in nodes
        u = v
        while !in_tree[u]
            parent[u] = random_weighted_neighbor(weights, u, active, rng)
            u = parent[u]
        end
        u = v
        while !in_tree[u]
            in_tree[u] = true
            u = parent[u]
        end
    end
    return root, parent
end

"""
    seated_initial_assignment(graph, constraints, rng; max_tree_draws=1000,
                              max_restarts=100)::Vector{Int}

Draw a plan whose district `d` has population in `seats[d] * [min_pop, max_pop]`,
returned as a node-to-district vector over `graph`'s nodes. The seat vector and the
per-seat bounds are read from `constraints`.

One district is split off at a time. A weighted uniform spanning tree of the
remaining region is drawn, and the tree edges are found whose removal leaves one side
in the window of a seat count `s` still to be placed and the other side in the
window of the seats left over (`(Σ - s) * [min_pop, max_pop]`). One such edge and
side is picked uniformly, that side becomes a district with `s` seats, and the other
side, which is connected, is the region for the next split. If no tree edge works
after `max_tree_draws` trees, the whole plan is restarted, up to `max_restarts`
times. This draws *a* valid plan to start a chain from, not a sample from any
particular measure.
"""
function seated_initial_assignment(
    graph::BaseGraph,
    constraints::Constraints,
    rng::AbstractRNG;
    max_tree_draws::Int=1000,
    max_restarts::Int=100,
)::Vector{Int}
    seats = constraints.seats
    seats === nothing && throw(ArgumentError("no seat vector is set"))
    pc = constraints.population_constraint
    weights = SparseMatrixCSC{Float64, Int}(graph.simple_graph.weights)
    is_connected(graph.simple_graph) ||
        throw(ArgumentError("the graph must be connected to draw a seated plan"))
    pops = Float64[Float64(graph.node_attributes[ni][graph.pop_col])
                   for ni in 1:graph.num_nodes]

    for _ in 1:max_restarts
        assignment = try_seated_assignment(weights, pops, seats, pc, rng,
                                           max_tree_draws)
        assignment === nothing || return assignment
    end
    throw(ErrorException("could not draw an initial plan with seats $seats in " *
                         "$max_restarts attempts; check the population tolerance"))
end

"""
    try_seated_assignment(weights, pops, seats, pc, rng, max_tree_draws)

One attempt of [`seated_initial_assignment`](@ref): returns the node-to-district
vector, or `nothing` if some split found no valid tree edge in `max_tree_draws`
trees.
"""
function try_seated_assignment(
    weights::SparseMatrixCSC{Float64, Int},
    pops::Vector{Float64},
    seats::Vector{Int},
    pc::PopulationConstraint,
    rng::AbstractRNG,
    max_tree_draws::Int,
)::Union{Nothing, Vector{Int}}
    n = length(pops)
    assignment = zeros(Int, n)
    active = trues(n)
    region = collect(1:n)
    unplaced = collect(1:length(seats))      # labels still to place
    min_pop, max_pop = Float64(pc.min_pop), Float64(pc.max_pop)
    fits(pop, s) = s * min_pop <= pop <= s * max_pop

    sub = zeros(Float64, n)
    while length(unplaced) > 1
        region_pop = sum(pops[v] for v in region)
        seats_left = sum(seats[d] for d in unplaced)
        sizes = unique(seats[d] for d in unplaced)
        found = false
        for _ in 1:max_tree_draws
            root, parent = wilson_parents(weights, region, active, rng)
            order = tree_preorder(region, root, parent)
            for v in order
                sub[v] = pops[v]
            end
            for v in Iterators.reverse(order)
                v == root || (sub[parent[v]] += sub[v])
            end
            # (vertex below the cut, seat count, piece is the subtree side?)
            candidates = Tuple{Int, Int, Bool}[]
            for v in order
                v == root && continue
                below, above = sub[v], region_pop - sub[v]
                for s in sizes
                    fits(below, s) && fits(above, seats_left - s) &&
                        push!(candidates, (v, s, true))
                    fits(above, s) && fits(below, seats_left - s) &&
                        push!(candidates, (v, s, false))
                end
            end
            isempty(candidates) && continue

            v, s, piece_is_subtree = candidates[rand(rng, 1:length(candidates))]
            label_ind = findfirst(d -> seats[d] == s, unplaced)
            label = unplaced[label_ind]
            deleteat!(unplaced, label_ind)
            in_subtree = subtree_mask(order, root, parent, v, n)
            for u in region
                in_subtree[u] == piece_is_subtree || continue
                assignment[u] = label
                active[u] = false
            end
            filter!(u -> active[u], region)
            found = true
            break
        end
        found || return nothing
    end
    last_label = only(unplaced)
    fits(sum(pops[v] for v in region), seats[last_label]) || return nothing
    for u in region
        assignment[u] = last_label
    end
    return assignment
end

"""
    tree_preorder(nodes, root, parent)

The vertices of the tree on `nodes` given by `parent` (rooted at `root`), ordered so
every vertex comes after its parent.
"""
function tree_preorder(nodes::Vector{Int}, root::Int, parent::Vector{Int})
    children = Dict{Int, Vector{Int}}()
    for v in nodes
        v == root && continue
        push!(get!(children, parent[v], Int[]), v)
    end
    order = Int[root]
    i = 1
    while i <= length(order)
        for c in get(children, order[i], Int[])
            push!(order, c)
        end
        i += 1
    end
    return order
end

"""
    subtree_mask(order, root, parent, v, n)

A length-`n` mask of the vertices in the subtree below `v` (inclusive), given a
parent-before-child `order` of the tree.
"""
function subtree_mask(order::Vector{Int}, root::Int, parent::Vector{Int},
                      v::Int, n::Int)::BitVector
    mask = falses(n)
    mask[v] = true
    for u in order                     # parents come first, so one pass suffices
        (u == root || u == v) && continue
        mask[parent[u]] && (mask[u] = true)
    end
    return mask
end

"""
    match_labels_to_seats(dist_pops, constraints)

Given the populations of a plan's districts, return `perm` with `perm[d]` the label
district `d` should carry so that every label's population fits its seat count.
Districts already in their own label's window keep it; the others are given an
unused label of the seat count their population fits. Throws an `ArgumentError` if
a population fits no seat count or the plan's seat counts differ from the seat
vector.
"""
function match_labels_to_seats(dist_pops::AbstractVector{<:Real},
                               constraints::Constraints)::Vector{Int}
    seats = constraints.seats
    K = length(seats)
    length(dist_pops) == K || throw(ArgumentError(
        "the plan has $(length(dist_pops)) districts but the seat vector has $K"))
    pc = constraints.population_constraint
    sizes = [seat_count_for_pop(constraints, p) for p in dist_pops]
    for d in 1:K
        sizes[d] == 0 && throw(ArgumentError(
            "district $d has population $(dist_pops[d]), which fits no seat count " *
            "in $seats"))
    end
    sort(sizes) == sort(seats) || throw(ArgumentError(
        "the plan's seat counts $(sort(sizes)) do not match the seat vector " *
        "$(sort(seats))"))

    perm = zeros(Int, K)
    used = falses(K)
    for d in 1:K                                   # keep labels that already fit
        if sizes[d] == seats[d]
            perm[d] = d
            used[d] = true
        end
    end
    for d in 1:K
        perm[d] == 0 || continue
        t = findfirst(l -> !used[l] && seats[l] == sizes[d], 1:K)
        perm[d] = t
        used[t] = true
    end
    return perm
end

"""
    check_supplied_plan(base_graph, node_col, assignment)

Throw an `ArgumentError` unless `assignment` (each node's one-tuple name, read from
`node_col`, to its district) names every node of `base_graph` and no other, labels its
districts `1:K`, and has every district connected.
"""
function check_supplied_plan(base_graph::BaseGraph, node_col::AbstractString,
                             assignment::AbstractDict)
    n = base_graph.num_nodes
    dist = zeros(Int, n)
    for ni in 1:n
        key = (string(base_graph.node_attributes[ni][node_col]),)
        haskey(assignment, key) ||
            throw(ArgumentError("node $(key[1]) is missing from the plan"))
        dist[ni] = assignment[key]
    end
    length(assignment) == n || throw(ArgumentError(
        "the plan names $(length(assignment)) nodes but the graph has $n; " *
        "some of its names are not nodes of the graph"))
    labels = sort!(unique(dist))
    K = length(labels)
    labels == 1:K || throw(ArgumentError(
        "the plan's districts must be labelled 1 to $K; it uses $labels"))

    # count the connected pieces of each district
    g = base_graph.simple_graph
    pieces = zeros(Int, K)
    seen = falses(n)
    stack = Int[]
    for start in 1:n
        seen[start] && continue
        d = dist[start]
        pieces[d] += 1
        seen[start] = true
        push!(stack, start)
        while !isempty(stack)
            u = pop!(stack)
            for v in neighbors(g, u)
                (seen[v] || dist[v] != d) && continue
                seen[v] = true
                push!(stack, v)
            end
        end
    end
    split = findall(>(1), pieces)
    isempty(split) || throw(ArgumentError(
        "the plan's district$(length(split) > 1 ? "s" : "") $(join(split, ", ")) " *
        "$(length(split) > 1 ? "are" : "is") not connected"))
    return nothing
end

"""
    LinkCutPartition(graph::MultiLevelGraph, constraints, node_to_district;
                     rng=PCG.PCGStateOneseq(UInt64))

Build a `LinkCutPartition` from a supplied plan: `node_to_district` maps each node's
one-tuple id to its district (the form an Atlas records). The labels of
`node_to_district` are kept, except that with a seat vector set (see
[`set_district_seats!`](@ref)) districts whose population does not fit their label's
seat count are relabelled to a label that fits. Throws an `ArgumentError` if the
plan does not name every node exactly once, labels its districts other than `1:K`,
has a district that is not connected, or does not satisfy `constraints`.
"""
function LinkCutPartition(
    graph::MultiLevelGraph,
    constraints::Constraints,
    node_to_district::AbstractDict{<:Tuple{Vararg{String}}, <:Integer};
    rng::AbstractRNG=PCG.PCGStateOneseq(UInt64),
)
    assignment = Dict{Tuple{Vararg{String}}, Int}(node_to_district)
    check_supplied_plan(graph.graphs_by_level[end], graph.levels[end], assignment)
    partition = LinkCutPartition(MultiLevelPartition(graph, assignment), rng)
    relabel_districts!(partition, assignment)      # keep the supplied labels
    if has_district_seats(constraints)
        check_seat_windows_disjoint(constraints)
        pops = zeros(Float64, partition.num_dists)
        for ni in 1:partition.graph.num_nodes
            pops[partition.node_to_dist[ni]] += partition.node_pops[ni]
        end
        perm = match_labels_to_seats(pops, constraints)
        if perm != 1:partition.num_dists
            relabel_districts!(partition,
                               Dict(key => perm[d] for (key, d) in assignment))
        end
    end
    satisfies_constraints(partition, constraints; check_population=true) ||
        throw(ArgumentError("the supplied plan does not satisfy the constraints"))
    return partition
end

"""
    seated_link_cut_partition(graph, constraints, num_dists; rng)

The multi-member branch of `LinkCutPartition(graph, constraints, num_dists)`: check
that the seat vector can be used, draw a plan with
[`seated_initial_assignment`](@ref), and build the partition from it so that label
`d` has `seats[d]` seats.
"""
function seated_link_cut_partition(
    graph::MultiLevelGraph,
    constraints::Constraints,
    num_dists::Int;
    rng::AbstractRNG=PCG.PCGStateOneseq(UInt64),
)
    seats = constraints.seats
    num_dists == length(seats) || throw(ArgumentError(
        "num_dists is $num_dists but the seat vector $seats has $(length(seats)) " *
        "districts; with multi-member districts num_dists is the number of " *
        "districts, length(seats)"))
    isempty(constraints.constraints) || throw(ArgumentError(
        "multi-member districts do not yet support other constraints " *
        "($(join(constraints.descriptions, ", ")))"))
    check_seat_windows_disjoint(constraints)

    base_graph = graph.graphs_by_level[end]
    lo, hi = seat_pop_bounds(constraints.population_constraint, sum(seats))
    lo <= base_graph.total_pop <= hi || throw(ArgumentError(
        "the total population $(base_graph.total_pop) is outside the window " *
        "[$lo, $hi] of $(sum(seats)) seats; build the population constraint with " *
        "PopulationConstraint(graph, sum(seats), tol)"))
    assignment_vec = seated_initial_assignment(base_graph, constraints, rng)
    node_col = graph.levels[end]
    assignment = Dict{Tuple{Vararg{String}}, Int}(
        (string(base_graph.node_attributes[ni][node_col]),) => assignment_vec[ni]
        for ni in 1:base_graph.num_nodes)
    return LinkCutPartition(graph, constraints, assignment; rng=rng)
end
