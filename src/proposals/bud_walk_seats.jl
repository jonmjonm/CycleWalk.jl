# Multi-member districts in the BUD walk (a seat vector set with `set_district_seats!`).
#
# A BUD cycle runs through `k` districts. Without seats, any `k` cuts whose arcs each
# hold one district's population are valid. With seats the arcs must have, in any
# order around the cycle, the seat counts the `k` districts had. Because the seat
# windows do not overlap, an arc's population fixes its seat count, so the DP of
# `build_cut_table` carries over with its row "t districts so far" replaced by "this
# many districts of each seat count so far". A cycle whose districts all have the
# same seat count does not need this: it uses `build_cut_table` with the window of
# that seat count, so runs without seats are untouched.

"""
    SeatClasses(cycle_seats, min_pop, max_pop)

The seat counts of the districts on one BUD cycle: the distinct counts `sizes`
(sorted), how many districts have each (`counts`), and each one's population window
`bounds` (`s` times the per-seat window `[min_pop, max_pop]`). A DP state is how many
districts of each size have been placed so far, encoded in mixed radix: state
`1 + Σ_j c_j * radix[j]`, so state `1` places none and `nstates` places all of them.
`seats_of_state` and `dists_of_state` give each state's total seats and districts.
"""
struct SeatClasses
    sizes::Vector{Int}
    counts::Vector{Int}
    bounds::Vector{Tuple{Float64, Float64}}
    radix::Vector{Int}
    nstates::Int
    seats_of_state::Vector{Int}
    dists_of_state::Vector{Int}
    total_seats::Int
    districts::Int
    min_pop::Float64
    max_pop::Float64
end

function SeatClasses(cycle_seats::AbstractVector{Int}, min_pop::Float64,
                     max_pop::Float64)
    sizes = sort!(unique(cycle_seats))
    counts = [count(==(s), cycle_seats) for s in sizes]
    radix = ones(Int, length(sizes))
    for j in 2:length(sizes)
        radix[j] = radix[j-1] * (counts[j-1] + 1)
    end
    nstates = radix[end] * (counts[end] + 1)
    seats_of = zeros(Int, nstates)
    dists_of = zeros(Int, nstates)
    for state in 1:nstates, j in eachindex(sizes)
        c = state_count(radix, counts, state, j)
        seats_of[state] += c * sizes[j]
        dists_of[state] += c
    end
    bounds = [(s * min_pop, s * max_pop) for s in sizes]
    return SeatClasses(sizes, counts, bounds, radix, nstates, seats_of, dists_of,
                       sum(cycle_seats), length(cycle_seats), min_pop, max_pop)
end

# number of districts of size class `j` placed in `state`
@inline state_count(radix::Vector{Int}, counts::Vector{Int}, state::Int, j::Int) =
    ((state - 1) ÷ radix[j]) % (counts[j] + 1)
@inline state_count(cls::SeatClasses, state::Int, j::Int) =
    state_count(cls.radix, cls.counts, state, j)

"""
    seat_class_of_pop(cls, pop)

The index `j` of the size class whose window `cls.bounds[j]` contains `pop`, or `0`.
"""
function seat_class_of_pop(cls::SeatClasses, pop::Float64)::Int
    for j in eachindex(cls.sizes)
        lo, hi = cls.bounds[j]
        lo <= pop <= hi && return j
    end
    return 0
end

"""
    SeatedCutTable

DP table for splitting a path of `m` nodes into districts of the seat counts in
`cls`, in any order. `S[p+1]` is the population of nodes `1..p`. Entry `W[state]`
at boundary `p` is the total weight of the ways to split nodes `1..p` into the
districts `state` counts, a way weighted by the product of the inverse edge weights
of its cuts (including the cut at `p` when `p < m`). A state is stored only on the
band `lo[state]:hi[state]` of boundaries whose population before and after can come
from its seats and the remaining seats. `S` is a `Vector`, or for a cycle opened at an
edge a [`ShiftedPrefix`](@ref).
"""
struct SeatedCutTable{V<:AbstractVector{Float64}}
    S::V
    W::Vector{Vector{Float64}}
    lo::Vector{Int}
    hi::Vector{Int}
    m::Int
    cls::SeatClasses
end

@inline function table_weight(tab::SeatedCutTable, state::Int, p::Int)::Float64
    (tab.lo[state] <= p <= tab.hi[state]) || return 0.0
    return tab.W[state][p - tab.lo[state] + 1]
end

"""
    build_seated_cut_table(node_pops, inv_edge_weights, cls)

Build the [`SeatedCutTable`](@ref) of a path with populations `node_pops`;
`inv_edge_weights[c]` is `1/weight` of the edge between nodes `c` and `c+1`. The
total weight of all valid segmentations is `table_weight(tab, cls.nstates, m)`
(zero when there is none).
"""
function build_seated_cut_table(
    node_pops::AbstractVector{<:Real},
    inv_edge_weights::AbstractVector{<:Real},
    cls::SeatClasses,
)::SeatedCutTable
    m = length(node_pops)
    S = zeros(Float64, m + 1)
    for i in 1:m
        S[i+1] = S[i] + node_pops[i]
    end
    return build_seated_cut_table_from_prefix(S, inv_edge_weights, cls)
end

"""
    build_seated_cut_table_from_prefix(S, inv_edge_weights, cls)

[`build_seated_cut_table`](@ref) from the path's prefix sums `S` (`S[p+1]` the
population of nodes `1..p`, `S[1] == 0`) instead of its node populations.
"""
function build_seated_cut_table_from_prefix(
    S::AbstractVector{Float64},
    inv_edge_weights::AbstractVector{<:Real},
    cls::SeatClasses,
)::SeatedCutTable
    m = length(S) - 1
    total = S[m+1]
    k = cls.districts
    nstates = cls.nstates

    lo = Vector{Int}(undef, nstates)
    hi = Vector{Int}(undef, nstates)
    W = Vector{Vector{Float64}}(undef, nstates)
    # per size class, the pointers that replace the two binary searches of each entry
    # (see advance_first)
    nsizes = length(cls.sizes)
    ifirst = zeros(Int, nsizes)
    ilast = zeros(Int, nsizes)
    lo[1] = hi[1] = 0
    W[1] = [1.0]
    for state in 2:nstates
        if state == nstates
            lo[state] = hi[state] = m
        else
            σ = cls.seats_of_state[state]
            rest = cls.total_seats - σ
            t = cls.dists_of_state[state]
            lo_s = searchsortedfirst(S, max(σ * cls.min_pop,
                                            total - rest * cls.max_pop)) - 1
            hi_s = searchsortedlast(S, min(σ * cls.max_pop,
                                          total - rest * cls.min_pop)) - 1
            # every district holds at least one node
            lo[state] = max(lo_s, t)
            hi[state] = min(hi_s, m - (k - t))
        end
        W[state] = zeros(Float64, max(hi[state] - lo[state] + 1, 0))
        if lo[state] <= hi[state]
            s0 = S[lo[state]+1]
            for j in 1:nsizes
                blo, bhi = cls.bounds[j]
                ifirst[j] = searchsortedfirst(S, s0 - bhi)
                ilast[j] = searchsortedlast(S, s0 - blo)
            end
        end
        for q in lo[state]:hi[state]
            s = S[q+1]
            acc = 0.0
            for j in eachindex(cls.sizes)
                state_count(cls, state, j) > 0 || continue
                prev = state - cls.radix[j]
                lo[prev] > hi[prev] && continue
                blo, bhi = cls.bounds[j]
                ifirst[j] = advance_first(S, ifirst[j], s - bhi)
                ilast[j] = advance_last(S, ilast[j], s - blo)
                plo = max(ifirst[j] - 1, lo[prev])
                phi = min(ilast[j] - 1, hi[prev], q - 1)
                Wprev = W[prev]
                for p in plo:phi
                    acc += Wprev[p - lo[prev] + 1]
                end
            end
            W[state][q - lo[state] + 1] = q < m ? acc * inv_edge_weights[q] : acc
        end
    end
    return SeatedCutTable(S, W, lo, hi, m, cls)
end

"""
    rotated_seated_cut_table(cycle::DoubledCycle, e, cls)

[`build_seated_cut_table`](@ref) for the cycle cut open at edge `e`: the path starts
at cycle node `mod1(e+1, m)`, and path edge `c` is cycle edge `mod1(e+c, m)`. The
path is read from the [`DoubledCycle`](@ref) without copying it.
"""
rotated_seated_cut_table(cycle::DoubledCycle, e::Int, cls::SeatClasses) =
    build_seated_cut_table_from_prefix(opened_prefix(cycle, e), opened_inv_w(cycle, e),
                                       cls)

"""
    select_next_seated_cut(tab, q, state, rng)

One backward step of the seated DP walk: given that nodes up to boundary `q` are
split into the districts `state` counts, choose the last district (its size class
`j` and its first boundary `p`) with probability proportional to
`W[state - e_j](p)`. Returns `(p, previous state, log_prob)`, or `nothing` if there
is no valid choice.
"""
function select_next_seated_cut(
    tab::SeatedCutTable,
    q::Int,
    state::Int,
    rng::AbstractRNG,
)::Union{Nothing, Tuple{Int, Int, Float64}}
    cls = tab.cls
    S = tab.S
    s = S[q+1]
    # the candidate (class, range of p) pairs, and their total weight
    total = 0.0
    for j in eachindex(cls.sizes)
        state_count(cls, state, j) > 0 || continue
        prev = state - cls.radix[j]
        blo, bhi = cls.bounds[j]
        plo = max(searchsortedfirst(S, s - bhi) - 1, tab.lo[prev])
        phi = min(searchsortedlast(S, s - blo) - 1, tab.hi[prev], q - 1)
        for p in plo:phi
            total += table_weight(tab, prev, p)
        end
    end
    total > 0 || return nothing

    r = rand(rng) * total
    running = 0.0
    chosen_p, chosen_prev, chosen_w = 0, 0, 0.0
    for j in eachindex(cls.sizes)
        state_count(cls, state, j) > 0 || continue
        prev = state - cls.radix[j]
        blo, bhi = cls.bounds[j]
        plo = max(searchsortedfirst(S, s - bhi) - 1, tab.lo[prev])
        phi = min(searchsortedlast(S, s - blo) - 1, tab.hi[prev], q - 1)
        for p in plo:phi
            w = table_weight(tab, prev, p)
            w > 0 || continue
            # also the floating-point fallback: the last positive choice
            chosen_p, chosen_prev, chosen_w = p, prev, w
            running += w
            r <= running && return chosen_p, chosen_prev, log(chosen_w / total)
        end
    end
    return chosen_p, chosen_prev, log(chosen_w / total)
end

"""
    achievable_seat_sums(cls)

For `t = 1..k-1`, the distinct totals of seats that `t` of the cycle's districts can
have: `sums[t]`.
"""
function achievable_seat_sums(cls::SeatClasses)::Vector{Vector{Int}}
    sums = [Int[] for _ in 1:(cls.districts - 1)]
    for state in 2:(cls.nstates - 1)
        t = cls.dists_of_state[state]
        σ = cls.seats_of_state[state]
        σ in sums[t] || push!(sums[t], σ)
    end
    return sums
end

"""
    find_candidate_seated_cut_edges(cycle_weights, cls)

The cycle edges that pass a cheap necessary condition for being a cut of some valid
collection: going around the cycle from the edge, for every `t = 1..k-1` some
boundary must have its population before it in the window of `σ` seats and after it
in the window of the other seats, for some `σ` in `sums[t]` (see
[`achievable_seat_sums`](@ref)). Every edge with a valid collection passes, so the
sampler, which keeps only the edges whose DP weight `Z[e]` is positive, does not
depend on how many others pass.

For each `(t, σ)` the allowed populations before the boundary form one interval
`[L, U]`, so edge `e` passes it when some boundary's prefix sum lies in
`pre[e+1] .+ [L, U]` on the doubled cycle. That window only moves forward with `e`,
so one pointer that moves forward checks every edge in `O(m)`, instead of walking the
cycle once per edge. The interval is widened by a relative `1e-9`, so that rounding
never drops an edge that has a valid collection; at worst it lets one through that
the DP then gives `Z[e] = 0`.
"""
function find_candidate_seated_cut_edges(
    cycle_weights::Vector{Float64},
    cls::SeatClasses,
)::Vector{Int}
    m = length(cycle_weights)
    sums = achievable_seat_sums(cls)
    total = sum(cycle_weights)
    pre = Vector{Float64}(undef, 2m + 1)
    pre[1] = 0.0
    for j in 1:2m
        pre[j+1] = pre[j] + cycle_weights[mod1(j, m)]
    end
    slack = 1e-9 * max(total, 1.0)
    passes = trues(m)
    ok_t = falses(m)
    for t in 1:(cls.districts - 1)
        fill!(ok_t, false)
        for σ in sums[t]
            rest = cls.total_seats - σ
            L = max(σ * cls.min_pop, total - rest * cls.max_pop) - slack
            U = min(σ * cls.max_pop, total - rest * cls.min_pop) + slack
            L <= U || continue
            # boundaries of the cycle opened at e are pre[j] - pre[e+1] for
            # j in e+2:e+m; j is the first of them at or above the window's start
            j = 1
            for e in 1:m
                base = pre[e+1]
                j = max(j, e + 2)
                while j <= e + m && pre[j] < base + L
                    j += 1
                end
                j <= e + m && pre[j] <= base + U && (ok_t[e] = true)
            end
        end
        passes .&= ok_t
    end
    return findall(passes)
end

"""
    seat_piece_labels(piece_of, npieces, labels, path, node_to_dist, cycle_weights,
                      seats, pc)

Labels of the pieces of a seated BUD move. `piece_of[i]` is the new piece of cycle
node `i`, and `labels` the old labels of the cycle's districts. Each label keeps its
seat count, so a piece takes a label of the seat count its population fits; among
pieces and labels of the same seat count, labels are matched to pieces to maximize
the population they share (the overlap, in people, measured on the cycle's collapsed
weights; ties are broken by the assignment solver, deterministically).
"""
function seat_piece_labels(
    piece_of::Vector{Int},
    npieces::Int,
    labels::Vector{Int},
    path::AbstractVector{<:Node},
    node_to_dist::Vector{Int},
    cycle_weights::Vector{Float64},
    seats::Vector{Int},
    pc::PopulationConstraint,
)::Vector{Int}
    k = length(labels)
    @assert npieces == k
    label_index = Dict(d => i for (i, d) in enumerate(labels))
    overlap = zeros(Float64, k, k)          # piece × old label
    piece_pop = zeros(Float64, k)
    for i in eachindex(piece_of)
        j = piece_of[i]
        w = cycle_weights[i]
        piece_pop[j] += w
        overlap[j, label_index[node_to_dist[path[i].vertex]]] += w
    end
    piece_label = zeros(Int, k)
    for s in unique(seats[d] for d in labels)
        lo, hi = seat_pop_bounds(pc, s)
        js = [j for j in 1:k if lo <= piece_pop[j] <= hi]
        ls = [i for i in 1:k if seats[labels[i]] == s]
        @assert length(js) == length(ls) "pieces do not match the seat counts"
        if length(js) == 1
            piece_label[js[1]] = labels[ls[1]]
        else
            # hungarian minimizes a nonnegative cost: maximize the overlap
            sub = overlap[js, ls]
            assignment, _ = hungarian(maximum(sub) .- sub)
            for (a, j) in enumerate(js)
                piece_label[j] = labels[ls[assignment[a]]]
            end
        end
    end
    return piece_label
end
