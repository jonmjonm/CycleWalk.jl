# A BUD cycle opened at each candidate edge, without copying it.
#
# The BUD walk builds one DP table for every candidate first edge `e` of a cycle, on
# the path that cutting the cycle at `e` leaves. Copying and re-summing that path for
# every `e` was a large share of the walk's time, so the cycle is doubled once and each
# opened path reads its populations and edge weights from it at an offset.

"""
    ShiftedPrefix(pre, offset, len)

The prefix sums of a cycle opened at edge `offset`, read without copying from the
prefix sums `pre` of the doubled cycle: element `i` is
`pre[offset + i] - pre[offset + 1]`, for `i = 1..len`. Element `1` is `0`, and for
integer populations (exact in `Float64`) every element is exactly the sum a sequential
prefix sum of the opened path gives.
"""
struct ShiftedPrefix <: AbstractVector{Float64}
    pre::Vector{Float64}
    offset::Int
    base::Float64
    len::Int
end

ShiftedPrefix(pre::Vector{Float64}, offset::Int, len::Int) =
    ShiftedPrefix(pre, offset, pre[offset+1], len)

Base.size(s::ShiftedPrefix) = (s.len,)
Base.IndexStyle(::Type{ShiftedPrefix}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(s::ShiftedPrefix, i::Int) =
    s.pre[s.offset + i] - s.base

"""
    DoubledCycle(node_pops, inv_w)

A cycle of `m` nodes, laid out twice so that the path left by cutting it at any edge
`e` is one contiguous stretch. Cycle node `i` has population `node_pops[i]`, and cycle
edge `i` (joining nodes `i` and `i+1`; edge `m` closes the cycle) has inverse weight
`inv_w[i]`. `pre[j+1]` is the population of the first `j` nodes of the doubled cycle,
and `inv_w[c]` is the inverse weight of its edge `c`. See [`opened_prefix`](@ref) and
[`opened_inv_w`](@ref).
"""
struct DoubledCycle
    pre::Vector{Float64}
    inv_w::Vector{Float64}
    m::Int
end

function DoubledCycle(node_pops::AbstractVector{<:Real},
                      inv_w::AbstractVector{<:Real})
    m = length(node_pops)
    pre = Vector{Float64}(undef, 2m + 1)
    pre[1] = 0.0
    for j in 1:2m
        pre[j+1] = pre[j] + node_pops[mod1(j, m)]
    end
    return DoubledCycle(pre, Float64[inv_w[mod1(c, m)] for c in 1:2m], m)
end

"""
    opened_prefix(cycle, e)

The prefix sums of the path left by cutting `cycle` (a [`DoubledCycle`](@ref)) at
edge `e`: path node `r` is cycle node `mod1(e + r, m)`, and element `p+1` is the
population of path nodes `1..p`.
"""
opened_prefix(cycle::DoubledCycle, e::Int) = ShiftedPrefix(cycle.pre, e, cycle.m + 1)

"""
    opened_inv_w(cycle, e)

The inverse edge weights of the path left by cutting `cycle` at edge `e`: path edge
`c` (between path nodes `c` and `c+1`) is cycle edge `mod1(e + c, m)`.
"""
opened_inv_w(cycle::DoubledCycle, e::Int) =
    view(cycle.inv_w, (e + 1):(e + cycle.m - 1))

# Searches on prefix sums that move forward. A DP table looks up, for each boundary
# `q` of a row, the range of earlier boundaries whose segment has a valid population;
# as `q` grows that range only moves forward. So each row places its two pointers with
# one binary search and then moves them forward, instead of searching again per `q`.

"""
    advance_first(S, i, x)

`searchsortedfirst(S, x)` (the first index with `S[i] >= x`, or `length(S) + 1`),
found by moving forward from index `i`, which must be at or before the answer: for
example the answer for an earlier `x' <= x`. Compares with `isless`, as
`searchsortedfirst` does, so the two always agree.
"""
@inline function advance_first(S::AbstractVector{Float64}, i::Int, x::Float64)
    n = length(S)
    @inbounds while i <= n && isless(S[i], x)
        i += 1
    end
    return i
end

"""
    advance_last(S, j, x)

`searchsortedlast(S, x)` (the last index with `S[j] <= x`, or `0`), found by moving
forward from index `j`, which must be at or before the answer: for example the answer
for an earlier `x' <= x`. Compares with `isless`, as `searchsortedlast` does.
"""
@inline function advance_last(S::AbstractVector{Float64}, j::Int, x::Float64)
    n = length(S)
    @inbounds while j < n && !isless(x, S[j+1])
        j += 1
    end
    return j
end
