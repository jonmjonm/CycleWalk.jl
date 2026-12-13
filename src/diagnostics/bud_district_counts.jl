"""
    BudDistrictCountDiagnostic <: AbstractProposalDiagnostics

Counts BUD-walk moves by the number of districts involved, in two tables,
`data_vec["proposed"]` and `data_vec["accepted"]`. Each is a sorted list of
`[k, j, count]` rows:

- `k` is the number of districts on the cycle (1 for an internal forest walk);
- `j` is the number of districts whose node sets differ under the proposed plan, or
  `-1` when there is no proposed plan (no valid cut, or the constraints fail).

A move that only changes the marked tree, or nothing at all, has `j = 0`. The tables
cover the steps since the previous output, like the other diagnostics.
"""
struct BudDistrictCountDiagnostic <: AbstractProposalDiagnostics
    data_vec::Dict{String, Vector{Vector{Int}}}
    pending::Vector{Int}  # [k, j] of a proposal awaiting the accept test, or empty
end

"""
    BudDistrictCountDiagnostic()

Construct an empty [`BudDistrictCountDiagnostic`](@ref).
"""
BudDistrictCountDiagnostic() = BudDistrictCountDiagnostic(
    Dict("proposed" => Vector{Int}[], "accepted" => Vector{Int}[]), Int[])

# Add one to the row for (k, j), inserting it in sorted order if it is new.
function _count_move!(table::Vector{Vector{Int}}, k::Int, j::Int)
    i = searchsortedfirst(table, (k, j); by=row -> (row[1], row[2]))
    if i <= length(table) && table[i][1] == k && table[i][2] == j
        table[i][3] += 1
    else
        insert!(table, i, [k, j, 1])
    end
    return
end

"""
    record_bud_proposal!(diagnostics, k, j; accepted=nothing)

Count a proposal with `k` districts on the cycle and `j` changed (`-1`: no proposed
plan). With `accepted=nothing` the sampler decides, and [`record_accepted!`](@ref)
reports an acceptance; `true` or `false` settles it here. No-op without a
[`BudDistrictCountDiagnostic`](@ref).
"""
function record_bud_proposal!(
    diagnostics::Union{ProposalDiagnostics, Nothing},
    k::Int,
    j::Int;
    accepted::Union{Nothing, Bool}=nothing
)
    diagnostics === nothing && return
    !haskey(diagnostics, BudDistrictCountDiagnostic) && return
    diagnostic = diagnostics[BudDistrictCountDiagnostic]
    empty!(diagnostic.pending)
    _count_move!(diagnostic.data_vec["proposed"], k, j)
    if accepted === nothing
        append!(diagnostic.pending, (k, j))
    elseif accepted
        _count_move!(diagnostic.data_vec["accepted"], k, j)
    end
    return
end

"""
    record_accepted!(diagnostics)

Called by the sampler when it accepts a proposal, for diagnostics that tally accepted
moves. No-op unless a proposal is pending in a [`BudDistrictCountDiagnostic`](@ref).
"""
function record_accepted!(diagnostics::Union{ProposalDiagnostics, Nothing})
    diagnostics === nothing && return
    !haskey(diagnostics, BudDistrictCountDiagnostic) && return
    diagnostic = diagnostics[BudDistrictCountDiagnostic]
    isempty(diagnostic.pending) && return
    k, j = diagnostic.pending
    _count_move!(diagnostic.data_vec["accepted"], k, j)
    empty!(diagnostic.pending)
    return
end

"""
    reset_diagnostic!(diagnostic::BudDistrictCountDiagnostic)

Clear both tables.
"""
function reset_diagnostic!(diagnostic::BudDistrictCountDiagnostic)
    foreach(empty!, values(diagnostic.data_vec))
    empty!(diagnostic.pending)
end

"""
    count_changed_districts(partition)

The number of districts whose node sets differ between `partition.node_to_dist` and
the proposed `partition.node_to_dist_update`.
"""
function count_changed_districts(partition::LinkCutPartition)
    changed = falses(partition.num_dists)
    for (old, new) in zip(partition.node_to_dist, partition.node_to_dist_update)
        old == new && continue
        changed[old] = true
        changed[new] = true
    end
    return count(changed)
end
