# Multi-member districts, phase 2: the two-tree cycle walk with seat vectors.
#
# Unit checks of the mixed-size cut search and label rule, then Monte Carlo checks of
# the chain against an exact enumeration of every seated plan of the 4x4 grid (16
# nodes of population 1) with seats [2,1,1]. Label 1 is the 2-seat district, so the
# 2-seat district's size and placement are well-defined statistics.

using Graphs: nv, edges, src, dst, neighbors
using LinearAlgebra: det

@testset "mixed-size cut search matches brute force" begin
    rng = PCG.PCGStateOneseq(UInt64, 4242)
    in_window(x, b) = b[1] <= x <= b[2]
    for trial in 1:300
        m = rand(rng, 4:14)
        w = Float64.(rand(rng, 1:6, m))
        total = sum(w)
        # pick an initial cut, then windows that make it valid for (s_u, s_v)
        init = rand(rng, 1:m-1)
        pu = sum(w[1:init]); pv = total - pu
        su, sv = rand(rng, [(1, 2), (2, 1), (1, 3), (2, 3)])
        tol = rand(rng, 0.0:0.05:0.3)
        bu = (pu - tol * pu, pu + tol * pu)
        bv = (pv - tol * pv, pv + tol * pv)
        bu[2] < bv[1] || bv[2] < bu[1] || continue        # windows must be disjoint
        got = CycleWalk.find_cuttable_edge_pairs_mixed(w, init, bu, bv)
        want = Set{Tuple{Int,Int}}()
        for c1 in 1:m, c2 in c1:m-1
            seg = sum(w[c1:c2]); rest = total - seg
            if (in_window(seg, bu) && in_window(rest, bv)) ||
               (in_window(seg, bv) && in_window(rest, bu))
                push!(want, (c1, c2))
            end
        end
        delete!(want, (1, init))
        @test got == want
    end
end

@testset "equal-size bounds reproduce the single-seat search" begin
    # the constraints form is typed on ::LinkCutPartition but never touches it
    part = LinkCutPartition(small_square_graph, measure_constraints, 4;
                            rng=PCG.PCGStateOneseq(UInt64, 5))
    rng = PCG.PCGStateOneseq(UInt64, 99)
    for trial in 1:100
        m = rand(rng, 4:12)
        w = Float64.(rand(rng, 1:5, m))
        init = rand(rng, 1:m-1)
        p1 = sum(w[1:init]); p2 = sum(w) - p1
        lo, hi = min(p1, p2) - 1.0, max(p1, p2) + 1.0
        c = initialize_constraints(); add_constraint!(c, PopulationConstraint(lo, hi))
        @test CycleWalk.find_cuttable_edge_pairs(w, init, lo, hi) ==
              CycleWalk.find_cuttable_edge_pairs(w, init, part, c)
    end
end

@testset "seat label rule" begin
    # cycle of 6 unit nodes, one seat = 2 people: the u district has 2 seats
    # (window (4, 4)) and the v district 1. Cut pair (3, 6) makes positions 3:6
    # the 4-person, 2-seat piece; position 2 lies in the 2-person, 1-seat piece.
    w = ones(6)
    bu = (4.0, 4.0)
    @test CycleWalk.seat_swap_check(2, (3, 6), w, 2, bu, 2, 1) == true
    @test CycleWalk.seat_swap_check(2, (3, 6), w, 1, bu, 2, 1) == false
    @test CycleWalk.seat_swap_check(4, (3, 6), w, 2, bu, 2, 1) == false
end

# ---------------------------------------------------------------------------------
# exact enumeration of seated plans on the 4x4 grid
# ---------------------------------------------------------------------------------
const seat_sg = small_square_base_graph.simple_graph
const seat_n = nv(seat_sg)
const seat_edges = [(src(e), dst(e)) for e in edges(seat_sg)]

function seat_connected(S::Vector{Int})
    length(S) <= 1 && return true
    inS = falses(seat_n); inS[S] .= true
    seen = falses(seat_n); seen[S[1]] = true
    stack = [S[1]]; c = 1
    while !isempty(stack)
        u = pop!(stack)
        for v in neighbors(seat_sg, u)
            if inS[v] && !seen[v]
                seen[v] = true; c += 1; push!(stack, v)
            end
        end
    end
    return c == length(S)
end

function seat_tree_count(S::Vector{Int})
    k = length(S); k == 1 && return 1.0
    idx = Dict(v => i for (i, v) in enumerate(S)); L = zeros(k, k)
    for (u, v) in seat_edges
        (haskey(idx, u) && haskey(idx, v)) || continue
        i, j = idx[u], idx[v]
        L[i, j] -= 1; L[j, i] -= 1; L[i, i] += 1; L[j, j] += 1
    end
    return round(det(L[2:end, 2:end]))
end

seat_cut_edges(asg) = count(((u, v),) -> asg[u] != asg[v], seat_edges)

"Every plan with a 2-seat district A (label 1) and two 1-seat districts {B, C},
each unordered pair counted once, with its spanning-forest count."
function enumerate_211_plans(lo::Int, hi::Int)
    plans = Tuple{Vector{Int}, Float64}[]
    for mask in 0:(2^seat_n - 1)
        A = [i for i in 1:seat_n if (mask >> (i - 1)) & 1 == 1]
        (2lo <= length(A) <= 2hi && seat_connected(A)) || continue
        R = setdiff(1:seat_n, A)
        r1, rest = R[1], R[2:end]
        for bm in 0:(2^length(rest) - 1)
            B = [r1; [rest[i] for i in eachindex(rest) if (bm >> (i - 1)) & 1 == 1]]
            C = setdiff(R, B)
            (lo <= length(B) <= hi && lo <= length(C) <= hi) || continue
            (seat_connected(B) && seat_connected(C)) || continue
            asg = zeros(Int, seat_n); asg[A] .= 1; asg[B] .= 2; asg[C] .= 3
            push!(plans, (asg, seat_tree_count(A) * seat_tree_count(B) *
                               seat_tree_count(C)))
        end
    end
    return plans
end

"Exact distribution of `stat` when plans are weighted by forests^(1-gamma)."
function seat_exact(plans, stat; gamma=0.0)
    d = Dict{Any, Float64}()
    for (asg, w) in plans
        k = stat(asg); d[k] = get(d, k, 0.0) + w^(1 - gamma)
    end
    Z = sum(values(d))
    return Dict(k => v / Z for (k, v) in d)
end

function seat_chain(constraints, measure; steps=50_000, frac=0.1, seed=31337)
    rng = PCG.PCGStateOneseq(UInt64, seed)
    p = LinkCutPartition(small_square_graph, constraints, 3; rng=rng)
    proposal = [(frac, build_cycle_walk(constraints)),
                (1 - frac, build_internal_forest_walk(constraints))]
    instep = Int(floor(1 / frac))
    samples = Vector{Vector{Int}}(undef, steps)
    valid = true
    for i in 1:steps
        run_metropolis_hastings!(p, proposal, measure, instep, rng)
        valid &= satisfies_constraints(p, constraints; check_population=true)
        samples[i] = copy(p.node_to_dist)
    end
    return samples, valid
end

for (lo, hi) in ((4, 4), (3, 5))
    constraints = initialize_constraints()
    add_constraint!(constraints, PopulationConstraint(lo, hi))
    set_district_seats!(constraints, [2, 1, 1])
    plans = enumerate_211_plans(lo, hi)
    forest_measure = Measure()
    push_energy!(forest_measure, get_log_spanning_forests, 1.0)
    for (gamma, measure) in ((0.0, Measure()), (1.0, forest_measure))
        case_name = "seats [2,1,1], per-seat bounds ($lo, $hi), gamma=$gamma"
        @testset "$case_name" begin
            samples, valid = seat_chain(constraints, measure)
            # every visited plan keeps each label's seat count
            @test valid
            @test mc_matches(samples, seat_cut_edges,
                             seat_exact(plans, seat_cut_edges; gamma=gamma);
                             label="$case_name cut edges")
            size_A(a) = count(==(1), a)
            @test mc_matches(samples, size_A, seat_exact(plans, size_A; gamma=gamma);
                             label="$case_name 2-seat size")
            # where the 2-seat district sits: each node's chance of being in it
            for v in 1:seat_n
                in_A(a) = a[v] == 1
                @test mc_matches(samples, in_A, seat_exact(plans, in_A; gamma=gamma);
                                 label="$case_name node $v in the 2-seat district")
            end
        end
    end
end
