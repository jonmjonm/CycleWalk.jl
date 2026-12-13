# Multi-member districts, phase 3: the BUD walk with seat vectors.
#
# The seated cut table (src/proposals/bud_walk_seats.jl) is checked against brute
# force on random cycles, then the BUD walk, and the BUD walk taking turns with the
# cycle walk, are checked against the exact enumeration of the 4x4 grid's [2,1,1]
# plans. A cycle through districts of one seat count (here the two 1-seat ones)
# takes the single-seat table, so the chains exercise both. Uses `enumerate_211_plans`, `seat_exact`, `seat_cut_edges` and `seat_n` from
# test_district_seats_cycle_walk.jl and `cycle_bud_walks` from test_mixed_walk.jl.

using Combinatorics: combinations

@testset "seated BUD cut table matches brute force" begin
    CW = CycleWalk
    rng = PCG.PCGStateOneseq(UInt64, 7)
    checked = 0
    for trial in 1:300
        m = rand(rng, 5:11)
        pops = Float64.(rand(rng, 1:4, m))
        ew = Float64.(rand(rng, 1:3, m))
        seats = rand(rng, [[1, 1, 2], [1, 2], [2, 1, 1], [1, 2, 3], [2, 2, 1, 1],
                           [3, 1], [1, 3, 3]])
        k = length(seats)
        I = sum(pops) / sum(seats)
        tol = rand(rng, [0.0, 0.1, 0.2, 0.3])
        mn, mx = ceil((1 - tol) * I), floor((1 + tol) * I)
        mn <= mx || continue
        sz = sort(unique(seats))
        all(sz[i] * mx < sz[i+1] * mn for i in 1:length(sz)-1) || continue
        cls = CW.SeatClasses(seats, mn, mx)
        cands = CW.find_candidate_seated_cut_edges(pops, cls)
        cd = CW.CycleCutData(pops, ew, cands, k, (mn, mx); seat_classes=cls)

        # every set of k cuts whose arcs have the cycle's seat counts, in any order
        valid = Dict{Vector{Int}, Float64}()
        for B in combinations(1:m, k)
            arcs = [i < k ? sum(pops[B[i]+1:B[i+1]]) :
                            sum(pops[B[k]+1:m]) + sum(pops[1:B[1]]) for i in 1:k]
            fit = [findfirst(s -> s * mn <= a <= s * mx, sz) for a in arcs]
            any(isnothing, fit) && continue
            sort(sz[fit]) == sort(seats) || continue
            valid[B] = prod(1 / ew[b] for b in B)
        end
        @test all(CW.valid_cycle_boundaries(cd, B) == haskey(valid, B)
                  for B in combinations(1:m, k))
        # the cheap check keeps every cut of every valid set
        @test all(b in cands for B in keys(valid) for b in B)
        # each set is counted once per choice of the removed edge
        @test isapprox(cd.D, k * sum(values(valid); init=0.0); rtol=1e-10, atol=1e-14)
        isempty(valid) && continue
        checked += 1

        # draws follow Π(1/w), and the reported log-probability is the route's
        counts = Dict{Vector{Int}, Int}()
        N = 4000
        routes_ok = true
        for _ in 1:N
            (e, marked), lp = CW.select_cycle_cuts(cd, rng)
            B = sort(vcat(e, marked))
            routes_ok &= haskey(valid, B) &&
                         isapprox(lp, CW.log_prob_cut_route(cd, e, marked); atol=1e-9)
            counts[B] = get(counts, B, 0) + 1
        end
        @test routes_ok
        Z = sum(values(valid))
        @test all(abs(get(counts, B, 0) / N - w / Z) <=
                  5 * sqrt(w / Z * (1 - w / Z) / N) + 1e-3 for (B, w) in valid)
    end
    @test checked > 100
end

@testset "the BUD walk refuses overlapping seat windows" begin
    c = initialize_constraints()
    add_constraint!(c, PopulationConstraint(3, 5))
    set_district_seats!(c, [3, 2, 1])     # windows [6,10] and [9,15] overlap
    @test_throws ArgumentError build_bud_walk(c)
    set_district_seats!(c, [2, 1])
    @test build_bud_walk(c) isa Function
end

"Every `thin` steps of `advance!`, the plan, `steps` times, and whether every plan fit
its seats."
function seated_chain(constraints, advance!; steps=60_000, thin=4, seed=31337)
    rng = PCG.PCGStateOneseq(UInt64, seed)
    p = LinkCutPartition(small_square_graph, constraints, 3; rng=rng)
    samples = Vector{Vector{Int}}(undef, steps)
    valid = true
    for i in 1:steps
        advance!(p, thin, rng)
        valid &= satisfies_constraints(p, constraints; check_population=true)
        samples[i] = copy(p.node_to_dist)
    end
    return samples, valid
end

function check_seated_chain(samples, plans, gamma, case_name)
    @test mc_matches(samples, seat_cut_edges,
                     seat_exact(plans, seat_cut_edges; gamma=gamma);
                     label="$case_name cut edges")
    size_A(a) = count(==(1), a)
    @test mc_matches(samples, size_A, seat_exact(plans, size_A; gamma=gamma);
                     label="$case_name 2-seat size")
    for v in 1:seat_n
        in_A(a) = a[v] == 1
        @test mc_matches(samples, in_A, seat_exact(plans, in_A; gamma=gamma);
                         label="$case_name node $v in the 2-seat district")
    end
end

for (lo, hi) in ((4, 4), (3, 5))
    constraints = initialize_constraints()
    add_constraint!(constraints, PopulationConstraint(lo, hi))
    set_district_seats!(constraints, [2, 1, 1])
    plans = enumerate_211_plans(lo, hi)
    forest_measure = Measure()
    push_energy!(forest_measure, get_log_spanning_forests, 1.0)
    for (gamma, measure) in ((0.0, Measure()), (1.0, forest_measure))
        case_name = "BUD walk, seats [2,1,1], per-seat bounds ($lo, $hi), gamma=$gamma"
        @testset "$case_name" begin
            bud = build_bud_walk(constraints)
            samples, valid = seated_chain(constraints,
                (p, n, rng) -> run_metropolis_hastings!(p, bud, measure, n, rng))
            # every visited plan keeps each label's seat count
            @test valid
            check_seated_chain(samples, plans, gamma, case_name)
        end
    end
end

let (lo, hi) = (3, 5)
    constraints = initialize_constraints()
    add_constraint!(constraints, PopulationConstraint(lo, hi))
    set_district_seats!(constraints, [2, 1, 1])
    plans = enumerate_211_plans(lo, hi)
    case_name = "cycle and BUD walks in turn, seats [2,1,1], per-seat bounds ($lo, $hi)"
    @testset "$case_name" begin
        walks = cycle_bud_walks(constraints; bud_share=0.5, bud_block=7)
        samples, valid = seated_chain(constraints,
            (p, n, rng) -> CycleWalk.run_mixed_walk!(p, walks, Measure(), n, rng);
            thin=10)
        @test valid
        check_seated_chain(samples, plans, 0.0, case_name)
    end
end
