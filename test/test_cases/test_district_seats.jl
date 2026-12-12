# Multi-member districts, phase 1: the seat vector on `Constraints`, the per-district
# population windows, and the initial plans (drawn, or supplied and relabelled).
# Uses the 4x4 grid (16 nodes of population 1) from runtests.jl: with 4 seats and
# zero tolerance one seat is exactly 4 people.

seat_constraints(seats; num_seats=sum(seats), tol=0.0) = begin
    c = initialize_constraints()
    add_constraint!(c, PopulationConstraint(small_square_graph, num_seats, tol))
    set_district_seats!(c, seats)
    c
end

district_pops(p) = [count(==(d), p.node_to_dist) for d in 1:p.num_dists]

@testset "seat vector" begin
    c = initialize_constraints()
    @test !has_district_seats(c)
    set_district_seats!(c, [2, 1, 1])
    @test has_district_seats(c) && c.seats == [2, 1, 1]
    set_district_seats!(c, nothing)
    @test !has_district_seats(c)
    @test_throws ArgumentError set_district_seats!(c, Int[])
    @test_throws ArgumentError set_district_seats!(c, [2, 0, 1])

    # windows s*[min,max]: [3,5], [6,10], [9,15]; 2 and 3 seats overlap
    c = initialize_constraints()
    add_constraint!(c, PopulationConstraint(3, 5))
    set_district_seats!(c, [2, 1])
    @test CycleWalk.check_seat_windows_disjoint(c) === nothing
    @test CycleWalk.seat_count_for_pop(c, 7) == 2
    @test CycleWalk.seat_count_for_pop(c, 5) == 1
    @test CycleWalk.seat_count_for_pop(c, 11) == 0
    set_district_seats!(c, [3, 2, 1])
    @test_throws ArgumentError CycleWalk.check_seat_windows_disjoint(c)
    # an unbounded population constraint cannot carry seats
    c = initialize_constraints()
    set_district_seats!(c, [2, 1])
    @test_throws ArgumentError CycleWalk.check_seat_windows_disjoint(c)
end

@testset "per-district population windows" begin
    pc = PopulationConstraint(3, 5)
    pops = [8.0, 4.0, 5.0]
    @test CycleWalk.satisfies_constraint(pc, [2, 1, 1], pops, [1, 2, 3])
    @test !CycleWalk.satisfies_constraint(pc, [1, 2, 1], pops, [1, 2, 3])
    @test !CycleWalk.satisfies_constraint(pc, pops, [1, 2, 3])   # single-seat check
end

@testset "drawn initial plan" begin
    for seats in ([2, 1, 1], [1, 2, 1], [1, 1, 2], [3, 1], [1, 3], [4])
        c = seat_constraints(seats)
        for seed in 1:20
            p = LinkCutPartition(small_square_graph, c, length(seats);
                                 rng=PCG.PCGStateOneseq(UInt64, seed))
            @test district_pops(p) == 4 .* seats
            @test satisfies_constraints(p, c; check_population=true)
        end
    end
    # the [2,1,1] plans vary: the 2-seat district is not always in the same place
    c = seat_constraints([2, 1, 1])
    shapes = Set(Tuple(findall(==(1), LinkCutPartition(small_square_graph, c, 3;
                       rng=PCG.PCGStateOneseq(UInt64, seed)).node_to_dist))
                 for seed in 1:30)
    @test length(shapes) > 1
end

@testset "refused or inconsistent setups" begin
    c = seat_constraints([2, 1, 1])
    # num_dists is the number of districts, not seats
    @test_throws ArgumentError LinkCutPartition(small_square_graph, c, 4)
    # seats that do not add up to the population the bounds were built for
    @test_throws ArgumentError LinkCutPartition(small_square_graph,
                                                seat_constraints([2, 1]; num_seats=4), 2)
    # other constraints are not supported yet
    c_extra = seat_constraints([2, 1, 1])
    add_constraint!(c_extra, PackRegionConstraint(small_square_graph, "county";
                                                  num_dists=4, unpack=1))
    @test_throws ArgumentError LinkCutPartition(small_square_graph, c_extra, 3)
    # proposals refuse seats until they support them
    @test_throws ArgumentError build_lifted_tree_cycle_walk(c)
    @test_throws ArgumentError build_bud_walk(c)
end

@testset "supplied initial plan" begin
    c = seat_constraints([2, 1, 1])
    p = LinkCutPartition(small_square_graph, c, 3; rng=PCG.PCGStateOneseq(UInt64, 3))
    key(ni) = (string(small_square_base_graph.node_attributes[ni]["pct"]),)
    n = small_square_base_graph.num_nodes

    # labels already consistent with the seats are kept
    same = Dict(key(ni) => p.node_to_dist[ni] for ni in 1:n)
    q = LinkCutPartition(small_square_graph, c, same)
    @test q.node_to_dist == p.node_to_dist

    # shifted labels put the 2-seat district on a 1-seat label: it is relabelled
    shifted = Dict(key(ni) => mod1(p.node_to_dist[ni] + 1, 3) for ni in 1:n)
    q = LinkCutPartition(small_square_graph, c, shifted)
    @test district_pops(q) == [8, 4, 4]
    @test satisfies_constraints(q, c; check_population=true)
    @test findall(==(1), q.node_to_dist) == findall(==(1), p.node_to_dist)

    # a plan with the wrong districts (four single-seat districts) is refused
    four = LinkCutPartition(small_square_graph, seat_constraints([1, 1, 1, 1]), 4;
                            rng=PCG.PCGStateOneseq(UInt64, 5))
    wrong = Dict(key(ni) => four.node_to_dist[ni] for ni in 1:n)
    @test_throws ArgumentError LinkCutPartition(small_square_graph, c, wrong)
end
