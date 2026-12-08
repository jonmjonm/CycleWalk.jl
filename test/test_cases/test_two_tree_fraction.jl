# The cycle walk's exact plan distribution when most or all of its steps are two-tree
# moves. The other distribution tests use a fraction of 0.1; at 1.0 the one-tree walk
# never runs, so the trees within districts change only through two-tree moves.
#
# Uses `enumerate_small_square_plans` and `test_plan_distribution` from
# small_square_p88_bud_walk.jl and `modify_edge_len_small_square_base_graph` from
# small_square_p88_polsby_popper.jl, so this file must be included after those.

@testset "two-tree fraction $frac" for frac in (0.9, 1.0)
    constraints = initialize_constraints()
    add_constraint!(constraints, PopulationConstraint(4,4))
    plans = enumerate_small_square_plans()
    # the proposal as `run_cyclewalk_toml.jl` builds it
    proposal = [(frac, build_two_tree_cycle_walk(constraints)),
                (1.0 - frac, build_one_tree_cycle_walk(constraints))]
    cycle!(partition, measure, steps, rng) =
        run_metropolis_hastings!(partition, proposal, measure, steps, rng)
    pp_graph = modify_edge_len_small_square_base_graph()

    for (graph_name, graph, iso_weight) in (("unweighted", small_square_graph, 0.0),
                                            ("polsby-popper", pp_graph, 0.02)),
        gamma in (0.0, 1.0)

        @testset "$graph_name, gamma=$gamma" begin
            measure = Measure()
            gamma > 0 && push_energy!(measure, get_log_spanning_forests, gamma)
            iso_weight > 0 &&
                push_energy!(measure, get_isoperimetric_score, iso_weight)
            test_plan_distribution(graph, constraints, measure, gamma, iso_weight,
                                   plans; advance! =cycle!,
                                   label="two-tree fraction $frac, $graph_name")
        end
    end
end
