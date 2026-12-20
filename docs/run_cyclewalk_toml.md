# `run_cyclewalk_toml.jl` and its configuration file

[`examples/run_cyclewalk_toml.jl`](../examples/run_cyclewalk_toml.jl) is the general
Cycle Walk runner: it samples redistricting plans by Metropolis-Hastings and writes them
to an Atlas file, taking every setting from a TOML configuration file rather than from
edited Julia source. Two runs that differ only in their config are otherwise identical,
and each Atlas embeds the config that produced it, so a run can be read back and
extended later.

This document covers the script, the format of the configuration file, and every key it
reads.

- [Quick start](#quick-start)
- [A minimal configuration, line by line](#a-minimal-configuration-line-by-line)
- [Running the BUD walk](#running-the-bud-walk)
- [Mixing the cycle walk and the BUD walk](#mixing-the-cycle-walk-and-the-bud-walk)
- [Multi-member districts](#multi-member-districts)
- [Starting from a given plan](#starting-from-a-given-plan)
- [What the script does with it](#what-the-script-does-with-it)
- [Configuration reference](#configuration-reference)
  - [`[plans]` — the map and the districts](#plans--the-map-and-the-districts)
  - [`[plans.derive]` — computing a column from other columns](#plansderive--computing-a-column-from-other-columns)
  - [`[mcmc]` — how long, and which moves](#mcmc--how-long-and-which-moves)
  - [`[measure]` — the target distribution](#measure--the-target-distribution)
  - [`[run]` — output, seeding, diagnostics](#run--output-seeding-diagnostics)
- [Energies you can name](#energies-you-can-name)
- [Observables you can record](#observables-you-can-record)
- [Weights, parameters, and expressions](#weights-parameters-and-expressions)
- [The output file and its name](#the-output-file-and-its-name)
- [Overriding on the command line](#overriding-on-the-command-line)
- [Worked examples](#worked-examples)
- [The earlier measure format (deprecated)](#the-earlier-measure-format-deprecated)
- [Extending a finished run](#extending-a-finished-run)
- [Error messages and what they mean](#error-messages-and-what-they-mean)

## Quick start

Run from the `examples` directory — the script activates the environment in the working
directory:

```bash
cd examples
julia --project=. run_cyclewalk_toml.jl toml/param_grid4x4.toml
julia --project=. run_cyclewalk_toml.jl toml/param_ct.toml
julia --project=. run_cyclewalk_toml.jl toml/param_hex10x10.toml
```

Any key can be changed without editing the file:

```bash
julia --project=. run_cyclewalk_toml.jl toml/param_ct.toml \
      --thread_id 7 --gamma 0.5 --cycle_walk_steps 1e5
```

The configs shipped in [`examples/toml`](../examples/toml) are working starting points:
a 4×4, 8×8 and 10×10 grid, a 10×10 hex lattice, and Connecticut precincts.

## A minimal configuration, line by line

This is [`examples/toml/param_grid4x4.toml`](../examples/toml/param_grid4x4.toml), a
complete configuration — nothing else is required.

```toml
[plans]
pop_dev = 0.0001                    # districts may differ from ideal by ±0.01%
num_dists = 4                       # districts to build
node_data = ["county", "node_name", "population", "area", "border_length"]
                                    # node columns to load from the graph JSON
geo_units = ["node_name"]           # the column that names a node
pop_col = "population"              # which column is population
area_col = "area"                   # node area, for compactness scores
node_border_col = "border_length"   # node perimeter on the outer boundary
edge_perimeter_col = "length"       # shared perimeter of an edge's two nodes
map_directory = ["data", "grid"]    # path components, joined for you
map_file = "grid_graph_4_by_4.json"

[mcmc]
cycle_walk_steps = 5e8              # two-tree cycle-walk steps to perform
two_cycle_walk_frac = 0.3           # fraction of proposals that are two-tree moves

[measure]
gamma = 0.0                         # named parameters: any number here may be
iso_weight = 0.0                    # used by a weight below, and swept from the CLI

[[measure.energy]]                  # one block per energy in the target
name = "get_log_spanning_forests"
weight = "gamma"                    # weight 0 drops the energy: this samples the
                                    # plain spanning-forest measure
[[measure.energy]]
name = "get_isoperimetric_score"
weight = "iso_weight"

[run]
thread_id = 1                       # seeds the RNG and names the file
atlasNameBase = "grid4x4_cycleWalk" # the file name is built from this
outputDirectory = ["output", "grid"]
cycle_walk_out_freq = 100           # record a plan every 100 cycle-walk steps
writer_stats = ["get_log_spanning_trees"]   # extra data recorded with each plan
compress = "gz"                     # write .jsonl.gz rather than .jsonl
run_diagnostics = true              # collect acceptance ratios, cycle lengths, …
```

Four tables, all required: `[plans]`, `[mcmc]`, `[measure]`, `[run]`.

## Running the BUD walk

The runner uses the cycle walk unless `[mcmc]` says otherwise. To sample with the BUD
walk:

```toml
[mcmc]
proposal = "bud"
steps = 1e5            # chain steps

[run]
out_freq = 1000        # chain steps
```

The BUD walk is a single proposal covering both within-district and between-district
moves, so there is no `two_cycle_walk_frac`, and lengths are plain chain steps.
`cycle_walk_steps`, `two_cycle_walk_frac` and `cycle_walk_out_freq` are refused rather
than ignored. `run_diagnostics` records district counts
(see [`[run]`](#run--output-seeding-diagnostics)). Everything else in this document applies
unchanged, including checkpoints. See
[`examples/toml/param_ct_bud.toml`](../examples/toml/param_ct_bud.toml).

## Mixing the cycle walk and the BUD walk

With `proposal = "cycle_bud"` the two walks take turns:

```toml
[mcmc]
proposal = "cycle_bud"
steps = 1e5                  # chain steps, both walks together
two_cycle_walk_frac = 0.1    # within the cycle walk steps
bud_share = 0.2              # fraction of all steps that are BUD steps
bud_block = 100              # BUD steps run each time the BUD walk is picked

[run]
out_freq = 1000              # chain steps
```

The BUD walk runs in blocks of `bud_block` steps, with random stretches of cycle walk
steps between them (with the values above, 400 steps on average). Which comes next is
drawn without looking at the current plan, so the target distribution is the same as
for either walk alone. `bud_share` is an average: one run's fraction of BUD steps
differs from it, noticeably so when the run holds only a few blocks.

Each change of walk costs some bookkeeping, so avoid very short blocks. On the
Connecticut example with `bud_share = 0.2`, a step cost about 5–7% more than the two
walks do on their own with blocks of 100 or 1000, about 28% more with blocks of 10, and
more than twice as much with blocks of 1.

Lengths are chain steps, so `steps = 1e5` is not the same length as
`cycle_walk_steps = 1e5`. `wilson_prob` and `updown_steps` apply to the BUD steps, and
`run_diagnostics` covers both kinds of step. See
[`examples/toml/param_ct_cycle_bud.toml`](../examples/toml/param_ct_cycle_bud.toml).

Mix the walks this way, not by listing both in one proposal mixture for
`run_metropolis_hastings!` or by running one after the other on the same partition:
the BUD walk leaves bookkeeping that the cycle walk cannot use, which can stop a run or
produce an invalid plan.

## Multi-member districts

`district_seats` gives each district a number of seats:

```toml
[plans]
district_seats = [4, 5, 5]   # 3 districts electing 14 representatives
pop_dev = 0.02               # per seat
```

Let `I` be the state's population divided by the number of seats, `sum(district_seats)`
(not rounded). A district with `s` seats must have a population within `s·I·(1 ± pop_dev)`;
precisely, `s` times the bounds a single seat has, `[ceil((1-pop_dev)·I), floor((1+pop_dev)·I)]`.
Which district is where is not fixed: a plan needs one district of each listed size,
anywhere on the map.

- `num_dists` may be left out. If given, it must be the number of districts
  (`length(district_seats)`) or the number of seats (`sum(district_seats)`), so a config
  written for single-member districts takes seats from the command line alone:
  `--set 'plans.district_seats=[3,3,4,4]'` on the 14-district
  [`param_nc.toml`](../examples/toml/param_nc.toml).
- Every walk keeps the sizes. The two-tree cycle walk, merging a 4-seat and a 5-seat
  district, splits them again into a 4-seat and a 5-seat district. The BUD walk,
  cutting a cycle through several districts, gives back one district of each of their
  seat counts, in any order around the cycle. `proposal = "bud"` and `"cycle_bud"` work
  as without seats.
- Each district label keeps its seat count for the whole run: label `d` always has
  `district_seats[d]` seats. Among districts of the same seat count, a move gives each
  new district the label of the old one it shares the most people with. The Atlas header records `"district seats"` (the list, by
  label), `"representatives"` (the sum), and `"district population bounds"` (each
  label's window). `"population bounds"` stays the bounds of one seat.
- The windows of the seat counts in the list must not overlap, so that a district's
  population says how many seats it has. With `pop_dev = 0.02`, sizes `s` and `s+1` stay
  apart up to about `s = 24`. A run whose windows overlap is refused.
- The initial plan is drawn by cutting random spanning trees until every piece fits a
  seat count, or read from a file (see the next section).
- Without `district_seats` nothing changes: the walks run exactly as before.

Not yet supported, and refused with an error before the graph is read: energies that
compare districts with one ideal district population (`build_coi_score`,
`build_mcd_score`). The AIS, annealed SMC
and parallel tempering runners refuse `district_seats` too. See
[`examples/toml/param_nc_seats.toml`](../examples/toml/param_nc_seats.toml).

## Starting from a given plan

`initial_plan` names a CSV file holding the plan the chain starts from, in place of a
random one:

```toml
[plans]
initial_plan = ["data", "nc", "start.csv"]   # or a single path string
```

The file needs a header row with a column named after the node column (the last entry of
`geo_units`, e.g. `uid`) and a column `district`. Other columns are ignored, and fields
may be double-quoted (needed when a name holds a comma):

```
uid,district
"DAVIDSON_12,14",3
ALAMANCE_01,1
```

Every node must appear exactly once, the districts must be numbered `1` to `num_dists`,
each district must be connected, and the plan must satisfy the population constraint.
The labels in the file are kept, except with `district_seats`: a district whose
population does not fit its label's seat count is given a label that does. The path and
a SHA-256 hash of the file are recorded in the header (`"initial_plan"`,
`"initial_plan_sha256"`). `initial_plan` works with or without `district_seats`, and only
for a new run: [extending a run](#extending-a-finished-run) starts from the atlas or a
checkpoint.

## What the script does with it

```
graph JSON ──▶ BaseGraph ──▶ Graph ──▶ LinkCutPartition ──▶ Metropolis-Hastings ──▶ Atlas
   [plans]                            + PopulationConstraint      [mcmc]           [run]
                                                                 [measure]
```

1. **Graph.** `map_directory` and `map_file` are joined into a path; the file must
   exist or the run stops immediately. `node_data` selects the node columns to load;
   `pop_col`, `area_col`, `node_border_col` and `edge_perimeter_col` say which of them
   mean what. `geo_units` names the node-naming column(s).
2. **Constraint.** One `PopulationConstraint(graph, num_dists, pop_dev)` — the only
   constraint this runner installs. With `district_seats` it is built for
   `sum(district_seats)` seats and applied per seat. Others (region packing, district caps) need a
   script; see [`run_cyclewalk_ct.jl`](../examples/run_cyclewalk_ct.jl).
3. **Initial plan.** A `LinkCutPartition` of `num_dists` districts drawn with the run's
   RNG, satisfying the population constraint, or the plan `initial_plan` names.
4. **Proposals.** A mixture: `two_cycle_walk_frac` of proposals are two-tree cycle walks
   (moves that can change the districting), the rest are one-tree internal forest walks
   (moves that re-draw a district's spanning tree).
5. **Measure.** Built from the `[[measure.energy]]` blocks. Builders that need the graph
   receive it through the runner's context (`graph`, `base_graph`, `num_dists`,
   `pop_col`).
6. **Run.** `steps` Metropolis-Hastings steps, recording a plan every `outfreq` steps,
   both derived below.

Derived quantities, all computed in
[`examples/parameterUtils.jl`](../examples/parameterUtils.jl):

| Quantity | From |
| --- | --- |
| `steps` = `ceil(cycle_walk_steps / two_cycle_walk_frac)` | so that the run performs about `cycle_walk_steps` *two-tree* steps regardless of the mixture |
| `outfreq` = `floor(cycle_walk_out_freq / two_cycle_walk_frac)` | so that a plan is recorded every `cycle_walk_out_freq` two-tree steps |
| `rng_seed` = `rng_seed_base + 15123 * thread_id` | independent streams per thread from one base seed |
| output file name | see [The output file and its name](#the-output-file-and-its-name) |

So `cycle_walk_steps = 5e8` with `two_cycle_walk_frac = 0.3` runs 1.67e9 total steps,
and `cycle_walk_out_freq = 100` records a plan every 333.

## Configuration reference

Types are TOML types. **Required** keys have no default; the run fails without them.

### `[plans]` — the map and the districts

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `map_directory` | array of strings | **required** | Path components of the directory holding the graph, relative to where you run the script. Joined with `joinpath`. |
| `map_file` | string | **required** | Graph JSON file name. Missing file ⇒ the run stops before doing any work. |
| `num_dists` | integer | **required** without `district_seats` | Number of districts. With `district_seats`, optional; see [Multi-member districts](#multi-member-districts). |
| `pop_dev` | float | **required** | Allowed fractional deviation from ideal district population — `0.02` is ±2%. Per seat with `district_seats`. |
| `district_seats` | array of integers | none | Seats of each district, e.g. `[4, 5, 5]`. See [Multi-member districts](#multi-member-districts). |
| `initial_plan` | string or array of strings | none | CSV file of the plan to start from, as a path or path components. See [Starting from a given plan](#starting-from-a-given-plan). |
| `node_data` | array of strings | **required** | Node columns read out of the JSON. Anything an energy, an observable or a column key below refers to must be listed here. |
| `pop_col` | string | **required** | The population column. |
| `geo_units` | array of strings | **required** | The node-naming column(s), finest last. Nearly every config is single-level, e.g. `["NAME"]`. |
| `area_col` | string | `nothing` | Node area. Required by the isoperimetric compactness scores. |
| `node_border_col` | string | `nothing` | Length of a node's boundary that lies on the outer boundary of the state. |
| `edge_perimeter_col` | string | `nothing` | Edge column giving the perimeter shared by the edge's two nodes. |

### `[plans.derive]` — computing a column from other columns

Optional. Sometimes the column you want to name above — as `geo_units`, `pop_col`, or
anywhere else a column name is expected — isn't one of the graph's raw columns, because
no single raw column is what you need. The clearest example: North Carolina's precinct
JSON has a `prec_id` column that **repeats across counties**, so it can't be `geo_units`
(node names have to be unique) — but `county` joined with `prec_id` is:

```toml
[plans]
geo_units = ["uid"]        # not a raw column — derived below

[plans.derive]
uid = "county * \"_\" * prec_id"
```

Each `name = "expr"` entry computes a new node attribute called `name` from `expr`,
evaluated once per node, and adds it to the graph **before** anything else (including
`geo_units` itself) looks a column up — so `uid` above is usable anywhere a raw column
would be. `expr` uses the same restricted, non-`eval`ed grammar `weight`/`weight_start`
do (see [Weights, parameters, and expressions](#weights-parameters-and-expressions)),
extended to allow string literals and string-valued columns: `*` is Julia's own
string-concatenation operator, so `county * "_" * prec_id` reads as ordinary Julia.
A numeric derivation works the same way — `pop_col = "adj_pop"` with
`adj_pop = "pop2020cen - prison_pop"` computes an adjusted population column (e.g. for
prison-population reallocation) instead of a name.

Rules:
- Every operand of one expression must be the same kind of column (all string, or all
  number) — Julia's own `+ - * / ^` don't implicitly convert between them, so
  `county * 5` fails exactly the way it would in a Julia session, not as a special case.
- An expression may only reference **raw** columns, not another `[plans.derive]` entry —
  each entry is evaluated independently, so a name depending on another would otherwise
  depend on undefined table-iteration order rather than something you chose.
- A derived name colliding with an existing column (raw, or an earlier derived one) is
  refused rather than silently overwritten.

See `examples/toml/param_nc.toml` for a complete, runnable example.

### `[plans.edge_weights]` — favoring boundaries

Optional. Divides the weight of every edge that joins two different values of a node
column, so that spanning trees, and hence districts, cross those boundaries less often.
It works with either walk.

```toml
[plans.edge_weights]
column = "COUNTY"      # a column in node_data (or derived)
cross_scale = 10.0     # cross-county edge weights are divided by this
```

These are edge weights, not a penalty on splitting counties. **They change which plans
are sampled only when `gamma < 1`.** At `gamma = 1` the measure divides each plan's
weighted tree count back out and they cancel; the runner warns. (Energies that read edge
weights themselves, such as `get_log_district_trees`, still see them.)

### `[mcmc]` — how long, and which moves

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `proposal` | string | `"cycle_walk"` | `"cycle_walk"`, `"bud"` or `"cycle_bud"`. The two keys below belong to the cycle walk. |
| `cycle_walk_steps` | number | **required** | Two-tree cycle-walk steps to perform. Scientific notation (`1e6`) is fine — it is a float, and the total step count is rounded up. |
| `two_cycle_walk_frac` | float in `[0,1]` | **required** | Fraction of proposals drawn as two-tree cycle walks; the remainder are one-tree internal forest walks. Outside `[0,1]` is an assertion error. |

For `proposal = "bud"` the keys are instead:

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `steps` | number | **required** | Chain steps to perform. |
| `wilson_prob` | float in `[0,1]` | `0.0` | Chance of redrawing the walk's marked tree before a step. |
| `updown_steps` | integer | `0` | Otherwise, heat-bath updates of the marked tree before a step. |

`proposal = "cycle_bud"` takes the keys of the BUD table, and also:

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `two_cycle_walk_frac` | float in `[0,1]` | **required** | As above, for the cycle walk steps. |
| `bud_share` | float in `(0,1)` | **required** | Average fraction of all steps that are BUD steps. |
| `bud_block` | integer | **required** | BUD steps run each time the BUD walk is picked. |

### `[measure]` — the target distribution

The target is a weighted sum of energies. Every **number** in `[measure]` is a *named
parameter* usable by any weight; every `[[measure.energy]]` block adds one energy.

```toml
[measure]
gamma = 1.0                            # named parameters (any numeric key)
iso_weight = 0.3
vra_weight = 2.0

[[measure.energy]]
name   = "get_log_spanning_forests"
weight = "gamma"

[[measure.energy]]
name   = "get_isoperimetric_score"
weight = "iso_weight"

[[measure.energy]]
name   = "get_log_district_trees"
weight = "2*gamma + 1"                 # arithmetic over the parameters above

[[measure.energy]]
name    = "build_get_partisan_seats"   # a builder, called with its arguments
args    = ["G20PREDEM", "G20PREREP"]
weight  = "vra_weight"
desc    = "Dem seats (G20 pres)"       # a built energy is a closure — label it
```

Keys of a `[[measure.energy]]` block:

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `name` | string | **required** | An energy **exported** by `CycleWalk`, or a builder returning one. Unexported names are refused, so a config cannot reach into internals. |
| `weight` | number or string | **required** | The weight in front of this energy. A string is arithmetic over the `[measure]` parameters. **A weight of `0` drops the energy from the measure** (unless it has a nonzero `weight_start`). |
| `weight_start` | number or string | *none* | Only meaningful for annealed runs (AIS/SMC): the weight the schedule starts from, with `weight` as the target. `run_cyclewalk_toml.jl` ignores it. Present with a zero `weight`, it keeps the energy in the measure so a schedule can ramp it. |
| `weight_path` | string | *none* | Only meaningful for parallel tempering's `temper = "path"` mode (see `run_pt_toml.md`): an arbitrary expression in `t`. `run_cyclewalk_toml.jl` ignores it, same as `weight_start`. An energy may not set both `weight_start` and `weight_path`. |
| `args` | array | `[]` | Literal arguments for a builder, passed positionally after any `context`. |
| `kwargs` | table | `{}` | Keyword arguments for a builder. |
| `context` | array of strings | `[]` | Values the *runner* supplies because a config cannot write them down, passed before `args`. This runner offers `"graph"`, `"base_graph"`, `"num_dists"`, `"pop_col"`. |
| `desc` | string | the function name | The label recorded in the Atlas header and used as the key for the energy. A builder returns a closure whose automatic name is something like `#7#8`, so label built energies. |

Rules worth knowing:

- Any other key in a block is an **error**, not an ignored typo — a silently different
  target is worse than a stopped run.
- A block with no `args`, `kwargs` or `context` uses the named function directly;
  otherwise the name is treated as a builder and called.
- Two blocks resolving to the *same function* is an error: a `Measure` is keyed by
  function and the second would silently replace the first. Builders are exempt — each
  call returns a distinct closure — so one builder may appear several times with
  different arguments.
- `gamma` and `iso_weight` are set to `0.0` if absent, so they are always available as
  parameters and as `--gamma` / `--iso_weight` on the command line.

### `[run]` — output, seeding, diagnostics

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `atlasNameBase` | string | **required** | Stem of the output file name. |
| `outputDirectory` | array of strings | **required** | Path components of the output directory; created if missing. |
| `thread_id` | integer | **required** | Identifies this chain: it seeds the RNG (`rng_seed_base + 15123*thread_id`) and appears in the file name. Run the same config with different `thread_id`s for independent chains. |
| `cycle_walk_out_freq` | integer | **required** | Record a plan every this many *two-tree* steps. (Cycle walk.) |
| `out_freq` | integer | **required** for `bud`, `cycle_bud` | Record a plan every this many chain steps. |
| `run_diagnostics` | boolean | **required** | `true` attaches acceptance ratios, cycle lengths and changed-node counts to the cycle-walk proposal, and district counts to the BUD walk (below); they are written alongside each recorded plan. |
| `writer_stats` | array of strings | `[]` | Observables recorded with every plan — see [Observables you can record](#observables-you-can-record). Read from `[run]`; also accepted in `[plans]` for older configs. |
| `compress` | string | *none* | Appended to `.jsonl` as an extension. `"gz"` writes `.jsonl.gz` (gzip); omit the key for plain `.jsonl`. |
| `output_districting` | boolean | `true` | `false` drops the per-map node→district assignment, leaving only the recorded statistics. Much smaller files, but the plans themselves are gone — and a run cannot be extended from them. |
| `io_mode` | string | `"w"` | `"w"` truncates, `"a"` appends to an existing Atlas (no second header is written, and `atlas_format_version` must match the file's). Map names restart at each run, and the same `thread_id` repeats the same samples; to continue a chain, see [Extending a finished run](#extending-a-finished-run). |
| `description` | string | `""` | Free text recorded in the Atlas header. |
| `atlas_format_version` | integer | `1` | Atlas format version to write, `1` or `2`. They differ only in how each map's district assignment is stored (see AtlasIO's [atlas_format.md](https://github.com/jonmjonm/AtlasIO.jl/blob/main/atlas_format.md)). `2` makes smaller files, but reading its plans needs a reader that knows version 2 (AtlasIO.jl 0.2.1 or later). |
| `rng_seed_base` | integer | `454190` | Base RNG seed; see `thread_id`. |
| `save_checkpoint` | boolean | `false` | Save the chain's final state to `<atlas>.checkpoint.json` when the run finishes — see [Restarting from a checkpoint](#restarting-from-a-checkpoint). |
| `checkpoint_tag` | string | *none* | Names the checkpoint `<atlas>.<tag>.checkpoint.json`, and turns `save_checkpoint` on unless that is set to `false`. Letters, digits, `_ - + .` only. |
| `blas_threads` | integer | `0` | `0` leaves BLAS alone; a positive value pins BLAS threads. The spanning-forest log-determinant is BLAS-bound, so this can speed a single serial chain on large-district graphs. |

For the BUD walk the record `(bud_walk,BudDistrictCountDiagnostic)` holds two tables,
`proposed` and `accepted`, of `[k, j, count]` rows covering the steps since the previous
recorded plan. `k` is the number of districts on the cycle (1 for a move inside one
district) and `j` the number whose node sets differ under the proposed plan; `j = -1`
means no plan was proposed (no valid cut, or a constraint failed).

## Energies you can name

An energy must return **one number** per call, with signature
`f(partition, districts; update)`. These are exported and usable in
`[[measure.energy]]`:

| Name | What it scores |
| --- | --- |
| `get_log_spanning_forests` | Log number of spanning forests of the districting — the default Cycle Walk energy. Its weight is conventionally called `gamma`. |
| `get_isoperimetric_score` | Isoperimetric ratio `perimeter²/area`, summed over districts (larger = less compact; `4π` divided by Polsby-Popper). Needs `area_col`, `node_border_col`, `edge_perimeter_col`. Its weight is conventionally called `iso_weight`. |
| `get_log_district_trees` | Log weighted number of spanning trees of the district quotient graph (one node per district, edge weights the total edge weight between districts). |
| `get_log_linking_edges` | Sum over adjacent district pairs of the log of the total weight of the edges between them. |
| `build_get_partisan_seats` | Builder: `args = [votes1_col, votes2_col]` gives the seats won by the first column's party. Both columns must appear in `node_data`. |

Vector-valued functions (`get_isoperimetric_scores`, `get_log_spanning_trees`,
`get_average_degrees`, …) are **observables, not energies** — they belong in
`writer_stats`. Putting one in the measure fails at the first energy evaluation.

Builders whose arguments cannot be written as TOML values are not configurable from a
file. `build_performant_vra_score` and `build_performant_vra_report` take a vector of
tuples-of-tuples of column names; TOML has arrays but no tuples, so those need a Julia
script.

## Observables you can record

`writer_stats` names functions called as `f(partition)` once per recorded plan; each is
stored under its own name in that plan's Atlas record.

| Name | Recorded value |
| --- | --- |
| `get_log_spanning_trees` | Log spanning-tree count, per district |
| `get_isoperimetric_scores` | Isoperimetric ratio `perimeter²/area`, per district (larger = less compact; `4π`/Polsby-Popper) |
| `get_isoperimetric_score` | The same, summed |
| `get_log_spanning_forests` | Log spanning-forest count of the plan |
| `get_log_district_trees` | Log district-tree count |
| `get_log_linking_edges` | Log linking-edge count |
| `get_cut_edge_sum` | Number of cut (boundary) edges |
| `get_diameters` | Tree diameter, per district |
| `get_average_degrees` | Average node degree, per district |
| `get_center_moments`, `get_center_leaves_moments` | Tree-center moments, per district |
| `get_degree_distributions`, `get_neighbor_lists` | Degree distribution / neighbor list, per district |

`writer_stats` takes **bare names only** — it has no `args`, so builder-based
observables such as `build_get_partisan_margins` cannot be registered from a config
file. Register those with `push_writer!` in a script; see
[`run_cyclewalk_ct_metadata.jl`](../examples/run_cyclewalk_ct_metadata.jl).

## Weights, parameters, and expressions

Every numeric key in `[measure]` is a parameter a weight may be written in terms of:

```toml
[measure]
gamma = 1.5
[[measure.energy]]
name = "get_log_district_trees"
weight = "2*gamma + 1"          # 4.0
```

Only `+ - * / ^`, numeric literals, and parameter names are permitted. Expressions are
parsed and then *interpreted* — never `eval`ed — so a config file cannot run code. That
matters because configs are read back out of Atlas headers written elsewhere. A function
call, an index, a second statement, or an unknown name is rejected with a message naming
what was refused, as is a result that is not finite.

Write the weight as a parameter name whenever you intend to sweep it: `--gamma 0.5`
changes the *parameter*, so an energy whose weight is the literal `1.0` will not move.

The same grammar, extended to allow string literals and string-valued columns, powers
[`[plans.derive]`](#plansderive--computing-a-column-from-other-columns): weight
expressions reference `[measure]` parameters and produce a number, while
`[plans.derive]` expressions reference node columns and may produce either a number or
a string. `evaluate_column_expression` is the derived-column counterpart of the weight
expression evaluator used here.

## The output file and its name

The name is assembled so that two runs with different settings cannot land on one path:

```
<atlasNameBase>_thread<thread_id>_cyclewalkVS_2treeCycleWalk_<two_cycle_walk_frac>
    [_gamma<gamma>] [_iso<iso_weight>] [_<param><value> …] .jsonl[.gz]
```

- `_gamma…` and `_iso…` appear only when nonzero, and are read **off the built measure**
  (the weights in front of `get_log_spanning_forests` and `get_isoperimetric_score`)
  rather than out of config keys — so the name cannot disagree with the run.
- Every *other* parameter that any weight expression reads is appended as
  `_<name><value>`, skipping zeros, so a sweep over a parameter that is not `gamma` or
  `iso_weight` still writes each point to its own file. A parameter no expression uses
  cannot change the target and is not tagged.
- Values are formatted exactly, so a computed weight can read `_w0.30000000000000004`;
  that is the number the run used, and rounding it could let two different runs share a
  name.

A BUD walk run has `_budwalk` (plus `_wilson<p>` or `_updown<n>` when set) in place of
`_cyclewalkVS_2treeCycleWalk_<frac>`, and `[plans.edge_weights]` adds
`_edge<column><cross_scale>`. A `cycle_bud` run has
`_cyclebud<share>_block<n>_2treeCycleWalk_<frac>` there. A run with `district_seats`
adds `_seats<s1>-<s2>-…` after it, e.g. `_seats4-5-5`.

The file lands in `joinpath(outputDirectory..., <name>)`.

As a backstop, a run that would **truncate an existing Atlas stops before starting**.
Pass `--overwrite` to replace it, or set `io_mode = "a"` to append.

The Atlas header records the measure's energies and weights, the constraints, the
CycleWalk version, execution metadata (user, script name, and the script's own source),
the full text of the config file, any command-line overrides, and:
`popdev`, `toml_config_file`, `map_file`, `pop_col`, `geo_units`, `cycle_walk_steps`,
`cycle_walk_out_freq`, `rng_seed_base`, `blas_threads`, `run_diagnostics`. A run with
`district_seats` adds `district seats`, `representatives` and `district population
bounds`, and one with `initial_plan` adds `initial_plan` and `initial_plan_sha256`.

## Overriding on the command line

```bash
julia --project=. run_cyclewalk_toml.jl toml/param_ct.toml --thread_id 7 --gamma 0.5
julia --project=. run_cyclewalk_toml.jl toml/param_ct.toml --set measure.vra_weight=2.0
```

Named flags:

| Flag | Sets |
| --- | --- |
| `--thread_id` | `run.thread_id` |
| `--two_cycle_walk_frac`, `-f` | `mcmc.two_cycle_walk_frac` |
| `--cycle_walk_steps`, `-s` | `mcmc.cycle_walk_steps` |
| `--gamma` | `measure.gamma` |
| `--iso_weight` | `measure.iso_weight` |
| `--num_dists`, `-n` | `plans.num_dists` |
| `--pop_dev`, `-p` | `plans.pop_dev` |
| `--run_diagnostics`, `-d` | `run.run_diagnostics` |
| `--overwrite` | allow truncating an existing Atlas |

`--set <table>.<key>=<value>` reaches **any** key, is repeatable, and needs no change to
the runner when a config grows a new key:

```bash
julia --project=. run_cyclewalk_toml.jl toml/param_ct.toml \
      --set measure.vra_weight=2.0 --set run.description='vra sweep, point 3'
```

- Values are parsed by TOML itself, so they get the types they would have had in the
  file: `--set mcmc.cycle_walk_steps=1e6` is a float, `--set plans.num_dists=4` an
  integer, `--set plans.geo_units='["node_name"]'` an array. Text that is not valid TOML
  is taken as a plain string, so a description needs no quoting gymnastics.
- The table must already exist, so `--set measur.gamma=2` is caught as the typo it is.
  Keys within a table are open — supplying a *new* parameter is the point.
- Setting the same value with both a flag and `--set` is an error rather than a silent
  winner: a run whose `gamma` has two answers should not pick one.
- The Atlas header lists everything the command line set, flags and `--set` alike, under
  `cli_overrides`, since the embedded config file alone would not show it. An
  [extension](#extending-a-finished-run) applies that list.

## Worked examples

**Sweep a compactness weight across files and threads.**

```bash
for iso in 0.0 0.25 0.5 1.0; do
  for t in 1 2 3 4; do
    julia --project=. run_cyclewalk_toml.jl toml/param_ct.toml \
          --iso_weight $iso --thread_id $t &
  done
done
```

Each combination writes its own Atlas (`…_thread2…_iso0.25.jsonl.gz`); nothing collides.

**A target with three energies and a shared parameter.**

```toml
[measure]
gamma = 1.0
compact = 0.4

[[measure.energy]]
name = "get_log_spanning_forests"
weight = "gamma"

[[measure.energy]]
name = "get_isoperimetric_score"
weight = "compact"

[[measure.energy]]
name = "get_log_district_trees"
weight = "0.5*gamma"
```

`compact` is not `iso_weight`, so it is tagged into the file name as `_compact0.4` and
swept with `--set measure.compact=…`.

**A partisan energy on the Connecticut graph.** `G20PREDEM`/`G20PREREP` must be listed
in `node_data`:

```toml
[plans]
node_data = ["COUNTY", "NAME", "POP20", "area", "border_length",
             "G20PREDEM", "G20PREREP"]

[measure]
seat_weight = 1.0

[[measure.energy]]
name   = "build_get_partisan_seats"
args   = ["G20PREDEM", "G20PREREP"]
weight = "seat_weight"
desc   = "Dem seats (G20 pres)"
```

## The earlier measure format (deprecated)

Configs written before `[[measure.energy]]` listed the scores by name:

```toml
[measure]
measure_scores = ["get_log_spanning_forests", "get_isoperimetric_score"]
gamma = 1.0
iso_weight = 0.3

[measure.weights]                        # for scores gamma/iso_weight do not cover
get_log_district_trees = "2*gamma + 1"
```

**This still works and existing files need not change.** Every Atlas embeds its config
and `run_cyclewalk_extend.jl` reads those back to resume a chain, so the short form has
to keep running indefinitely; it is *translated* into the equivalent list of energies
rather than handled separately.

It is deprecated for new configs because it cannot express an energy built from
arguments, a label for one, an annealing start, or a weight for a third energy without a
second table. A file may use one form or the other — carrying both is an error.

## Extending a finished run

```bash
julia --project=. run_cyclewalk_extend.jl output/grid/<atlas>.jsonl.gz \
      --add_cycle_walk_steps 1e5
```

Adds samples to an existing Atlas, restarting from the last plan it recorded and reading
the configuration back out of its header, with the command-line settings listed there
applied to it — so the extension derives its settings exactly as the original run did. For a `bud` or `cycle_bud` run, give the length as `--add_steps`
(chain steps, as is `--burn_in`). `--burn_in` discards steps before recording resumes. An Atlas
records a districting rather than a spanning forest, so on restart a random forest is
drawn consistent with the last recorded partition — the districting itself carries over
unchanged from the atlas; only the forest coordinate is refreshed. The extension is
written in the parent's Atlas format version, whatever `atlas_format_version` the config names.

### Changing settings, and the check that stops a mistake

Before sampling, the extension compares what it is about to run with the parent's header:
the energies and their weights, the number of districts, the population bounds, the
district seats and the walk. If they differ it stops and says how. With
`district_seats`, the last recorded plan must also fit each label's seats.

| Flag of `run_cyclewalk_extend.jl` | Effect |
| --- | --- |
| `--set <table>.<key>=<value>` | as for the runner; added to the list handed to later segments |
| `--change_target` | allow a different measure or constraints, on purpose; `segment` mode only |
| `--force` | allow a different walk |

Setting any `mcmc` key with `--set` also allows a different walk, which changes how the
chain moves but not what it samples.

Atlases written before the header listed the command-line flags may be stopped by this
check, if their run used `--gamma`, `--iso_weight`, `--pop_dev`, `--num_dists` or
`--two_cycle_walk_frac`. Give the value the run used with `--set`, for example
`--set measure.iso_weight=0.3`. (`thread_id` is read back from the parent's seed.)

The check cannot see the map, its edge weights, other constraints or the settings inside
an energy. A script of your own that restarts a run can make the same comparison:

```julia
CycleWalk.check_matches_atlas("old.jsonl.gz", measure, constraints, partition)
```

### Restarting from a checkpoint

```bash
# save the final state (or put save_checkpoint = true in [run])
julia --project=. run_cyclewalk_toml.jl toml/param_ct.toml --set run.save_checkpoint=true
# carry on from it
julia --project=. run_cyclewalk_extend.jl output/ct/<atlas>.jsonl.gz \
      --from_checkpoint --add_cycle_walk_steps 1e5
```

An Atlas alone does not hold the whole state of a chain. A checkpoint does: the spanning
forest, district labels and roots, the BUD walk's marked tree if any, which walk was run (the extend script refuses another
unless given `--force`), the RNG state, the last step run (which may be later
than the last recorded map), the district seats of a multi-member run (a restart with
other seats is refused), and the config as run, command-line overrides included. It
also keeps a hash of the graph file, so a restart on a changed map is refused. The map
file itself is not stored, and is still needed.

| Flag of `run_cyclewalk_extend.jl` | Effect |
| --- | --- |
| `--from_checkpoint` | restart from `<atlas>.checkpoint.json` |
| `--tag <t>`, `-t` | restart from `<atlas>.<t>.checkpoint.json` |
| `--save_tag <t>` | save this segment's final state under the tag `<t>` |
| `--new_seed` | draw a fresh seed rather than carrying on the saved random stream |
| `--seed <n>` | the same with a seed you choose, e.g. to repeat a `--new_seed` run |

A new checkpoint is saved when the config asks for one or `--save_tag` is given, under
`--save_tag` if given and otherwise the tag that was loaded. It belongs to the file the new maps went to (`<atlas>_seg2…` in the
default `segment` mode). In `append` and `rewrite` modes that is the parent atlas, so
unless the tag differs the checkpoint you started from is replaced. The Atlas is needed
only in those two modes.

A restored chain continues the same Markov chain, but not draw for draw as a run that
never stopped would: proposals sample from hash tables whose layout is not saved.
Restarting twice from one checkpoint gives the same samples both times. To branch
several different chains from one state, give each `--new_seed`:

```bash
julia --project=. run_cyclewalk_extend.jl output/ct/<atlas>.jsonl.gz \
      --from_checkpoint --new_seed --burn_in 1e4 --add_cycle_walk_steps 1e5
```

The seed is recorded in the new header and tags the file name
(`<atlas>_seg2_seed<n>.jsonl.gz`), so the runs can go in parallel. Later segments of a
branch keep that tag. They start from the
same plan, so use `--burn_in` before treating them as independent. Both flags also work
when restarting from an Atlas without a checkpoint.

## Error messages and what they mean

| Message | Cause |
| --- | --- |
| `map file not found: …` | `map_directory`/`map_file` do not resolve from the current directory. Run from `examples`. |
| `… already exists, and this run would truncate it` | An Atlas of that name is there. Use `--overwrite`, `io_mode = "a"`, or change `thread_id`. |
| `unknown energy "x": CycleWalk exports no such name` | Typo, or a name that exists but is not exported. |
| `energy "x" has unknown key "y"` | A `[[measure.energy]]` key outside `name`/`weight`/`weight_start`/`weight_path`/`args`/`kwargs`/`context`/`desc`. |
| `energy "x" has no weight` | Every energy block needs a weight — there is no default. |
| `the expression "…" refers to "z", which …` | Most often a plain typo — `z` isn't a name in `[measure]` at all. Also fires if `z` is a `[measure]` key whose value isn't a number (e.g. a string). |
| `energies "a" and "b" are the same function` | Two blocks resolve to one function; a measure can weight it once. |
| `[measure] has both an [[measure.energy]] list and a measure_scores list` | Pick one form. |
| `could not build energy "x" from its configured arguments` | A builder rejected the `args`/`kwargs` — often TOML arrays where the builder wants tuples. |
| `--set … the config has no [t] table` | Mistyped table name. |
| `--gamma and --set measure.gamma both set the same value` | One or the other. |
| `AssertionError: 0 ≤ two_cycle_walk_frac ≤ 1` | Exactly that. |
| `… does not apply to …, which takes mcmc.steps and run.out_freq` | A key of another walk, or `-s`, in a `bud` or `cycle_bud` run. |
| `--add_cycle_walk_steps does not apply to this run's walk` | Extending a `bud` or `cycle_bud` run takes `--add_steps`. |
| `this would not continue the run in …` | The extension differs from the parent. See [the check](#changing-settings-and-the-check-that-stops-a-mistake). |
| `--change_target needs --mode segment` | A different measure goes in its own file. |
| `plans.district_seats must be a non-empty array of positive integers` | e.g. `[4, 5, 5]`; quote it on the command line: `--set 'plans.district_seats=[4,5,5]'`. |
| `plans.num_dists = …, but district_seats = … has … districts and … seats` | Leave `num_dists` out, or make it the number of districts or of seats. |
| `the energy "…" assumes every district has the same ideal population` | That energy cannot be used with `district_seats`. |
| `population windows for … and … seats overlap` | `pop_dev` is too large for the largest seat count; see [Multi-member districts](#multi-member-districts). |
| `plans.district_seats is read only by run_cyclewalk_toml.jl` | The AIS, SMC and PT runners do not support it (nor `initial_plan`). |
| `initial plan not found: …` | The `initial_plan` path does not resolve from the current directory. |
| `… needs a header row with the columns "…" and "district"` | The CSV's header must name the node column (last of `geo_units`) and `district`. |
| `the initial plan … cannot be used: …` | A node is missing or unknown, districts are not numbered `1:num_dists`, a district is not connected, or a population does not fit. |
| `checkpoint … was saved with district seats …` | Restart with the seats the chain was run with. |
| `the atlas' last map does not fit plans.district_seats` | The config's seats are not the ones the atlas was sampled with. |
| `derived column name "x" is not a string` / `derived column "x"'s expression … is not a string` | A `[plans.derive]` entry's name or expression isn't a TOML string. |
| `derived column "x" collides with a column already on the graph …` | The name is already a raw column, or an earlier `[plans.derive]` entry in the same run. Pick a different name. |
| `the expression "…" refers to "z", which is not a known column` | A `[plans.derive]` expression names a column that isn't one of the graph's raw columns — remember derived expressions can't reference each other, only raw columns. |
| `column "z" is …, neither a number nor a string` | A `[plans.derive]` expression referenced a raw column whose value isn't numeric or string-valued. |

## See also

- [`examples/README.md`](../examples/README.md) — the other example scripts.
- [`examples/run_cyclewalk_ct.jl`](../examples/run_cyclewalk_ct.jl) — the same run
  written directly in Julia, for when a config file is not enough.
- [`examples/run_ais_toml.jl`](../examples/run_ais_toml.jl) and
  [`examples/run_asmc_toml.jl`](../examples/run_asmc_toml.jl) — annealed samplers. They
  read the same `[plans]`/`[measure]`/`[run]` tables, add `[ais]`/`[smc]`, and use
  `weight_start` to define the annealing base.
- [duke.is/cyclewalk](https://duke.is/CycleWalk) — introduction and further examples.
