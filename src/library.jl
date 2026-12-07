# Built-in ecological and mathematical benchmark Boolean networks.

"""
    dryland_vsw_network() -> BooleanNetwork

Illustrative dryland vegetation–soil–water Boolean network (Eq. 52 of the ecosystem review):

```math
V^+ = W \\land (V \\lor P), \\qquad
W^+ = R \\land S, \\qquad
S^+ = V \\lor A,
```

with endogenous functional states `[:V, :W, :S]` (adequate vegetation cover, plant-available
soil water, effective soil retention function) and exogenous inputs `[:P, :R, :A]`
(propagule availability, adequate rainfall, soil-restoration assistance).

Under adequate rainfall (`R = true`) with no active restoration (`P = false, A = false`),
the network exhibits bistability between the degraded bare state `(0, 0, 0)` and the
vegetated state `(1, 1, 1)` driven by the reinforcing loop ``V \\to S \\to W \\to V``.
"""
function dryland_vsw_network()::BooleanNetwork
    V, W, S = bvar(:V), bvar(:W), bvar(:S)
    P, R, A = bvar(:P), bvar(:R), bvar(:A)
    rules = BooleanRule[
        BooleanRule(:V, W & (V | P)),
        BooleanRule(:W, R & S),
        BooleanRule(:S, V | A),
    ]
    return BooleanNetwork(
        [:V, :W, :S], [:P, :R, :A], rules;
        state_meaning = :functional_level,
        boundary_mode = :open_immigration,
        name = "Dryland Vegetation-Soil-Water (Eq. 52)"
    )
end

"""
    pollinator_assembly_network() -> BooleanNetwork

Mutualistic plant–pollinator community assembly and cascading-extinction benchmark inspired
by Campbell et al. (2011) and Fatemi Nasrollahi, Campbell & Albert (2023).

Comprises two plant guilds (`:P1` hub native plant, `:P2` specialist facilitated plant) and
three pollinator guilds (`:A1` P1-specialist, `:A2` generalist, `:A3` P2-specialist), plus
an exogenous regional-pool immigration input `:Imm`:

- `P1+ = (A1 | A2) & (P1 | Imm)`
- `P2+ = (A2 & P1) & (P2 | Imm)`
- `A1+ = P1 & (A1 | Imm)`
- `A2+ = (P1 | P2) & (A2 | Imm)`
- `A3+ = P2 & (A3 | Imm)`

With `Imm = false`, `{P1 = 1, A1 = 1, A2 = 1}` forms a core mutualistic stable motif:
removing `:P1` triggers full cascading extinction, whereas removing `:A3` remains localised.
"""
function pollinator_assembly_network()::BooleanNetwork
    P1, P2 = bvar(:P1), bvar(:P2)
    A1, A2, A3 = bvar(:A1), bvar(:A2), bvar(:A3)
    rules = BooleanRule[
        establishment_rule(:P1, A1 | A2, :Imm),
        establishment_rule(:P2, A2 & P1, :Imm),
        establishment_rule(:A1, P1, :Imm),
        establishment_rule(:A2, P1 | P2, :Imm),
        establishment_rule(:A3, P2, :Imm),
    ]
    return BooleanNetwork(
        [:P1, :P2, :A1, :A2, :A3], [:Imm], rules;
        state_meaning = :occupancy,
        boundary_mode = :open_immigration,
        name = "Plant-Pollinator Community Assembly (Campbell 2011 / Nasrollahi 2023)"
    )
end

"""
    camargue_marsh_network() -> BooleanNetwork

Hydrology–salinity–vegetation–grazing–bird integrated marsh ecosystem network inspired by
Gaucherel et al. (2021, *Ecological Informatics* 61:101205).

Endogenous states are `[:Water, :Salinity, :Reed, :Grazing, :Birds]` and exogenous inputs
are `[:Flooding, :Management]`:

- `Water+ = Flooding | (Water & Reed)`
- `Salinity+ = !Water & (Salinity | !Flooding)`
- `Reed+ = Water & !Salinity & (Reed | !Grazing)`
- `Grazing+ = Management & Reed`
- `Birds+ = Water & Reed`
"""
function camargue_marsh_network()::BooleanNetwork
    Water, Salinity, Reed = bvar(:Water), bvar(:Salinity), bvar(:Reed)
    Grazing = bvar(:Grazing)
    Flooding, Management = bvar(:Flooding), bvar(:Management)
    rules = BooleanRule[
        BooleanRule(:Water, Flooding | (Water & Reed)),
        BooleanRule(:Salinity, !Water & (Salinity | !Flooding)),
        BooleanRule(:Reed, Water & !Salinity & (Reed | !Grazing)),
        BooleanRule(:Grazing, Management & Reed),
        BooleanRule(:Birds, Water & Reed),
    ]
    return BooleanNetwork(
        [:Water, :Salinity, :Reed, :Grazing, :Birds], [:Flooding, :Management], rules;
        state_meaning = :functional_level,
        boundary_mode = :open_immigration,
        name = "Camargue Marsh Hydrology-Vegetation-Grazing (Gaucherel et al. 2021)"
    )
end

"""
    protist_disassembly_network() -> BooleanNetwork

Closed-community protist microcosm disassembly network without immigration, illustrating
Paulevé & Gaucherel (2025, *Methods in Ecology and Evolution* 16:1851–1867).

Every rule follows the closed survival template ``b_i^+ = b_i \\land G_i(b)`` (Eq. 45)
with `boundary_mode = :closed_survival` and no exogenous immigration inputs:

- `Bacteria+ = Bacteria & !(Flagellate & Ciliate)`
- `Flagellate+ = Flagellate & Bacteria & !Predator`
- `Ciliate+ = Ciliate & (Bacteria | Flagellate)`
- `Predator+ = Predator & Ciliate`

Starting from the full community `(1, 1, 1, 1)`, asynchronous disassembly splits into two
irreversible terminal attractors depending on event order: coexistence `(1, 0, 1, 1)` when
predation removes flagellates first, or total extinction `(0, 0, 0, 0)` when joint grazing
exhausts bacteria first.
"""
function protist_disassembly_network()::BooleanNetwork
    Bac, Flag, Cil, Pred = bvar(:Bacteria), bvar(:Flagellate), bvar(:Ciliate), bvar(:Predator)
    rules = BooleanRule[
        survival_rule(:Bacteria, !(Flag & Cil)),
        survival_rule(:Flagellate, Bac & !Pred),
        survival_rule(:Ciliate, Bac | Flag),
        survival_rule(:Predator, Cil),
    ]
    return BooleanNetwork(
        [:Bacteria, :Flagellate, :Ciliate, :Predator], Symbol[], rules;
        state_meaning = :occupancy,
        boundary_mode = :closed_survival,
        name = "Closed Protist Disassembly Microcosm (Paulevé & Gaucherel 2025)"
    )
end

"""
    running_rule_network() -> BooleanNetwork

Canonical running-rule benchmark (Eq. 2 of the review):

```math
B_Z = (A \\land \\neg B) \\lor C,
```

with state variable `[:Z]` and exogenous inputs `[:A, :B, :C]`. Demonstrates both
gate-translation differences and the information lost when a signed graph substitutes for a
full rule (where Mendoza–Xenarios OR/veto would erroneously make `B` veto `C`).
"""
function running_rule_network()::BooleanNetwork
    A, B, C = bvar(:A), bvar(:B), bvar(:C)
    rules = BooleanRule[BooleanRule(:Z, (A & !B) | C)]
    return BooleanNetwork(
        [:Z], [:A, :B, :C], rules;
        state_meaning = :functional_level,
        boundary_mode = :open_immigration,
        name = "Running Rule (Eq. 2)"
    )
end

"""
    not_oscillator_network() -> BooleanNetwork

One-variable Boolean `NOT` counterexample (Eq. 39 of the review): ``X^+ = \\neg X``.

Has zero Boolean fixed points and a synchronous two-cycle `0 <-> 1`, yet every smooth
symmetric continuous realization possesses a unique locally asymptotically stable interior
equilibrium at the excluded threshold ``x^* = 1/2`` (with ``\\dot x'(1/2) = -n/4 - 1 < 0``
for the logistic kernel), disproving blanket cycle preservation.
"""
function not_oscillator_network()::BooleanNetwork
    X = bvar(:X)
    rules = BooleanRule[BooleanRule(:X, !X)]
    return BooleanNetwork(
        [:X], Symbol[], rules;
        state_meaning = :functional_level,
        boundary_mode = :open_immigration,
        name = "1-Node NOT Oscillator Counterexample (Eq. 39)"
    )
end

"""
    dague_threshold_network() -> BooleanNetwork

Three-node threshold-separation benchmark (Dague 2026; related to Eq. 42 & Eq. 44):

```math
B_1 = \\neg x_3, \\qquad B_2 = x_1, \\qquad B_3 = \\neg x_1 \\land x_2.
```

Starting from `(0, 0, 0)`:
- classical unitary **asynchronous** semantics reaches **3** Boolean states
  `{000, 100, 110}`;
- **fixed-threshold-consistent** semantics (Dague 2026, Eq. 44) reaches **5** Boolean
  states `{000, 001, 011, 100, 110}`;
- **most-permissive** semantics (Paulevé et al. 2020, Eq. 43) reaches all **8** Boolean
  states `{0, 1}^3`.

Exhibits the strict hierarchy ``\\text{async (3)} \\subset \\text{threshold-consistent (5)} \\subset \\text{MP (8)}``.
"""
function dague_threshold_network()::BooleanNetwork
    x1, x2, x3 = bvar(:x1), bvar(:x2), bvar(:x3)
    rules = BooleanRule[
        BooleanRule(:x1, !x3),
        BooleanRule(:x2, x1),
        BooleanRule(:x3, !x1 & x2),
    ]
    return BooleanNetwork(
        [:x1, :x2, :x3], Symbol[], rules;
        state_meaning = :functional_level,
        boundary_mode = :open_immigration,
        name = "3-Node Threshold Separation Network (Dague 2026)"
    )
end

"""
    pauleve_ffl_network() -> BooleanNetwork

Classic three-node incoherent feed-forward loop (Eq. 42, Paulevé et al. 2020):

```math
B_1 = 1, \\qquad B_2 = x_1, \\qquad B_3 = \\neg x_1 \\land x_2.
```

From `(0, 0, 0)`, asynchronous Boolean updating reaches only `{000, 100, 110}` (never
activating `x3`), whereas gradual increase of `x1` across ordered thresholds
``\\theta_{1, 2} < \\theta_{1, 3}`` transiently activates `x3`.
"""
function pauleve_ffl_network()::BooleanNetwork
    x1, x2 = bvar(:x1), bvar(:x2)
    rules = BooleanRule[
        BooleanRule(:x1, bconst(true)),
        BooleanRule(:x2, x1),
        BooleanRule(:x3, !x1 & x2),
    ]
    return BooleanNetwork(
        [:x1, :x2, :x3], Symbol[], rules;
        state_meaning = :functional_level,
        boundary_mode = :open_immigration,
        name = "Incoherent Feed-Forward Loop (Eq. 42, Paulevé et al. 2020)"
    )
end
