# Boolean-to-ODE Realizations, Syntax Sensitivity, and Mathematical Correspondence
Simon Frost

- [Motivation: What Boolean Rules Leave
  Unspecified](#motivation-what-boolean-rules-leave-unspecified)
- [Running Rule Comparison and the BoolODE Algebraic
  Identity](#running-rule-comparison-and-the-boolode-algebraic-identity)
- [Syntax Sensitivity Audit (Eq. 33)](#syntax-sensitivity-audit-eq-33)
- [Regional Fixed-Point Bijection, Trap Spaces, and the `NOT`
  Counterexample](#regional-fixed-point-bijection-trap-spaces-and-the-not-counterexample)
- [Asynchronous vs Fixed-Threshold vs Most-Permissive
  Reachability](#asynchronous-vs-fixed-threshold-vs-most-permissive-reachability)
- [References](#references)

## Motivation: What Boolean Rules Leave Unspecified

A Boolean network $B : \{0, 1\}^N \to \{0, 1\}^N$ specifies discrete
regulatory logic, not unique biochemical or ecological kinetics (Glass
and Kauffman 1973; Thomas 1991; Wittmann et al. 2009). Turning a logical
rule into a continuous-time ordinary differential equation requires
deciding how to extend the function between binary vertices, what
response steepness and thresholds to assume, and what relaxation
timescales apply.

`LogicalEcologicalNetworks.jl` provides the complete family of
Boolean-to-ODE converters alongside formal correspondence checks so that
modellers can audit—rather than assume—what is preserved:

1.  **Canonical truth-table interpolation**: `boole_cube` (Eq. 15),
    ordinary `hill_cube(..., normalized = false)` (Eq. 17),
    endpoint-normalized `hill_cube(..., normalized = true)` (Eq. 18),
    and direct BoolODE promoter occupancy `boolode_target` (Eqs. 27–28;
    Wittmann et al. (2009); Pratapa et al. (2020)).
2.  **Piecewise-affine threshold switching**: `glass_switching` (Eqs.
    6–11) with exact analytical crossing times and Gouzé–Sari (2002)
    Filippov singular-interface diagnostics (Glass and Kauffman 1973;
    Gouzé and Sari 2002).
3.  **Syntax-level clause and recursive conversions**: `netflux_hill`
    (Eqs. 22–26; Kraeutler et al. (2010)), `recursive_logistic` (Eqs.
    32–34; Belgacem (2026)), topology-driven `mendoza_squad` (Eq. 13;
    Mendoza and Xenarios (2006)), and rule-aware `fuzzy_minmax` (Eq. 14;
    Sánchez-Corrales et al. (2010)).
4.  **Update-semantics hierarchy and qualitative parameter regimes**:
    unitary asynchronous, fixed-threshold-consistent
    (`threshold_consistent_reachable`; Dague (2026)), Most-Permissive
    (`mp_reachable`; Paulevé et al. (2020)), and DSGRN-style Morse
    graphs (`morse_graph`; Cummins et al. (2018)).

Companion tutorials cover [Dryland Restoration Dynamics, Pollinator
Extinction Cascades, and Ecological
Resilience](../02_dryland_restoration_and_pollinator_cascades/02_dryland_restoration_and_pollinator_cascades.md)
and [Causal Loop Diagrams, Signed and Ranked Ensembles, and Multilevel
Ecological
Networks](../03_cld_signed_ranked_and_multilevel_ensembles/03_cld_signed_ranked_and_multilevel_ensembles.md).

## Running Rule Comparison and the BoolODE Algebraic Identity

Consider the canonical running rule $B_Z = (A \land \neg B) \lor C$
(`running_rule_network()`), in which $A$ activates $Z$ only when $B$ is
absent while $C$ provides an independent activating route that $B$ does
**not** veto. We compare all six continuous targets along a graded
activation slice and confirm the exact algebraic identity between
BoolODE promoter occupancy and the unnormalized HillCube (Eq. 28).

``` julia
include("../_common.jl")
using LogicalEcologicalNetworks
using DynamicalResilience
using LinearAlgebra
using Plots
using Random

bn_run = running_rule_network()

r_bc = boole_cube(bn_run)
r_uhc = hill_cube(bn_run; n = 3.0, k = 0.5, normalized = false, transform_inputs = true)
r_nhc = hill_cube(bn_run; n = 3.0, k = 0.5, normalized = true, transform_inputs = true)
r_nf = netflux_hill(bn_run; n = 1.4, ec50 = 0.5, transform_inputs = true)
r_rl = recursive_logistic(bn_run; lambda = 10.0, theta = 0.5, input_theta = 0.5)
r_ms = mendoza_squad(bn_run; h = 10.0, gamma = [1.0])
r_fz = fuzzy_minmax(bn_run; h = 10.0, gamma = [1.0])

# Verify BoolODE == unnormalized HillCube to machine precision (Eq. 28)
max_boolode_diff = maximum(
    abs(
        evaluate_target(r_uhc, [0.5]; inputs = (; A = a, B = 0.3, C = 0.4))[1] -
            boolode_target(
                bn_run, [0.5]; n = 3.0, k = 0.5,
                inputs = (; A = a, B = 0.3, C = 0.4), transform_inputs = true
            )[1]
    )
    for a in range(0.05, 0.95; length = 25)
)

# Contrast corner (A=0, B=1, C=1) where true Boolean output is 1, exposing Mendoza OR/veto
corner = (; A = 0.0, B = 1.0, C = 1.0)
mid = (; A = 0.5, B = 0.5, C = 0.5)
convs = [
    ("BooleCube (Eq. 15)", r_bc),
    ("Ordinary HillCube (Eq. 17)", r_uhc),
    ("Normalized HillCube (Eq. 18)", r_nhc),
    ("Netflux Hill (Eqs. 22-26)", r_nf),
    ("Recursive Logistic (Eq. 32)", r_rl),
    ("Mendoza-Xenarios (Eq. 13)", r_ms),
    ("Fuzzy Min/Max (Eq. 14)", r_fz),
]

md_table(
    ["Realization", "Target at (0,1,1)", "Target at (0.5,0.5,0.5)", "BoolODE Eq. 28 max diff"],
    [
        [
            nm,
            evaluate_target(r, [0.5]; inputs = corner)[1],
            evaluate_target(r, [0.5]; inputs = mid)[1],
            nm == "Ordinary HillCube (Eq. 17)" ? "$(round(max_boolode_diff; sigdigits = 2))" : "—",
        ] for (nm, r) in convs
    ]
)
```

| Realization | Target at (0,1,1) | Target at (0.5,0.5,0.5) | BoolODE Eq. 28 max diff |
|:---|---:|---:|---:|
| BooleCube (Eq. 15) | 1.0 | 0.625 | — |
| Ordinary HillCube (Eq. 17) | 0.889 | 0.625 | 3.3e-16 |
| Normalized HillCube (Eq. 18) | 1.0 | 0.67 | — |
| Netflux Hill (Eqs. 22-26) | 1.0 | 0.625 | — |
| Recursive Logistic (Eq. 32) | 0.993 | 0.625 | — |
| Mendoza-Xenarios (Eq. 13) | 0.0 | 0.07 | — |
| Fuzzy Min/Max (Eq. 14) | 1.0 | 0.5 | — |

At binary corner $(A, B, C) = (0, 1, 1)$, the true rule evaluates to
$1$, yet `MendozaSQUADRealization` returns $0$ because its
topology-driven OR/veto convention (Eq. 12) silently rewrites
$(A \land \neg B) \lor C$ as $(A \lor C) \land \neg B$. By contrast,
`FuzzyMinMaxRealization` and all full-rule converters respect the
supplied rule.

## Syntax Sensitivity Audit (Eq. 33)

Function-level converters depend solely on the canonical truth table,
whereas AST-level converters (`NetfluxHillRealization` and
`RecursiveLogisticRealization`) can diverge on Boolean-equivalent
rewrites such as $A \land (B \lor C)$ versus
$(A \land B) \lor (A \land C)$ (Belgacem 2026).

``` julia
A, B, C = bvar(:A), bvar(:B), bvar(:C)
sa = syntax_sensitivity_audit(A & (B | C), (A & B) | (A & C), [:A, :B, :C]; n_points = 100)

md_table(
    ["Converter Family", "Syntax-Invariant?", "Max |ΔF|", "Mean |ΔF|"],
    [
        [sa.families[i], sa.syntax_invariant[i], sa.max_abs_diff[i], sa.mean_abs_diff[i]]
            for i in eachindex(sa.families)
    ];
    digits = 4
)
```

Converter Family \| Syntax-Invariant? \| Max \|ΔF\| \| Mean \|ΔF\| \|
\|:–\|–:\|–:\|–:\| \| `:boole_cube` \| yes \| 0.0 \| 0.0 \| \|
`:normalized_hill_cube` \| yes \| 0.0 \| 0.0 \| \| `:netflux_hill` \| no
\| 0.1892 \| 0.0451 \| \| `:recursive_logistic` \| no \| 0.2018 \|
0.0309 \|

``` julia
grid = collect(range(0.0, 1.0; length = 121))
p1 = plot(
    grid, [evaluate_target(r_bc, [0.5]; inputs = (; A = a, B = 0.25, C = 0.25))[1] for a in grid];
    label = "BooleCube", xlabel = "Input A (with B = 0.25, C = 0.25)",
    ylabel = "Target F_Z", title = "Running Rule Slices Across Converters",
    legend = :bottomright, legendfontsize = 6
)
plot!(p1, grid, [evaluate_target(r_nhc, [0.5]; inputs = (; A = a, B = 0.25, C = 0.25))[1] for a in grid]; label = "Norm. HillCube")
plot!(p1, grid, [evaluate_target(r_uhc, [0.5]; inputs = (; A = a, B = 0.25, C = 0.25))[1] for a in grid]; label = "Ord. HillCube", linestyle = :dash)
plot!(p1, grid, [evaluate_target(r_nf, [0.5]; inputs = (; A = a, B = 0.25, C = 0.25))[1] for a in grid]; label = "Netflux Hill")
plot!(p1, grid, [evaluate_target(r_rl, [0.5]; inputs = (; A = a, B = 0.25, C = 0.25))[1] for a in grid]; label = "Rec. Logistic")
plot!(p1, grid, [evaluate_target(r_ms, [0.5]; inputs = (; A = a, B = 0.25, C = 0.25))[1] for a in grid]; label = "Mendoza (OR/veto)", linestyle = :dot)

bn_f = BooleanNetwork([:Y], [:A, :B, :C], [BooleanRule(:Y, A & (B | C))])
bn_e = BooleanNetwork([:Y], [:A, :B, :C], [BooleanRule(:Y, (A & B) | (A & C))])
rl_f = recursive_logistic(bn_f; lambda = 8.0, theta = 0.5, input_theta = 0.5)
rl_e = recursive_logistic(bn_e; lambda = 8.0, theta = 0.5, input_theta = 0.5)
nf_f = netflux_hill(bn_f; n = 1.4, ec50 = 0.5)
nf_e = netflux_hill(bn_e; n = 1.4, ec50 = 0.5)

diff_rl = [
    abs(
        evaluate_target(rl_f, [0.5]; inputs = (; A = x, B = x, C = x))[1] -
            evaluate_target(rl_e, [0.5]; inputs = (; A = x, B = x, C = x))[1]
    ) for x in grid
]
diff_nf = [
    abs(
        evaluate_target(nf_f, [0.5]; inputs = (; A = x, B = x, C = x))[1] -
            evaluate_target(nf_e, [0.5]; inputs = (; A = x, B = x, C = x))[1]
    ) for x in grid
]
p2 = plot(
    grid, diff_rl;
    label = "Recursive Logistic (λ=8)", xlabel = "Diagonal input A = B = C",
    ylabel = "|F_factored - F_expanded|", title = "Eq. 33 Syntax Divergence",
    ylims = (-0.005, 0.125), legend = :topleft, legendfontsize = 6
)
plot!(p2, grid, diff_nf; label = "Netflux Hill (n=1.4)")
hline!(p2, [0.0]; label = "BooleCube & HillCube (exact 0)", linestyle = :dash, color = :black)

png_figure(plot(p1, p2; layout = (1, 2), size = (860, 360)))
```

![](01_boolean_to_ode_realizations_and_correspondence_files/figure-commonmark/cell-4-output-1.png)

## Regional Fixed-Point Bijection, Trap Spaces, and the `NOT` Counterexample

Exact vertex correspondence (Eq. 19) does not guarantee stability or
exclude interior equilibria, while Veliz-Cuba et al.’s (2012) Theorem
3.4 requires the plateau derivative norm $\|DF(y)\|_F$ to fall below
$\min_i d_i / (\sqrt{N}\|D\|_F)$ (Eq. 38) on compact plateau cells $K_q$
(Veliz-Cuba et al. 2012; Schwieger et al. 2018). Even when that regional
bijection holds, the 1-node `NOT` counterexample
(`not_oscillator_network()`, Eq. 39) collapses its Boolean two-cycle
into a globally attracting interior steady state at the excluded
threshold $x^* = 0.5$ (or a Filippov sliding equilibrium in the
switching limit).

``` julia
bn_dry = dryland_vsw_network()
inp_rain = (; P = false, R = true, A = false)

ns = [2.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0]
vc_results = [
    veliz_cuba_check(
        hill_cube(bn_dry; n = nv, k = 0.5, normalized = true);
        margin = 0.15, inputs = inp_rain
    ) for nv in ns
]

# 1-node NOT counterexample: smooth logistic vs Glass Filippov sliding
bn_not = not_oscillator_network()
rl_not = recursive_logistic(bn_not; lambda = 8.0, theta = 0.5)
gl_not = glass_switching(bn_not; low = [0.0], high = [1.0], decay = [1.0], threshold = [0.5])
prof_not = realization_resilience_profile(rl_not, [0.4], [0.1], (0.0, 5.0))
traj_rl_not = simulate_realization(rl_not, [0.1], (0.0, 4.0); dt = 0.02)
traj_gl_not = simulate_realization(gl_not, [0.1], (0.0, 4.0); dt = 0.02)

p3 = plot(
    ns, [r.max_df_frobenius for r in vc_results];
    marker = :circle, label = "sup ‖DF‖_F on K_q",
    xlabel = "Hill exponent n (margin = 0.15)", ylabel = "Frobenius norm",
    title = "Veliz-Cuba Eq. 38 Contraction Bound", legend = :topright, legendfontsize = 6
)
hline!(p3, [vc_results[1].frobenius_bound]; linestyle = :dash, color = :red, label = "Eq. 38 bound (1/3)")

p4 = plot(
    traj_rl_not.t, traj_rl_not[:X];
    label = "Recursive Logistic (λ=8)", xlabel = "Time", ylabel = "State X(t)",
    title = "1-Node NOT Counterexample (Eq. 39)", legend = :bottomright, legendfontsize = 6
)
plot!(p4, traj_gl_not.t, traj_gl_not[:X]; label = "Glass Switching + Filippov", linestyle = :dash)
hline!(p4, [0.5]; label = "Excluded threshold x* = 0.5", linestyle = :dot, color = :black)

png_figure(plot(p3, p4; layout = (1, 2), size = (860, 360)))
```

![](01_boolean_to_ode_realizations_and_correspondence_files/figure-commonmark/cell-5-output-1.png)

## Asynchronous vs Fixed-Threshold vs Most-Permissive Reachability

On the three-node threshold-separation network
(`dague_threshold_network()`; Dague (2026); Paulevé et al. (2020)),
unitary asynchronous updating, fixed-threshold-consistent multivalued
semantics (Eq. 44), and Most-Permissive semantics (Eq. 43) separate
strictly from `(0, 0, 0)`:

``` julia
bn_dag = dague_threshold_network()
stg_dag = state_transition_graph(bn_dag; mode = :async)
visited = Set{Int}((1,))
q = [1]
while !isempty(q)
    u = popfirst!(q)
    for v in stg_dag.adjacency[u]
        if !(v in visited)
            push!(visited, v)
            push!(q, v)
        end
    end
end
async_cnt = length(visited)
thresh_dag = threshold_consistent_reachable(bn_dag, [false, false, false])
mp_dag = mp_reachable(bn_dag, [false, false, false])
mg_dry = morse_graph(bn_dry; inputs = inp_rain)

md_table(
    ["Semantics", "Reachable Boolean States from (0,0,0)", "Inclusion"],
    [
        ["Unitary Asynchronous (Thomas Eq. 5)", async_cnt, "Base"],
        ["Fixed-Threshold Consistent (Dague Eq. 44)", length(thresh_dag.reachable), "Strictly contains async"],
        ["Most-Permissive (Paulevé Eq. 43)", length(mp_dag), "Strictly contains fixed-threshold"],
    ]
)
```

| Semantics | Reachable Boolean States from (0,0,0) | Inclusion |
|:---|---:|---:|
| Unitary Asynchronous (Thomas Eq. 5) | 3 | Base |
| Fixed-Threshold Consistent (Dague Eq. 44) | 5 | Strictly contains async |
| Most-Permissive (Paulevé Eq. 43) | 8 | Strictly contains fixed-threshold |

The DSGRN Morse graph of the dryland network under rainfall (`R = true`)
likewise identifies both regular fixed-point components
(`length(mg_dry.nodes) == 2`, both annotated `:FP`), whereas the `NOT`
oscillator produces a single singular attracting-wall component `:XC`.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-Belgacem2026ProductLogistic" class="csl-entry">

Belgacem, Ismail. 2026. “Logistic Gene Regulatory Networks: A Modeling
Framework Beyond Hill Functions.” *Mathematical Biosciences* 401
(November): 109803. <https://doi.org/10.1016/j.mbs.2026.109803>.

</div>

<div id="ref-CumminsEtAl2018" class="csl-entry">

Cummins, Bree, Tomáš Gedeon, Shaun Harker, and Konstantin Mischaikow.
2018. “DSGRN: Examining the Dynamics of Families of Logical Models.”
*Frontiers in Physiology* 9: 549.
<https://doi.org/10.3389/fphys.2018.00549>.

</div>

<div id="ref-Dague2026ThresholdConstraints" class="csl-entry">

Dague, Philippe. 2026. “A Semantics for Boolean Networks Consistent with
Regulatory Threshold Constraints.” *Journal of Theoretical Biology* 624:
112377. <https://doi.org/10.1016/j.jtbi.2026.112377>.

</div>

<div id="ref-GlassKauffman1973" class="csl-entry">

Glass, Leon, and Stuart A. Kauffman. 1973. “The Logical Analysis of
Continuous, Non-Linear Biochemical Control Networks.” *Journal of
Theoretical Biology* 39 (1): 103–29.
<https://doi.org/10.1016/0022-5193(73)90208-7>.

</div>

<div id="ref-GouzeSari2002" class="csl-entry">

Gouzé, Jean-Luc, and Tewfik Sari. 2002. “A Class of Piecewise Linear
Differential Equations Arising in Biological Models.” *Dynamical
Systems* 17 (4): 299–316. <https://doi.org/10.1080/1468936021000041681>.

</div>

<div id="ref-Kraeutler2010NormalizedHill" class="csl-entry">

Kraeutler, Matthew J., Anthony R. Soltis, and Jeffrey J. Saucerman.
2010. “Modeling Cardiac <span class="nocase">β</span>-Adrenergic
Signaling with Normalized-Hill Differential Equations: Comparison with a
Biochemical Model.” *BMC Systems Biology* 4: 157.
<https://doi.org/10.1186/1752-0509-4-157>.

</div>

<div id="ref-MendozaXenarios2006Standardized" class="csl-entry">

Mendoza, Luis, and Ioannis Xenarios. 2006. “A Method for the Generation
of Standardized Qualitative Dynamical Systems of Regulatory Networks.”
*Theoretical Biology and Medical Modelling* 3 (1): 13.
<https://doi.org/10.1186/1742-4682-3-13>.

</div>

<div id="ref-Pauleve2020Reconciling" class="csl-entry">

Paulevé, Loïc, Juri Kolčák, Thomas Chatain, and Stefan Haar. 2020.
“Reconciling Qualitative, Abstract, and Scalable Modeling of Biological
Networks.” *Nature Communications* 11 (1): 4256.
<https://doi.org/10.1038/s41467-020-18112-5>.

</div>

<div id="ref-Pratapa2020BoolODE" class="csl-entry">

Pratapa, Aditya, Amogh P. Jalihal, Jeffrey N. Law, Aditya Bharadwaj, and
T. M. Murali. 2020. “Benchmarking Algorithms for Gene Regulatory Network
Inference from Single-Cell Transcriptomic Data.” *Nature Methods* 17
(2): 147–54. <https://doi.org/10.1038/s41592-019-0690-6>.

</div>

<div id="ref-SanchezCorralesEtAl2010Flower" class="csl-entry">

Sánchez-Corrales, Yara-Elena, Elena R. Álvarez-Buylla, and Luis Mendoza.
2010. “The <span class="nocase">Arabidopsis thaliana</span> Flower Organ
Specification Gene Regulatory Network Determines a Robust
Differentiation Process.” *Journal of Theoretical Biology* 264 (3):
971–83. <https://doi.org/10.1016/j.jtbi.2010.03.006>.

</div>

<div id="ref-Schwieger2018TrapSpaces" class="csl-entry">

Schwieger, Robert, Heike Siebert, and Susanna Röblitz. 2018.
“Correspondence of Trap Spaces in Different Models of Bioregulatory
Networks.” *SIAM Journal on Applied Dynamical Systems* 17 (2): 1742–65.
<https://doi.org/10.1137/17M1155302>.

</div>

<div id="ref-Thomas1991AsynchronousAutomata" class="csl-entry">

Thomas, René. 1991. “Regulatory Networks Seen as Asynchronous Automata:
A Logical Description.” *Journal of Theoretical Biology* 153 (1): 1–23.
<https://doi.org/10.1016/S0022-5193(05)80350-9>.

</div>

<div id="ref-VelizCuba2012SteadyStates" class="csl-entry">

Veliz-Cuba, Alan, Joseph Arthur, Laura Hochstetler, Victoria Klomps, and
Erikka Korpi. 2012. “On the Relationship of Steady States of Continuous
and Discrete Models Arising from Biology.” *Bulletin of Mathematical
Biology* 74 (12): 2779–92. <https://doi.org/10.1007/s11538-012-9778-1>.

</div>

<div id="ref-Wittmann2009TransformingBoolean" class="csl-entry">

Wittmann, Dominik M., Jan Krumsiek, Julio Saez-Rodriguez, Douglas A.
Lauffenburger, Steffen Klamt, and Fabian J. Theis. 2009. “Transforming
Boolean Models to Continuous Models: Methodology and Application to
T-Cell Receptor Signaling.” *BMC Systems Biology* 3: 98.
<https://doi.org/10.1186/1752-0509-3-98>.

</div>

</div>
