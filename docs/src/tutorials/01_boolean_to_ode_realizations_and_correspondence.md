# Boolean-to-ODE Realizations, Syntax Sensitivity, and Mathematical Correspondence
Simon Frost

- [Plain-Language Overview: From Qualitative Rules to Continuous
  Ecosystem
  Models](#plain-language-overview-from-qualitative-rules-to-continuous-ecosystem-models)
- [Running Rule Comparison and the BoolODE Algebraic
  Identity](#running-rule-comparison-and-the-boolode-algebraic-identity)
- [Syntax Sensitivity Audit](#syntax-sensitivity-audit)
- [Regional Fixed-Point Bijection, Trap Spaces, and the `NOT`
  Counterexample](#regional-fixed-point-bijection-trap-spaces-and-the-not-counterexample)
- [Asynchronous vs Fixed-Threshold vs Most-Permissive
  Reachability](#asynchronous-vs-fixed-threshold-vs-most-permissive-reachability)
- [Summary](#summary)
- [References](#references)

## Plain-Language Overview: From Qualitative Rules to Continuous Ecosystem Models

Ecologists often know *which* species or environmental drivers help or
suppress one another long before they have the field measurements needed
to write exact differential equations. A **Boolean network** captures
that qualitative knowledge as simple on/off logical rules: each
ecosystem component (such as vegetation cover, soil water, or a focal
guild) is either “present/functional” ($1$) or “absent/degraded” ($0$),
and its update rule states what combination of neighbours keeps it on.

To study response speeds, partial recovery, or graded disturbances,
modellers convert those discrete on/off rules into continuous-time
**ordinary differential equations (ODEs)**—a step called a **continuous
realization** (or **Boolean-to-ODE converter**). Crucially, a Boolean
rule $B : \{0, 1\}^N \to \{0, 1\}^N$ specifies discrete regulatory
logic, *not* unique biochemical or ecological kinetics (Glass and
Kauffman 1973; Thomas 1991; Wittmann et al. 2009). Turning a logical
rule into an ODE requires choosing how to interpolate between $0$ and
$1$, how sharply responses switch across thresholds, and how quickly
each variable relaxes.

`LogicalEcologicalNetworks.jl` implements the standard families of
Boolean-to-ODE converters alongside formal correspondence diagnostics so
that ecologists can test—rather than assume—which qualitative
conclusions survive the move to continuous time:

1.  **Canonical truth-table interpolation**: `boole_cube` (multilinear
    interpolation of the Boolean truth table on $[0, 1]^N$), ordinary
    `hill_cube(..., normalized = false)` (composing the multilinear
    polynomial with Hill activation curves $f(x) = x^n / (x^n + k^n)$),
    endpoint-normalized `hill_cube(..., normalized = true)` (rescaling
    each Hill curve to span $[0, 1]$ exactly at the corners), and direct
    BoolODE promoter occupancy `boolode_target` (Wittmann et al. 2009;
    Pratapa et al. 2020).
2.  **Piecewise-affine threshold switching**: `glass_switching`, where
    each variable relaxes exponentially toward its discrete target on
    either side of a threshold, with exact analytical crossing times and
    Gouzé–Sari (2002) **Filippov** diagnostics for trajectories that
    slide along a switching threshold (Glass and Kauffman 1973; Gouzé
    and Sari 2002).
3.  **Syntax-level clause and recursive conversions**: `netflux_hill`
    (Kraeutler et al. 2010), `recursive_logistic` (Belgacem 2026),
    topology-driven `mendoza_squad` (Mendoza and Xenarios 2006), and
    rule-aware `fuzzy_minmax` (Sánchez-Corrales et al. 2010), which
    build continuous expressions directly from the written syntax of the
    logical formula rather than from its truth table.
4.  **Update-semantics hierarchy and qualitative parameter regimes**:
    comparing what states are reachable when components switch one at a
    time (**unitary asynchronous** updates), when switching must obey
    fixed kinetic thresholds (`threshold_consistent_reachable`; Dague
    (2026)), or when components can pass through intermediate levels
    (**Most-Permissive** semantics, `mp_reachable`; Paulevé et al.
    (2020)), together with **Morse graphs** (`morse_graph`; Cummins et
    al. (2018)) that summarize all long-term attractors and transitions
    between them.

Companion tutorials apply these tools to [Dryland Restoration Dynamics,
Pollinator Extinction Cascades, and Ecological
Resilience](02_dryland_restoration_and_pollinator_cascades.md)
and to [Causal Loop Diagrams, Signed and Ranked Ensembles, and
Multilevel Ecological
Networks](03_cld_signed_ranked_and_multilevel_ensembles.md).

## Running Rule Comparison and the BoolODE Algebraic Identity

Consider the simple ecological logic rule
$B_Z = (A \land \neg B) \lor C$ (`running_rule_network()`), in which
resource $A$ activates focal component $Z$ only when competitor or
inhibitor $B$ is absent, while an alternative pathway $C$ activates $Z$
regardless of $B$ (so $B$ does **not** veto $C$). We compare all seven
continuous target functions along a graded slice of $A$ and verify the
exact algebraic identity stating that BoolODE promoter occupancy equals
the unnormalized HillCube everywhere on $[0, 1]^N$ when the same Hill
exponent $n$ and half-saturation constant $k$ are used.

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

# Verify BoolODE == unnormalized HillCube to machine precision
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
    ("BooleCube (multilinear)", r_bc),
    ("Ordinary HillCube", r_uhc),
    ("Normalized HillCube", r_nhc),
    ("Netflux Hill", r_nf),
    ("Recursive Logistic", r_rl),
    ("Mendoza-Xenarios (SQUAD)", r_ms),
    ("Fuzzy Min/Max", r_fz),
]

md_table(
    ["Realization", "Target at (0,1,1)", "Target at (0.5,0.5,0.5)", "BoolODE max diff"],
    [
        [
            nm,
            evaluate_target(r, [0.5]; inputs = corner)[1],
            evaluate_target(r, [0.5]; inputs = mid)[1],
            nm == "Ordinary HillCube" ? "$(round(max_boolode_diff; sigdigits = 2))" : "—",
        ] for (nm, r) in convs
    ]
)
```

| Realization | Target at (0,1,1) | Target at (0.5,0.5,0.5) | BoolODE max diff |
|:---|---:|---:|---:|
| BooleCube (multilinear) | 1.0 | 0.625 | — |
| Ordinary HillCube | 0.889 | 0.625 | 3.3e-16 |
| Normalized HillCube | 1.0 | 0.67 | — |
| Netflux Hill | 1.0 | 0.625 | — |
| Recursive Logistic | 0.993 | 0.625 | — |
| Mendoza-Xenarios (SQUAD) | 0.0 | 0.07 | — |
| Fuzzy Min/Max | 1.0 | 0.5 | — |

At binary corner $(A, B, C) = (0, 1, 1)$, the true rule evaluates to
$1$, yet `MendozaSQUADRealization` returns $0$ because its
topology-driven activator-versus-inhibitor convention lumps all
activators with `OR` and applies every inhibitor as a global
veto—silently rewriting $(A \land \neg B) \lor C$ as
$(A \lor C) \land \neg B$. By contrast, `FuzzyMinMaxRealization` and all
full-rule converters respect the supplied rule.

## Syntax Sensitivity Audit

A **truth-table converter** (such as `BooleCube` or `HillCube`) depends
only on the rule’s input–output table, so algebraically equivalent ways
of writing the same logic produce identical ODEs. By contrast, a
**syntax-level (AST) converter** (`NetfluxHillRealization` or
`RecursiveLogisticRealization`) translates each `AND`/`OR` operator step
by step and can therefore give different continuous dynamics on
Boolean-equivalent rewrites such as the factored form
$A \land (B \lor C)$ versus the expanded form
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

| Converter Family        | Syntax-Invariant? | Max \|ΔF\| | Mean \|ΔF\| |
|:------------------------|------------------:|-----------:|------------:|
| `:boole_cube`           |               yes |        0.0 |         0.0 |
| `:normalized_hill_cube` |               yes |        0.0 |         0.0 |
| `:netflux_hill`         |                no |     0.1892 |      0.0451 |
| `:recursive_logistic`   |                no |     0.2018 |      0.0309 |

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
    ylabel = "|F_factored - F_expanded|", title = "Syntax Divergence on Equivalent Rules",
    ylims = (-0.005, 0.125), legend = :topleft, legendfontsize = 6
)
plot!(p2, grid, diff_nf; label = "Netflux Hill (n=1.4)")
hline!(p2, [0.0]; label = "BooleCube & HillCube (exact 0)", linestyle = :dash, color = :black)

png_figure(plot(p1, p2; layout = (1, 2), size = (860, 360)))
```

![](01_boolean_to_ode_realizations_and_correspondence_files/figure-commonmark/cell-4-output-1.png)

## Regional Fixed-Point Bijection, Trap Spaces, and the `NOT` Counterexample

Even when a continuous target matches the Boolean rule exactly at every
binary corner ($F(b) = B(b)$ for all $b \in \{0, 1\}^N$), corner
agreement alone does not guarantee that those **fixed points** (steady
states) are stable or that no spurious interior equilibria appear.
**Veliz-Cuba et al.’s (2012) Theorem 3.4** gives a sufficient
contraction check: if the Jacobian Frobenius norm $\|DF(y)\|_F$ stays
below $\min_i d_i / (\sqrt{N}\|D\|_F)$ (where
$D = \operatorname{diag}(d_i)$ holds the decay rates) on compact corner
**plateau cells** $K_q$ (which act as continuous **trap spaces**,
regions the trajectory cannot leave), then the continuous equilibria
near corners stand in exact one-to-one correspondence with the Boolean
fixed points (Veliz-Cuba et al. 2012; Schwieger et al. 2018).

Still, steady states outside the corners can behave very differently
from discrete cycles. In the classic 1-node negative-feedback `NOT`
counterexample (`not_oscillator_network()`, rule $X^+ = \neg X$), the
discrete Boolean model oscillates forever between $0$ and $1$, whereas
its smooth continuous realization collapses onto a single globally
attracting interior steady state at the threshold $x^* = 0.5$ (and its
threshold-switching limit settles into a Filippov sliding equilibrium on
the threshold itself).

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
    title = "Veliz-Cuba Contraction Bound", legend = :topright, legendfontsize = 6
)
hline!(p3, [vc_results[1].frobenius_bound]; linestyle = :dash, color = :red, label = "Contraction bound (1/3)")

p4 = plot(
    traj_rl_not.t, traj_rl_not[:X];
    label = "Recursive Logistic (λ=8)", xlabel = "Time", ylabel = "State X(t)",
    title = "1-Node NOT Counterexample", legend = :bottomright, legendfontsize = 6
)
plot!(p4, traj_gl_not.t, traj_gl_not[:X]; label = "Glass Switching + Filippov", linestyle = :dash)
hline!(p4, [0.5]; label = "Excluded threshold x* = 0.5", linestyle = :dot, color = :black)

png_figure(plot(p3, p4; layout = (1, 2), size = (860, 360)))
```

![](01_boolean_to_ode_realizations_and_correspondence_files/figure-commonmark/cell-5-output-1.png)

## Asynchronous vs Fixed-Threshold vs Most-Permissive Reachability

In a discrete Boolean model, which states can be reached from an initial
condition depends on the **update semantics**—the rule governing how
components change state:

- **Unitary asynchronous updating** allows only one component to flip at
  a time, ruling out simultaneous or partially graded transitions.
- **Fixed-threshold-consistent updating** (Dague 2026) allows
  trajectories compatible with some continuous threshold system whose
  switching thresholds are fixed across edges.
- **Most-Permissive (MP) semantics** (Paulevé et al. 2020) lets
  components pass through intermediate “increasing” or “decreasing”
  states before finishing a transition, capturing all behaviours
  reachable by any continuous monotonic realization.

On the three-node threshold-separation network
(`dague_threshold_network()`), these three semantics separate strictly
when starting from `(0, 0, 0)`:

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
        ["Unitary Asynchronous (Thomas)", async_cnt, "Base"],
        ["Fixed-Threshold Consistent (Dague)", length(thresh_dag.reachable), "Strictly contains async"],
        ["Most-Permissive (Paulevé)", length(mp_dag), "Strictly contains fixed-threshold"],
    ]
)
```

| Semantics | Reachable Boolean States from (0,0,0) | Inclusion |
|:---|---:|---:|
| Unitary Asynchronous (Thomas) | 3 | Base |
| Fixed-Threshold Consistent (Dague) | 5 | Strictly contains async |
| Most-Permissive (Paulevé) | 8 | Strictly contains fixed-threshold |

The DSGRN Morse graph of the dryland network under rainfall (`R = true`)
likewise identifies both regular fixed-point components
(`length(mg_dry.nodes) == 2`, both annotated `:FP`), whereas the `NOT`
oscillator produces a single singular attracting-wall component `:XC`.

## Summary

- **Converter choice is a modelling decision, not a neutral default**:
  topology-only converters such as `mendoza_squad` can invert non-veto
  logic at binary corners, and syntax-level converters (`netflux_hill`,
  `recursive_logistic`) depend on how an identical Boolean formula is
  written.
- **Check steady states and update semantics explicitly**: use
  `veliz_cuba_check` to verify when steep Hill realizations preserve
  Boolean fixed points, and compare asynchronous, fixed-threshold, and
  Most-Permissive reachability before concluding that a transition is
  impossible.
- **Next step**: see [Vignette
  2](02_dryland_restoration_and_pollinator_cascades.md)
  for a step-by-step ecological walkthrough on dryland restoration and
  pollinator extinction cascades.

## References

```@raw html
<div id="refs" class="references csl-bib-body hanging-indent">
```

```@raw html
<div id="ref-Belgacem2026ProductLogistic" class="csl-entry">
```

Belgacem, Ismail. 2026. “Logistic Gene Regulatory Networks: A Modeling
Framework Beyond Hill Functions.” *Mathematical Biosciences* 401
(November): 109803. <https://doi.org/10.1016/j.mbs.2026.109803>.

```@raw html
</div>
```

```@raw html
<div id="ref-CumminsEtAl2018" class="csl-entry">
```

Cummins, Bree, Tomáš Gedeon, Shaun Harker, and Konstantin Mischaikow.
2018. “DSGRN: Examining the Dynamics of Families of Logical Models.”
*Frontiers in Physiology* 9: 549.
<https://doi.org/10.3389/fphys.2018.00549>.

```@raw html
</div>
```

```@raw html
<div id="ref-Dague2026ThresholdConstraints" class="csl-entry">
```

Dague, Philippe. 2026. “A Semantics for Boolean Networks Consistent with
Regulatory Threshold Constraints.” *Journal of Theoretical Biology* 624:
112377. <https://doi.org/10.1016/j.jtbi.2026.112377>.

```@raw html
</div>
```

```@raw html
<div id="ref-GlassKauffman1973" class="csl-entry">
```

Glass, Leon, and Stuart A. Kauffman. 1973. “The Logical Analysis of
Continuous, Non-Linear Biochemical Control Networks.” *Journal of
Theoretical Biology* 39 (1): 103–29.
<https://doi.org/10.1016/0022-5193(73)90208-7>.

```@raw html
</div>
```

```@raw html
<div id="ref-GouzeSari2002" class="csl-entry">
```

Gouzé, Jean-Luc, and Tewfik Sari. 2002. “A Class of Piecewise Linear
Differential Equations Arising in Biological Models.” *Dynamical
Systems* 17 (4): 299–316. <https://doi.org/10.1080/1468936021000041681>.

```@raw html
</div>
```

```@raw html
<div id="ref-Kraeutler2010NormalizedHill" class="csl-entry">
```

Kraeutler, Matthew J., Anthony R. Soltis, and Jeffrey J. Saucerman.
2010. “Modeling Cardiac β-Adrenergic
Signaling with Normalized-Hill Differential Equations: Comparison with a
Biochemical Model.” *BMC Systems Biology* 4: 157.
<https://doi.org/10.1186/1752-0509-4-157>.

```@raw html
</div>
```

```@raw html
<div id="ref-MendozaXenarios2006Standardized" class="csl-entry">
```

Mendoza, Luis, and Ioannis Xenarios. 2006. “A Method for the Generation
of Standardized Qualitative Dynamical Systems of Regulatory Networks.”
*Theoretical Biology and Medical Modelling* 3 (1): 13.
<https://doi.org/10.1186/1742-4682-3-13>.

```@raw html
</div>
```

```@raw html
<div id="ref-Pauleve2020Reconciling" class="csl-entry">
```

Paulevé, Loïc, Juri Kolčák, Thomas Chatain, and Stefan Haar. 2020.
“Reconciling Qualitative, Abstract, and Scalable Modeling of Biological
Networks.” *Nature Communications* 11 (1): 4256.
<https://doi.org/10.1038/s41467-020-18112-5>.

```@raw html
</div>
```

```@raw html
<div id="ref-Pratapa2020BoolODE" class="csl-entry">
```

Pratapa, Aditya, Amogh P. Jalihal, Jeffrey N. Law, Aditya Bharadwaj, and
T. M. Murali. 2020. “Benchmarking Algorithms for Gene Regulatory Network
Inference from Single-Cell Transcriptomic Data.” *Nature Methods* 17
(2): 147–54. <https://doi.org/10.1038/s41592-019-0690-6>.

```@raw html
</div>
```

```@raw html
<div id="ref-SanchezCorralesEtAl2010Flower" class="csl-entry">
```

Sánchez-Corrales, Yara-Elena, Elena R. Álvarez-Buylla, and Luis Mendoza.
2010. “The Arabidopsis thaliana Flower Organ
Specification Gene Regulatory Network Determines a Robust
Differentiation Process.” *Journal of Theoretical Biology* 264 (3):
971–83. <https://doi.org/10.1016/j.jtbi.2010.03.006>.

```@raw html
</div>
```

```@raw html
<div id="ref-Schwieger2018TrapSpaces" class="csl-entry">
```

Schwieger, Robert, Heike Siebert, and Susanna Röblitz. 2018.
“Correspondence of Trap Spaces in Different Models of Bioregulatory
Networks.” *SIAM Journal on Applied Dynamical Systems* 17 (2): 1742–65.
<https://doi.org/10.1137/17M1155302>.

```@raw html
</div>
```

```@raw html
<div id="ref-Thomas1991AsynchronousAutomata" class="csl-entry">
```

Thomas, René. 1991. “Regulatory Networks Seen as Asynchronous Automata:
A Logical Description.” *Journal of Theoretical Biology* 153 (1): 1–23.
<https://doi.org/10.1016/S0022-5193(05)80350-9>.

```@raw html
</div>
```

```@raw html
<div id="ref-VelizCuba2012SteadyStates" class="csl-entry">
```

Veliz-Cuba, Alan, Joseph Arthur, Laura Hochstetler, Victoria Klomps, and
Erikka Korpi. 2012. “On the Relationship of Steady States of Continuous
and Discrete Models Arising from Biology.” *Bulletin of Mathematical
Biology* 74 (12): 2779–92. <https://doi.org/10.1007/s11538-012-9778-1>.

```@raw html
</div>
```

```@raw html
<div id="ref-Wittmann2009TransformingBoolean" class="csl-entry">
```

Wittmann, Dominik M., Jan Krumsiek, Julio Saez-Rodriguez, Douglas A.
Lauffenburger, Steffen Klamt, and Fabian J. Theis. 2009. “Transforming
Boolean Models to Continuous Models: Methodology and Application to
T-Cell Receptor Signaling.” *BMC Systems Biology* 3: 98.
<https://doi.org/10.1186/1752-0509-3-98>.

```@raw html
</div>
```

```@raw html
</div>
```
